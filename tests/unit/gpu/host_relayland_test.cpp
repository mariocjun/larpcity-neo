// host.rs's relay_land and card_back (gpu/host_relayland.h), on stand-in calls: a landing of a flight, a write and a
// signal (the order of the calls, the line left behind, FINISHED), a landing on a removed device failing, card_back
// fetching the flagged piece once (the second call finds it seen), the defaults of the other steps' entries, and
// fill_relay_hooks setting only its three entries. Every table is put back. Fake queues and objects are let go before
// the Host or the tables are.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_relayland.h"

#include <array>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_land.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/mips.h"

using namespace larp;
namespace gp = larp::gpu;
namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;

namespace {

std::string g_log;
bool g_removed = false;
u64 g_armed = 0;
std::vector<u8> g_mapped;

template <class T>
T* fake(usize v) {
  return reinterpret_cast<T*>(v);
}
sh::HostRef ref(usize v) { return sh::HostRef(reinterpret_cast<void*>(v), [](void*) {}); }
void note(const std::string& s) {
  g_log += s;
  g_log += '\n';
}
usize num(const void* p) { return reinterpret_cast<usize>(p); }

gp::queue::Taken taken(std::vector<usize> ids, std::vector<usize> order) {
  return gp::queue::Taken(new std::vector<usize>(std::move(ids)), std::move(order),
                          [](void* lists) { delete static_cast<std::vector<usize>*>(lists); });
}

void clear_line() {
  const std::lock_guard lock(ho::line_mutex());
  ho::Line& line = ho::line_locked();
  line.line.clear();
  line.written.clear();
  line.by_copy.clear();
  line.lists = 0;
  line.settling = false;
  line.poke = false;
  line.landed.clear();
  line.in_hand.clear();
}

// Both mip hooks call host(). Model an already completed lookup with no device.
// A real lookup can prime process-wide NVIDIA samplers even after the host is released.
struct NoHost {
  ho::HostCell& cell = ho::host_cell();
  std::unique_ptr<ho::Host> saved;
  bool done = false;
  NoHost() {
    const std::lock_guard lock(cell.lock);
    done = cell.done.load();
    saved.swap(cell.host);
    cell.done.store(true);
  }
  ~NoHost() {
    const std::lock_guard lock(cell.lock);
    saved.swap(cell.host);
    cell.done.store(done);
  }
};

// The tables the tests change, saved and put back (the statics they filled let go first, through the no-op release).
struct Saved {
  ho::RelayCalls relay = ho::relay_calls();
  ho::RelayBackCalls back = ho::relay_back_calls();
  ho::RelayLandCalls land = ho::relay_land_calls();
  ho::PlanCalls plan = ho::plan_calls();
  u64 finished = ho::retirement().finished.load();
  ~Saved() {
    clear_line();
    {
      ho::CardWorkSlot& slot = ho::card_work();
      const std::lock_guard lock(slot.mu);
      slot.work.reset();
    }
    ho::retirement().finished.store(finished);
    ho::set_relay_calls(relay);
    ho::set_relay_back_calls(back);
    ho::set_relay_land_calls(land);
    ho::set_plan_calls(plan);
  }
};

void stand_tables() {
  ho::PlanCalls p;
  p.release = [](void*) {};
  ho::set_plan_calls(p);
  ho::RelayCalls r;
  r.card_sent = [](ho::Host&, usize q) { note(std::format("card_sent {}", q)); };
  r.shared_buffer = [](ho::Host&, gpu::hostmem::Pool, u64 size) -> std::optional<ho::MappedBuffer> {
    note(std::format("shared_buffer {}", size));
    return ho::MappedBuffer{fake<ID3D12Resource>(0x70), g_mapped.data()};
  };
  r.fail = [](std::string what) { note("fail " + what); };
  r.allocator_reset = [](ID3D12CommandAllocator*) -> std::expected<void, ho::WinError> { return {}; };
  r.list_reset = [](ID3D12GraphicsCommandList*, ID3D12CommandAllocator*) -> std::expected<void, ho::WinError> {
    return {};
  };
  r.close = [](ID3D12GraphicsCommandList*) -> std::expected<void, ho::WinError> { return {}; };
  r.cast_list = [](ID3D12GraphicsCommandList* l) -> std::expected<ID3D12CommandList*, ho::WinError> {
    return reinterpret_cast<ID3D12CommandList*>(l);
  };
  r.copy_buffer_region = [](ID3D12GraphicsCommandList*, ID3D12Resource*, u64 to_at, ID3D12Resource*, u64 from_at,
                            u64 n) { note(std::format("copy {} {} {}", to_at, from_at, n)); };
  r.execute = [](void*, ID3D12CommandList*) { note("execute"); };
  ho::set_relay_calls(r);
  ho::RelayBackCalls b;
  b.set_event_on_completion = [](ID3D12Fence*, u64 v, void*) -> std::expected<void, ho::WinError> {
    g_armed = v;
    note(std::format("on {}", v));
    return {};
  };
  b.wait_card = [](void*, const char* what) -> u32 {
    note(std::format("wait {}", what));
    return 0;
  };
  b.completed = [](ID3D12Fence*) { return g_armed; };
  b.now_us = []() -> u64 { return 100; };
  b.opening = [](sh::Shadow&, std::span<const sh::Range> pieces) { note(std::format("opening {}", pieces.size())); };
  ho::set_relay_back_calls(b);
  ho::RelayLandCalls l;
  l.signal = [](ho::Host&, std::array<u64, 2>& submitted, usize q) -> std::expected<u64, ho::WinError> {
    submitted[q] += 1;
    note(std::format("signal {} {}", q, submitted[q]));
    return submitted[q];
  };
  l.phase = [](bool enter) { note(enter ? "enter" : "leave"); };
  l.removal_data = [](ho::Host&, std::span<const gp::list::HostList* const> runs) {
    return std::format(" data {}", runs.size());
  };
  l.log_messages = [](ho::Host&) { note("log_messages"); };
  l.device_removed = [](ho::Host&) { return g_removed; };
  l.hosts = [](const gp::queue::Taken& t) {
    std::vector<const gp::list::HostList*> out;
    if (const auto* v = static_cast<const std::vector<usize>*>(t.lists()))
      for (const usize id : *v) out.push_back(fake<const gp::list::HostList>(id));
    return out;
  };
  l.say_flights = [](std::span<const ho::Flight* const> f, std::string_view what, usize, bool) {
    note(std::format("say_flights {} {}", f.size(), what));
  };
  l.last_notes = [](std::span<const gp::list::HostList* const>) { return std::string(" notes"); };
  l.relay_card_back = [](ho::Host&, std::span<const ho::CardPlan* const> plans, std::optional<ho::RelayFetchList>&) {
    note(std::format("relay_card_back {}", plans.size()));
  };
  l.relay_hand_back = [](std::span<const ho::Declared> back) {
    usize ranges = 0;
    for (const auto& d : back) ranges += d.second.size();
    note(std::format("hand_back {} {}", back.size(), ranges));
  };
  l.read_backs = [](const gp::list::HostList& h) { note(std::format("read_backs {}", num(&h))); };
  l.release = [](const ho::Flight& f) { note(std::format("release {}", f.number)); };
  l.layers_landed = [](std::vector<gp::cardzones::Layer>&, usize, gp::cardzones::Sending) {};
  l.landed = [](usize q, const gp::list::HostList& h, gp::cardzones::Sending) {
    note(std::format("landed {} {}", q, num(&h)));
  };
  l.card_done = [](ho::CardPlan p) { note(std::format("card_done {}", p.sent_as)); };
  l.write = [](const gp::queue::Written& what, usize at, usize bytes) {
    note(std::format("write {:#x} {} {}", at, what.value, bytes));
  };
  l.settle_late_signal = [](gp::fence::FenceRef, u64 v) { note(std::format("settle {}", v)); };
  l.presents_landed = [](u64 last) { note(std::format("presents {}", last)); };
  l.bury = [](u64 last) { note(std::format("bury {}", last)); };
  l.in_air_changed = [](std::span<const sh::Range> w, std::span<const std::tuple<usize, usize, usize>> c) {
    note(std::format("in_air {} {}", w.size(), c.size()));
  };
  l.working = [](bool on) {
    note(std::format("working {}", on ? 1 : 0));
    return !on;
  };
  l.stood = [](u64) { note("stood"); };
  l.card_merge = [](sh::Shadow&, usize at, std::span<const u8> gpu, std::vector<u8>&) -> usize {
    note(std::format("merge {:#x} {} first {}", at, gpu.size(), gpu.empty() ? -1 : int{gpu[0]}));
    return gpu.size();
  };
  ho::set_relay_land_calls(l);
}

sh::ShadowRef copy_of(u64 start, u64 len) {
  auto s = std::make_shared<sh::Shadow>();
  s->buffer = ref(0x52);
  s->start = start;
  s->len = len;
  return s;
}

}  // namespace

TEST(gpu_host_relayland_lands_in_order) {
  const Saved saved;
  stand_tables();
  g_removed = false;
  const sh::ShadowRef copy = copy_of(0x10000, 0x1000);
  std::vector<ho::Late> items;
  {
    ho::Flight f;
    f.number = 9;
    f.queue = 1;
    f.lists = taken({0x40, 0x41}, {1, 0});
    ho::CardPlan p;
    p.sent_as = 4;
    f.card = std::move(p);
    f.back.emplace_back(copy, std::vector<sh::Range>{{0x10000, 0x10100}});
    items.emplace_back(std::move(f));
  }
  {
    ho::LateWrite w;
    w.address = 0x2000;
    w.what.value = 5;
    w.bytes = 8;
    items.emplace_back(std::move(w));
  }
  {
    ho::LateSignal s;
    s.value = 3;
    items.emplace_back(std::move(s));
  }
  {
    // One flight still in the air after this landing.
    ho::Flight air;
    air.number = 10;
    air.lists = taken({0x42}, {0});
    air.back.emplace_back(copy, std::vector<sh::Range>{{0x10200, 0x10300}});
    air.backs.emplace_back(0x10280, 0x10400);
    const std::lock_guard lock(ho::line_mutex());
    ho::line_locked().line.emplace_back(std::move(air));
    ho::line_locked().settling = true;
  }
  ho::Host host;
  std::optional<ho::RelayFetchList> fetch;
  g_log.clear();
  ho::relay_land(host, std::move(items), fetch);
  CHECK(g_log ==
        "enter\nrelay_card_back 1\nhand_back 1 1\nrelease 9\nread_backs 65\nlanded 1 65\nread_backs 64\nlanded 1 64\n"
        "card_done 4\nwrite 0x2000 5 8\nsettle 3\npresents 9\nlog_messages\nin_air 1 2\nbury 9\nleave\n");
  CHECK(ho::retirement().finished.load() == 9);
  {
    const std::lock_guard lock(ho::line_mutex());
    const ho::Line& line = ho::line_locked();
    CHECK(!line.settling && line.poke && line.lists == 1);
    CHECK((line.landed.size() == 1 && line.landed[0].second.order() == std::vector<usize>{1, 0}));
    CHECK(line.written.size() == 1 && line.written[0] == sh::Range(0x10200, 0x10400));
    CHECK(line.by_copy.size() == 2);
  }
}

TEST(gpu_host_relayland_removed_device_fails) {
  const Saved saved;
  stand_tables();
  g_removed = true;
  std::vector<ho::Late> items;
  ho::Flight f;
  f.number = 3;
  f.lists = taken({0x40, 0x41, 0x42}, {2, 0});
  items.emplace_back(std::move(f));
  ho::Host host;
  std::optional<ho::RelayFetchList> fetch;
  g_log.clear();
  ho::relay_land(host, std::move(items), fetch);
  g_removed = false;
  CHECK(g_log ==
        "enter\nsay_flights 1 landing at the removal\n"
        "fail host GPU device removed after 1 submissions sent ahead of 2 lists data 2 notes\nleave\n");
}

TEST(gpu_host_relayland_removed_fence_precedes_device_reason) {
  const Saved saved;
  stand_tables();
  ho::Flight f;
  f.lists = taken({0x40}, {0});
  std::vector<ho::Late> items;
  items.emplace_back(std::move(f));
  ho::Host host;
  std::optional<ho::RelayFetchList> fetch;
  g_removed = false;
  g_log.clear();
  ho::relay_land(host, std::move(items), fetch, true);
  CHECK(g_log ==
        "enter\nsay_flights 1 landing at the removal\n"
        "fail host GPU device removed after 1 submissions sent ahead of 1 lists data 1 notes\nleave\n");
}

TEST(gpu_host_relayland_card_back_restores_worker_before_failure) {
  for (int fault = 0; fault < 3; ++fault) {
    const Saved saved;
    stand_tables();
    auto b = ho::relay_back_calls();
    if (fault == 0) b.wait_card = [](void*, const char*) { return ~u32{0}; };
    if (fault == 1) b.completed = [](ID3D12Fence*) { return g_armed - 1; };
    if (fault == 2) b.completed = [](ID3D12Fence*) { return ~u64{0}; };
    ho::set_relay_back_calls(b);
    g_mapped.assign(0x10000, 0xaa);
    {
      auto& slot = ho::card_work();
      const std::lock_guard lock(slot.mu);
      slot.work.emplace();
    }
    ho::CardPlan plan;
    ho::CardRange r;
    r.shadow = copy_of(0x10000, 0x10000);
    r.span = r.shadow->card_run(0, 0x10000);
    plan.ranges.push_back(std::move(r));
    ho::Host host;
    std::array<u64, 2> submitted{3, 1};
    std::set<std::tuple<usize, usize, usize>> seen;
    g_log.clear();
    ho::card_back(host, plan, submitted, seen);
    CHECK(g_log.contains("working 0\n"));
    CHECK(g_log.contains("stood\nworking 1\nfail what shaders wrote"));
    CHECK(!g_log.contains("opening ") && !g_log.contains("merge "));
  }
}

TEST(gpu_host_relayland_card_back_fetches_once) {
  const Saved saved;
  stand_tables();
  g_mapped.assign(0x20000, 0xaa);
  std::array<u32, 2> differs{0, 1};  // piece 1 flagged
  {
    ho::CardWork w;
    w.differs = ho::Mapped{ho::Held<ID3D12Resource>(), reinterpret_cast<usize>(differs.data()), 8};
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    slot.work = std::move(w);
  }
  const sh::ShadowRef copy = copy_of(0x10000, 0x20000);
  ho::CardPlan plan;
  {
    ho::CardRange r;
    r.shadow = copy;
    r.span = copy->card_run(0, 0x20000);
    r.at = 0;
    r.compared = true;
    r.declared = {0x10000, 0x30000};
    plan.ranges.push_back(std::move(r));
  }
  ho::Host host;
  host.fences = {reinterpret_cast<void*>(usize{4}), reinterpret_cast<void*>(usize{5})};
  host.queues = {reinterpret_cast<void*>(usize{7}), reinterpret_cast<void*>(usize{8})};
  std::array<u64, 2> submitted{3, 1};
  std::set<std::tuple<usize, usize, usize>> seen;
  const u64 copied = ho::report_counters().copy_back[1].exchange(0);
  g_log.clear();
  ho::card_back(host, plan, submitted, seen);
  CHECK(g_log ==
        "shared_buffer 16777216\ncopy 0 65536 65536\nexecute\ncard_sent 0\nsignal 0 4\non 4\nworking 0\n"
        "wait a submission waited for at once\nstood\nworking 1\nopening 1\nmerge 0x10000 65536 first 170\n");
  CHECK(submitted[0] == 4 && seen.size() == 1);
  CHECK(ho::report_counters().copy_back[1].exchange(0) == 65536);
  // Seen already: nothing fetched, no wait.
  g_log.clear();
  ho::card_back(host, plan, submitted, seen);
  CHECK(g_log.empty() && submitted[0] == 4);
  ho::report_counters().copy_back[1].store(copied);
  host.fences = {};  // numbers, not the Host's to let go
  host.queues = {};
}

TEST(gpu_host_relayland_defaults_and_hooks) {
  const ho::RelayLandCalls real = ho::real_relay_land_calls();
  ho::Host host;
  std::array<u64, 2> submitted{0, 0};
  const auto signalled = real.signal(host, submitted, 0);
  CHECK(!signalled && signalled.error().code() == static_cast<i32>(0x80004001u) && submitted[0] == 0);
  CHECK(real.removal_data(host, {}).empty());
  real.phase(true);
  real.phase(false);
  real.log_messages(host);
  // fill_relay_hooks installs relay landing, readback and the device check for mip creation.
  const ho::LandCalls land = ho::land_calls();
  const gp::mips::MipsHooks mips = gp::mips::mips_hooks();
  ho::fill_relay_hooks();
  CHECK(ho::land_calls().relay_land != nullptr && gp::mips::mips_hooks().host_read_now != nullptr);
  CHECK(gp::mips::mips_hooks().host_can_premake != nullptr);
  CHECK(ho::land_calls().warn == land.warn && ho::land_calls().fail == land.fail);
  CHECK(gp::mips::mips_hooks().cardmem_figures == mips.cardmem_figures);
  {
    const NoHost unavailable;
    const auto& hooks = gp::mips::mips_hooks();
    CHECK(hooks.host_can_premake && !hooks.host_can_premake());
    std::vector<u8> out;
    CHECK(hooks.host_read_now && !hooks.host_read_now(nullptr, {}, 0, &out));
  }
  ho::set_land_calls(land);
  gp::mips::set_mips_hooks(mips);
}
