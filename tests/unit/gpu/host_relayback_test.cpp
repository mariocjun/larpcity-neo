// host.rs's relay fetches and read_now (gpu/host_relayback.h), on stand-in calls: a landing merged from the flights'
// slots with its tickets landed, a landing fetched the old way (the fetch mark set, the fetched bytes merged, the
// fetched mark given), a fetch with no list failing, and read_now reading back with its own list made once. Every table
// is put back; fake queues and objects are let go before the Host or the tables are.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_relayback.h"

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_pure.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;

namespace {

std::string g_log;
bool g_timing = false;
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

// The tables the tests change, saved and put back (the statics they filled let go first, through the no-op release).
struct Saved {
  ho::RelayCalls relay = ho::relay_calls();
  ho::RelayBackCalls back = ho::relay_back_calls();
  ho::FlightCalls flights = ho::flight_calls();
  ho::PlanCalls plan = ho::plan_calls();
  ~Saved() {
    {
      ho::CardWorkSlot& slot = ho::card_work();
      const std::lock_guard lock(slot.mu);
      slot.work.reset();
    }
    {
      ho::RelayFetch& r = ho::relay_fetch();
      const std::lock_guard lock(r.mu);
      r.mark.reset();
    }
    ho::detail::reset_read_now_for_tests();
    ho::set_relay_calls(relay);
    ho::set_relay_back_calls(back);
    ho::set_flight_calls(flights);
    ho::set_plan_calls(plan);
  }
};

void stand_tables(bool timing) {
  g_timing = timing;
  ho::FlightCalls f;
  f.timing_on = [] { return g_timing; };
  ho::set_flight_calls(f);
  ho::PlanCalls p;
  p.release = [](void*) {};
  ho::set_plan_calls(p);
  ho::RelayCalls r;
  r.own_pair = [](ho::Host&) -> std::optional<ho::Prelude> {
    note("own_pair");
    return ho::Prelude{ho::Held<ID3D12CommandAllocator>(fake<ID3D12CommandAllocator>(0x60)),
                       ho::Held<ID3D12GraphicsCommandList>(fake<ID3D12GraphicsCommandList>(0x61))};
  };
  r.card_sent = [](ho::Host&, usize q) { note(std::format("card_sent {}", q)); };
  r.order = [](ho::Host&, usize q, u64 v, usize why) {
    note(std::format("order {} {} {}", q, v, why));
    return false;
  };
  r.shared_buffer = [](ho::Host&, gpu::hostmem::Pool, u64 size) -> std::optional<ho::MappedBuffer> {
    note(std::format("shared_buffer {}", size));
    return ho::MappedBuffer{fake<ID3D12Resource>(0x70), g_mapped.data()};
  };
  r.fail = [](std::string what) { note("fail " + what); };
  r.warn = [](std::string_view text) { note(std::format("warn {}", text)); };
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
  b.create_fence = [](ID3D12Device*) -> std::expected<ID3D12Fence*, ho::WinError> {
    note("fence");
    return fake<ID3D12Fence>(0x80);
  };
  b.create_event = []() -> std::expected<void*, ho::WinError> { return reinterpret_cast<void*>(usize{0x81}); };
  b.signal = [](void*, ID3D12Fence*, u64 v) -> std::expected<void, ho::WinError> {
    note(std::format("signal {}", v));
    return {};
  };
  b.set_event_on_completion = [](ID3D12Fence*, u64, void*) -> std::expected<void, ho::WinError> { return {}; };
  b.wait_card = [](void*, const char* what) -> u32 {
    note(std::format("wait {}", what));
    return 0;
  };
  b.wait_readback = [](ID3D12Fence* fence, u64 value, void* event, u32) {
    const auto& calls = ho::relay_back_calls();
    auto armed = calls.set_event_on_completion(fence, value, event);
    if (armed) calls.wait_card(event, "a mip level read back");
    return armed;
  };
  // These stand-ins execute immediately. Delayed and removed fences have dedicated unit cases.
  b.completed = [](ID3D12Fence*) { return ~u64{0} - 1; };
  b.read_back_buffer = [](ho::Host&, gpu::hostmem::Pool, u64) { return fake<ID3D12Resource>(0x90); };
  b.copy_texture_region = [](ID3D12GraphicsCommandList*, ID3D12Resource*, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT&,
                             ID3D12Resource*, u32 sub) { note(std::format("copytex {}", sub)); };
  b.map = [](ID3D12Resource*, u64) -> std::expected<const u8*, ho::WinError> { return g_mapped.data(); };
  b.unmap = [](ID3D12Resource*) {};
  b.add_ref = [](void*) {};
  b.now_us = []() -> u64 { return 0; };
  b.opening = [](sh::Shadow&, std::span<const sh::Range> pieces) { note(std::format("opening {}", pieces.size())); };
  b.card_merge_relay = [](sh::Shadow&, usize at, std::span<const u8> gpu, u64 after, std::vector<u8>&) -> usize {
    note(std::format("merge {:#x} {} {} first {}", at, gpu.size(), after, gpu.empty() ? -1 : int{gpu[0]}));
    return gpu.size();
  };
  b.relay_fetched = [](u64 n) { note(std::format("fetched {}", n)); };
  ho::set_relay_back_calls(b);
}

sh::ShadowRef copy_of(u64 start, u64 len) {
  auto s = std::make_shared<sh::Shadow>();
  s->buffer = ref(0x52);
  s->start = start;
  s->len = len;
  return s;
}

// A plan of one compared range over pieces 0..2 of `copy`, its first piece's dword at 0.
ho::CardPlan plan_of(const sh::ShadowRef& copy, u64 sent_as, u32 landed) {
  ho::CardPlan p;
  ho::CardRange r;
  r.shadow = copy;
  r.span = copy->card_run(0, 0x20000);
  r.at = 0;
  r.compared = true;
  p.ranges.push_back(std::move(r));
  p.sent_as = sent_as;
  p.inflight = true;
  p.inflight_landed = landed;
  return p;
}

}  // namespace

TEST(gpu_host_relayback_inflight_from_slots) {
  const Saved saved;
  stand_tables(false);  // late: the fetch inside flights
  g_mapped.assign(4 * static_cast<usize>(ho::INFLIGHT_SLOT), 0);
  for (usize i = 0; i < g_mapped.size(); ++i) g_mapped[i] = static_cast<u8>(i / ho::INFLIGHT_SLOT + 1);
  std::array<u32, 2> differs{1, 0};          // piece 0 flagged, piece 1 not
  std::array<u32, 3> table{2, 10, 11};       // counter, then piece 0's ticket 10 (slot 10 % 4 = 2)
  {
    ho::CardWork w;
    w.differs = ho::Mapped{ho::Held<ID3D12Resource>(), reinterpret_cast<usize>(differs.data()), 8};
    ho::CardInflight in;
    in.table = ho::Mapped{ho::Held<ID3D12Resource>(), reinterpret_cast<usize>(table.data()), 12};
    in.fetched = ho::MappedAs<u32>{ho::Held<ID3D12Resource>(), reinterpret_cast<usize>(g_mapped.data()), 4};
    in.landed = 9;
    w.inflight = std::move(in);
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    slot.work = std::move(w);
  }
  const sh::ShadowRef copy = copy_of(0x10000, 0x20000);
  const ho::CardPlan plan = plan_of(copy, 4, 9);
  const ho::CardPlan* plans[] = {&plan};
  ho::Host host;
  std::optional<ho::RelayFetchList> fetch;
  g_log.clear();
  ho::relay_card_back(host, plans, fetch);
  // Piece 0 merged from slot 2, nothing fetched, the mark at the plan's send; ticket 10 landed.
  CHECK(g_log == "merge 0x0 65536 4 first 3\nfetched 4\n");
  CHECK(!fetch.has_value());
  ho::CardWorkSlot& slot = ho::card_work();
  const std::lock_guard lock(slot.mu);
  CHECK(slot.work->inflight->landed == 12);  // raised over both compared pieces' tickets (10, 11)
}

TEST(gpu_host_relayback_old_way_fetch) {
  const Saved saved;
  stand_tables(true);  // not late: the fetch after the flight
  g_mapped.assign(0x20000, 0);
  for (usize i = 0; i < g_mapped.size(); ++i) g_mapped[i] = static_cast<u8>(i >> 16 ? 0xbb : 0xaa);
  std::array<u32, 2> differs{0, 1};  // piece 1 flagged
  {
    ho::CardWork w;
    w.differs = ho::Mapped{ho::Held<ID3D12Resource>(), reinterpret_cast<usize>(differs.data()), 8};
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    slot.work = std::move(w);
  }
  {
    ho::QueueOrder& q = ho::queue_order();
    const std::lock_guard lock(q.mu);
    q.count = 7;
  }
  const sh::ShadowRef copy = copy_of(0x10000, 0x20000);
  const ho::CardPlan plan = plan_of(copy, 3, 0);
  const ho::CardPlan* plans[] = {&plan};
  ho::Host host;
  host.queues = {reinterpret_cast<void*>(usize{7}), reinterpret_cast<void*>(usize{8})};
  host.signalled[1].store(5);
  std::optional<ho::RelayFetchList> fetch;
  g_log.clear();
  ho::relay_card_back(host, plans, fetch);
  host.queues = {};  // numbers, not the Host's to let go
  CHECK(g_log ==
        "own_pair\nfence\nshared_buffer 16777216\ncopy 0 65536 65536\norder 0 5 2\nexecute\nsignal 1\ncard_sent 0\n"
        "wait the relay's fetch\nopening 1\nmerge 0x10000 65536 7 first 170\nfetched 7\n");
  CHECK(fetch.has_value() && fetch->sent == 1 && fetch->buffer && fetch->buffer->bytes == (u64{16} << 20));
  {
    ho::RelayFetch& r = ho::relay_fetch();
    const std::lock_guard lock(r.mu);
    CHECK(r.mark && r.mark->value == 1 && r.mark->told == 0);
  }
  // A second landing with the fetch in hand: no new list or buffer.
  g_log.clear();
  ho::relay_card_back(host, plans, fetch);
  CHECK(g_log.find("own_pair") == std::string::npos && g_log.find("shared_buffer") == std::string::npos);
  CHECK(fetch->sent == 2);
  fetch.reset();
}

TEST(gpu_host_relayback_requires_a_completed_fetch) {
  for (int fault = 0; fault < 3; ++fault) {
    const Saved saved;
    stand_tables(true);
    auto b = ho::relay_back_calls();
    if (fault == 0) b.wait_card = [](void*, const char*) { return ~u32{0}; };
    if (fault == 1) b.completed = [](ID3D12Fence*) { return u64{0}; };
    if (fault == 2) b.completed = [](ID3D12Fence*) { return ~u64{0}; };
    ho::set_relay_back_calls(b);
    g_mapped.assign(0x20000, 0xaa);
    {
      auto& slot = ho::card_work();
      const std::lock_guard lock(slot.mu);
      slot.work.emplace();
    }
    const auto plan = plan_of(copy_of(0x10000, 0x20000), 1, 0);
    const ho::CardPlan* plans[] = {&plan};
    ho::Host host;
    std::optional<ho::RelayFetchList> fetch;
    g_log.clear();
    ho::relay_card_back(host, plans, fetch);
    CHECK(fetch && fetch->sent == 1 && fetch->buffer);
    CHECK(g_log.contains("fail what shaders wrote"));
    CHECK(g_log.contains(fault == 0   ? "fetch wait failed with status 0xffffffff"
                         : fault == 1 ? "fetch fence reached 0 of 1"
                                      : "fetch fence reported device removal"));
    CHECK(!g_log.contains("opening ") && !g_log.contains("merge ") && !g_log.contains("\nfetched "));
  }
}

TEST(gpu_host_relayback_no_list_fails) {
  const Saved saved;
  stand_tables(true);
  ho::RelayCalls r = ho::relay_calls();
  r.own_pair = [](ho::Host&) -> std::optional<ho::Prelude> { return std::nullopt; };
  ho::set_relay_calls(r);
  std::array<u32, 2> differs{1, 1};
  {
    ho::CardWork w;
    w.differs = ho::Mapped{ho::Held<ID3D12Resource>(), reinterpret_cast<usize>(differs.data()), 8};
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    slot.work = std::move(w);
  }
  const sh::ShadowRef copy = copy_of(0x10000, 0x20000);
  const ho::CardPlan plan = plan_of(copy, 1, 0);
  const ho::CardPlan* plans[] = {&plan};
  ho::Host host;
  std::optional<ho::RelayFetchList> fetch;
  g_log.clear();
  ho::relay_card_back(host, plans, fetch);
  CHECK(g_log == "fail no list, fence or event to fetch what shaders wrote to the card's memory\n");
}

TEST(gpu_host_relayback_read_now) {
  const Saved saved;
  stand_tables(true);
  ho::detail::reset_read_now_for_tests();
  g_mapped.assign(16, 0);
  for (usize i = 0; i < g_mapped.size(); ++i) g_mapped[i] = static_cast<u8>(i * 3);
  ho::Host host;
  host.queues = {reinterpret_cast<void*>(usize{7}), reinterpret_cast<void*>(usize{8})};
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
  const std::pair<u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT> parts[] = {{2, fp}, {3, fp}};
  g_log.clear();
  const auto first = ho::read_now(host, fake<ID3D12Resource>(0x95), parts, 16);
  const auto second = ho::read_now(host, fake<ID3D12Resource>(0x95), parts, 8);
  host.queues = {};  // numbers, not the Host's to let go
  CHECK(first && first->size() == 16 && (*first)[5] == 15);
  CHECK(second && second->size() == 8);
  // The list, fence and event made once; the fence's values go on.
  CHECK(g_log ==
        "own_pair\nfence\ncopytex 2\ncopytex 3\nexecute\nsignal 1\ncard_sent 0\nwait a mip level read back\n"
        "copytex 2\ncopytex 3\nexecute\nsignal 2\ncard_sent 0\nwait a mip level read back\n");
}

TEST(gpu_host_read_now_holds_both_resources_until_the_private_fence_completes) {
  const Saved saved;
  stand_tables(true);
  auto p = ho::plan_calls();
  p.release = [](void* obj) {
    if (obj == fake<ID3D12Resource>(0x90)) note("release destination");
    if (obj == fake<ID3D12Resource>(0x95)) note("release source");
  };
  ho::set_plan_calls(p);
  auto r = ho::relay_calls();
  r.allocator_reset = [](ID3D12CommandAllocator*) -> std::expected<void, ho::WinError> {
    note("reset");
    return {};
  };
  ho::set_relay_calls(r);
  auto base = ho::relay_back_calls();
  base.add_ref = [](void* obj) {
    CHECK(obj == fake<ID3D12Resource>(0x95));
    note("retain source");
  };
  base.map = [](ID3D12Resource*, u64) -> std::expected<const u8*, ho::WinError> {
    note("map");
    return g_mapped.data();
  };
  ho::Host host;
  g_mapped.assign(8, 7);
  const std::pair<u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT> parts[] = {{0, {}}};
  const auto read = [&] { return ho::read_now(host, fake<ID3D12Resource>(0x95), parts, 8); };
  enum class Fault { Signal, Arm, Wait, Early, Removed };
  for (const auto fault : {Fault::Signal, Fault::Arm, Fault::Wait, Fault::Early, Fault::Removed}) {
    ho::detail::reset_read_now_for_tests();
    auto b = base;
    b.completed = [](ID3D12Fence*) { return u64{0}; };
    if (fault == Fault::Signal) {
      b.signal = [](void*, ID3D12Fence*, u64) -> std::expected<void, ho::WinError> {
        note("signal failed");
        return std::unexpected(ho::error_from_hresult(-1));
      };
    } else if (fault == Fault::Arm) {
      b.set_event_on_completion = [](ID3D12Fence*, u64, void*) -> std::expected<void, ho::WinError> {
        note("arm failed");
        return std::unexpected(ho::error_from_hresult(-1));
      };
    } else if (fault == Fault::Wait) {
      b.wait_readback = [](ID3D12Fence*, u64, void*, u32 ms) -> std::expected<void, ho::WinError> {
        CHECK(ms == 2'000);
        note("wait failed");
        return std::unexpected(ho::error_from_hresult(-1));
      };
    } else if (fault == Fault::Removed) {
      b.completed = [](ID3D12Fence*) { return ~u64{0}; };
    }
    ho::set_relay_back_calls(b);
    g_log.clear();
    CHECK(!read());
    CHECK(g_log.find("retain source\nexecute\n") != std::string::npos);
    CHECK(g_log.find("release ") == std::string::npos && g_log.find("map") == std::string::npos);
    if (fault == Fault::Removed) {
      CHECK(g_log.find("fail host GPU device removed") != std::string::npos);
      continue;
    }
    CHECK(g_log.find("warn mips: readbacks paused") != std::string::npos);
    g_log.clear();
    CHECK(!read());
    CHECK(g_log.empty());  // No allocation, reset, mapping, release or second wait.
    if (fault == Fault::Signal) continue;  // There may never be a marker to observe.

    // A later read observes completion before returning either resource or resetting the allocator.
    ho::set_relay_back_calls(base);
    const auto next = read();
    CHECK(next && next->size() == 8 && next->front() == 7);
    CHECK(g_log.starts_with("release source\nrelease destination\nreset\n"));
    CHECK(g_log.find("signal 2\n") != std::string::npos);
    CHECK(g_log.ends_with("release source\nmap\nrelease destination\n"));
  }
}

TEST(gpu_host_read_now_failure_before_execute_allows_reuse) {
  const Saved saved;
  stand_tables(true);
  ho::detail::reset_read_now_for_tests();
  const auto original = ho::relay_calls();
  auto bad = original;
  bad.close = [](ID3D12GraphicsCommandList*) -> std::expected<void, ho::WinError> {
    return std::unexpected(ho::error_from_hresult(-1));
  };
  ho::set_relay_calls(bad);
  auto b = ho::relay_back_calls();
  b.completed = [](ID3D12Fence*) { note("poll"); return u64{0}; };
  ho::set_relay_back_calls(b);
  ho::Host host;
  const std::pair<u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT> parts[] = {{0, {}}};
  g_log.clear();
  CHECK(!ho::read_now(host, fake<ID3D12Resource>(0x95), parts, 8));
  CHECK(g_log.find("poll") == std::string::npos && g_log.find("execute") == std::string::npos);
  ho::set_relay_calls(original);
  g_log.clear();
  CHECK(!ho::read_now(host, fake<ID3D12Resource>(0x95), parts, 8));
  CHECK(g_log.find("execute\nsignal 2\n") != std::string::npos);
}
