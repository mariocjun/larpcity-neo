// host.rs's submissions up to Host::submit (gpu/host_execute.h), on stand-in calls: title_ordered keeps the furthest
// value; should_sweep_before_submit and try_enter_sweep (patch 0104: a second sweep is skipped, the flag comes back);
// compute_lists waits once for the furthest reason; execute_late recycles lists with no order and otherwise joins the
// line with what the submission sent; fill_execute_hooks sets only its own entries. Every table is put back; fake
// queues are let go before the Host is.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_execute.h"

#include <format>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <variant>
#include <vector>

#include "check.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/queues.h"

using namespace larp;
namespace gp = larp::gpu;
namespace ho = larp::gpu::host;

namespace {

std::string g_log;
void note(const std::string& s) {
  g_log += s;
  g_log += '\n';
}

struct Saved {
  ho::ExecuteCalls calls = ho::execute_calls();
  ~Saved() {
    {
      const std::lock_guard lock(ho::line_mutex());
      ho::Line& line = ho::line_locked();
      line.line.clear();
      line.written.clear();
      line.by_copy.clear();
      line.lists = 0;
    }
    ho::set_execute_calls(calls);
  }
};

void stand_tables() {
  ho::ExecuteCalls k;
  k.order = [](ho::Host&, usize queue, u64 value, usize why) {
    note(std::format("order {} {} {}", queue, value, why));
    return true;
  };
  k.flights = [](ho::Host&, usize, u64, const std::function<void(std::span<const ho::FlightAt>, u64)>& f) {
    f({}, 0);
    return true;
  };
  k.across = [](usize, const ho::Touch&, std::span<const ho::FlightAt>, u64, u64) {
    return std::pair<u64, std::optional<ho::Untold>>{7, ho::Untold{.latest = 9, .found = {1, 0}}};
  };
  k.untold_textures = [](usize queue, std::array<u32, 2> found, bool waited) {
    note(std::format("untold {} {} {} {}", queue, found[0], found[1], waited ? 1 : 0));
  };
  k.recycle = [](gp::queue::Taken lists) { note(std::format("recycle {}", lists.order().size())); };
  k.hosts = [](const gp::queue::Taken&) { return std::vector<const gp::list::HostList*>(3, nullptr); };
  k.late_threads = [] {};
  k.in_air_changed = [](std::span<const gp::shadow::Range>, std::span<const std::tuple<usize, usize, usize>>) {};
  k.relay_wait = [](usize why, const std::function<bool(const ho::Line&)>&) { note(std::format("wait {}", why)); };
  k.submit = [](ho::Host& host, std::span<const gp::list::HostList* const> runs, bool late, bool, usize queue,
                std::array<u64, 2>) -> ho::Submitted {
    note(std::format("submit {} {} {}", runs.size(), late ? 1 : 0, queue));
    ho::Sent s;
    s.number = 4;
    s.queue = queue;
    s.fence = 11;
    s.backs = {{0x100, 0x180}};
    ho::LateWrite w;
    w.address = 0x40;
    s.writes.push_back(std::move(w));
    return std::pair{std::unique_lock(host.submitted.lock), std::move(s)};
  };
  ho::set_execute_calls(k);
}

}  // namespace

TEST(gpu_host_execute_title_ordered_and_sweep_guard) {
  ho::Host host;
  CHECK(ho::title_ordered(host, 0, {3, 5}) == 5);
  CHECK(ho::title_ordered(host, 0, {9, 2}) == 5 && host.ordered[0].load() == 5);
  CHECK(ho::title_ordered(host, 1, {6, 0}) == 6);
  CHECK(ho::should_sweep_before_submit(false, 0, 100));
  CHECK(!ho::should_sweep_before_submit(true, 100 + ho::SWEEP_SETTLE_MS, 100));
  CHECK(ho::should_sweep_before_submit(true, 101 + ho::SWEEP_SETTLE_MS, 100));
  std::atomic<bool> flag{false};
  {
    const auto first = ho::try_enter_sweep(flag);
    CHECK(first.has_value() && flag.load());
    CHECK(!ho::try_enter_sweep(flag).has_value());
  }
  // The guard let go gives the flag back; taken again, it holds it until it goes.
  CHECK(!flag.load());
  {
    const auto again = ho::try_enter_sweep(flag);
    CHECK(again.has_value() && flag.load());
  }
  CHECK(!flag.load());
}

TEST(gpu_host_execute_compute_lists_furthest) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  host.sends_at.store(8);
  g_log.clear();
  // title 2, sends 8, shared 7, untold 9: one wait for 9 (untold), waited.
  ho::compute_lists(host, ho::Touch{}, 2, 0, false);
  CHECK(g_log == "order 1 9 3\nuntold 1 1 0 1\n");
  g_log.clear();
  ho::compute_lists_no_flights(host, 2, false);
  CHECK(g_log == "order 1 8 2\n");
}

TEST(gpu_host_execute_present_before_first_compute_keeps_plane_transitions) {
  const Saved saved;
  ho::Host host;
  gp::list::HostList list;
  ho::ExecuteCalls k;
  k.late_threads = [] {};
  k.tick = [] {};
  k.flying = [] { return true; };
  k.now_ms = [] { return u64{0}; };  // Skip the sweep.
  k.working = [](bool) { return false; };
  k.submitting = [](u64, usize) {};
  k.object_send = [](ho::Host&, u64) {};
  k.flights = [](ho::Host&, usize, u64, const std::function<void(std::span<const ho::FlightAt>, u64)>&) {
    note("unexpected scan");
    return false;
  };
  k.submit_zone = [](const std::function<void()>& run) { run(); };
  k.list_of = [](const gp::list::HostList&) -> ID3D12GraphicsCommandList* { return nullptr; };
  k.cast = [](ID3D12GraphicsCommandList*) -> std::expected<ID3D12CommandList*, ho::WinError> {
    return reinterpret_cast<ID3D12CommandList*>(usize{1});
  };
  k.let_go = [](ID3D12CommandList*) {};
  k.send_lists = [](ho::Host& h, std::array<u64, 2>& submitted, usize queue,
                    std::span<ID3D12CommandList* const>) -> std::expected<u64, ho::WinError> {
    const u64 value = ++submitted[queue];
    h.signalled[queue].store(value);
    return value;
  };
  k.card_sent = [](ho::Host&, usize) {};
  k.layers_sent = [](usize, usize) { return std::vector<gp::cardzones::Layer>{}; };
  k.sent_at = [] { return gp::cardzones::Sending{}; };
  ho::set_execute_calls(k);

  const usize planes[] = {100, 101, 100};
  host.submitted.value[gp::queues::kGraphics] = 7;
  const u64 started = ho::started();
  const u64 sent = ho::late_stats()[0].load();
  g_log.clear();
  const u64 number = ho::execute_own(host, list, planes);
  ho::retirement().started.store(started);
  ho::late_stats()[0].store(sent);
  CHECK(g_log.empty() && number == started + 1);
  const std::lock_guard lock(ho::line_mutex());
  const auto& line = ho::line_locked().line;
  REQUIRE(line.size() == 1);
  const auto* f = std::get_if<ho::Flight>(&line.front());
  REQUIRE(f && f->queue == gp::queues::kGraphics && f->fence == 8);
  const auto* touch = f->touch_ref();
  REQUIRE(touch && touch->from == 7 && touch->textures.size() == 2);
  const ho::FlightAt graphics[] = {{f->fence, touch}};
  for (const usize key : planes) {
    const auto it = touch->textures.find(key);
    REQUIRE(it != touch->textures.end());
    CHECK(it->second.bracket && !it->second.write);
    // Even a read must wait for the plane to return to its original layout.
    ho::Touch compute;
    compute.textures[key] = {};
    CHECK(ho::across(gp::queues::kCompute, compute, graphics, 0, 0).first == 8);
    compute.textures[key].write = true;
    CHECK(ho::across(gp::queues::kCompute, compute, graphics, 0, 0).first == 8);
  }
}

TEST(gpu_host_execute_late_joins_line) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  g_log.clear();
  ho::execute_late(host, gp::queue::Taken(nullptr, {}, nullptr), 0, {});
  CHECK(g_log == "recycle 0\n");
  g_log.clear();
  const u64 before = ho::late_stats()[0].load();
  ho::execute_late(host, gp::queue::Taken(nullptr, {2, 0}, nullptr), 1, {});
  CHECK(g_log == "submit 2 1 1\n");
  CHECK(ho::late_stats()[0].load() == before + 1);
  {
    const std::lock_guard lock(ho::line_mutex());
    const ho::Line& line = ho::line_locked();
    CHECK(line.lists == 2 && line.line.size() == 2);
    CHECK(std::holds_alternative<ho::Flight>(line.line[0]) && std::holds_alternative<ho::LateWrite>(line.line[1]));
    CHECK(std::get<ho::Flight>(line.line[0]).fence == 11 && std::get<ho::Flight>(line.line[0]).queue == 1);
    CHECK(line.written.size() == 1 && line.written[0] == gp::shadow::Range(0x100, 0x180));
  }
  CHECK(host.submitted.lock.try_lock());
  host.submitted.lock.unlock();
}

TEST(gpu_host_execute_fill_hooks) {
  const gp::queue::QueueHooks q = gp::queue::queue_hooks();
  const ho::ShowCalls show = ho::show_calls();
  const gp::dlssfg::DlssfgCalls fg = gp::dlssfg::dlssfg_calls();
  const ho::SettleCalls settle = ho::settle_calls();
  ho::fill_execute_hooks();
  CHECK(gp::queue::queue_hooks().host_execute_late != nullptr && gp::queue::queue_hooks().host_execute != nullptr);
  CHECK(gp::queue::queue_hooks().host_late_signal == q.host_late_signal);
  CHECK(ho::show_calls().execute_own != nullptr && ho::show_calls().native_output == show.native_output);
  CHECK(gp::dlssfg::dlssfg_calls().run_own != fg.run_own);
  CHECK(ho::settle_calls().settle != settle.settle && ho::settle_calls().holds_for == settle.holds_for);
  gp::queue::set_queue_hooks(q);
  ho::set_show_calls(show);
  gp::dlssfg::set_dlssfg_calls(fg);
  ho::set_settle_calls(settle);
}

TEST(gpu_host_run_own_reports_submission_even_when_the_signal_fails) {
  const Saved restore;
  ho::Host host;
  ho::ExecuteCalls k;
  g_log.clear();
  k.cast = [](ID3D12GraphicsCommandList*) -> std::expected<ID3D12CommandList*, ho::WinError> {
    return std::unexpected(ho::error_from_hresult(-1));
  };
  k.execute = [](void*, std::span<ID3D12CommandList* const>) { note("execute"); };
  k.let_go = [](ID3D12CommandList*) { note("release"); };
  k.signal = [](void*, ID3D12Fence*, u64) -> std::expected<void, ho::WinError> {
    note("failed signal");
    return std::unexpected(ho::error_from_hresult(-2));
  };
  k.card_sent = [](ho::Host&, usize) { note("sent"); };
  ho::set_execute_calls(k);
  ho::OwnProgress progress{true, true};
  CHECK(!ho::run_own(host, nullptr, nullptr, 1, &progress));
  CHECK(!progress.submitted && !progress.clock_failed && g_log.empty());
  k.cast = [](ID3D12GraphicsCommandList*) -> std::expected<ID3D12CommandList*, ho::WinError> {
    return reinterpret_cast<ID3D12CommandList*>(usize{1});
  };
  ho::set_execute_calls(k);
  CHECK(!ho::run_own(host, nullptr, nullptr, 1, &progress));
  CHECK(progress.submitted && !progress.clock_failed && g_log == "execute\nrelease\nfailed signal\n");
  k.signal = [](void*, ID3D12Fence*, u64) -> std::expected<void, ho::WinError> {
    note("signal");
    return {};
  };
  ho::set_execute_calls(k);
  g_log.clear();
  progress = {};
  CHECK(ho::run_own(host, nullptr, nullptr, 2, &progress).has_value());
  CHECK(progress.submitted && !progress.clock_failed && g_log == "execute\nrelease\nsignal\nsent\n");
  k.card_sent = [](ho::Host&, usize) {
    note("clock");
    throw std::bad_alloc{};
  };
  ho::set_execute_calls(k);
  g_log.clear();
  CHECK(ho::run_own(host, nullptr, nullptr, 3, &progress).has_value());
  CHECK(progress.submitted && progress.clock_failed && g_log == "execute\nrelease\nsignal\nclock\n");
  k.execute = [](void*, std::span<ID3D12CommandList* const>) {
    note("execute");
    throw std::bad_alloc{};
  };
  ho::set_execute_calls(k);
  g_log.clear();
  progress = {};
  bool failed = false;
  try {
    (void)ho::run_own(host, nullptr, nullptr, 4, &progress);
  } catch (const std::bad_alloc&) {
    failed = true;
  }
  CHECK(failed && progress.submitted && !progress.clock_failed && g_log == "execute\nrelease\n");
}
