// host.rs's Host::submit (gpu/host_submit.h), on stand-in calls: a submission sent ahead comes back with the
// submission lock held, each write counted from its list's group, closed ranges gathered per pair of copies; one
// waited for is counted finished, its read-backs land before its writes, and what it retired is buried with the lock
// let go; one that could not be sent fails and lets the lock go; fill_submit_hooks sets only ExecuteCalls::submit.
// Every table is put back.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_submit.h"
#include "larp/gpu/async_route.h"

#include <cstdlib>
#include <format>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_retire.h"

using namespace larp;
namespace gp = larp::gpu;
namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;

namespace {

using HostList = gp::list::HostList;
using Runs = ho::SubmitCalls::Runs;

std::string g_log;
ho::Host* g_host = nullptr;
bool g_bad = false;
void note(const std::string& s) {
  g_log += s;
  g_log += '\n';
}
usize id(const void* p) { return reinterpret_cast<usize>(p); }
sh::ShadowRef copy_at(usize v) { return sh::ShadowRef(std::shared_ptr<void>(), reinterpret_cast<sh::Shadow*>(v)); }

struct Saved {
  ho::SubmitCalls calls = ho::submit_calls();
  ho::ExecuteCalls execute = ho::execute_calls();
  u64 finished = ho::retirement().finished.load();
  ~Saved() {
    ho::set_submit_calls(calls);
    ho::set_execute_calls(execute);
    ho::retirement().finished.store(finished);
  }
};

// Every entry answers with nothing to do; the ones the tests look at note themselves.
void stand_tables() {
  ho::SubmitCalls k;
  k.sweep = [](ho::Host&, bool) {};
  k.settle = [](ho::Host&, std::array<u64, 2>&, usize why) { note(std::format("settle {}", why)); };
  k.title_ordered = [](ho::Host&, usize, std::array<u64, 2>) { return u64{0}; };
  k.graphics_lists = [](ho::Host&, const ho::Touch&, u64) {};
  k.compute_lists = [](ho::Host&, const ho::Touch&, u64, u64, bool) {};
  k.compute_lists_no_flights = [](ho::Host&, u64, bool) {};
  k.behind_fetch = [](ho::Host&) {};
  k.working = [](bool) { return false; };
  k.stood = [](u64) {};
  k.submitting = [](u64, usize) {};
  k.bury = [](u64) {
    const bool free = g_host->submitted.lock.try_lock();
    if (free) g_host->submitted.lock.unlock();
    note(std::format("bury, lock free {}", free ? 1 : 0));
  };
  k.plan_card_order = [](Runs) {};
  k.recheck_plan = [] { return false; };
  k.late_blocked = [](Runs) { return std::optional<usize>(); };
  k.blocked_by = [](std::span<const std::pair<usize, usize>>, std::span<const std::tuple<usize, usize, usize>>,
                    Runs) { return std::optional<usize>(); };
  k.stale_under_flights = [](Runs) { return false; };
  k.flying = [] { return false; };
  k.relay_wait = [](usize, const std::function<bool(const ho::Line&)>&) {};
  k.late = [] { return false; };
  k.order = [](ho::Host&, usize, u64, usize) { return false; };
  k.sends_signal = [](ho::Host&, std::array<u64, 2>&, bool) {};
  k.has_flights = [](ho::Host&, usize, u64) { return false; };
  k.one_queue = [] { return false; };
  k.send_groups = [](ho::Host&, std::array<u64, 2>&, usize, std::span<ID3D12CommandList* const> lists,
                     std::span<const usize> ends) -> std::expected<std::pair<std::vector<u64>, u64>, ho::WinError> {
    note(std::format("groups {} of {}", ends.size(), lists.size()));
    std::vector<u64> marks;
    for (usize i = 0; i < ends.size(); ++i) marks.push_back(20 + i);
    return std::pair{std::move(marks), u64{30}};
  };
  k.send_lists = [](ho::Host&, std::array<u64, 2>&, usize,
                    std::span<ID3D12CommandList* const> lists) -> std::expected<u64, ho::WinError> {
    note(std::format("lists {}", lists.size()));
    if (g_bad) return std::unexpected(ho::error_from_hresult(static_cast<i32>(0x8007'0057)));
    return u64{5};
  };
  k.object_send = k.texture_send = k.pieces_send = k.small_send = k.small_and_heap_send = [](ho::Host&, u64) {};
  k.signal_copies = [](ho::Host&) {};
  k.behind_copies = k.card_sent = [](ho::Host&, usize) {};
  k.sync_list = [](ho::Host&, u64) -> ID3D12CommandList* { return nullptr; };
  k.card_results_low = [] { return false; };
  k.card_before = [](ho::Host&, std::span<const ho::Declared>, bool) { return std::optional<ho::CardPlan>(); };
  k.card_done = [](ho::CardPlan) {};
  k.card_back = [](ho::Host&, const ho::CardPlan&, std::array<u64, 2>&) {};
  k.declared_writes = [](Runs) { return std::vector<ho::Declared>(); };
  k.hand_back = [](std::span<const ho::Declared>) { note("hand_back"); };
  k.read_backs = [](const HostList& l) { note(std::format("read_backs {}", id(&l))); };
  k.touch_of = [](Runs, const ho::CardPlan*, const gp::list::PreludeNotes&, u64) { return ho::Touch{}; };
  k.removal_data = [](const ho::Host&, Runs) { return std::string(); };
  k.log_messages = [](const ho::Host&) {};
  k.last_notes = [](Runs) { return std::string(); };
  k.list_of = [](const HostList& l) { return reinterpret_cast<ID3D12CommandList*>(id(&l) + 100); };
  k.repeat = [](const HostList&) { return gp::list::Repeat{}; };
  k.is_title = [](const HostList&) { return true; };
  k.released = [](const HostList& l) { return id(&l) == 3; };
  k.skippable = [](const HostList&) { return false; };
  k.ends_at_write = [](const HostList& l) { return id(&l) == 1; };
  k.layouts_submitted = [](const HostList&) {};
  k.take_hudless = [](const HostList&) { return u64{0}; };
  k.run_deferred = [](const HostList&, ho::Batch&) { return true; };
  k.flush = [](ho::Batch&) {};
  k.prelude = [](const HostList&, gp::list::PreludeNotes&) -> ID3D12CommandList* { return nullptr; };
  k.refreshes = [](const HostList&, const std::function<void(const sh::Shadow&, usize, usize)>&) {};
  k.backs = [](const HostList& l) {
    ho::Back b;
    b.dst = id(&l) * 0x1000;
    b.rows = {16, 3, 64};
    return std::vector<ho::Back>{b};
  };
  k.writes = [](const HostList& l) {
    ho::DeferredWrite w;
    w.dst = id(&l);
    w.bytes = 8;
    return std::vector<ho::DeferredWrite>{w};
  };
  k.card_closed = [](const HostList&) {
    std::vector<std::tuple<sh::ShadowRef, usize, usize, sh::ShadowRef>> out;
    out.emplace_back(copy_at(1), 0x100, 0x20, copy_at(2));
    return out;
  };
  k.take_open_uses = [](const HostList&) { return std::vector<gp::bufobj::ObjectRef>(); };
  k.pipelines = [](const HostList&) { return std::set<std::string, std::less<>>(); };
  k.unwatched = [](const sh::Shadow&) { return false; };
  k.preparing = k.relay_fetched = k.heapfeed_send = k.hudless_submitted = k.sent_at_submission = [](u64) {};
  k.take_snapshots = k.ask_once_end = k.make_waiting = k.slotfree_send = k.sparse_send = k.layers_unread = k.skipped =
      [] {};
  k.object_written = [](const gp::bufobj::ObjectRef&) { return gp::bufobj::Closed::BeforeUse; };
  k.owned_sends_waiting = k.heapfeed_queued = k.pix_capturing = k.opt_skip_untouched_lists = k.opt_copy_batch =
      [] { return false; };
  k.ask_once = [](std::span<const std::pair<usize, usize>>) {};
  k.layers_before = [](usize, usize) {};
  k.discard = [](const HostList&) {};
  k.layers_sent = [](usize, usize) { return std::vector<gp::cardzones::Layer>(); };
  k.sent_at = [] { return gp::cardzones::Sending{}; };
  k.copyback_behind = [](Runs, u64, std::vector<usize>&) -> ID3D12CommandList* { return nullptr; };
  k.in_class = [](const gp::bufobj::Object&) { return false; };
  k.lock_event = [](const gp::bufobj::Object&) {};
  k.write = [](const gp::queue::Written&, usize at, usize bytes) { note(std::format("write {} {}", at, bytes)); };
  k.set_event = [](ho::Host&, u64 value) -> std::expected<void, ho::WinError> {
    note(std::format("event {}", value));
    return {};
  };
  k.wait_event = [](ho::Host&) -> std::expected<u64, ho::WinError> {
    note("wait");
    return u64{5};
  };
  k.removed = [](ho::Host&) { return false; };
  k.now_us = [] { return u64{0}; };
  k.say = [](bool, std::string_view) {};
  // (It returns: submit comes back with none.)
  k.fail = [](std::string what) { note("fail " + what.substr(0, 24)); };
  ho::set_submit_calls(k);
}

std::vector<const HostList*> lists(usize n) {
  std::vector<const HostList*> out;
  for (usize i = 1; i <= n; ++i) out.push_back(reinterpret_cast<const HostList*>(i));
  return out;
}

bool lock_free(ho::Host& host) {
  const bool free = host.submitted.lock.try_lock();
  if (free) host.submitted.lock.unlock();
  return free;
}

}  // namespace

TEST(gpu_host_submit_sent_ahead) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  g_host = &host;
  g_log.clear();
  const std::vector<const HostList*> runs = lists(3);
  {
    ho::Submitted got = ho::submit(host, runs, true, false, 0, {});
    // The first list ends a group; the third was given back and does not run.
    CHECK(g_log == "groups 1 of 2\n");
    CHECK(got.has_value());
    CHECK(got->first.owns_lock());
    const ho::Sent& s = got->second;
    CHECK(s.queue == 0 && s.fence == 30 && s.touch.has_value() && !s.card.has_value());
    CHECK(s.writes.size() == 3 && s.writes[0].fence == 20 && s.writes[1].fence == 30 && s.writes[2].fence == 30);
    // The same range of the same two copies, from three lists: once.
    CHECK(s.closed.size() == 1 && s.closed[0].ranges.size() == 1);
    CHECK(s.closed[0].ranges[0] == sh::Range(0x100, 0x120));
    CHECK(s.backs.size() == 3 && s.backs[0] == sh::Range(0x1000, 0x1000 + 2 * 64 + 16));
  }
  CHECK(lock_free(host));
  g_host = nullptr;
}

TEST(gpu_host_submit_single_queue_preserves_fences) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  g_host = &host;
  auto k = ho::submit_calls();
  if (std::getenv("LARP_TEST_SHARED_ROUTE")) {
    k.one_queue = ho::real_submit_calls().one_queue;
    REQUIRE(k.one_queue && k.one_queue());
  } else {
    k.one_queue = [] { return true; };
  }
  k.order = [](ho::Host&, usize, u64, usize) { note("order"); return false; };
  k.has_flights = [](ho::Host&, usize, u64) { note("flights"); return false; };
  k.behind_copies = [](ho::Host&, usize) { note("copies"); };
  ho::set_submit_calls(k);
  const auto runs = lists(3);
  for (int mode : {0, 1, 2}) {
    g_log.clear();
    host.submitted.value[1] = mode == 1 ? 7 : 0;
    auto got = ho::submit(host, runs, true, false, 0, {0, mode == 2 ? 7u : 0u});
    REQUIRE(got.has_value());
    const auto& s = got->second;
    CHECK(s.touch.has_value() == (mode != 0));
    CHECK(s.queue == 0 && s.fence == 30);
    CHECK(s.writes.size() == 3 && s.writes[0].fence == 20 && s.writes[1].fence == 30 && s.writes[2].fence == 30);
    CHECK(g_log == (mode == 0 ? "copies\ngroups 1 of 2\n" : "order\nflights\ncopies\ngroups 1 of 2\n"));
  }
  g_host = nullptr;
}

TEST(gpu_host_submit_waited_for) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  g_host = &host;
  g_log.clear();
  const std::vector<const HostList*> runs = lists(2);
  ho::retirement().finished.store(0);
  CHECK(!ho::submit(host, runs, false, false, 1, {}).has_value());
  CHECK(g_log ==
        "settle 2\nlists 2\nevent 5\nwait\nhand_back\nread_backs 1\nwrite 1 8\nread_backs 2\nwrite 2 8\n"
        "bury, lock free 1\n");
  CHECK(ho::retirement().finished.load() == ho::retirement().started.load());
  g_host = nullptr;
}

TEST(gpu_host_submit_uncertain_wait_never_publishes_completion) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  g_host = &host;
  const auto runs = lists(1);
  const auto base = ho::submit_calls();
  const u64 before = ho::started();
  ho::retirement().finished.store(before);
  auto check_failure = [&](ho::SubmitCalls k, const char* expected) {
    k.fail = [](std::string what) {
      if (what.starts_with("waiting for graphics fence 5 failed")) note("wait failed");
      else if (what.starts_with("graphics fence event woke at 4")) note("early");
      else if (what.starts_with("host GPU device removed")) note("removed");
      else note("unexpected failure");
    };
    k.removal_data = [](const ho::Host&, Runs) {
      note("removal data");
      return std::string{};
    };
    ho::set_submit_calls(k);
    g_log.clear();
    CHECK(!ho::submit(host, runs, false, false, 0, {}).has_value());
    CHECK(g_log == std::string("settle 2\nlists 1\nevent 5\nwait\n") + expected);
    CHECK(ho::finished() == before && lock_free(host));
  };
  auto k = base;
  k.wait_event = [](ho::Host&) -> std::expected<u64, ho::WinError> {
    note("wait");
    return std::unexpected(ho::error_from_hresult(-1));
  };
  check_failure(k, "wait failed\n");
  k.wait_event = [](ho::Host&) -> std::expected<u64, ho::WinError> {
    note("wait");
    return u64{4};
  };
  check_failure(k, "early\n");
  k.wait_event = [](ho::Host&) -> std::expected<u64, ho::WinError> {
    note("wait");
    return ~u64{0};
  };
  check_failure(k, "removal data\nremoved\n");
  k = base;
  k.removed = [](ho::Host&) { return true; };
  check_failure(k, "removal data\nremoved\n");
  ho::retirement().started.store(before);
  g_host = nullptr;
}

TEST(gpu_host_submit_not_sent) {
  const Saved saved;
  stand_tables();
  ho::Host host;
  g_host = &host;
  g_log.clear();
  g_bad = true;
  const std::vector<const HostList*> runs = lists(1);
  CHECK(!ho::submit(host, runs, false, false, 0, {}).has_value());
  g_bad = false;
  CHECK(g_log == "settle 2\nlists 1\nfail a synchronous submission\n");
  CHECK(lock_free(host));
  g_host = nullptr;
}

TEST(gpu_host_submit_fill_hooks) {
  const Saved saved;
  const auto order = ho::execute_calls().order;
  ho::fill_submit_hooks();
  CHECK(ho::execute_calls().submit == &ho::submit);
  CHECK(ho::execute_calls().order == order);
}

TEST(gpu_host_submit_compute_groups) {
  // Exhaust all placements of inserted DIRECT lists and all cuts for six
  // lists. Test both explicit nulls and omitted trailing mirrors.
  constexpr usize n = 6;
  for (usize mask = 0; mask < (1u << n); ++mask) {
    for (usize cuts = 0; cuts < (1u << (n - 1)); ++cuts) {
      std::vector<ID3D12CommandList*> originals, mirrors;
      std::vector<usize> ends{0};
      for (usize i = 0; i < n; ++i) {
        originals.push_back(reinterpret_cast<ID3D12CommandList*>(1 + i));
        mirrors.push_back((mask >> i) & 1 ? reinterpret_cast<ID3D12CommandList*>(11 + i) : nullptr);
        if ((cuts >> i) & 1) {
          ends.push_back(i + 1);
          ends.push_back(i + 1);
        }
      }
      auto full = originals;
      gp::async_lane::select_groups(full, mirrors, ends);
      while (!mirrors.empty() && !mirrors.back()) mirrors.pop_back();
      auto trimmed = originals;
      gp::async_lane::select_groups(trimmed, mirrors, ends);
      CHECK(full == trimmed);
      for (usize i = 0; i < n; ++i) {
        usize lo = i, hi = i;
        while (lo && !((cuts >> (lo - 1)) & 1)) --lo;
        while (hi + 1 < n && !((cuts >> hi) & 1)) ++hi;
        const usize group = ((usize{2} << hi) - (usize{1} << lo));
        CHECK(id(full[i]) == ((mask & group) == group ? 11 : 1) + i);
      }
    }
  }
}
