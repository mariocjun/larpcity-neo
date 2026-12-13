// host.rs's submissions up to Host::submit (gpu/host_execute.h); every outside call through ExecuteCalls.
// shadow_copy.h first: <windows.h> (host_cardwork.h's) defines `small`.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_execute.h"

#include <algorithm>
#include <format>
#include <memory>
#include <mutex>
#include <new>
#include <tuple>

#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/queues.h"
#include "larp/gpu/async_route.h"
#include "larp/gpu/submitzones.h"

namespace larp::gpu::host {

namespace {

Submitted no_submit(Host&, std::span<const list::HostList* const>, bool, bool, usize, std::array<u64, 2>) {
  return std::nullopt;
}

ExecuteCalls filled(const ExecuteCalls& calls) {
  const ExecuteCalls real = real_execute_calls();
  ExecuteCalls r = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(r.submit, &no_submit);
  fill(r.order, real.order);
  fill(r.flights, real.flights);
  fill(r.send_lists, real.send_lists);
  fill(r.across, real.across);
  fill(r.card_sent, real.card_sent);
  fill(r.object_send, real.object_send);
  fill(r.completed, real.completed);
  fill(r.retain, real.retain);
  fill(r.wait, real.wait);
  fill(r.signal, real.signal);
  fill(r.execute, real.execute);
  fill(r.cast, real.cast);
  fill(r.let_go, real.let_go);
  fill(r.list_of, real.list_of);
  fill(r.hosts, real.hosts);
  fill(r.recycle, real.recycle);
  fill(r.late_threads, real.late_threads);
  fill(r.relay_wait, real.relay_wait);
  fill(r.late, real.late);
  fill(r.in_air_changed, real.in_air_changed);
  fill(r.flying, real.flying);
  fill(r.working, real.working);
  fill(r.submitting, real.submitting);
  fill(r.finished, real.finished);
  fill(r.untold_textures, real.untold_textures);
  fill(r.behind, real.behind);
  fill(r.layers_sent, real.layers_sent);
  fill(r.sent_at, real.sent_at);
  fill(r.tick, real.tick);
  fill(r.now_ms, real.now_ms);
  fill(r.stage_sweep, real.stage_sweep);
  fill(r.save_lists_soon, real.save_lists_soon);
  fill(r.let_go_idle, real.let_go_idle);
  fill(r.shadow_trim, real.shadow_trim);
  fill(r.heapfeed_trim, real.heapfeed_trim);
  fill(r.submit_zone, real.submit_zone);
  fill(r.fail, real.fail);
  return r;
}

ExecuteCalls& table() {
  static ExecuteCalls calls = filled(ExecuteCalls{});
  return calls;
}

// Host::sweep's SWEPT and SWEEPING, sweep()'s LAST (the Rust's statics).
std::atomic<u64> g_swept{0};
std::atomic<bool> g_sweeping{false};
std::atomic<u64> g_last{0};

// AtomicU64::fetch_max: the value before.
u64 fetch_max(std::atomic<u64>& at, u64 v) {
  u64 seen = at.load(std::memory_order_relaxed);
  while (seen < v && !at.compare_exchange_weak(seen, v, std::memory_order_acq_rel, std::memory_order_relaxed)) {
  }
  return seen;
}

// Host::flights(of, floor, across(queue, t, ...)): none where flights does not call back.
std::optional<std::pair<u64, std::optional<Untold>>> across_flights(Host& host, usize of, usize queue, const Touch& t,
                                                                    u64 floor) {
  const ExecuteCalls& k = table();
  std::optional<std::pair<u64, std::optional<Untold>>> got;
  k.flights(host, of, floor,
            [&](std::span<const FlightAt> flights, u64 waited) { got = k.across(queue, t, flights, waited, floor); });
  return got;
}

}  // namespace

const ExecuteCalls& execute_calls() noexcept { return table(); }
void set_execute_calls(const ExecuteCalls& calls) noexcept { table() = filled(calls); }

std::optional<SweepGuard> try_enter_sweep(std::atomic<bool>& flag) noexcept {
  if (flag.exchange(true, std::memory_order_acquire)) return std::nullopt;
  return SweepGuard(flag);
}

void execute(Host& host, std::span<const list::HostList* const> runs) {
  (void)table().submit(host, runs, false, false, queues::kGraphics, {});
}

u64 title_ordered(Host& host, usize queue, std::array<u64, 2> after) {
  const u64 other = after[queues::other(queue)];
  return std::max(fetch_max(host.ordered[queue], other), other);
}

void graphics_lists(Host& host, const Touch& g, u64 floor) {
  const ExecuteCalls& k = table();
  const auto got = across_flights(host, queues::kCompute, queues::kGraphics, g, floor);
  if (!got) return;
  const auto& [shared, untold] = *got;
  k.order(host, queues::kGraphics, shared, queues::kWhyShared);
  if (untold) {
    const bool waited = k.order(host, queues::kGraphics, untold->latest, queues::kWhyUntold);
    k.untold_textures(queues::kGraphics, untold->found, waited);
  }
}

void compute_lists(Host& host, const Touch& c, u64 title, u64 floor, bool setup) {
  const ExecuteCalls& k = table();
  std::pair<u64, usize> need{title, queues::kWhyTitle};
  auto raise = [&need](u64 value, usize why) {
    if (value > need.first) need = {value, why};
  };
  if (setup) raise(host.signalled[queues::kGraphics].load(std::memory_order_acquire), queues::kWhySetup);
  raise(host.sends_at.load(std::memory_order_acquire), queues::kWhySend);
  std::array<u32, 2> found{};
  if (const auto got = across_flights(host, queues::kGraphics, queues::kCompute, c, floor)) {
    raise(got->first, queues::kWhyShared);
    if (got->second) {
      raise(got->second->latest, queues::kWhyUntold);
      found = got->second->found;
    }
  }
  const auto [value, why] = need;
  const bool waited = k.order(host, queues::kCompute, value, why) && why == queues::kWhyUntold;
  if (found != std::array<u32, 2>{}) k.untold_textures(queues::kCompute, found, waited);
}

void compute_lists_no_flights(Host& host, u64 title, bool setup) {
  std::pair<u64, usize> need{title, queues::kWhyTitle};
  auto raise = [&need](u64 value, usize why) {
    if (value > need.first) need = {value, why};
  };
  if (setup) raise(host.signalled[queues::kGraphics].load(std::memory_order_acquire), queues::kWhySetup);
  raise(host.sends_at.load(std::memory_order_acquire), queues::kWhySend);
  (void)table().order(host, queues::kCompute, need.first, need.second);
}

void behind_fetch(Host& host) {
  const ExecuteCalls& k = table();
  Held<ID3D12Fence> fence;
  u64 value = 0;
  {
    RelayFetch& r = relay_fetch();
    const std::lock_guard lock(r.mu);
    if (r.mark && r.mark->told < r.mark->value) {
      r.mark->told = r.mark->value;
      fence = Held<ID3D12Fence>(k.retain(r.mark->fence.get()));
      value = r.mark->value;
    }
  }
  if (fence.get() == nullptr) return;
  if (k.completed(fence.get()) >= value) return;
  if (const auto r = k.wait(submission_queue(host, queues::kCompute), fence.get(), value); !r) {
    k.fail(std::format("the compute queue could not be told to wait for the relay's fetch ({})", error_text(r.error())));
    return;
  }
  queues::waited(queues::kCompute, queues::kWhyFetch);
  k.behind(queues::kCompute, cardzones::kWaitFetch);
}

void execute_late(Host& host, queue::Taken lists, usize queue, std::array<u64, 2> after) {
  const ExecuteCalls& k = table();
  if (lists.order().empty()) {
    k.recycle(std::move(lists));
    return;
  }
  // The profiler's zones of what is done here around the submission.
  const auto zones = submitzones::enter(submitzones::Place::Join);
  k.late_threads();
  Submitted sent;
  {
    const std::vector<const list::HostList*> hosts = k.hosts(lists);
    std::vector<const list::HostList*> runs;
    runs.reserve(lists.order().size());
    for (const usize i : lists.order()) runs.push_back(hosts[i]);
    sent = k.submit(host, runs, true, false, queue, after);
  }
  if (!sent) {
    // (Not reached: a submission sent ahead always comes back.)
    k.recycle(std::move(lists));
    return;
  }
  Sent& s = sent->second;
  bool most = false;
  {
    const std::lock_guard lock(line_mutex());
    Line& line = line_locked();
    std::vector<ClosedRanges> closed;
    closed.reserve(s.closed.size());
    for (const Closed& c : s.closed) closed.push_back({reinterpret_cast<usize>(c.from.get()), c.ranges});
    const std::vector<std::tuple<usize, usize, usize>> in_line = closed_in_line(closed);
    std::vector<std::pair<usize, usize>> more;
    for (const auto& [shadow, ranges] : s.back) more.insert(more.end(), ranges.begin(), ranges.end());
    more.insert(more.end(), s.backs.begin(), s.backs.end());
    for (const auto& [owner, a, b] : in_line) more.emplace_back(a, b);
    join_ranges(line.written, more);
    std::vector<std::tuple<usize, usize, usize>> by;
    for (const auto& [shadow, ranges] : s.back) {
      const usize owner = reinterpret_cast<usize>(shadow.get());
      for (const auto& [a, b] : ranges) by.emplace_back(owner, a, b);
    }
    for (const auto& [a, b] : s.backs) by.emplace_back(0, a, b);
    by.insert(by.end(), in_line.begin(), in_line.end());
    join_copy_ranges(line.by_copy, by);
    k.in_air_changed(line.written, line.by_copy);
    line.lists += lists.order().size();
    Flight f;
    f.number = s.number;
    f.queue = s.queue;
    f.fence = s.fence;
    f.lists = std::move(lists);
    f.card = std::move(s.card);
    f.back = std::move(s.back);
    f.closed = std::move(s.closed);
    f.backs = std::move(s.backs);
    f.touch = std::move(s.touch);
    f.layers = std::move(s.layers);
    f.sent_at = s.sent_at;
    line.line.emplace_back(std::move(f));
    for (LateWrite& w : s.writes) line.line.emplace_back(std::move(w));
    most = line.lists >= LATE_MOST;
  }
  late_stats()[0].fetch_add(1, std::memory_order_relaxed);
  relay_moved().notify_one();
  submitzones::to(submitzones::Place::Most);
  if (most) {
    // Until there are fewer, not until there are none.
    k.relay_wait(WHY_MOST, [](const Line& line) { return line.lists < LATE_MOST; });
  } else {
    line_moved().notify_one();
  }
  // (The lists of landed flights are reset by the lander, which each landing wakes.) The submission lock goes with
  // `sent`, before the zones.
  sent.reset();
}

std::expected<void, WinError> run_own(Host& host, ID3D12GraphicsCommandList* list, ID3D12Fence* fence, u64 value,
                                      OwnProgress* progress) {
  if (progress) *progress = {};
  const ExecuteCalls& k = table();
  const auto cast = k.cast(list);
  if (!cast) return std::unexpected(cast.error());
  std::unique_ptr<ID3D12CommandList, decltype(k.let_go)> acquired(*cast, k.let_go);
  ID3D12CommandList* const one[] = {acquired.get()};
  if (progress) progress->submitted = true;  // Execute can throw after the list reaches the queue.
  k.execute(host.queues[queues::kGraphics], one);
  acquired.reset();
  if (auto r = k.signal(host.queues[queues::kGraphics], fence, value); !r) return r;
  // This list already has a working completion marker. A failure of the
  // separate timing clock must never schedule a second signal for it.
  try {
    k.card_sent(host, queues::kGraphics);
  } catch (const std::bad_alloc&) {
    if (progress) progress->clock_failed = true;
  }
  return {};
}

u64 execute_own(Host& host, const list::HostList& list, std::span<const usize> textures) {
  const ExecuteCalls& k = table();
  k.late_threads();
  sweep(host, true);
  ActiveGuard active = enter_submit_guard();
  std::unique_lock submitted(host.submitted.lock);
  const bool was_working = k.working(true);
  k.submitting(1, 1);
  const u64 number = std::move(active).advance_started();
  queues::submitted(queues::kGraphics);
  k.object_send(host, number);
  const u64 from = host.submitted.value[queues::kGraphics];
  auto touch = std::make_unique<Touch>();
  touch->from = from;
  // The first compute submission may arrive while this present is still in flight.
  // It needs all the plane transitions even when there is no earlier compute work to wait for.
  for (const usize key : textures) touch->textures.insert_or_assign(key, TexUse{.write = false, .bracket = true});
  if (host.signalled[queues::kCompute].load(std::memory_order_acquire) > 0) graphics_lists(host, *touch, 0);
  std::expected<u64, WinError> fence{0};
  k.submit_zone([&] {
    const auto cast = k.cast(k.list_of(list));
    ID3D12CommandList* const one[] = {cast ? *cast : nullptr};
    fence = k.send_lists(host, host.submitted.value, queues::kGraphics, one);
    if (cast) k.let_go(*cast);
  });
  k.card_sent(host, queues::kGraphics);
  if (!fence) {
    k.fail(std::format("the present's copy could not be sent and followed by a signal ({})", error_text(fence.error())));
    return number;
  }
  std::vector<cardzones::Layer> layers = k.layers_sent(1, queues::kGraphics);
  const cardzones::Sending sent_at = k.sent_at();
  k.submitting(0, 0);
  k.working(was_working);
  {
    const std::lock_guard lock(line_mutex());
    Line& line = line_locked();
    line.lists += 1;
    Flight f;
    f.number = number;
    f.queue = queues::kGraphics;
    f.fence = *fence;
    f.touch = FlightTouch::ready(std::move(touch));
    f.layers = std::move(layers);
    f.sent_at = sent_at;
    line.line.emplace_back(std::move(f));
  }
  late_stats()[0].fetch_add(1, std::memory_order_relaxed);
  line_moved().notify_one();
  relay_moved().notify_one();
  submitted.unlock();
  return number;
}

void sweep(Host& /*host*/, bool late) {
  const ExecuteCalls& k = table();
  k.tick();
  const bool behind = late && k.flying();
  // Before this submission counts as started: what the sweep lets go of is named by no list. When flights stay in
  // the air beyond SWEEP_SETTLE_MS the sweep runs without draining the card (stage::sweep and shadow::let_go_idle
  // guard what is in flight). Outside the submission lock; a sweep under way on another thread is not waited for.
  const u64 now = k.now_ms();
  if (should_sweep_before_submit(behind, now, g_swept.load(std::memory_order_relaxed))) {
    if (const auto guard = try_enter_sweep(g_sweeping)) {
      sweep();
      g_swept.store(k.now_ms(), std::memory_order_relaxed);
    }
  }
}

void sweep() {
  const ExecuteCalls& k = table();
  k.tick();
  // Staged views, every few frames.
  k.stage_sweep();
  const u64 now = k.now_ms();
  u64 last = g_last.load(std::memory_order_relaxed);
  if (now < last + 1000 || !g_last.compare_exchange_strong(last, now, std::memory_order_relaxed)) return;
  k.save_lists_soon();
  k.let_go_idle();
  const u64 finished = k.finished();
  k.shadow_trim(finished, now);
  k.heapfeed_trim(finished, now);
}

void settle(Host& /*host*/, std::array<u64, 2>& /*submitted*/, usize why) {
  const ExecuteCalls& k = table();
  if (!k.late()) return;
  k.relay_wait(why, [](const Line& line) { return line.line.empty() && !line.settling; });
}

namespace detail {
void reset_sweep_for_tests() noexcept {
  g_swept.store(0);
  g_sweeping.store(false);
  g_last.store(0);
}
}  // namespace detail

}  // namespace larp::gpu::host
