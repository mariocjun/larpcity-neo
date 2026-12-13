// host.rs's threads of the line of flights (gpu-host-14b; see host_land.h).
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_land.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <format>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_late.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_sends.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/list.h"
#include "larp/gpu/perf_flags.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/queues.h"
#include "larp/gpu/submitzones.h"
// After shadow_copy.h and shadow_lookup.h: the <windows.h> it brings defines `small`.
#include "larp/gpu/host_cardwork.h"

namespace larp::gpu::host {

namespace {

LandCalls g_calls = real_land_calls();

const LandCalls& c() noexcept { return g_calls; }

constexpr auto kRelaxed = std::memory_order_relaxed;

std::mutex g_threads_mu;
bool g_threads_allowed = false;
bool g_threads_started = false;

u64 us_since(std::chrono::steady_clock::time_point at) {
  return static_cast<u64>(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - at).count());
}

void fetch_max(std::atomic<u64>& a, u64 v) {
  u64 was = a.load(kRelaxed);
  while (was < v && !a.compare_exchange_weak(was, v, kRelaxed)) {
  }
}

// stall::doing's Noted: done when it goes.
struct Noted {
  Noted(u32 what, u64 arg) { c().stall_doing(what, arg); }
  ~Noted() { c().stall_done(); }
  Noted(const Noted&) = delete;
  Noted& operator=(const Noted&) = delete;
};

}  // namespace

const LandCalls& land_calls() noexcept { return g_calls; }

void set_land_calls(const LandCalls& calls) noexcept {
  const LandCalls real = real_land_calls();
  g_calls = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(g_calls.frame_thread, real.frame_thread);
  fill(g_calls.stall_doing, real.stall_doing);
  fill(g_calls.stall_done, real.stall_done);
  fill(g_calls.recycle, real.recycle);
  fill(g_calls.release_held, real.release_held);
  fill(g_calls.queues_settled, real.queues_settled);
  fill(g_calls.spawn, real.spawn);
  fill(g_calls.warn, real.warn);
  fill(g_calls.debug, real.debug);
  fill(g_calls.fail, real.fail);
  fill(g_calls.host_there, real.host_there);
  fill(g_calls.wide_behind, real.wide_behind);
  fill(g_calls.create_event, real.create_event);
  fill(g_calls.completed, real.completed);
  fill(g_calls.wait_fence, real.wait_fence);
  fill(g_calls.sleep_ms, real.sleep_ms);
  fill(g_calls.relay_land, real.relay_land);
  fill(g_calls.copy_feeder, real.copy_feeder);
  fill(g_calls.feed_wait, real.feed_wait);
  fill(g_calls.feed_copies, real.feed_copies);
}

LandCalls real_land_calls() noexcept {
  LandCalls r;
  r.frame_thread = [] { frame_thread(); };
  // stall is not ported: its notes are the stall watch's, which is not there yet (as host_memory's wait_card).
  r.stall_doing = [](u32, u64) {};
  r.stall_done = [] {};
  r.recycle = [](queue::Taken taken) { list::recycle(std::move(taken)); };
  r.release_held = [] { queue::release_held(false, queue::Releaser::Helper); };
  r.queues_settled = [] { queues::settled(); };
  r.spawn = [](const char* name, void (*run)()) -> std::string {
    try {
      std::thread t([name, run] {
        // SetThreadDescription: the name the Rust's Builder gives.
        std::wstring wide(name, name + std::char_traits<char>::length(name));
        SetThreadDescription(GetCurrentThread(), wide.c_str());
        run();
      });
      t.detach();
      return {};
    } catch (const std::system_error& e) {
      return e.what();
    }
  };
  r.warn = [](std::string_view text) { log_text(Level::Warn, "larp_gpu::host", text); };
  r.debug = [](std::string_view text) { log_text(Level::Debug, "larp_gpu::host", text); };
  r.fail = [](std::string what) { host::fail(std::move(what)); };
  r.host_there = [] { return host() != nullptr; };
  r.wide_behind = [] { shadow::wide_behind(); };
  r.create_event = []() -> void* { return CreateEventW(nullptr, FALSE, FALSE, nullptr); };
  r.completed = [](usize queue) -> u64 {
    Host* h = host();
    return static_cast<ID3D12Fence*>(h->fences[queue])->GetCompletedValue();
  };
  r.wait_fence = [](usize queue, u64 target, void* event) -> std::optional<u32> {
    Host* h = host();
    if (FAILED(static_cast<ID3D12Fence*>(h->fences[queue])->SetEventOnCompletion(target, event))) return std::nullopt;
    return wait_card(event, "the relay");
  };
  r.sleep_ms = [](u64 ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
  r.relay_land = [](std::vector<Late> items, std::optional<RelayFetchList>&, bool fence_removed) {
    if (fence_removed) host::fail("host GPU device removed at the relay fence");
    // Host::relay_land is gpu-host-16b's; nothing starts the relay before host-21's install.
    static std::once_flag said;
    std::call_once(said, [] {
      log_text(Level::Error, "larp_gpu::host", "submissions: flights to land, and no Host::relay_land yet");
    });
    items.clear();
  };
  r.copy_feeder = [] { return perf_flags::opt_copy_feeder(); };
  r.feed_wait = [] {
    // One timer for the thread, made at its first wait (queue_win.cpp's sleep_for makes one a call);
    // CREATE_WAITABLE_TIMER_HIGH_RESOLUTION.
    thread_local const HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, 0x2, TIMER_ALL_ACCESS);
    if (timer != nullptr) {
      LARGE_INTEGER due;
      due.QuadPart = -static_cast<LONGLONG>(kFeedEveryUs * 10);
      const bool waited = SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE) != 0 &&
                          WaitForSingleObject(timer, INFINITE) == WAIT_OBJECT_0;
      if (waited) return;
    }
    Sleep(1);
  };
  r.feed_copies = [] {
    if (Host* h = host_if_initialized()) (void)feed_copies(*h);
  };
  return r;
}

void lander_step() {
  std::vector<std::pair<std::chrono::steady_clock::time_point, queue::Taken>> landed;
  {
    std::unique_lock lock(line_mutex());
    while (line_locked().landed.empty()) {
      const Noted noted(kDoingIdle, 0);
      line_landed().wait(lock);
    }
    landed = std::move(line_locked().landed);
    line_locked().landed.clear();
  }
  const auto zones = submitzones::enter(submitzones::Place::Land);
  for (auto& [at, taken] : landed) {
    c().recycle(std::move(taken));
    fetch_max(land_stats()[1], us_since(at));
  }
}

void lander() {
  c().frame_thread();
  for (;;) lander_step();
}

void late_helper_step() {
  {
    std::unique_lock lock(line_mutex());
    while (!line_locked().poke) {
      const Noted noted(kDoingIdle, 0);
      line_moved().wait(lock);
    }
    line_locked().poke = false;
  }
  c().release_held();
}

void late_helper() {
  c().frame_thread();
  for (;;) late_helper_step();
}

void late_threads() {
  std::lock_guard lock(g_threads_mu);
  if (!g_threads_allowed || g_threads_started) return;
  g_threads_started = true;
  if (const std::string e = c().spawn("larp-late-wait", late_helper); !e.empty()) {
    c().warn(std::format("submissions: no thread to look at what queues hold once flights land error={}", e));
  }
  // Without it landed lists would never come back for reuse.
  if (const std::string e = c().spawn("larp-land", lander); !e.empty()) {
    c().fail(std::format("no thread to reset the lists of landed submissions: {}", e));
    return;
  }
  c().debug("submissions: sent to the card without a wait for each, landed by a thread of their own");
  // Without it nothing would ever land.
  if (const std::string e = c().spawn("larp-relay", relay_worker); !e.empty()) {
    c().fail(std::format("no thread to land submissions sent ahead: {}", e));
    return;
  }
  // Without it each submission sends the fed heap's copies itself, inside the title's ExecuteCommandLists.
  if (c().copy_feeder()) {
    if (const std::string e = c().spawn("larp-copy-feed", copy_feeder); !e.empty()) {
      c().warn(std::format("submissions: no thread to send the fed heap's copies between submissions error={}", e));
    }
  }
}

void relay_wait(usize why, const std::function<bool(const Line&)>& done) {
  std::unique_lock lock(line_mutex());
  if (done(line_locked())) return;
  late_stats()[1].fetch_add(1, kRelaxed);
  late_stats()[why].fetch_add(1, kRelaxed);
  const bool compute = std::ranges::any_of(line_locked().line, [](const Late& item) {
    const Flight* f = std::get_if<Flight>(&item);
    return f != nullptr && f->queue == queues::kCompute;
  });
  if (compute) c().queues_settled();
  const bool was_working = working(false);
  const auto waiting = std::chrono::steady_clock::now();
  const u64 waiting_us = now_us();
  {
    const auto zone = submitzones::within(submitzones::Kind::Landings);
    {
      const Noted noted(kDoingLineWait, static_cast<u64>(why));
      while (!done(line_locked())) line_landed().wait(lock);
    }
    lock.unlock();
  }
  stood(waiting_us);
  working(was_working);
  const u64 us = us_since(waiting);
  late_stats()[12].fetch_add(us, kRelaxed);
  late_waited()[std::min<usize>(why, 10)].fetch_add(us, kRelaxed);
  report_counters().submission_us[1].fetch_add(us, kRelaxed);
}

void relay_step(void* event, std::optional<RelayFetchList>& fetch) {
  std::vector<Late> items;
  std::pair<usize, u64> target{queues::kGraphics, 0};
  bool land = false;
  bool fence_removed = false;
  {
    std::unique_lock lock(line_mutex());
    for (;;) {
      Line& line = line_locked();
      if (line.line.empty()) {
        const Noted noted(kDoingIdle, 0);
        relay_moved().wait(lock);
        continue;
      }
      std::vector<LineThing> fences;
      fences.reserve(line.line.size());
      for (const Late& l : line.line) {
        if (const Flight* f = std::get_if<Flight>(&l)) {
          fences.emplace_back(std::pair<usize, u64>{f->queue, f->fence});
        } else {
          fences.emplace_back(std::nullopt);
        }
      }
      const std::array<u64, 2> completed{c().completed(0), c().completed(1)};
      // UINT64_MAX means removal even if the other queue still reads as pending. Keep
      // every flight for the removal report and never use that value as a completed prefix.
      fence_removed = completed[0] == ~u64{0} || completed[1] == ~u64{0};
      const usize n = fence_removed ? line.line.size() : landable(fences, completed);
      if (n == 0) {
        // The first thing is a flight the card has not run.
        if (fences[0].has_value()) target = *fences[0];
        break;
      }
      line.settling = true;
      items.reserve(n);
      for (usize i = 0; i < n; ++i) items.push_back(std::move(line.line[i]));
      line.line.erase(line.line.begin(), line.line.begin() + static_cast<std::ptrdiff_t>(n));
      line.in_hand.clear();
      for (const Late& l : items) {
        if (const LateWrite* w = std::get_if<LateWrite>(&l)) line.in_hand.emplace_back(w->address, w->what, w->bytes);
      }
      land = true;
      break;
    }
  }
  if (land) {
    c().relay_land(std::move(items), fetch, fence_removed);
    return;
  }
  const auto waiting = std::chrono::steady_clock::now();
  // A wake only prompts another poll. Do not rearm a failed wait in a tight loop.
  const auto status = c().wait_fence(target.first, target.second, event);
  if (!status) {
    c().sleep_ms(1);
  } else if (*status != WAIT_OBJECT_0) {
    c().fail(std::format("relay wait for queue {} fence {} failed with status {:#x}", target.first, target.second,
                         *status));
    return;
  }
  card_counters().relay_stats[2].fetch_add(us_since(waiting), kRelaxed);
}

void relay_worker() {
  c().frame_thread();
  if (!c().host_there()) return;
  // Its merges spread over threads are counted apart from the submitting thread's refreshes and snapshots.
  c().wide_behind();
  void* event = c().create_event();
  if (event == nullptr) {
    c().fail("no event for the thread that lands submissions sent ahead");
    return;
  }
  std::optional<RelayFetchList> fetch;
  for (;;) relay_step(event, fetch);
}

void copy_feeder_step() {
  c().feed_wait();
  c().feed_copies();
}

void copy_feeder() {
  c().frame_thread();
  if (!c().host_there()) return;
  for (;;) copy_feeder_step();
}

void fill_land_hooks() noexcept {
  std::lock_guard lock(g_threads_mu);
  g_threads_allowed = true;
}

namespace detail {
void reset_land_threads_for_tests(bool allowed) noexcept {
  std::lock_guard lock(g_threads_mu);
  g_threads_allowed = allowed;
  g_threads_started = false;
}
}  // namespace detail

}  // namespace larp::gpu::host
