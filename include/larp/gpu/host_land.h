// host.rs's threads of the line of flights (gpu-host-14b; host.rs 7099-7201 lander, late_helper, late_threads,
// relay_wait, 7203-7287 RelayFetch, relay_worker): the lander resets the host lists of landed flights, the helper looks
// at what queues hold after a landing, the relay lands flights as soon as the card has run them, and relay_wait has a
// caller wait for the line until something is true of it. Beside them, not the Rust's: the copy feeder, which sends
// the fed heap's copies between submissions (host_sends.h's feed_copies).
//
// Not here: Host::relay_land (gpu-host-16b; a LandCalls entry until then); copystat's own_thread (diagnostics only);
// the profiler zone of the helper.
//
// Differences from the Rust: every call outside this file (frame_thread, stall::doing and the drop of its Noted,
// list::recycle, queue::release_held, queues::settled, the threads' start, the log, fail, host(), shadow::wide_behind,
// CreateEventW, the host fences' GetCompletedValue and SetEventOnCompletion with wait_card, the sleep, relay_land) is a
// `LandCalls` entry; each thread's loop is a step function called forever (lander_step, late_helper_step,
// relay_step), so that a step can be tested; host.rs 7203's RelayFetch is RelayFetchList here (host_cardwork.h's
// RelayFetch is RELAY_FETCH). late_threads starts nothing until fill_land_hooks() has been called (host-21's
// install), and once it has started them it does not again.
#pragma once

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_plan.h"

struct ID3D12Fence;
struct ID3D12Resource;

namespace larp::gpu::host {

// stall::Doing's places the threads note.
inline constexpr u32 kDoingIdle = 1;
inline constexpr u32 kDoingLineWait = 8;

// What the relay fetches card copies' pieces with: a list, a fence and an event of its own (the host's are behind the
// submission lock), and the memory the pieces come down to (host.rs's RelayFetch).
struct RelayFetchList {
  Prelude list;
  Held<ID3D12Fence> fence;
  void* event = nullptr;
  // The last value signalled on `fence`.
  u64 sent = 0;
  // Buffer, mapping, bytes.
  struct Mapping {
    Held<ID3D12Resource> buffer;
    usize mapping = 0;
    u64 bytes = 0;
  };
  std::optional<Mapping> buffer;
};

// What the threads call outside host_land.cpp. Unset: the real ones.
struct LandCalls {
  // host::frame_thread.
  void (*frame_thread)() = nullptr;
  // stall::doing(what, arg) and the drop of the Noted it gives.
  void (*stall_doing)(u32 what, u64 arg) = nullptr;
  void (*stall_done)() = nullptr;
  // list::recycle of a landed flight's lists.
  void (*recycle)(queue::Taken taken) = nullptr;
  // queue::release_held(false, Releaser::Helper).
  void (*release_held)() = nullptr;
  // queues::settled.
  void (*queues_settled)() = nullptr;
  // A thread named `name` running `run`, left to run: "" if it started, else why not.
  std::string (*spawn)(const char* name, void (*run)()) = nullptr;
  // tracing::warn! and tracing::debug!, module larp_gpu::host.
  void (*warn)(std::string_view text) = nullptr;
  void (*debug)(std::string_view text) = nullptr;
  // host::fail (the real one does not return).
  void (*fail)(std::string what) = nullptr;
  // host().is_some().
  bool (*host_there)() = nullptr;
  // shadow::wide_behind.
  void (*wide_behind)() = nullptr;
  // CreateEventW(None, false, false, None) (null: none).
  void* (*create_event)() = nullptr;
  // The host fence of `queue`: GetCompletedValue.
  u64 (*completed)(usize queue) = nullptr;
  // Return the wait_card status, or no status if SetEventOnCompletion failed before waiting.
  std::optional<u32> (*wait_fence)(usize queue, u64 target, void* event) = nullptr;
  // std::thread::sleep.
  void (*sleep_ms)(u64 ms) = nullptr;
  // Host::relay_land: lands `items` taken from the front of the line (gpu-host-16b's; the real one until then says
  // so once and lets the items go).
  // With fence_removed, every queued item is held for removal diagnostics only.
  void (*relay_land)(std::vector<Late> items, std::optional<RelayFetchList>& fetch, bool fence_removed) = nullptr;
  // perf_flags::opt_copy_feeder; the feeder's wait between rounds (kFeedEveryUs on a high-resolution timer of the
  // thread's own); one round of it (feed_copies on host(), where there is one).
  bool (*copy_feeder)() = nullptr;
  void (*feed_wait)() = nullptr;
  void (*feed_copies)() = nullptr;
};
[[nodiscard]] const LandCalls& land_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_land_calls(const LandCalls& calls) noexcept;
[[nodiscard]] LandCalls real_land_calls() noexcept;

// The lander: waits for landed flights, takes them all, resets their lists (list::recycle) and counts the longest
// time from a landing to its reset (LAND_STATS[1]). One step; lander() runs steps forever.
void lander_step();
[[noreturn]] void lander();

// The helper: waits until the line is poked, then looks at what queues hold. One step; late_helper() runs steps
// forever.
void late_helper_step();
[[noreturn]] void late_helper();

// Starts the helper, the lander and the relay, once (after fill_land_hooks(); before: nothing), and the copy feeder
// where LARP_OPT_COPY_FEEDER leaves it on. A thread that cannot start: the helper's and the feeder's said (without
// the feeder each submission sends the copies, as without the switch), the others' a failure.
void late_threads();

// Waits until `done` says so of the line, looked at each time flights have landed. Counted as a settle for `why`, and
// its time as waiting for the card. The caller may hold the submission lock: the relay never takes it.
void relay_wait(usize why, const std::function<bool(const Line&)>& done);

// The relay: as soon as the card has run the first flights of the line it takes them, with what follows them, and
// has them landed (relay_land); else it waits for the card, or for a flight. One step with the thread's event and
// fetch; relay_worker() makes those and runs steps forever (it returns at once without a host, or after fail).
void relay_step(void* event, std::optional<RelayFetchList>& fetch);
void relay_worker();

// Microseconds between the copy feeder's rounds: a frame's copies go up in many small batches, and an idle round is
// one atomic load.
inline constexpr u64 kFeedEveryUs = 500;
// The copy feeder: waits, then sends what of the fed heap's copies it may (feed_copies). One step; copy_feeder()
// runs steps forever, as the relay (it returns at once without a host; a device lost ends the process at the
// failure of a send, its own or another thread's).
void copy_feeder_step();
void copy_feeder();

// Lets late_threads start the threads (host-21's install calls it; nothing else does).
void fill_land_hooks() noexcept;

namespace detail {
// Tests: whether late_threads may start threads, and whether it has; both set back.
void reset_land_threads_for_tests(bool allowed) noexcept;
}  // namespace detail

}  // namespace larp::gpu::host
