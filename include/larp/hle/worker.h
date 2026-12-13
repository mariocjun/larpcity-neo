// What the audio services' workers share (hle/modules/apu, dsp, with
// LARP_AUDIO_DECODE_THREAD): how a caller that must not wait wakes a worker,
// and the figures that say what the move bought.
#pragma once

#include <atomic>

#include "larp/core/base.h"
#include "larp/core/platform.h"

namespace larp::hle {

// A worker's doorbell. The caller's side is one locked add and, only while
// the worker sleeps, one wake call: it never blocks. No wake-up is lost: the
// caller queues its item and then adds to `seq_` (a locked add, so the item
// is visible before the add is); the worker says it sleeps, reads `seq_`,
// looks at its queue once more and only then waits for `seq_` to move. An
// add before the worker's read is an item the worker's last look finds; an
// add after it ends the wait at once.
class Doorbell {
 public:
  // Caller: after queueing an item.
  void ring() noexcept {
    seq_.fetch_add(1, std::memory_order_seq_cst);
    if (asleep_.load(std::memory_order_seq_cst) != 0) thread::wake_one(seq_);
  }
  // Worker: before its last look at the queue; the value to wait on.
  [[nodiscard]] u32 about_to_sleep() noexcept {
    asleep_.store(1, std::memory_order_seq_cst);
    return seq_.load(std::memory_order_seq_cst);
  }
  // Worker: the last look found something.
  void awake() noexcept { asleep_.store(0, std::memory_order_seq_cst); }
  // Worker: sleeps until the next ring() after `seen`, or `timeout_ms`.
  void sleep(u32 seen, u32 timeout_ms) noexcept {
    thread::wait_on(seq_, seen, timeout_ms);
    asleep_.store(0, std::memory_order_seq_cst);
  }

 private:
  alignas(64) std::atomic<u32> seq_{0};
  std::atomic<u32> asleep_{0};
};

// The mixer's nominal 256 frames at 48 kHz are a reference duration. The
// endpoint buffer size and playback deadlines are outside these services.
struct OverQuantum {
  static u64 limit_ticks() noexcept {
    static const u64 limit = static_cast<u64>((256.0 * 1e9 / 48000.0) / thread::ticks_to_ns(1));
    return limit;
  }
  void add(u64 ticks) noexcept {
    if (ticks > limit_ticks()) count.fetch_add(1, std::memory_order_relaxed);
  }
  [[nodiscard]] u64 take() noexcept { return count.exchange(0, std::memory_order_relaxed); }

 private:
  std::atomic<u64> count{0};
};

// Time spent in one kind of call or job since the figures were last taken:
// how many, their ticks together, and the longest. Written by any thread,
// taken by whoever reports.
// Keep caller and worker updates on separate cache lines.
struct alignas(64) Spent {
  OverQuantum over;
  std::atomic<u64> count{0};
  std::atomic<u64> ticks{0};
  std::atomic<u64> longest{0};

  void add(u64 t) noexcept {
    count.fetch_add(1, std::memory_order_relaxed);
    ticks.fetch_add(t, std::memory_order_relaxed);
    over.add(t);
    u64 seen = longest.load(std::memory_order_relaxed);
    while (t > seen && !longest.compare_exchange_weak(seen, t, std::memory_order_relaxed)) {
    }
  }
  struct Taken {
    u64 count = 0;
    u64 ticks = 0;
    u64 longest = 0;
    u64 over = 0;
    [[nodiscard]] double ms() const noexcept { return thread::ticks_to_ns(ticks) / 1e6; }
    [[nodiscard]] double longest_us() const noexcept { return thread::ticks_to_ns(longest) / 1e3; }
    [[nodiscard]] double mean_us() const noexcept {
      return count == 0 ? 0.0 : thread::ticks_to_ns(ticks) / 1e3 / static_cast<double>(count);
    }
  };
  [[nodiscard]] Taken take() noexcept {
    return Taken{count.exchange(0, std::memory_order_relaxed), ticks.exchange(0, std::memory_order_relaxed),
                 longest.exchange(0, std::memory_order_relaxed), over.take()};
  }
};

// A scope's time into a Spent.
class SpentScope {
 public:
  explicit SpentScope(Spent& spent) noexcept : spent_(spent), start_(thread::ticks()) {}
  ~SpentScope() { spent_.add(thread::ticks() - start_); }
  SpentScope(const SpentScope&) = delete;
  SpentScope& operator=(const SpentScope&) = delete;

 private:
  Spent& spent_;
  u64 start_;
};

}  // namespace larp::hle
