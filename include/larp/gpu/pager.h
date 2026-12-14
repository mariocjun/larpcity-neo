// The layer's allocator of streamed memory, in place of the title's pager
// (pager.rs).
//
// The title's pager hands streamed resources address ranges in two windows
// (A for the CPU, B for the GPU) and maps pool pages under them. Here the
// windows are one arena of ordinary title memory, and nothing is mapped or
// unmapped in it: the front end replaces the pager's entry points whole and
// they call this module. The pager's init publishes the arena as both
// windows.
//
// The arena: a reservation of the window's size, made by the runtime. Its
// pages are committed where the title's pager mapped pool pages and
// decommitted where it unmapped them: a block's first pages, as many as its
// chunk's size rounded to 64 KiB, and a small page, at the hand-out; all of
// them when the block or the emptied small page goes back to the free ones
// (one a storage read still writes: when it leaves its rest).
//
// The shapes, as the title's pager hands them out:
// - A chunk of over 61441 bytes gets a block of its own: 64 KiB pages, a
//   power of two of them, aligned to the block's size, from a buddy
//   allocator over the arena's pages; the lowest free address that fits.
// - A smaller chunk gets 4 KiB slots in a small page (one 64 KiB page of 16
//   slots); a chunk of the CPU and one of the GPU never share a page. The
//   first run of free slots that fits is taken, in the lowest page that has
//   one.
// - A map with a page count gives back all of its last virtual chunk but its
//   first slots.
//
// The budget: the title's counter of the pool's use is kept as the title's
// pager keeps it, under the title's own lock. A map whose estimate does not
// fit under the title's budget is refused and sets the title's starved flag;
// a new small page is refused when the counter stands at the budget.
//
// Reads in flight: a block or an emptied small page that a storage read the
// layer serves still writes rests until it does not.
//
// Checks: every hand-out is taken from free space only; every release is
// checked against what is live there, and one that does not match is refused
// and said loudly.
#pragma once

#include <array>
#include <chrono>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"

namespace larp::gpu::pager {

// The pager's page.
inline constexpr usize kPage = usize{64} << 10;

// Where the title keeps what the allocator works with: addresses in its
// image.
struct Title {
  // The pager's lock and the title's functions that take and give it
  // (`fn(&lock)`).
  usize lock = 0;
  usize lock_fn = 0;
  usize unlock_fn = 0;
  // The pool's use and budget (eight bytes each), the starved flag (a byte)
  // and the peak of the use (eight bytes).
  usize used = 0;
  usize budget = 0;
  usize starved = 0;
  usize peak = 0;
  // The category budgets: kCategories of eight bytes each.
  usize categories = 0;
};

// Whether any of [at, at + len) lies in the address range of streamed
// memory: the reservation published as the pager's windows (false before
// open).
[[nodiscard]] bool meets_window(u64 at, u64 len) noexcept;
// Whether [at, at + len) lies in the arena (none before open).
[[nodiscard]] bool in_arena(usize at, usize len) noexcept;

// The front end replaced the pager's entry points; `title` is where the
// title keeps its lock and counters, `in_flight` whether a storage read
// still writes a range, `budget` the pool budget the launch asked for in
// place of the title's. Call before the title runs.
void install(const Title& title, bool (*in_flight)(usize at, usize len), std::optional<u64> budget);

// The arena [base, base + len) was reserved (in place of the pager's init):
// hand-outs come from it from now on.
void open(usize base, usize len);
// The arena of `len` bytes could not be reserved: the pager's windows stay
// unset (said).
void not_reserved(usize len);

// In place of the pager's hand-out for a resource map: every chunk of the
// map gets its memory (the destination of each written in the map, the map's
// base the first chunk's), or none does. True if they did. `map` is the
// title's resource map (the count of virtual chunks at +0, of physical ones
// at +1, the base at +8, the chunks of 24 bytes {source, destination, size}
// from +16), alive and the caller's for the call.
[[nodiscard]] bool alloc_map(u8* map);
// In place of the pager's release of a resource map: the map's chunks go
// back, but with a page count at +2 the last virtual chunk keeps its first
// slots of that count (as a small page).
void free_map(u8* map);

// The allocator's frame line, in every build.
void line(f64 frames);

struct PagerHooks {
  // host::host()'s adapter_memory() (null, or no host: 0).
  u64 (*host_adapter_memory)() = nullptr;
  // pieces::released(address, len) and rt::released(address, len).
  void (*pieces_released)(usize address, usize len) = nullptr;
  void (*rt_released)(usize address, usize len) = nullptr;
  // rt::window_opened(base, len).
  void (*rt_window_opened)(u64 base, u64 len) = nullptr;
  // texevents::placed_in(base, len): the textures placed there, their bytes
  // and the bytes of them on pages that hold nothing else (the frame line).
  void (*texevents_placed_in)(u64 base, u64 len, u64* textures, u64* bytes, u64* pages) = nullptr;
  // Whether the calling thread may park briefly on a refused allocation
  // (null: true; title-main, render, recording and host threads return false
  // and never sleep).
  bool (*may_park)() noexcept = nullptr;
};
void set_pager_hooks(const PagerHooks& hooks) noexcept;
[[nodiscard]] const PagerHooks& pager_hooks() noexcept;

// Marks the calling thread as frame-critical so runtime_caller_may_park()
// returns false and never blocks it in WaitOnAddress.
void mark_non_parking_thread() noexcept;
[[nodiscard]] bool runtime_caller_may_park() noexcept;

// Fills the hooks of the modules that call into this one: ResourceHooks' and
// MipsHooks' pager_in_arena. (The module's own install(title, ...) is the
// front end's.)
void install_hooks();

namespace detail {

inline constexpr usize kSlot = usize{4} << 10;
// The smallest chunk that gets a block of its own.
inline constexpr u64 kBig = 61442;
// Orders of the buddy allocator: blocks of 1 to 2^kMaxOrder pages.
inline constexpr usize kMaxOrder = 20;
// The title's streaming categories, each with a budget of its own.
inline constexpr usize kCategories = 10;

// The pool budget to lower the title's to: the launch's own where it asked
// for one, else, on a card whose dedicated memory is under 10 GiB, a third
// of the smaller of that and the process's current card budget, else none.
[[nodiscard]] constexpr u64 auto_stream_budget(u64 asked, u64 process_budget, u64 physical) noexcept {
  if (asked != 0) return asked;
  if (physical == 0 || physical >= (u64{10} << 30)) return 0;
  return ((process_budget < physical ? process_budget : physical) / 3) & ~u64{0xFFFF};
}

inline constexpr u8 kBudgetTitles = 0, kBudgetAsked = 1, kBudgetAuto = 2;
// Where the budget came from, in words, for the refusal line.
[[nodiscard]] std::string_view budget_from(u8 from) noexcept;

// The longest run of free slots in a small page's bitmap: its start and
// length.
[[nodiscard]] constexpr std::pair<u32, u32> longest_free(u16 used) noexcept {
  std::pair<u32, u32> best{0, 0};
  u32 at = 0, run = 0;
  for (u32 slot = 0; slot < 16; ++slot) {
    if (((used >> slot) & 1) == 0) {
      if (run == 0) at = slot;
      run += 1;
      if (run > best.second) best = {at, run};
    } else {
      run = 0;
    }
  }
  return best;
}

// The first run of `n` free slots (1 to 16) in a small page's bitmap.
[[nodiscard]] constexpr std::optional<u32> first_fit(u16 used, u32 n) noexcept {
  const u16 mask = static_cast<u16>((u32{1} << n) - 1);
  for (u32 slot = 0; slot <= 16 - n; ++slot)
    if ((used & static_cast<u16>(mask << slot)) == 0) return slot;
  return std::nullopt;
}

// The buddy allocator over the arena's pages: free blocks by order, each at
// a page aligned to its size.
struct Buddy {
  std::vector<std::set<u32>> free;

  explicit Buddy(u32 pages);
  // A block of 2^`order` pages: the lowest free one that fits.
  [[nodiscard]] std::optional<u32> take(usize order);
  void give(u32 at, usize order);
};

// The order of the block for `bytes`: the power of two of pages that holds
// them.
[[nodiscard]] constexpr usize order_for(u64 bytes) noexcept {
  u64 pages = bytes / kPage + (bytes % kPage != 0 ? 1 : 0);
  if (pages < 1) pages = 1;
  usize order = 0;
  while ((u64{1} << order) < pages) ++order;
  return order;
}

[[nodiscard]] constexpr u64 round64k(u64 bytes) noexcept { return (bytes + 0xFFFF) & ~u64{0xFFFF}; }

// The slots of a small chunk of `size` bytes; a chunk of no bytes takes one,
// so that its address is its own.
[[nodiscard]] constexpr u32 slots_for(u64 size) noexcept {
  const u64 n = (size + 4095) >> 12;
  return static_cast<u32>(n < 1 ? 1 : n > 16 ? 16 : n);
}

// A resting block: first page, order and committed pages.
using Resting = std::tuple<u32, usize, u32>;
// Settles resting blocks in place, keeping the vector's allocation:
// `written(page, order)` says whether a read still writes one, and
// `release(page, order, committed)` takes each that none does.
template <class Written, class Give>
void settle_resting(std::vector<Resting>& resting, Written&& written, Give&& release) {
  usize i = 0;
  while (i < resting.size()) {
    const auto [page, order, committed] = resting[i];
    if (written(page, order)) {
      i += 1;
    } else {
      // Resting ranges are independent; their order does not matter.
      resting[i] = resting.back();
      resting.pop_back();
      release(page, order, committed);
    }
  }
}

// The shortest time between two INFO lines of refused hand-outs.
inline constexpr std::chrono::seconds kRefusalsEvery{60};

// Hand-outs refused for the title's budget and for room in the arena: how
// many, and the bytes they asked for.
struct Refused {
  u64 budget = 0;
  u64 budget_bytes = 0;
  u64 room = 0;
  u64 room_bytes = 0;
  friend constexpr bool operator==(const Refused&, const Refused&) = default;
};

// Hand-outs refused since the last INFO line about them.
struct Refusals {
  using Clock = std::chrono::steady_clock;
  // When the last line was said; none before the first.
  std::optional<Clock::time_point> said;
  Refused sum;

  // Adds the refusals of one report. Returns the refusals to say now and the
  // time since the last line (none for the first), at most once a
  // kRefusalsEvery; the sums start again from zero once said.
  [[nodiscard]] std::optional<std::pair<Refused, std::optional<Clock::duration>>> note(Clock::time_point now, Refused r);
  // Whether refusals are summed but not said yet.
  [[nodiscard]] bool held() const noexcept { return sum != Refused{}; }
};

// Whether a report must take the refusals' lock: it has refusals (or their
// bytes) to add, or some are held for a later line.
[[nodiscard]] constexpr bool must_note(Refused r, bool held) noexcept { return held || r != Refused{}; }

// The INFO line of the refusals `r` said `since` the last (none: since the
// start), with the title's pool's use and budget in bytes and where the
// budget came from.
[[nodiscard]] std::string refusals_line(Refused r, std::optional<std::chrono::steady_clock::duration> since, u64 used,
                                        u64 budget, std::string_view from);

// Per-frame counts.
inline constexpr usize kBlocksCpu = 0, kBlocksGpu = 1, kSlotsCpu = 2, kSlotsGpu = 3, kFreedCpu = 5, kFreedGpu = 6,
                       kFreedSlotsCpu = 7, kFreedSlotsGpu = 8, kSmallPages = 10, kSmallEmptied = 11, kMadeSmall = 12,
                       kTrims = 13, kRefusedBudget = 14, kRefusedMaps = 15, kRefusedRoom = 16, kRested = 21,
                       kCommits = 22, kDecommits = 23, kSystemNs = 24, kInFlightAsks = 25, kInFlightNs = 26,
                       kRefusedBudgetBytes = 27, kRefusedRoomBytes = 28, kCounts = 29;

// The frame's counts, taken (they start again from zero).
[[nodiscard]] std::array<u64, kCounts> take_counts() noexcept;
// What is handed out by the allocator's own count, and the blocks resting.
[[nodiscard]] std::pair<u64, usize> counted_resting();
// The invariants broken since the start, and the arena's bytes committed.
[[nodiscard]] u64 breaches() noexcept;
[[nodiscard]] u64 committed_bytes() noexcept;
// As before install and open (tests).
void reset();

// Lock-free fast-fail admission (LARP_NEO_PAGER_FASTFAIL=1 or
// LARP_NEO_PAGER_PARK=1), 85%/75% starve watermark hysteresis, and bounded
// WaitOnAddress parking with a stagnant-epoch frame cap (LARP_NEO_PAGER_PARK=1).
inline constexpr usize kSizeClasses = 32 + kMaxOrder + 1;
inline constexpr u32 kParkTimeoutMs = 2;
inline constexpr u32 kMaxStagnantTimeoutsPerWindow = 2;
inline constexpr u64 kStagnantWindowNs = 16'000'000;

[[nodiscard]] constexpr bool ascii_ieq_prefix(std::string_view text, std::string_view pat) noexcept {
  if (text.size() < pat.size()) return false;
  for (usize i = 0; i < pat.size(); ++i) {
    char c = text[i];
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    if (c != pat[i]) return false;
  }
  return true;
}

[[nodiscard]] constexpr bool ascii_icontains(std::string_view text, std::string_view pat) noexcept {
  if (pat.empty()) return true;
  if (text.size() < pat.size()) return false;
  for (usize i = 0; i + pat.size() <= text.size(); ++i) {
    if (ascii_ieq_prefix(text.substr(i), pat)) return true;
  }
  return false;
}

// Frame-critical title and host threads that must fast-fail in 0 ms and never
// enter WaitOnAddress under LARP_NEO_PAGER_PARK=1.
[[nodiscard]] constexpr bool is_non_parking_thread_name(std::string_view name) noexcept {
  while (!name.empty() && (name.front() == ' ' || name.front() == '\t')) name.remove_prefix(1);
  while (!name.empty() && (name.back() == ' ' || name.back() == '\t')) name.remove_suffix(1);
  if (name.empty()) return false;
  if (name.size() == 10 && ascii_ieq_prefix(name, "title-main")) return true;
  if (ascii_ieq_prefix(name, "larp") || ascii_ieq_prefix(name, "gameinput") || ascii_ieq_prefix(name, "xasync") ||
      ascii_ieq_prefix(name, "dstorage") || ascii_ieq_prefix(name, "subrender") || ascii_ieq_prefix(name, "preload") ||
      ascii_ieq_prefix(name, "compile") || ascii_ieq_prefix(name, "sdl"))
    return true;
  if (ascii_icontains(name, "render") || ascii_icontains(name, "present") || ascii_icontains(name, "audio") ||
      ascii_icontains(name, "mixer"))
    return true;
  return false;
}

// 85% / 75% starve watermark thresholds for `budget` bytes, overflow-safe
// across the full u64 range.
[[nodiscard]] constexpr u64 starve_high_watermark(u64 budget) noexcept {
  return (budget / 100) * 85 + ((budget % 100) * 85) / 100;
}
[[nodiscard]] constexpr u64 starve_low_watermark(u64 budget) noexcept {
  return (budget / 100) * 75 + ((budget % 100) * 75) / 100;
}

// Single-chunk size class in [0, kSizeClasses):
// 0..15: CPU small chunk of 1..16 slots;
// 16..31: GPU small chunk of 1..16 slots;
// 32..52: block chunk of buddy order 0..kMaxOrder.
[[nodiscard]] constexpr usize chunk_size_class(u64 bytes, bool gpu) noexcept {
  if (bytes < kBig) {
    const u32 slots = slots_for(bytes);
    return (gpu ? 16u : 0u) + (slots - 1u);
  }
  const usize order = order_for(round64k(bytes));
  return 32 + (order <= kMaxOrder ? order : kMaxOrder);
}

struct ParkStats {
  u64 fast_refusals = 0;
  u64 park_waits = 0;
  u64 park_wakes = 0;
  u64 wake_broadcasts = 0;
  u64 stagnant_skips = 0;
};

[[nodiscard]] bool park_enabled();
[[nodiscard]] bool fastfail_enabled();
[[nodiscard]] u64 free_bytes_mirror() noexcept;
[[nodiscard]] u32 free_epoch() noexcept;
[[nodiscard]] u32 fail_epoch(usize cls) noexcept;
[[nodiscard]] u32 park_waiters() noexcept;
[[nodiscard]] ParkStats park_stats() noexcept;
void set_park_timeout_ms_for_tests(u32 ms) noexcept;

}  // namespace detail

}  // namespace larp::gpu::pager
