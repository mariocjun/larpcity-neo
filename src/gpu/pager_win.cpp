#include <intrin.h>
#include <windows.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <mutex>
#include <system_error>
#include <unordered_map>

#include "larp/core/log.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/texevents.h"

namespace larp::gpu::pager {
namespace {

using namespace detail;
using SteadyClock = std::chrono::steady_clock;

constexpr std::string_view kModule = "larp_gpu::pager";

PagerHooks g_hooks;

// Where the title keeps the allocator's lock and counters (install).
std::atomic<bool> g_installed{false};
Title g_title;
// The pool budget the launch asked for, in bytes; 0 for the title's own.
std::atomic<u64> g_asked{0};
// Whether a storage read the layer serves, not finished, writes
// [at, at + len).
bool (*g_in_flight)(usize, usize) = nullptr;
// The arena's start and length, from open.
std::atomic<usize> g_arena[2];
// The length of the reservation open was given, which the title is told as
// its windows' size (the arena is its whole 64 KiB pages).
std::atomic<usize> g_reserved{0};
// Where the title's pool budget came from: kBudgetTitles until lower_budget
// lowers it.
std::atomic<u8> g_budget_from{kBudgetTitles};

std::atomic<u64> g_frame[kCounts];
std::atomic<u64> g_breaches{0};
// Bytes of the arena committed now.
std::atomic<u64> g_committed{0};

// LARP_NEO_PAGER_PARK / LARP_NEO_PAGER_FASTFAIL switches and lock-free admission / futex parking state.
neo::Switch g_park_switch{0};
neo::Switch g_fastfail_switch{0};
std::atomic<u8> g_park_said{0};
std::atomic<u8> g_fastfail_said{0};
std::mutex g_park_switch_mu;
thread_local u8 t_non_parking_thread = 0;

alignas(64) std::atomic<bool> g_arena_opened{false};
std::atomic<u64> g_free_bytes{0};
std::atomic<u64> g_budget_free_bytes{0};
std::atomic<u64> g_known_budget{0};
alignas(64) std::atomic<u32> g_free_epoch{1};
alignas(64) std::atomic<u32> g_park_waiters{0};
std::array<std::atomic<u32>, kSizeClasses> g_fail_epoch{};
std::array<std::atomic<u8>, kSizeClasses> g_fail_reason{};
std::atomic<u64> g_fast_refusals{0};
std::atomic<u64> g_park_waits{0};
std::atomic<u64> g_park_wakes{0};
std::atomic<u64> g_wake_broadcasts{0};
std::atomic<u64> g_stagnant_skips{0};
std::atomic<u32> g_park_timeout_ms{kParkTimeoutMs};
std::atomic<u32> g_stagnant_epoch{0};
std::atomic<u32> g_stagnant_timeouts{0};
std::atomic<u64> g_stagnant_window_ns{0};

constexpr u8 kFailRoom = 0;
constexpr u8 kFailBudget = 1;
constexpr u8 kFailSlotBudget = 2;

[[nodiscard]] u64 now_steady_ns() noexcept {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now().time_since_epoch()).count());
}

[[nodiscard]] bool read_park_switch() {
  if (const u8 v = g_park_switch.load(std::memory_order_acquire); v != 0) return v == 2;
  const std::lock_guard lock(g_park_switch_mu);
  if (const u8 v = g_park_switch.load(std::memory_order_acquire); v != 0) return v == 2;
  const std::optional<std::string> raw = neo::var("LARP_NEO_PAGER_PARK");
  const bool on = neo::asked_on(raw ? std::optional<std::string_view>(*raw) : std::nullopt);
  const u8 state = on ? 2 : 1;
  if (g_park_said.exchange(state, std::memory_order_acq_rel) != state || neo::neo_calls().say != nullptr) {
    neo::say(Level::Info, "larp_gpu::neo",
             std::format("neo: lock-free pager fast-fail admission and bounded 2 ms parking "
                         "(LARP_NEO_PAGER_PARK, off unless 1) on={}",
                         on));
  }
  g_park_switch.store(state, std::memory_order_release);
  return on;
}

[[nodiscard]] bool read_fastfail_only_switch() {
  if (const u8 v = g_fastfail_switch.load(std::memory_order_acquire); v != 0) return v == 2;
  const std::lock_guard lock(g_park_switch_mu);
  if (const u8 v = g_fastfail_switch.load(std::memory_order_acquire); v != 0) return v == 2;
  const std::optional<std::string> raw = neo::var("LARP_NEO_PAGER_FASTFAIL");
  const bool on = neo::asked_on(raw ? std::optional<std::string_view>(*raw) : std::nullopt);
  const u8 state = on ? 2 : 1;
  if (raw.has_value() && !raw->empty() &&
      (g_fastfail_said.exchange(state, std::memory_order_acq_rel) != state || neo::neo_calls().say != nullptr)) {
    neo::say(Level::Info, "larp_gpu::neo",
             std::format("neo: lock-free pager fast-fail admission without thread parking "
                         "(LARP_NEO_PAGER_FASTFAIL, off unless 1) on={}",
                         on));
  }
  g_fastfail_switch.store(state, std::memory_order_release);
  return on;
}

[[nodiscard]] bool fast_admission_enabled() {
  const bool park = read_park_switch();
  const bool fastfail = read_fastfail_only_switch();
  return park || fastfail;
}

[[nodiscard]] bool caller_may_park() noexcept {
  if (!read_park_switch()) return false;
  const auto fn = g_hooks.may_park;
  return fn == nullptr || fn();
}

[[nodiscard]] bool park_budget_allows(u32 seen) noexcept {
  if (g_stagnant_epoch.load(std::memory_order_acquire) != seen) return true;
  if (g_stagnant_timeouts.load(std::memory_order_acquire) < kMaxStagnantTimeoutsPerWindow) return true;
  const u64 now = now_steady_ns();
  u64 win = g_stagnant_window_ns.load(std::memory_order_acquire);
  if (now >= win && now - win >= kStagnantWindowNs) {
    if (g_stagnant_window_ns.compare_exchange_strong(win, now, std::memory_order_acq_rel)) {
      g_stagnant_timeouts.store(0, std::memory_order_release);
      return true;
    }
    return g_stagnant_timeouts.load(std::memory_order_acquire) < kMaxStagnantTimeoutsPerWindow;
  }
  g_stagnant_skips.fetch_add(1, std::memory_order_relaxed);
  return false;
}

void note_park_return(u32 seen, u32 post_epoch) noexcept {
  if (post_epoch != seen) {
    g_park_wakes.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  const u32 prev_epoch = g_stagnant_epoch.exchange(seen, std::memory_order_acq_rel);
  if (prev_epoch != seen) {
    g_stagnant_window_ns.store(now_steady_ns(), std::memory_order_release);
    g_stagnant_timeouts.store(1, std::memory_order_release);
  } else if (g_stagnant_timeouts.fetch_add(1, std::memory_order_acq_rel) == 0) {
    g_stagnant_window_ns.store(now_steady_ns(), std::memory_order_release);
  }
}

u32 bump_free_epoch() noexcept {
  u32 e = g_free_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
  if (e == 0) {
    for (auto& f : g_fail_epoch) f.store(0, std::memory_order_release);
    u32 zero = 0;
    if (g_free_epoch.compare_exchange_strong(zero, 1, std::memory_order_acq_rel)) {
      e = 1;
    } else {
      e = g_free_epoch.load(std::memory_order_acquire);
    }
  }
  // Store-Load barrier pairing with g_park_waiters.fetch_add(1, seq_cst) in
  // waiter threads (Franke/Dekker futex anti-lost-wakeup protocol).
  std::atomic_thread_fence(std::memory_order_seq_cst);
  return e;
}

void wake_parked_waiters() noexcept {
  if (g_park_waiters.load(std::memory_order_seq_cst) > 0) {
    g_wake_broadcasts.fetch_add(1, std::memory_order_relaxed);
    ::WakeByAddressAll(&g_free_epoch);
  }
}

void park_on_epoch(u32 seen) noexcept {
  if (!park_budget_allows(seen)) return;
  g_park_waiters.fetch_add(1, std::memory_order_seq_cst);
  if (g_free_epoch.load(std::memory_order_seq_cst) == seen) {
    g_park_waits.fetch_add(1, std::memory_order_relaxed);
    const u32 timeout_ms = g_park_timeout_ms.load(std::memory_order_relaxed);
    (void)::WaitOnAddress(&g_free_epoch, &seen, sizeof(seen), timeout_ms);
    const u32 post_epoch = g_free_epoch.load(std::memory_order_acquire);
    note_park_return(seen, post_epoch);
  }
  g_park_waiters.fetch_sub(1, std::memory_order_seq_cst);
}

void add(usize i, u64 n) noexcept { g_frame[i].fetch_add(n, std::memory_order_relaxed); }

// A hand-out of `bytes` refused for the reason `i` (kRefusedBudget or
// kRefusedRoom): counted, and its bytes summed.
void refuse(usize i, u64 bytes) noexcept {
  add(i, 1);
  add(i == kRefusedBudget ? kRefusedBudgetBytes : kRefusedRoomBytes, bytes);
}

u64 nanos_since(SteadyClock::time_point started) noexcept {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - started).count());
}

std::string last_error() {
  const DWORD code = GetLastError();
  return std::format("{} (os error {})", std::system_category().message(static_cast<int>(code)), code);
}

// Something the allocator was asked that does not match what it holds: said
// loudly (the first kSaid of them), counted for the report.
void breach(const std::string& what) {
  constexpr u64 kSaid = 64;
  const u64 n = g_breaches.fetch_add(1, std::memory_order_relaxed);
  if (n < kSaid)
    log_text(Level::Error, kModule,
             std::format("streamed memory: {} (an invariant of the allocator broken; {} so far)", what, n + 1));
  else if (n == kSaid)
    log_text(Level::Error, kModule, "streamed memory: further broken invariants are counted in the report only");
}

const Title& title() {
  if (!g_installed.load(std::memory_order_acquire)) {
    log_text(Level::Error, kModule, "the allocator is installed before the title runs");
    std::abort();
  }
  return g_title;
}

u64 read64(usize at) noexcept { return *reinterpret_cast<const volatile u64*>(at); }
void write64(usize at, u64 v) noexcept { *reinterpret_cast<volatile u64*>(at) = v; }

static_assert(std::atomic_ref<u8>::is_always_lock_free);
static_assert(std::atomic_ref<u8>::required_alignment == 1);

void write_starved(usize at, u8 v) noexcept {
  if (at != 0) {
    std::atomic_ref<u8>(*reinterpret_cast<u8*>(at)).store(v, std::memory_order_relaxed);
  }
}

// The title's lock, held while this lives.
class Locked {
 public:
  Locked() : t_(title()) { reinterpret_cast<void(__stdcall*)(usize)>(t_.lock_fn)(t_.lock); }
  ~Locked() { reinterpret_cast<void(__stdcall*)(usize)>(t_.unlock_fn)(t_.lock); }
  Locked(const Locked&) = delete;
  Locked& operator=(const Locked&) = delete;

  // The title's counters, in its image; written under the lock this holds.
  [[nodiscard]] u64 used() const noexcept { return read64(t_.used); }
  void set_used(u64 v) const noexcept { write64(t_.used, v); }
  [[nodiscard]] u64 budget() const noexcept { return read64(t_.budget); }
  void starve() const noexcept { write_starved(t_.starved, 1); }
  void unstarve() const noexcept { write_starved(t_.starved, 0); }
  void peak() const noexcept {
    const u64 now = used();
    if (read64(t_.peak) < now) write64(t_.peak, now);
  }

 private:
  const Title& t_;
};

// What a block was handed out for.
enum class Kind : u8 {
  // A resource map's virtual chunk: the CPU's.
  Cpu,
  // A physical chunk: the GPU's.
  Gpu,
};

constexpr std::string_view kind_name(Kind k) noexcept { return k == Kind::Cpu ? "Cpu" : "Gpu"; }

struct Block {
  u8 order = 0;
  Kind kind = Kind::Cpu;
  // Its first pages that are committed: its chunk's.
  u32 held = 0;
};

// A small page: whether it holds GPU chunks, and which of its 16 slots are
// handed out.
struct Small {
  bool gpu = false;
  u16 used = 0;
};

constexpr u16 run_mask(u32 n, u32 slot) noexcept {
  return static_cast<u16>(static_cast<u32>(static_cast<u16>((u32{1} << n) - 1)) << slot);
}

// Whether a storage read still writes the block of 2^`order` pages at
// `page`. Asks the scheduler's destination index with the allocator's lock
// held: counted, with its time.
bool written_at(usize base, u32 page, usize order) {
  if (g_in_flight == nullptr) return false;
  const auto started = SteadyClock::now();
  const bool written = g_in_flight(base + usize{page} * kPage, kPage << order);
  add(kInFlightAsks, 1);
  add(kInFlightNs, nanos_since(started));
  return written;
}

// The `count` committed pages from `page`, of a block that goes back to the
// free ones, go back to the system. Refused (said): they stay committed and
// counted, a later hand-out's commit finds them so, and the count of
// committed bytes runs high by them from then on.
void decommit_at(usize base, u32 page, u32 count) {
  const auto started = SteadyClock::now();
  const usize at = base + usize{page} * kPage, len = usize{count} * kPage;
  // Pages of the arena's reservation that nothing is handed out in and no
  // storage read writes (give, settle).
  const bool done = VirtualFree(reinterpret_cast<void*>(at), len, MEM_DECOMMIT) != 0;
  add(kSystemNs, nanos_since(started));
  if (!done) {
    log_text(Level::Error, kModule,
             std::format("streamed memory: the host refused to decommit pages of the arena; they stay committed "
                         "at={:#x} len={:#x} error={}",
                         at, len, last_error()));
    return;
  }
  add(kDecommits, 1);
  g_committed.fetch_sub(len, std::memory_order_relaxed);
}

enum class SlowFail : u8 {
  None,
  RoomBuddy,
  RoomCommit,
  SlotBudget,
};

struct State {
  usize base;
  u32 pages;
  Buddy buddy;
  // Live blocks by first page. Looked up by key only, never walked: the
  // order of its entries is not observable.
  std::unordered_map<u32, Block> blocks;
  // Small pages by page (by key only, as the blocks), and per class (CPU 0,
  // GPU 1) and longest free run (1 to 16) the pages that have it.
  using Smalls = std::unordered_map<u32, Small>;
  Smalls smalls;
  std::set<u32> runs[2][17];
  // Blocks given back while a storage read still wrote them: free again
  // once it does not (settle).
  std::vector<Resting> resting;
  // What is handed out, by the allocator's own count: blocks of chunks
  // (their chunks' bytes rounded to 64 KiB), small pages (64 KiB each).
  u64 counted = 0;
  // Small pages with at least one free 4 KiB slot (s.used != 0xFFFF).
  u32 free_small_pages = 0;
  SlowFail last_fail = SlowFail::None;

  State(usize base_, u32 pages_) : base(base_), pages(pages_), buddy(pages_) {}

  [[nodiscard]] usize address(u32 page) const noexcept { return base + usize{page} * kPage; }

  // The arena page of `at`, if it lies in the arena.
  [[nodiscard]] std::optional<u32> page_of(usize at) const noexcept {
    if (at < base) return std::nullopt;
    const u32 page = static_cast<u32>((at - base) / kPage);
    return page < pages ? std::optional(page) : std::nullopt;
  }

  // A block nothing holds any more, its first `held` pages committed, goes
  // back to the free ones and its pages to the system, unless a storage
  // read still writes it: then it rests as it is.
  void give(u32 page, usize order, u32 held) {
    if (written_at(base, page, order)) {
      resting.emplace_back(page, order, held);
      add(kRested, 1);
    } else {
      decommit_at(base, page, held);
      buddy.give(page, order);
    }
  }

  // The resting blocks whose reads are done go back to the free ones.
  void settle() {
    settle_resting(
        resting, [this](u32 page, usize order) { return written_at(base, page, order); },
        [this](u32 page, usize order, u32 held) {
          decommit_at(base, page, held);
          buddy.give(page, order);
        });
  }

  // Commits `count` pages from `page`, which a hand-out takes from the free
  // ones (none of them committed); false if the host refused.
  [[nodiscard]] bool commit(u32 page, u32 count) const {
    const auto started = SteadyClock::now();
    const usize at = address(page), len = usize{count} * kPage;
    // Inside the arena's reservation, which is ours.
    const void* const done = VirtualAlloc(reinterpret_cast<void*>(at), len, MEM_COMMIT, PAGE_READWRITE);
    add(kSystemNs, nanos_since(started));
    if (done == nullptr) {
      log_text(Level::Error, kModule,
               std::format("streamed memory: the host refused to commit pages of the arena; the hand-out is refused "
                           "at={:#x} len={:#x} error={}",
                           at, len, last_error()));
      return false;
    }
    add(kCommits, 1);
    g_committed.fetch_add(len, std::memory_order_relaxed);
    return true;
  }

  // A block that holds `bytes`, handed out as `kind`: it counts `bytes` (a
  // multiple of 64 KiB).
  [[nodiscard]] std::optional<usize> block(u64 bytes, Kind kind) {
    const usize order = order_for(bytes);
    settle();
    const std::optional<u32> page = buddy.take(order);
    if (!page) {
      last_fail = SlowFail::RoomBuddy;
      refuse(kRefusedRoom, round64k(bytes));
      return std::nullopt;
    }
    const u32 held = static_cast<u32>(round64k(bytes) / kPage);
    if (!commit(*page, held)) {
      last_fail = SlowFail::RoomCommit;
      buddy.give(*page, order);
      refuse(kRefusedRoom, round64k(bytes));
      return std::nullopt;
    }
    blocks[*page] = Block{static_cast<u8>(order), kind, held};
    counted += round64k(bytes);
    return address(*page);
  }

  // Gives back the block at `at` that was handed out as `kind` for `bytes`:
  // its bytes counted, or none (said) if no such block is live.
  [[nodiscard]] std::optional<Block> unblock(usize at, u64 bytes, Kind kind, std::string_view what) {
    const std::optional<u32> page = page_of(at);
    const auto it = page && address(*page) == at ? blocks.find(*page) : blocks.end();
    if (it == blocks.end()) {
      breach(std::format("{}: {:#x}+{:#x} is no block handed out; nothing is given back", what, at, bytes));
      return std::nullopt;
    }
    const Block b = it->second;
    if (b.kind != kind || (kPage << b.order) < static_cast<usize>(round64k(bytes))) {
      breach(std::format("{}: {:#x}+{:#x} does not match the block handed out there ({}, {:#x} bytes); nothing is "
                         "given back",
                         what, at, bytes, kind_name(b.kind), kPage << b.order));
      return std::nullopt;
    }
    blocks.erase(it);
    give(*page, b.order, b.held);
    counted = counted > round64k(bytes) ? counted - round64k(bytes) : 0;
    // The buffers whose memory lies in it have their pieces released, and
    // the ray-tracing structures named in it end.
    if (g_hooks.pieces_released != nullptr) g_hooks.pieces_released(at, kPage << b.order);
    if (g_hooks.rt_released != nullptr) g_hooks.rt_released(at, kPage << b.order);
    return b;
  }

  void index(u32 page, Small s, bool on) {
    const usize run = s.used == 0xFFFF ? 0 : longest_free(s.used).second;
    if (run == 0) return;
    std::set<u32>& set = runs[s.gpu ? 1 : 0][run];
    if (on)
      set.insert(page);
    else
      set.erase(page);
  }

  // The set that indexes a page with the bitmap of `s`: its class's, for its
  // longest free run; none for a page with no free slot.
  [[nodiscard]] std::set<u32>* run_set(Small s) noexcept {
    const usize run = s.used == 0xFFFF ? 0 : longest_free(s.used).second;
    return run == 0 ? nullptr : &runs[s.gpu ? 1 : 0][run];
  }

  // `page`, indexed as `old`, is indexed as `now`: the sets hold what
  // index(page, old, false) then index(page, now, true) leave in them, with
  // no node freed and allocated again where the page stays indexed.
  void reindex(u32 page, Small old, Small now) {
    std::set<u32>* const from = run_set(old);
    std::set<u32>* const to = run_set(now);
    if (from == to) {
      // Taken out of a set and put back in it: the page is in it.
      if (to != nullptr) to->insert(page);
      return;
    }
    if (to == nullptr) {
      from->erase(page);
      return;
    }
    if (from != nullptr) {
      auto node = from->extract(page);
      if (!node.empty()) {
        // The node goes over with its key; one the set already holds is
        // dropped, as an insert of a key it holds does nothing.
        (void)to->insert(std::move(node));
        return;
      }
    }
    to->insert(page);
  }

  // The page's entry, after it.
  Smalls::iterator set_small(u32 page, Small s) {
    const auto [it, fresh] = smalls.try_emplace(page, s);
    if (fresh) {
      if (s.used != 0xFFFF) ++free_small_pages;
      index(page, s, true);
    } else {
      const Small old = it->second;
      if (old.used != 0xFFFF && s.used == 0xFFFF) --free_small_pages;
      if (old.used == 0xFFFF && s.used != 0xFFFF) ++free_small_pages;
      it->second = s;
      reindex(page, old, s);
    }
    return it;
  }

  // `n` slots (1 to 16) in a small page of the class, from an existing page
  // if one has them; a new page adds 64 KiB to the title's count, unless it
  // stands at the budget.
  [[nodiscard]] std::optional<usize> slots(const Locked& t, u32 n, bool gpu) {
    if (n <= 15) {
      std::optional<u32> found;
      for (usize run = n; run <= 16; ++run) {
        const std::set<u32>& set = runs[gpu ? 1 : 0][run];
        if (!set.empty() && (!found || *set.begin() < *found)) found = *set.begin();
      }
      if (found) {
        Small& entry = smalls.at(*found);
        const Small old = entry;
        // A page indexed by its longest free run has it.
        const u32 slot = first_fit(old.used, n).value_or(0);
        Small s = old;
        s.used = static_cast<u16>(s.used | run_mask(n, slot));
        if (old.used != 0xFFFF && s.used == 0xFFFF) --free_small_pages;
        entry = s;
        reindex(*found, old, s);
        return address(*found) + usize{slot} * kSlot;
      }
    }
    const u64 asked = u64{n} * kSlot;
    if (t.used() == t.budget()) {
      last_fail = SlowFail::SlotBudget;
      refuse(kRefusedBudget, asked);
      return std::nullopt;
    }
    settle();
    const std::optional<u32> page = buddy.take(0);
    if (!page) {
      last_fail = SlowFail::RoomBuddy;
      refuse(kRefusedRoom, asked);
      return std::nullopt;
    }
    if (!commit(*page, 1)) {
      last_fail = SlowFail::RoomCommit;
      buddy.give(*page, 0);
      refuse(kRefusedRoom, asked);
      return std::nullopt;
    }
    t.set_used(t.used() + kPage);
    counted += kPage;
    set_small(*page, Small{gpu, run_mask(n, 0)});
    add(kSmallPages, 1);
    return address(*page);
  }

  // Gives back `n` slots from `at`: a page handed out as a one-page block
  // becomes a small page first, all of its slots handed out; a small page
  // emptied goes back, and takes 64 KiB from the title's count.
  void unslot(const Locked& t, usize at, u32 n, std::string_view what) {
    const std::optional<u32> page = page_of(at);
    if (!page) {
      breach(std::format("{}: {:#x} is outside the arena; nothing is given back", what, at));
      return;
    }
    const u32 slot = static_cast<u32>((at - address(*page)) / kSlot);
    if (n == 0 || slot + n > 16 || at % kSlot != 0) {
      breach(std::format("{}: {} slots from {:#x} do not lie in one small page; nothing is given back", what, n, at));
      return;
    }
    // The page's entry, found once: nothing below changes the small pages
    // before its last use (the hooks cannot reach this state, whose lock
    // this thread holds).
    auto entry = smalls.find(*page);
    if (entry == smalls.end()) {
      const auto it = blocks.find(*page);
      if (it != blocks.end() && it->second.order == 0) {
        const bool gpu = it->second.kind == Kind::Gpu;
        blocks.erase(it);
        // Its 64 KiB stay counted, as the small page's.
        entry = set_small(*page, Small{gpu, 0xFFFF});
        add(kMadeSmall, 1);
      } else {
        breach(std::format("{}: {} slots from {:#x}, a page that is no small page; nothing is given back", what, n, at));
        return;
      }
    }
    Small s = entry->second;
    const u16 mask = run_mask(n, slot);
    if ((s.used & mask) != mask) {
      breach(std::format("{}: {} slots from {:#x}, of which some were not handed out (page {:#06x}); nothing is "
                         "given back",
                         what, n, at, s.used));
      return;
    }
    s.used = static_cast<u16>(s.used & ~mask);
    // The buffers whose memory lies in the slots have their pieces released,
    // and the ray-tracing structures named in them end.
    if (g_hooks.pieces_released != nullptr) g_hooks.pieces_released(at, usize{n} << 12);
    if (g_hooks.rt_released != nullptr) g_hooks.rt_released(at, usize{n} << 12);
    if (s.used != 0) {
      const Small old = entry->second;
      if (old.used == 0xFFFF && s.used != 0xFFFF) ++free_small_pages;
      entry->second = s;
      reindex(*page, old, s);
      return;
    }
    if (entry->second.used != 0xFFFF) --free_small_pages;
    index(*page, entry->second, false);
    smalls.erase(entry);
    give(*page, 0, 1);
    t.set_used(t.used() - kPage);
    counted = counted > kPage ? counted - kPage : 0;
    add(kSmallEmptied, 1);
    // The title's pager unmaps it for both processors.
    texevents::unmapped(address(*page), kPage);
  }
};

std::mutex g_state_mu;
std::optional<State> g_state;

void publish_free_mirrors_locked(u64 used, u64 budget, const State& st) noexcept {
  const u64 budget_free = budget > used ? budget - used : 0;
  const u64 arena_bytes = u64{st.pages} * kPage;
  const u64 arena_uncounted = arena_bytes > st.counted ? arena_bytes - st.counted : 0;
  const u64 small_headroom = u64{st.free_small_pages} * kPage;
  const u64 arena_upper =
      arena_uncounted + small_headroom < arena_uncounted ? ~u64{0} : arena_uncounted + small_headroom;
  const u64 effective_free = budget_free < arena_upper ? budget_free : arena_upper;
  g_known_budget.store(budget, std::memory_order_release);
  g_budget_free_bytes.store(budget_free, std::memory_order_release);
  g_free_bytes.store(effective_free, std::memory_order_release);
}

// Reconciles external mutations to the title's budget word in memory under
// (Locked, g_state_mu). Returns true if the budget rose and waiters should be
// woken after locks are released.
[[nodiscard]] bool reconcile_budget_locked(const Locked& t, const State& st) noexcept {
  const u64 budget_now = t.budget();
  const u64 prev_budget = g_known_budget.load(std::memory_order_relaxed);
  if (budget_now == prev_budget) return false;
  publish_free_mirrors_locked(t.used(), budget_now, st);
  (void)bump_free_epoch();
  return budget_now > prev_budget;
}

// The budget the launch asked for takes the place of the title's, with the
// category budgets lowered in its ratio. Where the launch asked for none and
// the adapter's dedicated memory is under 10 GiB, a third of the smaller of
// that and the process's card budget is asked for instead
// (auto_stream_budget).
//
// The title's budgets are constants its graphics init sets by the console it
// sees, sized for a console's memory; it asks the system nothing. The card's
// memory the layer takes for streamed textures and buffers follows what the
// title streams, so a card with less memory than the console needs the title
// to stream less, and the budgets are the title's own means for that.
// Lowering the pool's alone would refuse loads without telling the title's
// fit what to thin, hence the categories.
//
// Called from open: the title's init calls the pager's init right after it
// has set the budgets, and no hand-out comes before it. A budget is a
// multiple of 64 KiB, as the title counts its use. Only lower: one at or
// above the title's leaves the title's.
void lower_budget() {
  const u64 launch = g_asked.load(std::memory_order_relaxed) & ~u64{0xFFFF};
  const u8 from = launch != 0 ? kBudgetAsked : kBudgetAuto;
  const std::string_view source = launch != 0 ? "--stream-budget" : "auto for this card's memory";
  const u64 physical = g_hooks.host_adapter_memory != nullptr ? g_hooks.host_adapter_memory() : 0;
  const auto figures = cardmem::figures();
  const u64 process = figures ? figures->budget : 0;
  const u64 asked = auto_stream_budget(launch, process, physical);
  if (asked == 0) return;
  const Title& t = title();
  // The title's pool budget, eight bytes in its mapped image.
  const u64 own = read64(t.budget);
  if (own == 0 || asked >= own) {
    log_text(Level::Warn, kModule,
             std::format("streamed memory: the budget asked for ({}) is not below the title's, which stays "
                         "asked_mb={} title_mb={}",
                         source, asked >> 20, own >> 20));
    return;
  }
  u64 categories[kCategories][2] = {};
  for (usize i = 0; i < kCategories; ++i) {
    // The title's ten budgets, eight bytes each, in its mapped image; its
    // init thread is in the pager's init and nothing reads them before a
    // hand-out.
    const usize at = t.categories + i * 8;
    categories[i][0] = read64(at);
    // The 128-bit product over the title's own budget; the quotient fits in
    // 64 bits, the budget asked for being below the title's.
    u64 high = 0, rem = 0;
    const u64 low = _umul128(categories[i][0], asked, &high);
    categories[i][1] = _udiv128(high, low, own, &rem) & ~u64{0xFFFF};
    write64(at, categories[i][1]);
  }
  write64(t.budget, asked);
  g_budget_from.store(from, std::memory_order_relaxed);
  if (fast_admission_enabled()) (void)bump_free_epoch();
  const auto mb = [&](usize k) {
    std::string out;
    for (usize i = 0; i < kCategories; ++i) {
      if (i != 0) out += ", ";
      out += std::format("{:.1f}", static_cast<f64>(categories[i][k]) / 1048576.0);
    }
    return out;
  };
  log_text(Level::Info, kModule,
           std::format("streamed memory: the title's pool budget lowered from {} MB to {} MB ({}), its category "
                       "budgets from {} MB to {} MB",
                       own >> 20, asked >> 20, source, mb(0), mb(1)));
}

// A chunk of a resource map, 24 bytes from +16: {source, destination, size};
// the virtual chunks first.
u64 field(const u8* map, usize i, usize f) noexcept {
  u64 v;
  std::memcpy(&v, map + 16 + 24 * i + 8 * f, 8);
  return v;
}
void set_field(u8* map, usize i, usize f, u64 v) noexcept { std::memcpy(map + 16 + 24 * i + 8 * f, &v, 8); }

u64 estimate_map_total(const u8* map, usize count) noexcept {
  u32 slot_bytes = 0;
  u64 block_bytes = 0;
  for (usize i = 0; i < count; ++i) {
    const u64 s = field(map, i, 2);
    if (s + 4095 < 0x10000)
      slot_bytes += static_cast<u32>((s + 4095) & 0xF000);
    else
      block_bytes += round64k(s);
  }
  return block_bytes + u64{(slot_bytes + 0xFFFF) & 0xFFFF'0000u};
}

struct FastFailVerdict {
  bool failed = false;
  u8 reason = kFailRoom;
  u64 bytes = 0;
};

[[nodiscard]] FastFailVerdict classify_fast_fail(const u8* map, usize virtuals, usize count, u64 total,
                                                 u32 seen) noexcept {
  if (total > g_budget_free_bytes.load(std::memory_order_acquire)) {
    return {true, kFailBudget, total};
  }
  const auto chunk_asked_bytes = [](u64 s) noexcept -> u64 {
    return s < kBig ? u64{slots_for(s)} * kSlot : round64k(s);
  };
  if (total > g_free_bytes.load(std::memory_order_acquire)) {
    return {true, kFailRoom, chunk_asked_bytes(field(map, 0, 2))};
  }
  if (seen == 0) return {};
  const u64 s0 = field(map, 0, 2);
  const usize cls0 = chunk_size_class(s0, 0 >= virtuals);
  if (g_fail_epoch[cls0].load(std::memory_order_acquire) == seen) {
    return {true, g_fail_reason[cls0].load(std::memory_order_relaxed), chunk_asked_bytes(s0)};
  }
  for (usize i = 1; i < count; ++i) {
    const u64 si = field(map, i, 2);
    if (si < kBig) continue;
    const usize clsi = chunk_size_class(si, i >= virtuals);
    if (g_fail_epoch[clsi].load(std::memory_order_acquire) == seen) {
      return {true, kFailRoom, round64k(si)};
    }
  }
  return {};
}

void starve_fast() noexcept {
  if (g_installed.load(std::memory_order_acquire)) {
    write_starved(g_title.starved, 1);
  }
}

void note_fast_refusal(const FastFailVerdict& v) noexcept {
  g_fast_refusals.fetch_add(1, std::memory_order_relaxed);
  if (v.reason == kFailBudget) {
    starve_fast();
    refuse(kRefusedBudget, v.bytes);
  } else if (v.reason == kFailSlotBudget) {
    starve_fast();
    refuse(kRefusedBudget, v.bytes);
    add(kRefusedMaps, 1);
  } else {
    refuse(kRefusedRoom, v.bytes);
    add(kRefusedMaps, 1);
  }
}

// The trim of the chunk at `at`, `size` bytes, to its first `kept` slots
// (the title's release of a map with a page count): the 64 KiB pages past
// the kept slots' go back (and leave the title's count), and the kept slots'
// last page becomes a small page whose slots past them go back.
void trim(State& st, const Locked& t, usize at, u64 size, u16 kept) {
  add(kTrims, 1);
  const u64 keep = ((u64{kept} << 12) + 0xFFFF) & 0x1FFF'0000;
  const u64 gone = ((size + 4095) & ~u64{0xFFFF}) - keep;
  if (size >= kBig) {
    const std::optional<u32> page = st.page_of(at);
    const auto it = page && st.address(*page) == at ? st.blocks.find(*page) : st.blocks.end();
    if (it == st.blocks.end()) {
      breach(std::format("a trim of {:#x}+{:#x}, which is no block; nothing is given back", at, size));
      return;
    }
    const Block b = it->second;
    if (b.order != 0 || gone != 0) {
      // The title's trim writer trims chunks of at most 64 KiB, which are
      // one page.
      breach(std::format("a trim of {:#x}+{:#x} to {} slots, a block of {} pages: not a shape the title makes; the "
                         "chunk is kept whole",
                         at, size, kept, u32{1} << b.order));
      return;
    }
    const u32 past = kept & 0xFu;
    if (past != 0) st.unslot(t, at + (usize{kept} << 12), 16 - past, "a trim");
    return;
  }
  // A chunk of slots: the slots past the kept ones go back. Under 61441
  // bytes the title's own arithmetic would also give back a range of pages
  // that is not there (its 64 KiB rounding of the size is 0 and of the kept
  // slots is not).
  if (gone != 0)
    breach(std::format("a trim of the small chunk {:#x}+{:#x} to {} slots, which the title's release would mishandle; "
                       "its slots past those go back",
                       at, size, kept));
  const u32 n = slots_for(size);
  if (u32{kept} < n) st.unslot(t, at + (usize{kept} << 12), n - u32{kept}, "a trim of a small chunk");
}

std::mutex g_refusals_mu;
Refusals g_refusals;
// Refusals::held as of the last report, so a report with nothing refused and
// nothing held skips the lock.
std::atomic<bool> g_refusals_held{false};

// The title's streamed pool's use and budget, in bytes; read without its
// lock, for the log.
std::pair<u64, u64> title_use() {
  const Title& t = title();
  return {read64(t.used), read64(t.budget)};
}

}  // namespace

namespace detail {

std::string_view budget_from(u8 from) noexcept {
  switch (from) {
    case kBudgetAsked: return "asked for at launch";
    case kBudgetAuto: return "automatic for this card's memory";
    default: return "the title's own";
  }
}

Buddy::Buddy(u32 pages) : free(kMaxOrder + 1) {
  u32 at = 0;
  while (at < pages) {
    u32 order = 0;
    for (u32 k = kMaxOrder + 1; k-- > 0;)
      if (at % (u32{1} << k) == 0 && u64{at} + (u64{1} << k) <= u64{pages}) {
        order = k;
        break;
      }
    free[order].insert(at);
    at += u32{1} << order;
  }
}

std::optional<u32> Buddy::take(usize order) {
  std::optional<std::pair<usize, u32>> best;
  for (usize k = order; k <= kMaxOrder; ++k)
    if (!free[k].empty() && (!best || *free[k].begin() < best->second)) best = std::pair(k, *free[k].begin());
  if (!best) return std::nullopt;
  usize k = best->first;
  const u32 at = best->second;
  free[k].erase(at);
  while (k > order) {
    k -= 1;
    free[k].insert(at + (u32{1} << k));
  }
  return at;
}

void Buddy::give(u32 at, usize order) {
  while (order < kMaxOrder) {
    const u32 buddy = at ^ (u32{1} << order);
    if (free[order].erase(buddy) == 0) break;
    at = at < buddy ? at : buddy;
    order += 1;
  }
  free[order].insert(at);
}

std::optional<std::pair<Refused, std::optional<Refusals::Clock::duration>>> Refusals::note(Clock::time_point now,
                                                                                           Refused r) {
  const auto add_sat = [](u64 a, u64 b) { return a + b < a ? ~u64{0} : a + b; };
  // Saturating: an estimate of garbage must not wrap the sums.
  sum.budget = add_sat(sum.budget, r.budget);
  sum.budget_bytes = add_sat(sum.budget_bytes, r.budget_bytes);
  sum.room = add_sat(sum.room, r.room);
  sum.room_bytes = add_sat(sum.room_bytes, r.room_bytes);
  if (sum.budget == 0 && sum.room == 0) return std::nullopt;
  std::optional<Clock::duration> since;
  if (said) since = now > *said ? now - *said : Clock::duration::zero();
  if (since && *since < kRefusalsEvery) return std::nullopt;
  said = now;
  const Refused out = sum;
  sum = {};
  return std::pair(out, since);
}

std::string refusals_line(Refused r, std::optional<std::chrono::steady_clock::duration> since, u64 used, u64 budget,
                          std::string_view from) {
  const auto mb = [](u64 b) { return static_cast<f64>(b) / static_cast<f64>(1 << 20); };
  const std::string when =
      since ? std::format("in the last {} s", std::chrono::duration_cast<std::chrono::seconds>(*since).count())
            : std::string("since the start");
  return std::format("streamed memory: {} {} of {:.1f} MB in all for the title's budget and {} of {:.1f} MB for room in "
                     "the arena {} (in use {:.1f} MB of a {:.1f} MB budget, {}); while refused, the title may show "
                     "lower-detail or missing streamed models and textures",
                     r.budget, r.budget == 1 ? "refusal" : "refusals", mb(r.budget_bytes), r.room, mb(r.room_bytes),
                     when, mb(used), mb(budget), from);
}

std::array<u64, kCounts> take_counts() noexcept {
  std::array<u64, kCounts> n{};
  for (usize i = 0; i < kCounts; ++i) n[i] = g_frame[i].exchange(0, std::memory_order_relaxed);
  return n;
}

std::pair<u64, usize> counted_resting() {
  const std::lock_guard guard(g_state_mu);
  return g_state ? std::pair(g_state->counted, g_state->resting.size()) : std::pair(u64{0}, usize{0});
}

u64 breaches() noexcept { return g_breaches.load(std::memory_order_relaxed); }
u64 committed_bytes() noexcept { return g_committed.load(std::memory_order_relaxed); }

bool park_enabled() { return read_park_switch(); }
bool fastfail_enabled() { return fast_admission_enabled(); }
u64 free_bytes_mirror() noexcept { return g_free_bytes.load(std::memory_order_acquire); }
u32 free_epoch() noexcept { return g_free_epoch.load(std::memory_order_acquire); }
u32 fail_epoch(usize cls) noexcept {
  return cls < kSizeClasses ? g_fail_epoch[cls].load(std::memory_order_acquire) : 0;
}
u32 park_waiters() noexcept { return g_park_waiters.load(std::memory_order_acquire); }
ParkStats park_stats() noexcept {
  return {
      .fast_refusals = g_fast_refusals.load(std::memory_order_relaxed),
      .park_waits = g_park_waits.load(std::memory_order_relaxed),
      .park_wakes = g_park_wakes.load(std::memory_order_relaxed),
      .wake_broadcasts = g_wake_broadcasts.load(std::memory_order_relaxed),
      .stagnant_skips = g_stagnant_skips.load(std::memory_order_relaxed),
  };
}
void set_park_timeout_ms_for_tests(u32 ms) noexcept {
  g_park_timeout_ms.store(ms, std::memory_order_relaxed);
  g_stagnant_epoch.store(0, std::memory_order_release);
  g_stagnant_timeouts.store(0, std::memory_order_release);
  g_stagnant_window_ns.store(0, std::memory_order_release);
}

void reset() {
  {
    const std::lock_guard guard(g_state_mu);
    g_state.reset();
  }
  {
    const std::lock_guard guard(g_refusals_mu);
    g_refusals = {};
  }
  g_refusals_held.store(false, std::memory_order_relaxed);
  g_installed.store(false, std::memory_order_release);
  g_title = {};
  g_in_flight = nullptr;
  g_asked.store(0, std::memory_order_relaxed);
  g_arena[0].store(0, std::memory_order_relaxed);
  g_arena[1].store(0, std::memory_order_relaxed);
  g_reserved.store(0, std::memory_order_relaxed);
  g_budget_from.store(kBudgetTitles, std::memory_order_relaxed);
  for (auto& c : g_frame) c.store(0, std::memory_order_relaxed);
  g_breaches.store(0, std::memory_order_relaxed);
  g_committed.store(0, std::memory_order_relaxed);
  g_park_switch.store(0, std::memory_order_release);
  g_fastfail_switch.store(0, std::memory_order_release);
  t_non_parking_thread = 0;
  g_arena_opened.store(false, std::memory_order_release);
  g_free_bytes.store(0, std::memory_order_release);
  g_budget_free_bytes.store(0, std::memory_order_release);
  g_known_budget.store(0, std::memory_order_release);
  for (usize i = 0; i < kSizeClasses; ++i) {
    g_fail_epoch[i].store(0, std::memory_order_release);
    g_fail_reason[i].store(kFailRoom, std::memory_order_relaxed);
  }
  g_fast_refusals.store(0, std::memory_order_relaxed);
  g_park_waits.store(0, std::memory_order_relaxed);
  g_park_wakes.store(0, std::memory_order_relaxed);
  g_wake_broadcasts.store(0, std::memory_order_relaxed);
  g_stagnant_skips.store(0, std::memory_order_relaxed);
  g_park_timeout_ms.store(kParkTimeoutMs, std::memory_order_relaxed);
  g_stagnant_epoch.store(0, std::memory_order_release);
  g_stagnant_timeouts.store(0, std::memory_order_release);
  g_stagnant_window_ns.store(0, std::memory_order_release);
  if (g_park_waiters.load(std::memory_order_acquire) > 0) {
    (void)bump_free_epoch();
    wake_parked_waiters();
  } else {
    g_free_epoch.store(1, std::memory_order_release);
  }
}

}  // namespace detail

void set_pager_hooks(const PagerHooks& hooks) noexcept { g_hooks = hooks; }
const PagerHooks& pager_hooks() noexcept { return g_hooks; }

void mark_non_parking_thread() noexcept { t_non_parking_thread = 1; }

bool runtime_caller_may_park() noexcept {
  if (t_non_parking_thread != 0) return false;
  PWSTR wide = nullptr;
  if (SUCCEEDED(::GetThreadDescription(::GetCurrentThread(), &wide)) && wide != nullptr) {
    char buf[64]{};
    usize len = 0;
    for (const wchar_t* c = wide; *c != 0 && len < sizeof(buf); ++c) {
      buf[len++] = (*c >= 0x20 && *c < 0x7f) ? static_cast<char>(*c) : '?';
    }
    ::LocalFree(wide);
    if (len > 0 && detail::is_non_parking_thread_name(std::string_view(buf, len))) {
      t_non_parking_thread = 1;
      return false;
    }
  }
  return true;
}

bool meets_window(u64 at, u64 len) noexcept {
  const u64 base = g_arena[0].load(std::memory_order_relaxed), size = g_reserved.load(std::memory_order_relaxed);
  const u64 span = len > 1 ? len : 1;
  const u64 end = at + span < at ? ~u64{0} : at + span;
  return size != 0 && at < base + size && base < end;
}

bool in_arena(usize at, usize len) noexcept {
  const usize base = g_arena[0].load(std::memory_order_relaxed), size = g_arena[1].load(std::memory_order_relaxed);
  return size != 0 && at >= base && at + len >= at && at + len <= base + size;
}

void install(const Title& where, bool (*in_flight)(usize, usize), std::optional<u64> budget) {
  // The first install's title and question stay.
  if (!g_installed.load(std::memory_order_acquire)) {
    g_title = where;
    g_in_flight = in_flight;
    g_installed.store(true, std::memory_order_release);
  }
  g_asked.store(budget.value_or(0), std::memory_order_relaxed);
}

void open(usize base, usize len) {
  (void)fast_admission_enabled();
  const u32 pages = static_cast<u32>(len / kPage);
  g_reserved.store(len, std::memory_order_relaxed);
  g_arena[0].store(base, std::memory_order_relaxed);
  g_arena[1].store(usize{pages} * kPage, std::memory_order_relaxed);
  {
    const std::lock_guard guard(g_state_mu);
    g_state.emplace(base, pages);
  }
  lower_budget();
  {
    const std::lock_guard guard(g_state_mu);
    if (g_state) {
      const bool installed = g_installed.load(std::memory_order_acquire);
      const u64 used = installed && g_title.used != 0 ? read64(g_title.used) : 0;
      const u64 budget = installed && g_title.budget != 0 ? read64(g_title.budget) : 0;
      publish_free_mirrors_locked(used, budget, *g_state);
      for (auto& f : g_fail_epoch) f.store(0, std::memory_order_release);
      g_arena_opened.store(true, std::memory_order_release);
      (void)bump_free_epoch();
    }
  }
  wake_parked_waiters();
  if (log_cap() >= Level::Debug)
    log_text(Level::Debug, kModule,
             std::format("streamed memory: the layer's allocator serves the pager's hand-outs from this arena (both "
                         "of the pager's windows) base={:#x} len={:#x}",
                         base, usize{pages} * kPage));
  // A structure buffer made before the range was known may meet it (counted).
  if (g_hooks.rt_window_opened != nullptr) g_hooks.rt_window_opened(base, len);
}

void not_reserved(usize len) {
  log_text(Level::Error, kModule,
           std::format("streamed memory: the arena could not be reserved; the pager's windows stay unset len={:#x}",
                       len));
}

bool alloc_map(u8* map) {
  if (!fast_admission_enabled()) {
    const Locked t;
    const usize virtuals = map[0], physicals = map[1];
    const usize count = virtuals + physicals;
    const auto size = [&](usize i) { return field(map, i, 2); };
    // The title's estimate before any hand-out: blocks by their 64 KiB, the
    // slots of the small chunks (4 KiB each, summed in 32 bits) by the 64 KiB
    // pages they would fill together.
    const u64 total = estimate_map_total(map, count);
    if (t.used() + total > t.budget()) {
      t.starve();
      refuse(kRefusedBudget, total);
      return false;
    }
    const std::lock_guard guard(g_state_mu);
    if (!g_state) {
      breach("a resource map's hand-out before the arena was opened; it is refused");
      return false;
    }
    State& st = *g_state;
    usize done = 0;
    for (usize i = 0; i < count; ++i) {
      const u64 s = size(i);
      const bool gpu = i >= virtuals;
      const std::optional<usize> at =
          s < kBig ? st.slots(t, slots_for(s), gpu) : st.block(round64k(s), gpu ? Kind::Gpu : Kind::Cpu);
      if (!at) break;
      set_field(map, i, 1, *at);
      done += 1;
    }
    if (done < count) {
      // What was handed out goes back, the last first; the title's count keeps
      // only what its small pages did.
      for (usize i = done; i-- > 0;) {
        const u64 s = size(i);
        const usize at = static_cast<usize>(field(map, i, 1));
        if (s < kBig)
          st.unslot(t, at, slots_for(s), "a refused map's hand-out back");
        else
          (void)st.unblock(at, round64k(s), i >= virtuals ? Kind::Gpu : Kind::Cpu, "a refused map's hand-out back");
      }
      add(kRefusedMaps, 1);
      return false;
    }
    for (usize i = 0; i < count; ++i) {
      const u64 s = size(i);
      const bool gpu = i >= virtuals;
      if (s >= kBig) {
        t.set_used(t.used() + round64k(s));
        add(gpu ? kBlocksGpu : kBlocksCpu, 1);
      } else {
        add(gpu ? kSlotsGpu : kSlotsCpu, 1);
      }
    }
    t.peak();
    // The title's map takes its first chunk's address as its base (whatever
    // +24 holds when the map is empty).
    std::memcpy(map + 8, map + 24, 8);
    return true;
  }

  // LARP_NEO_PAGER_PARK=1: compute total from caller-owned map before taking
  // any lock and check lock-free admission mirrors first.
  const usize virtuals = map[0], physicals = map[1];
  const usize count = virtuals + physicals;
  const auto size = [&](usize i) { return field(map, i, 2); };
  const u64 total = estimate_map_total(map, count);

  if (count > 0 && g_installed.load(std::memory_order_acquire) && g_arena_opened.load(std::memory_order_acquire)) {
    const auto live_budget = []() noexcept -> u64 { return g_title.budget != 0 ? read64(g_title.budget) : 0; };
    if (live_budget() == g_known_budget.load(std::memory_order_acquire)) {
      u32 seen = g_free_epoch.load(std::memory_order_acquire);
      const FastFailVerdict initial = classify_fast_fail(map, virtuals, count, total, seen);
      if (initial.failed) {
        if (!caller_may_park() || !park_budget_allows(seen)) {
          note_fast_refusal(initial);
          return false;
        }
        for (u32 attempt = 0; attempt < 4; ++attempt) {
          if (live_budget() != g_known_budget.load(std::memory_order_acquire)) break;
          if (attempt > 0 && !park_budget_allows(seen)) break;
          g_park_waiters.fetch_add(1, std::memory_order_seq_cst);
          const u32 recheck_epoch = g_free_epoch.load(std::memory_order_seq_cst);
          const FastFailVerdict recheck =
              (recheck_epoch == seen && live_budget() == g_known_budget.load(std::memory_order_acquire))
                  ? classify_fast_fail(map, virtuals, count, total, seen)
                  : FastFailVerdict{};
          if (recheck.failed) {
            g_park_waits.fetch_add(1, std::memory_order_relaxed);
            const u32 timeout_ms = g_park_timeout_ms.load(std::memory_order_relaxed);
            (void)::WaitOnAddress(&g_free_epoch, &seen, sizeof(seen), timeout_ms);
            const u32 post_epoch = g_free_epoch.load(std::memory_order_acquire);
            note_park_return(seen, post_epoch);
            g_park_waiters.fetch_sub(1, std::memory_order_seq_cst);
            seen = post_epoch;
            break;
          }
          g_park_waiters.fetch_sub(1, std::memory_order_seq_cst);
          seen = recheck_epoch;
          if (!classify_fast_fail(map, virtuals, count, total, seen).failed) break;
        }
        if (live_budget() == g_known_budget.load(std::memory_order_acquire)) {
          const FastFailVerdict final_check = classify_fast_fail(map, virtuals, count, total, seen);
          if (final_check.failed) {
            note_fast_refusal(final_check);
            return false;
          }
        }
      }
    }
  }

  u32 slow_fail_seen = 0;
  bool slow_should_park = false;
  bool woke_budget_rise = false;
  bool allocated = false;
  {
    const Locked t;
    const std::lock_guard guard(g_state_mu);
    if (!g_state) {
      if (t.used() + total > t.budget()) {
        t.starve();
        refuse(kRefusedBudget, total);
      } else {
        breach("a resource map's hand-out before the arena was opened; it is refused");
      }
      return false;
    }
    State& st = *g_state;
    woke_budget_rise = reconcile_budget_locked(t, st);
    const u64 used_before = t.used();
    const u64 budget_now = t.budget();
    if (used_before + total > budget_now) {
      t.starve();
      refuse(kRefusedBudget, total);
      publish_free_mirrors_locked(used_before, budget_now, st);
      slow_fail_seen = g_free_epoch.load(std::memory_order_acquire);
      slow_should_park = caller_may_park();
    } else {
      usize done = 0;
      st.last_fail = SlowFail::None;
      for (usize i = 0; i < count; ++i) {
        const u64 s = size(i);
        const bool gpu = i >= virtuals;
        const std::optional<usize> at =
            s < kBig ? st.slots(t, slots_for(s), gpu) : st.block(round64k(s), gpu ? Kind::Gpu : Kind::Cpu);
        if (!at) break;
        set_field(map, i, 1, *at);
        done += 1;
      }
      if (done < count) {
        const SlowFail first_fail = done == 0 ? st.last_fail : SlowFail::None;
        for (usize i = done; i-- > 0;) {
          const u64 s = size(i);
          const usize at = static_cast<usize>(field(map, i, 1));
          if (s < kBig)
            st.unslot(t, at, slots_for(s), "a refused map's hand-out back");
          else
            (void)st.unblock(at, round64k(s), i >= virtuals ? Kind::Gpu : Kind::Cpu, "a refused map's hand-out back");
        }
        add(kRefusedMaps, 1);
        const u64 used_after = t.used();
        if (first_fail == SlowFail::SlotBudget || (budget_now > 0 && used_after >= starve_high_watermark(budget_now))) {
          t.starve();
        }
        publish_free_mirrors_locked(used_after, budget_now, st);
        slow_fail_seen = g_free_epoch.load(std::memory_order_acquire);
        if (done == 0 && count >= 1) {
          const u64 s0 = size(0);
          const usize cls0 = chunk_size_class(s0, 0 >= virtuals);
          if (first_fail == SlowFail::SlotBudget) {
            g_fail_reason[cls0].store(kFailSlotBudget, std::memory_order_relaxed);
            g_fail_epoch[cls0].store(slow_fail_seen, std::memory_order_release);
          } else if (first_fail == SlowFail::RoomBuddy && st.resting.empty()) {
            g_fail_reason[cls0].store(kFailRoom, std::memory_order_relaxed);
            g_fail_epoch[cls0].store(slow_fail_seen, std::memory_order_release);
          }
        }
        slow_should_park = caller_may_park();
      } else {
        for (usize i = 0; i < count; ++i) {
          const u64 s = size(i);
          const bool gpu = i >= virtuals;
          if (s >= kBig) {
            t.set_used(t.used() + round64k(s));
            add(gpu ? kBlocksGpu : kBlocksCpu, 1);
          } else {
            add(gpu ? kSlotsGpu : kSlotsCpu, 1);
          }
        }
        t.peak();
        const u64 used_after = t.used();
        if (budget_now > 0 && used_after >= starve_high_watermark(budget_now)) {
          t.starve();
        }
        publish_free_mirrors_locked(used_after, budget_now, st);
        std::memcpy(map + 8, map + 24, 8);
        allocated = true;
      }
    }
  }
  if (woke_budget_rise) {
    wake_parked_waiters();
  }
  if (allocated) return true;
  if (slow_should_park) {
    park_on_epoch(slow_fail_seen);
  }
  return false;
}

void free_map(u8* map) {
  const bool fast = fast_admission_enabled();
  bool should_wake = false;
  {
    const Locked t;
    usize virtuals = map[0];
    const usize physicals = map[1];
    u16 kept;
    std::memcpy(&kept, map + 2, 2);
    const std::lock_guard guard(g_state_mu);
    if (!g_state) {
      breach("a resource map's release before the arena was opened; nothing is given back");
      return;
    }
    State& st = *g_state;
    // The first physical chunk, as the header says.
    const usize first_physical = virtuals;
    if (kept != 0 && virtuals != 0) {
      const usize i = virtuals - 1;
      trim(st, t, static_cast<usize>(field(map, i, 1)), field(map, i, 2), kept);
      virtuals -= 1;
    } else if (kept != 0) {
      breach("a map with a page count and no virtual chunk; the count is not read");
    }
    if (kept != 0 && physicals != 0)
      breach(
          std::format("a map with a page count and {} physical chunks: the title's release walks its chunks from "
                      "the first to one before the last, as here",
                      physicals));
    for (usize i = 0; i < virtuals + physicals; ++i) {
      const usize at = static_cast<usize>(field(map, i, 1));
      const u64 size = field(map, i, 2);
      const bool gpu = i >= first_physical;
      if (size < kBig) {
        st.unslot(t, at, slots_for(size), "a map's small chunk");
        add(gpu ? kFreedSlotsGpu : kFreedSlotsCpu, 1);
        continue;
      }
      const u64 bytes = round64k(size);
      if (!st.unblock(at, bytes, gpu ? Kind::Gpu : Kind::Cpu, "a map's chunk")) continue;
      t.set_used(t.used() - bytes);
      add(gpu ? kFreedGpu : kFreedCpu, 1);
      if (gpu) texevents::unmapped(at, static_cast<usize>(bytes));
    }
    if (fast) {
      const u64 used_now = t.used();
      const u64 budget_now = t.budget();
      if (budget_now > 0) {
        if (used_now <= starve_low_watermark(budget_now)) {
          t.unstarve();
        } else if (used_now >= starve_high_watermark(budget_now)) {
          t.starve();
        }
      }
      publish_free_mirrors_locked(used_now, budget_now, st);
      (void)bump_free_epoch();
      should_wake = true;
    }
  }
  if (should_wake) {
    wake_parked_waiters();
  }
}

void line(f64 frames) {
  if (g_arena[1].load(std::memory_order_relaxed) == 0) return;
  if (fast_admission_enabled()) {
    (void)bump_free_epoch();
    wake_parked_waiters();
  }
  const std::array<u64, kCounts> n = take_counts();
  std::array<f64, kCounts> c{};
  for (usize i = 0; i < kCounts; ++i) c[i] = static_cast<f64>(n[i]) / frames;
  const auto mb = [](u64 b) { return static_cast<f64>(b) / static_cast<f64>(1 << 20); };
  const Refused refused{n[kRefusedBudget], n[kRefusedBudgetBytes], n[kRefusedRoom], n[kRefusedRoomBytes]};
  std::optional<std::pair<Refused, std::optional<SteadyClock::duration>>> said;
  if (must_note(refused, g_refusals_held.load(std::memory_order_relaxed))) {
    const std::lock_guard guard(g_refusals_mu);
    said = g_refusals.note(SteadyClock::now(), refused);
    g_refusals_held.store(g_refusals.held(), std::memory_order_relaxed);
  }
  if (said) {
    const auto [used, budget] = title_use();
    log_text(Level::Info, kModule,
             refusals_line(said->first, said->second, used, budget,
                           budget_from(g_budget_from.load(std::memory_order_relaxed))));
  }
  // The registry walk and the allocator's lock below are only for the debug
  // line: a hidden line stops no thread.
  if (log_cap() < Level::Debug) return;
  const auto [counted, resting] = counted_resting();
  const auto [used, budget] = title_use();
  u64 textures = 0, texture_bytes = 0, texture_pages = 0;
  if (g_hooks.texevents_placed_in != nullptr)
    g_hooks.texevents_placed_in(g_arena[0].load(std::memory_order_relaxed), g_arena[1].load(std::memory_order_relaxed),
                                &textures, &texture_bytes, &texture_pages);
  log_text(
      Level::Debug, kModule,
      std::format(
          "streamed memory per frame (the layer's allocator): handed out {:.1f} CPU blocks, {:.1f} GPU blocks, {:.1f} "
          "CPU slot runs, {:.1f} GPU slot runs ({:.1f} new small pages); given back {:.1f} CPU blocks, {:.1f} GPU "
          "blocks, {:.1f} CPU slot runs, {:.1f} GPU slot runs ({:.1f} small pages emptied, {:.2f} trims, {:.2f} blocks "
          "made small pages); refused {:.2f} for the budget, {:.2f} maps undone, {:.2f} for room in the arena; blocks "
          "given back under a read {:.2f} (resting now {}); now in use {:.1f} MB by its count, {:.1f} MB by the "
          "title's (g_mem_stream_pool_used, budget {:.1f} MB), arena committed {:.1f} MB ({:.1f} commits and {:.1f} "
          "decommits a frame, {:.3f} ms in them); {:.1f} asks whether a storage read writes a block, {:.3f} ms in "
          "them; textures placed in it now {} of {:.1f} MB, {:.1f} MB of that on pages that hold nothing else; loaded "
          "textures' pages given up to the system since the start {:.1f} MB; broken invariants since the start {}",
          c[kBlocksCpu], c[kBlocksGpu], c[kSlotsCpu], c[kSlotsGpu], c[kSmallPages], c[kFreedCpu], c[kFreedGpu],
          c[kFreedSlotsCpu], c[kFreedSlotsGpu], c[kSmallEmptied], c[kTrims], c[kMadeSmall], c[kRefusedBudget],
          c[kRefusedMaps], c[kRefusedRoom], c[kRested], resting, mb(counted), mb(used), mb(budget),
          mb(g_committed.load(std::memory_order_relaxed)), c[kCommits], c[kDecommits], c[kSystemNs] / 1e6,
          c[kInFlightAsks], c[kInFlightNs] / 1e6, textures, mb(texture_bytes), mb(texture_pages),
          mb(mips::given_up_bytes()), g_breaches.load(std::memory_order_relaxed)));
}

void install_hooks() {
  resource::ResourceHooks r = resource::resource_hooks();
  r.pager_in_arena = [](usize at, usize len) { return in_arena(at, len); };
  resource::set_resource_hooks(r);
  mips::MipsHooks m = mips::mips_hooks();
  m.pager_in_arena = [](usize at, usize len) { return in_arena(at, len); };
  mips::set_mips_hooks(m);
}

}  // namespace larp::gpu::pager
