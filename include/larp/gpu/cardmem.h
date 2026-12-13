// The card's memory as one budget for the whole layer: what the system
// allows, what the layer aims to stay under, and what each pool may be asked
// to give up for it (port of larp-gpu cardmem.rs).
//
// The system accounts a budget of the card's own memory to the process and
// does not refuse what goes past it: it moves the excess to the PC's memory,
// and frames take seconds until the device is removed. Nothing of the
// title's sizes itself by the host's card, so the bound is the layer's to
// keep. gpu/hostmem.h is the account of what each pool holds; this is what
// is done with it.
//
// The figures: the system's budget and use are asked once a frame and held,
// so every reader in a frame goes by the same figures. The launch may name a
// lower budget (ask).
//
// The target is the budget less a margin (Figures::target): the layer aims
// to keep the use at or under it.
//
// The classes: a pool is of one class (Class), which says what is done with
// it when the use nears the target, in this order: a cache is dropped (the
// kept mip textures; free space of the layer's heaps); what can be placed in
// the PC's memory instead is placed there (may_place); the title's own
// demand is left to the title (the player can ask for coarser streamed
// textures, ask_texture_drop); the rest is required and never refused.
//
// What was given up is counted and said with the account's line (line).
//
// The host's figures go through CardmemHooks.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <string_view>

#include "larp/core/base.h"
#include "larp/gpu/hostmem.h"

namespace larp::gpu::cardmem {

// What may be done with a pool's memory when the use nears the target, in
// the order it is done.
enum class Class : usize {
  Cache = 0,    // held to save work, made again from what the title or the layer still has: dropped first
  Placeable,    // on the card for speed, with a variant in the PC's memory
  TitleDemand,  // what the title streams, bounded by its own stream budget
  Required,     // what the title's frame cannot do without
};
inline constexpr usize kClasses = 4;
// Every class's name in the line, in Class's order.
inline constexpr std::array<std::string_view, kClasses> kClassNames = {"cache", "placeable", "the title's streaming",
                                                                       "required"};

// The class of `pool`'s memory on the card. The streamed textures are two
// classes in one pool: the kept ones are a cache, counted apart by the
// caller.
[[nodiscard]] constexpr Class class_of(hostmem::Pool pool) noexcept {
  using hostmem::Pool;
  switch (pool) {
    case Pool::Streamed:
    case Pool::Geometry: return Class::TitleDemand;
    case Pool::Copies:
    case Pool::Bind: return Class::Placeable;
    default: return Class::Required;
  }
}

// The launch names a budget of the card's memory, in bytes: it takes the
// place of the system's where it is lower. Call before the title runs.
void ask(std::optional<u64> budget);

// The least margin between the budget and the target, and the bounds of
// Figures::reserve.
inline constexpr u64 kMarginLeast = u64{256} << 20;
inline constexpr u64 kSmallMarginLeast = u64{160} << 20;
inline constexpr u64 kReserveLeast = u64{256} << 20;
inline constexpr u64 kReserveMost = u64{1} << 30;

// The card's memory as the layer goes by it, in bytes.
struct Figures {
  u64 budget = 0;  // the system's, or the launch's where that is lower
  u64 system = 0;  // the system's own budget
  u64 used = 0;    // the card's own memory in use, by the system's count

  // What the layer aims to stay under: the budget less a sixteenth of it, at
  // least kMarginLeast.
  [[nodiscard]] constexpr u64 target() const noexcept {
    const u64 margin = budget / 16 > kMarginLeast ? budget / 16 : kMarginLeast;
    return budget > margin ? budget - margin : 0;
  }
  // Upstream #5690 target: budget less a thirty-second of it, at least 160 MiB.
  [[nodiscard]] constexpr u64 target_small_margin() const noexcept {
    const u64 margin = budget / 32 > kSmallMarginLeast ? budget / 32 : kSmallMarginLeast;
    return budget > margin ? budget - margin : 0;
  }
  // The free space the streamed textures' heaps are held at while the use is
  // near the target: a sixteenth of the budget, between kReserveLeast and
  // kReserveMost.
  [[nodiscard]] constexpr u64 reserve() const noexcept {
    const u64 r = budget / 16;
    return r < kReserveLeast ? kReserveLeast : r > kReserveMost ? kReserveMost : r;
  }
};

// Whether LARP_NEO_STREAM_PRESSURE=1 is enabled (upstream #5690 6 GB streaming
// pressure controller, 32 MiB D3D12MA texture heaps, 1/32 target margin, and
// 2400 MiB stream budget floor).
[[nodiscard]] bool stream_pressure_enabled();
[[nodiscard]] u64 effective_target(const Figures& f);

// The card's memory as the layer goes by it this frame; none: the system
// reports no figures, or no host is made yet.
[[nodiscard]] std::optional<Figures> figures();

// A recent sample of streamed heap and allocated bytes for reporting.
[[nodiscard]] std::optional<std::array<u64, 2>> sampled_streamed_bytes();

// The player's texture detail: `levels` below the title's choice (0 to 2).
void ask_texture_drop(u32 levels);
// The levels below the title's choice; read at every band the title chooses.
[[nodiscard]] u32 texture_drop() noexcept;
// The levels below the title's choice for `band` (0 coarsest/farthest, 3
// finest/nearest): max(texture_drop(), adaptive_drop(pressure_level(), band))
// when LARP_NEO_STREAM_PRESSURE=1, else texture_drop().
[[nodiscard]] u32 band_drop(u32 band) noexcept;
// Steps streaming pressure once per title frame (no-op when off or same frame).
void pressure_tick(u64 frame);
// Current streaming pressure level (0 to 4).
[[nodiscard]] u32 pressure_level() noexcept;
// The title's band choice is the layer's: ask_texture_drop reaches it.
void texture_drop_placed() noexcept;
// The texture detail's line for the menu: empty when it takes effect.
[[nodiscard]] std::string texture_drop_status();

// Whether the streamed textures' heaps may grow by `bytes`: the use, with
// heap growth and approved placements since the frame's look, stays at
// or under the target. With no figures, they may.
[[nodiscard]] bool may_grow(u64 bytes);
// Whether a copy of title memory of `bytes` may be made in the card's memory
// instead of the PC's: with it the use stays under four fifths of the
// budget. Count both streamed heap growth and earlier approvals.
[[nodiscard]] bool may_place(u64 bytes);
// An opt-in whole geometry buffer requires both known dedicated memory and
// a current budget. A successful check charges this frame's placement quota.
[[nodiscard]] bool reserve_geometry(u64 dedicated, u64 bytes);
// Whether the host copies of the title's alias pool share memory as the
// title's resources share pages: on a card whose budget is under 10 GiB;
// LARP_ALIAS_SHARE=1 or 0 says it for the run.
[[nodiscard]] bool share_pool();

// What was given up and what went past the target, since the last line.
inline constexpr usize kLooks = 0, kLooksOver = 1;
// Kept textures dropped for the target, and their bytes.
inline constexpr usize kKeptDropped = 2, kKeptDroppedBytes = 3;
// Textures placed in a heap made past the target, and textures larger than a
// heap, given one of their own.
inline constexpr usize kPastTarget = 4, kOwnHeap = 5;
// Streamed textures placed; those of them placed on 4 KiB, and the bytes
// that took less than the default alignment would have.
inline constexpr usize kPlaced = 6, kPlacedSmall = 7, kPlacedSmallSaved = 8;
inline constexpr usize kCounts = 9;

// Counts `n` of `what` (one of the constants above).
void add(usize what, u64 n) noexcept;

// The budget's part of the account's line, with `kept` bytes of kept
// textures and the account `a`; the counts are since the last call.
[[nodiscard]] std::string line(const hostmem::Account& a, u64 kept);

struct CardmemHooks {
  // host::host_if_initialized().is_some().
  bool (*host_initialized)() = nullptr;
  // Host::video_memory: {budget, use, ..} of the card's own memory (null or
  // false: the system reports none).
  bool (*host_video_memory)(std::array<u64, 4>* out) = nullptr;
  // larp_core::i18n::text (null: the key).
  std::string_view (*i18n_text)(std::string_view key) = nullptr;
};
void set_cardmem_hooks(const CardmemHooks& hooks) noexcept;
[[nodiscard]] const CardmemHooks& cardmem_hooks() noexcept;

// Fills cardmem's entries of the mips hook table.
void install();

namespace detail {
// The budget under which the alias pool's host copies share memory.
inline constexpr u64 kShareUnder = u64{10} << 30;
// The figures from what the system gave and the launch asked (0: nothing).
[[nodiscard]] constexpr Figures figures_of(u64 system, u64 used, u64 asked) noexcept {
  return Figures{asked == 0 ? system : (system < asked ? system : asked), system, used};
}
// leixner's Neo #274 (upstream #5499). A 16 GB adapter can report less
// than its nominal capacity. Leave 8 and 12 GB cards on tile mappings.
inline constexpr u64 kGeometryWholeVram = u64{14} << 30;
[[nodiscard]] constexpr bool geometry_whole_fits(u64 dedicated) noexcept {
  return dedicated >= kGeometryWholeVram;
}
// Count new heap blocks since the sample. Reusing space in an existing
// heap costs no new bytes. A later system reading may include the growth
// already, so take the greater of the two estimates.
[[nodiscard]] constexpr Figures with_heap_growth(Figures f, u64 before, u64 now, u64 live_used = 0) noexcept {
  const u64 growth = now > before ? now - before : 0;
  f.used = growth > ~u64{0} - f.used ? ~u64{0} : f.used + growth;
  if (live_used > f.used) f.used = live_used;
  return f;
}
// may_grow's and may_place's rules on figures.
// Check remaining headroom one term at a time. Summing unsigned byte counts can wrap before the comparison.
[[nodiscard]] constexpr bool within_limit(u64 used, u64 pending, u64 bytes, u64 limit) noexcept {
  return used <= limit && pending <= limit - used && bytes <= limit - used - pending;
}
[[nodiscard]] constexpr bool may_grow_by(const Figures& f, u64 pending, u64 bytes) noexcept {
  return within_limit(f.used, pending, bytes, f.target());
}
[[nodiscard]] constexpr bool may_grow_to_target(u64 used, u64 grown, u64 bytes, u64 target) noexcept {
  return within_limit(used, grown, bytes, target);
}
[[nodiscard]] constexpr bool may_place_by(const Figures& f, u64 placed_since, u64 bytes) noexcept {
  return within_limit(f.used, placed_since, bytes, f.budget / 10 * 8);
}
// line()'s text: `blocks` is texheap::blocks(), `c` the counts taken.
[[nodiscard]] std::string line_text(const std::optional<Figures>& figures, const hostmem::Account& a, u64 kept,
                                    const std::optional<std::array<u64, 3>>& blocks, const std::array<u64, kCounts>& c,
                                    u64 block_bytes = u64{64} << 20, bool small_margin = false);
// Forgets the frame's look and the alias pool's choice (tests).
void reset();

inline constexpr u32 kMostTextureDropLevels = 2;
inline constexpr u32 kMostPressure = 4;
inline constexpr u32 kCardOverMost = 2;
inline constexpr u32 kRaiseFrames = 8;
inline constexpr u32 kLowerFrames = 450;
inline constexpr u32 kBounceFrames = 300;
inline constexpr u32 kMostBounces = 3;

[[nodiscard]] constexpr u32 adaptive_drop(u32 level, u32 band) noexcept {
  const bool is_far = band <= 1;
  switch (level) {
    case 0: return 0;
    case 1: return is_far ? 1u : 0u;
    case 2: return band <= 2 ? 1u : 0u;
    case 3: return 1u + (is_far ? 1u : 0u);
    default: return band == 3 ? 1u : kMostTextureDropLevels;
  }
}

struct Sample {
  u64 refused = 0;
  u64 pool_milli = 0;
  bool card_over = false;
};

struct Pressure {
  u32 level = 0;
  u32 hot = 0;
  u32 calm = 0;
  u32 bounces = 0;
  u32 since_lower = ~u32{0};

  [[nodiscard]] constexpr std::optional<u32> step(Sample s) noexcept {
    if (since_lower != ~u32{0} && since_lower < ~u32{0} - 1u) ++since_lower;
    const bool card_pressed = s.card_over && level < kCardOverMost;
    const bool pressed = s.refused > 0 || card_pressed;
    if (pressed) {
      calm = 0;
      if (hot < ~u32{0}) ++hot;
      if (hot >= kRaiseFrames && level < kMostPressure) {
        hot = 0;
        if (since_lower <= kBounceFrames && bounces < kMostBounces) ++bounces;
        ++level;
        return level;
      }
      return std::nullopt;
    }
    hot = 0;
    if (s.pool_milli >= 900 || (s.card_over && level <= kCardOverMost)) {
      calm = 0;
      return std::nullopt;
    }
    if (calm < ~u32{0}) ++calm;
    const u32 shift = bounces < kMostBounces ? bounces : kMostBounces;
    if (level > 0 && calm >= (kLowerFrames << shift)) {
      calm = 0;
      --level;
      since_lower = 0;
      if (level == 0 && bounces > 0) --bounces;
      return level;
    }
    return std::nullopt;
  }
};

// Compile-time formal invariants for adaptive_drop and Pressure automaton:
consteval bool verify_pressure_invariants() noexcept {
  for (u32 lvl = 0; lvl <= kMostPressure; ++lvl) {
    for (u32 b = 0; b < 3; ++b) {
      if (adaptive_drop(lvl, b) < adaptive_drop(lvl, b + 1)) return false;
    }
    if (lvl < kMostPressure) {
      for (u32 b = 0; b <= 3; ++b) {
        if (adaptive_drop(lvl, b) > adaptive_drop(lvl + 1, b)) return false;
      }
    }
  }
  Pressure p{};
  for (u32 i = 0; i < 64; ++i) {
    (void)p.step(Sample{0, 700, false});
    if (p.level != 0) return false;
  }
  // Card-over-target alone never raises above kCardOverMost (keeps near band sharp).
  Pressure q{};
  for (u32 i = 0; i < 200; ++i) (void)q.step(Sample{0, 500, true});
  if (q.level != kCardOverMost) return false;
  return true;
}
static_assert(verify_pressure_invariants());
}  // namespace detail

}  // namespace larp::gpu::cardmem
