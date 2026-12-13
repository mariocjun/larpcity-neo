// Console GPU texture layouts. Ported from larp-formats texture.rs (as
// released, commit 06c7b857); the
// algorithm follows AMD's address library (addrlib, MIT), whose notice is
// kept in larp/formats/texture.h.
//
// Integer arithmetic mirrors the Rust release build: plain +, -, * and
// shifts on unsigned types (wrapping), checked where the Rust uses
// checked_*. Where the Rust could panic (an index out of bounds), the
// comment says so and an Error with site kSiteInternal comes back instead.
#include "larp/formats/texture.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <format>
#include <limits>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>

#include "larp/core/log.h"
#include "larp/core/platform.h"
#include "larp/core/switch.h"

namespace larp::tex {

namespace {

constexpr std::unexpected<Error> fail(TexError e) noexcept {
  switch (e) {
    case TexError::Invalid: return err(Errc::Malformed, 0, static_cast<u16>(e));
    case TexError::Unsupported: return err(Errc::Unsupported, 0, static_cast<u16>(e));
    case TexError::TooSmall: break;
  }
  return err(Errc::OutOfRange, 0, static_cast<u16>(TexError::TooSmall));
}

constexpr std::unexpected<Error> fail_internal() noexcept { return err(Errc::OutOfRange, 0, kSiteInternal); }

// Rust's u32::div_ceil and next_multiple_of; `b` is never 0 here (element
// blocks are 1 or 4, alignments and block dimensions are powers of two).
constexpr u32 div_ceil(u32 a, u32 b) noexcept { return a / b + (a % b != 0 ? 1u : 0u); }
constexpr u32 next_multiple_of(u32 v, u32 m) noexcept {
  const u32 r = v % m;
  return r == 0 ? v : v + (m - r);
}
constexpr u64 next_multiple_of64(u64 v, u64 m) noexcept {
  const u64 r = v % m;
  return r == 0 ? v : v + (m - r);
}

// Elements along one side of mip `mip`, as data and copies see it: texels
// halve rounding down (to at least 1), then round up to whole elements.
// `mip` is below 16 (kMaxMips).
constexpr u32 dim(u32 texels, u32 mip, u32 block) noexcept {
  return div_ceil(std::max(texels >> (mip & 31), u32{1}), block);
}

// Elements along one side of mip `mip` for placement (padding, tail,
// offsets): addrlib halves mip 0's elements rounding up, which can be one
// more than dim() for odd sizes.
constexpr u32 padded_dim(u32 texels, u32 mip, u32 block) noexcept {
  return div_ceil(div_ceil(std::max(texels, u32{1}), block), u32{1} << (mip & 31));
}

// Micro tile (256 bytes) patterns by log2 of the element size: for each
// address bit, the element coordinate bit it takes (`x0`, `y1`, `z0`...),
// `--` for the bits inside an element. Thin `S`, thin `D`, thick `S`
// (also the `D` 3D modes). From addrlib's `GFX10_SW_256_S_RBPLUS`,
// `GFX10_SW_256_D_RBPLUS` and `GFX10_SW_4K_S3_RBPLUS` patterns; the larger
// blocks add bits Y, X (thin) or Y, X, Z (thick) in turn.
constexpr char kMicro[3][5][17] = {
    {
        "x0x1x2x3y0y1y2y3",
        "--x0x1x2y0y1y2x3",
        "----x0x1y0y1y2x2",
        "------x0y0y1x1x2",
        "--------y0y1x0x1",
    },
    {
        "x0x1x2y1y0y2x3y3",
        "--x0x1x2y0y1y2x3",
        "----x0x1y0y1x2y2",
        "------x0y0x1x2y1",
        "--------x0y0x1y1",
    },
    {
        "x0x1z0y0z1y1x2z2",
        "--x0z0y0z1y1x1z2",
        "----x0y0z0y1x1z1",
        "------x0z0y0x1z1",
        "--------z0y0x0z1",
    },
};

struct AxisPattern {
  std::array<std::array<u8, 8>, 3> bits{};
  std::array<u8, 3> len{};
};

// Each coordinate bit maps to one byte-address bit. The low element
// bits and X/Y/Z bits must cover the whole block without overlap.
consteval AxisPattern build_pattern(usize kind, u32 element_log2, u32 block_log2) {
  if (kind >= 3 || element_log2 >= 5 || (block_log2 != 8 && block_log2 != 12 && block_log2 != 16))
    throw "invalid swizzle pattern parameters";
  AxisPattern p{};
  std::array<u16, 3> assigned_idx_mask{};
  const char* micro = kMicro[kind][element_log2];
  for (u32 bit = 0; bit < 8; ++bit) {
    const char axis_name = micro[2 * bit];
    const char idx_char = micro[2 * bit + 1];
    if (bit < element_log2) {
      if (axis_name != '-' || idx_char != '-') throw "intra-element bit must be '--'";
      continue;
    }
    if (axis_name != 'x' && axis_name != 'y' && axis_name != 'z') throw "missing coordinate bit in micro pattern";
    if (idx_char < '0' || idx_char > '7') throw "invalid coordinate bit index";
    const usize axis = static_cast<usize>(axis_name - 'x');
    const u8 index = static_cast<u8>(idx_char - '0');
    if ((assigned_idx_mask[axis] & (u16{1} << index)) != 0) throw "duplicate axis coordinate bit index";
    assigned_idx_mask[axis] |= static_cast<u16>(u16{1} << index);
    p.bits[axis][index] = static_cast<u8>(bit);
    if (index + 1 > p.len[axis]) p.len[axis] = static_cast<u8>(index + 1);
  }
  for (usize axis = 0; axis < 3; ++axis) {
    if (assigned_idx_mask[axis] != (u16{1} << p.len[axis]) - 1)
      throw "non-contiguous coordinate bit indices in micro pattern";
  }
  constexpr usize kOrder[3] = {1, 0, 2};
  const usize order_len = kind == 2 ? 3 : 2;
  usize k = 0;
  for (u32 bit = 8; bit < block_log2; ++bit, ++k) {
    const usize axis = kOrder[k % order_len];
    if (p.len[axis] >= 8) throw "axis exceeds 8 coordinate bits";
    p.bits[axis][p.len[axis]++] = static_cast<u8>(bit);
  }

  u32 used_mask = (u32{1} << element_log2) - 1;
  for (usize axis = 0; axis < 3; ++axis) {
    for (u8 i = 0; i < p.len[axis]; ++i) {
      const u32 bit_mask = u32{1} << p.bits[axis][i];
      if ((used_mask & bit_mask) != 0) throw "swizzle address bit reused";
      used_mask |= bit_mask;
    }
  }
  if (used_mask != (u32{1} << block_log2) - 1) throw "incomplete swizzle address";
  return p;
}

// Doubling the coordinate range adds one new address bit. A block is
// at most 64 KiB, so even its last byte fits a u16 offset.
template <u8 Bits>
consteval auto spread_axis(const std::array<u8, 8>& bits) {
  std::array<u16, (usize{1} << Bits)> out{};
  for (u8 i = 0; i < Bits; ++i) {
    const u32 bit = u32{1} << bits[i];
    const usize step = usize{1} << i;
    for (usize c = 0; c < step; ++c) out[step + c] = static_cast<u16>(out[c] | bit);
  }
  return out;
}

constexpr u32 kMaxMips = 16;

// The largest width, height and depth (or array size) accepted, in texels.
// GFX10's image descriptors hold at most 16384 texels per side, so no
// texture the GPU can use is refused. The bound also keeps every size
// computed below within u64 (and its u32 steps), which unchecked values
// from a title would otherwise overflow.
constexpr u32 kMaxExtent = u32{1} << 14;

// 256-byte micro tile dimensions by log2 element size, 2D and 3D.
constexpr u32 kBlock256_2d[5][2] = {{16, 16}, {16, 8}, {8, 8}, {8, 4}, {4, 4}};
constexpr u32 kBlock256_3d[5][3] = {{8, 4, 8}, {4, 4, 8}, {4, 4, 4}, {4, 2, 4}, {2, 2, 4}};
constexpr u32 kBlock1k_3d[5][3] = {{16, 8, 8}, {8, 8, 8}, {8, 8, 4}, {8, 4, 4}, {4, 4, 4}};

constexpr bool in_range(u32 v, u32 lo, u32 hi) noexcept { return v >= lo && v <= hi; }

constexpr std::optional<usize> checked_mul(usize a, usize b) noexcept {
  if (a != 0 && b > std::numeric_limits<usize>::max() / a) return std::nullopt;
  return a * b;
}
constexpr std::optional<usize> checked_add(usize a, usize b) noexcept {
  if (b > std::numeric_limits<usize>::max() - a) return std::nullopt;
  return a + b;
}

struct Run {
  usize tiled;
  usize linear;
  usize len;
};

}  // namespace

namespace detail {

// Coalesced multi-row strip geometry inside a macro-tile.
enum class StripKind : u8 {
  // 4 consecutive rows x 16 bytes form one contiguous 64-byte cache line
  // (all 5 thin Standard `_S` element sizes, plus 2B and 4B Display `_D`).
  Rows4x16,
  // 2 consecutive rows x 32 bytes form one contiguous 64-byte cache line
  // (16B Display `_D`).
  Rows2x32,
  // 2 consecutive rows x 16 bytes form one contiguous 32-byte chunk (8B
  // Display `_D`).
  Rows2x16,
  // One row at a time in `run_bytes` chunks.
  SingleRow,
};

// Every span refers to immutable, exactly sized arrays in SwizzleData.
struct SwizzleTable {
  std::array<std::span<const u16>, 3> axes;
  // Byte offsets of contiguous X runs, shared by single rows and strips.
  std::span<const u16> col_bytes;
  usize run_bytes;
  u8 run_elems_log2;
  u8 block_log2;
  StripKind strip;
};

struct DetileBandsStats {
  u64 banded_calls = 0;
  u64 helper_tasks = 0;
  u64 inline_calls = 0;
  usize max_active_helpers = 0;
};

[[nodiscard]] bool detile_bands_enabled() noexcept;
void reset_detile_bands_for_tests() noexcept;
[[nodiscard]] DetileBandsStats detile_bands_stats() noexcept;
[[nodiscard]] u32 claim_detile_helpers_for_tests(usize want) noexcept;
void release_detile_helpers_for_tests(u32 mask) noexcept;
[[nodiscard]] usize active_detile_helpers_for_tests() noexcept;
[[nodiscard]] Result<void> detile_with_bands(const Layout& layout, std::span<const u8> tiled, u32 mip, u32 slice,
                                             std::span<u8> linear, usize row_pitch, usize depth_pitch, usize max_bands);

}  // namespace detail

namespace {

constexpr usize kMaxDetileHelpers = 3;
constexpr u32 kAllDetileHelpersMask = (u32{1} << kMaxDetileHelpers) - 1u;
constexpr usize kMaxDetileBands = 1 + kMaxDetileHelpers;
constexpr usize kParallelMinBytes = usize{1} << 20;   // 1 MiB surface floor
constexpr usize kMinBytesPerBand = usize{256} << 10;  // 256 KiB floor per band

std::atomic<u8> g_detile_bands_switch{0};  // 0: unread, 1: off, 2: on
std::mutex g_detile_bands_switch_mu;
std::atomic<u64> g_banded_calls{0};
std::atomic<u64> g_helper_tasks{0};
std::atomic<u64> g_inline_calls{0};
std::atomic<usize> g_max_active_helpers{0};
thread_local usize t_max_bands_override = 0;

bool same_ascii_case(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  const auto lower = [](char c) noexcept { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c; };
  for (usize i = 0; i < a.size(); ++i) {
    if (lower(a[i]) != lower(b[i])) return false;
  }
  return true;
}

void note_active_helpers(u32 free_after) noexcept {
  const usize active = static_cast<usize>(std::popcount(kAllDetileHelpersMask & ~free_after));
  usize prev = g_max_active_helpers.load(std::memory_order_relaxed);
  while (active > prev && !g_max_active_helpers.compare_exchange_weak(prev, active, std::memory_order_relaxed,
                                                                      std::memory_order_relaxed)) {
  }
}

enum SlotState : u32 {
  kSlotIdle = 0,
  kSlotWork = 1,
  kSlotStop = 2,
};

struct alignas(64) DetileWorkerSlot {
  std::mutex init_mu;
  std::atomic<bool> started{false};
  std::thread worker;
  std::atomic<u32> state{kSlotIdle};
  const void* ctx = nullptr;
  bool (*fn)(const void* ctx, usize band_idx) noexcept = nullptr;
  usize band_idx = 0;
  bool ok = false;
};

class DetilePool {
 public:
  DetilePool() noexcept = default;
  DetilePool(const DetilePool&) = delete;
  DetilePool& operator=(const DetilePool&) = delete;

  ~DetilePool() {
    for (DetileWorkerSlot& slot : slots_) {
      std::lock_guard<std::mutex> lk(slot.init_mu);
      if (!slot.started.load(std::memory_order_relaxed)) continue;
      while (slot.state.load(std::memory_order_acquire) == kSlotWork) {
        thread::wait_on(slot.state, kSlotWork, 50);
      }
      slot.state.store(kSlotStop, std::memory_order_release);
      thread::wake_all(slot.state);
      if (slot.worker.joinable()) slot.worker.join();
      slot.started.store(false, std::memory_order_relaxed);
    }
  }

  [[nodiscard]] u32 claim(usize want) noexcept {
    if (want == 0) return 0;
    u32 avail = free_mask_.load(std::memory_order_relaxed);
    for (;;) {
      u32 take = 0;
      u32 rem = avail;
      for (usize k = 0; k < want && rem != 0; ++k) {
        const u32 bit = rem & (~rem + 1u);
        take |= bit;
        rem ^= bit;
      }
      if (take == 0) return 0;
      const u32 next = avail & ~take;
      if (free_mask_.compare_exchange_weak(avail, next, std::memory_order_acquire, std::memory_order_relaxed)) {
        note_active_helpers(next);
        return take;
      }
    }
  }

  void release(u32 mask) noexcept {
    if (mask == 0) return;
    free_mask_.fetch_or(mask & kAllDetileHelpersMask, std::memory_order_release);
  }

  [[nodiscard]] u32 free_mask() const noexcept { return free_mask_.load(std::memory_order_acquire); }

  void dispatch(usize slot_idx, const void* ctx, bool (*fn)(const void*, usize) noexcept, usize band_idx) {
    DetileWorkerSlot& slot = slots_[slot_idx];
    if (!slot.started.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lk(slot.init_mu);
      if (!slot.started.load(std::memory_order_relaxed)) {
        slot.worker = std::thread([this, slot_idx]() noexcept { worker_loop(slot_idx); });
        slot.started.store(true, std::memory_order_release);
      }
    }
    slot.ctx = ctx;
    slot.fn = fn;
    slot.band_idx = band_idx;
    slot.ok = false;
    slot.state.store(kSlotWork, std::memory_order_release);
    thread::wake_one(slot.state);
  }

  [[nodiscard]] bool wait_all(u32 mask) noexcept {
    bool all_ok = true;
    for (u32 m = mask; m != 0; m &= (m - 1u)) {
      const usize slot_idx = static_cast<usize>(std::countr_zero(m));
      DetileWorkerSlot& slot = slots_[slot_idx];
      while (slot.state.load(std::memory_order_acquire) == kSlotWork) {
        thread::wait_on(slot.state, kSlotWork, 0xFFFF'FFFFu);
      }
      all_ok = all_ok && slot.ok;
    }
    return all_ok;
  }

 private:
  void worker_loop(usize slot_idx) noexcept {
    thread::set_name("larp detile");
    DetileWorkerSlot& slot = slots_[slot_idx];
    for (;;) {
      u32 st = slot.state.load(std::memory_order_acquire);
      while (st == kSlotIdle) {
        thread::wait_on(slot.state, kSlotIdle, 0xFFFF'FFFFu);
        st = slot.state.load(std::memory_order_acquire);
      }
      if (st == kSlotStop) return;
      slot.ok = slot.fn(slot.ctx, slot.band_idx);
      slot.ctx = nullptr;
      slot.fn = nullptr;
      slot.state.store(kSlotIdle, std::memory_order_release);
      thread::wake_one(slot.state);
    }
  }

  std::atomic<u32> free_mask_{kAllDetileHelpersMask};
  std::array<DetileWorkerSlot, kMaxDetileHelpers> slots_{};
};

DetilePool& detile_pool() noexcept {
  static DetilePool pool;
  return pool;
}

usize host_detile_threads() noexcept {
  static const usize n = std::max<usize>(std::thread::hardware_concurrency(), 1);
  return n;
}

}  // namespace

namespace detail {

bool detile_bands_enabled() noexcept {
  if (const u8 cached = g_detile_bands_switch.load(std::memory_order_acquire); cached != 0) {
    return cached == 2;
  }
  std::lock_guard<std::mutex> lk(g_detile_bands_switch_mu);
  if (const u8 cached = g_detile_bands_switch.load(std::memory_order_relaxed); cached != 0) {
    return cached == 2;
  }
  const char* const raw = std::getenv("LARP_NEO_DETILE_BANDS");
  bool on = false;
  if (raw != nullptr) {
    const std::string_view v = switches::detail::trimmed(raw);
    on = (v == "1" || same_ascii_case(v, "on"));
    if (!v.empty()) {
      log_text(Level::Info, "larp_formats::texture",
               std::format("neo: row-band parallel detile (LARP_NEO_DETILE_BANDS, off unless 1) on={}", on));
    }
  }
  g_detile_bands_switch.store(on ? u8{2} : u8{1}, std::memory_order_release);
  return on;
}

void reset_detile_bands_for_tests() noexcept {
  std::lock_guard<std::mutex> lk(g_detile_bands_switch_mu);
  g_detile_bands_switch.store(0, std::memory_order_release);
  g_banded_calls.store(0, std::memory_order_relaxed);
  g_helper_tasks.store(0, std::memory_order_relaxed);
  g_inline_calls.store(0, std::memory_order_relaxed);
  g_max_active_helpers.store(0, std::memory_order_relaxed);
}

DetileBandsStats detile_bands_stats() noexcept {
  return DetileBandsStats{
      .banded_calls = g_banded_calls.load(std::memory_order_relaxed),
      .helper_tasks = g_helper_tasks.load(std::memory_order_relaxed),
      .inline_calls = g_inline_calls.load(std::memory_order_relaxed),
      .max_active_helpers = g_max_active_helpers.load(std::memory_order_relaxed),
  };
}

u32 claim_detile_helpers_for_tests(usize want) noexcept { return detile_pool().claim(want); }

void release_detile_helpers_for_tests(u32 mask) noexcept { detile_pool().release(mask); }

usize active_detile_helpers_for_tests() noexcept {
  return static_cast<usize>(std::popcount(kAllDetileHelpersMask & ~detile_pool().free_mask()));
}

Result<void> detile_with_bands(const Layout& layout, std::span<const u8> tiled, u32 mip, u32 slice,
                               std::span<u8> linear, usize row_pitch, usize depth_pitch, usize max_bands) {
  struct OverrideGuard {
    usize prev;
    explicit OverrideGuard(usize next) noexcept : prev(t_max_bands_override) { t_max_bands_override = next; }
    ~OverrideGuard() { t_max_bands_override = prev; }
  };
  const OverrideGuard guard(std::max<usize>(max_bands, 1));
  return layout.detile(tiled, mip, slice, linear, row_pitch, depth_pitch);
}

}  // namespace detail

namespace {

using detail::StripKind;
using detail::SwizzleTable;

// Give each mode its own constant expression and store only the used
// offsets. Thin and thick blocks have very different axis lengths.
template <usize Index>
struct SwizzleData {
  static constexpr u32 kElementLog2 = static_cast<u32>((Index / 3) % 5);
  static constexpr u8 kBlockLog2 = static_cast<u8>(8 + 4 * (Index % 3));
  static constexpr auto kPattern = build_pattern(Index / 15, kElementLog2, kBlockLog2);
  static constexpr auto kX = spread_axis<kPattern.len[0]>(kPattern.bits[0]);
  static constexpr auto kY = spread_axis<kPattern.len[1]>(kPattern.bits[1]);
  static constexpr auto kZ = spread_axis<kPattern.len[2]>(kPattern.bits[2]);
  static constexpr usize kElemBytes = usize{1} << kElementLog2;
  static_assert(kX.size() * kY.size() * kZ.size() * kElemBytes == (usize{1} << kBlockLog2));

  static constexpr u8 kRunLog2 = [] {
    u8 n = 0;
    while (n < kPattern.len[0] && kPattern.bits[0][n] == kElementLog2 + n) ++n;
    return n;
  }();
  static constexpr usize kRunBytes = kElemBytes << kRunLog2;
  static_assert(kRunBytes == 4 || kRunBytes == 8 || kRunBytes == 16 || kRunBytes == 32);

  static constexpr auto kColumns = [] {
    std::array<u16, (kX.size() >> kRunLog2)> cols{};
    for (usize i = 0; i < cols.size(); ++i) cols[i] = kX[i << kRunLog2];
    return cols;
  }();

  static consteval StripKind strip() {
    // A whole strip must fit at every depth in the same block.
    const auto matches = [](usize rows, usize bytes) {
      if (kRunBytes * rows != bytes || kY.size() % rows != 0) return false;
      for (const u16 x : kColumns) {
        if (x % bytes != 0) return false;
      }
      for (const u16 z : kZ) {
        if (z % bytes != 0) return false;
      }
      for (usize y = 0; y < kY.size(); y += rows) {
        if (kY[y] % bytes != 0) return false;
        for (usize r = 1; r < rows; ++r) {
          if (kY[y + r] != kY[y] + r * kRunBytes) return false;
        }
      }
      return true;
    };
    if (matches(4, 64)) return StripKind::Rows4x16;
    if (matches(2, 64)) return StripKind::Rows2x32;
    if (matches(2, 32)) return StripKind::Rows2x16;
    return StripKind::SingleRow;
  }

  static constexpr SwizzleTable kTable{{kX, kY, kZ}, kColumns, kRunBytes, kRunLog2, kBlockLog2, strip()};
};

// Three kinds, five element sizes and three block sizes (256 B, 4 KiB, 64 KiB).
constexpr auto kSwizzleTables = []<usize... I>(std::index_sequence<I...>) {
  return std::array{SwizzleData<I>::kTable...};
}(std::make_index_sequence<3 * 5 * 3>{});

constexpr const SwizzleTable* swizzle_table(usize kind, u32 element_log2, u32 block_log2) noexcept {
  return &kSwizzleTables[(kind * 5 + element_log2) * 3 + (block_log2 - 8) / 4];
}

// One contiguous copy. The Rust indexes slices here and panics when a
// range leaves its buffer; this returns false instead and copies nothing.
bool copy_run(bool detile, std::span<const u8> src, std::span<u8> dst, usize tiled, usize linear,
              usize len) noexcept {
  const usize from = detile ? tiled : linear;
  const usize to = detile ? linear : tiled;
  if (from > src.size() || len > src.size() - from) return false;
  if (to > dst.size() || len > dst.size() - to) return false;
  if (len != 0) std::memmove(dst.data() + to, src.data() + from, len);
  return true;
}

bool copy_runs(bool detile, std::span<const u8> src, std::span<u8> dst, std::span<const Run> runs,
               usize tiled_row, usize linear_row) noexcept {
  for (const Run& r : runs) {
    // usize sums wrap as in the Rust release build; copy_run checks them.
    if (!copy_run(detile, src, dst, tiled_row + r.tiled, linear_row + r.linear, r.len)) return false;
  }
  return true;
}

// A row of equal runs of N bytes is contiguous in linear memory, and each
// run is one aligned N-byte chunk of tiled memory: fixed-size copies. The
// same bytes move as with copy_runs (the Rust's as_chunks path).
template <usize N>
bool copy_chunks(bool detile, std::span<const u8> src, std::span<u8> dst, std::span<const Run> runs,
                 usize tiled_row, usize linear_row) noexcept {
  const std::span<const u8> lin_bound = detile ? std::span<const u8>(dst) : src;
  const usize tiled_len = detile ? src.size() : dst.size();
  if (linear_row > lin_bound.size() || runs.size() > (lin_bound.size() - linear_row) / N) return false;
  const u8* s = src.data();
  u8* d = dst.data();
  usize linear = linear_row;
  for (const Run& r : runs) {
    const usize tiled = tiled_row + r.tiled;
    if (tiled > tiled_len || N > tiled_len - tiled) return false;  // the Rust panics here
    u8 chunk[N];
    std::memcpy(chunk, s + (detile ? tiled : linear), N);
    std::memcpy(d + (detile ? linear : tiled), chunk, N);
    linear += N;
  }
  return true;
}

}  // namespace

Result<Layout> Layout::make(const Desc& desc) {
  const Desc d = desc;
  const std::optional<u32> block_log2 = d.swizzle.block_log2();
  if (!block_log2) return fail(TexError::Invalid);
  const u32 sw = d.swizzle.value;
  const bool valid =
      in_range(d.width, 1, kMaxExtent) && in_range(d.height, 1, kMaxExtent) && in_range(d.depth, 1, kMaxExtent) &&
      in_range(d.mips, 1, kMaxMips) && std::has_single_bit(d.element_bytes) && d.element_bytes <= 16 &&
      (d.block == 1 || d.block == 4) && std::has_single_bit(d.samples) && d.samples <= 8 &&
      (d.samples == 1 || (d.dimension == Dimension::Tex2d && d.mips == 1)) &&
      (d.dimension != Dimension::Tex1d || d.height == 1) &&
      (d.dimension != Dimension::Tex3d || sw == 0 || sw == 5 || sw == 9 || sw == 17 || sw == 21 ||
       in_range(sw, 24, 27));
  if (!valid) return fail(TexError::Invalid);
  if (*block_log2 == 0) return Layout::make_linear(d);
  return Layout::make_tiled(d, *block_log2);
}

// `HwlComputeSurfaceInfoLinear`: rows aligned to 256 bytes, mips packed
// smallest first, a 3D texture's depth slices each hold the chain.
Layout Layout::make_linear(const Desc& d) {
  const u64 bpe = d.element_bytes;
  const u32 align = 256 / d.element_bytes;
  const bool three_d = d.dimension == Dimension::Tex3d;
  Layout l;
  l.mips.reserve(d.mips);
  u64 at = 0;
  for (u32 i = d.mips; i-- > 0;) {
    const u32 h = padded_dim(d.height, i, d.block);
    const u32 pitch = next_multiple_of(padded_dim(d.width, i, d.block), align);
    l.mips.push_back(Mip{
        .width = dim(d.width, i, d.block),
        .height = dim(d.height, i, d.block),
        .depth = three_d ? dim(d.depth, i, 1) : 1,
        .pitch = pitch,
        .rows = h,
        .depth_pitch = three_d ? d.depth : 1,
        .offset = at,
        .tail = std::nullopt,
    });
    at += u64{pitch} * u64{h} * bpe;
  }
  std::reverse(l.mips.begin(), l.mips.end());
  l.desc = d;
  l.block = {align, 1, 1};
  l.block_log2_ = {static_cast<u8>(std::countr_zero(align)), 0, 0};
  l.thick = false;
  l.slices = d.depth;
  l.slice_size = at;
  l.size = at * u64{d.depth};
  l.alignment = 256;
  l.first_tail_mip = d.mips;
  return l;
}

Result<Layout> Layout::make_tiled(const Desc& d, u32 block_log2) {
  const u32 element_log2 = static_cast<u32>(std::countr_zero(d.element_bytes));  // 0..4
  const u64 bpe = d.element_bytes;
  const u64 block_bytes = u64{1} << block_log2;
  const bool three_d = d.dimension == Dimension::Tex3d;
  const bool is_thick = three_d && (d.swizzle.standard() || d.swizzle.display());
  std::array<u32, 3> blk;
  if (is_thick) {
    // ComputeThickBlockDimension. Thick modes have 4 KiB or 64 KiB blocks,
    // so block_log2 - 10 does not wrap.
    const u32 amp = (block_log2 - 10) / 3;
    const u32 rest = (block_log2 - 10) % 3;
    const u32* b = kBlock1k_3d[element_log2];
    blk = {b[0] << amp, b[1] << (amp + rest / 2), b[2] << (amp + (rest != 0 ? 1u : 0u))};
  } else {
    // ComputeThinBlockDimension. At least 2 elements: 256 bytes, 16-byte
    // elements, 8 samples.
    const u32 samples_log2 = static_cast<u32>(std::countr_zero(d.samples));
    const u32 elements_log2 = block_log2 - element_log2 - samples_log2;
    const bool wide = (samples_log2 & 1) == 0 || (block_log2 & 1) != 0;
    const u32 w = (elements_log2 + (wide ? 1u : 0u)) / 2;
    blk = {u32{1} << w, u32{1} << (elements_log2 - w), 1};
  }
  u32 n_slices = next_multiple_of(d.depth, blk[2]);
  // Mip depths placed by a thick layout (thin ones store depth as slices).
  const auto mip_depth = [&](u32 i) { return is_thick ? padded_dim(d.depth, i, 1) : u32{1}; };
  const auto depth_of = [&](u32 i) { return three_d ? dim(d.depth, i, 1) : u32{1}; };
  const auto width = [&](u32 i) { return dim(d.width, i, d.block); };
  const auto height = [&](u32 i) { return dim(d.height, i, d.block); };
  const bool can_address = !d.swizzle.xor_() && d.samples == 1;
  const SwizzleTable* table = nullptr;
  if (can_address) {
    const usize kind = is_thick ? 2 : (d.swizzle.display() ? 1 : 0);
    table = swizzle_table(kind, element_log2, block_log2);
    // row() and column() index the table with a coordinate inside the
    // block, which the Rust bounds-checks (a panic). The micro patterns and
    // the block dimensions agree for every mode, so this never fails; it is
    // what makes those lookups safe.
    for (usize axis = 0; axis < 3; ++axis) {
      if (table->axes[axis].size() != blk[axis]) return fail_internal();
    }
  }

  Layout l;
  std::vector<Mip>& out = l.mips;
  out.reserve(d.mips);
  u32 tail_first = d.mips;
  u64 chain = 0;
  if (d.mips == 1) {
    const u32 pitch = next_multiple_of(width(0), blk[0]);
    const u32 rows = next_multiple_of(height(0), blk[1]);
    out.push_back(Mip{
        .width = width(0),
        .height = height(0),
        .depth = depth_of(0),
        .pitch = pitch,
        .rows = rows,
        .depth_pitch = three_d ? n_slices : 1,
        .offset = 0,
        .tail = std::nullopt,
    });
    chain = u64{pitch} * u64{rows} * (is_thick ? u64{n_slices} : u64{1}) * bpe * u64{d.samples};
  } else {
    // GetMipTailDim: the largest mip the tail takes.
    std::array<u32, 3> tail_max = blk;
    if (is_thick) {
      switch (block_log2 % 3) {
        case 0: tail_max[1] >>= 1; break;
        case 1: tail_max[0] >>= 1; break;
        default: tail_max[2] >>= 1; break;
      }
    } else {
      tail_max[0] >>= 1;
    }
    // GetMaxNumMipsInTail; 256-byte blocks have no tail
    // (`ComputeSurfaceInfoMicroTiled`).
    const u32 effective = is_thick ? block_log2 - (block_log2 - 8) / 3 : block_log2;
    u32 max_in_tail;
    if (effective == 8) max_in_tail = 0;
    else if (effective >= 9 && effective <= 11) max_in_tail = 1 + (u32{1} << (effective - 9));
    else max_in_tail = effective - 4;
    // dsMipmapHtileFix: 8- and 16-bit depth enter the tail as 32-bit.
    std::array<u32, 3> fixed = tail_max;
    if (d.swizzle.z_order() && element_log2 <= 1) {
      const u32* b = kBlock256_2d[element_log2];
      fixed[0] /= b[0] / kBlock256_2d[2][0];
      fixed[1] /= b[1] / kBlock256_2d[2][1];
    }
    std::array<u64, kMaxMips> sizes{};
    for (u32 i = 0; i < d.mips; ++i) {
      const u32 w = padded_dim(d.width, i, d.block);
      const u32 h = padded_dim(d.height, i, d.block);
      if (w <= fixed[0] && h <= fixed[1] && (!is_thick || mip_depth(i) <= fixed[2]) &&
          d.mips - i <= max_in_tail) {
        tail_first = i;
        chain += is_thick ? block_bytes : block_bytes / u64{blk[2]};
        break;
      }
      const u32 pitch = next_multiple_of(w, blk[0]);
      const u32 rows = next_multiple_of(h, blk[1]);
      const u32 depth = next_multiple_of(mip_depth(i), blk[2]);
      const u64 one = u64{pitch} * u64{rows} * bpe;
      const u64 mip_bytes = one * u64{depth};
      const u64 size = is_thick ? mip_bytes : one;
      chain += size;
      sizes[i] = size;
      out.push_back(Mip{
          .width = width(i),
          .height = height(i),
          .depth = depth_of(i),
          .pitch = pitch,
          .rows = rows,
          .depth_pitch = three_d ? depth : 1,
          .offset = 0,
          .tail = std::nullopt,
      });
    }
    // Standard mips from the smallest up, after the tail block. `mips` and
    // `sizes` hold tail_first entries each here.
    u64 at = tail_first < d.mips ? block_bytes : 0;
    for (usize i = tail_first; i-- > 0;) {
      out[i].offset = at;
      at += sizes[i];
    }
    const u32 micro[2] = {is_thick ? kBlock256_3d[element_log2][0] : kBlock256_2d[element_log2][0],
                          is_thick ? kBlock256_3d[element_log2][1] : kBlock256_2d[element_log2][1]};
    u32 pitch = tail_max[0];
    u32 rows = tail_max[1];
    for (u32 i = tail_first; i < d.mips; ++i) {
      // A tail starts at a mip with mips - i <= max_in_tail, so this does
      // not wrap, and m is at most 11.
      const u32 m = max_in_tail - 1 - (i - tail_first);
      const u32 offset_in_tail = m > 6 ? u32{16} << m : m << 8;
      // Address bits 8.. of the offset, odd ones x, even ones y.
      const auto bits = [&](u32 from) {
        u32 sum = 0;
        for (u32 b = 0; b < 6; ++b) sum += ((offset_in_tail >> (from + 2 * b)) & 1) << b;
        return sum;
      };
      u32 x = bits(9);
      u32 y = bits(8);
      if ((block_log2 & 1) != 0) {
        std::swap(x, y);
        if ((element_log2 & 1) != 0) {
          y = (y << 1) | (x & 1);
          x >>= 1;
        }
      }
      const u32 tx = x * micro[0];
      const u32 ty = y * micro[1];
      const u32 tz = 0;
      u32 tail_offset = offset_in_tail;
      if (is_thick) {
        if (table != nullptr) {
          const auto& axes = table->axes;
          // The Rust indexes the table here (a panic past its end).
          if (tx >= axes[0].size() || ty >= axes[1].size() || tz >= axes[2].size()) return fail_internal();
          tail_offset = u32{axes[0][tx]} | axes[1][ty] | axes[2][tz];
        } else {
          tail_offset = 0;
          for (u32 b = 0; b < 6; ++b) {
            tail_offset += (((y >> b) & 1) << (8 + 3 * b)) | (((x >> b) & 1) << (9 + 3 * b));
          }
        }
      }
      out.push_back(Mip{
          .width = width(i),
          .height = height(i),
          .depth = depth_of(i),
          .pitch = pitch,
          .rows = rows,
          .depth_pitch = is_thick ? next_multiple_of(mip_depth(i), kBlock256_3d[element_log2][2]) : 1,
          .offset = 0,
          .tail = Tail{.offset = tail_offset, .x = tx, .y = ty, .z = tz},
      });
      pitch = std::max(pitch >> 1, micro[0]);
      rows = std::max(rows >> 1, micro[1]);
    }
  }
  // Thick 3D layouts pack each mip's own slabs contiguously, so `chain`
  // already covers the entire 3D chain (one logical slice).
  n_slices = is_thick ? 1 : n_slices / blk[2];
  l.table_ = table;
  l.block_log2_ = {static_cast<u8>(std::countr_zero(blk[0])), static_cast<u8>(std::countr_zero(blk[1])),
                   static_cast<u8>(std::countr_zero(blk[2]))};
  l.desc = d;
  l.block = blk;
  l.thick = is_thick;
  l.slices = n_slices;
  l.slice_size = chain;
  l.size = chain * u64{n_slices};
  l.alignment = block_bytes;
  l.first_tail_mip = tail_first;
  return l;
}

// The slice and the depth inside it for `z` (an array slice or a 3D depth
// slice).
Layout::Split Layout::split(u32 z) const noexcept {
  if (thick) {
    const u32 bz = block_log2_[2];
    return {z >> bz, z & ((u32{1} << bz) - 1)};
  }
  return {z, 0};
}

Result<u64> Layout::offset(u32 mip, u32 x, u32 y, u32 z) const noexcept {
  if (mip >= mips.size()) return fail(TexError::Invalid);
  const Mip& m = mips[mip];
  const u32 depth = desc.dimension == Dimension::Tex3d ? m.depth : slices;
  const bool inside = x < m.width && y < m.height && z < depth;
  if (!inside || !addressable()) return fail(inside ? TexError::Unsupported : TexError::Invalid);
  const Split s = split(z);
  u64 base;
  if (thick) {
    const u64 slab = u64{m.pitch} * u64{m.rows} * u64{block[2]} * u64{desc.element_bytes};
    base = m.offset + u64{s.slice} * slab;
  } else {
    base = u64{s.slice} * slice_size + m.offset;
  }
  if (desc.swizzle == Swizzle::kLinear) {
    const u64 r = u64{y} * u64{m.pitch} + u64{x};
    return base + r * u64{desc.element_bytes};
  }
  return base + row(m, y, s.z) + column(m, x);
}

// The part of an address that depends on the row (and depth in a thick
// block). Only for addressable tiled layouts: the table's axes then have
// block[axis] entries (checked in make_tiled()), and `z` is below block[2]
// (a tail's z is 0).
u64 Layout::row(const Mip& m, u32 y, u32 z) const noexcept {
  const auto& axes = table_->axes;
  const u32 bw_l2 = block_log2_[0];
  const u32 bh_l2 = block_log2_[1];
  const u32 shift = static_cast<u32>(std::countr_zero(alignment));
  // In the tail the pattern of the shifted position gives the mip's
  // offset inside the tail block.
  const u32 ty = y + (m.tail ? m.tail->y : 0);
  const u32 tz = z + (m.tail ? m.tail->z : 0);
  const u64 blocks = u64{ty >> bh_l2} * u64{m.pitch >> bw_l2};
  return (blocks << shift) + (u64{axes[1][ty & ((u32{1} << bh_l2) - 1)]} | axes[2][tz]);
}

// The part of an address that depends on the column.
u64 Layout::column(const Mip& m, u32 x) const noexcept {
  const auto& axes = table_->axes;
  const u32 bw_l2 = block_log2_[0];
  const u32 tx = x + (m.tail ? m.tail->x : 0);
  return (u64{tx >> bw_l2} << std::countr_zero(alignment)) + u64{axes[0][tx & ((u32{1} << bw_l2) - 1)]};
}

u32 Layout::subresource_depth(u32 mip) const noexcept { return mip < mips.size() ? mips[mip].depth : 0; }

u64 Layout::bytes_from(u32 first) const noexcept {
  const bool whole = first == 0 || slices != 1 || thick || desc.dimension == Dimension::Tex3d ||
                     desc.samples != 1 || first >= desc.mips;
  // mips.size() equals desc.mips; the second test keeps the loop in bounds
  // whatever a caller did to the public fields.
  if (whole || first >= mips.size()) return size;
  u64 most = 0;
  for (usize i = first; i < mips.size(); ++i) {
    const Mip& m = mips[i];
    const u64 end = m.tail ? alignment : m.offset + u64{m.pitch} * u64{m.rows} * u64{desc.element_bytes};
    most = std::max(most, end);
  }
  return std::min(most, size);
}

Result<void> Layout::detile(std::span<const u8> tiled, u32 mip, u32 slice, std::span<u8> linear,
                            usize row_pitch, usize depth_pitch) const {
  return walk(true, tiled, linear, mip, slice, row_pitch, depth_pitch);
}

Result<void> Layout::tile(std::span<u8> tiled, u32 mip, u32 slice, std::span<const u8> linear, usize row_pitch,
                          usize depth_pitch) const {
  return walk(false, linear, tiled, mip, slice, row_pitch, depth_pitch);
}

namespace {

// One macro-tile of a copy.
struct BlockCopy {
  usize block_start;
  usize block_bytes;
  usize lin_base;
  usize row_pitch;
  usize elem_bytes;
  usize z_off;
  const SwizzleTable* table;
};

// The tiled block and the linear rows of one copy, whichever way it goes.
// The Rust slices its buffers and panics where a range leaves one; the
// helpers below return false (or nothing) there, and copy nothing more.
struct Ends {
  const u8* tiled_from;
  u8* tiled_to;
  usize tiled_len;
  const u8* linear_from;
  u8* linear_to;
  usize linear_len;
};

Ends ends(bool detile, std::span<const u8> src, std::span<u8> dst) noexcept {
  if (detile) return {src.data(), nullptr, src.size(), nullptr, dst.data(), dst.size()};
  return {nullptr, dst.data(), dst.size(), src.data(), nullptr, src.size()};
}

constexpr bool in_buffer(usize at, usize len, usize size) noexcept { return at <= size && len <= size - at; }

// Rows that share one STRIP-byte stretch of tiled memory (STRIP / RUN rows
// of RUN bytes per column run) are copied together. Returns the rows done.
template <usize STRIP, usize RUN>
std::optional<usize> copy_strips(bool detile, std::span<const u8> src, std::span<u8> dst, const BlockCopy& b,
                                 usize tile_h, std::span<const u16> col_strips) noexcept {
  constexpr usize kRows = STRIP / RUN;
  const Ends e = ends(detile, src, dst);
  if (!in_buffer(b.block_start, b.block_bytes, e.tiled_len)) return std::nullopt;
  const usize n = col_strips.size();
  const usize strip_bytes = n * RUN;
  const usize end = tile_h & ~(kRows - 1);
  const auto rows = b.table->axes[1];
  usize ly = 0;
  for (; ly < end; ly += kRows) {
    const usize line = b.block_start + (usize{rows[ly]} | b.z_off);
    const usize row0 = b.lin_base + ly * b.row_pitch;
    if (row0 > e.linear_len) return std::nullopt;
    const usize left = e.linear_len - row0;
    if ((kRows - 1) * b.row_pitch > left || strip_bytes > left - (kRows - 1) * b.row_pitch) return std::nullopt;
    for (usize i = 0; i < n; ++i) {
      const usize at = line + col_strips[i];
      for (usize r = 0; r < kRows; ++r) {
        const usize lin = row0 + r * b.row_pitch + i * RUN;
        if (detile) {
          std::memcpy(e.linear_to + lin, e.tiled_from + at + r * RUN, RUN);
        } else {
          std::memcpy(e.tiled_to + at + r * RUN, e.linear_from + lin, RUN);
        }
      }
    }
  }
  return ly;
}

// One row of a macro-tile in aligned chunks of N bytes.
template <usize N>
bool copy_row_runs(bool detile, std::span<const u8> src, std::span<u8> dst, const BlockCopy& b,
                   std::span<const u16> col_runs, usize yz, usize lin_row, usize row_bytes) noexcept {
  const Ends e = ends(detile, src, dst);
  if (!in_buffer(b.block_start, b.block_bytes, e.tiled_len)) return false;
  if (!in_buffer(lin_row, row_bytes, e.linear_len)) return false;
  const usize line = b.block_start + yz;
  const usize count = std::min(row_bytes / N, col_runs.size());
  for (usize i = 0; i < count; ++i) {
    const usize at = line + col_runs[i];
    if (detile) {
      std::memcpy(e.linear_to + lin_row + i * N, e.tiled_from + at, N);
    } else {
      std::memcpy(e.tiled_to + at, e.linear_from + lin_row + i * N, N);
    }
  }
  return true;
}

bool copy_block(bool detile, std::span<const u8> src, std::span<u8> dst, const BlockCopy& b, usize tile_w,
                usize tile_h) noexcept {
  const SwizzleTable& table = *b.table;
  const usize full_cols = tile_w >> table.run_elems_log2;
  const usize rem_start = full_cols << table.run_elems_log2;
  if (full_cols > 0) {
    if (full_cols > table.col_bytes.size()) return false;
    // The X, Y and Z address bits are disjoint, so adding the column
    // offset cannot carry into another row or leave the checked block.
    const auto columns = table.col_bytes.first(full_cols);
    std::optional<usize> done;
    switch (table.strip) {
      case StripKind::Rows4x16: done = copy_strips<64, 16>(detile, src, dst, b, tile_h, columns); break;
      case StripKind::Rows2x32: done = copy_strips<64, 32>(detile, src, dst, b, tile_h, columns); break;
      case StripKind::Rows2x16: done = copy_strips<32, 16>(detile, src, dst, b, tile_h, columns); break;
      case StripKind::SingleRow: done = 0; break;
    }
    if (!done) return false;
    // Finish any bottom edge or single rows in fixed-size chunks.
    const usize row_bytes = full_cols * table.run_bytes;
    for (usize ly = *done; ly < tile_h; ++ly) {
      const usize yz = usize{table.axes[1][ly]} | b.z_off;
      const usize lin_row = b.lin_base + ly * b.row_pitch;
      bool ok;
      switch (table.run_bytes) {
        case 32: ok = copy_row_runs<32>(detile, src, dst, b, columns, yz, lin_row, row_bytes); break;
        case 16: ok = copy_row_runs<16>(detile, src, dst, b, columns, yz, lin_row, row_bytes); break;
        case 8: ok = copy_row_runs<8>(detile, src, dst, b, columns, yz, lin_row, row_bytes); break;
        case 4: ok = copy_row_runs<4>(detile, src, dst, b, columns, yz, lin_row, row_bytes); break;
        // Every table a layout can select has runs of 4, 8, 16 or 32 bytes
        // (the Rust's unreachable!, checked by its tests and ours).
        default: ok = false; break;
      }
      if (!ok) return false;
    }
  }
  // Trailing partial-run elements on the rightmost column of an unaligned
  // width.
  if (rem_start < tile_w) {
    for (usize y = 0; y < tile_h; ++y) {
      const usize yz = usize{table.axes[1][y]} | b.z_off;
      const usize lin_row = b.lin_base + y * b.row_pitch;
      for (usize x = rem_start; x < tile_w; ++x) {
        const usize off = b.block_start + (usize{table.axes[0][x]} | yz);
        if (!copy_run(detile, src, dst, off, lin_row + x * b.elem_bytes, b.elem_bytes)) return false;
      }
    }
  }
  return true;
}

}  // namespace

// Copies in one direction between the two layouts: linear rows as they
// are, a mip tail by its contiguous runs, the other mips one macro-tile at
// a time.
Result<void> Layout::walk(bool to_linear, std::span<const u8> src, std::span<u8> dst, u32 mip, u32 slice,
                          usize row_pitch, usize depth_pitch) const {
  if (mip >= mips.size()) return fail(TexError::Invalid);
  const Mip& m = mips[mip];
  const u32 depth = m.depth;
  u32 first = slice;
  if (desc.dimension == Dimension::Tex3d) {
    if (slice != 0) return fail(TexError::Invalid);
    first = 0;
  }
  if (first >= slices) return fail(TexError::Invalid);
  if (!addressable()) return fail(TexError::Unsupported);
  const usize n = desc.element_bytes;
  const usize bytes = usize{m.width} * n;
  // A mip's depth and height are at least 1 (dim() gives no 0), so the
  // subtractions do not wrap.
  const std::optional<usize> row_offset = checked_mul(usize{m.height} - 1, row_pitch);
  if (!row_offset) return fail(TexError::TooSmall);
  const std::optional<usize> slice_len = checked_add(*row_offset, bytes);
  if (!slice_len) return fail(TexError::TooSmall);
  if (row_pitch < bytes || (depth > 1 && depth_pitch < *slice_len)) return fail(TexError::TooSmall);
  const std::optional<usize> depth_offset = checked_mul(usize{depth} - 1, depth_pitch);
  if (!depth_offset) return fail(TexError::TooSmall);
  const std::optional<usize> need = checked_add(*depth_offset, *slice_len);
  if (!need) return fail(TexError::TooSmall);
  const usize tiled_len = to_linear ? src.size() : dst.size();
  const usize linear_len = to_linear ? dst.size() : src.size();
  if (u64{tiled_len} < bytes_from(mip) || linear_len < *need) return fail(TexError::TooSmall);
  // The Rust panics (slice index out of range) where a copy would leave a
  // buffer; what was copied before stays copied.
  if (desc.swizzle == Swizzle::kLinear) {
    for (u32 z = 0; z < depth; ++z) {
      const Split s = split(first + z);
      const u64 base = u64{s.slice} * slice_size + m.offset;
      for (u32 y = 0; y < m.height; ++y) {
        const usize linear_row = usize{z} * depth_pitch + usize{y} * row_pitch;
        const usize tiled_row = static_cast<usize>(base + u64{y} * u64{m.pitch} * u64{n});
        if (!copy_run(to_linear, src, dst, tiled_row, linear_row, bytes)) return fail_internal();
      }
    }
    return {};
  }

  if (table_ == nullptr) return fail(TexError::Unsupported);
  const SwizzleTable& table = *table_;
  // Block geometry is public. Check it before using direct byte offsets
  // from the private table, even if the caller has edited the layout.
  if (alignment != (u64{1} << table.block_log2) || n != (table.run_bytes >> table.run_elems_log2) ||
      block[0] != table.axes[0].size() || block[1] != table.axes[1].size() || block[2] != table.axes[2].size())
    return fail_internal();
  const u32 block_log2 = table.block_log2;
  const usize block_bytes = static_cast<usize>(alignment);
  const u64 slab = u64{m.pitch} * u64{m.rows} * u64{block[2]} * u64{n};
  const auto base_of = [&](u32 s) {
    return static_cast<usize>(thick ? m.offset + u64{s} * slab : u64{s} * slice_size + m.offset);
  };

  if (m.tail) {
    // Mip tails always lie inside a single block of `block_bytes`. The
    // column runs are the same on every row and slice (column bits never
    // overlap the row and depth bits they are or'ed with), so they are
    // found once and equal aligned runs are copied as fixed-size chunks.
    const usize tx = m.tail->x;
    const usize ty = m.tail->y;
    const usize tz = m.tail->z;
    const usize w = m.width;
    if (tx + w > table.axes[0].size() || ty + usize{m.height} > table.axes[1].size()) return fail_internal();
    thread_local std::vector<Run> runs;
    runs.clear();
    for (usize x = 0; x < w;) {
      const usize o = table.axes[0][tx + x];
      usize k = 1;
      while (x + k < w && table.axes[0][tx + x + k] == o + k * n) ++k;
      runs.push_back(Run{o, x * n, k * n});
      x += k;
    }
    // A mip can end partway through the last run. Check the other runs
    // once so each row can copy them as fixed-size chunks.
    const std::span<const Run> all(runs);
    const usize body_len = runs.empty() ? 0 : runs.size() - 1;
    const std::span<const Run> body = all.first(body_len);
    const std::span<const Run> last = all.subspan(body_len);
    usize chunk_size = 0;  // 0: runs differ
    if (!body.empty()) {
      const usize len0 = body[0].len;  // never 0: runs hold whole elements
      const bool same = std::all_of(body.begin(), body.end(),
                                    [&](const Run& r) { return r.len == len0 && r.tiled % len0 == 0; });
      if (same) chunk_size = len0;
    }
    for (u32 z = 0; z < depth; ++z) {
      const Split s = split(first + z);
      const usize base = base_of(s.slice);
      if (tz + usize{s.z} >= table.axes[2].size()) return fail_internal();
      const usize z_off = table.axes[2][tz + s.z];
      const usize linear_z = usize{z} * depth_pitch;
      for (usize y = 0; y < m.height; ++y) {
        const usize tiled_row = base + (usize{table.axes[1][ty + y]} | z_off);
        const usize linear_row = linear_z + y * row_pitch;
        bool ok;
        if (chunk_size == 8 && tiled_row % 8 == 0) {
          ok = copy_chunks<8>(to_linear, src, dst, body, tiled_row, linear_row);
        } else if (chunk_size == 16 && tiled_row % 16 == 0) {
          ok = copy_chunks<16>(to_linear, src, dst, body, tiled_row, linear_row);
        } else if (chunk_size == 32 && tiled_row % 32 == 0) {
          ok = copy_chunks<32>(to_linear, src, dst, body, tiled_row, linear_row);
        } else if (chunk_size == 64 && tiled_row % 64 == 0) {
          ok = copy_chunks<64>(to_linear, src, dst, body, tiled_row, linear_row);
        } else if (chunk_size == 128 && tiled_row % 128 == 0) {
          ok = copy_chunks<128>(to_linear, src, dst, body, tiled_row, linear_row);
        } else {
          ok = copy_runs(to_linear, src, dst, body, tiled_row, linear_row);
        }
        ok = ok && copy_runs(to_linear, src, dst, last, tiled_row, linear_row);
        if (!ok) return fail_internal();
      }
    }
    return {};
  }

  // One macro-tile at a time, so each block stays in the cache, bounds are
  // checked once per block, and adjacent rows sharing a 64-byte line are
  // copied together. For large detiles (>= 1 MiB across >= 2 macro-tile rows)
  // when LARP_NEO_DETILE_BANDS=1 (or explicit detile_with_bands), split the
  // (z, tile_row) units into up to four disjoint linear destination bands.
  const usize bw = block[0];
  const usize bh = block[1];
  const usize blocks_per_row = m.pitch >> block_log2_[0];
  const usize tile_rows = (usize{m.height} + bh - 1) / bh;
  const usize tile_cols = (usize{m.width} + bw - 1) / bw;
  const usize units = usize{depth} * tile_rows;

  const auto copy_units = [&](usize u0, usize u1, usize band_start, std::span<u8> band_dst) noexcept -> bool {
    for (usize u = u0; u < u1; ++u) {
      const u32 z = static_cast<u32>(u / tile_rows);
      const usize by = u % tile_rows;
      const Split s = split(first + z);
      const usize base = base_of(s.slice);
      if (s.z >= table.axes[2].size()) return false;
      const usize z_off = table.axes[2][s.z];
      const usize linear_z = usize{z} * depth_pitch;
      const usize y0 = by * bh;
      const usize tile_h = std::min(usize{m.height} - y0, bh);
      const usize tile_row_base = base + ((by * blocks_per_row) << block_log2);
      const usize row_base = (linear_z + y0 * row_pitch) - band_start;
      for (usize bx = 0; bx < tile_cols; ++bx) {
        const usize x0 = bx * bw;
        const usize tile_w = std::min(usize{m.width} - x0, bw);
        const BlockCopy blk{
            .block_start = tile_row_base + (bx << block_log2),
            .block_bytes = block_bytes,
            .lin_base = row_base + x0 * n,
            .row_pitch = row_pitch,
            .elem_bytes = n,
            .z_off = z_off,
            .table = &table,
        };
        if (!copy_block(to_linear, src, band_dst, blk, tile_w, tile_h)) return false;
      }
    }
    return true;
  };

  const bool explicit_bands = (t_max_bands_override != 0);
  const usize requested_bands =
      to_linear
          ? (explicit_bands ? t_max_bands_override : (detail::detile_bands_enabled() ? kMaxDetileBands : usize{1}))
          : usize{1};
  const bool eligible = to_linear && *need >= kParallelMinBytes && units >= 2;
  if (eligible && requested_bands > 1) {
    const usize cap = explicit_bands ? std::min<usize>({requested_bands, kMaxDetileBands, units})
                                     : std::min<usize>({requested_bands, kMaxDetileBands, host_detile_threads(),
                                                        *need / kMinBytesPerBand, units});
    if (cap >= 2) {
      DetilePool& pool = detile_pool();
      const u32 mask = pool.claim(cap - 1);
      if (mask != 0) {
        const usize helper_count = static_cast<usize>(std::popcount(mask));
        const usize bands = 1 + helper_count;
        g_banded_calls.fetch_add(1, std::memory_order_relaxed);
        g_helper_tasks.fetch_add(helper_count, std::memory_order_relaxed);

        const auto unit_start = [&](usize u) noexcept -> usize {
          return (u / tile_rows) * depth_pitch + (u % tile_rows) * bh * row_pitch;
        };

        struct BandJob {
          decltype(copy_units)& copy_fn;
          decltype(unit_start)& start_fn;
          std::span<u8> full_dst;
          usize total_need;
          usize total_units;
          usize total_bands;

          bool run(usize b) const noexcept {
            const usize u0 = (b * total_units) / total_bands;
            const usize u1 = ((b + 1) * total_units) / total_bands;
            const usize b_start = (u0 == 0) ? usize{0} : start_fn(u0);
            const usize b_end = (u1 == total_units) ? total_need : start_fn(u1);
            return copy_fn(u0, u1, b_start, full_dst.subspan(b_start, b_end - b_start));
          }
        };

        const BandJob job{
            .copy_fn = copy_units,
            .start_fn = unit_start,
            .full_dst = dst.first(*need),
            .total_need = *need,
            .total_units = units,
            .total_bands = bands,
        };
        const auto tramp = [](const void* raw_ctx, usize band_idx) noexcept -> bool {
          return static_cast<const BandJob*>(raw_ctx)->run(band_idx);
        };

        usize next_band = 1;
        for (u32 bits = mask; bits != 0; bits &= (bits - 1u)) {
          const usize slot_idx = static_cast<usize>(std::countr_zero(bits));
          pool.dispatch(slot_idx, &job, tramp, next_band++);
        }
        const bool band0_ok = job.run(0);
        const bool helpers_ok = pool.wait_all(mask);
        pool.release(mask);
        if (!band0_ok || !helpers_ok) return fail_internal();
        return {};
      }
    }
  }
  if (eligible) {
    g_inline_calls.fetch_add(1, std::memory_order_relaxed);
  }
  if (!copy_units(0, units, 0, dst)) return fail_internal();
  return {};
}

std::optional<Format> format(u32 dxgi) noexcept {
  const auto in = [dxgi](u32 lo, u32 hi) { return dxgi >= lo && dxgi <= hi; };
  if (in(1, 4)) return Format{16, 1, false};
  if (in(9, 18)) return Format{8, 1, false};
  if (in(19, 22) || in(44, 47)) return Format{4, 1, true};
  if (in(23, 43) || dxgi == 67 || in(87, 93) || dxgi == 116 || dxgi == 117) return Format{4, 1, false};
  if (in(48, 59) || dxgi == 85 || dxgi == 86 || dxgi == 115) return Format{2, 1, false};
  if (in(118, 120)) return Format{2, 1, true};
  if (in(60, 65)) return Format{1, 1, false};
  if (in(70, 72) || in(79, 81)) return Format{8, 4, false};
  if (in(73, 78) || in(82, 84) || in(94, 99)) return Format{16, 4, false};
  return std::nullopt;
}

Result<Texture> Texture::make(const TextureDesc& desc) {
  const std::optional<Format> f = format(desc.format);
  if (!f) return fail(TexError::Invalid);
  const u32 depth3d = desc.dimension == Dimension::Tex3d ? desc.depth_or_array : 1;
  const u32 largest = std::max(std::max(std::max(desc.width, desc.height), depth3d), u32{1});
  const u32 mips = desc.mips == 0 ? 32 - static_cast<u32>(std::countl_zero(largest)) : desc.mips;
  const auto plane = [&](u32 bytes) {
    return Desc{
        .dimension = desc.dimension,
        .width = desc.width,
        .height = desc.height,
        .depth = desc.depth_or_array,
        .mips = mips,
        .element_bytes = bytes,
        .block = f->block,
        .samples = std::max(desc.samples, u32{1}),
        .swizzle = desc.swizzle,
    };
  };
  Texture t;
  {
    Result<Layout> color = Layout::make(plane(f->bytes));
    if (!color) return std::unexpected(color.error());
    t.planes.push_back(Plane{.offset = 0, .stencil = false, .layout = std::move(*color)});
  }
  if (f->stencil) {
    Result<Layout> stencil = Layout::make(plane(1));
    if (!stencil) return std::unexpected(stencil.error());
    // Alignments are 256 bytes or a block size, never 0.
    const u64 offset = next_multiple_of64(t.planes[0].layout.size, stencil->alignment);
    t.planes.push_back(Plane{.offset = offset, .stencil = true, .layout = std::move(*stencil)});
  }
  const Plane& last = t.planes.back();
  t.size = last.offset + last.layout.size;
  for (const Plane& p : t.planes) t.alignment = std::max(t.alignment, p.layout.alignment);
  return t;
}

}  // namespace larp::tex
