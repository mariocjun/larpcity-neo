// console_insn's Windows half: emulate() on the faulting thread's CONTEXT.
// Port of larp-loader/src/console_insn.rs (emulate, apply, zero, gpr,
// writable_end, next_page_readable, jump_over).
#include <intrin.h>
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <format>
#include <optional>
#include <tuple>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/loader/console_insn.h"
#include "larp/loader/threads.h"

namespace larp::console_insn {
namespace {

constexpr u32 kRegionUses = 4096;  // answers a remembered region gives
constexpr u64 kCallerReads = 15;   // the caller tells a clwb from this much page
constexpr u64 kReportFrom = u64{1} << 16;

// Writable regions Windows named, remembered by a thread.
struct Regions {
  struct Slot {
    u64 start = 0, end = 0;
    u32 uses = 0;  // 0: empty
  };
  Slot slots[4];
  usize next = 0;

  bool find(u64 at, u64& end) noexcept {
    for (auto& s : slots) {
      if (s.uses > 0 && s.start <= at && at < s.end) {
        --s.uses;
        end = s.end;
        return true;
      }
    }
    return false;
  }
  void remember(u64 start, u64 end) noexcept {
    usize i = next % 4;
    for (usize k = 0; k < 4; ++k) {
      if (slots[k].uses == 0) {
        i = k;
        break;
      }
    }
    slots[i] = Slot{start, end, kRegionUses};
    next = (i + 1) % 4;
  }
};

// Answers about the page after an instruction's: its address and readability.
struct Answers {
  struct Slot {
    bool used = false;
    u64 at = 0;
    bool readable = false;
  };
  Slot slots[4];
  usize next = 0;

  bool get(u64 at, bool& readable) const noexcept {
    for (const auto& s : slots) {
      if (s.used && s.at == at) {
        readable = s.readable;
        return true;
      }
    }
    return false;
  }
  void put(u64 at, bool readable) noexcept {
    const usize i = next % 4;
    slots[i] = Slot{true, at, readable};
    next = (i + 1) % 4;
  }
};

thread_local Regions t_regions;
thread_local Answers t_answers;

std::atomic<u64> g_emulated{0}, g_queries{0}, g_zeroed{0};
std::atomic<u32> g_logged{0};
std::atomic<bool> g_replacing{false};
std::atomic<bool> g_patching{false};
std::atomic<bool> g_allow_any_code_for_test{false};
std::atomic<u64> g_sites_patched{0}, g_sites_refused{0}, g_sites_full{0};

constexpr usize kMaxWaitSites = 64;
constexpr std::array<u8, 3> kMonitorx = {0x0F, 0x01, 0xFA};
constexpr std::array<u8, 3> kMwaitx = {0x0F, 0x01, 0xFB};
// monitorx -> nop dword [rax]; mwaitx -> pause; nop (upstream 11b82f72e555).
constexpr std::array<u8, 3> kMonitorxPatched = {0x0F, 0x1F, 0x00};
constexpr std::array<u8, 3> kMwaitxPatched = {0xF3, 0x90, 0x90};

struct WaitSites {
  std::array<std::atomic<u64>, kMaxWaitSites> addrs{};
  // 0: empty, 1: refused, 2: patched.
  std::array<std::atomic<u8>, kMaxWaitSites> states{};
  std::atomic<usize> count{0};

  [[nodiscard]] std::optional<bool> find(u64 at) const noexcept {
    const usize n = std::min(count.load(std::memory_order_acquire), kMaxWaitSites);
    for (usize i = 0; i < n; ++i) {
      const u8 st = states[i].load(std::memory_order_acquire);
      if (st != 0 && addrs[i].load(std::memory_order_relaxed) == at) {
        return st == 2;
      }
    }
    return std::nullopt;
  }

  [[nodiscard]] bool full() const noexcept { return count.load(std::memory_order_acquire) >= kMaxWaitSites; }

  // Called under g_replacing exclusive guard.
  void put(u64 at, bool patched) noexcept {
    const usize i = count.load(std::memory_order_relaxed);
    if (i >= kMaxWaitSites) return;
    addrs[i].store(at, std::memory_order_relaxed);
    states[i].store(patched ? 2 : 1, std::memory_order_release);
    count.store(i + 1, std::memory_order_release);
  }

  void clear_for_test() noexcept {
    count.store(0, std::memory_order_release);
    for (usize i = 0; i < kMaxWaitSites; ++i) {
      states[i].store(0, std::memory_order_release);
      addrs[i].store(0, std::memory_order_relaxed);
    }
  }
};

WaitSites g_wait_sites{};

struct PatchSpan {
  u64 at = 0;
  usize width = 0;
  usize offset = 0;
};

[[nodiscard]] std::optional<PatchSpan> wait_span(u64 at, usize len) noexcept {
  const u64 word8 = at & ~u64{7};
  const usize off8 = static_cast<usize>(at - word8);
  if (off8 + len <= 8) return PatchSpan{word8, 8, off8};
  const u64 word16 = at & ~u64{15};
  const usize off16 = static_cast<usize>(at - word16);
  if (off16 + len <= 16) return PatchSpan{word16, 16, off16};
  return std::nullopt;
}

[[nodiscard]] bool host_has_cmpxchg16b() noexcept {
  int info[4]{};
  __cpuid(info, 1);
  return (info[2] & (1 << 13)) != 0;
}

[[nodiscard]] bool exchange_wait_bytes(const PatchSpan& sp, const std::array<u8, 3>& expected,
                                       const std::array<u8, 3>& replacement) noexcept {
  if (sp.width == 16 && !host_has_cmpxchg16b()) return false;
  auto* const base = reinterpret_cast<u8*>(sp.at);
  DWORD was = 0;
  if (VirtualProtect(base, sp.width, PAGE_EXECUTE_READWRITE, &was) == 0) return false;
  bool ok = false;
  if (sp.width == 8) {
    auto* const cell = reinterpret_cast<volatile LONG64*>(base);
    LONG64 now = _InterlockedCompareExchange64(cell, 0, 0);
    for (int turn = 0; turn < 4; ++turn) {
      u8 buf[8];
      std::memcpy(buf, &now, 8);
      if (std::memcmp(buf + sp.offset, replacement.data(), 3) == 0) {
        ok = true;
        break;
      }
      if (std::memcmp(buf + sp.offset, expected.data(), 3) != 0) break;
      std::memcpy(buf + sp.offset, replacement.data(), 3);
      LONG64 next = 0;
      std::memcpy(&next, buf, 8);
      const LONG64 found = _InterlockedCompareExchange64(cell, next, now);
      if (found == now) {
        ok = true;
        break;
      }
      now = found;
    }
  } else {
    auto* const cell = reinterpret_cast<volatile LONG64*>(base);
    LONG64 cur[2]{0, 0};
    (void)_InterlockedCompareExchange128(cell, 0, 0, cur);
    for (int turn = 0; turn < 4; ++turn) {
      u8 buf[16];
      std::memcpy(buf, cur, 16);
      if (std::memcmp(buf + sp.offset, replacement.data(), 3) == 0) {
        ok = true;
        break;
      }
      if (std::memcmp(buf + sp.offset, expected.data(), 3) != 0) break;
      std::memcpy(buf + sp.offset, replacement.data(), 3);
      LONG64 next[2]{0, 0};
      std::memcpy(next, buf, 16);
      if (_InterlockedCompareExchange128(cell, next[1], next[0], cur) != 0) {
        ok = true;
        break;
      }
    }
  }
  VirtualProtect(base, sp.width, was, &was);
  FlushInstructionCache(GetCurrentProcess(), base, sp.width);
  return ok;
}

void patch_wait(u64 at, OpKind k) noexcept {
  if (!g_patching.load(std::memory_order_relaxed) || g_wait_sites.find(at).has_value()) return;
  if (g_wait_sites.full()) {
    if (g_sites_full.fetch_add(1, std::memory_order_relaxed) == 0) {
      log_text(Level::Warn, "larp_loader::console_insn",
               std::format("console instructions: all {} wait sites are taken; waits at other sites are emulated",
                           kMaxWaitSites));
    }
    return;
  }
  const auto& expected = k == OpKind::Monitorx ? kMonitorx : kMwaitx;
  const auto& replacement = k == OpKind::Monitorx ? kMonitorxPatched : kMwaitxPatched;
  if (g_replacing.exchange(true, std::memory_order_acquire)) return;
  if (!g_wait_sites.find(at).has_value() && !g_wait_sites.full()) {
    const std::optional<PatchSpan> sp = wait_span(at, 3);
    if (!sp) {
      g_wait_sites.put(at, false);
      g_sites_refused.fetch_add(1, std::memory_order_relaxed);
    } else {
      const std::optional<bool> in_code =
          g_allow_any_code_for_test.load(std::memory_order_relaxed)
              ? std::optional<bool>(true)
              : threads::in_title_code(static_cast<uptr>(at), 3);
      if (in_code.has_value()) {
        if (*in_code && exchange_wait_bytes(*sp, expected, replacement)) {
          g_wait_sites.put(at, true);
          g_sites_patched.fetch_add(1, std::memory_order_relaxed);
        } else {
          g_wait_sites.put(at, false);
          g_sites_refused.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }
  }
  g_replacing.store(false, std::memory_order_release);
}

bool query(u64 at, MEMORY_BASIC_INFORMATION& info) noexcept {
  g_queries.fetch_add(1, std::memory_order_relaxed);
  std::memset(&info, 0, sizeof info);
  return VirtualQuery(reinterpret_cast<const void*>(at), &info, sizeof info) != 0;
}

// The end of the writable region holding `at`, or false if it may not be
// written: committed, read-write or execute-read-write (caching modifiers
// aside; a guard page is not).
bool writable_end(u64 at, u64& end) noexcept {
  if (t_regions.find(at, end)) return true;
  MEMORY_BASIC_INFORMATION info;
  if (!query(at, info)) return false;
  const DWORD protect = info.Protect & ~static_cast<DWORD>(PAGE_NOCACHE | PAGE_WRITECOMBINE);
  if (info.State != MEM_COMMIT || (protect != PAGE_READWRITE && protect != PAGE_EXECUTE_READWRITE)) return false;
  const u64 start = reinterpret_cast<u64>(info.BaseAddress);
  const u64 size = info.RegionSize;
  end = start > ~u64{0} - size ? ~u64{0} : start + size;
  t_regions.remember(start, end);
  return true;
}

bool next_page_readable(u64 rip) noexcept {
  bool readable = false;
  if (t_answers.get(rip, readable)) return readable;
  const u64 page = (rip & ~(kPage - 1)) + kPage;
  MEMORY_BASIC_INFORMATION info;
  if (query(page, info)) {
    const DWORD p = info.Protect & 0xff;
    readable = info.State == MEM_COMMIT && (info.Protect & PAGE_GUARD) == 0 &&
               (p == PAGE_READONLY || p == PAGE_READWRITE || p == PAGE_WRITECOPY || p == PAGE_EXECUTE_READ ||
                p == PAGE_EXECUTE_READWRITE || p == PAGE_EXECUTE_WRITECOPY);
  }
  t_answers.put(rip, readable);
  return readable;
}

u64* gpr(CONTEXT& c, usize n) noexcept {
  switch (n) {
    case 0: return &c.Rax;
    case 1: return &c.Rcx;
    case 2: return &c.Rdx;
    case 3: return &c.Rbx;
    case 4: return &c.Rsp;
    case 5: return &c.Rbp;
    case 6: return &c.Rsi;
    case 7: return &c.Rdi;
    case 8: return &c.R8;
    case 9: return &c.R9;
    case 10: return &c.R10;
    case 11: return &c.R11;
    case 12: return &c.R12;
    case 13: return &c.R13;
    case 14: return &c.R14;
    case 15: return &c.R15;
    default: return nullptr;
  }
}

// A short jump to the next instruction over the first two bytes of the
// `len`-byte instruction at `at`, stored atomically inside one aligned
// 8-byte word, one thread at a time. False where that cannot be had.
bool jump_over(u64 at, usize len) noexcept {
  const u64 word = at & ~u64{7};
  const u64 shift = 8 * (at - word);
  if (len < 2 || len - 2 > 127) return false;
  const u8 displacement = static_cast<u8>(len - 2);
  if (shift > 48) return false;
  if (g_replacing.exchange(true, std::memory_order_acquire)) return false;
  const u64 jump = (u64{0xEB} | (u64{displacement} << 8)) << shift;
  const u64 mask = u64{0xFFFF} << shift;
  DWORD old = 0;
  void* const p = reinterpret_cast<void*>(word);
  const bool writable = VirtualProtect(p, 8, PAGE_EXECUTE_READWRITE, &old) != 0;
  if (writable) {
    std::atomic_ref<u64> cell(*static_cast<u64*>(p));
    u64 v = cell.load(std::memory_order_relaxed);
    while (!cell.compare_exchange_weak(v, (v & ~mask) | jump, std::memory_order_relaxed)) {
    }
    VirtualProtect(p, 8, old, &old);
    FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<void*>(at), 2);
  }
  g_replacing.store(false, std::memory_order_release);
  return writable;
}

// The zeroing loop at Rip, `end` after its jb: run region by region until it
// ends, a line may not be written, or the budget; then Rip stays at clzero.
bool zero(CONTEXT& c, u64 limit, u64 end) noexcept {
  u64 rax = c.Rax;
  bool have_flags = false;
  u32 flags = 0;
  u64 zeroed = 0;
  bool done = false;
  while (zeroed < kZeroBudget) {
    const u64 line = rax & ~(kLine - 1);
    u64 region_end = 0;
    if (!writable_end(line, region_end)) break;
    const u64 fits = (region_end > line ? region_end - line : 0) / kLine;
    const Run run = zero_loop_run(rax, limit, std::min(fits, (kZeroBudget - zeroed) / kLine));
    const u64 bytes = run.iterations * kLine;
    std::memset(reinterpret_cast<void*>(line), 0, static_cast<size_t>(bytes));
    zeroed += bytes;
    rax = run.rax;
    have_flags = true;
    flags = run.flags;
    if (!run.more) {
      done = true;
      break;
    }
  }
  if (!have_flags) return false;
  g_zeroed.fetch_add(zeroed, std::memory_order_relaxed);
  c.Rax = rax;
  c.EFlags = (c.EFlags & ~kArithmetic) | flags;
  if (done) c.Rip = end;
  return true;
}

bool apply(CONTEXT& c, const Op& op, u64 next) noexcept {
  switch (op.kind) {
    case OpKind::Clzero: {
      const u64 address = op.addr32 ? (c.Rax & 0xFFFFFFFFu) : c.Rax;
      const u64 line = address & ~(kLine - 1);
      u64 end = 0;
      if (!writable_end(line, end)) return false;
      std::memset(reinterpret_cast<void*>(line), 0, kLine);
      break;
    }
    case OpKind::ZeroLoop: {
      const u64* limit = gpr(c, op.limit);
      if (limit == nullptr) return false;
      return zero(c, *limit, next);
    }
    case OpKind::Rdpru: {
      // MPERF and APERF; any other register reads as zero.
      u64 value = 0;
      if (static_cast<u32>(c.Rcx) <= 1) {
        LARGE_INTEGER count;
        QueryPerformanceCounter(&count);
        value = static_cast<u64>(count.QuadPart);
      }
      c.Rax = value & 0xFFFFFFFFu;
      c.Rdx = value >> 32;
      break;
    }
    case OpKind::Rdpid: {
      u64* r = gpr(c, op.reg);
      if (r == nullptr) return false;
      *r = GetCurrentProcessorNumber();
      break;
    }
    case OpKind::Monitorx:
      patch_wait(c.Rip, OpKind::Monitorx);
      break;
    case OpKind::Mwaitx:
      patch_wait(c.Rip, OpKind::Mwaitx);
      YieldProcessor();
      break;
    case OpKind::Clwb: {
      const usize len = next > c.Rip ? static_cast<usize>(next - c.Rip) : 0;
      const bool replaced = jump_over(c.Rip, len);
      // A clwb that stays faults every time; the caller handles a loop of
      // them in one exception where it knows the encoding and can read it.
      if (!replaced && op.plain && kPage - (c.Rip & (kPage - 1)) >= kCallerReads) return false;
      break;
    }
    case OpKind::Extrq: {
      M128A* xmm = c.FltSave.XmmRegisters;
      if (op.dst >= 16) return false;
      u8 len = op.field.len, index = op.field.index;
      if (op.field.from_register) {
        if (op.field.reg >= 16) return false;
        std::tie(len, index) = field_of(xmm[op.field.reg].Low);
      }
      M128A& d = xmm[op.dst];
      d.Low = extrq(d.Low, len, index);
      d.High = 0;
      break;
    }
    case OpKind::Insertq: {
      M128A* xmm = c.FltSave.XmmRegisters;
      if (op.src >= 16 || op.dst >= 16) return false;
      const M128A s = xmm[op.src];
      u8 len = op.field.len, index = op.field.index;
      if (op.field.from_register) std::tie(len, index) = field_of(static_cast<u64>(s.High));
      M128A& d = xmm[op.dst];
      d.Low = insertq(d.Low, s.Low, len, index);
      d.High = 0;
      break;
    }
    case OpKind::Replaced: return true;
  }
  c.Rip = next;
  return true;
}

}  // namespace

void configure() noexcept {
  int leaf0[4]{};
  __cpuid(leaf0, static_cast<int>(0x8000'0000u));
  bool has_monitorx = false;
  if (static_cast<u32>(leaf0[0]) >= 0x8000'0001u) {
    int leaf1[4]{};
    __cpuid(leaf1, static_cast<int>(0x8000'0001u));
    has_monitorx = (static_cast<u32>(leaf1[2]) & (1u << 29)) != 0;
  }
  if (has_monitorx) return;
  char raw[32]{};
  const DWORD n = GetEnvironmentVariableA("LARP_PATCH_WAITS", raw, sizeof raw);
  bool on = true;
  if (n > 0 && n < sizeof raw) {
    const std::string_view v = switches::detail::trimmed(std::string_view(raw, n));
    static constexpr std::string_view kOff[] = {"0", "off", "false", "no"};
    const auto lower = [](char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c; };
    for (const std::string_view w : kOff) {
      if (v.size() == w.size()) {
        bool same = true;
        for (usize i = 0; same && i < w.size(); ++i) same = lower(v[i]) == w[i];
        if (same) {
          on = false;
          break;
        }
      }
    }
  }
  g_patching.store(on, std::memory_order_relaxed);
  log_text(Level::Info, "larp_loader::console_insn",
           on ? "console instructions: monitorx/mwaitx patched in place where they fault "
                "(LARP_PATCH_WAITS=0 emulates them each time)"
              : "console instructions: monitorx/mwaitx emulated each time (LARP_PATCH_WAITS=0)");
}

int emulate(CONTEXT* ctx) noexcept {
  CONTEXT& c = *ctx;
  const u64 rip = c.Rip;
  u8 bytes[kWindow] = {};
  const usize room = static_cast<usize>(std::min<u64>(kPage - (rip & (kPage - 1)), kWindow));
  std::memcpy(bytes, reinterpret_cast<const void*>(rip), room);
  Decoded d = classify(std::span<const u8>(bytes, room), rip);
  if (d.short_ && room < kWindow && next_page_readable(rip)) {
    std::memcpy(bytes, reinterpret_cast<const void*>(rip), kWindow);
    d = classify(std::span<const u8>(bytes, kWindow), rip);
  }
  if (!d.has_op) {
    if (g_patching.load(std::memory_order_relaxed)) {
      const bool already_patched =
          (room >= 3 && std::memcmp(bytes, kMonitorxPatched.data(), 3) == 0) ||
          (room >= 3 && std::memcmp(bytes, kMwaitxPatched.data(), 3) == 0);
      if (already_patched || g_replacing.load(std::memory_order_acquire) ||
          g_wait_sites.find(rip) == std::optional<bool>(true)) {
        g_emulated.fetch_add(1, std::memory_order_relaxed);
        return -1;
      }
    }
    return 0;
  }
  if (!apply(c, d.op, d.next)) return 0;
  const auto [name, bit] = kind(d.op.kind);
  (void)name;  // logged once per kind by the caller's log layer (bit in logged_kinds())
  g_logged.fetch_or(bit, std::memory_order_relaxed);
  g_emulated.fetch_add(1, std::memory_order_relaxed);
  return -1;  // EXCEPTION_CONTINUE_EXECUTION
}

u64 wait_sites_patched() noexcept { return g_sites_patched.load(std::memory_order_relaxed); }
u64 wait_sites_refused() noexcept { return g_sites_refused.load(std::memory_order_relaxed); }

namespace detail {
void set_patch_waits_for_test(bool on, bool allow_any_code) noexcept {
  g_patching.store(on, std::memory_order_relaxed);
  g_allow_any_code_for_test.store(allow_any_code, std::memory_order_relaxed);
  g_wait_sites.clear_for_test();
  g_sites_patched.store(0, std::memory_order_relaxed);
  g_sites_refused.store(0, std::memory_order_relaxed);
  g_sites_full.store(0, std::memory_order_relaxed);
}
}  // namespace detail

Stats stats() noexcept {
  return Stats{g_emulated.load(std::memory_order_relaxed), g_queries.load(std::memory_order_relaxed),
               g_zeroed.load(std::memory_order_relaxed), g_logged.load(std::memory_order_relaxed)};
}

bool report_due(u64 count) noexcept { return count >= kReportFrom && (count & (count - 1)) == 0; }

}  // namespace larp::console_insn
