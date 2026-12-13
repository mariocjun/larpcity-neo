#include "larp/loader/crash.h"

#include <windows.h>

#include <intrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <new>
#include <utility>

#include "larp/loader/console_insn.h"
#include "larp/loader/stacks.h"
#include "larp/loader/tls.h"

namespace larp::crash {
namespace {

// The file crash reports are appended to, besides being printed. Set once;
// leaked.
std::atomic<const Path*> g_log{nullptr};
std::terminate_handler g_previous_terminate = nullptr;

// The title's last lines of debug output, kept for crash reports: a ring.
constexpr usize kSaidLines = 8;
SRWLOCK g_said_lock = SRWLOCK_INIT;
std::array<std::string, kSaidLines> g_said;
usize g_said_first = 0;
usize g_said_len = 0;

// A report of something that is no exception, from the calling thread: the
// text, and for the crash file who noticed and from where.
void report_text(std::string_view text) noexcept {
  CONTEXT context{};
  RtlCaptureContext(&context);
  ULONG_PTR low = 0, high = 0;
  GetCurrentThreadStackLimits(&low, &high);
  detail::Job job;
  job.text = text;
  job.context = &context;
  job.thread = GetCurrentThreadId();
  job.stack_low = low;
  job.stack_high = high;
  job.fatal = true;
  detail::report(job);
}

// In place of the Rust panic hook: std::terminate is what ends the process
// on a failure of ours.
void on_terminate() {
  char text[64];
  const int n = std::snprintf(text, sizeof text, "larp: terminate on thread %lu", GetCurrentThreadId());
  report_text(std::string_view(text, n > 0 ? static_cast<usize>(n) : 0));
  if (g_previous_terminate != nullptr) g_previous_terminate();
  std::abort();
}

// The general register numbered `n` as instructions encode it.
DWORD64& gpr(CONTEXT& context, u8 n) noexcept {
  switch (n & 15) {
    case 0: return context.Rax;
    case 1: return context.Rcx;
    case 2: return context.Rdx;
    case 3: return context.Rbx;
    case 4: return context.Rsp;
    case 5: return context.Rbp;
    case 6: return context.Rsi;
    case 7: return context.Rdi;
    case 8: return context.R8;
    case 9: return context.R9;
    case 10: return context.R10;
    case 11: return context.R11;
    case 12: return context.R12;
    case 13: return context.R13;
    case 14: return context.R14;
    default: return context.R15;
  }
}

// SSE4a's extrq/insertq (register forms, the only ones there are) on the
// saved XMM registers; returns the instruction's length. The caller's code
// bytes are readable up to the instruction's end.
std::optional<usize> sse4a(const u8* code, M128A* xmm) noexcept {
  const auto b = [code](usize i) -> u32 { return code[i]; };
  const u32 prefix = b(0);
  u32 rex = 0;
  usize at = 1;
  if ((b(1) & 0xf0) == 0x40) {
    rex = b(1);
    at = 2;
  }
  if (!(prefix == 0x66 || prefix == 0xf2) || b(at) != 0x0f || !(b(at + 1) == 0x78 || b(at + 1) == 0x79)) {
    return std::nullopt;
  }
  const u32 modrm = b(at + 2);
  if ((modrm >> 6) != 3) return std::nullopt;
  const usize dst = ((modrm >> 3) & 7) | ((rex & 4) << 1);
  const usize src = (modrm & 7) | ((rex & 1) << 3);
  const bool immediate = b(at + 1) == 0x78;
  u32 field_len = 0, field_index = 0;
  usize len = 0;
  if (immediate) {
    field_len = b(at + 3);
    field_index = b(at + 4);
    len = at + 5;
  } else {
    // extrq reads its fields from src's low half, insertq from its high.
    const u64 f = prefix == 0x66 ? static_cast<u64>(xmm[src].Low) : static_cast<u64>(xmm[src].High);
    field_len = static_cast<u32>(f & 0xff);
    field_index = static_cast<u32>((f >> 8) & 0xff);
    len = at + 3;
  }
  const u32 n = field_len & 63;
  const u32 at_bit = field_index & 63;
  const u32 bits = n == 0 ? 64 : n;
  const u64 mask = bits == 64 ? ~u64{0} : (u64{1} << bits) - 1;
  if (prefix == 0x66) {
    // extrq: register form takes its fields from src, works on dst.
    if (immediate && ((modrm >> 3) & 7) != 0) return std::nullopt;
    const usize target = immediate ? src : dst;
    xmm[target].Low = (xmm[target].Low >> at_bit) & mask;
  } else {
    const u64 value = (xmm[src].Low & mask) << at_bit;
    xmm[dst].Low = (xmm[dst].Low & ~(mask << at_bit)) | value;
  }
  return len;
}

// Console CPUs are Zen 2: titles use AMD-only instructions Intel CPUs lack.
// Does their job instead: clzero (0f 01 fc) zeroes the 64-byte line at rax;
// monitorx/mwaitx (0f 01 fa/fb) are wait hints, so a spin loop around them
// works with mwaitx as a yield.
bool emulate_amd_only(EXCEPTION_POINTERS* info) noexcept {
  // The system passes valid exception pointers; the faulting instruction's
  // bytes are readable, as the CPU just fetched them.
  const EXCEPTION_RECORD& record = *info->ExceptionRecord;
  CONTEXT& context = *info->ContextRecord;
  if (record.ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION) return false;
  const u8* code = reinterpret_cast<const u8*>(context.Rip);
  u8 head[3];
  std::memcpy(head, code, 3);
  if (head[0] == 0x0f && head[1] == 0x01 && head[2] == 0xfc) {
    std::memset(reinterpret_cast<void*>(context.Rax & ~u64{63}), 0, 64);
  } else if (head[0] == 0x0f && head[1] == 0x01 && head[2] == 0xfa) {
    // nothing to do
  } else if (head[0] == 0x0f && head[1] == 0x01 && head[2] == 0xfb) {
    SwitchToThread();
  } else {
    // Only bytes inside the faulting instruction's page are read: the next
    // page may not be mapped.
    const usize room = 0x1000 - static_cast<usize>(context.Rip & 0xfff);
    u8 bytes[32] = {};
    const usize n = room < sizeof bytes ? room : sizeof bytes;
    std::memcpy(bytes, code, n);
    if (const auto pass = detail::clwb_loop(std::span<const u8>(bytes, n))) {
      // A whole write-back loop in one exception (see clwb_loop).
      const u64 limit = gpr(context, pass->limit);
      DWORD64& base = gpr(context, pass->base);
      base = base <= limit ? base + ((limit - base) / 64 + 1) * 64 : base + 64;
      const u32 flags = detail::cmp_flags(base, limit);
      context.EFlags = (context.EFlags & ~detail::kCmpFlags) | flags;
      context.Rip += pass->len;
      return true;
    }
    if (n >= 15) {
      if (const auto len = detail::clwb_len(std::span<const u8, 15>(bytes, 15))) {
        // A write-back hint: the PC's memory is coherent, so it has nothing to do.
        context.Rip += *len;
        return true;
      }
    }
    const auto len = sse4a(code, context.FltSave.XmmRegisters);
    if (!len) return false;
    context.Rip += *len;
    return true;
  }
  context.Rip += 3;
  return true;
}

// Reject an invalid field address rather than wrapping it into a different mapping.
constexpr uptr field_address(uptr base, uptr offset) noexcept {
  return base != 0 && offset <= ~uptr{0} - base ? base + offset : 0;
}

// The magic first parameter of MSVC's C++ throw.
constexpr uptr kCppMagic = 0x19930520;

// What a C++ throw threw: the decorated name of its type, then its value
// where that names the cause (an integer, e.g. an HRESULT; a standard
// exception's message). `p` are the parameters of a live MSVC throw; nullopt
// where its metadata is missing or its type count is not believable.
std::optional<std::string> thrown(std::span<const uptr> p) {
  if (p.size() < 4 || p[0] != kCppMagic || p[2] == 0 || p[3] == 0) return std::nullopt;
  // A corrupted count must not make the crash handler walk an unbounded
  // array while the process is already failing.
  constexpr uptr kMaxCatchableTypes = 64;
  // The throw's ThrowInfo, its RVAs relative to p[3]: catchable type array
  // at +12 (count, then type RVAs), each type's descriptor at +4, whose
  // decorated name starts at +16; the object is at p[1]. An RVA of 0 is none.
  // Every read is of the title's memory, which a broken throw can point
  // anywhere: each is checked first, so a bad pointer gives a shorter line,
  // not a fault inside the crash handler (upstream #5548).
  const auto rva = [](uptr at) -> std::optional<uptr> {
    const auto v = detail::read_u32_if_readable(at);
    if (!v) return std::nullopt;
    return uptr{*v};
  };
  const auto types_rva = rva(field_address(p[2], 12));
  if (!types_rva || *types_rva == 0) return std::nullopt;
  const uptr types = field_address(p[3], *types_rva);
  const auto count_read = rva(types);
  if (!count_read) return std::nullopt;
  const uptr count = *count_read;
  if (count == 0 || count > kMaxCatchableTypes) return std::nullopt;
  const auto name = [&](uptr i) -> std::optional<std::string> {
    const auto catchable = rva(field_address(types, 4 + 4 * i));
    if (!catchable || *catchable == 0) return std::nullopt;
    const auto descriptor = rva(field_address(p[3], *catchable + 4));
    if (!descriptor || *descriptor == 0) return std::nullopt;
    return detail::read_cstr_if_readable(field_address(p[3], *descriptor + 16), 256);
  };
  // The first entry is read only now that the count was checked.
  const std::optional<std::string> first = name(0);
  if (!first) return std::nullopt;
  std::string value;
  // int, unsigned, long (HRESULT), unsigned long
  const bool integer = *first == ".H" || *first == ".I" || *first == ".J" || *first == ".K";
  if (integer && p[1] != 0) {
    if (const auto v = detail::read_u32_if_readable(p[1])) value = std::format(" = {:#010x}", *v);
  } else {
    bool standard = false;
    for (uptr i = 0; i < count && !standard; ++i) standard = name(i) == std::optional<std::string>(".?AVexception@std@@");
    if (standard && p[1] != 0) {
      // std::exception keeps its message after the table pointer.
      const auto message = detail::read_uptr_if_readable(field_address(p[1], sizeof(uptr)));
      if (message && *message != 0) {
        if (const auto text = detail::read_cstr_if_readable(*message, 512)) value = std::format(": {}", *text);
      }
    }
  }
  return std::format("{}{}", *first, value);
}

// See report_unhandled. `fatal`: the run ends with it. `first_chance`: a
// handler may still take it, unless detail::early_reason says why not.
void report(const char* what, const EXCEPTION_POINTERS* info, bool fatal, bool first_chance = false) noexcept {
  detail::Job job;
  job.what = what;
  job.info = info;
  job.thread = GetCurrentThreadId();
  job.fatal = fatal;
  // What only the failing thread can tell: its stack, and for a breakpoint
  // (a title assertion) its block of the title's thread-local data.
  ULONG_PTR low = 0, high = 0;
  GetCurrentThreadStackLimits(&low, &high);
  if (first_chance && info != nullptr && info->ExceptionRecord != nullptr && info->ContextRecord != nullptr) {
    const char* const early =
        detail::early_reason(info->ExceptionRecord->ExceptionCode, *info->ContextRecord, low, high);
    if (early != nullptr && detail::take_early_report()) {
      job.early = early;
      job.fatal = true;
    }
  }
  job.stack_low = low;
  job.stack_high = high;
  if (info != nullptr && info->ExceptionRecord != nullptr && info->ExceptionRecord->ExceptionCode == 0x80000003u) {
    if (const auto index = tls::title_tls_index()) {
      // The thread's TLS array pointer, a plain load. The array has the
      // title's slot; its block, if the thread has one, is larger than the
      // words a report reads.
      const uptr array = static_cast<uptr>(__readgsqword(0x58));
      job.tls_block = detail::title_tls_block(array, *index);
      // (The Rust's `diagnostics` feature adds tls_watch's line here; that
      // module is not part of this port.)
    }
  }
  detail::report(job);
}

// A write to address 0: how the title kills itself on purpose. Its watchdog
// (hooks.h) writes there 30 s after the frame loop stops.
bool writes_zero(const EXCEPTION_RECORD& record) noexcept {
  return record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && record.NumberParameters >= 2 &&
         record.ExceptionInformation[0] == 1 && record.ExceptionInformation[1] == 0;
}

// `LARP_STACKS_AT_KILL=1`: on the first such write, every other thread's
// stack, to name what the frame loop was stuck in.
bool stacks_at_kill() noexcept {
  static const bool on = [] {
    char value[4] = {};
    const DWORD n = GetEnvironmentVariableA("LARP_STACKS_AT_KILL", value, sizeof value);
    return n == 1 && value[0] == '1';
  }();
  static std::atomic<bool> done{false};
  return on && !done.exchange(true, std::memory_order_relaxed);
}

LONG CALLBACK handler(EXCEPTION_POINTERS* info) {
  if (info == nullptr || info->ExceptionRecord == nullptr || info->ContextRecord == nullptr)
    return EXCEPTION_CONTINUE_SEARCH;
  // A fault of search_cut's own walk (a stack that is not what its unwind
  // data says): its to take, without a word.
  if (detail::searching()) return EXCEPTION_CONTINUE_SEARCH;
  // An instruction of the console's CPU this one lacks: emulated, the title
  // goes on.
  if (info->ExceptionRecord->ExceptionCode == EXCEPTION_ILLEGAL_INSTRUCTION) {
    // The faulting thread's context, for the exception being dispatched.
    const int r = console_insn::emulate(info->ContextRecord);
    if (r != 0) return static_cast<LONG>(r);
  }
  if (emulate_amd_only(info)) return EXCEPTION_CONTINUE_EXECUTION;
  switch (classify(info->ExceptionRecord->ExceptionCode)) {
    case Severity::Quiet:
      // Raised on purpose and handled (debug output, a C++ throw, a guard
      // page): reported only if it turns out nobody handles it.
      break;
    case Severity::FirstChance:
      report("first-chance exception", info, false, true);
      if (writes_zero(*info->ExceptionRecord) && stacks_at_kill()) stacks::dump_stacks();
      break;
    case Severity::Fatal:
      // The system ends the process without asking the unhandled filter.
      report("fatal exception", info, true);
      break;
  }
  return EXCEPTION_CONTINUE_SEARCH;
}

LONG WINAPI unhandled_filter(EXCEPTION_POINTERS* info) {
  // The system passes the exception being dispatched.
  report_unhandled(info);
  return EXCEPTION_CONTINUE_SEARCH;
}

}  // namespace

namespace detail {

std::optional<usize> clwb_len(std::span<const u8, 15> code) noexcept {
  const usize at = (code[1] & 0xf0) == 0x40 ? 2 : 1;
  if (code[0] != 0x66 || code[at] != 0x0f || code[at + 1] != 0xae) return std::nullopt;
  const u32 modrm = code[at + 2];
  const u32 mode = modrm >> 6;
  const u32 rm = modrm & 7;
  if (mode == 3 || ((modrm >> 3) & 7) != 6) return std::nullopt;
  usize len = at + 3;
  u32 base = rm;
  if (rm == 4) {
    base = code[len] & 7u;
    len += 1;
  }
  if (mode == 0) {
    if (rm == 5 || (rm == 4 && base == 5)) len += 4;
  } else if (mode == 1) {
    len += 1;
  } else if (mode == 2) {
    len += 4;
  }
  return len;
}

std::optional<ClwbLoop> clwb_loop(std::span<const u8> code) noexcept {
  // clwb [base]: 66 [40|41] 0f ae, ModRM mod 00, reg 6, no SIB or displacement.
  if (code.size() < 2) return std::nullopt;
  u32 rex = 0;
  usize at = 1;
  if (code[1] == 0x40 || code[1] == 0x41) {
    rex = code[1];
    at = 2;
  }
  if (code[0] != 0x66) return std::nullopt;
  if (code.size() < at + 2 || code[at] != 0x0f || code[at + 1] != 0xae) return std::nullopt;
  if (code.size() < at + 3) return std::nullopt;
  const u32 modrm = code[at + 2];
  const u32 rm = modrm & 7;
  if ((modrm >> 6) != 0 || ((modrm >> 3) & 7) != 6 || rm == 4 || rm == 5) return std::nullopt;
  const u32 base = rm | ((rex & 1) << 3);
  // add base, 0x40: REX.W(+B) 83 /0 ib.
  const usize add = at + 3;
  if (code.size() < add + 4) return std::nullopt;
  if (code[add] != (0x48u | (base >> 3)) || code[add + 1] != 0x83 || code[add + 2] != (0xc0u | (base & 7)) ||
      code[add + 3] != 0x40) {
    return std::nullopt;
  }
  // cmp base, limit: REX.W 39 /r with base in r/m.
  const usize cmp = add + 4;
  if (code.size() < cmp + 3) return std::nullopt;
  const u32 cmp_rex = code[cmp];
  const u32 cmp_modrm = code[cmp + 2];
  if (cmp_rex < 0x48 || cmp_rex > 0x4f || code[cmp + 1] != 0x39) return std::nullopt;
  if ((cmp_modrm >> 6) != 3 || ((cmp_modrm & 7) | ((cmp_rex & 1) << 3)) != base) return std::nullopt;
  const u32 limit = ((cmp_modrm >> 3) & 7) | ((cmp_rex & 4) << 1);
  // jbe top.
  const usize jump = cmp + 3;
  const usize len = jump + 2;
  if (code.size() < jump + 1 || code[jump] != 0x76) return std::nullopt;
  if (code.size() < jump + 2) return std::nullopt;
  if (static_cast<i64>(static_cast<i8>(code[jump + 1])) != -static_cast<i64>(len)) return std::nullopt;
  if (limit == base) return std::nullopt;
  return ClwbLoop{static_cast<u8>(base), static_cast<u8>(limit), len};
}

u32 cmp_flags(u64 a, u64 b) noexcept {
  const u64 r = a - b;
  u32 flags = a < b ? 1u : 0u;
  if (std::popcount(static_cast<u8>(r & 0xff)) % 2 == 0) flags |= 1u << 2;
  flags |= static_cast<u32>(((a ^ b ^ r) >> 4) & 1) << 4;
  if (r == 0) flags |= 1u << 6;
  flags |= static_cast<u32>(r >> 63) << 7;
  flags |= static_cast<u32>(((a ^ b) & (a ^ r)) >> 63) << 11;
  return flags;
}

std::optional<std::string> thrown(std::span<const uptr> parameters) { return crash::thrown(parameters); }

bool readable(uptr address, usize len) noexcept {
  if (address == 0 || len > ~uptr{0} - address) return false;
  const uptr end = address + len;
  uptr at = address;
  while (at < end) {
    MEMORY_BASIC_INFORMATION info{};
    // Reads the address space's bookkeeping, not `at` itself.
    constexpr DWORD read_access = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ |
                                  PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    if (VirtualQuery(reinterpret_cast<LPCVOID>(at), &info, sizeof info) == 0 || info.State != MEM_COMMIT ||
        (info.Protect & PAGE_GUARD) != 0 || (info.Protect & read_access) == 0) {
      return false;
    }
    const uptr base = reinterpret_cast<uptr>(info.BaseAddress);
    const uptr next = info.RegionSize > ~uptr{0} - base ? ~uptr{0} : base + info.RegionSize;
    if (next <= at) return false;
    at = next;
  }
  return true;
}

bool read_bytes_if_readable(uptr at, std::span<u8> out) noexcept {
  if (out.empty() || !readable(at, out.size())) return false;
  SIZE_T copied = 0;
  return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<LPCVOID>(at), out.data(), out.size(), &copied) &&
         copied == out.size();
}

std::optional<u32> read_u32_if_readable(uptr at) noexcept {
  u32 v = 0;
  if (!read_bytes_if_readable(at, {reinterpret_cast<u8*>(&v), sizeof v})) return std::nullopt;
  return v;
}

std::optional<uptr> read_uptr_if_readable(uptr at) noexcept {
  uptr v = 0;
  if (!read_bytes_if_readable(at, {reinterpret_cast<u8*>(&v), sizeof v})) return std::nullopt;
  return v;
}

std::optional<std::string> read_cstr_if_readable(uptr at, usize max_len) {
  std::string out;
  uptr cur = at;
  while (out.size() < max_len) {
    // Up to the end of `cur`'s page, so a short string at a page's tail
    // needs only that page.
    const usize room = 0x1000 - (cur & 0xfff);
    u8 snapshot[64];
    const usize take = std::min({room, max_len - out.size(), sizeof snapshot});
    if (!read_bytes_if_readable(cur, {snapshot, take})) return std::nullopt;
    const char* chars = reinterpret_cast<const char*>(snapshot);
    for (usize i = 0; i < take; ++i) {
      if (chars[i] == '\0') return out;
      out.push_back(chars[i]);
    }
    cur += take;
  }
  // No terminator within `max_len`.
  return std::nullopt;
}

uptr title_tls_block(uptr array, u32 index) noexcept {
  if (array == 0) return 0;
  const auto block = read_uptr_if_readable(field_address(array, static_cast<uptr>(index) * sizeof(uptr)));
  // The report reads its words at +0x180 to +0x1c8.
  if (!block || *block == 0 || !readable(*block, 0x1D0)) return 0;
  return *block;
}

const Path* crash_log() noexcept { return g_log.load(std::memory_order_acquire); }

// The kept lines; nothing if another thread holds them (it may be the one
// that faulted).
void title_said(void (*put)(void* to, std::string_view line), void* to) noexcept {
  if (TryAcquireSRWLockExclusive(&g_said_lock) == 0) return;
  for (usize i = 0; i < g_said_len; ++i) put(to, g_said[(g_said_first + i) % kSaidLines]);
  ReleaseSRWLockExclusive(&g_said_lock);
}

bool emulate_amd_only(_EXCEPTION_POINTERS* info) noexcept { return crash::emulate_amd_only(info); }

long handler(_EXCEPTION_POINTERS* info) { return crash::handler(info); }

std::string utf8(std::wstring_view wide) {
  if (wide.empty()) return {};
  const int n =
      WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr, nullptr);
  if (n <= 0) return {};
  std::string out(static_cast<usize>(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), out.data(), n, nullptr, nullptr);
  return out;
}

}  // namespace detail

void log_crashes_to(Path file) {
  const Path* fresh = new (std::nothrow) Path(std::move(file));
  if (fresh == nullptr) return;
  const Path* expected = nullptr;
  if (!g_log.compare_exchange_strong(expected, fresh, std::memory_order_release, std::memory_order_relaxed)) {
    delete fresh;
    return;
  }
  g_previous_terminate = std::set_terminate(&on_terminate);
}

void log_crash(std::string_view text) { report_text(text); }

void note_title_output(std::string_view line) {
  if (line.empty()) return;
  // The title's own crash reporter at work: one comparison a line.
  if (is_title_reporter_line(line)) detail::title_reporter_said(line);
  AcquireSRWLockExclusive(&g_said_lock);
  if (g_said_len == kSaidLines) {
    g_said[g_said_first].assign(line);
    g_said_first = (g_said_first + 1) % kSaidLines;
  } else {
    g_said[(g_said_first + g_said_len) % kSaidLines].assign(line);
    ++g_said_len;
  }
  ReleaseSRWLockExclusive(&g_said_lock);
}

void report_crashes() {
  // Registers handlers that only read the exception they are given; the
  // title's own filter, once it sets one, takes the place of ours and calls
  // report_unhandled first.
  console_insn::configure();
  start_reports();
  AddVectoredExceptionHandler(0, &handler);
  SetUnhandledExceptionFilter(&unhandled_filter);
  // (The Rust's `diagnostics` feature installs tls_watch here; that module
  // is not part of this port.)
}

void report_unhandled_at_start() {
  start_reports();
  SetUnhandledExceptionFilter(&unhandled_filter);
}

void report_unhandled(const _EXCEPTION_POINTERS* info) { report("unhandled exception", info, true); }

std::vector<u64> unwind(const _CONTEXT& context) {
  ULONG_PTR low = 0, high = 0;
  GetCurrentThreadStackLimits(&low, &high);
  std::vector<u64> frames;
  frames.reserve(kMaxFrames);
  unwind_into(context, low, high, frames);
  return frames;
}

namespace {

// The frame register of the function `entry` (of `image`) describes: the low
// four bits of the fourth byte of its unwind information; 0 for none.
u8 frame_register_of(DWORD64 image, PRUNTIME_FUNCTION entry) noexcept {
  const u8* info = reinterpret_cast<const u8*>(static_cast<uptr>(image) + entry->UnwindData);
  return info[3] & 0x0F;
}

// The general register an unwind code numbers `n` (0 rax .. 15 r15).
DWORD64* unwind_register(CONTEXT& context, u8 n) noexcept { return &gpr(context, n); }

}  // namespace

void unwind_into(const _CONTEXT& from, uptr low, uptr high, std::vector<u64>& frames, u64* callers) {
  static_assert(kMaxFrames <= 64);
  if (callers != nullptr) *callers = 0;
#ifdef CONTEXT_UNWOUND_TO_CALL
  constexpr DWORD kUnwoundToCall = CONTEXT_UNWOUND_TO_CALL;
#else
  constexpr DWORD kUnwoundToCall = 0;  // older SDK without this indication
#endif
  // RtlVirtualUnwind writes the context with 16-byte aligned stores: our
  // copy is aligned whatever the caller's was.
  alignas(16) CONTEXT context = from;
  frames.push_back(context.Rip);
  while (frames.size() < kMaxFrames) {
    // Stop where reading the stack would fault inside this handler.
    const uptr rsp = static_cast<uptr>(context.Rsp);
    if (rsp < low || rsp + 8 > high) break;
    DWORD64 image = 0;
    // Looks up the function table entry covering Rip, if any.
    const PRUNTIME_FUNCTION entry = RtlLookupFunctionEntry(context.Rip, &image, nullptr);
    if (entry == nullptr) {
      // `rsp` is inside this thread's stack.
      context.Rip = *reinterpret_cast<const u64*>(rsp);
      context.Rsp += 8;
    } else {
      // A function that keeps a frame register is unwound through it:
      // RtlVirtualUnwind reads the stack at that register. Walking a thread
      // that was stopped anywhere, the register can hold anything, and the
      // read faulted inside ntdll. Stop where it does not point into this
      // thread's stack. `entry` is the table entry the lookup gave for
      // `image`; its unwind information lies in that image, the frame
      // register in the low four bits of its fourth byte.
      const u8 frame_register = frame_register_of(image, entry);
      if (frame_register != 0) {
        const uptr value = static_cast<uptr>(*unwind_register(context, frame_register));
        if (value < low || value >= high) break;
      }
      PVOID data = nullptr;
      DWORD64 frame = 0;
      // The system marks returns and clears the flag on trap frames. Clear
      // any previous result first in case this runtime leaves it untouched.
      if (callers != nullptr) context.ContextFlags &= ~kUnwoundToCall;
      RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, context.Rip, entry, &context, &data, &frame, nullptr);
    }
    if (context.Rip == 0) break;
    if (callers != nullptr && (entry == nullptr || (context.ContextFlags & kUnwoundToCall) != 0)) {
      *callers |= u64{1} << frames.size();
    }
    frames.push_back(context.Rip);
  }
}

namespace detail {

namespace {

// Frames walked before a search is taken to reach the thread's start.
constexpr usize kSearchFrames = 512;
thread_local bool t_searching = false;

// search_cut's walk; a fault of its own reads ends it as not cut.
bool search_cut_walk(const _CONTEXT& from, uptr low, uptr high) noexcept {
  __try {
    alignas(16) CONTEXT context = from;
    for (usize depth = 0; depth < kSearchFrames; ++depth) {
      const uptr rsp = static_cast<uptr>(context.Rsp);
      if (rsp < low || rsp + 8 > high) return false;
      DWORD64 image = 0;
      const PRUNTIME_FUNCTION entry = RtlLookupFunctionEntry(context.Rip, &image, nullptr);
      if (entry == nullptr) {
        if (depth != 0) return true;
        // `rsp` is inside this thread's stack.
        context.Rip = *reinterpret_cast<const u64*>(rsp);
        context.Rsp += 8;
      } else {
        // As unwind_into: a frame register that points elsewhere ends the walk.
        const u8 frame_register = frame_register_of(image, entry);
        if (frame_register != 0) {
          const uptr value = static_cast<uptr>(*unwind_register(context, frame_register));
          if (value < low || value >= high) return false;
        }
        PVOID data = nullptr;
        DWORD64 frame = 0;
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, context.Rip, entry, &context, &data, &frame, nullptr);
      }
      if (context.Rip == 0) return false;
    }
  } __except (EXCEPTION_EXECUTE_HANDLER) {
  }
  return false;
}

}  // namespace

bool searching() noexcept { return t_searching; }

bool search_cut(const _CONTEXT& context, uptr low, uptr high) noexcept {
  if (t_searching) return false;
  t_searching = true;
  const bool cut = search_cut_walk(context, low, high);
  t_searching = false;
  return cut;
}

const char* early_reason(u32 code, const _CONTEXT& context, uptr low, uptr high) noexcept {
  if (code == 0x80000003u) {
    return "a breakpoint is a title's assertion, which nothing of the title's takes; its own crash reporter may "
           "end the process without the unhandled-exception filter being asked";
  }
  // No walk here: the thread has a few kilobytes of stack left.
  if (code == 0xC00000FDu) {
    return "a stack overflow leaves the thread too little stack for the unhandled-exception filter to run on, "
           "and nothing takes one";
  }
  if (search_cut(context, low, high)) {
    return "a caller's frame on this thread's stack has no unwind data (a hook that keeps the return address "
           "aside while the title's function runs), so the system's search for a handler ends there and the "
           "unhandled-exception filter is not asked";
  }
  return nullptr;
}

}  // namespace detail

void unwind_copy(const _CONTEXT& from, std::span<const u8> copy, usize len, std::vector<u64>& frames) {
  alignas(16) CONTEXT context = from;
  frames.push_back(context.Rip);
  const uptr real_lo = static_cast<uptr>(context.Rsp), buf_lo = reinterpret_cast<uptr>(copy.data());
  const uptr real_hi = real_lo + len, buf_hi = buf_lo + len;
  const auto moved = [&](u64 x) -> u64 { return x >= real_lo && x < real_hi ? x - real_lo + buf_lo : x; };
  const auto move_all = [&](CONTEXT& c) {
    for (DWORD64* r : {&c.Rbx, &c.Rbp, &c.Rsi, &c.Rdi, &c.R12, &c.R13, &c.R14, &c.R15}) *r = moved(*r);
  };
  context.Rsp = buf_lo;
  move_all(context);
  while (frames.size() < kMaxFrames) {
    const uptr rsp = static_cast<uptr>(context.Rsp);
    if (rsp < buf_lo || rsp + 8 > buf_hi) break;
    DWORD64 image = 0;
    const PRUNTIME_FUNCTION entry = RtlLookupFunctionEntry(context.Rip, &image, nullptr);
    if (entry == nullptr) {
      // `rsp` is inside the copy.
      std::memcpy(&context.Rip, reinterpret_cast<const void*>(rsp), 8);
      context.Rsp += 8;
    } else {
      const u8 frame_register = frame_register_of(image, entry);
      if (frame_register != 0) {
        if (frame_register == 4) break;  // rsp is no frame register
        DWORD64* const reg = unwind_register(context, frame_register);
        *reg = moved(*reg);
        const uptr at = static_cast<uptr>(*reg);
        if (at < buf_lo || at >= buf_hi) break;
      }
      PVOID data = nullptr;
      DWORD64 frame = 0;
      // `entry` belongs to `image`; the context is our copy and its stack
      // registers point into `copy`, whose zeros after `len` take reads past
      // the frames copied.
      RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, context.Rip, entry, &context, &data, &frame, nullptr);
      move_all(context);
    }
    if (context.Rip == 0) break;
    frames.push_back(context.Rip);
  }
}


}  // namespace larp::crash
