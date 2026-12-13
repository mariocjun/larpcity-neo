// Console (Zen 2) instructions the host may lack, done in software: the pure
// part of larp-loader's console_insn.rs. `classify` says what the bytes at a
// faulting address are; the arithmetic helpers do SSE4a's field operations
// and the zeroing loop's iterations. The vectored handler that applies them
// to a thread context comes with the rest of the loader.
//
// Decoding uses Zydis with MPX mode off, matching iced-x86 (refdiff insn:
// identical on 60,000 windows; refdiff insn-math on 200,000).
#pragma once

#include <span>
#include <string>
#include <utility>

#include "larp/core/base.h"

namespace larp::console_insn {

inline constexpr u64 kPage = 0x1000;
inline constexpr u64 kLine = 64;  // what clzero zeroes
inline constexpr usize kWindow = 64;  // bytes decoded at Rip: the loop at its longest
inline constexpr u64 kZeroBudget = u64{1} << 30;

inline constexpr u32 kCF = 1u << 0, kPF = 1u << 2, kAF = 1u << 4, kZF = 1u << 6, kSF = 1u << 7,
                     kOF = 1u << 11;
inline constexpr u32 kArithmetic = kCF | kPF | kAF | kZF | kSF | kOF;

enum class OpKind : u8 {
  Clzero,    // addr32: with an address-size prefix the address is EAX
  ZeroLoop,  // clzero; add rax, 40h; cmp rax, <limit>; jb back
  Rdpru,
  Rdpid,     // into GPR `reg`
  Monitorx,
  Mwaitx,
  Clwb,      // plain: 66 [REX] 0F AE, as the caller's own handling knows it
  Extrq,     // on XMM `dst`
  Insertq,   // XMM `src`'s low bits into `dst`
  Replaced,  // the 2-byte jmp another thread wrote over a clwb
};

// Where extrq/insertq take the field's length and index from.
struct Field {
  bool from_register = false;  // false: the two immediates
  u8 len = 0, index = 0;
  usize reg = 0;
};

struct Op {
  OpKind kind{};
  bool addr32 = false;  // Clzero
  usize limit = 0;      // ZeroLoop: the limit register's number
  usize reg = 0;        // Rdpid
  bool plain = false;   // Clwb
  usize dst = 0, src = 0;
  Field field{};
};

struct Decoded {
  bool has_op = false;
  Op op{};
  u64 next = 0;        // after the instruction, or after the loop's jb
  bool short_ = false; // the bytes ended before the answer was certain
};

[[nodiscard]] Decoded classify(std::span<const u8> bytes, u64 ip) noexcept;

// The log name of an op, and the bit that says it was logged once.
[[nodiscard]] std::pair<const char*, u32> kind(OpKind k) noexcept;

[[nodiscard]] constexpr u64 field_mask(u8 len) noexcept {
  return (len & 63) == 0 ? ~u64{0} : (u64{1} << (len & 63)) - 1;
}
[[nodiscard]] constexpr u64 extrq(u64 value, u8 len, u8 index) noexcept {
  return (value >> (index & 63)) & field_mask(len);
}
[[nodiscard]] constexpr u64 insertq(u64 dst, u64 src, u8 len, u8 index) noexcept {
  const u64 mask = field_mask(len);
  const u8 at = index & 63;
  return (dst & ~(mask << at)) | ((src & mask) << at);
}
// Length and index as a register holds them: bits 5:0 and 13:8.
[[nodiscard]] constexpr std::pair<u8, u8> field_of(u64 control) noexcept {
  return {static_cast<u8>(control & 63), static_cast<u8>((control >> 8) & 63)};
}
[[nodiscard]] u32 cmp_flags(u64 a, u64 b) noexcept;

// The zeroing loop's next iterations from `rax`, at most `max` (>= 1).
struct Run {
  u64 iterations;
  u64 rax;
  u32 flags;
  bool more;
};
[[nodiscard]] Run zero_loop_run(u64 rax, u64 limit, u64 max) noexcept;

// Rust's {:?} of the op (for refdiff and logs).
[[nodiscard]] std::string debug(const Op& op);

// Diagnostics: exceptions handled, memory queries, bytes zeroed by loops,
// and the kind() bits of the ops emulated at least once.
struct Stats {
  u64 emulated, queries, zeroed;
  u32 logged_kinds;
};
[[nodiscard]] Stats stats() noexcept;
// From 2^16 emulations on, every power of two is worth a log line.
[[nodiscard]] bool report_due(u64 count) noexcept;

}  // namespace larp::console_insn

#if defined(_WIN32)
struct _CONTEXT;
namespace larp::console_insn {
// Configures in-place patching of monitorx/mwaitx on hosts whose CPUID lacks
// MONITORX/MWAITX (Intel), unless LARP_PATCH_WAITS=0.
void configure() noexcept;
// For the vectored handler, on the faulting thread with its context: does
// the work of the instruction at Rip if it is one of these. -1
// (EXCEPTION_CONTINUE_EXECUTION) with `ctx` advanced, or 0 with `ctx`
// unchanged (memory that may not be written, or not ours).
[[nodiscard]] int emulate(_CONTEXT* ctx) noexcept;
[[nodiscard]] u64 wait_sites_patched() noexcept;
[[nodiscard]] u64 wait_sites_refused() noexcept;

namespace detail {
void set_patch_waits_for_test(bool on, bool allow_any_code) noexcept;
}  // namespace detail

}  // namespace larp::console_insn
#endif
