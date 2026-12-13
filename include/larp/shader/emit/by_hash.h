// Rules for single programs, keyed by hash (port of larp-shader
// emit/by_hash.rs and its data files emit/by_hash/*.rs): what the general
// forms cannot give a program, and what in its console code justifies the
// exception. The title is never updated, so a program's code never changes
// and a rule here is for good.
//
// Three kinds of rule, each with the key available where it is consulted:
//
// - Replaced code (codes()): a stretch of the program's GFX10 code is swapped
//   for other GFX10 code before the program is decoded, according to the
//   wave width and adapter vendor (replace_code, consulted from
//   NativeProgram::patched_code). The key is the length and FNV-1a of the
//   code, the only bytes that path holds.
// - Lowering rules (Rules): what the lowering does differently for the
//   program (rules). The key is the first 8 bytes of the BLAKE3 hash of the
//   container's DXIL part.
// - Rules by the program's own hash (Rule, Lowering, idle_lds_reads,
//   stripped_gone): a form chosen for the program, or a lowering detail. The
//   key is the hash a program is known by (hash): the first 16 hex digits of
//   the BLAKE3 of its container.
//
// The tables are src/shader/emit/by_hash_tables.inc, written by
// tools/shader-rules.py from the Rust's data files with their comments.
#pragma once

#include <array>
#include <cstdlib>
#include <initializer_list>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "larp/core/hash.h"
#include "larp/shader/dxbc.h"
#include "larp/shader/ir.h"
#include "larp/shader/native.h"

namespace larp::shader::emit {

struct TranslationOptions;
struct NoLiveQuads;

// A short list held in place (the Rust's `&'static [T]` in a table entry).
template <class T, usize N>
struct List {
  std::array<T, N> items{};
  usize len = 0;

  constexpr List() = default;
  constexpr List(std::initializer_list<T> from) {
    if (from.size() > N) std::abort();  // (in a table: not a constant, so it does not compile)
    for (const T& x : from) items[len++] = x;
  }
  // Whether it took `x` (not past N).
  constexpr bool push(const T& x) {
    if (len == N) return false;
    items[len++] = x;
    return true;
  }
  [[nodiscard]] constexpr std::span<const T> span() const noexcept { return {items.data(), len}; }
  [[nodiscard]] constexpr const T* begin() const noexcept { return items.data(); }
  [[nodiscard]] constexpr const T* end() const noexcept { return items.data() + len; }
  [[nodiscard]] constexpr usize size() const noexcept { return len; }
  [[nodiscard]] constexpr bool empty() const noexcept { return len == 0; }
  [[nodiscard]] constexpr const T& operator[](usize i) const noexcept { return items[i]; }
  friend constexpr bool operator==(const List& a, const List& b) {
    if (a.len != b.len) return false;
    for (usize i = 0; i < a.len; ++i)
      if (!(a.items[i] == b.items[i])) return false;
    return true;
  }
};

namespace by_hash {

// A stretch of one program's code replaced by other code.
struct Code {
  // The key: the length in bytes and the FNV-1a (64-bit) of the program's
  // GFX10 code as stored, which is what is replaced.
  usize len = 0;
  u64 fnv = 0;
  // The bytes replaced, from..to: `words`, then s_nop up to `to`.
  usize from = 0;
  usize to = 0;
  // Wave-width policy. The vendor restriction is independent of it.
  bool every_host = false;
  bool amd_only = false;
  std::span<const u32> words;

  [[nodiscard]] constexpr bool enabled_on(bool wave32, bool amd) const noexcept {
    return (every_host || wave32) && (!amd_only || amd);
  }
};

// The table.
[[nodiscard]] std::span<const Code> codes() noexcept;

// `code` (a program's GFX10 code as stored) with what the table replaces in
// that program on this host. False where the Rust panics: a rule's stretch
// reaches past the code (never for a program a rule was written for).
bool replace_code(std::span<u8> code);

// The FNV-1a (64-bit) of a program's code as stored: with the code's length,
// the key of a Code rule.
[[nodiscard]] constexpr u64 code_key(std::span<const u8> bytes) noexcept {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const u8 b : bytes) h = (h ^ b) * 0x0000'0100'0000'01b3ull;
  return h;
}

// Registers no lane carries to a read over one edge into a join: the join's
// and the predecessor's block, each by the offset of its first instruction.
struct Unread {
  usize join = 0;
  usize from = 0;
  List<ir::Reg, 4> regs;
  friend constexpr bool operator==(const Unread&, const Unread&) = default;
};

// What is overridden for one program. The default overrides nothing.
struct Rules {
  // ds_swizzle_b32 gives 0 for a source lane outside EXEC, as the ISA has it.
  bool swizzle_exec = false;
  // Registers whose values coming into a join over one of its edges the
  // console never reads: the lowering takes those edges for dead.
  List<Unread, 2> unread;
  friend constexpr bool operator==(const Rules&, const Rules&) = default;
};

// A row of the lowering rules: (code hash, the saved container and the
// program's name, what is overridden).
struct Row {
  u64 key = 0;
  std::string_view name;
  Rules rules;
};
[[nodiscard]] std::span<const Row> table() noexcept;

// The key of the program in `c` (see the top). None without a DXIL part.
[[nodiscard]] std::optional<u64> key(const Container& c);
// The rules of the program in `c`.
[[nodiscard]] Rules rules(const Container& c);
// The rules of the program with this key.
[[nodiscard]] Rules rules_of(std::optional<u64> key);

// Makes `rules` the current ones on this thread until the result goes: the
// lowering reads them (current) for every form of the program it tries.
class Entered {
 public:
  explicit Entered(Rules rules) noexcept;
  ~Entered();
  Entered(const Entered&) = delete;
  Entered& operator=(const Entered&) = delete;

 private:
  Rules before_;
};
// The rules of the program being emitted on this thread; none outside Entered.
[[nodiscard]] Rules current() noexcept;

// Makes `hash` the current program's on this thread until the result goes.
class EnteredHash {
 public:
  explicit EnteredHash(u64 hash) noexcept;
  ~EnteredHash();
  EnteredHash(const EnteredHash&) = delete;
  EnteredHash& operator=(const EnteredHash&) = delete;

 private:
  u64 before_;
};
// The hash of the program being emitted on this thread; 0 outside EnteredHash.
[[nodiscard]] u64 current_hash() noexcept;

// What is done differently for a program (see the Rust for each form).
enum class Rule : u8 {
  // A console wave64 compute program whose thread group is one console wave,
  // on a host of 32-lane waves: the program as it is, with the per-lane
  // branches around its cross-lane code taken by the whole console wave and
  // the two host waves exchanging through group memory.
  WaveWide,
  // Before any other form for such a host: the program as the console runs
  // it with every thread carrying two console lanes.
  LanePairs,
  // Before any approximate form: the program as the console runs it, tried
  // after the exact forms, with the lowering's rules for console branches.
  ConsoleBranches,
  // WaveWide, with first-lane reads of values made of scalars alone given as
  // what each thread's scalars make, with no exchange.
  WaveWideMade,
  // Each host wave as a wave of its own, where the only wave-wide values are
  // the allocation idiom's.
  LocalWaves,
};
struct Whole {
  u64 hash = 0;
  Rule rule{};
};
[[nodiscard]] std::span<const Whole> whole() noexcept;

// Whether the program in `c` keeps its LDS reads inside the group's memory
// in the lanes outside EXEC (lower::with_idle_lds_reads).
[[nodiscard]] bool idle_lds_reads(const Container& c);
[[nodiscard]] bool idle_lds_reads_of(u64 hash) noexcept;

// The lowering details switched on for one program. The default switches
// nothing on. (The lists and what each asks of the lowering: the Rust.)
struct Lowering {
  bool alike = false;
  bool halves = false;
  bool batch = false;
  bool counted = false;
  bool chosen_samplers = false;
  // The dwords of LDS the program's own arrays take.
  std::optional<u32> own_barriers;
  bool ordered_views = false;
  bool exchanged_adds = false;
  bool rounded_points = false;
  // A table view that holds a scalar unsigned UAV: the user-data index and
  // the table's dword.
  std::optional<std::pair<u8, u32>> uint_buffer;
  friend constexpr bool operator==(const Lowering&, const Lowering&) = default;
};
struct OwnBarriers {
  u64 hash = 0;
  u32 dwords = 0;
};
// The lowering details of the program in `c`.
[[nodiscard]] Lowering lowering(const Container& c);
[[nodiscard]] Lowering lowering_of(u64 hash) noexcept;

// Makes `l` the current details on this thread until the result goes.
class EnteredLowering {
 public:
  explicit EnteredLowering(Lowering l) noexcept;
  ~EnteredLowering();
  EnteredLowering(const EnteredLowering&) = delete;
  EnteredLowering& operator=(const EnteredLowering&) = delete;

 private:
  Lowering before_;
};
// The lowering details of the program being emitted on this thread; none
// outside EnteredLowering.
[[nodiscard]] Lowering current_lowering() noexcept;

// The lists by hash, each under its data file's name: idle_lds_reads, alike,
// half_wave_lds, batched_lane_reads, counted_views, chosen_samplers,
// ordered_views, exchanged_adds, stripped_gone.
struct NamedList {
  std::string_view name;
  std::span<const u64> hashes;
};
[[nodiscard]] std::span<const NamedList> lists() noexcept;
[[nodiscard]] std::span<const OwnBarriers> own_barriers() noexcept;

// Programs whose stripped forms keep each s_cbranch_execz they leave out as a
// mark (ir::gone_on).
[[nodiscard]] std::span<const u64> stripped_gone_list() noexcept;
// Whether the program in `c` is one of them.
[[nodiscard]] bool stripped_gone(const Container& c);
[[nodiscard]] bool stripped_gone_of(u64 hash) noexcept;

// The hash `c` is known by, as a number (its 16 hex digits).
[[nodiscard]] u64 hash(const Container& c);

// The rule for the program in `c`, if it has one.
[[nodiscard]] std::optional<Rule> rule(const Container& c);
[[nodiscard]] std::optional<Rule> rule_of(u64 hash) noexcept;
[[nodiscard]] std::optional<Rule> rule_for_host(u64 hash, bool nvidia) noexcept;

// rules_for of a program no table names.
inline constexpr std::array<u8, 32> kNoRules{};

// The rules by hash and the optional subsystems that apply to the program in
// `container`, as one digest: the values of the rules (tags 1-7: what each
// lookup above gives for it and the sites entry, sites::feed, each in a
// canonical encoding behind a tag of its own, so that a comment or the order
// of a table's entries changes nothing) and, for each optional subsystem the
// program uses, the BLAKE3 of the RUST source text of that subsystem (tags
// 11-17, Neo patches upstream/0107 and 0108; ScopedDigests): the sites
// (rayquery.rs and sites/plan.rs), the ALIKE list (alike.rs), a wave64
// compute program of more than 32 threads on a 32-lane host (own_bits.rs), a
// LanePairs program on such a host (bitcode/pairs.rs), and by the program's
// code (gfx10::scan_features; all three when there is no program): BVH
// instructions (intersect.rs), v_perm_b32/v_movrel* (lower/perm.rs), a
// backward branch or a site (counted.rs). kNoRules when none applies. The
// shader cache keys each translation on it; the Rust's texts, not this
// port's, so a C++ and a Rust build key a translation alike.
[[nodiscard]] std::array<u8, 32> rules_for(std::span<const u8> container);

// The encoding rules_for digests: every number as 8 bytes little-endian, a
// list with its length first, a choice by a number of its own.
class Feed {
 public:
  void u64_(u64 v) noexcept;
  void usize_(usize v) noexcept { u64_(v); }
  void u32_(u32 v) noexcept { u64_(v); }
  void u8_(u8 v) noexcept { u64_(v); }
  void bool_(bool v) noexcept { u64_(v ? 1 : 0); }
  void reg(ir::Reg r) noexcept;
  template <class T, class F>
  void list(std::span<const T> items, F&& each) {
    usize_(items.size());
    for (const T& item : items) each(*this, item);
  }
  // A byte string, its length first.
  void bytes(std::span<const u8> v) noexcept {
    usize_(v.size());
    hasher_.update(v);
  }
  [[nodiscard]] std::array<u8, 32> finish() const noexcept { return hasher_.finish256(); }

 private:
  Blake3 hasher_;
};

// The BLAKE3 of each scoped Rust source text (larp-shader lib.rs SCOPED_*),
// in this order (by_hash.rs rules_digest_with_scoped's). Made at build time
// from the patched release's files (third_party/larp-scoped,
// tools/scoped_digests.cpp).
enum Scoped : u8 {
  kScopedRayquery, kScopedSitesPlan, kScopedAlike, kScopedOwnBits, kScopedPairs, kScopedIntersect, kScopedPerm,
  kScopedCounted, kScopedCount
};
using ScopedDigests = std::array<std::array<u8, 32>, kScopedCount>;
[[nodiscard]] const ScopedDigests& scoped_digests() noexcept;

// Whether own_bits.rs applies to `program` (tag 13): a wave64 compute program
// of more than 32 threads on a host of 32-lane waves.
[[nodiscard]] bool tag13_gate(const NativeProgram& program, bool host_wave32) noexcept;

namespace detail {
// rules_for with its keys given: the program translate builds from (if the
// container has one), the DXIL part's key and the container's hash; on this
// host (host_uses_wave32), with scoped_digests().
[[nodiscard]] std::array<u8, 32> rules_for_keyed(const NativeProgram* program, std::optional<u64> key, u64 hash);
// rules_for_keyed with the host and the scoped digests given (by_hash.rs
// rules_digest_with_scoped); `tags`, when given, gets each tag in the order
// written (7 for the sites entry, before its 11).
[[nodiscard]] std::array<u8, 32> rules_digest(const NativeProgram* program, std::optional<u64> key, u64 hash,
                                              bool host_wave32, const ScopedDigests& scoped,
                                              std::vector<u64>* tags = nullptr,
                                              const TranslationOptions* options = nullptr,
                                              const NoLiveQuads* quads = nullptr);
}  // namespace detail

}  // namespace by_hash
}  // namespace larp::shader::emit
