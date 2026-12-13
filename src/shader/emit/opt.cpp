// Clean-up of a finished module before it is written (port of larp-shader
// emit/bitcode/opt.rs): the lowering emits one instruction after another as
// the console code names them, and nothing stands between it and the
// driver's compiler. Every pass here is exact: the module computes the same
// values and has the same effects for every input.
//
// - opt::kDead: instructions without an effect whose result nothing reads
//   are left out (the lowering computes every dword of every register a
//   console instruction writes; a guarded write reads the register's old
//   value whether anything reads the new one or not).
// - opt::kFold: integer arithmetic on constants is done here, and identities
//   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//   and back, a join of one value) give their operand. Float arithmetic is
//   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
// - opt::kReuse: an instruction without an effect whose operands are those
//   of an earlier one that every path to it has run gives that one's
//   result (a descriptor handle made again in each block, an index clamped
//   again, a register read as a float again).
// - opt::kFacts: in the blocks only one side of a branch leads to, the
//   branch's condition is that side's constant, and so is what the
//   condition was made of (both terms of an `and` that held, the opposite
//   comparison). The lowering branches on a lane's condition and then
//   guards each instruction behind the branch with the same condition.
// - opt::kLoads: within a block, a read of the same place as an earlier read
//   gives that one's result while no store, atomic, barrier or other call
//   with an effect stands between them (another thread's unsynchronised
//   store may fall between any two reads or before both: the title's code
//   cannot tell which).
// - opt::kFixed: a read of a buffer the program cannot change gives the
//   result of the same read in a block above it (one every path to it has
//   run), as a value without an effect does: in a program that stores to
//   no buffer, every buffer read; in any program, the reads of the host's
//   own tables (the lists of view slots, the views' shifts and strides).
//   The handles and bounds made from a slot so read are then one value
//   for kReuse. A read whose first place is inside a branch or a loop
//   stays there. Not by the view's kind alone: a program can hold a
//   writable view of memory its read-only views lie in (one of the whole
//   graphics heap, where its constants are).
//
// Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
// the translation and so of the shader cache's key.
//
// The Rust's hash containers here (the instruction sets keyed by FxHasher,
// the comparisons' and joins' maps) are only looked up, never walked: an
// instruction set holds at most one instruction of a key, so which hash it
// is filed under does not reach the module. The sets keep the Rust's open
// addressing with another hash; the maps are ordered ones.
//
// Where the Rust panics (an index out of range) `optimise` fails the module
// and leaves it as far as the passes came.
#include "larp/shader/emit/amd_compat.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/mesh_link.h"
#include "larp/shader/rule_trace.h"
#if __has_include("larp/shader/emit/shader.h")
#include "larp/shader/emit/shader.h"
#define LARP_OPT_HAS_SHADER_H 1
#endif

namespace larp::shader::emit::bitcode {

static_assert(opt::kDead == kOptDead && opt::kFold == kOptFold && opt::kReuse == kOptReuse &&
              opt::kFacts == kOptFacts && opt::kLoads == kOptLoads && opt::kFixed == kOptFixed &&
              opt::kFirst == kOptFirst && opt::kAll == kOptAll);

namespace opt {
// Pass bit past kAll (127) enabling the Order-Theory RelMask (F4 x S3 x U3)
// product lattice and IntRange/FloatRange value-range narrowing in kFacts.
inline constexpr u32 kRelMask = 128;

void set_extra_passes_for_test(u32 extra) noexcept;
[[nodiscard]] u64 take_facts_cmp_folds_for_test() noexcept;

namespace {
thread_local u32 g_extra_passes_for_test = 0;
thread_local u64 g_facts_cmp_folds_for_test = 0;

[[nodiscard]] u32 env_relmask_pass() noexcept {
  static const u32 bit = []() noexcept -> u32 {
    const char* raw = std::getenv("LARP_SHADER_RELMASK");  // NOLINT(concurrency-mt-unsafe)
    if (raw == nullptr) return 0;
    std::string_view s(raw);
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
      s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
      s.remove_suffix(1);
    }
    return s == "1" ? kRelMask : 0;
  }();
  return bit;
}
}  // namespace

void set_extra_passes_for_test(u32 extra) noexcept { g_extra_passes_for_test = extra; }

u64 take_facts_cmp_folds_for_test() noexcept {
  const u64 n = g_facts_cmp_folds_for_test;
  g_facts_cmp_folds_for_test = 0;
  return n;
}
}  // namespace opt

namespace {
using opt::kDead;
using opt::kFacts;
using opt::kFixed;
using opt::kFold;
using opt::kLoads;
using opt::kRelMask;
using opt::kReuse;
using opt::Usage;

// emit/shader.rs's ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES and SLOT_TABLES
// (the register space and the slots of the host's own tables).
constexpr u32 kRootCbvSpace = 1;
constexpr u8 kSlotShifts = 253;
constexpr u8 kSlotStrides = 255;
constexpr u8 kSlotTables = 252;
#ifdef LARP_OPT_HAS_SHADER_H
static_assert(kRootCbvSpace == shader::kRootCbvSpace && kSlotShifts == shader::kSlotShifts &&
              kSlotStrides == shader::kSlotStrides && kSlotTables == shader::kSlotTables);
#endif

// Thrown where the Rust panics.
struct OptPanic {};

template <class C>
decltype(auto) at(C& c, usize i) {
  if (i >= c.size()) throw OptPanic{};
  return c[i];
}

constexpr u32 kEmptySlot = 0xFFFF'FFFF;
constexpr usize kNoBlock = std::numeric_limits<usize>::max();

// Result of looking up (and inserting on miss) an instruction in InstSet.
struct Lookup {
  enum Kind : u8 {
    // Identical earlier instruction already present in the set (`first`).
    Hit,
    // Newly inserted with this hash (pass `(hash, inst)` to InstSet::remove).
    Inserted,
    // Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
  };
  Kind kind = Unkeyable;
  V first{};
  u64 hash = 0;
};

struct Hasher {
  u64 h = 0;
  void add(u64 x) noexcept { h = (std::rotl(h, 5) ^ x) * 0x517c'c1b7'2722'0a95ull; }
  void add(V v) noexcept {
    add(static_cast<u64>(v.kind));
    add(u64{v.index});
  }
};

constexpr bool commutative(u32 code) noexcept {
  const auto op = static_cast<Bin>(code);
  return op == Bin::Add || op == Bin::Mul || op == Bin::And || op == Bin::Or || op == Bin::Xor;
}

std::optional<u64> inst_key_hash(const std::vector<Inst>& insts, const std::vector<TypeDef>& types, u32 i) {
  const Inst& inst = at(insts, i);
  const Op& op = inst.op;
  Hasher h;
  switch (op.kind) {
    case Op::Bin: {
      // Integer sums, products and bit operations whichever way round;
      // float ones as written (which NaN an operation of two NaNs gives is
      // the hardware's choice by operand).
      const bool commutes = commutative(op.code) && at(types, inst.ty.id).kind == TypeDef::Int;
      const bool swap = commutes && op.b < op.a;
      h.add(0);
      h.add(u64{op.code & 0xFF});
      h.add(swap ? op.b : op.a);
      h.add(swap ? op.a : op.b);
      break;
    }
    case Op::Cast:
      h.add(1);
      h.add(u64{op.code & 0xFF});
      h.add(u64{inst.ty.id});
      h.add(op.a);
      break;
    case Op::Cmp:
      h.add(2);
      h.add(u64{op.code});
      h.add(op.a);
      h.add(op.b);
      break;
    case Op::Select:
      h.add(3);
      h.add(op.a);
      h.add(op.b);
      h.add(op.c);
      break;
    case Op::Extract:
      h.add(4);
      h.add(op.a);
      h.add(u64{op.code});
      break;
    case Op::Call:
      h.add(5);
      h.add(u64{op.code});
      h.add(static_cast<u64>(op.args.size()));
      for (const V a : op.args) h.add(a);
      break;
    case Op::Gep:
      h.add(6);
      h.add(u64{op.ty.id});
      h.add(op.a);
      h.add(static_cast<u64>(op.args.size()));
      for (const V x : op.args) h.add(x);
      break;
    case Op::Load:
      h.add(7);
      h.add(op.a);
      break;
    default:
      return std::nullopt;
  }
  return h.h;
}

bool inst_key_eq(const std::vector<Inst>& insts, const std::vector<TypeDef>& types, u32 a_idx, u32 b_idx) {
  const Inst& ia = at(insts, a_idx);
  const Inst& ib = at(insts, b_idx);
  const Op& x = ia.op;
  const Op& y = ib.op;
  if (x.kind != y.kind) return false;
  switch (x.kind) {
    case Op::Bin: {
      if (x.code != y.code) return false;
      const bool c1 = commutative(x.code) && at(types, ia.ty.id).kind == TypeDef::Int;
      const bool c2 = commutative(y.code) && at(types, ib.ty.id).kind == TypeDef::Int;
      const bool s1 = c1 && x.b < x.a;
      const bool s2 = c2 && y.b < y.a;
      const V x1 = s1 ? x.b : x.a, y1 = s1 ? x.a : x.b;
      const V x2 = s2 ? y.b : y.a, y2 = s2 ? y.a : y.b;
      return x1 == x2 && y1 == y2;
    }
    case Op::Cast:
      return x.code == y.code && ia.ty == ib.ty && x.a == y.a;
    case Op::Cmp:
      return x.code == y.code && x.a == y.a && x.b == y.b;
    case Op::Select:
      return x.a == y.a && x.b == y.b && x.c == y.c;
    case Op::Extract:
      return x.a == y.a && x.code == y.code;
    case Op::Call:
      return x.code == y.code && x.args == y.args;
    case Op::Gep:
      return x.ty == y.ty && x.a == y.a && x.args == y.args;
    case Op::Load:
      return x.a == y.a;
    default:
      return false;
  }
}

// Open-addressed hash set of instruction indices keyed by structural
// value-numbering equality over `insts` and `types`, with backward-shift
// deletion.
struct InstSet {
  std::vector<std::pair<u64, u32>> slots;
  usize len = 0;

  void grow() {
    const usize new_cap = std::max<usize>(slots.size() * 2, 16);
    const usize wrap = new_cap - 1;
    std::vector<std::pair<u64, u32>> grown(new_cap, {0, kEmptySlot});
    for (const auto& [h, cur] : slots) {
      if (cur == kEmptySlot) continue;
      usize idx = static_cast<usize>(h) & wrap;
      while (grown[idx].second != kEmptySlot) idx = (idx + 1) & wrap;
      grown[idx] = {h, cur};
    }
    slots = std::move(grown);
  }

  Lookup get_or_insert(const std::vector<Inst>& insts, const std::vector<TypeDef>& types, u32 i) {
    const std::optional<u64> hashed = inst_key_hash(insts, types, i);
    if (!hashed) return {Lookup::Unkeyable, {}, 0};
    const u64 hash = *hashed;
    if (!slots.empty()) {
      const usize wrap = slots.size() - 1;
      usize idx = static_cast<usize>(hash) & wrap;
      for (;;) {
        const auto [h, cur] = slots[idx];
        if (cur == kEmptySlot) {
          if ((len + 1) * 10 < slots.size() * 7) {
            slots[idx] = {hash, i};
            len += 1;
            return {Lookup::Inserted, {}, hash};
          }
          break;
        }
        if (h == hash && inst_key_eq(insts, types, cur, i)) return {Lookup::Hit, V::inst(cur), hash};
        idx = (idx + 1) & wrap;
      }
    }
    grow();
    const usize wrap = slots.size() - 1;
    usize idx = static_cast<usize>(hash) & wrap;
    while (slots[idx].second != kEmptySlot) idx = (idx + 1) & wrap;
    slots[idx] = {hash, i};
    len += 1;
    return {Lookup::Inserted, {}, hash};
  }

  void remove(u64 hash, u32 i) {
    if (slots.empty()) return;
    const usize wrap = slots.size() - 1;
    usize idx = static_cast<usize>(hash) & wrap;
    for (;;) {
      const u32 cur = slots[idx].second;
      if (cur == kEmptySlot) return;
      if (cur == i) break;
      idx = (idx + 1) & wrap;
    }
    usize hole = idx;
    usize next = (hole + 1) & wrap;
    for (;;) {
      const auto [h, cur] = slots[next];
      if (cur == kEmptySlot) break;
      const usize ideal = static_cast<usize>(h) & wrap;
      const usize dist_hole = (hole - ideal) & wrap;
      const usize dist_next = (next - ideal) & wrap;
      if (dist_hole < dist_next) {
        slots[hole] = {h, cur};
        hole = next;
      }
      next = (next + 1) & wrap;
    }
    slots[hole] = {0, kEmptySlot};
    len -= 1;
  }

  void clear() {
    if (len > 0) {
      std::fill(slots.begin(), slots.end(), std::pair<u64, u32>{0, kEmptySlot});
      len = 0;
    }
  }
};

// Precomputed per-function flags for the kFixed pass so instruction loops
// compare integer ids instead of matching `dx.op.` strings.
struct FixedFuncs {
  std::vector<bool> buf_load;
  std::optional<u32> annotate;
  std::optional<u32> binding;
};

// Precomputed per-function category for `usage`.
enum class UsageCall : u8 { Other, Wave, Heap, Atomic64, TypedLoad };

// The blocks reached from the entry, each after the blocks that dominate
// it, and each block's children in the dominator tree.
struct Tree {
  std::vector<usize> order;
  std::vector<std::vector<usize>> children;
  // Per block: the reached blocks that branch to it, once per edge.
  std::vector<std::vector<usize>> preds;
};

// The comparison that holds exactly when `p` does not (floats 0-15,
// integers 32-41).
constexpr u8 opposite(u8 p) noexcept {
  if (p <= 15) return static_cast<u8>(15 - p);
  switch (p) {
    case pred::kEq:
      return pred::kNe;
    case pred::kNe:
      return pred::kEq;
    case pred::kIugt:
      return pred::kIule;
    case pred::kIule:
      return pred::kIugt;
    case pred::kIuge:
      return pred::kIult;
    case pred::kIult:
      return pred::kIuge;
    case pred::kSgt:
      return pred::kSle;
    case pred::kSle:
      return pred::kSgt;
    case pred::kSge:
      return pred::kSlt;
    default:
      return pred::kSge;
  }
}

constexpr u64 mask(u32 bits) noexcept { return bits >= 64 ? ~u64{0} : (u64{1} << bits) - 1; }

// `x` of `bits` bits as a signed number.
constexpr i64 signed_of(u32 bits, u64 x) noexcept {
  // (the Rust's release build masks the shift amount)
  if (bits < 64 && ((x >> ((bits - 1) & 63)) & 1) != 0) return static_cast<i64>(x | ~mask(bits));
  return static_cast<i64>(x);
}

// 10-bit Order-Theory product lattice RelMask = F4 x S3 x U3:
// - F4 (bits 0..3): exact IEEE-754 float partition {OEQ=1, OGT=2, OLT=4, UNO=8}
//   preserving NaN unordered outcomes and -0.0 == +0.0.
// - S3 (bits 4..6): signed integer partition {SEQ=1<<4, SGT=1<<5, SLT=1<<6}.
// - U3 (bits 7..9): unsigned integer partition {UEQ=1<<7, UGT=1<<8, ULT=1<<9},
//   coupled with S3 by equality/disequality reduced-product normalization.
inline constexpr u16 kFOeq = 1u << 0;
inline constexpr u16 kFOgt = 1u << 1;
inline constexpr u16 kFOlt = 1u << 2;
inline constexpr u16 kFUno = 1u << 3;
inline constexpr u16 kFTop = 0x00Fu;

inline constexpr u16 kSEq = 1u << 4;
inline constexpr u16 kSGt = 1u << 5;
inline constexpr u16 kSLt = 1u << 6;
inline constexpr u16 kSTop = 0x070u;

inline constexpr u16 kUEq = 1u << 7;
inline constexpr u16 kUGt = 1u << 8;
inline constexpr u16 kULt = 1u << 9;
inline constexpr u16 kUTop = 0x380u;

inline constexpr u16 kRelTop = kFTop | kSTop | kUTop;
inline constexpr u16 kRelSelf = (kFOeq | kFUno) | kSEq | kUEq;

constexpr u8 pred_slot(u8 p) noexcept {
  return p <= pred::kTrue ? p : (p >= pred::kEq && p <= pred::kSle ? static_cast<u8>(p - 16u) : 31u);
}

constexpr u16 pred_domain(u8 p) noexcept {
  if (p <= pred::kTrue) return kFTop;
  if (p >= pred::kEq && p <= pred::kIule) return kUTop;
  if (p >= pred::kSgt && p <= pred::kSle) return kSTop;
  return 0u;
}

// Galois reduced-product normalizer coupling S3 and U3 on equality/disequality.
constexpr u16 sync_relmask(u16 rel) noexcept {
  if ((rel & kSEq) == 0 || (rel & kUEq) == 0) rel = static_cast<u16>(rel & ~(kSEq | kUEq));
  if ((rel & (kSGt | kSLt)) == 0 || (rel & (kUGt | kULt)) == 0) {
    rel = static_cast<u16>(rel & ~(kSGt | kSLt | kUGt | kULt));
  }
  return rel;
}

struct RelMaskTables {
  u16 implies[32][2]{};
  u16 flip[1024]{};
};

consteval RelMaskTables make_relmask_tables() {
  RelMaskTables out{};
  for (usize i = 0; i < 32; ++i) {
    out.implies[i][0] = kRelTop;
    out.implies[i][1] = kRelTop;
  }
  for (u8 p = 0; p <= pred::kTrue; ++p) {
    const u16 f_true = static_cast<u16>(p & kFTop);
    const u16 f_false = static_cast<u16>((~f_true) & kFTop);
    out.implies[p][1] = static_cast<u16>(f_true | kSTop | kUTop);
    out.implies[p][0] = static_cast<u16>(f_false | kSTop | kUTop);
  }
  auto set_icmp = [&](u8 p, u16 s_true, u16 u_true) {
    const u8 slot = pred_slot(p);
    const u16 s_false = s_true == kSTop ? kSTop : static_cast<u16>((~s_true) & kSTop);
    const u16 u_false = u_true == kUTop ? kUTop : static_cast<u16>((~u_true) & kUTop);
    out.implies[slot][1] = sync_relmask(static_cast<u16>(kFTop | s_true | u_true));
    out.implies[slot][0] = sync_relmask(static_cast<u16>(kFTop | s_false | u_false));
  };
  set_icmp(pred::kEq, kSEq, kUEq);
  set_icmp(pred::kNe, kSGt | kSLt, kUGt | kULt);
  set_icmp(pred::kIugt, kSTop, kUGt);
  set_icmp(pred::kIuge, kSTop, kUEq | kUGt);
  set_icmp(pred::kIult, kSTop, kULt);
  set_icmp(pred::kIule, kSTop, kUEq | kULt);
  set_icmp(pred::kSgt, kSGt, kUTop);
  set_icmp(pred::kSge, kSEq | kSGt, kUTop);
  set_icmp(pred::kSlt, kSLt, kUTop);
  set_icmp(pred::kSle, kSEq | kSLt, kUTop);

  constexpr u16 kKeep = kFOeq | kFUno | kSEq | kUEq;
  constexpr u16 kGt = kFOgt | kSGt | kUGt;
  constexpr u16 kLt = kFOlt | kSLt | kULt;
  for (u16 rel = 0; rel < 1024; ++rel) {
    out.flip[rel] = static_cast<u16>((rel & kKeep) | ((rel & kGt) << 1) | ((rel & kLt) >> 1));
  }
  return out;
}

inline constexpr RelMaskTables kRelTables = make_relmask_tables();
inline constexpr auto& kPredImplies = kRelTables.implies;
inline constexpr auto& kFlipRelMask = kRelTables.flip;

constexpr std::optional<bool> eval_pred(u16 rel_mask, u8 p) noexcept {
  const u16 dom = pred_domain(p);
  if (dom == 0) return std::nullopt;
  const u16 sub = static_cast<u16>(rel_mask & dom);
  if (sub == 0) return std::nullopt;
  const u16 true_mask = static_cast<u16>(kPredImplies[pred_slot(p)][1] & dom);
  if ((sub & static_cast<u16>(~true_mask)) == 0) return true;
  if ((sub & true_mask) == 0) return false;
  return std::nullopt;
}

struct IntRange {
  u32 bits = 0;
  bool empty = false;
  i64 smin = 0;
  i64 smax = -1;
  u64 umin = 1;
  u64 umax = 0;

  static constexpr IntRange top(u32 w) noexcept {
    if (w == 0 || w > 64) return {};
    const u64 all = mask(w);
    const u64 sign = u64{1} << (w - 1);
    return {w, false, signed_of(w, sign), static_cast<i64>(all >> 1), 0, all};
  }

  friend constexpr bool operator==(const IntRange&, const IntRange&) = default;

  constexpr void sync() noexcept {
    if (empty || bits == 0) return;
    if (smin > smax || umin > umax) {
      empty = true;
      return;
    }
    const u64 all = mask(bits);
    const u64 sign = u64{1} << (bits - 1);
    if (smin >= 0) {
      umin = std::max(umin, static_cast<u64>(smin));
      umax = std::min(umax, static_cast<u64>(smax));
    } else if (smax < 0) {
      umin = std::max(umin, static_cast<u64>(smin) & all);
      umax = std::min(umax, static_cast<u64>(smax) & all);
    }
    if (umin > umax) {
      empty = true;
      return;
    }
    if (umax < sign) {
      smin = std::max(smin, static_cast<i64>(umin));
      smax = std::min(smax, static_cast<i64>(umax));
    } else if (umin >= sign) {
      smin = std::max(smin, signed_of(bits, umin));
      smax = std::min(smax, signed_of(bits, umax));
    }
    if (smin > smax) empty = true;
  }

  constexpr void narrow(u16 rel, u64 raw_c) noexcept {
    if (empty || bits == 0) return;
    const u64 all = mask(bits);
    const u64 uc = raw_c & all;
    const i64 sc = signed_of(bits, uc);
    const i64 s_lo = signed_of(bits, u64{1} << (bits - 1));
    const i64 s_hi = static_cast<i64>(all >> 1);
    const u16 s_rel = static_cast<u16>(rel & kSTop);
    const u16 u_rel = static_cast<u16>(rel & kUTop);
    if (s_rel == 0 || u_rel == 0) {
      empty = true;
      return;
    }
    if (s_rel == kSEq || u_rel == kUEq) {
      if (uc < umin || uc > umax || sc < smin || sc > smax) {
        empty = true;
      } else {
        umin = umax = uc;
        smin = smax = sc;
      }
      return;
    }
    if ((u_rel & kULt) == 0) {
      if ((u_rel & kUEq) == 0) {
        if (uc == all) {
          empty = true;
          return;
        }
        umin = std::max(umin, uc + 1);
      } else {
        umin = std::max(umin, uc);
      }
    }
    if ((u_rel & kUGt) == 0) {
      if ((u_rel & kUEq) == 0) {
        if (uc == 0) {
          empty = true;
          return;
        }
        umax = std::min(umax, uc - 1);
      } else {
        umax = std::min(umax, uc);
      }
    }
    if ((u_rel & kUEq) == 0 && umin <= umax) {
      if (umin == uc) {
        if (umin == umax) {
          empty = true;
          return;
        }
        ++umin;
      } else if (umax == uc) {
        --umax;
      }
    }
    if ((s_rel & kSLt) == 0) {
      if ((s_rel & kSEq) == 0) {
        if (sc == s_hi) {
          empty = true;
          return;
        }
        smin = std::max(smin, sc + 1);
      } else {
        smin = std::max(smin, sc);
      }
    }
    if ((s_rel & kSGt) == 0) {
      if ((s_rel & kSEq) == 0) {
        if (sc == s_lo) {
          empty = true;
          return;
        }
        smax = std::min(smax, sc - 1);
      } else {
        smax = std::min(smax, sc);
      }
    }
    if ((s_rel & kSEq) == 0 && smin <= smax) {
      if (smin == sc) {
        if (smin == smax) {
          empty = true;
          return;
        }
        ++smin;
      } else if (smax == sc) {
        --smax;
      }
    }
    sync();
  }

  [[nodiscard]] constexpr u16 rel_with_const(u64 raw_c) const noexcept {
    if (empty || bits == 0) return 0;
    const u64 uc = raw_c & mask(bits);
    const i64 sc = signed_of(bits, uc);
    u16 rel = kFTop;
    if (umin < uc) rel |= kULt;
    if (umin <= uc && uc <= umax) rel |= kUEq;
    if (umax > uc) rel |= kUGt;
    if (smin < sc) rel |= kSLt;
    if (smin <= sc && sc <= smax) rel |= kSEq;
    if (smax > sc) rel |= kSGt;
    return sync_relmask(rel);
  }
};

constexpr u16 rel_between_int_ranges(const IntRange& rx, const IntRange& ry) noexcept {
  if (rx.empty || ry.empty || rx.bits == 0 || rx.bits != ry.bits) return kRelTop;
  u16 rel = kFTop;
  if (rx.umin < ry.umax) rel |= kULt;
  if (rx.umin <= ry.umax && ry.umin <= rx.umax) rel |= kUEq;
  if (rx.umax > ry.umin) rel |= kUGt;
  if (rx.smin < ry.smax) rel |= kSLt;
  if (rx.smin <= ry.smax && ry.smin <= rx.smax) rel |= kSEq;
  if (rx.smax > ry.smin) rel |= kSGt;
  return sync_relmask(rel);
}

// Ordered non-NaN interval + NaN/ordered feasibility flags. Only folds boolean
// FCmp outcomes: a float variable narrowed to [0.0, 0.0] is never replaced by
// +0.0f because it may hold -0.0f.
struct FloatRange {
  bool can_nan = true;
  bool can_ord = true;
  bool lo_strict = false;
  bool hi_strict = false;
  f32 lo = -std::numeric_limits<f32>::infinity();
  f32 hi = std::numeric_limits<f32>::infinity();

  constexpr void narrow_self(u16 rel) noexcept {
    const u16 f = static_cast<u16>(rel & kFTop);
    if ((f & kFUno) == 0) can_nan = false;
    if ((f & kFOeq) == 0) can_ord = false;
  }

  constexpr void narrow(u16 rel, u32 raw_c_bits) noexcept {
    if (!can_nan && !can_ord) return;
    const u16 f = static_cast<u16>(rel & kFTop);
    if (f == 0) {
      can_nan = false;
      can_ord = false;
      return;
    }
    const bool c_is_nan = ((raw_c_bits & 0x7f80'0000u) == 0x7f80'0000u) && ((raw_c_bits & 0x007f'ffffu) != 0);
    if (c_is_nan) {
      if ((f & kFUno) == 0) {
        can_nan = false;
        can_ord = false;
      }
      return;
    }
    const f32 raw_c = std::bit_cast<f32>(raw_c_bits);
    const f32 c = (raw_c == 0.0f) ? 0.0f : raw_c;
    if ((f & kFUno) == 0) can_nan = false;
    const u16 ord = static_cast<u16>(f & (kFOeq | kFOgt | kFOlt));
    if (ord == 0) {
      can_ord = false;
      return;
    }
    if (!can_ord) return;
    if ((ord & kFOlt) == 0) {
      const bool strict = (ord & kFOeq) == 0;
      if (c > lo) {
        lo = c;
        lo_strict = strict;
      } else if (c == lo && strict) {
        lo_strict = true;
      }
    }
    if ((ord & kFOgt) == 0) {
      const bool strict = (ord & kFOeq) == 0;
      if (c < hi) {
        hi = c;
        hi_strict = strict;
      } else if (c == hi && strict) {
        hi_strict = true;
      }
    }
    if (ord == (kFOlt | kFOgt)) {
      if (lo == c) lo_strict = true;
      if (hi == c) hi_strict = true;
    }
    if (lo > hi || (lo == hi && (lo_strict || hi_strict))) can_ord = false;
  }

  [[nodiscard]] constexpr u16 rel_with_const(u32 raw_c_bits) const noexcept {
    if (!can_nan && !can_ord) return 0;
    const bool c_is_nan = ((raw_c_bits & 0x7f80'0000u) == 0x7f80'0000u) && ((raw_c_bits & 0x007f'ffffu) != 0);
    if (c_is_nan) return static_cast<u16>(kFUno | kSTop | kUTop);
    const f32 raw_c = std::bit_cast<f32>(raw_c_bits);
    const f32 c = (raw_c == 0.0f) ? 0.0f : raw_c;
    u16 f = 0;
    if (can_nan) f |= kFUno;
    if (can_ord) {
      if (lo < c) f |= kFOlt;
      if ((c > lo || (c == lo && !lo_strict)) && (c < hi || (c == hi && !hi_strict))) f |= kFOeq;
      if (hi > c) f |= kFOgt;
    }
    return f == 0 ? 0 : static_cast<u16>(f | kSTop | kUTop);
  }
};

constexpr u16 rel_between_float_ranges(const FloatRange& fx, const FloatRange& fy) noexcept {
  if ((!fx.can_nan && !fx.can_ord) || (!fy.can_nan && !fy.can_ord)) return kRelTop;
  u16 f = 0;
  if (fx.can_nan || fy.can_nan) f |= kFUno;
  if (fx.can_ord && fy.can_ord) {
    if (fx.lo < fy.hi) f |= kFOlt;
    const bool disjoint_lo = fx.hi < fy.lo || (fx.hi == fy.lo && (fx.hi_strict || fy.lo_strict));
    const bool disjoint_hi = fy.hi < fx.lo || (fy.hi == fx.lo && (fy.hi_strict || fx.lo_strict));
    if (!disjoint_lo && !disjoint_hi) f |= kFOeq;
    if (fx.hi > fy.lo) f |= kFOgt;
  }
  return f == 0 ? 0 : static_cast<u16>(f | kSTop | kUTop);
}

consteval bool prove_relmask_soundness() {
  constexpr u32 kFloats[16] = {
      0x7fc0'0000u, 0xffc0'0000u, 0x7f80'0001u, 0xff80'0001u, 0xff80'0000u, 0xc120'0000u, 0xbf80'0000u, 0x8080'0000u,
      0x8000'0001u, 0x8000'0000u, 0x0000'0000u, 0x0000'0001u, 0x0080'0000u, 0x3f80'0000u, 0x4120'0000u, 0x7f80'0000u,
  };
  constexpr u8 kInts[10] = {0, 1, 2, 64, 126, 127, 128, 129, 254, 255};

  auto is_nan_bits = [](u32 b) constexpr { return ((b & 0x7f80'0000u) == 0x7f80'0000u) && ((b & 0x007f'ffffu) != 0); };
  auto f4_atom = [&](u32 bx, u32 by) constexpr -> u16 {
    if (is_nan_bits(bx) || is_nan_bits(by)) return kFUno;
    const f32 x = std::bit_cast<f32>(bx);
    const f32 y = std::bit_cast<f32>(by);
    return x == y ? kFOeq : (x > y ? kFOgt : kFOlt);
  };
  auto su_atom = [](u8 ux, u8 uy) constexpr -> u16 {
    const i8 sx = static_cast<i8>(ux);
    const i8 sy = static_cast<i8>(uy);
    return static_cast<u16>((sx == sy ? kSEq : (sx > sy ? kSGt : kSLt)) | (ux == uy ? kUEq : (ux > uy ? kUGt : kULt)));
  };

  for (u16 rel = 0; rel < 1024; ++rel) {
    if (kFlipRelMask[kFlipRelMask[rel]] != rel) return false;
  }

  for (u16 f = 1; f <= kFTop; ++f) {
    const u16 rel = static_cast<u16>(f | kSTop | kUTop);
    for (u8 q = 0; q <= pred::kTrue; ++q) {
      bool all_true = true, all_false = true;
      for (u8 b = 0; b < 4; ++b) {
        const u16 atom = static_cast<u16>(1u << b);
        if ((f & atom) == 0) continue;
        if ((q & atom) != 0)
          all_false = false;
        else
          all_true = false;
      }
      const std::optional<bool> expected =
          all_true ? std::optional<bool>(true) : (all_false ? std::optional<bool>(false) : std::nullopt);
      if (eval_pred(rel, q) != expected) return false;
    }
  }

  auto icmp_holds = [](u8 p, u16 atom) constexpr -> bool {
    switch (p) {
      case pred::kEq:
        return (atom & kUEq) != 0;
      case pred::kNe:
        return (atom & (kUGt | kULt)) != 0;
      case pred::kIugt:
        return (atom & kUGt) != 0;
      case pred::kIuge:
        return (atom & (kUEq | kUGt)) != 0;
      case pred::kIult:
        return (atom & kULt) != 0;
      case pred::kIule:
        return (atom & (kUEq | kULt)) != 0;
      case pred::kSgt:
        return (atom & kSGt) != 0;
      case pred::kSge:
        return (atom & (kSEq | kSGt)) != 0;
      case pred::kSlt:
        return (atom & kSLt) != 0;
      case pred::kSle:
        return (atom & (kSEq | kSLt)) != 0;
      default:
        return false;
    }
  };
  for (u16 su = 1; su < 64; ++su) {
    const u16 rel = static_cast<u16>(kFTop | (su << 4));
    for (u8 q = pred::kEq; q <= pred::kSle; ++q) {
      const u16 dom = pred_domain(q);
      if ((rel & dom) == 0) {
        if (eval_pred(rel, q).has_value()) return false;
        continue;
      }
      bool all_true = true, all_false = true;
      for (u8 b = 4; b < 10; ++b) {
        const u16 atom = static_cast<u16>(1u << b);
        if ((atom & dom) == 0 || (rel & atom) == 0) continue;
        if (icmp_holds(q, atom))
          all_false = false;
        else
          all_true = false;
      }
      const std::optional<bool> expected =
          all_true ? std::optional<bool>(true) : (all_false ? std::optional<bool>(false) : std::nullopt);
      if (eval_pred(rel, q) != expected) return false;
    }
  }

  u16 f_atoms[16][16]{};
  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 16; ++j) f_atoms[i][j] = f4_atom(kFloats[i], kFloats[j]);
  }
  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 16; ++j) {
      const u16 atom = f_atoms[i][j];
      const u16 rev_atom = f_atoms[j][i];
      for (u8 p = 0; p <= pred::kTrue; ++p) {
        const bool actual = (p & atom) != 0;
        for (const bool holds : {false, true}) {
          const u16 imp = kPredImplies[p][holds ? 1 : 0];
          if (((imp & atom) != 0) != (actual == holds)) return false;
        }
        u16 rel = kPredImplies[p][actual ? 1 : 0];
        if (i == j) rel = static_cast<u16>(rel & kRelSelf);
        if ((rel & atom) != atom) return false;
        if (eval_pred(rel, p) != std::optional<bool>(actual)) return false;
        if (eval_pred(rel, opposite(p)) != std::optional<bool>(!actual)) return false;
        if ((kFlipRelMask[rel] & rev_atom) != rev_atom) return false;
      }
      const u16 m_le = kPredImplies[pred::kOle][(pred::kOle & atom) != 0 ? 1 : 0];
      const u16 m_ge = kPredImplies[pred::kOge][(pred::kOge & atom) != 0 ? 1 : 0];
      const u16 m_ord = kPredImplies[pred::kOrd][(pred::kOrd & atom) != 0 ? 1 : 0];
      const u16 meet = sync_relmask(static_cast<u16>(m_le & m_ge & m_ord));
      if ((meet & atom) != atom) return false;
    }
  }

  u16 i_atoms[10][10]{};
  for (int i = 0; i < 10; ++i) {
    for (int j = 0; j < 10; ++j) i_atoms[i][j] = su_atom(kInts[i], kInts[j]);
  }
  for (int i = 0; i < 10; ++i) {
    for (int j = 0; j < 10; ++j) {
      const u16 atom = i_atoms[i][j];
      const u16 rev_atom = i_atoms[j][i];
      for (u8 p = pred::kEq; p <= pred::kSle; ++p) {
        const bool actual = icmp_holds(p, atom);
        for (const bool holds : {false, true}) {
          const u16 imp = kPredImplies[pred_slot(p)][holds ? 1 : 0];
          if (((imp & atom) == atom) != (actual == holds)) return false;
        }
        u16 rel = kPredImplies[pred_slot(p)][actual ? 1 : 0];
        if (i == j) rel = sync_relmask(static_cast<u16>(rel & kRelSelf));
        if ((rel & atom) != atom) return false;
        if (eval_pred(rel, p) != std::optional<bool>(actual)) return false;
        if (eval_pred(rel, opposite(p)) != std::optional<bool>(!actual)) return false;
        if ((kFlipRelMask[rel] & rev_atom) != rev_atom) return false;
      }
      const u16 m_sle = kPredImplies[pred_slot(pred::kSle)][icmp_holds(pred::kSle, atom) ? 1 : 0];
      const u16 m_sge = kPredImplies[pred_slot(pred::kSge)][icmp_holds(pred::kSge, atom) ? 1 : 0];
      const u16 m_ule = kPredImplies[pred_slot(pred::kIule)][icmp_holds(pred::kIule, atom) ? 1 : 0];
      const u16 m_uge = kPredImplies[pred_slot(pred::kIuge)][icmp_holds(pred::kIuge, atom) ? 1 : 0];
      if ((sync_relmask(static_cast<u16>(m_sle & m_sge)) & atom) != atom) return false;
      if ((sync_relmask(static_cast<u16>(m_ule & m_uge)) & atom) != atom) return false;
    }
  }
  return true;
}

consteval bool prove_vrp_soundness() {
  constexpr u32 kFloats[16] = {
      0x7fc0'0000u, 0xffc0'0000u, 0x7f80'0001u, 0xff80'0001u, 0xff80'0000u, 0xc120'0000u, 0xbf80'0000u, 0x8080'0000u,
      0x8000'0001u, 0x8000'0000u, 0x0000'0000u, 0x0000'0001u, 0x0080'0000u, 0x3f80'0000u, 0x4120'0000u, 0x7f80'0000u,
  };
  constexpr u8 kInts[10] = {0, 1, 2, 64, 126, 127, 128, 129, 254, 255};
  auto is_nan_bits = [](u32 b) constexpr { return ((b & 0x7f80'0000u) == 0x7f80'0000u) && ((b & 0x007f'ffffu) != 0); };
  auto f4_atom = [&](u32 bx, u32 by) constexpr -> u16 {
    if (is_nan_bits(bx) || is_nan_bits(by)) return kFUno;
    const f32 x = std::bit_cast<f32>(bx);
    const f32 y = std::bit_cast<f32>(by);
    return x == y ? kFOeq : (x > y ? kFOgt : kFOlt);
  };
  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 16; j += 2) {
      const u16 atom = f4_atom(kFloats[i], kFloats[j]);
      for (const u8 p :
           {pred::kOeq, pred::kOgt, pred::kOge, pred::kOlt, pred::kOle, pred::kOne, pred::kUno, pred::kUle}) {
        FloatRange fr{};
        fr.narrow(kPredImplies[p][(p & atom) != 0 ? 1 : 0], kFloats[j]);
        for (int k = 0; k < 16; k += 2) {
          const u16 a_ik = f4_atom(kFloats[i], kFloats[k]);
          if ((fr.rel_with_const(kFloats[k]) & a_ik) != a_ik) return false;
        }
      }
    }
  }
  auto su_atom = [](u8 ux, u8 uy) constexpr -> u16 {
    const i8 sx = static_cast<i8>(ux);
    const i8 sy = static_cast<i8>(uy);
    return static_cast<u16>((sx == sy ? kSEq : (sx > sy ? kSGt : kSLt)) | (ux == uy ? kUEq : (ux > uy ? kUGt : kULt)));
  };
  for (int i = 0; i < 10; ++i) {
    for (int j = 0; j < 10; ++j) {
      const u16 atom = su_atom(kInts[i], kInts[j]);
      for (u8 p = pred::kEq; p <= pred::kSle; ++p) {
        const bool actual = eval_pred(static_cast<u16>(kFTop | atom), p) == std::optional<bool>(true);
        IntRange ir = IntRange::top(8);
        ir.narrow(kPredImplies[pred_slot(p)][actual ? 1 : 0], kInts[j]);
        for (int k = 0; k < 10; ++k) {
          const u16 a_ik = su_atom(kInts[i], kInts[k]);
          if ((ir.rel_with_const(kInts[k]) & a_ik) != a_ik) return false;
        }
      }
    }
  }
  return true;
}

static_assert(prove_relmask_soundness());
static_assert(prove_vrp_soundness());

// Flat open-addressed table of known (pred, a, b) -> bool outcomes for the
// default opposite-comparison path (zero RB-tree node allocations, reused
// across blocks via backward-shift removal).
struct OppositeEntry {
  u64 hash = 0;
  V a{};
  V b{};
  u8 pred = 0xFF;  // 0xFF = empty
  u8 holds = 0;
};

struct OppositeUndo {
  u64 hash = 0;
  V a{};
  V b{};
  u8 pred = 0;
};

struct OppositeTable {
  std::vector<OppositeEntry> slots;
  usize len = 0;

  [[nodiscard]] bool empty() const noexcept { return len == 0; }

  static u64 hash_of(u8 p, V a, V b) noexcept {
    Hasher h;
    h.add(p);
    h.add(a);
    h.add(b);
    return h.h;
  }

  void grow() {
    const usize new_cap = std::max<usize>(slots.size() * 2, 32);
    const usize wrap = new_cap - 1;
    std::vector<OppositeEntry> grown(new_cap);
    for (const OppositeEntry& cur : slots) {
      if (cur.pred == 0xFF) continue;
      usize idx = static_cast<usize>(cur.hash) & wrap;
      while (grown[idx].pred != 0xFF) idx = (idx + 1) & wrap;
      grown[idx] = cur;
    }
    slots = std::move(grown);
  }

  bool emplace(u8 p, V a, V b, bool holds, std::vector<OppositeUndo>& undo) {
    const u64 hash = hash_of(p, a, b);
    if (!slots.empty()) {
      const usize wrap = slots.size() - 1;
      usize idx = static_cast<usize>(hash) & wrap;
      for (;;) {
        const OppositeEntry& cur = slots[idx];
        if (cur.pred == 0xFF) {
          if ((len + 1) * 10 < slots.size() * 7) {
            slots[idx] = {hash, a, b, p, static_cast<u8>(holds ? 1 : 0)};
            len += 1;
            undo.push_back({hash, a, b, p});
            return true;
          }
          break;
        }
        if (cur.hash == hash && cur.pred == p && cur.a == a && cur.b == b) return false;
        idx = (idx + 1) & wrap;
      }
    }
    grow();
    const usize wrap = slots.size() - 1;
    usize idx = static_cast<usize>(hash) & wrap;
    while (slots[idx].pred != 0xFF) idx = (idx + 1) & wrap;
    slots[idx] = {hash, a, b, p, static_cast<u8>(holds ? 1 : 0)};
    len += 1;
    undo.push_back({hash, a, b, p});
    return true;
  }

  [[nodiscard]] std::optional<bool> find(u8 p, V a, V b) const noexcept {
    if (len == 0) return std::nullopt;
    const u64 hash = hash_of(p, a, b);
    const usize wrap = slots.size() - 1;
    usize idx = static_cast<usize>(hash) & wrap;
    for (;;) {
      const OppositeEntry& cur = slots[idx];
      if (cur.pred == 0xFF) return std::nullopt;
      if (cur.hash == hash && cur.pred == p && cur.a == a && cur.b == b) return cur.holds != 0;
      idx = (idx + 1) & wrap;
    }
  }

  void erase(const OppositeUndo& u) noexcept {
    if (slots.empty()) return;
    const usize wrap = slots.size() - 1;
    usize idx = static_cast<usize>(u.hash) & wrap;
    for (;;) {
      const OppositeEntry& cur = slots[idx];
      if (cur.pred == 0xFF) return;
      if (cur.hash == u.hash && cur.pred == u.pred && cur.a == u.a && cur.b == u.b) break;
      idx = (idx + 1) & wrap;
    }
    usize hole = idx;
    usize next = (hole + 1) & wrap;
    for (;;) {
      const OppositeEntry& cur = slots[next];
      if (cur.pred == 0xFF) break;
      const usize ideal = static_cast<usize>(cur.hash) & wrap;
      const usize dist_hole = (hole - ideal) & wrap;
      const usize dist_next = (next - ideal) & wrap;
      if (dist_hole < dist_next) {
        slots[hole] = cur;
        hole = next;
      }
      next = (next + 1) & wrap;
    }
    slots[hole] = {};
    len -= 1;
  }
};

// Flat canonical (min(a, b), max(a, b)) -> RelMask storage with stable dense
// entry indices so rehashing buckets never invalidates (slot_idx, prev_mask)
// undo records.
struct RelEntry {
  u64 hash = 0;
  V lo{};
  V hi{};
  u16 mask = kRelTop;
};

struct RelTable {
  std::vector<RelEntry> entries;
  std::vector<u32> buckets;

  [[nodiscard]] bool empty() const noexcept { return entries.empty(); }

  static u64 hash_of(V lo, V hi) noexcept {
    Hasher h;
    h.add(lo);
    h.add(hi);
    return h.h;
  }

  void grow() {
    const usize new_cap = std::max<usize>(buckets.size() * 2, 32);
    const usize wrap = new_cap - 1;
    buckets.assign(new_cap, kEmptySlot);
    for (u32 idx = 0; idx < static_cast<u32>(entries.size()); ++idx) {
      usize b = static_cast<usize>(entries[idx].hash) & wrap;
      while (buckets[b] != kEmptySlot) b = (b + 1) & wrap;
      buckets[b] = idx;
    }
  }

  void refine(V lo, V hi, u16 imp, std::vector<std::pair<u32, u16>>& undo) {
    if (imp == kRelTop) return;
    const u64 hash = hash_of(lo, hi);
    if (!buckets.empty()) {
      const usize wrap = buckets.size() - 1;
      usize b = static_cast<usize>(hash) & wrap;
      for (;;) {
        const u32 slot = buckets[b];
        if (slot == kEmptySlot) {
          if ((entries.size() + 1) * 10 < buckets.size() * 7) {
            const u32 fresh = static_cast<u32>(entries.size());
            entries.push_back({hash, lo, hi, imp});
            buckets[b] = fresh;
            undo.emplace_back(fresh, kRelTop);
            return;
          }
          break;
        }
        RelEntry& cur = entries[slot];
        if (cur.hash == hash && cur.lo == lo && cur.hi == hi) {
          const u16 next_mask = sync_relmask(static_cast<u16>(cur.mask & imp));
          if (next_mask != cur.mask) {
            undo.emplace_back(slot, cur.mask);
            cur.mask = next_mask;
          }
          return;
        }
        b = (b + 1) & wrap;
      }
    }
    grow();
    const usize wrap = buckets.size() - 1;
    usize b = static_cast<usize>(hash) & wrap;
    while (buckets[b] != kEmptySlot) b = (b + 1) & wrap;
    const u32 fresh = static_cast<u32>(entries.size());
    entries.push_back({hash, lo, hi, imp});
    buckets[b] = fresh;
    undo.emplace_back(fresh, kRelTop);
  }

  [[nodiscard]] u16 lookup(V a, V b) const noexcept {
    if (entries.empty()) return kRelTop;
    V lo = a, hi = b;
    const bool swapped = hi < lo;
    if (swapped) std::swap(lo, hi);
    const u64 hash = hash_of(lo, hi);
    const usize wrap = buckets.size() - 1;
    usize bucket = static_cast<usize>(hash) & wrap;
    for (;;) {
      const u32 slot = buckets[bucket];
      if (slot == kEmptySlot) return kRelTop;
      const RelEntry& cur = entries[slot];
      if (cur.hash == hash && cur.lo == lo && cur.hi == hi) {
        return swapped ? kFlipRelMask[cur.mask] : cur.mask;
      }
      bucket = (bucket + 1) & wrap;
    }
  }

  void undo_one(u32 slot, u16 prev_mask) noexcept {
    if (prev_mask != kRelTop) {
      entries[slot].mask = prev_mask;
      return;
    }
    const u64 hash = entries[slot].hash;
    const usize wrap = buckets.size() - 1;
    usize idx = static_cast<usize>(hash) & wrap;
    for (;;) {
      const u32 cur = buckets[idx];
      if (cur == kEmptySlot) return;
      if (cur == slot) break;
      idx = (idx + 1) & wrap;
    }
    usize hole = idx;
    usize next = (hole + 1) & wrap;
    for (;;) {
      const u32 cur = buckets[next];
      if (cur == kEmptySlot) break;
      const usize ideal = static_cast<usize>(entries[cur].hash) & wrap;
      const usize dist_hole = (hole - ideal) & wrap;
      const usize dist_next = (next - ideal) & wrap;
      if (dist_hole < dist_next) {
        buckets[hole] = cur;
        hole = next;
      }
      next = (next + 1) & wrap;
    }
    buckets[hole] = kEmptySlot;
    entries.pop_back();
  }
};

struct IntUndo {
  u32 inst_idx = 0;
  bool inserted = false;
  IntRange prev{};
};

struct FloatUndo {
  u32 inst_idx = 0;
  bool inserted = false;
  FloatRange prev{};
};

// What holds in the block being walked: values that are a known bit there
// (by instruction: 0 unknown, 1 false, 2 true), and comparisons/value ranges
// with known outcomes, backed by pre-allocated flat reversible undo stacks.
struct Facts {
  bool use_relmask = false;
  std::vector<u8> bits;
  std::vector<u32> bits_undo;
  OppositeTable compares;
  std::vector<OppositeUndo> compares_undo;
  RelTable rel;
  std::vector<std::pair<u32, u16>> rel_undo;
  std::vector<u32> int_slots;
  std::vector<IntRange> int_ranges;
  std::vector<IntUndo> int_undo;
  std::vector<u32> float_slots;
  std::vector<FloatRange> float_ranges;
  std::vector<FloatUndo> float_undo;

  void narrow_int(u32 inst_idx, u32 width, u16 imp, u64 c_val, usize total_insts) {
    if (int_slots.size() < total_insts) int_slots.assign(total_insts, kEmptySlot);
    u32 slot = int_slots[inst_idx];
    if (slot == kEmptySlot) {
      IntRange fresh = IntRange::top(width);
      const IntRange top_copy = fresh;
      fresh.narrow(imp, c_val);
      if (fresh == top_copy) return;
      slot = static_cast<u32>(int_ranges.size());
      int_slots[inst_idx] = slot;
      int_ranges.push_back(fresh);
      int_undo.push_back({inst_idx, true, {}});
      return;
    }
    const IntRange before = int_ranges[slot];
    IntRange after = before;
    after.narrow(imp, c_val);
    if (!(after == before)) {
      int_undo.push_back({inst_idx, false, before});
      int_ranges[slot] = after;
    }
  }

  void undo_int_to(usize mark) noexcept {
    for (usize n = int_undo.size(); n-- > mark;) {
      const IntUndo& u = int_undo[n];
      if (u.inserted) {
        int_slots[u.inst_idx] = kEmptySlot;
        int_ranges.pop_back();
      } else {
        int_ranges[int_slots[u.inst_idx]] = u.prev;
      }
    }
    int_undo.resize(mark);
  }

  [[nodiscard]] const IntRange* find_int_range(V v) const noexcept {
    if (v.kind != V::Inst || v.index >= int_slots.size()) return nullptr;
    const u32 slot = int_slots[v.index];
    return slot == kEmptySlot ? nullptr : &int_ranges[slot];
  }

  static bool same_float_range(const FloatRange& a, const FloatRange& b) noexcept {
    return a.can_nan == b.can_nan && a.can_ord == b.can_ord && a.lo_strict == b.lo_strict &&
           a.hi_strict == b.hi_strict && std::bit_cast<u32>(a.lo) == std::bit_cast<u32>(b.lo) &&
           std::bit_cast<u32>(a.hi) == std::bit_cast<u32>(b.hi);
  }

  void apply_float(u32 inst_idx, const FloatRange& after, usize total_insts) {
    if (float_slots.size() < total_insts) float_slots.assign(total_insts, kEmptySlot);
    u32 slot = float_slots[inst_idx];
    if (slot == kEmptySlot) {
      if (same_float_range(after, FloatRange{})) return;
      slot = static_cast<u32>(float_ranges.size());
      float_slots[inst_idx] = slot;
      float_ranges.push_back(after);
      float_undo.push_back({inst_idx, true, {}});
      return;
    }
    const FloatRange before = float_ranges[slot];
    if (!same_float_range(after, before)) {
      float_undo.push_back({inst_idx, false, before});
      float_ranges[slot] = after;
    }
  }

  void narrow_float(u32 inst_idx, u16 imp, u32 raw_c_bits, usize total_insts) {
    FloatRange cur{};
    if (inst_idx < float_slots.size() && float_slots[inst_idx] != kEmptySlot) {
      cur = float_ranges[float_slots[inst_idx]];
    }
    cur.narrow(imp, raw_c_bits);
    apply_float(inst_idx, cur, total_insts);
  }

  void narrow_float_self(u32 inst_idx, u16 imp, usize total_insts) {
    FloatRange cur{};
    if (inst_idx < float_slots.size() && float_slots[inst_idx] != kEmptySlot) {
      cur = float_ranges[float_slots[inst_idx]];
    }
    cur.narrow_self(imp);
    apply_float(inst_idx, cur, total_insts);
  }

  void undo_float_to(usize mark) noexcept {
    for (usize n = float_undo.size(); n-- > mark;) {
      const FloatUndo& u = float_undo[n];
      if (u.inserted) {
        float_slots[u.inst_idx] = kEmptySlot;
        float_ranges.pop_back();
      } else {
        float_ranges[float_slots[u.inst_idx]] = u.prev;
      }
    }
    float_undo.resize(mark);
  }

  [[nodiscard]] const FloatRange* find_float_range(V v) const noexcept {
    if (v.kind != V::Inst || v.index >= float_slots.size()) return nullptr;
    const u32 slot = float_slots[v.index];
    return slot == kEmptySlot ? nullptr : &float_ranges[slot];
  }
};

// What `v` stands for after the replacements so far.
V resolve(const std::vector<std::optional<V>>& repl, V v) {
  while (v.kind == V::Inst) {
    const std::optional<V>& r = at(repl, v.index);
    if (!r) break;
    v = *r;
  }
  return v;
}

std::string_view short_name(std::string_view name) noexcept {
  if (name.starts_with("dx.op.")) name.remove_prefix(6);
  return name;
}

template <class T, class F>
void retain(std::vector<T>& v, F&& keep) {
  // In order, as Vec::retain (the predicate may throw: what was not yet
  // visited stays).
  usize out = 0;
  usize i = 0;
  try {
    for (; i < v.size(); ++i) {
      if (keep(v[i])) {
        if (out != i) v[out] = std::move(v[i]);
        ++out;
      }
    }
  } catch (...) {
    for (; i < v.size(); ++i, ++out)
      if (out != i) v[out] = std::move(v[i]);
    v.resize(out);
    throw;
  }
  v.resize(out);
}
}  // namespace

struct Optimiser {
  Module& m;

  // Per function: what a call of it does.
  [[nodiscard]] std::vector<Effect> effects() const {
    std::vector<Effect> out;
    out.reserve(m.funcs_.size());
    for (const Func& f : m.funcs_) out.push_back(effect(f));
    return out;
  }

  // The blocks reached from the entry.
  [[nodiscard]] std::vector<bool> reached() const {
    std::vector<bool> seen(m.blocks_.size(), false);
    if (m.blocks_.empty()) return seen;
    std::vector<usize> stack{0};
    seen[0] = true;
    while (!stack.empty()) {
      const usize b = stack.back();
      stack.pop_back();
      for (const usize s : successors(at(m.blocks_, b).term)) {
        if (!at(seen, s)) {
          seen[s] = true;
          stack.push_back(s);
        }
      }
    }
    return seen;
  }

  [[nodiscard]] Tree dominator_tree() const {
    const usize n = m.blocks_.size();
    const auto succs = [&](usize b) { return successors(at(m.blocks_, b).term); };
    // Reverse postorder, as `write` lays the blocks out.
    std::vector<bool> seen(n, false);
    std::vector<usize> post;
    std::vector<std::pair<usize, usize>> stack{{0, 0}};
    at(seen, 0) = true;
    while (!stack.empty()) {
      const auto [b, nth] = stack.back();
      stack.back().second += 1;
      const Succs ss = succs(b);
      if (nth < ss.len) {
        const usize s = ss.to[nth];
        if (!at(seen, s)) {
          seen[s] = true;
          stack.emplace_back(s, 0);
        }
      } else {
        post.push_back(b);
        stack.pop_back();
      }
    }
    std::reverse(post.begin(), post.end());
    std::vector<usize> order = std::move(post);
    std::vector<usize> number(n, kNoBlock);
    for (usize k = 0; k < order.size(); ++k) number[order[k]] = k;
    std::vector<std::vector<usize>> preds(n);
    for (const usize b : order)
      for (const usize s : succs(b)) preds[s].push_back(b);
    // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
    std::vector<usize> idom(n, kNoBlock);
    idom[0] = 0;
    bool changed = true;
    while (changed) {
      changed = false;
      for (usize o = 1; o < order.size(); ++o) {
        const usize b = order[o];
        usize to = kNoBlock;
        for (const usize p : preds[b]) {
          if (idom[p] == kNoBlock) continue;
          if (to == kNoBlock) {
            to = p;
            continue;
          }
          usize x = p, y = to;
          while (x != y) {
            while (at(number, x) > at(number, y)) x = at(idom, x);
            while (at(number, y) > at(number, x)) y = at(idom, y);
          }
          to = x;
        }
        if (idom[b] != to) {
          idom[b] = to;
          changed = true;
        }
      }
    }
    std::vector<std::vector<usize>> children(n);
    for (usize o = 1; o < order.size(); ++o) at(children, idom[order[o]]).push_back(order[o]);
    return {std::move(order), std::move(children), std::move(preds)};
  }

  [[nodiscard]] std::optional<u32> int_bits(Ty ty) const {
    const TypeDef& d = at(m.types_, ty.id);
    if (d.kind == TypeDef::Int) return d.n;
    return std::nullopt;
  }

  // An integer constant's width and value (the bits of that width).
  [[nodiscard]] std::optional<std::pair<u32, u64>> int_k(V v) const {
    if (v.kind != V::Const) return std::nullopt;
    const auto& [ty, c] = at(m.consts_, v.index);
    if (c.kind != Const::Int) return std::nullopt;
    const std::optional<u32> bits = int_bits(ty);
    if (!bits) return std::nullopt;
    return std::pair{*bits, static_cast<u64>(c.value) & mask(*bits)};
  }

  [[nodiscard]] Ty type_of(V v) const {
    const Ty t = m.type_of(v);
    if (m.failed_) throw OptPanic{};
    return t;
  }

  // The constant `x` of the integer type `ty`, kept sign-extended as
  // i32_const and bool_const keep theirs.
  V k(Ty ty, u32 bits, u64 x) { return m.int_const(ty, signed_of(bits, x & mask(bits))); }

  [[nodiscard]] std::optional<u32> float_k_bits(V v) const {
    if (v.kind != V::Const) return std::nullopt;
    const auto& [ty, c] = at(m.consts_, v.index);
    if (c.kind != Const::Float || at(m.types_, ty.id).kind != TypeDef::Float) return std::nullopt;
    return static_cast<u32>(static_cast<u64>(c.value));
  }

  [[nodiscard]] std::optional<bool> bit_value_of(V v, const Facts& facts) const {
    if (const auto kv = int_k(v); kv && kv->first == 1) return kv->second != 0;
    if (v.kind == V::Inst) {
      const u8 b = at(facts.bits, v.index);
      if (b != 0) return b == 2;
    }
    return std::nullopt;
  }

  void learn_relmask_cmp(u8 p, V a, V b, bool holds, Facts& facts) const {
    const u8 slot = pred_slot(p);
    if (slot >= 31) return;
    const u16 direct = kPredImplies[slot][holds ? 1 : 0];
    u16 imp = direct;
    if (a == b) imp = sync_relmask(static_cast<u16>(imp & kRelSelf));
    V lo = a, hi = b;
    if (hi < lo) {
      std::swap(lo, hi);
      imp = kFlipRelMask[imp];
    }
    facts.rel.refine(lo, hi, imp, facts.rel_undo);

    if (p <= pred::kTrue) {
      if (a == b && a.kind == V::Inst && at(m.types_, type_of(a).id).kind == TypeDef::Float) {
        facts.narrow_float_self(a.index, imp, m.insts_.size());
        return;
      }
      if (a.kind == V::Inst) {
        if (const auto kb = float_k_bits(b); kb && at(m.types_, type_of(a).id).kind == TypeDef::Float) {
          facts.narrow_float(a.index, direct, *kb, m.insts_.size());
        }
      } else if (b.kind == V::Inst) {
        if (const auto ka = float_k_bits(a); ka && at(m.types_, type_of(b).id).kind == TypeDef::Float) {
          facts.narrow_float(b.index, kFlipRelMask[direct], *ka, m.insts_.size());
        }
      }
    } else if (p >= pred::kEq && p <= pred::kSle) {
      if (a.kind == V::Inst) {
        if (const auto kb = int_k(b); kb && int_bits(type_of(a)) == std::optional<u32>(kb->first)) {
          facts.narrow_int(a.index, kb->first, direct, kb->second, m.insts_.size());
        }
      } else if (b.kind == V::Inst) {
        if (const auto ka = int_k(a); ka && int_bits(type_of(b)) == std::optional<u32>(ka->first)) {
          facts.narrow_int(b.index, ka->first, kFlipRelMask[direct], ka->second, m.insts_.size());
        }
      }
    }
  }

  [[nodiscard]] std::optional<bool> query_relmask_cmp(u8 p, V a, V b, const Facts& facts) const {
    if (pred_domain(p) == 0) return std::nullopt;
    u16 rel = facts.rel.lookup(a, b);
    if (a == b) {
      rel = sync_relmask(static_cast<u16>(rel & kRelSelf));
      if (p <= pred::kTrue) {
        if (const FloatRange* fr = facts.find_float_range(a); fr != nullptr && (fr->can_nan || fr->can_ord)) {
          const u16 self_f = static_cast<u16>((fr->can_nan ? kFUno : 0) | (fr->can_ord ? kFOeq : 0));
          rel = static_cast<u16>((rel & ~kFTop) | ((rel & kFTop) & self_f));
        }
      }
    } else if (p <= pred::kTrue) {
      const FloatRange* fa = facts.find_float_range(a);
      const FloatRange* fb = facts.find_float_range(b);
      if (fa != nullptr) {
        if (const auto kb = float_k_bits(b)) rel = static_cast<u16>(rel & fa->rel_with_const(*kb));
      }
      if (fb != nullptr) {
        if (const auto ka = float_k_bits(a)) rel = static_cast<u16>(rel & kFlipRelMask[fb->rel_with_const(*ka)]);
      }
      if (fa != nullptr && fb != nullptr) {
        rel = static_cast<u16>(rel & rel_between_float_ranges(*fa, *fb));
      }
    } else {
      const IntRange* ia = facts.find_int_range(a);
      const IntRange* ib = facts.find_int_range(b);
      if (ia != nullptr) {
        if (const auto kb = int_k(b); kb && ia->bits == kb->first) {
          rel = sync_relmask(static_cast<u16>(rel & ia->rel_with_const(kb->second)));
        }
      }
      if (ib != nullptr) {
        if (const auto ka = int_k(a); ka && ib->bits == ka->first) {
          rel = sync_relmask(static_cast<u16>(rel & kFlipRelMask[ib->rel_with_const(ka->second)]));
        }
      }
      if (ia != nullptr && ib != nullptr) {
        rel = sync_relmask(static_cast<u16>(rel & rel_between_int_ranges(*ia, *ib)));
      }
    }
    return eval_pred(rel, p);
  }

  // Notes that `v` (an i1) is `holds` in the block being walked, and what
  // follows from it for the values `v` was made of.
  void learn(V v, bool holds, Facts& facts, u32 depth) const {
    if (v.kind != V::Inst) return;
    const u32 i = v.index;
    if (at(facts.bits, i) != 0) return;
    facts.bits[i] = holds ? 2 : 1;
    facts.bits_undo.push_back(i);
    if (depth == 0) return;
    const Op& op = at(m.insts_, i).op;
    if (op.kind == Op::Bin) {
      const auto code = static_cast<Bin>(op.code);
      const V a = op.a, b = op.b;
      // Both terms of an `and` that holds hold; neither of an `or` that
      // does not.
      if (code == Bin::And && holds) {
        learn(a, true, facts, depth - 1);
        learn(b, true, facts, depth - 1);
      } else if (code == Bin::Or && !holds) {
        learn(a, false, facts, depth - 1);
        learn(b, false, facts, depth - 1);
      } else if (code == Bin::Xor) {
        const auto ka = int_k(a);
        const auto kb = int_k(b);
        V x{};
        u64 kv = 0;
        if (!ka && kb && kb->first == 1) {
          x = a;
          kv = kb->second;
        } else if (ka && ka->first == 1 && !kb) {
          x = b;
          kv = ka->second;
        } else {
          return;
        }
        learn(x, holds != (kv != 0), facts, depth - 1);
      }
    } else if (op.kind == Op::Select && facts.use_relmask) {
      if (op.b == op.c) {
        learn(op.b, holds, facts, depth - 1);
      } else {
        const auto bt = bit_value_of(op.b, facts);
        const auto bf = bit_value_of(op.c, facts);
        if (bt && *bt != holds) {
          learn(op.a, false, facts, depth - 1);
          learn(op.c, holds, facts, depth - 1);
        } else if (bf && *bf != holds) {
          learn(op.a, true, facts, depth - 1);
          learn(op.b, holds, facts, depth - 1);
        }
      }
    } else if (op.kind == Op::Cmp) {
      const u8 p = static_cast<u8>(op.code);
      if (facts.use_relmask) {
        learn_relmask_cmp(p, op.a, op.b, holds, facts);
      } else {
        // The opposite comparison of the same operands.
        facts.compares.emplace(opposite(p), op.a, op.b, !holds, facts.compares_undo);
      }
    }
  }

  // The value instruction `i` is known to have without it, if any: a
  // constant or an earlier value. May instead give `i` simpler operands
  // (`changed` says so).
  std::optional<V> simplify(u32 i, bool& changed) {
    const Ty ty = at(m.insts_, i).ty;
    // (a copy: the constants made below do not move instructions, but the
    // select's arm rewrites this one)
    const Op::Kind kind = m.insts_[i].op.kind;
    const u32 code = m.insts_[i].op.code;
    const V a = m.insts_[i].op.a, b = m.insts_[i].op.b, c3 = m.insts_[i].op.c;
    switch (kind) {
      case Op::Bin: {
        const auto op = static_cast<Bin>(code);
        // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for every
        // `x` (a negative zero, a signalling NaN).
        const std::optional<u32> bits_o = int_bits(ty);
        if (!bits_o) return std::nullopt;
        const u32 bits = *bits_o;
        const auto pa = int_k(a);
        const auto pb = int_k(b);
        const std::optional<u64> ka = pa ? std::optional<u64>(pa->second) : std::nullopt;
        const std::optional<u64> kb = pb ? std::optional<u64>(pb->second) : std::nullopt;
        const u64 all = mask(bits);
        if (ka && kb) {
          const u64 x = *ka, y = *kb;
          // A shift by the width or more and a division by zero have no
          // defined result: left as they are.
          const std::optional<u32> amount = y <= 0xFFFF'FFFFull && static_cast<u32>(y) < bits
                                                ? std::optional<u32>(static_cast<u32>(y))
                                                : std::nullopt;
          u64 r = 0;
          switch (op) {
            case Bin::Add:
              r = x + y;
              break;
            case Bin::Sub:
              r = x - y;
              break;
            case Bin::Mul:
              r = x * y;
              break;
            case Bin::And:
              r = x & y;
              break;
            case Bin::Or:
              r = x | y;
              break;
            case Bin::Xor:
              r = x ^ y;
              break;
            case Bin::Shl:
              if (!amount) return std::nullopt;
              r = x << (*amount & 63);
              break;
            case Bin::LShr:
              if (!amount) return std::nullopt;
              r = x >> (*amount & 63);
              break;
            case Bin::AShr: {
              if (!amount) return std::nullopt;
              const i64 s = signed_of(bits, x);
              const u32 n = *amount & 63;
              // An arithmetic shift, written without shifting a negative number.
              r = s < 0 ? ~(~static_cast<u64>(s) >> n) : static_cast<u64>(s) >> n;
              break;
            }
            case Bin::UDiv:
              if (y == 0) return std::nullopt;
              r = x / y;
              break;
            case Bin::URem:
              if (y == 0) return std::nullopt;
              r = x % y;
              break;
            default:
              return std::nullopt;
          }
          return k(ty, bits, r);
        }
        const bool b0 = kb == u64{0}, a0 = ka == u64{0}, b1 = kb == u64{1}, a1 = ka == u64{1};
        if ((op == Bin::Add || op == Bin::Sub || op == Bin::Or || op == Bin::Xor || op == Bin::Shl || op == Bin::LShr ||
             op == Bin::AShr) &&
            b0)
          return a;
        if ((op == Bin::Add || op == Bin::Or || op == Bin::Xor) && a0) return b;
        if ((op == Bin::Mul || op == Bin::UDiv) && b1) return a;
        if (op == Bin::Mul && a1) return b;
        if ((op == Bin::Mul || op == Bin::And) && b0) return b;
        if ((op == Bin::Mul || op == Bin::And) && a0) return a;
        if (op == Bin::And && kb && *kb == all) return a;
        if (op == Bin::And && ka && *ka == all) return b;
        if (op == Bin::Or && kb && *kb == all) return b;
        if (op == Bin::Or && ka && *ka == all) return a;
        if ((op == Bin::And || op == Bin::Or) && a == b) return a;
        return std::nullopt;
      }
      case Op::Cmp: {
        const u8 p = static_cast<u8>(code);
        if (code <= pred::kTrue) {
          // Two float constants compare one way (`v_mul_legacy` asks
          // whether its constant factor is zero).
          if (a.kind != V::Const || b.kind != V::Const) return std::nullopt;
          const Const& cx = at(m.consts_, a.index).second;
          const Const& cy = at(m.consts_, b.index).second;
          if (cx.kind != Const::Float || cy.kind != Const::Float) return std::nullopt;
          const f32 x = std::bit_cast<f32>(static_cast<u32>(cx.value));
          const f32 y = std::bit_cast<f32>(static_cast<u32>(cy.value));
          const bool unordered = x != x || y != y;
          // Bits 0-2 of a predicate: equal, greater, less; bit 3: or
          // unordered.
          const bool holds =
              unordered ? (p & 8) != 0 : ((p & 1) != 0 && x == y) || ((p & 2) != 0 && x > y) || ((p & 4) != 0 && x < y);
          return m.bool_const(holds);
        }
        if (!(code >= pred::kEq && code <= pred::kSle)) return std::nullopt;
        const auto holds = [p](u64 x, u64 y, u32 bits) {
          const i64 sx = signed_of(bits, x), sy = signed_of(bits, y);
          switch (p) {
            case pred::kEq:
              return x == y;
            case pred::kNe:
              return x != y;
            case pred::kIugt:
              return x > y;
            case pred::kIuge:
              return x >= y;
            case pred::kIult:
              return x < y;
            case pred::kIule:
              return x <= y;
            case pred::kSgt:
              return sx > sy;
            case pred::kSge:
              return sx >= sy;
            case pred::kSlt:
              return sx < sy;
            default:
              return sx <= sy;
          }
        };
        {
          const auto pa = int_k(a);
          const auto pb = int_k(b);
          if (pa && pb) return m.bool_const(holds(pa->second, pb->second, pa->first));
        }
        if (a == b) return m.bool_const(holds(0, 0, 32));
        // A bit widened and tested again is the bit.
        if (p == pred::kNe) {
          const auto pb = int_k(b);
          if (pb && pb->second == 0 && a.kind == V::Inst) {
            const Op& z = at(m.insts_, a.index).op;
            if (z.kind == Op::Cast && static_cast<Cast>(z.code) == Cast::ZExt) {
              const V x = z.a;
              if (type_of(x) == ty) return x;
            }
          }
        }
        return std::nullopt;
      }
      case Op::Select: {
        const V c = a;
        V t = b, f = c3;
        if (const auto kc = int_k(c)) return kc->second != 0 ? t : f;
        // Under the same condition an inner select is one of its operands
        // (two guarded writes of one register in a row).
        bool inner = false;
        while (t.kind == V::Inst) {
          const Op& o = at(m.insts_, t.index).op;
          if (!(o.kind == Op::Select && o.a == c)) break;
          t = o.b;
          inner = true;
        }
        while (f.kind == V::Inst) {
          const Op& o = at(m.insts_, f.index).op;
          if (!(o.kind == Op::Select && o.a == c)) break;
          f = o.c;
          inner = true;
        }
        if (t == f) return t;
        if (int_bits(ty) == std::optional<u32>(1)) {
          const auto kt = int_k(t);
          if (kt && kt->second == 1) {
            const auto kf = int_k(f);
            if (kf && kf->second == 0) return c;
          }
        }
        if (inner) {
          Op& o = m.insts_[i].op;
          o.a = c;
          o.b = t;
          o.c = f;
          changed = true;
        }
        return std::nullopt;
      }
      case Op::Cast: {
        const auto op = static_cast<Cast>(code);
        const V x = a;
        const Ty from = type_of(x);
        std::optional<std::pair<Cast, V>> through;
        if (x.kind == V::Inst) {
          const Op& o = at(m.insts_, x.index).op;
          if (o.kind == Op::Cast) through = std::pair{static_cast<Cast>(o.code), o.a};
        }
        switch (op) {
          case Cast::Bitcast: {
            if (from == ty) return x;
            // There and back: the bits are the same.
            if (through && through->first == Cast::Bitcast && type_of(through->second) == ty) return through->second;
            if (x.kind != V::Const) return std::nullopt;
            const bool to_float = at(m.types_, ty.id).kind == TypeDef::Float;
            const Const::Kind ck = at(m.consts_, x.index).second.kind;
            const i64 value = m.consts_[x.index].second.value;
            if (ck == Const::Int && to_float && int_bits(from) == std::optional<u32>(32))
              return m.f32_const(static_cast<u32>(static_cast<u64>(value)));
            if (ck == Const::Float && int_bits(ty) == std::optional<u32>(32))
              return m.int_const(ty, i64{static_cast<i32>(static_cast<u32>(static_cast<u64>(value)))});
            return std::nullopt;
          }
          case Cast::ZExt:
          case Cast::SExt:
          case Cast::Trunc: {
            const std::optional<u32> to = int_bits(ty);
            if (!to) return std::nullopt;
            if (const auto kx = int_k(x)) {
              const u64 kv = op == Cast::SExt ? static_cast<u64>(signed_of(kx->first, kx->second)) : kx->second;
              return k(ty, *to, kv);
            }
            // Widened and narrowed again.
            if (op == Cast::Trunc && through && (through->first == Cast::ZExt || through->first == Cast::SExt) &&
                type_of(through->second) == ty)
              return through->second;
            return std::nullopt;
          }
          default:
            return std::nullopt;
        }
      }
      default:
        return std::nullopt;
    }
  }

  // What kind of instruction `i` is for merging.
  [[nodiscard]] Effect class_of(const std::vector<Effect>& fx, u32 i) const {
    const Op& op = at(m.insts_, i).op;
    switch (op.kind) {
      case Op::Bin:
      case Op::Cast:
      case Op::Cmp:
      case Op::Select:
      case Op::Extract:
      case Op::Gep:
        return Effect::Pure;
      case Op::Load: {
        // A constant table reads the same whatever is stored.
        V base = op.a;
        if (op.a.kind == V::Inst) {
          const Op& g = at(m.insts_, op.a.index).op;
          if (g.kind == Op::Gep) base = g.a;
        }
        if (base.kind == V::Global && at(m.globals_, base.index).init.has_value()) return Effect::Pure;
        return Effect::Reads;
      }
      case Op::Store:
      case Op::AtomicRmw:
      case Op::CmpXchg:
        return Effect::Writes;
      case Op::Phi:
        return Effect::Lanes;
      case Op::Call:
        return at(fx, op.code);
    }
    return Effect::Writes;
  }

  // Whether the program holds a store to a buffer or an atomic (texture
  // stores change no buffer).
  [[nodiscard]] bool stores_to_buffers() const {
    std::vector<bool> is_store;
    is_store.reserve(m.funcs_.size());
    bool any = false;
    for (const Func& f : m.funcs_) {
      const std::string_view name = short_name(f.name);
      const bool s =
          name.starts_with("bufferStore") || name.starts_with("rawBufferStore") || name.starts_with("atomic");
      is_store.push_back(s);
      any |= s;
    }
    if (!any) return false;
    for (const Block& blk : m.blocks_) {
      for (const u32 i : blk.body) {
        const Op& op = at(m.insts_, i).op;
        if (op.kind == Op::Call && at(is_store, op.code)) return true;
      }
    }
    return false;
  }

  [[nodiscard]] FixedFuncs fixed_funcs() const {
    FixedFuncs ff;
    ff.buf_load.reserve(m.funcs_.size());
    for (usize idx = 0; idx < m.funcs_.size(); ++idx) {
      const std::string_view name = m.funcs_[idx].name;
      const std::string_view s = short_name(name);
      ff.buf_load.push_back(s.starts_with("rawBufferLoad") || s.starts_with("bufferLoad"));
      if (name == "dx.op.annotateHandle") {
        ff.annotate = static_cast<u32>(idx);
      } else if (name == "dx.op.createHandleFromBinding") {
        ff.binding = static_cast<u32>(idx);
      }
    }
    return ff;
  }

  // The arguments of the call `v` is, if it is a call of `expected_fn`.
  [[nodiscard]] const std::vector<V>* call_of(V v, std::optional<u32> expected_fn) const {
    if (!expected_fn) return nullptr;
    if (v.kind != V::Inst) return nullptr;
    const Op& op = at(m.insts_, v.index).op;
    if (op.kind != Op::Call) return nullptr;
    return op.code == *expected_fn ? &op.args : nullptr;
  }

  // kFixed: whether `i` reads a buffer the program cannot change: any buffer
  // read where the program stores to none (`every`), else a read of one of
  // the host's own tables, which no view of the title's lies in.
  [[nodiscard]] bool fixed_read(u32 i, bool every, const FixedFuncs& ff) const {
    const Op& op = at(m.insts_, i).op;
    if (op.kind != Op::Call) return false;
    if (!at(ff.buf_load, op.code)) return false;
    if (every) return true;
    // The handle's binding: (first, last, space, class), class 0 an SRV.
    if (op.args.size() < 2) return false;
    const std::vector<V>* annotated = call_of(op.args[1], ff.annotate);
    if (annotated == nullptr || annotated->size() < 2) return false;
    const std::vector<V>* made = call_of((*annotated)[1], ff.binding);
    if (made == nullptr || made->size() < 2) return false;
    const V bind = (*made)[1];
    if (bind.kind != V::Const) return false;
    const Const& agg = at(m.consts_, bind.index).second;
    if (agg.kind != Const::Aggregate) return false;
    const auto field = [&](usize n) -> std::optional<u64> {
      if (n >= agg.fields.size()) return std::nullopt;
      const Const& c = at(m.consts_, agg.fields[n]).second;
      if (c.kind != Const::Int) return std::nullopt;
      return static_cast<u64>(c.value) & 0xFFFF'FFFFull;
    };
    const std::optional<u64> f0 = field(0);
    if (!f0) return false;
    if (!(*f0 == kSlotTables || *f0 == kSlotShifts || *f0 == kSlotStrides)) return false;
    const std::optional<u64> f2 = field(2);
    if (!f2) return false;
    if (*f2 != u64{kRootCbvSpace}) return false;
    const std::optional<u64> f3 = field(3);
    if (!f3) return false;
    return *f3 == 0;
  }

  // kFold, kReuse, kFacts, kLoads and kFixed: one walk over the dominator
  // tree. Returns whether anything changed.
  bool merge(u32 passes) {
    const bool keep_int = by_hash::keep_integer_calls(by_hash::current_hash());
    if (m.blocks_.empty()) return false;
    const std::vector<Effect> fx = effects();
    const Tree tree = dominator_tree();
    std::optional<std::pair<bool, FixedFuncs>> fixed;
    if ((passes & kFixed) != 0) {
      const bool every = !stores_to_buffers();
      fixed.emplace(every, fixed_funcs());
    }
    std::vector<std::optional<V>> repl(m.insts_.size());
    bool changed = false;
    // Joins of one value: until none is left (one gone can leave another
    // with one value).
    if ((passes & kFold) != 0) {
      bool again = true;
      while (again) {
        again = false;
        for (const usize b : tree.order) {
          for (const u32 p : m.blocks_[b].phis) {
            if (at(repl, p).has_value()) continue;
            const Op& op = at(m.insts_, p).op;
            if (op.kind != Op::Phi) continue;
            std::optional<V> one;
            bool same = true;
            for (const auto& inc : op.incoming) {
              const V v = resolve(repl, inc.first);
              if (v == V::inst(p)) continue;
              if (!one) {
                one = v;
              } else if (*one != v) {
                same = false;
              }
            }
            if (same && one) {
              repl[p] = *one;
              again = true;
              changed = true;
            }
          }
        }
      }
    }
    // The values every path to the block being walked has computed (those
    // of the blocks above it in the tree, and its own so far).
    InstSet known;
    std::vector<std::pair<u64, u32>> known_undo;
    // The reads of the block being walked since its last store.
    InstSet read;
    Facts facts;
    facts.use_relmask = (passes & kRelMask) != 0;
    facts.bits.assign(m.insts_.size(), 0);
    std::map<std::vector<std::pair<usize, V>>, V> joins;
    const V yes = m.bool_const(true);
    const V no = m.bool_const(false);
    struct Step {
      bool enter = true;
      usize b = 0;
      usize known_mark = 0, bits_mark = 0, cmp_mark = 0, rel_mark = 0, int_mark = 0, float_mark = 0;
    };
    std::vector<Step> steps{Step{true, 0}};
    const auto known_bit = [&](V v) {
      if (v.kind != V::Inst) return v;
      const u8 bit = at(facts.bits, v.index);
      return bit == 2 ? yes : bit == 1 ? no : v;
    };
    while (!steps.empty()) {
      const Step step = steps.back();
      steps.pop_back();
      if (!step.enter) {
        for (usize n = step.known_mark; n < known_undo.size(); ++n)
          known.remove(known_undo[n].first, known_undo[n].second);
        known_undo.resize(step.known_mark);
        for (usize n = step.bits_mark; n < facts.bits_undo.size(); ++n) at(facts.bits, facts.bits_undo[n]) = 0;
        facts.bits_undo.resize(step.bits_mark);
        for (usize n = facts.compares_undo.size(); n-- > step.cmp_mark;) facts.compares.erase(facts.compares_undo[n]);
        facts.compares_undo.resize(step.cmp_mark);
        for (usize n = facts.rel_undo.size(); n-- > step.rel_mark;) {
          facts.rel.undo_one(facts.rel_undo[n].first, facts.rel_undo[n].second);
        }
        facts.rel_undo.resize(step.rel_mark);
        facts.undo_int_to(step.int_mark);
        facts.undo_float_to(step.float_mark);
        continue;
      }
      const usize b = step.b;
      const usize known_mark = known_undo.size();
      const usize bits_mark = facts.bits_undo.size();
      const usize cmp_mark = facts.compares_undo.size();
      const usize rel_mark = facts.rel_undo.size();
      const usize int_mark = facts.int_undo.size();
      const usize float_mark = facts.float_undo.size();
      // Reached from one block alone, by one side of its branch: the
      // condition is that side's, here and in every block below.
      if ((passes & kFacts) != 0 && at(tree.preds, b).size() == 1) {
        const std::optional<Term>& term = at(m.blocks_, tree.preds[b][0]).term;
        if (term && term->kind == Term::CondBr && term->taken != term->other) {
          const V c = resolve(repl, term->cond);
          learn(c, b == term->taken, facts, 8);
        }
      }
      const bool has_bits = !facts.bits_undo.empty();
      const bool has_rel_facts =
          facts.use_relmask && (!facts.rel.empty() || !facts.int_ranges.empty() || !facts.float_ranges.empty());
      read.clear();
      // Two joins of the same values from the same blocks are one.
      if ((passes & kReuse) != 0 && at(m.blocks_, b).phis.size() > 1) {
        joins.clear();
        for (const u32 p : m.blocks_[b].phis) {
          if (at(repl, p).has_value()) continue;
          const Ty ty = at(m.insts_, p).ty;
          const Op& op = m.insts_[p].op;
          if (op.kind != Op::Phi) continue;
          std::vector<std::pair<usize, V>> key;
          key.reserve(op.incoming.size() + 1);
          for (const auto& [v, from] : op.incoming) key.emplace_back(from, resolve(repl, v));
          std::sort(key.begin(), key.end());
          // The type too: an undefined value of one type is not that of
          // another.
          key.emplace_back(usize{ty.id}, V::global(0xFFFF'FFFF));
          const auto [it, fresh] = joins.try_emplace(std::move(key), V::inst(p));
          if (!fresh) {
            repl[p] = it->second;
            changed = true;
          }
        }
      }
      std::vector<u32> body = std::move(at(m.blocks_, b).body);
      m.blocks_[b].body.clear();
      std::vector<u32> kept;
      kept.reserve(body.size());
      for (const u32 i : body) {
        map_operands(at(m.insts_, i).op, [&](V& v) {
          const V r = resolve(repl, v);
          if (!has_bits) {
            v = r;
            return;
          }
          const V bit = known_bit(r);
          changed |= bit != r;
          v = bit;
        });
        if (m.insts_[i].op.kind == Op::Cmp) {
          const Op& op = m.insts_[i].op;
          if (has_rel_facts) {
            if (const auto folded = query_relmask_cmp(static_cast<u8>(op.code), op.a, op.b, facts)) {
              at(repl, i) = *folded ? yes : no;
              ++opt::g_facts_cmp_folds_for_test;
              changed = true;
              continue;
            }
          } else if (!facts.compares.empty()) {
            if (const auto folded = facts.compares.find(static_cast<u8>(op.code), op.a, op.b)) {
              at(repl, i) = *folded ? yes : no;
              ++opt::g_facts_cmp_folds_for_test;
              changed = true;
              continue;
            }
          }
        }
        if ((passes & kFold) != 0) {
          if (const std::optional<V> v = simplify(i, changed)) {
            at(repl, i) = *v;
            changed = true;
            continue;
          }
        }
        const Effect cls = class_of(fx, i);
        bool unchanging = false;
        if (cls == Effect::Pure) {
          unchanging = (passes & kReuse) != 0;
          if (keep_int && unchanging) {
            const Op& op = m.insts_[i].op;
            if (op.kind == Op::Call && at(m.funcs_, op.code).name == "dx.op.binary.i32") unchanging = false;
          }
        } else if (cls == Effect::Reads) {
          unchanging = fixed.has_value() && fixed_read(i, fixed->first, fixed->second);
        }
        if (unchanging) {
          const Lookup l = known.get_or_insert(m.insts_, m.types_, i);
          if (l.kind == Lookup::Hit) {
            at(repl, i) = l.first;
            changed = true;
            continue;
          }
          if (l.kind == Lookup::Inserted) known_undo.emplace_back(l.hash, i);
        }
        // Reads of memory, and wave operations (the same lanes run the
        // whole block): the block's own earlier one.
        if ((passes & kLoads) != 0 && (cls == Effect::Reads || cls == Effect::Lanes)) {
          const Lookup l = read.get_or_insert(m.insts_, m.types_, i);
          if (l.kind == Lookup::Hit) {
            at(repl, i) = l.first;
            changed = true;
            continue;
          }
        }
        if (cls == Effect::Writes) read.clear();
        kept.push_back(i);
      }
      m.blocks_[b].body = std::move(kept);
      if (std::optional<Term>& term = m.blocks_[b].term; term && term->kind == Term::CondBr) {
        V c = resolve(repl, term->cond);
        if (has_bits) c = known_bit(c);
        term->cond = c;
      }
      steps.push_back(Step{false, 0, known_mark, bits_mark, cmp_mark, rel_mark, int_mark, float_mark});
      const std::vector<usize>& children = tree.children[b];
      for (usize n = children.size(); n-- > 0;) steps.push_back(Step{true, children[n]});
    }
    if (!changed) return false;
    // Keep only the base current. Never redirect a candidate load to a
    // different block or an earlier instruction after commoning.
    for (auto& word : m.smem_) word.base = resolve(repl, word.base);
    for (auto& v : m.views_) {
      v.address = resolve(repl, v.address);
      v.offset = resolve(repl, v.offset);
      v.bias = resolve(repl, v.bias);
    }
    // Everything that read a replaced value reads its replacement (joins
    // read values from blocks walked after them).
    for (Block& blk : m.blocks_) {
      retain(blk.phis, [&](u32 p) { return !at(repl, p).has_value(); });
      if (blk.term && blk.term->kind == Term::CondBr) blk.term->cond = resolve(repl, blk.term->cond);
    }
    for (const Block& blk : m.blocks_) {
      for (const u32 i : blk.phis) map_operands(at(m.insts_, i).op, [&](V& v) { v = resolve(repl, v); });
      for (const u32 i : blk.body) map_operands(at(m.insts_, i).op, [&](V& v) { v = resolve(repl, v); });
    }
    return true;
  }

  // kFold: a branch on a constant goes one way. The side not taken loses
  // the branching block's values at its joins, and so do the joins of
  // blocks that nothing reaches any more. Returns whether a branch changed.
  bool prune() {
    bool changed = false;
    for (usize b = 0; b < m.blocks_.size(); ++b) {
      const std::optional<Term> term = m.blocks_[b].term;
      if (!term || term->kind != Term::CondBr) continue;
      const usize t = term->taken, f = term->other;
      // Both sides one block: two edges into it, left as they are.
      if (t == f) continue;
      const auto kc = int_k(term->cond);
      if (!kc) continue;
      const usize taken = kc->second != 0 ? t : f;
      const usize other = kc->second != 0 ? f : t;
      m.blocks_[b].term = Term::br(taken);
      changed = true;
      for (usize n = 0; n < at(m.blocks_, other).phis.size(); ++n) {
        const u32 p = m.blocks_[other].phis[n];
        Op& op = at(m.insts_, p).op;
        if (op.kind == Op::Phi) retain(op.incoming, [&](const std::pair<V, usize>& x) { return x.second != b; });
      }
    }
    if (!changed) return false;
    const std::vector<bool> live_blocks = reached();
    for (usize b = 0; b < m.blocks_.size(); ++b) {
      if (!live_blocks[b]) continue;
      for (const u32 p : m.blocks_[b].phis) {
        Op& op = at(m.insts_, p).op;
        if (op.kind == Op::Phi)
          retain(op.incoming, [&](const std::pair<V, usize>& x) -> bool { return at(live_blocks, x.second); });
      }
    }
    return true;
  }

  // Whether instruction `i` must stay whatever reads it.
  [[nodiscard]] bool has_effect(const std::vector<Effect>& fx, u32 i) const {
    const Op& op = at(m.insts_, i).op;
    switch (op.kind) {
      case Op::Store:
      case Op::AtomicRmw:
      case Op::CmpXchg:
        return true;
      case Op::Call:
        return at(fx, op.code) == Effect::Writes;
      default:
        return false;
    }
  }

  // kDead: keeps the instructions with an effect, the branch conditions,
  // and what they read, transitively; the rest leave their blocks. Blocks
  // no branch reaches are emptied (they are not written).
  void drop_dead() {
    const std::vector<Effect> fx = effects();
    const std::vector<bool> live_blocks = reached();
    std::vector<bool> live(m.insts_.size(), false);
    std::vector<u32> work;
    const auto mark = [&](V v) {
      if (v.kind == V::Inst && !at(live, v.index)) {
        live[v.index] = true;
        work.push_back(v.index);
      }
    };
    for (usize b = 0; b < m.blocks_.size(); ++b) {
      if (!live_blocks[b]) continue;
      const Block& blk = m.blocks_[b];
      for (const u32 i : blk.body)
        if (has_effect(fx, i)) mark(V::inst(i));
      if (blk.term && blk.term->kind == Term::CondBr) mark(blk.term->cond);
    }
    while (!work.empty()) {
      const u32 i = work.back();
      work.pop_back();
      for_each_operand(m.insts_[i].op, [&](V v) { mark(v); });
    }
    for (usize b = 0; b < m.blocks_.size(); ++b) {
      Block& blk = m.blocks_[b];
      if (live_blocks[b]) {
        retain(blk.body, [&](u32 i) -> bool { return at(live, i); });
        retain(blk.phis, [&](u32 i) -> bool { return at(live, i); });
      } else {
        blk.body.clear();
        blk.phis.clear();
      }
    }
    drop_unused_functions();
    drop_unused_tables();
  }

  // See opt::Usage: over the blocks reached from the entry.
  [[nodiscard]] Usage usage() const {
    Usage u;
    const std::vector<bool> live_blocks = reached();
    const auto use_type = [&](Ty ty) {
      const TypeDef& d = at(m.types_, ty.id);
      u.int64 |= d.kind == TypeDef::Int && d.n == 64;
      u.native16 |= d.kind == TypeDef::Half || (d.kind == TypeDef::Int && d.n == 16);
    };
    std::vector<UsageCall> call_kind;
    call_kind.reserve(m.funcs_.size());
    std::optional<u32> annotate_id;
    for (usize idx = 0; idx < m.funcs_.size(); ++idx) {
      const std::string_view full = m.funcs_[idx].name;
      if (full == "dx.op.annotateHandle") annotate_id = static_cast<u32>(idx);
      const std::string_view name = short_name(full);
      UsageCall kind = UsageCall::Other;
      if (name.starts_with("wave") || name.starts_with("quad")) {
        kind = UsageCall::Wave;
      } else if (name == "createHandleFromHeap") {
        kind = UsageCall::Heap;
      } else if (name.starts_with("atomic") && name.ends_with(".i64")) {
        kind = UsageCall::Atomic64;
      } else if (name.starts_with("textureLoad") || name.starts_with("bufferLoad")) {
        kind = UsageCall::TypedLoad;
      }
      call_kind.push_back(kind);
    }
    // The first field of a handle's annotation: its kind, with the UAV bit;
    // the second: the component type and count.
    const auto annotation = [&](V h) -> std::optional<std::pair<i64, i64>> {
      const std::vector<V>* args = call_of(h, annotate_id);
      if (args == nullptr || args->size() < 3) return std::nullopt;
      const V props = (*args)[2];
      if (props.kind != V::Const) return std::nullopt;
      const Const& agg = at(m.consts_, props.index).second;
      if (agg.kind != Const::Aggregate) return std::nullopt;
      const Const& kind = at(m.consts_, at(agg.fields, 0)).second;
      const Const& components = at(m.consts_, at(agg.fields, 1)).second;
      if (kind.kind == Const::Int && components.kind == Const::Int) return std::pair{kind.value, components.value};
      return std::nullopt;
    };
    for (usize b = 0; b < m.blocks_.size(); ++b) {
      if (!live_blocks[b]) continue;
      const Block& blk = m.blocks_[b];
      const auto visit = [&](u32 i) {
        const Inst& inst = at(m.insts_, i);
        use_type(inst.ty);
        for_each_operand(inst.op, [&](V v) { use_type(type_of(v)); });
        if (inst.op.kind != Op::Call) return;
        const std::vector<V>& args = inst.op.args;
        switch (at(call_kind, inst.op.code)) {
          case UsageCall::Wave:
            u.wave_ops = true;
            break;
          case UsageCall::Heap: {
            const auto s = args.size() > 2 ? int_k(args[2]) : std::nullopt;
            if (s && s->second == 0) {
              u.heap_views = true;
            } else {
              u.heap_samplers = true;
            }
            break;
          }
          case UsageCall::Atomic64:
            u.atomic64 = true;
            break;
          case UsageCall::TypedLoad: {
            const auto a = args.size() > 1 ? annotation(args[1]) : std::nullopt;
            u.typed_uav_loads |= !a || ((a->first & 0x1000) != 0 && ((a->second >> 8) & 0xff) > 1);
            break;
          }
          case UsageCall::Other:
            break;
        }
      };
      for (const u32 i : blk.phis) visit(i);
      for (const u32 i : blk.body) visit(i);
    }
    return u;
  }

  // A constant table no remaining load reads leaves the module (the
  // validator refuses an internal declaration nothing uses). Shared memory
  // stays declared whether it is read or not.
  void drop_unused_tables() {
    std::vector<bool> used;
    used.reserve(m.globals_.size());
    for (const Global& g : m.globals_) used.push_back(!g.init.has_value());
    const auto all = [&] { return std::find(used.begin(), used.end(), false) == used.end(); };
    if (all()) return;
    const auto note = [&](V v) {
      if (v.kind == V::Global) at(used, v.index) = true;
    };
    for (const Block& blk : m.blocks_) {
      for (const u32 i : blk.phis) for_each_operand(at(m.insts_, i).op, note);
      for (const u32 i : blk.body) for_each_operand(at(m.insts_, i).op, note);
    }
    for (const MdDef& md : m.mds_)
      if (md.kind == MdDef::Value && md.value.kind == V::Global) at(used, md.value.index) = true;
    if (all()) return;
    std::vector<u32> to(used.size(), 0xFFFF'FFFF);
    u32 next = 0;
    for (usize old = 0; old < used.size(); ++old)
      if (used[old]) to[old] = next++;
    usize old = 0;
    retain(m.globals_, [&](const Global&) {
      old += 1;
      return static_cast<bool>(used[old - 1]);
    });
    const auto renumber = [&](V& v) {
      if (v.kind == V::Global && at(used, v.index)) v = V::global(to[v.index]);
    };
    for (const Block& blk : m.blocks_) {
      for (u32 i : blk.phis) map_operands(at(m.insts_, i).op, renumber);
      for (u32 i : blk.body) map_operands(at(m.insts_, i).op, renumber);
    }
    for (MdDef& md : m.mds_)
      if (md.kind == MdDef::Value) renumber(md.value);
  }

  // Declarations no remaining call names leave the module (the validator
  // refuses an external function nothing uses); the others keep their
  // order, so `main` stays function 0.
  void drop_unused_functions() {
    std::vector<bool> used;
    used.reserve(m.funcs_.size());
    for (const Func& f : m.funcs_) used.push_back(f.body);
    const auto note = [&](u32 i) {
      const Op& op = at(m.insts_, i).op;
      if (op.kind == Op::Call) at(used, op.code) = true;
    };
    for (const Block& blk : m.blocks_) {
      for (const u32 i : blk.phis) note(i);
      for (const u32 i : blk.body) note(i);
    }
    for (const MdDef& md : m.mds_)
      if (md.kind == MdDef::Value && md.value.kind == V::Func) at(used, md.value.index) = true;
    if (std::find(used.begin(), used.end(), false) == used.end()) return;
    std::vector<u32> to(used.size(), 0xFFFF'FFFF);
    u32 next = 0;
    for (usize old = 0; old < used.size(); ++old)
      if (used[old]) to[old] = next++;
    usize old = 0;
    retain(m.funcs_, [&](const Func&) {
      old += 1;
      return static_cast<bool>(used[old - 1]);
    });
    m.func_ids_.clear();
    for (usize i = 0; i < m.funcs_.size(); ++i) m.func_ids_.insert_or_assign(m.funcs_[i].name, static_cast<u32>(i));
    // A later pass may compact declarations again. Dead instructions
    // still hold IDs from the old table and must never index this one.
    for (const Block& blk : m.blocks_) {
      for (u32 i : blk.body) {
        Op& op = at(m.insts_, i).op;
        if (op.kind == Op::Call) op.code = at(to, op.code);
      }
    }
    for (MdDef& md : m.mds_)
      if (md.kind == MdDef::Value && md.value.kind == V::Func) md.value = V::func(at(to, md.value.index));
  }

  bool remap(std::span<const u32> ids, bool pixel, std::span<const u8> masks) {
    if (!masks.empty() && masks.size() != ids.size()) return false;
    // Only vertex stores may disappear. An actual read of an omitted
    // input invalidates the whole specialization, even in a dead block.
    for (auto& block : m.blocks_) {
      usize kept = 0;
      for (const auto index : block.body) {
        auto& op = m.insts_[index].op;
        if (op.kind == Op::Call) {
          const auto name = short_name(m.funcs_[op.code].name);
          const bool matches = pixel ? name.starts_with("loadInput.") || name.starts_with("attributeAtVertex.")
                                     : name.starts_with("storeVertexOutput.");
          if (matches) {
            if (op.args.size() < 2) return false;
            const auto old = int_k(op.args[1]);
            if (!old || old->second >= ids.size()) return false;
            const u32 next = ids[static_cast<usize>(old->second)];
            if (next == kOmitted) {
              if (pixel) return false;
              continue;
            }
            const u32 keep = masks.empty() ? 0u : masks[static_cast<usize>(old->second)];
            if (keep != 0) {
              if (keep > 15 || op.args.size() < 4) return false;
              const auto col = int_k(op.args[3]);
              if (!col || col->first != 8 || col->second >= 4) return false;
              const u32 bit = 1u << static_cast<u32>(col->second);
              if ((keep & bit) == 0) {
                if (pixel) return false;
                continue;
              }
              op.args[3] = m.i8_const(static_cast<u8>(std::popcount(keep & (bit - 1))));
            }
            op.args[1] = m.i32_const(next);
          }
        }
        block.body[kept++] = index;
      }
      block.body.resize(kept);
    }
    return !m.failed();
  }

  // Two consecutive diamonds with the same SSA predicate execute the same
  // lanes on corresponding arms. Join those arms so ordinary block-local
  // reuse can see repeated wave reads, buffer loads and address arithmetic.
  // Do not cross an observable effect or speculate either arm.
  bool fuse_branches() {
    if (m.blocks_.size() < 7) return false;
    const auto fx = effects();
    const Tree tree = dominator_tree();
    auto& blocks = m.blocks_;
    bool changed = false;
    std::vector<bool> pinned(m.insts_.size());
    const auto join = [&](usize h) -> std::optional<usize> {
      const auto& t = blocks[h].term;
      if (!t || t->kind != Term::CondBr || t->cond.kind != V::Inst || t->taken == t->other) return {};
      const Block& a = at(blocks, t->taken);
      const Block& b = at(blocks, t->other);
      if (!a.phis.empty() || !b.phis.empty() || tree.preds[t->taken].size() != 1 ||
          tree.preds[t->other].size() != 1 || !a.term || a.term->kind != Term::Br || a.term != b.term ||
          at(tree.preds, a.term->taken).size() != 2) return {};
      return a.term->taken;
    };
    const auto depends = [&](u32 i) {
      bool found = false;
      for_each_operand(at(m.insts_, i).op, [&](V v) {
        if (v.kind == V::Inst && at(pinned, v.index)) found = true;
      });
      return found;
    };
    const auto fuse = [&](usize h) {
      const auto mid = join(h);
      if (!mid) return false;
      const auto end = join(*mid);
      if (!end) return false;
      const Term first = *blocks[h].term, next = *blocks[*mid].term;
      if (first.cond != next.cond) return false;
      const usize region[] = {h, first.taken, first.other, *mid, next.taken, next.other, *end};
      for (usize i = 1; i < 7; ++i) {
        if (!region[i]) return false;
        for (usize j = 0; j < i; ++j) if (region[i] == region[j]) return false;
      }
      for (usize i = 1; i < 6; ++i)
        for (const u32 id : blocks[region[i]].body)
          if (class_of(fx, id) == Effect::Writes) return false;

      // A join instruction that depends on either arm must stay after both.
      // Keep lane operations there too. Other instructions execute for the
      // same lanes at the head, even when the second branch needs them.
      Block& bridge = blocks[*mid];
      Block& tail = blocks[*end];
      for (const u32 i : bridge.phis) pinned[i] = true;
      for (const u32 i : bridge.body) pinned[i] = class_of(fx, i) == Effect::Lanes || depends(i);
      bool safe = true;
      for (const usize arm : {next.taken, next.other})
        for (const u32 i : blocks[arm].body) if (depends(i)) safe = false;
      for (const u32 i : tail.phis) {
        if (depends(i)) safe = false;
        for (const auto& edge : m.insts_[i].op.incoming)
          if (edge.second != next.taken && edge.second != next.other) safe = false;
      }
      if (safe) {
        auto& head = blocks[h].body;
        std::vector<u32> after;
        for (const u32 i : bridge.body) (pinned[i] ? after : head).push_back(i);
        tail.body.insert(tail.body.begin(), after.begin(), after.end());
        for (const u32 i : tail.phis)
          for (auto& edge : m.insts_[i].op.incoming)
            edge.second = edge.second == next.taken ? first.taken : first.other;
        tail.phis.insert(tail.phis.end(), bridge.phis.begin(), bridge.phis.end());
        const auto append = [&](usize a, usize b) {
          auto& body = blocks[a].body;
          body.insert(body.end(), blocks[b].body.begin(), blocks[b].body.end());
          blocks[a].term = Term::br(*end);
          blocks[b] = Block{{}, {}, Term::ret()};
        };
        append(first.taken, next.taken);
        append(first.other, next.other);
      }
      for (const u32 i : bridge.phis) pinned[i] = false;
      for (const u32 i : bridge.body) pinned[i] = false;
      if (safe) bridge = Block{{}, {}, Term::ret()};
      return safe;
    };
    // Only predecessor counts are consulted. Each surviving block keeps
    // its incoming edge count, including the final join of a fused pair.
    for (const usize h : tree.order)
      while (fuse(h)) changed = true;
    return changed;
  }

  // A guard can occur with many different fallback values in a reduced
  // decision diagram. Factor a ? (b ? x : y) : y into (a ? b : false) ? x : y.
  // The inner predicate stays masked on lanes where it was not evaluated.
  // Restrict the rewrite to a single-use select in this block so its entire
  // cost goes away, even if no other guard happens to share the predicate.
  bool share_guards() {
    std::vector<u32> uses(m.insts_.size(), 0);
    const auto note = [&](V v) {
      if (v.kind == V::Inst) ++at(uses, v.index);
    };
    for (const auto& block : m.blocks_) {
      for (const u32 i : block.phis) for_each_operand(at(m.insts_, i).op, note);
      for (const u32 i : block.body) for_each_operand(at(m.insts_, i).op, note);
      if (block.term && block.term->kind == Term::CondBr) note(block.term->cond);
    }
    bool changed = false;
    std::vector<usize> owner(uses.size(), kNoBlock);
    for (usize b = 0; b < m.blocks_.size(); ++b) {
      auto& body = m.blocks_[b].body;
      std::vector<u32> original;
      original.swap(body);
      body.reserve(original.size());
      for (const u32 i : original) {
        const auto factor = [&](bool on_true) {
          const Op& outer = at(m.insts_, i).op;
          const V child = on_true ? outer.b : outer.c;
          const V common = on_true ? outer.c : outer.b;
          if (child.kind != V::Inst || child.index >= uses.size() ||
              owner[child.index] != b || uses[child.index] != 1) return false;
          const Op& inner = m.insts_[child.index].op;
          if (inner.kind != Op::Select || (common != inner.b && common != inner.c)) return false;
          const V x = inner.b, y = inner.c, test = inner.a, gate = outer.a;
          const V fallback = m.bool_const(common == x);
          const V pred = on_true ? m.select(b, gate, test, fallback) : m.select(b, gate, fallback, test);
          // select can grow insts_, so acquire references again here.
          Op& result = m.insts_[i].op;
          result.a = pred;
          result.b = x;
          result.c = y;
          return true;
        };
        if (at(m.insts_, i).op.kind == Op::Select && (factor(true) || factor(false))) changed = true;
        body.push_back(i);
        owner[i] = b;
      }
    }
    return changed;
  }

  // For normal constant K, (x == 0 ? +0 : x*K) differs from x*K
  // only in the sign of zero. Require every user to ignore that sign.
  // A second multiply qualifies only if its sole use selects +0 when
  // the first result is zero, even when its other operand is NaN or Inf.
  void simplify_zero_pairs(bool scaled, bool saturate) {
    const auto op_of = [&](V v) -> const Op* {
      return v.kind == V::Inst ? &at(m.insts_, v.index).op : nullptr;
    };
    const auto float_bits = [&](V v) -> std::optional<u32> {
      if (v.kind != V::Const) return std::nullopt;
      const auto& [ty, k] = at(m.consts_, v.index);
      if (k.kind != Const::Float || at(m.types_, ty.id).kind != TypeDef::Float) return std::nullopt;
      return static_cast<u32>(k.value);
    };
    const auto tests_zero = [&](V test, V x) {
      const Op* o = op_of(test);
      return o && o->kind == Op::Cmp && o->code == pred::kOeq &&
             ((o->a == x && float_bits(o->b) == 0u) || (o->b == x && float_bits(o->a) == 0u));
    };
    const auto mul = [](const Op& o) { return o.kind == Op::Bin && o.code == static_cast<u32>(Bin::Mul); };
    // Integer conversions produce finite values and map integer zero to +0.
    // Positive normal scales preserve this sign even if the integer is signed.
    const auto converted = [&](V v, bool allow_signed) {
      const Op* op = op_of(v);
      return op && op->kind == Op::Cast &&
             (op->code == static_cast<u32>(Cast::UiToFp) ||
              (allow_signed && op->code == static_cast<u32>(Cast::SiToFp))) &&
             int_bits(type_of(op->a)) == 32u && at(m.types_, type_of(v).id).kind == TypeDef::Float;
    };
    // Bound every leaf to [0, 2^32] with no negative zero. Only multiply
    // by constants <= 1 here so no intermediate can overflow to infinity.
    const auto unit = [&](V v) {
      const auto bits = float_bits(v);
      return bits && *bits >= 0x00800000u && *bits <= 0x3f800000u;
    };
    const auto bounded = [&](auto&& self, V v, unsigned depth) -> bool {
      if (converted(v, false) || unit(v) || float_bits(v) == 0u) return true;
      const Op* op = op_of(v);
      if (!depth || !op) return false;
      if (op->kind == Op::Select)
        return self(self, op->b, depth - 1) && self(self, op->c, depth - 1);
      return mul(*op) && ((unit(op->a) && self(self, op->b, depth - 1)) ||
                          (unit(op->b) && self(self, op->a, depth - 1)));
    };
    struct Use { u32 count = 0, last = 0; bool candidate = false, exact = false, clamped = false; };
    std::vector<Use> uses(m.insts_.size());
    for (const Block& b : m.blocks_) {
      const auto scan = [&](u32 i) {
        const Op& o = at(m.insts_, i).op;
        for_each_operand(o, [&](V v) {
          if (v.kind != V::Inst) return;
          Use& u = at(uses, v.index);
          ++u.count;
          u.last = i;
        });
        if (o.kind != Op::Select || float_bits(o.b) != 0u) return;
        const Op* product = op_of(o.c);
        if (!product || !mul(*product)) return;
        const auto matches = [&](V k, V x) {
          const u32 exp = float_bits(k).value_or(0) & 0x7f800000u;
          return exp != 0 && exp != 0x7f800000u && tests_zero(o.a, x);
        };
        uses[i].candidate = matches(product->a, product->b) || matches(product->b, product->a);
        if (!scaled && !saturate) return;
        const V x = product->a, y = product->b;
        const auto scaled_int = [&](V k, V v) {
          return matches(k, v) && *float_bits(k) < 0x7f800000u && converted(v, true);
        };
        const auto both = [&](V test) {
          const Op* z = op_of(test);
          return z && z->kind == Op::Bin && z->code == static_cast<u32>(Bin::Or) &&
                 ((tests_zero(z->a, x) && tests_zero(z->b, y)) ||
                  (tests_zero(z->a, y) && tests_zero(z->b, x)));
        };
        // If either input is zero, the unguarded product is signed zero
        // or NaN. NVIDIA saturate returns +0 in all three cases. Only
        // bypass the select at that use, since other users can see bits.
        uses[i].clamped = saturate && (uses[i].candidate || both(o.a));
        if (!scaled) return;
        uses[i].exact = scaled_int(x, y) || scaled_int(y, x) ||
                        ((both(o.a) || tests_zero(o.a, x) || tests_zero(o.a, y)) &&
                         bounded(bounded, x, 3) && bounded(bounded, y, 3));
      };
      for (u32 i : b.phis) scan(i);
      for (u32 i : b.body) scan(i);
    }
    for (const Block& b : m.blocks_) {
      const auto check = [&](u32 i) {
        const Op& o = at(m.insts_, i).op;
        if (o.kind == Op::Cmp) return;
        if (o.kind == Op::Cast && (o.code == static_cast<u32>(Cast::FpToUi) ||
                                   o.code == static_cast<u32>(Cast::FpToSi))) return;
        for_each_operand(o, [&](V v) {
          if (v.kind != V::Inst || !at(uses, v.index).candidate) return;
          if (mul(o) && uses[i].count == 1) {
            const Op& next = at(m.insts_, uses[i].last).op;
            if (next.kind == Op::Select && next.c == V::inst(i) && float_bits(next.b) == 0u) {
              const Op* guard = op_of(next.a);
              // Require an OR so the retained guard cannot itself be a candidate.
              if (guard && guard->kind == Op::Bin && guard->code == static_cast<u32>(Bin::Or) &&
                  (tests_zero(guard->a, v) || tests_zero(guard->b, v))) return;
            }
          }
          uses[v.index].candidate = false;
        });
      };
      for (u32 i : b.phis) check(i);
      for (u32 i : b.body) check(i);
    }
    for (const Block& b : m.blocks_) {
      for (u32 i : b.body) {
        Op& op = at(m.insts_, i).op;
        if (saturate && op.kind == Op::Call && op.args.size() == 2 &&
            op.args[1].kind == V::Inst && at(uses, op.args[1].index).clamped &&
            at(m.funcs_, op.code).name == "dx.op.unary.f32" && m.int_value(op.args[0]) == 7) {
          op.args[1] = at(m.insts_, op.args[1].index).op.c;
        }
        map_operands(op, [&](V& v) {
          if (v.kind == V::Inst && (at(uses, v.index).candidate || at(uses, v.index).exact))
            v = at(m.insts_, v.index).op.c;
        });
      }
    }
  }

  // Conservative unsigned upper bound and guaranteed alignment, in
  // powers of two capped at dword alignment. Never infer a small maximum
  // from a wrapped product. Unknown inputs still gain bounds from masks.
  struct Range { u64 high = 0xffff'ffffu; unsigned zeros = 0; };

  Range address_range(V v, unsigned depth = 0, const std::map<V, u64>* counters = nullptr) const {
    constexpr u64 top = 0xffff'ffffu;
    if (const auto k = int_k(v); k && k->first == 32) {
      const u64 n = k->second;
      return {n, (n & 1) ? 0u : (n & 2) ? 1u : 2u};
    }
    if (v.kind != V::Inst || depth >= 9) return {};
    if (counters) {
      if (const auto hit = counters->find(v); hit != counters->end()) return {hit->second, 0};
    }
    const Inst& inst = at(m.insts_, v.index);
    const Op& o = inst.op;
    if (o.kind != Op::Bin || int_bits(inst.ty) != 32u) return {};
    const Range a = address_range(o.a, depth + 1, counters);
    const Range b = address_range(o.b, depth + 1, counters);
    switch (static_cast<Bin>(o.code)) {
      case Bin::Add: return {std::min(top, a.high + b.high), std::min(a.zeros, b.zeros)};
      case Bin::Mul: return {std::min(top, a.high * b.high), std::min(2u, a.zeros + b.zeros)};
      case Bin::And: return {std::min(a.high, b.high), std::max(a.zeros, b.zeros)};
      case Bin::LShr:
      case Bin::Shl: {
        const auto amount = int_k(o.b);
        if (!amount || amount->second >= 32) return {};
        const auto n = static_cast<unsigned>(amount->second);
        if (static_cast<Bin>(o.code) == Bin::LShr)
          return {a.high >> n, a.zeros > n ? a.zeros - n : 0u};
        return {std::min(top, a.high << n), std::min(2u, a.zeros + n)};
      }
      default: return {};
    }
  }

  // Combine adjacent raw SRV reads after address CSE. An entire span
  // stays in one block and one memory epoch. A load keeps its original
  // first address, alignment and clamp. No speculative gap reads.
  bool read_spans() {
    if (m.views_.empty()) return false;
    constexpr u64 limit = 0x7fff'0000u;
#ifdef LARP_OPT_HAS_SHADER_H
    static_assert(limit == shader::kConstantsReach);
#endif
    const auto fx = effects();
    const auto op = [&](V v) -> const Op* { return v.kind == V::Inst ? &at(m.insts_, v.index).op : nullptr; };
    const auto named = [&](const Op& o, std::string_view name) {
      return o.kind == Op::Call && at(m.funcs_, o.code).name == name;
    };
    const auto number = [&](V v, u32 n) {
      auto k0 = int_k(v);
      return k0 && k0->second == n;
    };
    // A loop can carry separate trip and record counters. Both must
    // start at zero and advance by one on the same incoming edges.
    std::map<V, u64> counters;
    for (usize h = 0; h < m.blocks_.size(); ++h) {
      std::map<std::pair<usize, usize>, std::vector<std::pair<V, V>>> groups;
      for (u32 i : m.blocks_[h].phis) {
        const auto& inputs = m.insts_[i].op.incoming;
        if (inputs.size() != 2 || int_bits(m.insts_[i].ty) != 32u) continue;
        const usize initial = number(inputs[0].first, 0) ? 0 : 1;
        const auto [zero, entry] = inputs[initial];
        const auto [step, latch] = inputs[1 - initial];
        if (!number(zero, 0) || entry == latch) continue;
        const Op* inc = op(step);
        if (!inc || inc->kind != Op::Bin || inc->code != static_cast<u32>(Bin::Add) ||
            inc->a != V::inst(i) || !number(inc->b, 1)) continue;
        groups[{entry, latch}].emplace_back(V::inst(i), step);
      }
      for (const auto& [edge, vars] : groups) {
        const auto& term = at(m.blocks_, edge.second).term;
        if (!term || term->kind != Term::CondBr || term->other != h || term->taken == h) continue;
        // Other exits can only shorten the loop. The back edge must
        // imply next < cap, so the current index is at most cap - 1.
        const auto check = [&](V test) {
          const Op* cmp = op(test);
          if (!cmp || cmp->kind != Op::Cmp || cmp->code != pred::kIuge) return;
          const auto cap = int_k(cmp->b);
          if (!cap || cap->first != 32 || !cap->second || cap->second > 65536) return;
          if (std::ranges::none_of(vars, [&](auto var) { return var.second == cmp->a; })) return;
          for (auto var : vars) counters[var.first] = cap->second - 1;
        };
        const Op* gate = op(term->cond);
        if (gate && gate->kind == Op::Bin && gate->code == static_cast<u32>(Bin::Or)) {
          check(gate->a);
          check(gate->b);
        } else {
          check(term->cond);
        }
      }
    }
    struct Source {
      V base, bias;
      u32 offset;
    };
    std::map<V, Source> sources;
    for (auto [address, offset, bias] : m.views_) {
      // Recover base + constant from the original, unshifted offset.
      // Bound the sum in 64 bits before narrowing. A high negative
      // displacement or a possible modulo wrap cannot participate.
      if (address.kind != V::Inst) continue;
      V root = offset;
      u64 delta = 0;
      for (unsigned depth = 0; depth < 8; ++depth) {
        const Op* a = op(root);
        if (!a || a->kind != Op::Bin || a->code != static_cast<u32>(Bin::Add)) break;
        const auto k0 = int_k(a->b);
        if (!k0 || k0->first != 32) break;
        delta += k0->second;
        root = a->a;
      }
      const Range range = address_range(root, 0, &counters);
      if (range.zeros < 2 || (delta & 3) || range.high + delta > limit) continue;
      sources.emplace(address, Source{root, bias, static_cast<u32>(delta)});
    }
    m.views_.clear();
    if (sources.empty()) return false;
    // Every consumer of a changed load must be accounted for, including
    // status extracts, phi inputs and references from successor blocks.
    struct Use {
      u32 count = 0, user = 0;
    };
    std::vector<Use> uses(m.insts_.size());
    for (const auto& block : m.blocks_) {
      const auto note = [&](u32 i) {
        for_each_operand(m.insts_[i].op, [&](V v) {
          if (v.kind != V::Inst) return;
          ++uses[v.index].count;
          uses[v.index].user = i;
        });
      };
      for (u32 i : block.phis) note(i);
      for (u32 i : block.body) note(i);
    }
    bool changed = false;
    for (const auto& block : m.blocks_) {
      // The expected next address indexes the earliest still-open read.
      using Key = std::tuple<V, V, V, u32>;
      struct Span {
        u32 first, width;
      };
      std::map<Key, Span> next;
      for (u32 i : block.body) {
        const Op& read = m.insts_[i].op;
        if (has_effect(fx, i)) {
          next.clear();
          continue;
        }
        if (!named(read, "dx.op.rawBufferLoad.f32") || read.args.size() != 6 || !number(read.args[4], 1) ||
            !number(read.args[5], 4) || uses[i].count != 1)
          continue;
        Op& extract = m.insts_[uses[i].user].op;
        if (extract.kind != Op::Extract || extract.code != 0 || extract.a != V::inst(i)) continue;
        const V handle = read.args[1];
        const Op* ann = op(handle);
        if (!ann || !named(*ann, "dx.op.annotateHandle") || ann->args.size() != 3 || ann->args[2].kind != V::Const)
          continue;
        const auto& props = m.consts_[ann->args[2].index].second.fields;
        if (props.size() != 2 || !number(V::constant(props[0]), 11)) continue;
        const Op* clamp = op(read.args[2]);
        if (!clamp || !named(*clamp, "dx.op.binary.i32") || clamp->args.size() != 3 || !number(clamp->args[0], 40) ||
            !number(clamp->args[2], 0x7fff'ffc0u))
          continue;
        const auto found = sources.find(clamp->args[1]);
        if (found == sources.end()) continue;
        const auto [base, bias, off] = found->second;
        // The bias is at most kConstantsReach, so no addition can
        // carry. An ordinary SRV starts <=15 bytes early. The only
        // larger bias belongs to the heap view, which ends before the
        // clamp. A word crossing that clamp therefore reads zero both
        // ways (raw SRV out-of-bounds is per 32-bit component).
        Span span{i, 1};
        if (auto it = next.find({handle, base, bias, off}); it != next.end()) {
          span = it->second;
          next.erase(it);
          auto& head = m.insts_[span.first].op;
          extract.a = V::inst(span.first);
          extract.code = span.width++;
          head.args[4] = m.i8_const(static_cast<u8>((1u << span.width) - 1u));
          changed = true;
        }
        if (span.width < 4) next.try_emplace(Key{handle, base, bias, off + 4}, span);
      }
    }
    return changed;
  }

  // Widen only runs of live single-use reads from one original instruction.
  // No operation with side effects occurs between its generated words.
  // An ordinary raw view shifts by at most 15 bytes, so even the final
  // address stays below the clamp. A heap view adds at most 0x7fff0000:
  // the sum cannot wrap and every byte at or beyond the clamp is outside
  // that SRV. Raw SRV loads return zero independently per missing dword.
  bool widen_smem() {
    if (m.smem_.empty()) return false;
    constexpr u64 limit = 0x7fff'0000u;
#ifdef LARP_OPT_HAS_SHADER_H
    static_assert(limit == shader::kConstantsReach);
#endif
    std::vector<usize> owner(m.insts_.size(), kNoBlock);
    std::vector<u32> uses(m.insts_.size());
    const auto note = [&](V v) { if (v.kind == V::Inst) ++at(uses, v.index); };
    for (usize b = 0; b < m.blocks_.size(); ++b) {
      const auto& block = m.blocks_[b];
      for (u32 i : block.phis) for_each_operand(at(m.insts_, i).op, note);
      for (u32 i : block.body) {
        at(owner, i) = b;
        for_each_operand(at(m.insts_, i).op, note);
      }
      if (block.term && block.term->kind == Term::CondBr) note(block.term->cond);
    }
    bool changed = false;
    usize start = 0;
    Range range;
    for (usize i = 0; i < m.smem_.size(); ++i) {
      const auto& word = m.smem_[i];
      if (word.lane == 0) {
        range = address_range(word.base);
        start = i;
      }
      if (range.zeros < 2 || range.high + 4ull * word.lane > limit ||
          word.load.kind != V::Inst || word.value.kind != V::Inst) {
        start = i + 1;
        continue;
      }
      const auto slot = at(owner, word.load.index);
      Op& extract = at(m.insts_, word.value.index).op;
      const Op& read = at(m.insts_, word.load.index).op;
      if (slot == kNoBlock || at(owner, word.value.index) != slot || uses[word.load.index] != 1 ||
          extract.kind != Op::Extract || extract.a != word.load || extract.code != 0 ||
          read.kind != Op::Call || read.args.size() != 6 || m.int_value(read.args[4]) != 1) {
        start = i + 1;
        continue;
      }
      if (start == i) continue;
      const auto& first = m.smem_[start];
      Op& head = at(m.insts_, first.load.index).op;
      const u32 lane = static_cast<u32>(i - start);
      if (lane >= 4 || first.lane + lane != word.lane || first.base != word.base ||
          owner[first.load.index] != slot || head.args[1] != read.args[1]) {
        start = i;
        continue;
      }
      head.args[4] = m.i8_const(static_cast<u8>((2u << lane) - 1));
      extract.a = first.load;
      extract.code = lane;
      changed = true;
    }
    m.smem_.clear();
    return changed;
  }

  // A loop header with an unconditional incoming edge from its immediate
  // dominator executes on every visit to that predecessor. Only lift reads
  // from the host's immutable tables and their lane-local arithmetic.
  // Never move wave operations, mutable views or calls through heap handles.
  bool lift_loop_tables() {
    const Tree tree = dominator_tree();
    const auto ff = fixed_funcs();
    std::vector<usize> owner(m.insts_.size(), kNoBlock);
    for (usize b : tree.order) {
      for (u32 i : m.blocks_[b].phis) owner[i] = b;
      for (u32 i : m.blocks_[b].body) owner[i] = b;
    }
    bool changed = false;
    std::vector<u32> lift;
    // Inner loops first, so an outer header can lift the same chain again.
    for (usize n = tree.order.size(); n > 0; --n) {
      const usize pre = tree.order[n - 1];
      Block& before = m.blocks_[pre];
      if (!before.term || before.term->kind != Term::Br) continue;
      const usize h = before.term->taken;
      if (tree.preds[h].size() < 2 ||
          std::find(tree.children[pre].begin(), tree.children[pre].end(), h) == tree.children[pre].end())
        continue;
      auto& body = m.blocks_[h].body;
      lift.clear();
      bool table = false;
      for (u32 i : body) {
        const Op& op = m.insts_[i].op;
        // In SSA a definition outside the header used by a non-phi in
        // the header already dominates the preheader. Header phis stay.
        bool invariant = true;
        for_each_operand(op, [&](V v) {
          if (v.kind == V::Inst && at(owner, v.index) == h) invariant = false;
        });
        if (!invariant) continue;
        if (op.kind == Op::Call) {
          if (fixed_read(i, false, ff)) {
            table = true;
          } else if (at(m.funcs_, op.code).name != "dx.op.binary.i32") {
            continue;
          }
        } else if (op.kind != Op::Bin && op.kind != Op::Cast && op.kind != Op::Cmp &&
                   op.kind != Op::Select && op.kind != Op::Extract) {
          continue;
        }
        owner[i] = pre;
        lift.push_back(i);
      }
      if (!table) {
        for (u32 i : lift) owner[i] = h;
        continue;
      }
      before.body.insert(before.body.end(), lift.begin(), lift.end());
      std::erase_if(body, [&](u32 i) { return owner[i] != h; });
      changed = true;
    }
    return changed;
  }

  // A static proxy for register pressure. Count distinct SSA values live
  // on entry to each block, following phi operands on their incoming edges.
  // Propagate one value at a time so we need no blocks-by-values matrix.
  struct LiveCost { usize peak = 0, total = 0; };

  std::optional<LiveCost> live_cost(const Tree& tree, const std::vector<usize>& owner) const {
    struct Edge { usize block, next; };
    std::vector<Edge> edges;
    std::vector<usize> head(m.insts_.size(), kNoBlock);
    std::vector<u32> alias(m.insts_.size());
    for (usize b : tree.order) {
      const Block& block = m.blocks_[b];
      for (u32 id : block.phis) alias[id] = id;
      for (u32 id : block.body) {
        const Op& op = m.insts_[id].op;
        alias[id] = op.kind == Op::Cast && op.code == static_cast<u32>(Cast::Bitcast) &&
                    op.a.kind == V::Inst ? at(alias, op.a.index) : id;
      }
    }
    const auto note = [&](V v, usize b) {
      if (v.kind != V::Inst) return;
      const u32 id = at(alias, v.index);
      if (owner[id] == b) return;
      edges.push_back({b, head[id]});
      head[id] = edges.size() - 1;
    };
    for (usize b : tree.order) {
      const auto& block = m.blocks_[b];
      for (u32 id : block.phis)
        for (const auto& [v, pred] : m.insts_[id].op.incoming) note(v, pred);
      for (u32 id : block.body)
        for_each_operand(m.insts_[id].op, [&](V v) { note(v, owner[id]); });
      if (block.term && block.term->kind == Term::CondBr) note(block.term->cond, b);
    }
    LiveCost cost;
    std::vector<usize> seen(m.blocks_.size(), kNoBlock), live(m.blocks_.size()), todo;
    for (usize id = 0; id < head.size(); ++id) {
      for (usize e = head[id]; e != kNoBlock; e = edges[e].next) todo.push_back(edges[e].block);
      while (!todo.empty()) {
        const usize b = todo.back();
        todo.pop_back();
        if (b == owner[id] || at(seen, b) == id) continue;
        seen[b] = id;
        cost.peak = std::max(cost.peak, ++live[b]);
        // Fall back to the original layout on pathological control flow.
        if (++cost.total > 4'000'000) return std::nullopt;
        for (usize pred : tree.preds[b]) todo.push_back(pred);
      }
    }
    return cost;
  }

  // Schedule computations at the nearest common dominator of their uses.
  // Work backwards so a chain follows its consumers. Never duplicate a
  // definition, change which lanes participate in a wave operation or
  // move a read across a possible write to its buffer.
  void defer_values() {
    if (m.blocks_.size() < 2) return;
    const Tree tree = dominator_tree();
    const usize size = m.blocks_.size();
    std::vector<usize> parent(size, 0), depth(size, 0), rank(size, 0);
    for (usize i = 0; i < tree.order.size(); ++i) {
      const usize b = tree.order[i];
      rank[b] = i;
      for (usize child : tree.children[b]) {
        parent[child] = b;
        depth[child] = depth[b] + 1;
      }
    }
    // Intervals spanned by backwards edges cover every cycle, including
    // irreducible ones. Never start or finish a move inside such a region.
    std::vector<bool> cyclic(size);
    usize end = 0;
    for (usize b : tree.order) {
      for (usize p : tree.preds[b])
        if (rank[p] >= rank[b]) end = std::max(end, rank[p] + 1);
      cyclic[b] = rank[b] < end;
    }
    const auto common = [&](usize a, usize b) {
      if (a == kNoBlock) return b;
      while (a != b) {
        if (depth[a] >= depth[b]) a = parent[a];
        else b = parent[b];
      }
      return a;
    };
    const auto ff = fixed_funcs();
    const bool readonly = !stores_to_buffers();
    const auto eligible = [&](u32 id) {
      const Op& o = at(m.insts_, id).op;
      if (o.kind != Op::Call)
        return o.kind == Op::Bin || o.kind == Op::Cast || o.kind == Op::Extract ||
               o.kind == Op::Cmp || o.kind == Op::Select;
      if (fixed_read(id, readonly, ff)) return true;
      const std::string_view name = at(m.funcs_, o.code).name;
      if (name == "dx.op.unary.f32" && !o.args.empty()) {
        // Whitelist arithmetic only. Derivatives share this declaration.
        const auto op = m.int_value(o.args[0]);
        return op && *op >= 6 && *op <= 29;
      }
      return name == "dx.op.binary.i32" || name == "dx.op.binary.f32" ||
             name == "dx.op.tertiary.f32" || name == "dx.op.legacyF16ToF32" ||
             name == "dx.op.legacyF32ToF16";
    };
    std::vector<usize> use(m.insts_.size(), kNoBlock);
    std::vector<bool> pinned(m.insts_.size());
    std::vector<std::vector<u32>> incoming(size);
    std::vector<usize> original(m.insts_.size(), kNoBlock);
    for (usize b : tree.order) {
      for (u32 id : m.blocks_[b].phis) original[id] = b;
      for (u32 id : m.blocks_[b].body) original[id] = b;
      const auto& block = m.blocks_[b];
      // Edge uses, possibly from a backedge, stay at their original sites.
      for (u32 i : block.phis)
        for_each_operand(at(m.insts_, i).op, [&](V v) {
          if (v.kind == V::Inst) at(pinned, v.index) = true;
        });
      if (block.term && block.term->kind == Term::CondBr && block.term->cond.kind == V::Inst)
        at(pinned, block.term->cond.index) = true;
    }
    for (auto it = tree.order.rbegin(); it != tree.order.rend(); ++it) {
      const usize b = *it;
      auto& body = m.blocks_[b].body;
      for (auto pos = body.rbegin(); pos != body.rend(); ++pos) {
        const u32 id = *pos;
        usize dest = use[id];
        if (dest == kNoBlock || dest == b || pinned[id] || cyclic[b] || cyclic[dest] ||
            common(b, dest) != b || !eligible(id)) dest = b;
        if (dest != b) incoming[dest].push_back(id);
        use[id] = dest;
        for_each_operand(at(m.insts_, id).op, [&](V v) {
          if (v.kind == V::Inst) at(use, v.index) = common(at(use, v.index), dest);
        });
      }
    }
    for (usize b : tree.order)
      for (u32 id : m.blocks_[b].phis) use[id] = b;
    if (use == original) return;
    const auto before = live_cost(tree, original);
    if (!before) return;
    const auto after = live_cost(tree, use);
    if (!after || after->peak > before->peak || after->total > before->total) return;
    // Producers in earlier blocks are visited after their consumers.
    // Restore definition order before the destination's original body.
    for (usize b : tree.order) {
      std::erase_if(m.blocks_[b].body, [&](u32 id) { return use[id] != b; });
      const auto& moved = incoming[b];
      if (!moved.empty()) m.blocks_[b].body.insert(m.blocks_[b].body.begin(), moved.rbegin(), moved.rend());
    }
  }

  // Runs the clean-up passes named in `passes`.
  // A mesh with a packed count and a contiguous prefix of emitting lanes
  // can omit both its degenerate tail and the initial zero-index writes.
  // Keep all vertices. An index can reference any of the 128 slots.
  bool live_mesh() {
    const auto& blocks = m.blocks_;
    const auto& ins = m.insts_;
    auto op = [&](V v) -> const Op* { return v.kind == V::Inst ? &ins[v.index].op : nullptr; };
    auto literal = [&](V v, u32 x) {
      const auto n = int_k(v);
      return n && n->second == x;
    };
    auto name = [&](const Op& o) -> std::string_view {
      return o.kind == Op::Call ? m.funcs_[o.code].name : std::string_view{};
    };
    auto bin = [](const Op& o, Bin code) { return o.kind == Op::Bin && o.code == static_cast<u32>(code); };
    const usize n = blocks.size();
    if (!n || n > 2048) return false;
    std::vector<usize> degree(n);
    std::vector<usize> owner(ins.size(), n);
    const auto live = reached();
    std::vector<u32> exports, counts;
    for (usize b = 0; b < n; ++b) {
      if (!live[b]) continue;
      for (usize s : successors(blocks[b].term)) ++degree[s];
      for (u32 i : blocks[b].phis) owner[i] = b;
      for (u32 i : blocks[b].body) {
        owner[i] = b;
        const auto fn = name(ins[i].op);
        if (fn == "dx.op.emitIndices") exports.push_back(i);
        if (fn == "dx.op.setMeshOutputCounts") counts.push_back(i);
        if (fn.starts_with("dx.op.storePrimitiveOutput")) return false;
      }
    }
    if (counts.size() != 1 || exports.size() != 3 || degree[0]) return false;
    const u32 set = counts.front(), init = exports.front();
    if (owner[set] || owner[init]) return false;
    const auto& args = ins[set].op.args;
    const auto& zero = ins[init].op.args;
    if (args.size() != 3 || !literal(args[1], 128) || !literal(args[2], 128) || zero.size() != 5 ||
        !literal(zero[2], 0) || !literal(zero[3], 0) || !literal(zero[4], 0))
      return false;
    const V flat = zero[1];
    if (!op(flat) || owner[flat.index] || name(*op(flat)) != "dx.op.flattenedThreadIdInGroup.i32") return false;
    for (u32 i : exports)
      if (ins[i].op.args.size() != 5 || ins[i].op.args[1] != flat) return false;

    // Reject reachable loops. Ignore pruned edges. A unique unconditional prefix
    // (possibly containing uniform diamonds) must produce the count.
    std::vector<usize> order{0};
    for (usize j = 0; j < order.size(); ++j)
      for (usize s : successors(blocks[order[j]].term))
        if (--degree[s] == 0) order.push_back(s);
    if (order.size() != static_cast<usize>(std::ranges::count(live, true))) return false;

    auto bounded = [&](V v) {
      const Op* add = op(v);
      if (!add || !bin(*add, Bin::Add) || !literal(add->b, 1) || int_bits(type_of(v)) != 32u) return false;
      const Op* a = op(add->a);
      return a && bin(*a, Bin::And) && literal(a->b, 127);
    };

    // Prove false even across wave reads. Only propagate a wave scalar
    // when its input is a known constant in every lane.
    using Known = std::optional<u32>;
    auto constant = [&](auto&& self, V v, int depth) -> Known {
      if (auto k0 = int_k(v); k0 && k0->first <= 32) return static_cast<u32>(k0->second);
      const Op* a = op(v);
      if (!a || !depth) return {};
      if (a->kind == Op::Cmp) {
        if (a->code == pred::kEq && literal(a->b, 0) && bounded(a->a)) return 0;
        if (a->code == pred::kIult && literal(a->a, 128) && bounded(a->b)) return 0;
      }
      if (name(*a) == "dx.op.waveReadLaneFirst.i32") return self(self, a->args[1], depth - 1);
      if (a->kind != Op::Cmp && a->kind != Op::Select && a->kind != Op::Bin) return {};
      const auto x = self(self, a->a, depth - 1);
      if (!x) return {};
      if (a->kind == Op::Select) return self(self, *x ? a->b : a->c, depth - 1);
      const auto y = self(self, a->b, depth - 1);
      if (!y) return {};
      if (bin(*a, Bin::Or)) return *x | *y;
      if (bin(*a, Bin::And)) return *x & *y;
      if (a->kind == Op::Cmp && a->code == pred::kEq) return *x == *y;
      return {};
    };
    V guard{}, invalid{}, count{}, lane{};
    usize gate = n;
    for (usize b : order) {
      const auto& t = blocks[b].term;
      if (!t || t->kind != Term::CondBr) continue;
      const Op* sel = op(t->cond);
      if (!sel || sel->kind != Op::Select || !literal(sel->c, 1)) continue;
      const Op* cmp = op(sel->a);
      if (!cmp || cmp->kind != Op::Cmp || cmp->code != pred::kIugt || !bounded(cmp->a)) continue;
      if (owner[exports[1]] != t->other && owner[exports[2]] != t->other) continue;
      if (constant(constant, sel->b, 12) != 0u) return false;
      guard = t->cond;
      invalid = sel->b;
      count = cmp->a;
      lane = cmp->b;
      gate = b;
    }
    if (gate == n || !op(invalid)) return false;

    // Evaluate the integer lane expression over the entire domain. This
    // covers split 64-lane population counts without assuming a wave size.
    auto eval = [&](auto&& self, V v, u32 tid, int& fuel) -> Known {
      if (--fuel < 0) return {};
      if (v == flat) return tid;
      if (auto x = int_k(v); x && x->first <= 32) return static_cast<u32>(x->second);
      const auto* a = op(v);
      if (!a) return {};
      if (name(*a) == "dx.op.unaryBits.i32" && literal(a->args[0], 31)) {
        if (auto x = self(self, a->args[1], tid, fuel)) return static_cast<u32>(std::popcount(*x));
        return {};
      }
      if (a->kind != Op::Bin && a->kind != Op::Select && a->kind != Op::Cmp) return {};
      const auto x = self(self, a->a, tid, fuel);
      if (!x) return {};
      if (a->kind == Op::Select) return self(self, *x ? a->b : a->c, tid, fuel);
      if (int_bits(type_of(a->a)) != 32u) return {};
      const auto y = self(self, a->b, tid, fuel);
      if (!y) return {};
      if (bin(*a, Bin::And)) return *x & *y;
      if (bin(*a, Bin::Add)) return *x + *y;
      if (bin(*a, Bin::Sub)) return *x - *y;
      if (bin(*a, Bin::LShr) && *y < 32) return *x >> *y;
      if (bin(*a, Bin::Shl) && *y < 32) return *x << *y;
      if (a->kind == Op::Cmp && a->code == pred::kIuge) return *x >= *y;
      if (a->kind == Op::Cmp && a->code == pred::kIult) return *x < *y;
      return {};
    };
    for (u32 tid = 0; tid < 128; ++tid) {
      int fuel = 192;
      if (eval(eval, lane, tid, fuel) != tid) return false;
    }

    const V packed = op(count)->a;
    const usize place = owner[packed.index];
    if (place == n) return false;
    std::vector<bool> uniform(ins.size());
    auto same = [&](V v) {
      return v.kind == V::Const ? m.consts_[v.index].second.kind != Const::Undef
                                : v.kind == V::Inst && uniform[v.index];
    };
    auto invariant = [&](const Op& a) {
      if (a.kind == Op::Bin || a.kind == Op::Cmp) return same(a.a) && same(a.b);
      if (a.kind == Op::Cast || a.kind == Op::Extract) return same(a.a);
      if (a.kind == Op::Select) return same(a.a) && same(a.b) && same(a.c);
      if (a.kind == Op::Phi) return std::ranges::all_of(a.incoming, [&](auto p) { return same(p.first); });
      const auto fn = name(a);
      if (fn == "dx.op.rawBufferLoad.f32" || fn == "dx.op.bufferLoad.f32") {
        // Only plain SRV raw/typed loads with the unused offset.
        const auto* handle = op(a.args[1]);
        if (!handle || name(*handle) != "dx.op.annotateHandle" || handle->args[2].kind != V::Const) return false;
        const auto& props = m.consts_[handle->args[2].index].second.fields;
        if (props.size() != 2 || !literal(V::constant(props[0]), fn == "dx.op.rawBufferLoad.f32" ? 11u : 10u))
          return false;
        if (a.args[3].kind != V::Const || m.consts_[a.args[3].index].second.kind != Const::Undef) return false;
        for (usize j = 0; j < a.args.size(); ++j)
          if (j != 3 && !same(a.args[j])) return false;
        return true;
      }
      if (fn != "dx.op.groupId.i32" && fn != "dx.op.binary.i32" && fn != "dx.op.createHandleFromBinding" &&
          fn != "dx.op.createHandleFromHeap" && fn != "dx.op.annotateHandle" && fn != "dx.op.cbufferLoadLegacy.i32" &&
          fn != "dx.op.waveReadLaneFirst.i32")
        return false;
      return std::ranges::all_of(a.args, same);
    };
    for (usize b : order) {
      for (u32 i : blocks[b].phis) uniform[i] = invariant(ins[i].op);
      for (u32 i : blocks[b].body) uniform[i] = invariant(ins[i].op);
      if (b == place) break;
      const auto& t = blocks[b].term;
      if (!t || t->kind == Term::Ret || (t->kind == Term::CondBr && !same(t->cond))) return false;
    }
    if (!same(packed)) return false;
    // The count must not already have users earlier in the insertion block.
    if (std::ranges::find(order, owner[count.index]) <= std::ranges::find(order, place)) return false;

    // Verify both domains over every possible path through the DAG.
    // State bits are before counts, after counts and after one export.
    // An unknown branch explores both successors, including early exits.
    for (bool active : {false, true}) {
      std::vector<unsigned> states(n);
      states[0] = 1;
      for (usize b : order) {
        unsigned state = states[b];
        if (!state) continue;
        for (u32 i : blocks[b].body) {
          const auto fn = name(ins[i].op);
          if (fn.starts_with("dx.op.storeVertexOutput") && (state & 1)) return false;
          if (fn == "dx.op.emitIndices" && i != init) {
            if (!active || state != 2) return false;
            state = 4;
          }
        }
        if (b == place) {
          if (state != 1) return false;
          state = 2;
        }
        const auto& t = blocks[b].term;
        if (!t || t->kind == Term::Ret) {
          if (state != (active ? 4u : 2u)) return false;
        } else if (t->kind == Term::CondBr && (t->cond == guard || t->cond == invalid)) {
          states[t->cond == guard && !active ? t->taken : t->other] |= state;
        } else {
          for (usize s : successors(t)) states[s] |= state;
        }
      }
    }

    // Hoist only the final add of one. The packed value is available at
    // the end of the uniform block, before any possible output.
    auto& entry = m.blocks_[0].body;
    std::erase(entry, init);
    std::erase(entry, set);
    std::erase(m.blocks_[owner[count.index]].body, count.index);
    auto& dst = m.blocks_[place].body;
    dst.push_back(count.index);
    dst.push_back(set);
    m.insts_[set].op.args[2] = count;
    const V no = m.bool_const(false);
    auto simplify = [&](V& v) {
      if (v == invalid)
        v = no;
      else if (v == lane)
        v = flat;
    };
    for (Block& b : m.blocks_) {
      if (b.term && b.term->kind == Term::CondBr) simplify(b.term->cond);
      for (u32 i : b.phis) map_operands(m.insts_[i].op, simplify);
      for (u32 i : b.body) map_operands(m.insts_[i].op, simplify);
    }
    return true;
  }

  void optimise(u32 passes) {
    if ((passes & kFacts) != 0) {
      passes |= opt::env_relmask_pass() | opt::g_extra_passes_for_test;
    }
    if ((passes & (kDead | kFold | kReuse)) != 0) trace::record_rule(trace::RuleId::OptDeadFoldReuse);
    if ((passes & (kFacts | kLoads | kFixed)) != 0) trace::record_rule(trace::RuleId::OptFactsLoadsFixed);
    if ((passes & (kFold | kReuse | kFacts | kLoads | kFixed)) != 0) {
      // Values merged in one round can make two joins the same in the next
      // (a loop's registers that only go round), and a branch that goes one
      // way leaves blocks with one way in.
      for (int round = 0; round < 4; ++round) {
        bool changed = merge(passes);
        if ((passes & kFold) != 0) changed |= prune();
        if (!changed) break;
      }
    }
    if ((passes & kOptFuse) && fuse_branches()) {
      for (int n = 0; n < 2 && merge(passes); ++n) {}
    }
    if ((passes & kOptGuards) && (passes & kDead) && share_guards()) {
      for (int n = 0; n < 2 && merge(passes); ++n) {}
    }
    if ((passes & kOptZeroPair) && (passes & kDead)) {
      // Lowering also writes the result back to a bitcast register.
      // Discard unused writes before checking for observable sign bits.
      drop_dead();
      simplify_zero_pairs((passes & kOptScaled) != 0, (passes & kOptSaturate) != 0);
    }
    if ((passes & kDead) != 0) drop_dead();
    if ((passes & kOptReadSpans) && (passes & kDead) && read_spans()) drop_dead();
    if ((passes & kOptDynamicSmem) && (passes & kDead) && widen_smem()) drop_dead();
    if (passes & kOptDefer) defer_values();
    if ((passes & kOptLiveMesh) && (passes & kDead) && live_mesh()) {
      prune();
      drop_dead();
    }
    if ((passes & kOptLoopTables) && lift_loop_tables()) {
      for (int n = 0; n < 2 && merge(passes); ++n) {}
      if (passes & kDead) drop_dead();
    }
  }
};

bool remap_signature(Module& m, std::span<const u32> ids, bool pixel, std::span<const u8> masks) {
  return !m.failed() && Optimiser{m}.remap(ids, pixel, masks);
}

void Module::optimise(u32 passes) {
  if (failed_) return;
  try {
    Optimiser{*this}.optimise(passes);
  } catch (const OptPanic&) {
    fail();
  }
}

opt::Usage Module::usage() const {
  if (failed_) return {};
  try {
    // (reads only; the cast serves the passes' shared helper)
    return Optimiser{const_cast<Module&>(*this)}.usage();
  } catch (const OptPanic&) {
    fail();
    return {};
  }
}

std::optional<std::pair<u32, u64>> Module::int_k(V v) const {
  if (v.kind != V::Const) return std::nullopt;
  if (v.index >= consts_.size()) {
    fail();
    return std::nullopt;
  }
  const auto& [of, c] = consts_[v.index];
  if (c.kind != Const::Int) return std::nullopt;
  const TypeDef* d = type_def(of);
  if (d == nullptr) {
    fail();
    return std::nullopt;
  }
  if (d->kind != TypeDef::Int) return std::nullopt;
  return std::pair{d->n, static_cast<u64>(c.value) & mask(d->n)};
}

}  // namespace larp::shader::emit::bitcode
