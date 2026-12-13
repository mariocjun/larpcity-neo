// Control-flow structurisation (port of larp-shader structure.rs, decision
// 0003): the program as one lane runs it, without EXEC.
//
// Lane masks (EXEC, compare and carry results, the SGPRs they are saved in)
// become per-lane booleans (Bools). A branch on a wave-wide test of a mask
// (s_cbranch_execz, vccz, SCC of a mask operation) becomes a branch on the
// lane's own bit: compiled code only skips work that lanes outside the mask
// would not change, or tests a value that is the same in every lane, so
// either way each lane can decide alone. A path-sensitive pass then proves,
// for each vector instruction, that EXEC holds in every lane that reaches
// it; what it cannot prove stays as the instruction's guard, a per-lane `if`
// around it.
//
// The control-flow graph keeps its shape and must be reducible (DXIL's only
// requirement). Helper lanes of a pixel shader count as live: on PC their
// side effects are dropped too, and what they compute is only read through
// derivatives and quad reads.
//
// A pixel program's kill is the exception to "each lane can decide alone"
// (live_quad_sources): the console clears the killed lanes from its live
// mask, leaves when no lane of the wave is live, and otherwise goes on in
// whole-quad mode (s_wqm of the live mask into EXEC), so a killed lane of a
// quad that still has a live lane runs on and its quad reads its values. The
// lane's condition for leaving is that no lane of its quad is live
// (Atom::QuadLive), not that its own bit is clear.
//
// Structured::highs: where two masks with different low dwords share a high
// dword, the Rust keeps whichever its hash table yields last. That order is
// reproduced here (MaskOrder in structure.cpp), so the choice is the same.
#pragma once

#include <algorithm>
#include <compare>
#include <expected>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "larp/shader/error.h"
#include "larp/shader/ir.h"

namespace larp::shader::structure {

// A per-lane boolean: a node of Bools. Equal functions are equal nodes.
struct Bool {
  u32 id = 0;
  friend constexpr auto operator<=>(const Bool&, const Bool&) = default;
};
inline constexpr Bool kFalse{0};
inline constexpr Bool kTrue{1};

// What a variable of Bools stands for.
struct Atom {
  enum Kind : u8 {
    // The lane's bit of the compare or carry result in this VALU-written
    // value, before EXEC masking.
    Lane,
    // An SCC value, the same in every lane.
    Uniform,
    // A lane mask joined at a block entry, by its low dword's phi.
    Phi,
    // s_wqm result: some lane of the quad is in the source mask.
    Quad,
    // Some lane of the quad has its bit of this mask value set: a pixel
    // program's live mask after a kill, which s_wqm widens into EXEC
    // (live_quad_sources). The branch that leaves where SCC of the kill says
    // no lane is live is taken by the lanes of the quads without a live lane.
    QuadLive,
    // A mask the pass cannot see into (loaded, built from scalars, an EXEC
    // write it does not follow): the lane's bit of the register pair as it
    // is read where the mask is used, (low dword, high dword); in wave32
    // both are the one dword. Lanes 32-63 take theirs from the high dword,
    // whichever instruction wrote it: the halves of a mask moved apart (two
    // s_mov_b32, a parked pair restored as two scalars) are still the pair
    // the use reads.
    Opaque,
    // A constant mask other than all lanes or none.
    Constant,
  };
  Kind kind = Lane;
  ir::Value value;   // Opaque: the low dword; unset for Constant
  ir::Value high;    // Opaque only
  u64 constant = 0;  // Constant only

  static constexpr Atom lane(ir::Value v) noexcept { return {Lane, v, {}, 0}; }
  static constexpr Atom uniform(ir::Value v) noexcept { return {Uniform, v, {}, 0}; }
  static constexpr Atom phi(ir::Value v) noexcept { return {Phi, v, {}, 0}; }
  static constexpr Atom quad(ir::Value v) noexcept { return {Quad, v, {}, 0}; }
  static constexpr Atom quad_live(ir::Value v) noexcept { return {QuadLive, v, {}, 0}; }
  static constexpr Atom opaque(ir::Value lo, ir::Value hi) noexcept { return {Opaque, lo, hi, 0}; }
  static constexpr Atom bits(u64 mask) noexcept { return {Constant, {}, {}, mask}; }
  friend constexpr bool operator==(const Atom&, const Atom&) = default;

  // The values the atom's lane bit is read from: one, both dwords of an
  // opaque mask, none for a constant.
  [[nodiscard]] std::vector<ir::Value> values() const;
};

namespace detail {
struct Lanes;
// Append-only BDD tables. A slot fits three full identifiers and a
// result in 16 bytes. No reference survives recursive insertion.
class BoolTable {
 public:
  [[nodiscard]] std::optional<Bool> find(u32 a, u32 b, u32 c) const noexcept;
  void insert(u32 a, u32 b, u32 c, Bool result);

 private:
  static constexpr u32 kEmpty = 0xffff'ffffu;
  struct Slot {
    u32 a, b, c;
    Bool result{kEmpty};
  };
  static_assert(sizeof(Slot) == 16);
  [[nodiscard]] usize index(u32 a, u32 b, u32 c) const noexcept;
  std::vector<Slot> slots_;
  usize used_ = 0;
};
// The lossy `ite` cache (the Rust's `Bools::memo`, structure.rs): direct-mapped, a result overwrites whatever its
// slot held. It starts at kMin slots and grows 4x, keeping its results, while an eighth full, up to kMax (16 MiB).
// A result it forgot is made again through mk, which finds the same node: only time depends on it, never a result.
class IteCache {
 public:
  IteCache() : slots_(kMin, Slot{kEmpty, kEmpty, kEmpty, kEmpty}) {}
  [[nodiscard]] std::optional<Bool> find(u32 f, u32 g, u32 h) const noexcept {
    const Slot& e = slots_[slot(f, g, h, slots_.size())];
    if (e.f == f && e.g == g && e.h == h) return Bool{e.r};
    return std::nullopt;
  }
  void insert(u32 f, u32 g, u32 h, Bool r);

 private:
  static constexpr u32 kEmpty = 0xffff'ffffu;
  static constexpr usize kMin = usize{1} << 8;
  static constexpr usize kMax = usize{1} << 20;
  struct Slot {
    u32 f, g, h, r;
  };
  static_assert(sizeof(Slot) == 16);
  [[nodiscard]] static usize slot(u32 f, u32 g, u32 h, usize len) noexcept {
    const u64 x = ((u64{f} | u64{g} << 32) * 0x9E37'79B9'7F4A'7C15ull) ^ (u64{h} * 0xC2B2'AE3D'27D4'EB4Full);
    return static_cast<usize>(x ^ (x >> 29)) & (len - 1);
  }
  std::vector<Slot> slots_;
  usize stored_ = 0;
};
struct HashAtom {
  usize operator()(const Atom& a) const noexcept;
};
using BoolMap = std::unordered_map<u32, Bool>;
// Results of Bools::safe_restrict's recursion, by (function, care set), for
// one call: a new call bumps the epoch instead of clearing or reallocating.
class PairMemo {
 public:
  void reset() noexcept;
  [[nodiscard]] std::optional<Bool> find(u32 f, u32 c) const noexcept;
  void insert(u32 f, u32 c, Bool result);

 private:
  struct Slot {
    u32 f, c;
    Bool result;
    u32 epoch = 0;
  };
  static_assert(sizeof(Slot) == 16);
  [[nodiscard]] usize index(u32 f, u32 c) const noexcept;
  std::vector<Slot> slots_;
  usize used_ = 0;
  u32 epoch_ = 1;
};
extern thread_local std::optional<bool> safe_restrict;
}  // namespace detail

// What Bools::meet found out about one Bools, for its later calls: the
// conditions no lane satisfies.
// (a hash set, looked up by a span without making a vector: only ever probed and filled, never iterated)
struct MeetsHash {
  using is_transparent = void;
  usize operator()(std::span<const u32> w) const noexcept {
    u64 h = 0x9E37'79B9'7F4A'7C15ull ^ w.size();
    for (const u32 x : w) h = (h ^ x) * 0xC2B2'AE3D'27D4'EB4Full, h ^= h >> 29;
    return static_cast<usize>(h);
  }
  usize operator()(const std::vector<u32>& w) const noexcept { return (*this)(std::span<const u32>(w)); }
};
struct MeetsEq {
  using is_transparent = void;
  bool operator()(std::span<const u32> a, std::span<const u32> b) const noexcept {
    return std::ranges::equal(a, b);
  }
};
struct Meets {
  std::unordered_set<std::vector<u32>, MeetsHash, MeetsEq> none;
};

// Reduced ordered binary decision diagrams over Atoms.
class Bools {
 public:
  // The constants only.
  Bools();
  // The atom tested at the top of `b` and the results when it is false and
  // true; none for the constants.
  [[nodiscard]] std::optional<std::tuple<Atom, Bool, Bool>> node(Bool b) const;
  // The atoms `b` depends on, in variable order.
  [[nodiscard]] std::vector<Atom> support(Bool b) const;

  // Whether some lane can satisfy every (b, holds) of `all` at once: b where
  // `holds`, its negation where not. Yes when the search grows too large to
  // finish.
  [[nodiscard]] bool meet(std::span<const std::pair<Bool, bool>> all) const;
  // meet, which looks up in `seen` what earlier calls on these Bools found
  // out and adds what it finds. Where meet answers that no lane satisfies
  // them, so does this; it can also answer so where meet gives up.
  [[nodiscard]] bool meet_seen(std::span<const std::pair<Bool, bool>> all, Meets& seen) const;

  [[nodiscard]] Bool and_(Bool a, Bool b);
  [[nodiscard]] Bool or_(Bool a, Bool b);
  [[nodiscard]] Bool not_(Bool a);
  [[nodiscard]] Bool xor_(Bool a, Bool b);
  [[nodiscard]] bool implies(Bool a, Bool b);
  // Whether more nodes were asked for than the table holds: every result since is wrong.
  [[nodiscard]] bool overflowed() const noexcept { return overflow_; }
  // The variable of `atom` as a boolean, if any function so far depends on it.
  [[nodiscard]] std::optional<Bool> var(const Atom& atom);
  // `b` with the variable `var` (a var()) replaced by the function `f`.
  [[nodiscard]] Bool compose(Bool b, Bool var, Bool f);
  // The variable of `atom` as a boolean, made if it is new; `born` is the
  // reverse-postorder index of the block that defines it.
  Bool atom(const Atom& atom, usize born);
  // `b` with each atom that `known` decides replaced by its value.
  [[nodiscard]] Bool given(Bool b, Bool known);
  // given, then the Restrict of Coudert and Madre (ICCAD 1990) of the result
  // to the rest of `known` (atoms of `known` above the result's top variable
  // existentially projected), kept only where it has fewer nodes (Hong et al.,
  // DAC 1997: Restrict alone can grow a diagram). The same as `b` wherever
  // `known` holds; never more nodes than given's; the search is bounded below
  // the table's limit, so it never sets overflowed().
  [[nodiscard]] Bool safe_restrict(Bool b, Bool known);
  // The nodes other than the constants under `b`, counted up to `cap` + 1.
  [[nodiscard]] usize dag_size(Bool b, usize cap);
  // `b` with every atom born at a reverse-postorder index for which `gone`
  // holds existentially quantified: what still holds for some value of those atoms.
  template <class F>
  [[nodiscard]] Bool forget_where(Bool b, F&& gone) {
    detail::BoolMap memo;
    return forget_if(b, [&](usize born) -> bool { return gone(born); }, memo);
  }

 private:
  friend struct detail::Lanes;
  friend class Reordered;
  using Node = std::tuple<u32, Bool, Bool>;  // (variable, low, high)

  // An empty table that has a variable for each atom of this one, a later
  // atom nearer the root (here, it is the other way round).
  [[nodiscard]] Bools reversed() const;
  // `x`, a node of `other`, as a node here: its Shannon expansion rebuilt in
  // this table's order, so the same function. `memo` holds the nodes of
  // `other` this made before. Every atom of `other` has a variable here.
  Bool import_node(const Bools& other, Bool x, detail::BoolMap& memo);
  [[nodiscard]] std::vector<u32> vars(Bool b) const;
  Bool mk(u32 v, Bool lo, Bool hi);
  // mk and ite that give up (none) where they would make the table hold
  // `limit` nodes or more; they leave overflow_ and memo_ as a failed call found them.
  std::optional<Bool> mk_bounded(u32 v, Bool lo, Bool hi, usize limit);
  std::optional<Bool> ite_bounded(Bool f, Bool g, Bool h, usize limit);
  u32 next_seen_epoch();
  void prepare_known(Bool known);
  std::optional<Bool> restrict_forced(Bool b, usize limit);
  std::optional<Bool> restrict_care(Bool f, Bool c, usize limit);
  // safe_restrict where safe_restrict_enabled() holds, else given.
  Bool given_or_restricted(Bool b, Bool known);
  // Cofactors of `b` for `v`, which is b's top variable or above it.
  [[nodiscard]] std::pair<Bool, Bool> split(Bool b, u32 v) const;
  Bool ite(Bool f, Bool g, Bool h);
  [[nodiscard]] bool meet_in(usize at, std::vector<u32>& work, usize& budget, Meets& seen) const;
  // `b` with every atom born at reverse-postorder index `from` or later
  // existentially quantified: what still holds once those are redefined.
  Bool forget(Bool b, usize from, detail::BoolMap& memo);
  template <class F>
  Bool forget_if(Bool b, const F& gone, detail::BoolMap& memo) {
    const auto [v, lo0, hi0] = nodes_[b.id];
    if (v == kTerminal) return b;
    if (const auto it = memo.find(b.id); it != memo.end()) return it->second;
    const Bool lo = forget_if(lo0, gone, memo);
    const Bool hi = forget_if(hi0, gone, memo);
    const Bool r = gone(born_[v]) ? or_(lo, hi) : mk(v, lo, hi);
    memo.emplace(b.id, r);
    return r;
  }
  Bool restrict(Bool b, u32 v, bool value, detail::BoolMap& memo);

  static constexpr u32 kTerminal = 0xFFFF'FFFF;

  std::vector<Node> nodes_;  // nodes 0 and 1 are the constants
  // The nodes by (variable, low, high), the Rust's `unique` (structure.rs): open addressing over 4-byte slots,
  // each the top bits of the node's hash above its number (0: empty), remade at twice the size once half full.
  std::vector<u32> unique_ = std::vector<u32>(usize{1} << 8, 0);
  void remake_unique(usize slots);
  detail::IteCache memo_;
  std::vector<Atom> atoms_;
  std::vector<usize> born_;  // reverse-postorder index of the block that defines each atom
  std::unordered_map<Atom, u32, detail::HashAtom> ids_;
  bool overflow_ = false;
  // safe_restrict's scratch, kept between calls so that a call allocates
  // nothing once they have grown: the recursion's memo, the forced variables
  // and residual care set of the last `known`, and dag_size's visit marks
  // (by node, `seen_epoch_` where seen) and stack.
  detail::PairMemo restrict_memo_;
  std::optional<Bool> last_known_;
  Bool last_care_rem_ = kTrue;
  bool has_forced_ = false;
  std::vector<u8> forced_;
  std::vector<u8> branch_seen_;
  std::vector<i32> diff_;
  std::vector<u32> seen_;
  u32 seen_epoch_ = 0;
  std::vector<Bool> stack_;
};

// The lane booleans of a Bools in the opposite variable order, the latest
// atom at the root: the form they are lowered to code from.
//
// The structurisation creates a branch's condition after the conditions it
// is nested in, and its table puts a later atom further from the root. A
// nested guard (its parent's and one atom more) then tests that atom at the
// bottom of every path: it shares no node with its parent's guard, and code
// made node by node repeats the whole parent for each nested guard and each
// test of one. In this order the nested guard is a node on the new atom
// whose other branch is the parent's guard itself, and its code is the
// parent's and one instruction. A reduced ordered decision diagram is the
// function under any variable order, so a guard imported here holds in the
// same lanes. (The Rust's diagnostics-only check of that is not ported.)
class Reordered {
 public:
  // An empty table over the atoms of `of`.
  explicit Reordered(const Bools& of) : b_(of.reversed()) {}
  // `x`, a node of `of` (the table this was made for), as a node here; none
  // once this table is full.
  [[nodiscard]] std::optional<Bool> import(const Bools& of, Bool x);
  [[nodiscard]] u32 rank(const Atom& a) const { return b_.ids_.at(a); }
  // Bools::node of a node of this table.
  [[nodiscard]] std::optional<std::tuple<Atom, Bool, Bool>> node(Bool b) const { return b_.node(b); }

 private:
  Bools b_;
  detail::BoolMap from_;  // the nodes of the structurisation's table imported so far, and theirs here
};

// How a lane leaves a block.
struct LaneExit {
  enum Kind : u8 {
    Jump,
    // To `taken` in lanes where `when` holds. A condition over
    // Atom::Uniforms only is a uniform branch.
    Branch,
    End,
    Indirect,
  };
  Kind kind = End;
  Bool when;            // Branch only
  usize taken = 0;      // Jump: the target
  usize not_taken = 0;  // Branch only
  friend constexpr bool operator==(const LaneExit&, const LaneExit&) = default;
};

// A lane mask by the values of its low and high dword (both the low one in wave32).
using Key = std::pair<ir::Value, ir::Value>;

// A Program as one lane runs it: same blocks, per-lane branches.
struct Structured {
  Bools bools;
  // Per block.
  std::vector<LaneExit> exits;
  // Per block and instruction: the condition, beyond reaching it, under
  // which a lane runs a vector instruction; none when reaching it is enough
  // (lanes outside EXEC then never get there, so a VGPR write needs no old
  // value). Always none for scalar instructions.
  std::vector<std::vector<std::optional<Bool>>> guards;
  // Per block: what holds in every lane that enters it (over forward edges;
  // a loop header forgets what its loop redefines).
  std::vector<Bool> reach;
  // The lane's bit of each lane-mask value, by its low dword's value.
  std::map<ir::Value, Bool> masks;
  // Wave64 masks: low dword's value by the high dword's.
  std::map<ir::Value, ir::Value> highs;
  // Masks (low dwords) set only in lanes whose EXEC bit is set where they
  // are written: every such lane reaches the writing block, so a ballot
  // there gives the mask as data. No split low dword, as in `masks`.
  std::set<ir::Value> active;
  // Incoming lane boolean per predecessor edge (in block predecessor order)
  // for each Atom::Phi id.
  std::map<ir::Value, std::vector<Bool>> phi_masks;
  // Blocks whose closing branch the whole wave takes together
  // (structure_wide): its `when` is still the lane's own bit; the wave goes
  // by all of them.
  std::set<usize> wide;
  // Per block closed by a branch on a lane mask: whether the console takes
  // it when some lane's `when` holds (true) or when every lane's does (false).
  std::vector<std::optional<bool>> wave_any;
  // SCC values a mask operation sets when some lane's bit of its result is
  // set, with that lane bit: as data such an SCC is "some lane of the wave has it".
  std::map<ir::Value, Bool> scc_some;
  // Per block closed by an s_cbranch_execz a stripped form left out
  // (ir::left): the lane's own condition for it (its EXEC bit is clear
  // there). The console's wave takes the branch when that holds in every lane.
  std::map<usize, Bool> left;
  // Instructions (block, index) inside the region of such a branch whose
  // EXEC is not known to hold only lanes that were in EXEC at the branch: a
  // wave the console takes past the region must be kept from them by more
  // than their guard.
  std::set<std::pair<usize, usize>> revived;
  // Such branches (by block) whose region may hand on an EXEC with lanes
  // that were not in EXEC at the branch: after the region a wave the console
  // took past it would have lanes it does not have on the console.
  std::set<usize> leaks;

  // The lane's bit of the mask with these dwords; with `high`, of that exact Wave64 pair.
  [[nodiscard]] std::optional<Bool> mask_bits(ir::Value low, std::optional<ir::Value> high) const;

 private:
  friend struct detail::Lanes;
  // Exact Wave64 pairs for checking masks at their uses.
  std::map<Key, Bool> paired_masks_;
};

// The mask values an s_wqm reads (low and high dwords): a pixel program's
// live mask, whose quads go on in whole-quad mode. SCC of the mask operation
// that writes such a value (s_andn2 live, live, exec, the kill) is "some
// lane is live", and the branch on it that leaves when none is
// (Atom::QuadLive) is not the lane's own bit's to take: past it the
// console's EXEC is wqm(live), which holds the killed lanes of every quad
// with a live lane. The quad reads (ds_swizzle and DPP quad permutations,
// derivatives) after it take those lanes' values.
[[nodiscard]] std::set<ir::Value> live_quad_sources(const ir::Program& program);

namespace detail {
extern thread_local bool live_quads;
}
// `f` with a pixel program's killed lanes leaving at the kill on their own
// bit, as every lane-mask branch is taken (Atom::QuadLive not made): for a
// program whose form with them going on with their quad does not translate.
template <class F>
auto without_live_quads(F&& f) {
  struct Restore {
    bool before;
    ~Restore() { detail::live_quads = before; }
  } restore{detail::live_quads};
  detail::live_quads = false;
  return f();
}

// Whether structurisation simplifies lane conditions with Bools::safe_restrict
// (`LARP_SAFE_BDD_RESTRICT=1` or an enclosing with_safe_restrict). Off by
// default so `refdiff structure` holds the baseline form against the Rust.
[[nodiscard]] bool safe_restrict_enabled();

// `f` with the lane conditions of the structurisation (guards, branch
// conditions, phi masks, left-out branches, s_bcnt1's lane) simplified by
// Bools::safe_restrict (`on`) or Bools::given (`!on`).
template <class F>
auto with_safe_restrict(bool on, F&& f) {
  struct Restore {
    std::optional<bool> before;
    ~Restore() { detail::safe_restrict = before; }
  } restore{detail::safe_restrict};
  detail::safe_restrict = on;
  return f();
}

// The error for a program whose blocks' predecessors or phi arguments do not
// match its exits (never one ir::build or rebuilt made; the Rust panics on
// some of them).
inline constexpr std::string_view kMalformedProgram = "block predecessors do not match the exits";

// Builds the per-lane form of `program`.
[[nodiscard]] std::expected<Structured, ShaderError> structure(const ir::Program& program);

// structure, with the branches that close the blocks of `wide` kept as the
// console has them: one decision for the whole wave (s_cbranch_execz and
// vccz: taken when no lane's bit is set; execnz and vccnz: when some lane's
// is; SCC of a mask operation likewise, Structured::wave_any), which every
// lane follows. A lane then learns nothing about its own bit from the way it
// went, so past such a branch EXEC stays a guard on every vector
// instruction, as it is on the console. For a console wave run as two host
// waves, which exchange that decision and can then meet (a group barrier)
// inside the branch.
[[nodiscard]] std::expected<Structured, ShaderError> structure_wide(const ir::Program& program,
                                                                    const std::set<usize>& wide);

}  // namespace larp::shader::structure
