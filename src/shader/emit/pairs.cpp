// Lane pairs: a module written for waves of 64 lanes, rewritten so that every
// thread carries two of those lanes, for a host whose waves have 32 (port of
// larp-shader emit/bitcode/pairs.rs).
//
// A console wave of 64 lanes then is one host wave: host lane `n` holds
// console lanes `n` (the thread's first lane, "A") and `n + 32` (its second,
// "B"). Nothing has to cross from one host wave to another, so the form needs
// no group barrier and no group memory for the wave-wide values (a ballot is
// the first lanes' ballot with the second lanes' above it, a reduction is the
// two reductions combined, a lane read picks the half). A thread group of `g`
// console threads is declared with `g / 2` host threads.
//
// What the module must be: the program as the console runs it, every branch
// on a lane mask taken by the whole wave (structure_wide with every such
// branch), so that the only branches a single lane takes are the ones around
// a guarded instruction (a store under EXEC). The rewrite then is mechanical:
// - A value is *uniform* when every lane of the wave computes the same:
//   constants, what is computed from uniform values alone, and the results of
//   the wave's reductions. Everything else is *varying* and is computed
//   twice, once per lane of the thread, as is every instruction with an
//   effect (each lane stores for itself).
// - A branch on a uniform condition stays: all 64 lanes go the same way. A
//   branch on a varying condition must close a region with one way in and one
//   join (the guarded instruction's `if`); the region is run twice in a row,
//   once under each lane's condition, and the values joined after it are
//   joined once per lane.
// - The wave operations are the 64-lane wave's: see Pairing::wave_op.
//
// Anything else (a wave operation inside a per-lane region, a lane ending the
// program inside one, group memory, a barrier) is refused with its reason,
// and the program keeps its other forms.
//
// The Rust's hash maps and sets are only looked up here (the second lane's
// copy of a region is made walking the region's blocks in index order), so
// nothing of their order reaches the module. Where the Rust panics (an
// operand naming an instruction or a constant that does not exist, a branch
// to a block that does not exist, a counter that is no value of the module)
// the module fails and kPairsPanicked is returned.
#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <string>

#include "larp/shader/emit/bitcode.h"
#include "larp/shader/rule_trace.h"

namespace larp::shader::emit::bitcode {

namespace {
constexpr usize kUnreached = std::numeric_limits<usize>::max();

// `dx.op` codes.
constexpr i64 kBarrier = 80;
constexpr i64 kThreadId = 93;
constexpr i64 kThreadIdInGroup = 95;
constexpr i64 kFlatThreadId = 96;
constexpr i64 kWaveIsFirstLane = 110;
constexpr i64 kWaveLaneIndex = 111;
constexpr i64 kWaveLaneCount = 112;
constexpr i64 kWaveAny = 113;
constexpr i64 kWaveAll = 114;
constexpr i64 kWaveAllEqual = 115;
constexpr i64 kWaveBallot = 116;
constexpr i64 kWaveReadAt = 117;
constexpr i64 kWaveReadFirst = 118;
constexpr i64 kWaveActiveOp = 119;
constexpr i64 kWaveActiveBit = 120;
constexpr i64 kWavePrefixOp = 121;
constexpr i64 kQuadReadAt = 122;
constexpr i64 kQuadOp = 123;
constexpr i64 kWaveAllBitCount = 135;
constexpr i64 kWavePrefixBitCount = 136;

constexpr const char* kNotKnown = "lane pairs: a wave or thread operation the pairing does not know";
constexpr const char* kInRegion = "lane pairs: a wave operation inside a per-lane branch";
constexpr const char* kLeaves = "lane pairs: a lane leaving the program inside a per-lane branch";
constexpr const char* kEntered = "lane pairs: a per-lane branch entered from elsewhere";
constexpr const char* kJoined = "lane pairs: a per-lane branch joining other paths";
constexpr const char* kLoops = "lane pairs: a per-lane loop";
constexpr const char* kMemory = "lane pairs: thread-group memory";
constexpr const char* kBallotUse = "lane pairs: a ballot read other than by its dwords";
constexpr const char* kReduction = "lane pairs: a wave reduction the pairing does not combine";
constexpr const char* kMalformed = "lane pairs: the paired module is not well formed";

// Immediate dominators of the graph `succ` from `root` (Cooper, Harvey and
// Kennedy; kUnreached for nodes not reached). Every successor is a node.
std::vector<usize> idoms(const std::vector<std::vector<usize>>& succ, usize root) {
  const usize n = succ.size();
  std::vector<bool> seen(n, false);
  std::vector<usize> post;
  std::vector<std::pair<usize, usize>> stack{{root, 0}};
  seen[root] = true;
  while (!stack.empty()) {
    const usize b = stack.back().first;
    const usize k = stack.back().second++;
    if (k >= succ[b].size()) {
      post.push_back(b);
      stack.pop_back();
      continue;
    }
    const usize s = succ[b][k];
    if (!seen[s]) {
      seen[s] = true;
      stack.emplace_back(s, 0);
    }
  }
  std::ranges::reverse(post);
  const std::vector<usize>& rpo = post;
  std::vector<usize> order(n, kUnreached);
  for (usize i = 0; i < rpo.size(); ++i) order[rpo[i]] = i;
  std::vector<std::vector<usize>> preds(n);
  for (const usize b : rpo)
    for (const usize s : succ[b]) preds[s].push_back(b);
  std::vector<usize> idom(n, kUnreached);
  idom[root] = root;
  bool changed = true;
  while (changed) {
    changed = false;
    for (usize r = 1; r < rpo.size(); ++r) {
      const usize b = rpo[r];
      usize to = kUnreached;
      for (const usize p : preds[b]) {
        if (idom[p] == kUnreached) continue;
        if (to == kUnreached) {
          to = p;
          continue;
        }
        usize x = p;
        usize y = to;
        // (both walk up through nodes whose dominator is known)
        while (x != y) {
          while (order[x] > order[y]) x = idom[x];
          while (order[y] > order[x]) y = idom[y];
        }
        to = x;
      }
      if (to != idom[b]) {
        idom[b] = to;
        changed = true;
      }
    }
  }
  return idom;
}

// Whether `a` dominates `b`, by the immediate dominators of analyze.
bool dominates(const std::vector<usize>& idom, usize a, usize b) {
  for (;;) {
    if (a == b) return true;
    if (b == 0 || b >= idom.size() || idom[b] == kUnreached) return false;
    b = idom[b];
  }
}

Op op_bin(Bin code, V a, V b) {
  Op o;
  o.kind = Op::Bin;
  o.code = static_cast<u32>(code);
  o.a = a;
  o.b = b;
  return o;
}
Op op_cmp(u8 pred, V a, V b) {
  Op o;
  o.kind = Op::Cmp;
  o.code = pred;
  o.a = a;
  o.b = b;
  return o;
}
Op op_select(V c, V t, V f) {
  Op o;
  o.kind = Op::Select;
  o.a = c;
  o.b = t;
  o.c = f;
  return o;
}
Op op_extract(V agg, u32 index) {
  Op o;
  o.kind = Op::Extract;
  o.a = agg;
  o.code = index;
  return o;
}
Op op_call(u32 f, std::vector<V> args) {
  Op o;
  o.kind = Op::Call;
  o.code = f;
  o.args = std::move(args);
  return o;
}
Op op_phi(std::vector<std::pair<V, usize>> incoming) {
  Op o;
  o.kind = Op::Phi;
  o.incoming = std::move(incoming);
  return o;
}
Op op_gep(Ty pointee, V ptr, std::vector<V> indices) {
  Op o;
  o.kind = Op::Gep;
  o.ty = pointee;
  o.a = ptr;
  o.args = std::move(indices);
  return o;
}
Op op_store(V ptr, V value) {
  Op o;
  o.kind = Op::Store;
  o.a = ptr;
  o.b = value;
  return o;
}
Op op_rmw(Rmw code, V ptr, V value) {
  Op o;
  o.kind = Op::AtomicRmw;
  o.code = static_cast<u32>(code);
  o.a = ptr;
  o.b = value;
  return o;
}

// Whether `code` is a wave operation over the lanes that run it, as the
// rewrite takes them where all 64 lanes are.
constexpr bool wave_wide(i64 code) noexcept {
  return code == kWaveAny || code == kWaveAll || code == kWaveBallot || code == kWaveReadAt || code == kWaveReadFirst ||
         code == kWaveActiveOp || code == kWaveActiveBit || code == kWavePrefixOp;
}
}  // namespace

// bitcode/opt.rs.
Effect effect(const Func& f) noexcept {
  std::string_view name = f.name;
  if (name.starts_with("dx.op.")) name.remove_prefix(6);
  if (f.attr == Attr::ReadNone) return Effect::Pure;
  if (f.attr == Attr::ReadOnly) {
    // A shader cannot write a constant buffer or resize a resource.
    if (name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions")) return Effect::Pure;
    if (name.starts_with("wave")) return Effect::Lanes;
    return Effect::Reads;
  }
  // Declared with the attribute of calls that have effects, and have none:
  // they read the other lanes' values.
  if (name.starts_with("wave") || name.starts_with("quad")) return Effect::Lanes;
  return Effect::Writes;
}

struct Pairing {
  Module& m;
  // Per instruction of the module as it came: whether its value differs
  // between lanes.
  std::vector<bool> var;
  // Per block: the block whose per-lane branch opens the region holding it.
  std::vector<std::optional<usize>> head;
  // Per such opening block: where its region joins.
  std::map<usize, usize> join;
  // Per block of the module as it came: whether it is a join.
  std::vector<bool> joins;
  // The two lanes' values of an instruction, where they are not the
  // instruction itself.
  std::map<u32, std::array<V, 2>> map;
  // The ballots of the first and of the second lanes, by the 64-lane ballot.
  std::map<u32, std::array<V, 2>> ballots;
  // Phis whose operands are named when every block is done: (phi, lane).
  std::vector<std::pair<u32, usize>> later;
  // The console lane and the console thread index of the thread's two lanes.
  std::array<V, 2> lane;
  std::array<V, 2> flat;

  [[nodiscard]] V at(V v, usize of) const;
  [[nodiscard]] bool own(u32 i) const;
  [[nodiscard]] const char* block(usize b, std::vector<u32> out);
  void region(usize h, usize j, V c, usize t, usize f);
  [[nodiscard]] const char* inst(u32 i, std::vector<u32>& out);
  [[nodiscard]] const char* wave_op(u32 i, i64 code, u32 f, const std::vector<V>& args, Ty ty, std::vector<u32>& out);
};

const char* Module::pair_panic() const noexcept {
  failed_ = true;
  return kPairsPanicked;
}

std::optional<i64> Module::dx_code(u32 i) const {
  if (i >= insts_.size()) {
    fail();
    return std::nullopt;
  }
  const Op& op = insts_[i].op;
  if (op.kind != Op::Call) return std::nullopt;
  if (op.code >= funcs_.size()) {
    fail();
    return std::nullopt;
  }
  if (!funcs_[op.code].name.starts_with("dx.op.") || op.args.empty()) return std::nullopt;
  return int_value(op.args[0]);
}

const char* Module::pair_lanes(std::optional<Counter> counter) {
  trace::record_rule(trace::RuleId::PairsWave64To32);
  if (failed_) return kPairsPanicked;
  const char* why = pair(counter);
  return failed_ ? kPairsPanicked : why;
}

const char* Module::pair(std::optional<Counter> counter) {
  // (no group memory but the counter's)
  for (usize g = 0; g < globals_.size(); ++g) {
    const bool own = counter && counter->memory == V::global(static_cast<u32>(g));
    if (!globals_[g].init && !own) return kMemory;
  }
  Analysis an;
  if (!analyze(an)) return pair_panic();
  const std::vector<usize>& rpo = an.rpo;
  const std::vector<std::vector<usize>>& preds = an.preds;
  const usize n = blocks_.size();
  const usize count = insts_.size();
  // post-dominators: the reversed graph from an exit node behind every return
  std::vector<std::vector<usize>> back(n + 1);
  for (const usize b : rpo) {
    const Succs s = successors(blocks_[b].term);
    if (s.len == 0) back[n].push_back(b);
    for (const usize t : s) back[t].push_back(b);
  }
  const std::vector<usize> ipdom = idoms(back, n);

  // What varies between lanes, and the per-lane regions, to a fixpoint: a
  // region's values and the values joined behind it vary, which can make
  // more branches per-lane.
  std::vector<bool> var(count, false);
  std::vector<std::optional<usize>> head(n);
  std::map<usize, usize> join;
  // (an operand that names no instruction: the Rust panics)
  const auto is_var = [&](V v) {
    if (v.kind != V::Inst) return false;
    if (v.index >= count) {
      fail();
      return false;
    }
    return static_cast<bool>(var[v.index]);
  };
  for (;;) {
    bool changed = false;
    // values
    for (;;) {
      bool more = false;
      std::vector<bool> joins(n, false);
      for (const auto& hj : join) joins[hj.second] = true;
      for (const usize b : rpo) {
        const Block& blk = blocks_[b];
        const bool regional = head[b].has_value();
        const bool joined = joins[b];
        const usize np = blk.phis.size();
        for (usize k = 0; k < np + blk.body.size(); ++k) {
          const u32 i = k < np ? blk.phis[k] : blk.body[k - np];
          if (i >= count) return pair_panic();
          if (var[i]) continue;
          bool v = regional || (joined && k < np);
          if (!v) {
            const Inst& inst = insts_[i];
            const std::optional<i64> code = dx_code(i);
            if (failed_) return kPairsPanicked;
            switch (code.value_or(-1)) {
              case kWaveLaneIndex:
              case kFlatThreadId:
              case kWavePrefixOp:
                v = true;
                break;
              case kWaveAny:
              case kWaveAll:
              case kWaveBallot:
              case kWaveReadFirst:
              case kWaveActiveOp:
              case kWaveActiveBit:
                break;
              case kWaveReadAt:
                v = inst.op.args.size() > 2 && is_var(inst.op.args[2]);
                break;
              default: {
                bool any = writes(i);
                for_each_operand(inst.op, [&](V x) { any = is_var(x) || any; });
                v = any;
                break;
              }
            }
            if (failed_) return kPairsPanicked;
          }
          if (v) {
            var[i] = true;
            more = true;
          }
        }
      }
      changed = changed || more;
      if (!more) break;
    }
    // regions, anew: outermost first (a region holds the per-lane branches
    // inside it)
    const std::map<usize, usize> was = join;
    std::ranges::fill(head, std::nullopt);
    join.clear();
    for (const usize h : rpo) {
      if (head[h]) continue;
      const std::optional<Term> term = blocks_[h].term;
      if (!term || term->kind != Term::CondBr) continue;
      const V c = term->cond;
      const usize t = term->taken;
      const usize f = term->other;
      if (t == f || c.kind != V::Inst) continue;
      if (c.index >= count) return pair_panic();
      if (!var[c.index]) continue;
      const usize j = ipdom[h];
      if (j >= n) return kLeaves;
      std::vector<usize> region;
      std::vector<usize> stack{t, f};
      while (!stack.empty()) {
        const usize x = stack.back();
        stack.pop_back();
        if (x == j || head[x] == h) continue;
        if (x == h) return kLoops;
        if (head[x]) return kEntered;
        head[x] = h;
        region.push_back(x);
        for (const usize s : successors(blocks_[x].term)) stack.push_back(s);
      }
      const auto inside = [&](usize p) { return p == h || head[p] == h; };
      for (const usize x : region)
        if (!std::ranges::all_of(preds[x], inside)) return kEntered;
      if (!std::ranges::all_of(preds[j], inside)) return kJoined;
      join.insert_or_assign(h, j);
    }
    if (!changed && was == join) break;
  }

  // what the rewrite cannot carry
  std::vector<bool> ballots(count, false);
  for (const usize b : rpo) {
    const Block& blk = blocks_[b];
    const usize np = blk.phis.size();
    for (usize k = 0; k < np + blk.body.size(); ++k) {
      const u32 i = k < np ? blk.phis[k] : blk.body[k - np];
      const Inst& inst = insts_[i];
      if (inst.op.kind == Op::Store || inst.op.kind == Op::AtomicRmw || inst.op.kind == Op::CmpXchg) return kMemory;
      const std::optional<i64> found = dx_code(i);
      if (failed_) return kPairsPanicked;
      if (!found) continue;
      const i64 code = *found;
      // (whatever else asks which lanes run it)
      if (effect(funcs_[inst.op.code]) == Effect::Lanes &&
          !(code == kWaveLaneIndex || code == kWaveAny || code == kWaveAll || (code >= kWaveBallot && code <= kWavePrefixOp))) {
        return kNotKnown;
      }
      switch (code) {
        case kBarrier:
          return kMemory;
        case kThreadId:
        case kThreadIdInGroup:
        case kWaveIsFirstLane:
        case kWaveLaneCount:
        case kWaveAllEqual:
        case kQuadReadAt:
        case kQuadOp:
        case kWaveAllBitCount:
        case kWavePrefixBitCount:
          return kNotKnown;
        default:
          break;
      }
      if (!wave_wide(code)) continue;
      if (head[b]) return kInRegion;
      const std::vector<V>& args = inst.op.args;
      if (code == kWaveBallot) {
        ballots[i] = true;
      } else if (code == kWaveActiveOp || code == kWavePrefixOp) {
        const std::optional<i64> op = args.size() > 2 ? int_value(args[2]) : std::nullopt;
        if (failed_) return kPairsPanicked;
        const TypeDef* d = type_def(inst.ty);
        if (d == nullptr) return pair_panic();
        const bool dbl = d->kind == TypeDef::Double;
        const bool plain = (d->kind == TypeDef::Int && d->n == 32) || d->kind == TypeDef::Float || dbl;
        bool ok = false;
        if (op == i64{0}) {
          ok = plain;
        } else if (code == kWaveActiveOp && (op == i64{2} || op == i64{3})) {
          ok = plain && !dbl;
        }
        if (!ok) return kReduction;
      } else if (code == kWaveActiveBit) {
        const std::optional<i64> op = args.size() > 2 ? int_value(args[2]) : std::nullopt;
        if (failed_) return kPairsPanicked;
        if (!op || *op < 0 || *op > 2) return kReduction;
      }
    }
  }
  for (const usize b : rpo) {
    const Block& blk = blocks_[b];
    const usize np = blk.phis.size();
    for (usize k = 0; k < np + blk.body.size(); ++k) {
      const Op& op = insts_[k < np ? blk.phis[k] : blk.body[k - np]].op;
      const bool dword = op.kind == Op::Extract && op.code <= 1;
      bool bad = false;
      for_each_operand(op, [&](V v) {
        if (v.kind == V::Inst && v.index < count && ballots[v.index] && !dword) bad = true;
      });
      if (bad) return kBallotUse;
    }
  }

  // The thread's two lanes and their console thread indices, at the top of
  // the entry block.
  const Ty i32t = int_ty(32);
  std::vector<u32> pro;
  V lane_a;
  {
    const u32 f = dx_func("waveGetLaneIndex", Attr::ReadOnly, i32t, {});
    const V code = i32_const(static_cast<u32>(kWaveLaneIndex));
    lane_a = make(pro, i32t, op_call(f, {code}));
  }
  const V k32 = i32_const(32);
  const V lane_b = make(pro, i32t, op_bin(Bin::Add, lane_a, k32));
  V base;
  if (!counter) {
    base = i32_const(0);
  } else {
    const V lds = counter->memory;
    const Ty lds_ty = type_of(lds);
    if (failed_) return kPairsPanicked;
    const TypeDef* p = type_def(lds_ty);
    if (p == nullptr) return pair_panic();
    if (p->kind != TypeDef::Ptr) return kMemory;
    const Ty arr = p->of;
    const u32 space = p->n;
    const TypeDef* a = type_def(arr);
    if (a == nullptr) return pair_panic();
    if (a->kind != TypeDef::Array) return kMemory;
    const Ty elem = a->of;
    const Ty pty = ptr_in(elem, space);
    const V zero = i32_const(0);
    const V slot = i32_const(counter->slot);
    const Ty void_t = void_ty();
    const V ptr = make(pro, pty, op_gep(arr, lds, {zero, slot}));
    make(pro, void_t, op_store(ptr, zero));
    const u32 barrier = dx_func("barrier", Attr::NoDuplicate, void_t, std::array{i32t});
    const V barrier_code = i32_const(static_cast<u32>(kBarrier));
    const V mode = i32_const(counter->mode);
    make(pro, void_t, op_call(barrier, {barrier_code, mode}));
    const Ty i1t = int_ty(1);
    const V first = make(pro, i1t, op_cmp(pred::kEq, lane_a, zero));
    const V k64 = i32_const(64);
    const V add = make(pro, i32t, op_select(first, k64, zero));
    const V ptr2 = make(pro, pty, op_gep(arr, lds, {zero, slot}));
    const V old = make(pro, i32t, op_rmw(Rmw::Add, ptr2, add));
    const u32 read = dx_func("waveReadLaneFirst.i32", Attr::NoUnwind, i32t, std::array{i32t});
    const V read_code = i32_const(static_cast<u32>(kWaveReadFirst));
    base = make(pro, i32t, op_call(read, {read_code, old}));
  }
  const V flat_a = make(pro, i32t, op_bin(Bin::Add, base, lane_a));
  const V flat_b = make(pro, i32t, op_bin(Bin::Add, flat_a, k32));

  std::vector<bool> joins(n, false);
  for (const auto& hj : join) joins[hj.second] = true;
  Pairing p{*this, std::move(var), std::move(head), std::move(join), std::move(joins), {}, {}, {}, {lane_a, lane_b}, {flat_a, flat_b}};
  // (every lane's own number and thread index, wherever they are asked for)
  for (const usize b : rpo) {
    for (const u32 i : blocks_[b].body) {
      const std::optional<i64> code = dx_code(i);
      if (failed_) return kPairsPanicked;
      if (code == kWaveLaneIndex) {
        p.map.insert_or_assign(i, p.lane);
      } else if (code == kFlatThreadId) {
        p.map.insert_or_assign(i, p.flat);
      }
    }
  }
  for (const usize b : rpo) {
    if (p.head[b]) continue;  // with its region
    std::vector<u32> out;
    if (b == 0) {
      out = std::move(pro);
      pro.clear();
    }
    if (const char* why = p.block(b, std::move(out)); why != nullptr) return why;
    if (failed_) return kPairsPanicked;
  }
  const std::vector<std::pair<u32, usize>> later = std::move(p.later);
  for (const auto& [i, of] : later) {
    const usize which = of;
    map_operands(insts_[i].op, [&](V& v) { v = p.at(v, which); });
  }
  return well_formed();
}

// The declaration of `dx.op.<name>` returning `ret` for `params` after the
// code.
u32 Module::dx_func(std::string_view name, Attr attr, Ty ret, std::span<const Ty> params) {
  const Ty i32t = int_ty(32);
  std::vector<Ty> all{i32t};
  all.insert(all.end(), params.begin(), params.end());
  const Ty fty = func_ty(ret, std::move(all));
  ptr(fty);
  std::string full = "dx.op.";
  full += name;
  return function(full, fty, attr, false).index;
}

// A new instruction at the end of `out`.
V Module::make(std::vector<u32>& out, Ty ty, Op op) {
  const u32 i = static_cast<u32>(insts_.size());
  insts_.push_back({ty, std::move(op)});
  out.push_back(i);
  return V::inst(i);
}

// Whether instruction `i` does something beyond giving its value (a store, an
// atomic, a call that writes): every lane then does it for itself. (The
// Rust's Module::effect.)
bool Module::writes(u32 i) const {
  if (i >= insts_.size()) {
    fail();
    return false;
  }
  const Op& op = insts_[i].op;
  if (op.kind == Op::Store || op.kind == Op::AtomicRmw || op.kind == Op::CmpXchg) return true;
  if (op.kind != Op::Call) return false;
  if (op.code >= funcs_.size()) {
    fail();
    return false;
  }
  return effect(funcs_[op.code]) == Effect::Writes;
}

// Whether every value read is defined where it is read (in a block dominating
// the reader, or its predecessor for a phi), every phi names each predecessor
// once, and every instruction stands in one block. The rewrite's own check: a
// module that fails it is not written.
const char* Module::well_formed() const {
  Analysis an;
  if (!analyze(an)) return pair_panic();
  const std::vector<usize>& rpo = an.rpo;
  // Per instruction: its block and its place there.
  std::vector<std::optional<std::pair<usize, usize>>> place(insts_.size());
  for (const usize b : rpo) {
    const Block& blk = blocks_[b];
    const usize np = blk.phis.size();
    for (usize k = 0; k < np + blk.body.size(); ++k) {
      const u32 i = k < np ? blk.phis[k] : blk.body[k - np];
      if (i >= place.size()) return pair_panic();
      if (place[i]) return kMalformed;
      place[i] = std::pair{b, k};
    }
  }
  // `v` is there at the end of block `b`
  const auto at_end = [&](V v, usize b) {
    if (v.kind != V::Inst) return true;
    if (v.index >= place.size()) {
      fail();
      return false;
    }
    const auto& at = place[v.index];
    return at.has_value() && dominates(an.idom, at->first, b);
  };
  for (const usize b : rpo) {
    const Block& blk = blocks_[b];
    const usize np = blk.phis.size();
    for (usize k = 0; k < np + blk.body.size(); ++k) {
      const Inst& inst = insts_[k < np ? blk.phis[k] : blk.body[k - np]];
      if (inst.op.kind == Op::Phi) {
        if (k >= np) return kMalformed;
        std::vector<usize> from;
        for (const auto& x : inst.op.incoming) from.push_back(x.second);
        std::vector<usize> want = an.preds[b];
        std::ranges::sort(from);
        std::ranges::sort(want);
        want.erase(std::unique(want.begin(), want.end()), want.end());
        if (from != want) return kMalformed;
        for (const auto& x : inst.op.incoming) {
          const bool there = at_end(x.first, x.second);
          if (failed_) return kPairsPanicked;
          if (!there) return kMalformed;
          const Ty t = type_of(x.first);
          if (failed_) return kPairsPanicked;
          if (t != inst.ty) return kMalformed;
        }
        continue;
      }
      bool ok = k >= np;
      for_each_operand(inst.op, [&](V v) {
        if (v.kind != V::Inst) return;
        if (v.index >= place.size()) {
          fail();
          return;
        }
        const auto& at = place[v.index];
        const bool good = at.has_value() && (at->first == b ? at->second < k : dominates(an.idom, at->first, b));
        ok = ok && good;
      });
      if (failed_) return kPairsPanicked;
      if (!ok) return kMalformed;
    }
    if (!blk.term) return kMalformed;
    if (blk.term->kind == Term::CondBr) {
      const bool there = at_end(blk.term->cond, b);
      if (failed_) return kPairsPanicked;
      if (!there) return kMalformed;
    }
  }
  return nullptr;
}

// `v` in the thread's lane `of` (0: the first, 1: the second).
V Pairing::at(V v, usize of) const {
  if (v.kind != V::Inst) return v;
  const auto it = map.find(v.index);
  return it == map.end() ? v : it->second[of];
}

// Whether instruction `i` asks for the lane's own number or thread index
// (named before, in `map`).
bool Pairing::own(u32 i) const {
  const std::optional<i64> code = m.dx_code(i);
  return code == kWaveLaneIndex || code == kFlatThreadId;
}

// One block all 64 lanes run together, starting with `out`; and, when its
// branch is one each lane takes for itself, the region behind it.
const char* Pairing::block(usize b, std::vector<u32> out) {
  if (!joins[b]) {
    // (a join's phis were made per lane with its region)
    const std::vector<u32> old = std::move(m.blocks_[b].phis);
    m.blocks_[b].phis.clear();
    std::vector<u32> phis;
    for (const u32 i : old) {
      phis.push_back(i);
      later.emplace_back(i, 0);
      if (i >= var.size()) return m.pair_panic();
      if (var[i]) {
        const Inst inst = m.insts_[i];
        const V second = m.make(phis, inst.ty, inst.op);
        later.emplace_back(second.index, 1);
        map.insert_or_assign(i, std::array{V::inst(i), second});
      }
    }
    m.blocks_[b].phis = std::move(phis);
  }
  const std::vector<u32> body = std::move(m.blocks_[b].body);
  m.blocks_[b].body.clear();
  for (const u32 i : body)
    if (const char* why = inst(i, out); why != nullptr) return why;
  m.blocks_[b].body = std::move(out);
  const std::optional<Term> term = m.blocks_[b].term;
  if (term && term->kind == Term::CondBr) {
    if (const auto it = join.find(b); it != join.end()) {
      region(b, it->second, term->cond, term->taken, term->other);
    } else {
      m.blocks_[b].term = Term::cond_br(at(term->cond, 0), term->taken, term->other);
    }
  }
  return nullptr;
}

// The region between the per-lane branch closing `h` and its join `j`, twice:
// the blocks as they are for the first lane, joined in a new block that
// branches for the second lane into a copy of them, which joins in `j`.
void Pairing::region(usize h, usize j, V c, usize t, usize f) {
  std::vector<usize> blocks;
  for (usize x = 0; x < head.size(); ++x)
    if (head[x] == h) blocks.push_back(x);
  const usize first_join = m.new_block();
  // the second lane's copy, from the instructions as they came
  std::map<usize, usize> copy;
  for (const usize x : blocks) copy.insert_or_assign(x, m.new_block());
  std::map<u32, V> local;
  for (const usize x : blocks) {
    const usize cx = copy[x];
    const std::vector<u32> phis = m.blocks_[x].phis;
    for (const u32 i : phis) {
      const Inst inst = m.insts_[i];
      local.insert_or_assign(i, m.make(m.blocks_[cx].phis, inst.ty, inst.op));
    }
    const std::vector<u32> body = m.blocks_[x].body;
    for (const u32 i : body) {
      if (own(i)) continue;
      const Inst inst = m.insts_[i];
      local.insert_or_assign(i, m.make(m.blocks_[cx].body, inst.ty, inst.op));
    }
  }
  const auto second = [&](V v) {
    if (v.kind != V::Inst) return v;
    const auto it = local.find(v.index);
    return it == local.end() ? at(v, 1) : it->second;
  };
  const auto to_copy = [&](usize x) {
    const auto it = copy.find(x);
    return it == copy.end() ? x : it->second;
  };
  for (const usize x : blocks) {
    const usize cx = copy[x];
    std::vector<u32> all = m.blocks_[cx].phis;
    all.insert(all.end(), m.blocks_[cx].body.begin(), m.blocks_[cx].body.end());
    for (const u32 i : all) {
      Op& op = m.insts_[i].op;
      map_operands(op, [&](V& v) { v = second(v); });
      if (op.kind == Op::Phi)
        for (auto& e : op.incoming) e.second = e.second == h ? first_join : to_copy(e.second);
    }
    std::optional<Term> term = m.blocks_[x].term;
    if (term && term->kind == Term::Br) {
      term = Term::br(to_copy(term->taken));
    } else if (term && term->kind == Term::CondBr) {
      term = Term::cond_br(second(term->cond), to_copy(term->taken), to_copy(term->other));
    }
    m.blocks_[cx].term = term;
  }
  // the first lane's: the region itself, joining in the new block
  const auto to_first = [&](usize x) { return x == j ? first_join : x; };
  for (const usize x : blocks) {
    std::vector<u32> body;
    for (const u32 i : m.blocks_[x].body)
      if (!own(i)) body.push_back(i);
    const auto first = [&](V& v) { v = at(v, 0); };
    for (const u32 i : m.blocks_[x].phis) map_operands(m.insts_[i].op, first);
    for (const u32 i : body) map_operands(m.insts_[i].op, first);
    m.blocks_[x].body = std::move(body);
    std::optional<Term>& term = m.blocks_[x].term;
    if (term && term->kind == Term::Br) {
      term = Term::br(to_first(term->taken));
    } else if (term && term->kind == Term::CondBr) {
      term = Term::cond_br(at(term->cond, 0), to_first(term->taken), to_first(term->other));
    }
  }
  m.blocks_[h].term = Term::cond_br(at(c, 0), to_first(t), to_first(f));
  m.blocks_[first_join].term = Term::cond_br(at(c, 1), to_copy(t), to_copy(f));
  // what the region joins, once per lane
  const std::vector<u32> joined = m.blocks_[j].phis;
  for (const u32 i : joined) {
    const Inst inst = m.insts_[i];
    if (inst.op.kind != Op::Phi) {
      m.fail();
      return;
    }
    std::vector<std::pair<V, usize>> a;
    std::vector<std::pair<V, usize>> b;
    for (const auto& [v, q] : inst.op.incoming) {
      a.emplace_back(at(v, 0), q);
      b.emplace_back(second(v), q == h ? first_join : to_copy(q));
    }
    const V first = m.make(m.blocks_[first_join].phis, inst.ty, op_phi(std::move(a)));
    m.insts_[i].op = op_phi(std::move(b));
    map.insert_or_assign(i, std::array{first, V::inst(i)});
  }
}

// One instruction where all 64 lanes are: once if it is uniform and has no
// effect, else once per lane of the thread; a wave operation as the 64-lane
// wave's.
const char* Pairing::inst(u32 i, std::vector<u32>& out) {
  if (i >= m.insts_.size()) return m.pair_panic();
  const Inst inst = m.insts_[i];
  const std::optional<i64> code = m.dx_code(i);
  if (m.failed_) return kPairsPanicked;
  if (code == kWaveLaneIndex || code == kFlatThreadId) return nullptr;  // named before (`map`)
  if (inst.op.kind == Op::Extract && inst.op.a.kind == V::Inst) {
    if (const auto it = ballots.find(inst.op.a.index); it != ballots.end()) {
      // dword 0 is the first lanes' ballot, dword 1 the second lanes'
      if (inst.op.code > 1) return m.pair_panic();
      m.insts_[i].op = op_extract(it->second[inst.op.code], 0);
      out.push_back(i);
      return nullptr;
    }
  }
  if (code && *code >= kWaveIsFirstLane && *code <= kWavePrefixOp && inst.op.kind == Op::Call)
    return wave_op(i, *code, inst.op.code, inst.op.args, inst.ty, out);
  Op a = inst.op;
  Op b = inst.op;
  map_operands(a, [&](V& v) { v = at(v, 0); });
  map_operands(b, [&](V& v) { v = at(v, 1); });
  bool twice = m.writes(i);
  if (!twice) {
    std::vector<V> first;
    std::vector<V> second;
    for_each_operand(a, [&](V v) { first.push_back(v); });
    for_each_operand(b, [&](V v) { second.push_back(v); });
    twice = first != second;
  }
  m.insts_[i].op = std::move(a);
  out.push_back(i);
  if (twice) {
    const V second = m.make(out, inst.ty, std::move(b));
    map.insert_or_assign(i, std::array{V::inst(i), second});
  }
  return nullptr;
}

// A wave operation of the 64-lane wave, where all its lanes are (so all 32
// host lanes are, each with both its lanes):
// - a ballot: the first lanes' ballot (dword 0) and the second lanes'
//   (dword 1);
// - "some lane" / "every lane": of the thread's two lanes joined;
// - the first lane's value: host lane 0's first lane's;
// - the value at a lane: read in the half that holds the lane;
// - a reduction: the first lanes' and the second lanes' combined by its
//   operation;
// - a prefix sum: the first lanes' prefix; for a second lane, all the first
//   lanes' total and the second lanes' prefix.
const char* Pairing::wave_op(u32 i, i64 code, u32 f, const std::vector<V>& args, Ty ty, std::vector<u32>& out) {
  if (args.size() < 2) return kNotKnown;
  const V x = args[1];
  const V xa = at(x, 0);
  const V xb = at(x, 1);
  // the operation with another operand in place of `x`
  const auto with = [&](V operand) {
    std::vector<V> all = args;
    all[1] = operand;
    return op_call(f, std::move(all));
  };
  switch (code) {
    case kWaveBallot: {
      m.insts_[i].op = with(xa);
      out.push_back(i);
      const V second = xa == xb ? V::inst(i) : m.make(out, ty, with(xb));
      ballots.insert_or_assign(i, std::array{V::inst(i), second});
      break;
    }
    case kWaveAny:
    case kWaveAll: {
      V both = xa;
      if (xa != xb) {
        const Ty i1t = m.int_ty(1);
        both = m.make(out, i1t, op_bin(code == kWaveAny ? Bin::Or : Bin::And, xa, xb));
      }
      m.insts_[i].op = with(both);
      out.push_back(i);
      break;
    }
    case kWaveReadFirst:
      m.insts_[i].op = with(xa);
      out.push_back(i);
      break;
    case kWaveReadAt: {
      if (args.size() < 3) return kNotKnown;
      const V lane_of = args[2];
      if (xa == xb) {
        // every lane holds it
        map.insert_or_assign(i, std::array{xa, xa});
        return nullptr;
      }
      const Ty i1t = m.int_ty(1);
      const Ty i32t = m.int_ty(32);
      const V k31 = m.i32_const(31);
      const V k32 = m.i32_const(32);
      const auto read = [&](V l) {
        const V within = m.make(out, i32t, op_bin(Bin::And, l, k31));
        const V a = m.make(out, ty, op_call(f, {args[0], xa, within}));
        const V b = m.make(out, ty, op_call(f, {args[0], xb, within}));
        const V low = m.make(out, i1t, op_cmp(pred::kIult, l, k32));
        return m.make(out, ty, op_select(low, a, b));
      };
      const V la = at(lane_of, 0);
      const V lb = at(lane_of, 1);
      const V a = read(la);
      const V b = la == lb ? a : read(lb);
      map.insert_or_assign(i, std::array{a, b});
      break;
    }
    case kWaveActiveOp:
    case kWaveActiveBit: {
      m.insts_[i].op = with(xa);
      out.push_back(i);
      const V a = V::inst(i);
      const V b = xa == xb ? a : m.make(out, ty, with(xb));
      const std::optional<i64> op = args.size() > 2 ? m.int_value(args[2]) : std::nullopt;
      if (m.failed_) return kPairsPanicked;
      if (!op) return kReduction;
      V both;
      if (code == kWaveActiveOp && *op == 0) {
        both = m.make(out, ty, op_bin(Bin::Add, a, b));
      } else if (code == kWaveActiveOp && (*op == 2 || *op == 3)) {
        const TypeDef* d = m.type_def(ty);
        if (d == nullptr) return m.pair_panic();
        const bool is_float = d->kind == TypeDef::Float;
        const std::optional<i64> sign = args.size() > 3 ? m.int_value(args[3]) : std::nullopt;
        if (m.failed_) return kPairsPanicked;
        const bool is_unsigned = sign == i64{1};
        const bool max = *op == 3;
        // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
        const u32 binary = is_float ? (max ? 35u : 36u) : !is_unsigned ? (max ? 37u : 38u) : (max ? 39u : 40u);
        const u32 g = m.dx_func(is_float ? "binary.f32" : "binary.i32", Attr::ReadNone, ty, std::array{ty, ty});
        const V k = m.i32_const(binary);
        both = m.make(out, ty, op_call(g, {k, a, b}));
      } else if (code == kWaveActiveBit && *op == 0) {
        both = m.make(out, ty, op_bin(Bin::And, a, b));
      } else if (code == kWaveActiveBit && *op == 1) {
        both = m.make(out, ty, op_bin(Bin::Or, a, b));
      } else if (code == kWaveActiveBit && *op == 2) {
        both = m.make(out, ty, op_bin(Bin::Xor, a, b));
      } else {
        return kReduction;
      }
      map.insert_or_assign(i, std::array{both, both});
      break;
    }
    case kWavePrefixOp: {
      m.insts_[i].op = with(xa);
      out.push_back(i);
      const TypeDef* d = m.type_def(ty);
      if (d == nullptr) return m.pair_panic();
      const char* name = nullptr;
      if (d->kind == TypeDef::Int && d->n == 32) {
        name = "waveActiveOp.i32";
      } else if (d->kind == TypeDef::Float) {
        name = "waveActiveOp.f32";
      } else if (d->kind == TypeDef::Double) {
        name = "waveActiveOp.f64";
      } else {
        return kReduction;
      }
      const Ty i8t = m.int_ty(8);
      const u32 g = m.dx_func(name, Attr::NoUnwind, ty, std::array{ty, i8t, i8t});
      const V k = m.i32_const(static_cast<u32>(kWaveActiveOp));
      const V sum = m.i8_const(0);
      if (args.size() < 4) return kNotKnown;
      const V sign = args[3];
      const V total = m.make(out, ty, op_call(g, {k, xa, sum, sign}));
      const V below = m.make(out, ty, with(xb));
      const V second = m.make(out, ty, op_bin(Bin::Add, total, below));
      map.insert_or_assign(i, std::array{V::inst(i), second});
      break;
    }
    default:
      return kNotKnown;
  }
  return nullptr;
}

}  // namespace larp::shader::emit::bitcode
