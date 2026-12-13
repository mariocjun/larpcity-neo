#include "larp/shader/emit/wave.h"

#include <algorithm>
#include <bit>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "larp/shader/resource.h"
#include "larp/shader/rule_trace.h"

namespace larp::shader::emit::wave {

using gfx10::Dpp;
using gfx10::kNull;
using gfx10::Operand;
using gfx10::Valu;
using ir::Inst;
using ir::kExec;
using ir::Program;
using ir::Reg;
using ir::Value;
namespace gf = gfx10::fields;

bool buddies(u64 a, u64 b) noexcept {
  const u32 n = static_cast<u32>(std::popcount(a));
  if (n != static_cast<u32>(std::popcount(b)) || !std::has_single_bit(n) || n == 64) return false;
  const auto run = [n](u64 s) -> std::optional<u32> {
    const u32 first = static_cast<u32>(std::countr_zero(s));
    if (first % n == 0 && (s >> first) == (u64{1} << n) - 1) return first;
    return std::nullopt;
  };
  const auto x = run(a);
  const auto y = run(b);
  if (!x || !y) return false;
  const u32 lo = std::min(*x, *y);
  const u32 hi = std::max(*x, *y);
  return lo % (2 * n) == 0 && hi - lo == n;
}

namespace {

std::optional<Op> op_of(std::string_view name) noexcept {
  // the low dword of a 64-bit sum (`v_add_co_ci_u32` carries into the high
  // one) is the 32-bit sum of the low dwords
  if (name == "v_add_nc_u32" || name == "v_add_co_u32") return Op::AddU;
  if (name == "v_add_f32") return Op::AddF;
  if (name == "v_add_f16") return Op::AddH;
  if (name == "v_min_u32") return Op::MinU;
  if (name == "v_max_u32") return Op::MaxU;
  if (name == "v_min_i32") return Op::MinI;
  if (name == "v_max_i32") return Op::MaxI;
  if (name == "v_min_f32") return Op::MinF;
  if (name == "v_max_f32") return Op::MaxF;
  if (name == "v_or_b32") return Op::Or;
  if (name == "v_and_b32") return Op::And;
  if (name == "v_xor_b32") return Op::Xor;
  return std::nullopt;
}

// Whether `k` leaves the other operand unchanged.
bool identity(Op op, u32 k) noexcept {
  switch (op) {
    case Op::AddU:
    case Op::AddH:
    case Op::Or:
    case Op::Xor:
    case Op::MaxU: return k == 0;
    case Op::AddF: return k == 0 || k == 0x8000'0000u;
    case Op::MinU:
    case Op::And: return k == 0xFFFF'FFFFu;
    case Op::MinI: return k == 0x7FFF'FFFFu;
    case Op::MaxI: return k == 0x8000'0000u;
    case Op::MinF: return k == 0x7F80'0000u;
    case Op::MaxF: return k == 0xFF80'0000u;
  }
  return false;
}

// Counting a lane twice changes the result.
bool counts(Op op) noexcept { return op == Op::AddU || op == Op::AddF || op == Op::AddH || op == Op::Xor; }

// A lane's value inside a section.
struct Sym {
  enum Kind : u8 {
    Unknown,
    K,
    // The lane's own value of a VGPR value from before the section.
    Own,
    // A uniform value from before the section.
    Uni,
    // `op` over `lanes` of `mask ? src : ident` (no `op`: one lane).
    Red,
    // Low (`!high`) or high (`high`) 32 bits of the 64-bit float sum over
    // `lanes` of `mask ? f64(src, hi) : 0.0`.
    Red64F,
  };
  Kind kind = Unknown;
  bool has_op = false;  // Red
  Op op = Op::AddU;     // Red with has_op
  bool high = false;    // Red64F
  u32 k = 0;            // K: the constant; Red: the identity
  Value src;            // Own, Uni: the value; Red: src; Red64F: the low dword
  Value hi;             // Red64F
  Value mask;           // Red, Red64F
  u64 lanes = 0;        // Red, Red64F

  static Sym constant(u32 k) noexcept {
    Sym s;
    s.kind = K, s.k = k;
    return s;
  }
  static Sym own(Value v) noexcept {
    Sym s;
    s.kind = Own, s.src = v;
    return s;
  }
  static Sym uni(Value v) noexcept {
    Sym s;
    s.kind = Uni, s.src = v;
    return s;
  }
  static Sym red(std::optional<Op> op, Value src, Value mask, u32 ident, u64 lanes) noexcept {
    Sym s;
    s.kind = Red, s.has_op = op.has_value(), s.op = op.value_or(Op::AddU);
    s.src = src, s.mask = mask, s.k = ident, s.lanes = lanes;
    return s;
  }
  static Sym red64(Value lo, Value hi, Value mask, u64 lanes, bool high) noexcept {
    Sym s;
    s.kind = Red64F, s.src = lo, s.hi = hi, s.mask = mask, s.lanes = lanes, s.high = high;
    return s;
  }
  friend bool operator==(const Sym&, const Sym&) = default;
};

using Lanes = std::vector<Sym>;
using VecMap = std::unordered_map<u32, Lanes>;
using UniMap = std::unordered_map<u32, Sym>;

// The lane `l` reads with DPP, whether it reads 0 instead, and whether it
// writes; none for patterns not modelled.
struct DppLane {
  u32 src = 0;
  bool zero = false;
  bool on = false;
};
std::optional<DppLane> dpp_lane(const Dpp& d, u32 l) noexcept {
  if (d.kind == Dpp::Lanes) return DppLane{(l & ~7u) | ((d.sel >> (3 * (l & 7))) & 7), false, true};
  const u32 ctrl = d.ctrl;
  const u32 row = l & ~15u, pos = l & 15, n = ctrl & 15;
  const bool enabled = ((u32{d.row_mask} >> ((l >> 4) & 3)) & 1) != 0 && ((u32{d.bank_mask} >> ((l >> 2) & 3)) & 1) != 0;
  u32 src = 0;
  bool inside = true;
  if (ctrl <= 0xFF) {
    src = (l & ~3u) | ((ctrl >> (2 * (l & 3))) & 3);
  } else if (ctrl >= 0x101 && ctrl <= 0x10F) {
    src = l + n, inside = pos + n < 16;
  } else if (ctrl >= 0x111 && ctrl <= 0x11F) {
    src = l - n, inside = pos >= n;
  } else if (ctrl >= 0x121 && ctrl <= 0x12F) {
    src = row | ((pos - n) & 15);
  } else if (ctrl == 0x140) {
    src = l ^ 15;
  } else if (ctrl == 0x141) {
    src = l ^ 7;
  } else if (ctrl >= 0x150 && ctrl <= 0x15F) {
    src = row | n;
  } else if (ctrl >= 0x160 && ctrl <= 0x16F) {
    src = l ^ n;
  } else {
    return std::nullopt;
  }
  if (inside) return DppLane{src, false, enabled};
  if (d.bound_ctrl) return DppLane{l, true, enabled};
  return DppLane{l, false, false};
}

Sym combine(Op op, const Sym& a, const Sym& b) noexcept {
  if (a.kind == Sym::K && identity(op, a.k)) return b;
  if (b.kind == Sym::K && identity(op, b.k)) return a;
  if (a.kind == Sym::Red && b.kind == Sym::Red && a.src == b.src && a.mask == b.mask && a.k == b.k &&
      identity(op, a.k) && (!a.has_op || a.op == op) && (!b.has_op || b.op == op) &&
      (!counts(op) || (a.lanes & b.lanes) == 0) && (op != Op::AddH || buddies(a.lanes, b.lanes))) {
    return Sym::red(op, a.src, a.mask, a.k, a.lanes | b.lanes);
  }
  return {};
}

// The constant an `s_mov` gives a lane mask.
std::optional<u64> constant(const Inst& inst) noexcept {
  const auto* sop = std::get_if<gf::Sop>(&inst.fields);
  if (!sop || sop->src.empty()) return std::nullopt;
  const bool wide = inst.name() == "s_mov_b64";
  const Operand& s = sop->src.front();
  switch (s.kind) {
    case Operand::Scalar: return s.code == kNull ? std::optional<u64>{0} : std::nullopt;
    case Operand::Const: {
      if (s.code >= 128 && s.code <= 208) {
        const auto x = resource::inline_constant(s.code);
        if (!x) return std::nullopt;
        return wide ? static_cast<u64>(static_cast<i64>(static_cast<i32>(*x))) : u64{*x};
      }
      if (wide) return std::nullopt;
      const auto x = resource::inline_constant(s.code);
      return x ? std::optional<u64>{*x} : std::nullopt;
    }
    case Operand::Literal: return u64{s.literal};
    default: return std::nullopt;
  }
}

std::optional<Shape> single(const Sym& s, u64 all) noexcept {
  switch (s.kind) {
    case Sym::K: return Shape::constant(s.k);
    case Sym::Own:
    case Sym::Uni: return Shape::value(s.src);
    case Sym::Red:
      if (s.has_op && s.lanes == all) return Shape::active(s.op, s.src, s.mask, s.k);
      return std::nullopt;
    case Sym::Red64F:
      if (s.lanes == all) return Shape::active_f64(s.src, s.hi, s.mask, s.high);
      return std::nullopt;
    default: return std::nullopt;
  }
}

std::optional<Shape> per_lane(const Lanes& lanes, u64 all) {
  if (lanes.empty()) return std::nullopt;
  const Sym& first = lanes[0];
  using Own = std::tuple<Value, Value, u32>;
  const auto own = [](usize l, const Sym& s) -> std::optional<Own> {
    if (s.kind == Sym::Red && !s.has_op && s.lanes == (u64{1} << l)) return Own{s.src, s.mask, s.k};
    return std::nullopt;
  };
  if (const auto m = own(0, first)) {
    bool every = true;
    for (usize l = 0; l < lanes.size() && every; ++l) every = own(l, lanes[l]) == m;
    if (every) return Shape::masked(std::get<0>(*m), std::get<1>(*m), std::get<2>(*m));
  }
  if (std::ranges::all_of(lanes, [&](const Sym& s) { return s == first; })) return single(first, all);
  // Prefixes: lane l holds lanes 0..l (exclusive) or 0..=l (inclusive).
  using Meta = std::tuple<Value, Value, u32, bool>;
  std::optional<Meta> meta;
  std::optional<Op> op_found;
  for (usize l = 0; l < lanes.size(); ++l) {
    const Sym& s = lanes[l];
    const u64 below = (u64{1} << l) - 1;
    if (s.kind != Sym::Red) {
      // Lane 0 of an exclusive prefix holds the identity.
      if (s.kind == Sym::K && l == 0) continue;
      return std::nullopt;
    }
    const u64 set = s.lanes;
    const bool inclusive = set == (below | (u64{1} << l));
    if (!inclusive && set != below) return std::nullopt;
    if (l == 0 && !inclusive) return std::nullopt;
    if (!s.has_op && std::popcount(set) != 1) return std::nullopt;
    const Meta lane_meta{s.src, s.mask, s.k, inclusive};
    if (!meta) meta = lane_meta;
    else if (*meta != lane_meta) return std::nullopt;
    if (s.has_op) {
      if (!op_found) op_found = s.op;
      else if (*op_found != s.op) return std::nullopt;
    }
  }
  if (!meta || !op_found) return std::nullopt;
  const auto [src, mask, ident, inclusive] = *meta;
  const Op op = *op_found;
  if (!identity(op, ident)) return std::nullopt;
  if (first.kind == Sym::K) {
    if (inclusive || first.k != ident) return std::nullopt;
  } else if (first.kind == Sym::Red) {
    if (!inclusive) return std::nullopt;
  } else {
    return std::nullopt;
  }
  return Shape::prefix(op, src, mask, ident, inclusive);
}

// The shape of each value, where every lane agrees on one.
std::map<Value, Shape> shapes(const VecMap& vec, const UniMap& uni, u32 wave) {
  const u64 all = wave == 64 ? ~u64{0} : u64{0xFFFF'FFFFu};
  std::map<Value, Shape> out;
  for (const auto& [v, s] : uni)
    if (const auto sh = single(s, all)) out.insert_or_assign(Value{v}, *sh);
  for (const auto& [v, lanes] : vec)
    if (const auto sh = per_lane(lanes, all)) out.insert_or_assign(Value{v}, *sh);
  return out;
}

// The 32-bit number of a constant operand.
std::optional<u32> number(const Operand* op) noexcept {
  if (!op) return std::nullopt;
  if (op->kind == Operand::Const) return resource::inline_constant(op->code);
  if (op->kind == Operand::Literal) return op->literal;
  return std::nullopt;
}

struct Sim {
  u32 wave;
  VecMap vec;
  UniMap uni;

  [[nodiscard]] Lanes one(const Sym& s) const { return Lanes(wave, s); }
  [[nodiscard]] Lanes unknown() const { return Lanes(wave, Sym{}); }

  // A scalar or constant source, the same in every lane.
  [[nodiscard]] Sym uniform(const Inst& inst, const Operand& op) const {
    switch (op.kind) {
      case Operand::Scalar: {
        if (op.code == kNull) return {};
        const auto x = inst.read(Reg::s(op.code));
        if (!x) return {};
        const auto it = uni.find(x->id);
        return it != uni.end() ? it->second : Sym::uni(*x);
      }
      case Operand::Const: {
        const auto k = resource::inline_constant(op.code);
        return k ? Sym::constant(*k) : Sym{};
      }
      case Operand::Literal: return Sym::constant(op.literal);
      default: return {};
    }
  }
  // A source as each lane holds it.
  [[nodiscard]] Lanes lanes(const Inst& inst, const Operand& op) const {
    if (op.kind == Operand::Vector) {
      const auto x = inst.read(Reg::v(op.code));
      if (!x) return unknown();
      const auto it = vec.find(x->id);
      return it != vec.end() ? it->second : one(Sym::own(*x));
    }
    return one(uniform(inst, op));
  }
};

const Operand* at(const std::vector<Operand>& src, usize k) noexcept { return k < src.size() ? &src[k] : nullptr; }

std::map<Value, Shape> simulate(std::span<const Inst> insts, u32 wave, Value saved) {
  const u64 all = wave == 64 ? ~u64{0} : u64{0xFFFF'FFFFu};
  const u64 low = 0xFFFF'FFFFu;
  u64 exec = all;
  Sim sim{wave, {}, {}};
  VecMap& vec = sim.vec;
  UniMap& uni = sim.uni;
  // Masks the section derives from the saved EXEC (`s_and` with it).
  std::vector<Value> masked{saved};
  const auto is_masked = [&](Value v) { return std::ranges::find(masked, v) != masked.end(); };
  for (const Inst& inst : insts) {
    const std::string_view name = inst.name();
    if (inst.write(Reg::s(kExec))) {
      // Constant lane sets (prefix sums); anything else ends what the
      // simulation can follow.
      const auto k = name.starts_with("s_mov_b") ? constant(inst) : std::nullopt;
      if (!k) return shapes(vec, uni, wave);
      exec = (name == "s_mov_b64" ? *k : ((exec & ~low) | (*k & low))) & all;
      continue;
    }
    if (inst.write(Reg::s(kExec + 1u))) {
      const auto k = name.starts_with("s_mov_b") ? constant(inst) : std::nullopt;
      if (!k) return shapes(vec, uni, wave);
      exec = ((exec & low) | ((*k & low) << 32)) & all;
      continue;
    }
    if (const auto* sop = std::get_if<gf::Sop>(&inst.fields)) {
      if (name.starts_with("s_and_b") && std::ranges::any_of(sop->src, [&](const Operand& o) {
            if (o.kind != Operand::Scalar) return false;
            const auto v = inst.read(Reg::s(o.code));
            return v && is_masked(*v);
          })) {
        for (const auto& [reg, w] : inst.writes) {
          if (reg.is_s()) {
            masked.push_back(w);
            break;
          }
        }
      }
      if (name == "s_mov_b32" && sop->dst && sop->dst->kind == Operand::Scalar && !sop->src.empty() &&
          sop->dst->code != kNull) {
        if (const auto w = inst.write(Reg::s(sop->dst->code)))
          uni.insert_or_assign(w->id, sim.uniform(inst, sop->src.front()));
      }
      for (const auto& w : inst.writes) uni.try_emplace(w.second.id, Sym{});
      continue;
    }
    const auto* vp = std::get_if<Valu>(&inst.fields);
    if (!vp) {
      for (const auto& w : inst.writes) vec.insert_or_assign(w.second.id, sim.unknown());
      continue;
    }
    const Valu& v = *vp;
    const bool modifiers = v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 || v.sdwa.has_value();
    if (name == "v_readlane_b32") {
      const Operand* src = at(v.src, 0);
      const Operand* lane = at(v.src, 1);
      if (!v.dst || v.dst->kind != Operand::Scalar || !src || !lane) continue;
      const auto l = number(lane);
      const Lanes x = sim.lanes(inst, *src);
      if (const auto w = inst.write(Reg::s(v.dst->code)))
        uni.insert_or_assign(w->id, l && *l < x.size() ? x[*l] : Sym{});
      continue;
    }
    if (name == "v_add_f64" && !modifiers && !v.dpp && v.dst && v.dst->kind == Operand::Vector) {
      const u8 dreg = v.dst->code;
      const u8 dnext = static_cast<u8>(dreg + 1);
      const auto dst_lo = inst.write(Reg::v(dreg));
      const auto dst_hi = inst.write(Reg::v(dnext));
      if (dst_lo && dst_hi) {
        using Pair = std::pair<Lanes, Lanes>;
        const auto pair_lanes = [&](const Operand* op) -> std::optional<Pair> {
          if (!op) return std::nullopt;
          const u8 next = static_cast<u8>(op->code + 1);
          if (op->kind == Operand::Vector)
            return Pair{sim.lanes(inst, Operand::vector(op->code, 1)), sim.lanes(inst, Operand::vector(next, 1))};
          if (op->kind == Operand::Scalar && op->code != kNull)
            return Pair{sim.lanes(inst, Operand::scalar(op->code, 1)), sim.lanes(inst, Operand::scalar(next, 1))};
          return std::nullopt;
        };
        const Lanes old_lo = sim.lanes(inst, Operand::vector(dreg, 1));
        const Lanes old_hi = sim.lanes(inst, Operand::vector(dnext, 1));
        // (low dword, high dword, mask, lanes) of one 64-bit term.
        using Term = std::tuple<Value, Value, Value, u64>;
        const auto f64_term = [](const Sym& lo, const Sym& hi) -> std::optional<Term> {
          if (lo.kind == Sym::Red && hi.kind == Sym::Red && !lo.has_op && !hi.has_op && lo.k == 0 && hi.k == 0 &&
              lo.mask == hi.mask && lo.lanes == hi.lanes)
            return Term{lo.src, hi.src, lo.mask, lo.lanes};
          if (lo.kind == Sym::Red64F && hi.kind == Sym::Red64F && !lo.high && hi.high && lo.src == hi.src &&
              lo.hi == hi.hi && lo.mask == hi.mask && lo.lanes == hi.lanes)
            return Term{lo.src, lo.hi, lo.mask, lo.lanes};
          return std::nullopt;
        };
        Lanes out_lo = sim.unknown();
        Lanes out_hi = sim.unknown();
        const auto a = pair_lanes(at(v.src, 0));
        const auto b = pair_lanes(at(v.src, 1));
        if (a && b) {
          for (usize l = 0; l < wave; ++l) {
            Sym rl, rh;
            const auto ta = f64_term(a->first[l], a->second[l]);
            const auto tb = f64_term(b->first[l], b->second[l]);
            if (ta && tb && std::get<0>(*ta) == std::get<0>(*tb) && std::get<1>(*ta) == std::get<1>(*tb) &&
                std::get<2>(*ta) == std::get<2>(*tb) && (std::get<3>(*ta) & std::get<3>(*tb)) == 0) {
              const u64 both = std::get<3>(*ta) | std::get<3>(*tb);
              rl = Sym::red64(std::get<0>(*ta), std::get<1>(*ta), std::get<2>(*ta), both, false);
              rh = Sym::red64(std::get<0>(*ta), std::get<1>(*ta), std::get<2>(*ta), both, true);
            }
            const bool on = ((exec >> l) & 1) != 0;
            out_lo[l] = on ? rl : old_lo[l];
            out_hi[l] = on ? rh : old_hi[l];
          }
        }
        vec.insert_or_assign(dst_lo->id, std::move(out_lo));
        vec.insert_or_assign(dst_hi->id, std::move(out_hi));
        continue;
      }
    }
    if (!v.dst || v.dst->kind != Operand::Vector) {
      for (const auto& w : inst.writes) uni.insert_or_assign(w.second.id, Sym{});
      continue;
    }
    const u8 dreg = v.dst->code;
    const auto dst = inst.write(Reg::v(dreg));
    if (!dst) continue;
    const Lanes old = sim.lanes(inst, Operand::vector(dreg, 1));
    // src0 as each lane fetches it (DPP), with the lanes that write.
    std::optional<Lanes> src0;
    if (const Operand* o = at(v.src, 0)) src0 = sim.lanes(inst, *o);
    u64 writes = exec;
    std::optional<Lanes> fetched;
    if (v.dpp && src0) {
      if (exec != all) {
        vec.insert_or_assign(dst->id, sim.unknown());
        continue;
      }
      Lanes f;
      f.reserve(wave);
      bool ok = true;
      for (u32 l = 0; l < wave; ++l) {
        const auto d = dpp_lane(*v.dpp, l);
        if (d && d->src < wave) {
          f.push_back(d->zero ? Sym::constant(0) : (*src0)[d->src]);
          if (!d->on) writes &= ~(u64{1} << l);
        } else {
          ok = false;
        }
      }
      if (ok) fetched = std::move(f);
    } else if (!v.dpp && src0) {
      fetched = std::move(src0);
    }
    const auto src = [&](usize k) -> std::optional<Lanes> {
      const Operand* o = at(v.src, k);
      return o ? std::optional<Lanes>{sim.lanes(inst, *o)} : std::nullopt;
    };
    Lanes result;
    if (modifiers || !fetched) {
      result = sim.unknown();
    } else if (name == "v_mov_b32") {
      result = std::move(*fetched);
    } else if (name == "v_bfrev_b32") {
      result.reserve(wave);
      for (const Sym& s : *fetched) {
        if (s.kind != Sym::K) {
          result.emplace_back();
          continue;
        }
        // The bits of the constant in reverse order.
        u32 r = 0;
        for (u32 bit = 0; bit < 32; ++bit) r |= ((s.k >> bit) & 1) << (31 - bit);
        result.push_back(Sym::constant(r));
      }
    } else if (name == "v_cndmask_b32") {
      const Lanes& a = *fetched;
      std::optional<Value> mask;
      if (const Operand* o = at(v.src, 2); o && o->kind == Operand::Scalar) mask = inst.read(Reg::s(o->code));
      const Lanes b = src(1).value_or(Lanes{});
      result.reserve(wave);
      for (usize l = 0; l < wave; ++l) {
        if (a[l].kind == Sym::K && l < b.size() && b[l].kind == Sym::Own && mask && is_masked(*mask))
          result.push_back(Sym::red(std::nullopt, b[l].src, *mask, a[l].k, u64{1} << l));
        else
          result.emplace_back();
      }
    } else if (name == "v_permlanex16_b32") {
      // Lanes of each row read the other row of their half; lane i's pick is
      // nibble i of {src2, src1}.
      const Lanes& a = *fetched;
      const auto s1 = number(at(v.src, 1));
      const auto s2 = number(at(v.src, 2));
      if (s1 && s2) {
        const u64 s = u64{*s1} | (u64{*s2} << 32);
        result.reserve(wave);
        for (u32 l = 0; l < wave; ++l) {
          const u32 other = (l & ~31u) | ((l & 16) ^ 16);
          const u32 pick = static_cast<u32>((s >> (4 * (l & 15))) & 15);
          result.push_back(a[other | pick]);
        }
      } else {
        result = sim.unknown();
      }
    } else if (name == "v_sub_nc_u32") {
      // A prefix sum less the lane's own term: the exclusive one.
      const Lanes& a = *fetched;
      const Lanes b = src(1).value_or(Lanes{});
      const auto sum = [](const Sym& s) {
        return s.kind == Sym::Red && (!s.has_op || s.op == Op::AddU) && s.k == 0;
      };
      result.reserve(wave);
      for (usize l = 0; l < wave; ++l) {
        if (l < b.size() && sum(a[l]) && sum(b[l]) && a[l].src == b[l].src && a[l].mask == b[l].mask &&
            (a[l].lanes & b[l].lanes) == b[l].lanes) {
          const u64 rest = a[l].lanes & ~b[l].lanes;
          result.push_back(rest == 0 ? Sym::constant(0) : Sym::red(Op::AddU, a[l].src, a[l].mask, 0, rest));
        } else {
          result.emplace_back();
        }
      }
    } else {
      const Lanes& a = *fetched;
      const auto op = op_of(name);
      const auto b = src(1);
      if (op && b) {
        result.reserve(wave);
        for (usize l = 0; l < wave; ++l) result.push_back(combine(*op, a[l], (*b)[l]));
      } else {
        result = sim.unknown();
      }
    }
    Lanes merged(wave);
    for (usize l = 0; l < wave; ++l) merged[l] = ((writes >> l) & 1) != 0 ? result[l] : old[l];
    vec.insert_or_assign(dst->id, std::move(merged));
  }
  return shapes(vec, uni, wave);
}

// The register a saveexec saves EXEC in.
u8 saved_code(const Inst& inst) noexcept {
  const auto* sop = std::get_if<gf::Sop>(&inst.fields);
  if (sop && sop->dst && sop->dst->kind == Operand::Scalar) return sop->dst->code;
  return kNull;
}

}  // namespace

std::map<usize, Section> sections(const Program& p, usize block) {
  std::map<usize, Section> out;
  if (block >= p.blocks.size()) return out;
  const std::vector<Inst>& insts = p.blocks[block].insts;
  const u32 wave = p.wave64 ? 64 : 32;
  for (usize i = 0; i < insts.size();) {
    const Inst& inst = insts[i];
    const std::string_view name = inst.name();
    // EXEC becomes every lane: `s_or_saveexec -1` or `s_nand_saveexec 0`.
    std::optional<Operand> every;
    if (name == "s_or_saveexec_b64" || name == "s_or_saveexec_b32") every = Operand::constant(193);
    else if (name == "s_nand_saveexec_b64" || name == "s_nand_saveexec_b32") every = Operand::constant(128);
    const auto* sop = std::get_if<gf::Sop>(&inst.fields);
    const bool start = every && sop && !sop->src.empty() && sop->src.front() == *every;
    std::optional<Value> saved;
    if (start && sop->dst && sop->dst->kind == Operand::Scalar) saved = inst.write(Reg::s(sop->dst->code));
    if (!saved) {
      ++i;
      continue;
    }
    const Reg from = Reg::s(saved_code(inst));
    std::optional<usize> end;
    for (usize j = i + 1; j < insts.size() && !end; ++j)
      if (insts[j].write(Reg::s(kExec)) && insts[j].read(from) == saved) end = j;
    if (!end) break;
    out.insert_or_assign(i, Section{*end, simulate(std::span(insts).subspan(i + 1, *end - i - 1), wave, *saved)});
    i = *end + 1;
  }
  if (!out.empty()) trace::record_rule(trace::RuleId::P8_WaveAnalysis);
  return out;
}

}  // namespace larp::shader::emit::wave
