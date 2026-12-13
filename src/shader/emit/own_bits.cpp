// Port of larp-shader emit/own_bits.rs; see own_bits.h.
#include "larp/shader/emit/own_bits.h"

#include <algorithm>
#include <array>
#include <expected>
#include <map>
#include <optional>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "larp/shader/emit/lower.h"
#include "larp/shader/emit/wave.h"
#include "larp/shader/gfx10_fields.h"
#include "larp/shader/resource.h"
#include "larp/shader/rule_trace.h"

namespace larp::shader::emit::own_bits {

namespace {

using gfx10::Fields;
using gfx10::Operand;
using ir::Exit;
using ir::Inst;
using ir::Program;
using ir::Reg;
using ir::Value;
using structure::Atom;
using structure::Bool;
using structure::LaneExit;
using structure::Structured;
using wave::Shape;

using Why = std::string_view;
using Site = std::pair<usize, usize>;
// Where and why a wave OR is not such a loop.
using Refusal = std::pair<usize, Why>;

constexpr Why kUsed = "a wave OR used as data";
constexpr Why kNoLoop = "a wave OR that steers no loop over its bits";
constexpr Why kShape = "a loop over a wave OR's bits of another shape";
constexpr Why kTest = "a loop over a wave OR's bits whose lanes do not test their own bit";
constexpr Why kLeaves = "a value of a round over a wave OR's bits that outlives the round";
constexpr Why kEffect = "an effect in a loop over a wave OR's bits outside the lanes' own bits";
constexpr Why kCross = "a cross-lane step in a loop over a wave OR's bits outside the lanes' own bits";
constexpr Why kExit = "a loop over a wave OR's bits left another way";
constexpr Why kStale = "a lane's own-bit test used outside its round";
constexpr Why kMask = "a wave OR over a mask a running lane may be outside";

constexpr usize kNoBlock = ~usize{0};

struct User {
  enum Kind : u8 { Inst, Phi };
  Kind kind = Inst;
  usize block = 0;
  usize index = 0;
  friend constexpr bool operator==(const User&, const User&) = default;
};

struct Arg {
  enum Kind : u8 { Val, K, Other };
  Kind kind = Other;
  Value v{};
  u32 k = 0;
  static constexpr Arg val(Value x) noexcept { return {Val, x, 0}; }
  static constexpr Arg constant(u32 x) noexcept { return {K, {}, x}; }
  static constexpr Arg other() noexcept { return {Other, {}, 0}; }
  friend constexpr bool operator==(const Arg&, const Arg&) = default;
};

[[nodiscard]] bool exec(Reg r) noexcept { return r.is_s() && (r.n() == ir::kExec || r.n() == ir::kExec + 1); }

[[nodiscard]] std::unexpected<Refusal> refuse(usize at, Why why) { return std::unexpected(Refusal{at, why}); }

// The values instruction `i` of block `b` uses: what its operands read,
// without EXEC (lane masks are followed as booleans) and without the old
// value of a VGPR it writes, which only lanes outside a guard keep.
[[nodiscard]] std::vector<Value> used(const Program& p, const Structured& st, usize b, usize i) {
  const Inst& inst = p.blocks[b].insts[i];
  const std::vector<Reg> ops = ir::operand_reads(p, inst);
  const bool guarded = st.guards[b][i].has_value();
  std::vector<Value> out;
  for (const auto& [r, v] : inst.reads) {
    bool keep = true;
    if (exec(r)) {
      keep = false;
    } else if (r.is_v()) {
      keep = std::ranges::find(ops, r) != ops.end() || guarded;
    }
    if (keep) out.push_back(v);
  }
  return out;
}

[[nodiscard]] std::optional<Value> value(const Inst& inst, const Operand& op) {
  if (op.kind == Operand::Scalar && op.code != gfx10::kNull) return inst.read(Reg::s(op.code));
  if (op.kind == Operand::Vector) return inst.read(Reg::v(op.code));
  return std::nullopt;
}

// The sources of a scalar or unmodified vector operation.
[[nodiscard]] std::vector<Arg> args(const Inst& inst) {
  const std::vector<Operand>* src = nullptr;
  if (const auto* s = std::get_if<gfx10::fields::Sop>(&inst.fields)) {
    src = &s->src;
  } else if (const auto* v = std::get_if<gfx10::Valu>(&inst.fields)) {
    if (!v->dpp && !v->sdwa && v->abs == 0 && v->neg == 0 && !v->clamp && v->omod == 0) src = &v->src;
  }
  std::vector<Arg> out;
  if (src == nullptr) return out;
  for (const Operand& o : *src) {
    if (const std::optional<Value> v = value(inst, o)) {
      out.push_back(Arg::val(*v));
    } else if (o.kind == Operand::Const) {
      const std::optional<u32> k = resource::inline_constant(o.code);
      out.push_back(k ? Arg::constant(*k) : Arg::other());
    } else if (o.kind == Operand::Literal) {
      out.push_back(Arg::constant(o.literal));
    } else {
      out.push_back(Arg::other());
    }
  }
  return out;
}

// The other source of a two-source operation that reads `a`.
[[nodiscard]] std::optional<Arg> other(const Inst& inst, Value a) {
  const std::vector<Arg> s = args(inst);
  if (s.size() != 2) return std::nullopt;
  if (s[0] == Arg::val(a)) return s[1];
  if (s[1] == Arg::val(a)) return s[0];
  return std::nullopt;
}

// The scalar (not SCC) or vector dword an instruction writes, if it writes one.
[[nodiscard]] std::optional<Value> result(const Inst& inst) {
  std::optional<Value> only;
  for (const auto& [r, v] : inst.writes) {
    if (r.is_scc()) continue;
    if (only) return std::nullopt;
    only = v;
  }
  return only;
}

// The same test as `wave_local`'s and `Lower::inst`'s `effect`, and the
// messages a program sends.
[[nodiscard]] bool effect(const Inst& inst) {
  const std::string_view name = inst.name();
  return std::holds_alternative<gfx10::fields::Exp>(inst.fields) ||
         (std::holds_alternative<gfx10::fields::Flat>(inst.fields) && !name.starts_with("global_load_")) ||
         name.contains("store") || name.contains("atomic") ||
         (std::holds_alternative<gfx10::fields::Ds>(inst.fields) &&
          !(name.starts_with("ds_read") || name.starts_with("ds_swizzle") || name.contains("permute"))) ||
         name == "s_barrier" || name == "s_sendmsg" || name == "s_sendmsghalt";
}

[[nodiscard]] bool scalar_compare(std::string_view name) noexcept {
  return name == "s_cmp_eq_u32" || name == "s_cmp_lg_u32" || name == "s_cmp_eq_i32" || name == "s_cmp_lg_i32";
}

struct Ctx {
  const Program& p;
  const Structured& st;
  std::map<Value, std::vector<User>> users;
  // The instruction writing each value.
  std::map<Value, Site> def;
  // Values an instruction reads, directly or through joins.
  std::set<Value> live;
  std::vector<usize> idom;
  std::vector<std::map<usize, wave::Section>> sections;

  Ctx(const Program& program, const Structured& structured) : p(program), st(structured) {
    for (usize b = 0; b < p.blocks.size(); ++b) {
      const ir::Block& block = p.blocks[b];
      for (usize k = 0; k < block.phis.size(); ++k) {
        for (const Value a : block.phis[k].args) users[a].push_back(User{User::Phi, b, k});
      }
      for (usize i = 0; i < block.insts.size(); ++i) {
        for (const Value v : used(p, st, b, i)) {
          users[v].push_back(User{User::Inst, b, i});
          live.insert(v);
        }
        for (const auto& w : block.insts[i].writes) def.insert_or_assign(w.second, Site{b, i});
      }
    }
    // through joins
    bool changed = true;
    while (changed) {
      changed = false;
      for (const ir::Block& block : p.blocks) {
        for (const ir::Phi& phi : block.phis) {
          if (live.contains(phi.value)) {
            for (const Value a : phi.args) changed |= live.insert(a).second;
          }
        }
      }
    }
    const std::vector<usize> order = ir::reverse_postorder(p.blocks);
    std::vector<usize> index(p.blocks.size(), kNoBlock);
    for (usize n = 0; n < order.size(); ++n) index[order[n]] = n;
    idom = ir::idoms(p.blocks, order, index);
    sections.reserve(p.blocks.size());
    for (usize b = 0; b < p.blocks.size(); ++b) sections.push_back(wave::sections(p, b));
  }

  [[nodiscard]] const Inst& inst(Site u) const { return p.blocks[u.first].insts[u.second]; }

  [[nodiscard]] usize at(Site u) const { return inst(u).machine.offset; }

  // Whether block `a` dominates block `b`.
  [[nodiscard]] bool dominates(usize a, usize b) const {
    for (;;) {
      if (a == b) return true;
      const usize d = b < idom.size() ? idom[b] : kNoBlock;
      if (d == b || d == kNoBlock) return false;
      b = d;
    }
  }

  [[nodiscard]] const std::vector<User>* users_of(Value v) const {
    const auto it = users.find(v);
    return it == users.end() ? nullptr : &it->second;
  }

  [[nodiscard]] std::vector<Site> readers(Value v) const {
    std::vector<Site> out;
    if (const auto* us = users_of(v)) {
      for (const User& u : *us) {
        if (u.kind == User::Inst) out.emplace_back(u.block, u.index);
      }
    }
    std::ranges::sort(out);
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
  }

  // The joins reading `v` whose value something reads.
  [[nodiscard]] std::vector<Site> joins(Value v) const {
    std::vector<Site> out;
    if (const auto* us = users_of(v)) {
      for (const User& u : *us) {
        if (u.kind == User::Phi && live.contains(p.blocks[u.block].phis[u.index].value)) {
          out.emplace_back(u.block, u.index);
        }
      }
    }
    std::ranges::sort(out);
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
  }

  // The loop of header `h`: the blocks that reach one of its back edges without passing it.
  [[nodiscard]] std::vector<bool> natural_loop(usize h) const {
    std::vector<bool> inside(p.blocks.size(), false);
    std::vector<usize> work;
    for (const usize q : p.blocks[h].preds) {
      if (dominates(h, q)) work.push_back(q);
    }
    if (work.empty()) return inside;
    inside[h] = true;
    while (!work.empty()) {
      const usize b = work.back();
      work.pop_back();
      if (inside[b]) continue;
      inside[b] = true;
      for (const usize q : p.blocks[b].preds) work.push_back(q);
    }
    return inside;
  }

  // Whether `b` holds only in lanes where `a` does.
  [[nodiscard]] bool implied(Bool b, const Atom& a, std::map<Bool, bool>& memo) const {
    if (b == structure::kFalse) return true;
    if (const auto it = memo.find(b); it != memo.end()) return it->second;
    bool r = false;
    if (const auto node = st.bools.node(b)) {
      const auto& [x, lo, hi] = *node;
      if (x == a) {
        r = lo == structure::kFalse;
      } else {
        r = implied(lo, a, memo) && implied(hi, a, memo);
      }
    }
    memo.insert_or_assign(b, r);
    return r;
  }

  struct Branch {
    Site place;
    usize set = 0;
    usize clear = 0;
  };
  // The conditional branch reading `scc`, as (its place, the block it goes to
  // when SCC is set, the other one).
  [[nodiscard]] std::optional<Branch> branch(Value scc) const {
    const std::vector<Site> rs = readers(scc);
    if (rs.size() != 1) return std::nullopt;
    const Site u = rs[0];
    const Exit& exit = p.blocks[u.first].exit;
    if (exit.kind != Exit::Branch) return std::nullopt;
    if (u.second + 1 != p.blocks[u.first].insts.size()) return std::nullopt;
    const std::string_view name = inst(u).name();
    if (name == "s_cbranch_scc1") return Branch{u, exit.taken, exit.not_taken};
    if (name == "s_cbranch_scc0") return Branch{u, exit.not_taken, exit.taken};
    return std::nullopt;
  }

  // One wave OR `t` of `x` over the lanes of `mask`, left by a section of
  // block `sb`: the VGPR values its loop keeps alike, or where and why it is
  // not such a loop.
  [[nodiscard]] std::expected<std::vector<Value>, Refusal> site(usize sb, Value t, Value x, Value mask) const {
    const usize n = p.blocks.size();
    const usize here = p.blocks[sb].offset;
    const auto is_mask = [&](Value v) { return st.masks.contains(v) || st.highs.contains(v); };
    // every lane that runs the section is one of the lanes ORed
    const auto mb_it = st.masks.find(mask);
    if (mb_it == st.masks.end()) return refuse(here, kMask);
    const Bool mb = mb_it->second;
    {
      const std::array<std::pair<Bool, bool>, 2> both{{{st.reach[sb], true}, {mb, false}}};
      if (st.bools.meet(both)) return refuse(here, kMask);
    }
    // ---- the bits still to visit, and the loop's own steps ----
    std::set<Value> rem{t};
    std::set<Site> pattern;
    std::vector<Value> alike;
    // an unguarded copy
    const auto copy = [&](Site u) -> std::optional<Value> {
      const Inst& i = inst(u);
      const std::string_view name = i.name();
      if ((name == "v_mov_b32" || name == "s_mov_b32") && args(i).size() == 1 &&
          !st.guards[u.first][u.second].has_value()) {
        return result(i);
      }
      return std::nullopt;
    };
    std::vector<Value> init{t};
    // (SCC, whether it is set when the OR is empty)
    std::optional<std::pair<Value, bool>> zero;
    for (const Site u : readers(t)) {
      const Inst& i = inst(u);
      const std::string_view name = i.name();
      std::optional<Value> scc;
      if (scalar_compare(name) && other(i, t) == std::optional<Arg>(Arg::constant(0)) && !zero) {
        scc = i.write(Reg::scc());
      }
      if (scc) {
        zero = std::pair{*scc, name.contains("_eq_")};
        rem.insert(*scc);
      } else if (const std::optional<Value> w = copy(u)) {
        init.push_back(*w);
        rem.insert(*w);
        if (i.writes[0].first.is_v()) alike.push_back(*w);
      } else {
        return refuse(at(u), kUsed);
      }
      pattern.insert(u);
    }
    // the loop's join of them
    std::optional<Site> join;
    for (const Value v : init) {
      if (v != t) {
        const std::vector<Site> rs = readers(v);
        if (!rs.empty()) return refuse(at(rs.front()), kUsed);
      }
      for (const Site j : joins(v)) {
        if (join && *join != j) return refuse(p.blocks[j.first].offset, kUsed);
        join = j;
      }
    }
    if (!join) return refuse(here, kNoLoop);
    const auto [h, k] = *join;
    const ir::Phi& phi = p.blocks[h].phis[k];
    const Value r = phi.value;
    rem.insert(r);
    const usize head = p.blocks[h].offset;
    const std::vector<bool> lp = natural_loop(h);
    if (!lp[h] || lp[sb]) return refuse(head, kNoLoop);
    // the set as a scalar: the first lane's copy of it
    Value cur = r;
    if (phi.reg.is_v()) {
      alike.push_back(r);
      const std::vector<Site> rs = readers(r);
      if (rs.size() != 1) return refuse(head, kUsed);
      const Site u = rs[0];
      const Inst& i = inst(u);
      if (i.name() != "v_readfirstlane_b32" || args(i).size() != 1 || !lp[u.first]) return refuse(at(u), kUsed);
      pattern.insert(u);
      const std::optional<Value> c = result(i);
      if (!c) return refuse(at(u), kShape);
      if (!joins(r).empty()) return refuse(head, kUsed);
      cur = *c;
    }
    rem.insert(cur);
    // its lowest bit, the set without it, the tests for "that was the last"
    std::optional<Value> idx;
    std::optional<std::pair<Value, Value>> next;
    // (SCC, whether it is set while bits remain)
    std::vector<std::pair<Value, bool>> more;
    std::vector<Value> bits;
    for (const Site u : readers(cur)) {
      const Inst& i = inst(u);
      const std::string_view name = i.name();
      if (!lp[u.first]) return refuse(at(u), kUsed);
      const std::vector<Arg> a = args(i);
      const bool two_values = a.size() == 2 && a[0].kind == Arg::Val && a[1].kind == Arg::Val;
      if (name == "s_ff1_i32_b32" && a.size() == 1 && a[0].kind == Arg::Val && !idx) {
        idx = result(i);
      } else if ((name == "s_xor_b32" || (name == "s_andn2_b32" && two_values)) && !next) {
        Value bit{};
        if (name == "s_andn2_b32" && two_values && a[0].v == cur && a[1].v != cur) {
          bit = a[1].v;
        } else if (name == "s_xor_b32") {
          const std::optional<Arg> o = other(i, cur);
          if (o && o->kind == Arg::Val && o->v != cur) {
            bit = o->v;
          } else {
            return refuse(at(u), kUsed);
          }
        } else {
          return refuse(at(u), kUsed);
        }
        const std::optional<Value> w = result(i);
        if (!w) return refuse(at(u), kShape);
        next = std::pair{*w, bit};
        bits.push_back(bit);
        if (const std::optional<Value> scc = i.write(Reg::scc())) {
          more.emplace_back(*scc, true);
          rem.insert(*scc);
        }
      } else if (scalar_compare(name)) {
        const std::optional<Arg> o = other(i, cur);
        const std::optional<Value> scc = i.write(Reg::scc());
        if (!(o && o->kind == Arg::Val && scc)) return refuse(at(u), kUsed);
        bits.push_back(o->v);
        more.emplace_back(*scc, name.contains("_lg_"));
        rem.insert(*scc);
      } else {
        return refuse(at(u), kUsed);
      }
      pattern.insert(u);
    }
    if (cur != r && !joins(cur).empty()) return refuse(head, kUsed);
    if (!idx || !next) return refuse(head, kShape);
    const Value idx_v = *idx;
    const auto [nx, bit] = *next;
    if (std::ranges::any_of(bits, [&](Value b) { return b != bit; })) return refuse(head, kShape);
    // the bit: 1 shifted by the lowest set bit's number (a shift takes five bits of it)
    const auto made = [&](Value v) -> std::optional<Site> {
      const auto it = def.find(v);
      if (it == def.end()) return std::nullopt;
      return it->second;
    };
    std::optional<Value> shifted;
    if (const std::optional<Site> u = made(bit)) {
      const Inst& i = inst(*u);
      if (i.name() == "s_lshl_b32" && lp[u->first]) {
        const std::vector<Arg> a = args(i);
        if (a.size() == 2 && a[0] == Arg::constant(1) && a[1].kind == Arg::Val) shifted = a[1].v;
      }
    }
    bool by_idx = false;
    if (shifted) {
      const Value sh = *shifted;
      by_idx = sh == idx_v;
      if (!by_idx) {
        if (const std::optional<Site> u = made(sh)) {
          const Inst& i = inst(*u);
          by_idx = i.name() == "s_and_b32" && other(i, idx_v) == std::optional<Arg>(Arg::constant(31));
        }
      }
    }
    if (!by_idx) return refuse(head, kShape);
    // the set less the bit: back into the join, or tested for empty
    rem.insert(nx);
    std::vector<Value> nexts{nx};
    for (const Site u : readers(nx)) {
      const Inst& i = inst(u);
      const std::string_view name = i.name();
      std::optional<Value> scc;
      if (scalar_compare(name) && other(i, nx) == std::optional<Arg>(Arg::constant(0))) scc = i.write(Reg::scc());
      if (scc) {
        more.emplace_back(*scc, name.contains("_lg_"));
        rem.insert(*scc);
      } else if (const std::optional<Value> w = copy(u)) {
        nexts.push_back(*w);
        rem.insert(*w);
        if (i.writes[0].first.is_v()) alike.push_back(*w);
      } else {
        return refuse(at(u), kUsed);
      }
      pattern.insert(u);
    }
    for (const Value v : nexts) {
      if (v != nx) {
        const std::vector<Site> rs = readers(v);
        if (!rs.empty()) return refuse(at(rs.front()), kUsed);
      }
      const std::vector<Site> js = joins(v);
      if (std::ranges::any_of(js, [&](Site j) { return j != Site{h, k}; })) return refuse(head, kUsed);
    }
    for (usize e = 0; e < p.blocks[h].preds.size() && e < phi.args.size(); ++e) {
      const usize q = p.blocks[h].preds[e];
      const Value a = phi.args[e];
      const std::vector<Value>& from = lp[q] ? nexts : init;
      if (std::ranges::find(from, a) == from.end()) return refuse(head, kShape);
    }
    // the loop goes on while bits remain and is left when none does
    std::set<usize> leaves;
    for (const auto& [scc, set_while_more] : more) {
      if (!joins(scc).empty()) return refuse(head, kUsed);
      if (readers(scc).empty()) continue;
      const std::optional<Branch> br = branch(scc);
      if (!br) return refuse(head, kUsed);
      const Site u = br->place;
      const usize on = set_while_more ? br->set : br->clear;
      const usize out = set_while_more ? br->clear : br->set;
      if (!lp[u.first] || !lp[on] || lp[out]) return refuse(at(u), kShape);
      leaves.insert(u.first);
      pattern.insert(u);
    }
    if (leaves.empty()) return refuse(head, kShape);
    // "no bit at all" skips the loop; what lies between that test and the
    // loop runs only when there is one
    std::vector<bool> pre(n, false);
    if (zero) {
      const auto [scc, set_when_empty] = *zero;
      if (!joins(scc).empty()) return refuse(here, kUsed);
      if (!readers(scc).empty()) {
        const std::optional<Branch> br = branch(scc);
        if (!br) return refuse(here, kUsed);
        const Site u = br->place;
        const usize none = set_when_empty ? br->set : br->clear;
        const usize some = set_when_empty ? br->clear : br->set;
        if (none == some || lp[u.first]) return refuse(at(u), kShape);
        if (some != h) {
          const std::vector<usize>& preds = p.blocks[some].preds;
          if (preds.size() != 1 || preds[0] != u.first || !dominates(some, h)) return refuse(at(u), kShape);
          for (usize b = 0; b < n; ++b) pre[b] = dominates(some, b) && !dominates(h, b);
          for (usize b = 0; b < n; ++b) {
            if (!pre[b]) continue;
            const Exit& e = p.blocks[b].exit;
            bool inside = false;
            if (e.kind != Exit::End && e.kind != Exit::Indirect) {
              const std::vector<usize> to = e.successors();
              inside = std::ranges::all_of(to, [&](usize s) { return pre[s] || s == h; });
            }
            if (!inside) return refuse(p.blocks[b].offset, kShape);
          }
        }
        pattern.insert(u);
      }
    }
    // ---- the lane's test of its own bit ----
    // (the atom of the compare, its block, its index)
    struct Test {
      Atom atom;
      usize block = 0;
      usize index = 0;
    };
    std::vector<Test> tests;
    for (const Site u : readers(bit)) {
      const Inst& i = inst(u);
      if (i.name() != "v_and_b32" || other(i, bit) != std::optional<Arg>(Arg::val(x)) ||
          st.guards[u.first][u.second].has_value()) {
        continue;
      }
      const std::optional<Value> y = result(i);
      if (!y) continue;
      for (const Site c : readers(*y)) {
        const Inst& ci = inst(c);
        const std::string_view cn = ci.name();
        const bool ne = cn == "v_cmp_ne_u32" || cn == "v_cmpx_ne_u32" || cn == "v_cmp_lg_u32" ||
                        cn == "v_cmpx_lg_u32" || cn == "v_cmp_ne_i32" || cn == "v_cmpx_ne_i32" ||
                        cn == "v_cmp_lg_i32" || cn == "v_cmpx_lg_i32";
        if (ne && other(ci, *y) == std::optional<Arg>(Arg::constant(0)) && lp[c.first]) {
          for (const auto& w : ci.writes) tests.push_back(Test{Atom::lane(w.second), c.first, c.second});
        }
      }
    }
    if (tests.empty()) return refuse(head, kTest);
    std::vector<std::map<Bool, bool>> memo(tests.size());
    // what a lane only reaches with its own bit set, in the round of that test
    std::vector<bool> body_block(n, false);
    for (usize b = 0; b < n; ++b) {
      if (!lp[b]) continue;
      bool any = false;
      for (usize j = 0; j < tests.size() && !any; ++j) {
        const Test& tj = tests[j];
        any = b != tj.block && dominates(tj.block, b) && implied(st.reach[b], tj.atom, memo[j]);
      }
      body_block[b] = any;
    }
    const auto body_inst = [&](usize b, usize i) {
      if (body_block[b]) return true;
      if (!lp[b]) return false;
      const std::optional<Bool> g = st.guards[b][i];
      if (!g) return false;
      for (usize j = 0; j < tests.size(); ++j) {
        const Test& tj = tests[j];
        if (((b == tj.block && i > tj.index) || (b != tj.block && dominates(tj.block, b))) &&
            implied(*g, tj.atom, memo[j])) {
          return true;
        }
      }
      return false;
    };
    // ---- a round outside the body leaves nothing behind ----
    for (usize b = 0; b < n; ++b) {
      if (!(lp[b] || pre[b])) continue;
      for (usize i = 0; i < p.blocks[b].insts.size(); ++i) {
        const Inst& in = p.blocks[b].insts[i];
        if (lp[b] && body_inst(b, i)) continue;
        const Site u{b, i};
        for (const auto& [reg, w] : in.writes) {
          if (rem.contains(w) || is_mask(w) || exec(reg)) continue;
          if (const auto* us = users_of(w)) {
            for (const User& user : *us) {
              const usize b2 = user.block;
              const bool stays = user.kind == User::Inst
                                     ? lp[b2] || pre[b2]
                                     : body_block[b2] || !live.contains(p.blocks[b2].phis[user.index].value);
              if (!stays) return refuse(at(u), kLeaves);
            }
          }
        }
        if (pattern.contains(u)) continue;
        if (effect(in)) return refuse(at(u), kEffect);
        const std::string_view name = in.name();
        const auto* valu = std::get_if<gfx10::Valu>(&in.fields);
        const bool cross = name.starts_with("ds_swizzle") || name.contains("permute") ||
                           name.starts_with("v_mbcnt") || name.contains("lane") ||
                           (valu != nullptr && valu->dpp.has_value()) || lower::reads_mask_as_data(st, in) ||
                           std::ranges::any_of(sections[b], [&](const auto& s) {
                             return i >= s.first && i <= s.second.end;
                           });
        if (cross) return refuse(at(u), kCross);
        const std::vector<Value> reads = used(p, st, b, i);
        if (std::ranges::any_of(reads, [&](Value v) { return rem.contains(v); })) return refuse(at(u), kUsed);
      }
      // left only by "no bits left"; the body may leave it as it likes
      if (lp[b] && !body_block[b]) {
        const Exit& e = p.blocks[b].exit;
        bool ok = false;
        if (e.kind != Exit::End && e.kind != Exit::Indirect) {
          const std::vector<usize> to = e.successors();
          ok = leaves.contains(b) || std::ranges::all_of(to, [&](usize s) { return lp[s]; });
        }
        if (!ok) return refuse(p.blocks[b].offset, kExit);
      }
    }
    // ---- no mask that depends on the test outlives its round ----
    std::vector<Atom> dep;
    const auto depends = [&](const Atom& a) { return std::ranges::find(dep, a) != dep.end(); };
    for (const Test& tj : tests) {
      if (!depends(tj.atom)) dep.push_back(tj.atom);
    }
    bool changed = true;
    while (changed) {
      changed = false;
      for (const auto& [id, edges] : st.phi_masks) {
        if (depends(Atom::phi(id))) continue;
        const bool any = std::ranges::any_of(edges, [&](Bool e) {
          const std::vector<Atom> sup = st.bools.support(e);
          return std::ranges::any_of(sup, depends);
        });
        if (any) {
          dep.push_back(Atom::phi(id));
          changed = true;
        }
      }
    }
    std::map<Bool, bool> seen;
    const auto tainted = [&](Bool b) -> bool {
      if (const auto it = seen.find(b); it != seen.end()) return it->second;
      const std::vector<Atom> sup = st.bools.support(b);
      const bool r = std::ranges::any_of(sup, depends);
      seen.emplace(b, r);
      return r;
    };
    for (usize b = 0; b < n; ++b) {
      if (lp[b] && std::ranges::any_of(tests, [&](const Test& tj) { return dominates(tj.block, b); })) continue;
      bool stale = false;
      for (const std::optional<Bool>& g : st.guards[b]) {
        if (g && tainted(*g)) {
          stale = true;
          break;
        }
      }
      stale = stale || (st.exits[b].kind == LaneExit::Branch && tainted(st.exits[b].when));
      if (stale) return refuse(p.blocks[b].offset, kStale);
    }
    for (const auto& [v, m] : st.masks) {
      if (!tainted(m)) continue;
      if (const auto* us = users_of(v)) {
        for (const User& user : *us) {
          const usize b2 = user.block;
          const bool outside = user.kind == User::Inst
                                   ? !lp[b2]
                                   : !lp[b2] && live.contains(p.blocks[b2].phis[user.index].value);
          if (outside) return refuse(head, kStale);
        }
      }
    }
    return alike;
  }
};

}  // namespace

OwnBits find(const Program& p, const Structured& st) {
  trace::record_rule(trace::RuleId::P8_WaveAnalysis);
  OwnBits out;
  std::optional<Ctx> ctx;
  for (usize b = 0; b < p.blocks.size(); ++b) {
    // (the sections by their start, each one's values by their number: the maps' order)
    const std::map<usize, wave::Section> sections = wave::sections(p, b);
    for (const auto& [s, sec] : sections) {
      for (const auto& [t, shape] : sec.shapes) {
        if (!(shape.kind == Shape::Active && shape.op == wave::Op::Or && shape.ident == 0)) continue;
        if (!ctx) ctx.emplace(p, st);
        // (values only the section itself reads are not results)
        const auto* us = ctx->users_of(t);
        bool only_inside = true;
        if (us != nullptr) {
          for (const User& u : *us) {
            if (!(u.kind == User::Inst && u.block == b && u.index > s && u.index < sec.end)) {
              only_inside = false;
              break;
            }
          }
        }
        if (only_inside) continue;
        if (const auto alike = ctx->site(b, t, shape.src, shape.mask)) {
          out.totals.insert(t);
          out.alike.insert(alike->begin(), alike->end());
        }
      }
    }
  }
  return out;
}

}  // namespace larp::shader::emit::own_bits
