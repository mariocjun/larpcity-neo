// Port of larp-shader emit/made.rs: see larp/shader/emit/made.h.
#include "larp/shader/emit/made.h"

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <tuple>
#include <variant>

#include "larp/shader/emit/lower.h"
#include "larp/shader/gfx10_fields.h"
#include "larp/shader/rule_trace.h"

namespace larp::shader::emit::made {
namespace {

using gfx10::Operand;
using ir::Inst;
using ir::Program;
using ir::Reg;
using ir::Value;
using structure::Atom;
using structure::Bool;
using structure::LaneExit;
using structure::Meets;
using structure::Structured;

using Fact = std::pair<Bool, bool>;
// Where each value is written: the block, and the instruction (none: a join).
using Defs = std::map<Value, std::pair<usize, std::optional<usize>>>;
using Dominates = std::function<bool(usize, usize)>;

// Under what a lane holds what the scalars make.
struct Tag {
  // Every: every lane that holds the value at all (that got to where it is written).
  // When: the lanes in which `when` held when the value was written.
  enum Kind : u8 { Every, When } kind = Every;
  Bool when{};
  static constexpr Tag every() noexcept { return {Every, {}}; }
  static constexpr Tag when_(Bool b) noexcept { return {When, b}; }
  friend constexpr bool operator==(const Tag&, const Tag&) = default;
};

// An instruction that can make a value of scalars.
struct Kind {
  enum K : u8 {
    // A plain vector instruction and the VGPR dword `w` it writes, lane by lane, from its
    // operands alone.
    Plain,
    // A compare and (the low dword of) the lane mask `m` it writes.
    Compare,
    // A select on the lane mask `m`, writing `w`.
    Select,
  };
  K kind = Plain;
  Value w{};  // Plain, Select
  Value m{};  // Compare, Select
};

std::optional<Kind> kind(const Inst& inst) {
  const auto* v = std::get_if<gfx10::Valu>(&inst.fields);
  if (v == nullptr) return std::nullopt;
  const std::string_view name = inst.name();
  if (v->dpp || v->sdwa) return std::nullopt;
  // (EXEC as an operand is a lane mask read as a number)
  for (const Operand& o : v->src) {
    if ((o.kind == Operand::Scalar && (o.code == ir::kExec || o.code == ir::kExec + 1)) ||
        (o.kind == Operand::Const && o.code == 252)) {
      return std::nullopt;
    }
  }
  if (name.starts_with("v_cmp_")) {
    // (not `v_cmpx`: that one writes EXEC)
    if (!(v->dst && v->dst->kind == Operand::Scalar)) return std::nullopt;
    const std::optional<Value> m = inst.write(Reg::s(v->dst->code));
    if (!m) return std::nullopt;
    return Kind{Kind::Compare, {}, *m};
  }
  if (name.starts_with("v_cmp") || name.starts_with("v_mbcnt") || name.find("lane") != std::string_view::npos ||
      name.find("_co_") != std::string_view::npos || name.find("_ci_") != std::string_view::npos ||
      !(v->dst && v->dst->kind == Operand::Vector)) {
    return std::nullopt;
  }
  if (!(inst.writes.size() == 1 && inst.writes[0].first.is_v())) return std::nullopt;
  const Value w = inst.writes[0].second;
  // (a result of 16 bits keeps the other half of the register's old value, which a lane
  // outside EXEC does not have as the scalars made it)
  if (partial(name)) return std::nullopt;
  if (name == "v_cndmask_b32") {
    if (!(v->src.size() > 2 && v->src[2].kind == Operand::Scalar)) return std::nullopt;
    const std::optional<Value> m = inst.read(Reg::s(v->src[2].code));
    if (!m) return std::nullopt;
    return Kind{Kind::Select, w, *m};
  }
  return Kind{Kind::Plain, w, {}};
}

// The registers of the lane mask a select reads (not operands made of scalars: the compare
// that wrote the mask is asked instead).
std::optional<u8> select_mask(const Inst& inst) {
  const auto* v = std::get_if<gfx10::Valu>(&inst.fields);
  if (v != nullptr && inst.name() == "v_cndmask_b32") {
    if (v->src.size() > 2 && v->src[2].kind == Operand::Scalar) return v->src[2].code;
  }
  return std::nullopt;
}

// Joins `implied` takes apart one inside the other, and the steps it takes for one
// question, before the answer is "not known".
constexpr usize kDepth = 6;
constexpr usize kSteps = 256;

template <class T>
bool contains(const std::vector<T>& v, const T& x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}

struct Copied {
  usize head = 0;
  std::vector<std::pair<Bool, usize>> outside;
  bool handed_round = false;
};

// The masks a joined mask's bit can be a copy of: `x` is a lane mask joined at a block's
// entry (EXEC put back after a branch's arms or around a loop: an Atom::Phi). A lane's
// bit of it is the bit of the mask that came over the edge the lane arrived by. Where that
// mask is again a joined mask's bare bit (loops that put EXEC back as they found it hand
// the same bit round: the inner loop's join, the join behind it, the outer loop's), the
// lane's bit is in the end a copy of a mask that came in from outside those joins.
//
// Returns those masks with the blocks their edges leave, or none if there is none or the
// copies cannot be followed. A join is only followed into another whose block lies under
// `x`'s (dominated by it) and dominates the edge that brings its bit: from the moment the
// outside mask came in until the lane stands anywhere under `x`'s block, the lane then
// never left the blocks `x`'s block dominates (it would have had to come back in through
// that block, by an edge from outside). So an outside mask still says now what it said
// then if none of its lane bits is written under `x`'s block: the caller's check.
std::optional<Copied> copied_from(const Program& p, const Structured& st, const Defs& def, const Dominates& dominates,
                                  Value x) {
  const auto join = [&](Bool e) -> std::optional<std::pair<Value, usize>> {
    const auto n = st.bools.node(e);
    if (!n) return std::nullopt;
    const auto& [a, lo, hi] = *n;
    if (!(a.kind == Atom::Phi && lo == structure::kFalse && hi == structure::kTrue)) return std::nullopt;
    const Value z = a.value;
    const auto m = st.masks.find(z);
    if (!(m != st.masks.end() && m->second == e)) return std::nullopt;
    const auto d = def.find(z);
    if (d != def.end() && !d->second.second) return std::pair{z, d->second.first};
    return std::nullopt;
  };
  const auto mx = st.masks.find(x);
  if (mx == st.masks.end()) return std::nullopt;
  const auto jx = join(mx->second);
  if (!jx) return std::nullopt;
  const usize head = jx->second;
  std::vector<Value> inside{x};
  std::vector<Value> work{x};
  std::vector<std::pair<Bool, usize>> outside;
  bool handed_round = false;
  while (!work.empty()) {
    const Value y = work.back();
    work.pop_back();
    const auto edges = st.phi_masks.find(y);
    if (edges == st.phi_masks.end()) return std::nullopt;
    const auto dy = def.find(y);
    if (dy == def.end()) return std::nullopt;
    const std::vector<usize>& preds = p.blocks[dy->second.first].preds;
    if (edges->second.size() != preds.size()) return std::nullopt;
    for (usize k = 0; k < preds.size(); ++k) {
      const Bool e = edges->second[k];
      const usize q = preds[k];
      const auto j = join(e);
      if (j && st.phi_masks.contains(j->first) && dominates(head, j->second) && dominates(j->second, q)) {
        handed_round = true;
        if (!contains(inside, j->first)) {
          inside.push_back(j->first);
          work.push_back(j->first);
        }
      } else {
        outside.emplace_back(e, q);
      }
    }
  }
  if (outside.empty()) return std::nullopt;
  return Copied{head, std::move(outside), handed_round};
}

struct Ask {
  const Program& p;
  const Structured& st;
  const Defs& def;
  const Dominates& dominates;
  Meets& seen;
  usize& steps;

  // whether a lane bit `e` is built from may have been written again under one of `blocks`
  [[nodiscard]] bool stale(Bool e, std::span<const usize> blocks) const {
    for (const Atom& a : st.bools.support(e)) {
      for (const Value v : a.values()) {
        const auto d = def.find(v);
        if (d == def.end()) continue;
        for (const usize j : blocks) {
          if (dominates(j, d->second.first)) return true;
        }
      }
    }
    return false;
  }

  // Whether `t` holds in every lane that is in block `at` with all of `facts` holding.
  //
  // Where that does not follow from the conditions as they stand, a joined lane mask is
  // taken apart (`copied_from`), up to `depth` of them one inside the other:
  // - `t` itself a joined mask's bit holds if every mask it can be a copy of does;
  // - with a joined mask's bit among the facts, `t` follows if it does with the bit clear
  //   and with the bit set together with each mask it can be a copy of.
  //
  // That needs the lane to have come through the join's block (it dominates `at`; for a join
  // found on an edge of another, the block that edge leaves), and the masks to be built from
  // lane bits that are not written again between the join and where the facts are taken:
  // none whose writer is dominated by the join's block or by one of `through`, the blocks of
  // the joins already taken apart (a bit written in a loop the join heads would be the last
  // round's on the edge and this round's in `facts`).
  // NOLINTNEXTLINE(misc-no-recursion)
  [[nodiscard]] bool implied(std::span<const Fact> facts, usize at, std::span<const usize> through, Bool t,
                             usize depth) const {
    // (a question that takes too many steps is answered "not known")
    if (steps == 0) return false;
    steps -= 1;
    std::vector<Fact> all(facts.begin(), facts.end());
    all.emplace_back(t, false);
    if (!st.bools.meet_seen(all, seen)) return true;
    if (depth == 0) return false;
    if (const auto n = st.bools.node(t)) {
      const auto& [a, lo, hi] = *n;
      if (a.kind == Atom::Phi && lo == structure::kFalse && hi == structure::kTrue) {
        const Value x = a.value;
        const auto m = st.masks.find(x);
        if (m != st.masks.end() && m->second == t) {
          const std::optional<Copied> c = copied_from(p, st, def, dominates, x);
          if (c && dominates(c->head, at)) {
            std::vector<usize> deeper(through.begin(), through.end());
            deeper.push_back(c->head);
            bool every = true;
            for (const auto& [e, q] : c->outside) {
              if (!(!stale(e, deeper) && implied(facts, at, deeper, e, depth - 1))) {
                every = false;
                break;
              }
            }
            if (every) return true;
          }
        }
      }
    }
    std::vector<Value> joins;
    for (const Fact& f : facts) {
      for (const Atom& a : st.bools.support(f.first)) {
        if (a.kind == Atom::Phi) joins.push_back(a.value);
      }
    }
    for (const Value x : joins) {
      const auto mb = st.masks.find(x);
      if (mb == st.masks.end()) continue;
      const Bool bit = mb->second;
      const std::optional<Copied> c = copied_from(p, st, def, dominates, x);
      if (!c) continue;
      if (!dominates(c->head, at)) continue;
      std::vector<usize> deeper(through.begin(), through.end());
      deeper.push_back(c->head);
      // (handed round a loop, the bit is as old as the loop's start: `t` must not be
      // built from bits written in the loop either)
      bool any_stale = false;
      for (const auto& [e, q] : c->outside) {
        if (stale(e, deeper)) {
          any_stale = true;
          break;
        }
      }
      if (any_stale || (c->handed_round && stale(t, deeper))) continue;
      const auto with = [&](std::initializer_list<Fact> more, usize where) {
        std::vector<Fact> f(facts.begin(), facts.end());
        f.insert(f.end(), more.begin(), more.end());
        return implied(f, where, deeper, t, depth - 1);
      };
      // (with the bit clear nothing new is known: only what already followed)
      if (!with({Fact{bit, false}}, at)) continue;
      bool every = true;
      for (const auto& [e, q] : c->outside) {
        if (!with({Fact{bit, true}, Fact{e, true}}, q)) {
          every = false;
          break;
        }
      }
      if (every) return true;
    }
    return false;
  }
};

// The values a first-lane read of `w` (in block `at`) is made of, and the compares among
// them a select reads, if every lane of the console wave that gets to the read with `w`
// holds the same value; else none (the Rust gives the block where that fails, which
// nothing reads).
//
// What a lane holds is what the scalars made along the lane's own path. That is one value
// for the wave where every choice of path the values depend on is the whole wave's: no
// value is made under a per-lane branch (in its region, lower::lane_regions) and
// used where lanes that did not take that path, or took it another number of times (a
// per-lane loop left at different rounds), stand too; and no join of them takes its value
// by an edge that a per-lane branch chose. Each thread of the two host waves then computes
// the value the console's first lane of EXEC holds, whichever lane that is.
std::optional<std::pair<std::set<Value>, std::set<std::pair<usize, usize>>>> alike(
    const Program& p, const Defs& def, const lower::Regions& regions, Value w, usize at) {
  // made in `d`, used in `u`: `d` in a per-lane region that `u` is not in
  const auto apart = [&](usize d, usize u) {
    for (const auto& [x, r] : regions) {
      if (r[d] && !r[u]) return true;
    }
    return false;
  };
  // a join some of whose ways in a per-lane branch chose
  const auto chosen = [&](usize b) {
    for (const auto& [x, r] : regions) {
      if (r[b]) continue;
      for (const usize q : p.blocks[b].preds) {
        if (q == x || r[q]) return true;
      }
    }
    return false;
  };
  const auto vectors = [&](usize b, usize i) {
    const Inst& inst = p.blocks[b].insts[i];
    std::vector<Value> out;
    for (const Reg r : operands(p, inst)) {
      if (!r.is_v()) continue;
      if (const std::optional<Value> v = inst.read(r)) out.push_back(*v);
    }
    return out;
  };
  std::set<Value> needed;
  std::set<std::pair<usize, usize>> compares;
  std::set<std::pair<Value, usize>> seen;
  std::vector<std::pair<Value, usize>> work{{w, at}};
  while (!work.empty()) {
    const auto [v, u] = work.back();
    work.pop_back();
    if (!seen.insert({v, u}).second) continue;
    needed.insert(v);
    const auto d = def.find(v);
    if (d == def.end()) continue;
    const usize b = d->second.first;
    if (apart(b, u)) return std::nullopt;
    if (!d->second.second) {
      if (chosen(b)) return std::nullopt;
      for (const ir::Phi& phi : p.blocks[b].phis) {
        if (phi.value == v) {
          for (const Value a : phi.args) work.emplace_back(a, b);
          break;
        }
      }
    } else {
      const usize i = *d->second.second;
      for (const Value a : vectors(b, i)) work.emplace_back(a, b);
      const std::optional<Kind> k = kind(p.blocks[b].insts[i]);
      if (k && k->kind == Kind::Select) {
        const auto dm = def.find(k->m);
        if (dm != def.end() && dm->second.second) {
          const usize cb = dm->second.first;
          const usize ci = *dm->second.second;
          if (apart(cb, b)) return std::nullopt;
          compares.insert({cb, ci});
          for (const Value a : vectors(cb, ci)) work.emplace_back(a, cb);
        }
      }
    }
  }
  return std::pair{std::move(needed), std::move(compares)};
}

}  // namespace

std::vector<Reg> operands(const Program& p, const Inst& inst) {
  std::vector<Reg> regs = ir::operand_reads(p, inst);
  const std::string_view name = inst.name();
  const bool accumulates = name.find("mac_") != std::string_view::npos ||
                           (name.starts_with("v_dot") && name.find("c_") != std::string_view::npos);
  if (accumulates) {
    if (const auto* v = std::get_if<gfx10::Valu>(&inst.fields); v != nullptr && v->dst && v->dst->kind == Operand::Vector) {
      regs.push_back(Reg::v(v->dst->code));
    }
  }
  return regs;
}

Made find(const Program& p, const Structured& st, const std::vector<bool>& all) {
  trace::record_rule(trace::RuleId::P8_WaveAnalysis);
  const std::vector<usize> order = ir::reverse_postorder(p.blocks);
  std::vector<usize> index(p.blocks.size(), ~usize{0});
  for (usize n = 0; n < order.size(); ++n) index[order[n]] = n;
  const std::vector<usize> idom = ir::idoms(p.blocks, order, index);
  const Dominates dominates = [&](usize a, usize b) {
    for (;;) {
      if (a == b) return true;
      const usize d = b < idom.size() ? idom[b] : ~usize{0};
      if (d == b || d == ~usize{0}) return false;
      b = d;
    }
  };
  const auto is_mask = [&](Value v) { return st.masks.contains(v) || st.highs.contains(v); };
  // where each value is written (program inputs: nowhere, before everything)
  Defs def;
  // the VGPR values made of scalars, and the compares' answers (by the mask's low dword)
  std::map<Value, Tag> tags;
  std::map<Value, Tag> answers;
  for (const usize b : order) {
    const ir::Block& block = p.blocks[b];
    for (const ir::Phi& phi : block.phis) {
      def.insert_or_assign(phi.value, std::pair{b, std::optional<usize>{}});
      if (phi.reg.is_v()) tags.insert_or_assign(phi.value, Tag::every());
    }
    for (usize i = 0; i < block.insts.size(); ++i) {
      const Inst& inst = block.insts[i];
      for (const auto& w : inst.writes) def.insert_or_assign(w.second, std::pair{b, std::optional<usize>{i}});
      const std::optional<Bool> g = st.guards[b][i];
      const Tag tag = g ? Tag::when_(*g) : Tag::every();
      if (const std::optional<Kind> k = kind(inst)) {
        if (k->kind == Kind::Compare) {
          answers.insert_or_assign(k->m, tag);
        } else {
          tags.insert_or_assign(k->w, tag);
        }
      }
    }
  }
  Meets seen;
  // whether the lane bits `t` is built from are all written before block `b` is entered,
  // every time it is (their writers dominate it)
  const auto settled = [&](Bool t, usize b) {
    for (const Atom& a : st.bools.support(t)) {
      for (const Value v : a.values()) {
        const auto d = def.find(v);
        if (d == def.end()) continue;
        if (!(d->second.first != b && dominates(d->second.first, b))) return false;
      }
    }
    return true;
  };
  // whether `t` holds in every lane that is in block `at` with all of `facts` holding
  // (asked again and again while the set settles: each question is answered once)
  std::map<std::tuple<std::vector<Fact>, usize, Bool>, bool> asked;
  const auto implies = [&](std::span<const Fact> facts, usize at, Bool t) {
    std::tuple<std::vector<Fact>, usize, Bool> key{std::vector<Fact>(facts.begin(), facts.end()), at, t};
    if (const auto known = asked.find(key); known != asked.end()) return known->second;
    usize steps = kSteps;
    const Ask ask{p, st, def, dominates, seen, steps};
    const bool r = ask.implied(facts, at, {}, t, kDepth);
    asked.insert_or_assign(std::move(key), r);
    return r;
  };
  const auto held = [&](std::span<const Fact> facts, usize at, std::optional<Tag> tag) {
    if (!tag) return false;
    if (tag->kind == Tag::Every) return true;
    return implies(facts, at, tag->when);
  };
  const auto tag_of = [&](const std::map<Value, Tag>& m, Value v) -> std::optional<Tag> {
    const auto f = m.find(v);
    if (f == m.end()) return std::nullopt;
    return f->second;
  };
  // The largest set that keeps itself: start from every candidate and take out what
  // fails, until nothing does. (A value carried around a loop is made of scalars if what
  // enters the loop is and what the loop makes of it is.)
  for (;;) {
    bool changed = false;
    for (const usize b : order) {
      const ir::Block& block = p.blocks[b];
      for (const ir::Phi& phi : block.phis) {
        const std::optional<Tag> old = tag_of(tags, phi.value);
        if (!old) continue;
        // The lanes that hold it over every edge: all of them, or those of one
        // condition the edges' own follow from (EXEC inside a loop and the wider
        // EXEC the loop was entered with).
        std::optional<std::vector<std::pair<Tag, usize>>> args{std::in_place};
        for (usize k = 0; k < phi.args.size(); ++k) {
          const std::optional<Tag> t = tag_of(tags, phi.args[k]);
          if (!t || k >= block.preds.size()) {
            args.reset();
            break;
          }
          args->emplace_back(*t, block.preds[k]);
        }
        const auto compute = [&]() -> std::optional<Tag> {
          if (!args) return std::nullopt;
          // (`c`: what is known of a lane on each edge beyond what holds in the
          // block the edge leaves)
          const auto over = [&](const std::function<std::optional<Bool>(usize)>& c) {
            for (usize k = 0; k < args->size(); ++k) {
              const auto& [t, q] = (*args)[k];
              std::vector<Fact> facts{{st.reach[q], true}};
              if (const std::optional<Bool> more = c(k)) facts.emplace_back(*more, true);
              if (!held(facts, q, t)) return false;
            }
            return true;
          };
          if (over([](usize) { return std::optional<Bool>{}; })) return Tag::every();
          for (const auto& [t, q] : *args) {
            if (t.kind != Tag::When) continue;
            const Bool c = t.when;
            if (settled(c, b) && over([&](usize) { return std::optional<Bool>{c}; })) return Tag::when_(c);
          }
          // The lanes of EXEC as it is joined at this very block (a loop that
          // narrows EXEC once it is entered): on each edge that is the mask the
          // edge brings, and the join is written together with this one.
          const auto x = std::ranges::find_if(block.phis, [](const ir::Phi& f) { return f.reg == Reg::s(ir::kExec); });
          if (x == block.phis.end()) return std::nullopt;
          const Value exec = x->value;
          const auto bit = st.masks.find(exec);
          if (bit == st.masks.end()) return std::nullopt;
          const auto edges = st.phi_masks.find(exec);
          if (edges == st.phi_masks.end()) return std::nullopt;
          const auto n = st.bools.node(bit->second);
          const bool bare = n && std::get<0>(*n) == Atom::phi(exec) && std::get<1>(*n) == structure::kFalse &&
                            std::get<2>(*n) == structure::kTrue;
          if (bare && edges->second.size() == args->size() &&
              over([&](usize k) { return std::optional<Bool>{edges->second[k]}; })) {
            return Tag::when_(bit->second);
          }
          return std::nullopt;
        };
        const std::optional<Tag> tag = compute();
        if (tag != old) {
          changed = true;
          if (tag) {
            tags.insert_or_assign(phi.value, *tag);
          } else {
            tags.erase(phi.value);
          }
        }
      }
      for (usize i = 0; i < block.insts.size(); ++i) {
        const Inst& inst = block.insts[i];
        const std::optional<Kind> k = kind(inst);
        if (!k) continue;
        const bool there = k->kind == Kind::Compare ? answers.contains(k->m) : tags.contains(k->w);
        if (!there) continue;
        std::vector<Fact> facts{{st.reach[b], true}};
        if (const std::optional<Bool> g = st.guards[b][i]) facts.emplace_back(*g, true);
        const std::optional<u8> mask = select_mask(inst);
        bool ok = true;
        for (const Reg reg : operands(p, inst)) {
          bool one = false;
          if (reg.is_s()) {
            const u8 c = reg.n();
            if (c == ir::kExec || c == ir::kExec + 1) {
              // (every vector instruction reads EXEC; `kind` takes none that names it)
              one = true;
            } else if (mask && (c == *mask || c == static_cast<u8>(*mask + 1))) {
              one = true;
            } else {
              const std::optional<Value> x = inst.read(reg);
              one = !x || !is_mask(*x);
            }
          } else if (reg.is_v()) {
            const std::optional<Value> x = inst.read(reg);
            one = held(facts, b, x ? tag_of(tags, *x) : std::nullopt);
          }
          if (!one) {
            ok = false;
            break;
          }
        }
        // a select: the lanes that run it ran the compare, whose answer is one for
        // the wave
        if (k->kind == Kind::Select) ok = ok && held(facts, b, tag_of(answers, k->m));
        if (!ok) {
          if (k->kind == Kind::Compare) {
            answers.erase(k->m);
          } else {
            tags.erase(k->w);
          }
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  // The reads.
  Made made;
  const std::optional<lower::Regions> regions = lower::lane_regions(st);
  if (!regions) return made;
  for (const usize b : order) {
    const ir::Block& block = p.blocks[b];
    for (usize i = 0; i < block.insts.size(); ++i) {
      const Inst& inst = block.insts[i];
      if (inst.name() != "v_readfirstlane_b32") continue;
      const auto* v = std::get_if<gfx10::Valu>(&inst.fields);
      if (v == nullptr) continue;
      if (!(!v->src.empty() && v->src[0].kind == Operand::Vector)) continue;
      const std::optional<Value> w = inst.read(Reg::v(v->src[0].code));
      if (!w) continue;
      const std::optional<Bool> guard = st.guards[b][i];
      std::vector<Fact> facts{{st.reach[b], true}};
      if (guard) facts.emplace_back(*guard, true);
      // a lane of EXEC here ran the instruction that made the value
      if (!held(facts, b, tag_of(tags, *w))) continue;
      // and there is one
      if (guard) {
        bool some_lane = false;
        if (b < all.size() && all[b]) {
          // (the Rust walks its hash set here: see the header)
          for (const usize q : st.wide) {
            const LaneExit& x = st.exits[q];
            if (x.kind != LaneExit::Branch) continue;
            if (!(q < st.wave_any.size() && st.wave_any[q])) continue;
            const bool any = *st.wave_any[q];
            // the edge the wave only takes with some lane for it (`when` holding
            // in one, or failing in one)
            const usize s = any ? x.taken : x.not_taken;
            if (x.taken == x.not_taken) continue;
            if (!(p.blocks[s].preds.size() == 1 && p.blocks[s].preds[0] == q)) continue;
            if (!dominates(s, b)) continue;
            const std::array<Fact, 2> ask{Fact{x.when, any}, Fact{st.reach[b], true}};
            if (implies(ask, b, *guard)) {
              some_lane = true;
              break;
            }
          }
        }
        if (!some_lane) continue;
      }
      // What the read is made of, and whether every lane of the console wave that
      // holds it holds the same: see `alike`.
      if (auto r = alike(p, def, *regions, *w, b)) {
        made.reads.insert({b, i});
        made.needed.insert(r->first.begin(), r->first.end());
        made.compares.insert(r->second.begin(), r->second.end());
      }
    }
  }
  return made;
}

}  // namespace larp::shader::emit::made
