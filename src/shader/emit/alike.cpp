// Port of larp-shader emit/alike.rs; see alike.h.
#include "larp/shader/emit/alike.h"

#include <algorithm>
#include <string_view>
#include <variant>

#include "larp/shader/emit/lower.h"
#include "larp/shader/emit/wave.h"
#include "larp/shader/gfx10_fields.h"
#include "larp/shader/rule_trace.h"

namespace larp::shader::emit::alike {

namespace {

using gfx10::Fields;
using gfx10::Operand;
using ir::Inst;
using ir::Program;
using ir::Reg;
using ir::Value;
using structure::Atom;
using structure::Bool;
using structure::LaneExit;
using structure::Structured;
using wave::Shape;

constexpr usize kNoBlock = ~usize{0};

[[nodiscard]] bool exec(Reg r) noexcept { return r.is_s() && (r.n() == ir::kExec || r.n() == ir::kExec + 1); }

[[nodiscard]] bool is_mask(const Structured& st, Value v) { return st.masks.contains(v) || st.highs.contains(v); }

// The low dword's value of the mask `x` is the high dword of, else `x`.
[[nodiscard]] Value low_of(const Structured& st, Value x) {
  const auto it = st.highs.find(x);
  return it == st.highs.end() ? x : it->second;
}

[[nodiscard]] bool bool_alike(const Structured& st, const Alike& a, Bool b, usize at) {
  for (const Atom& atom : st.bools.support(b)) {
    if (atom.kind == Atom::Uniform || atom.kind == Atom::Lane) {
      if (!a.holds(atom.value, at)) return false;
    } else {
      return false;
    }
  }
  return true;
}

// The section of `sections` instruction `i` lies inside, if any.
[[nodiscard]] const wave::Section* section_around(const std::map<usize, wave::Section>& sections, usize i) {
  for (const auto& [s, sec] : sections) {
    if (i > s && i < sec.end) return &sec;
  }
  return nullptr;
}

// Whether `rule` takes what `inst` writes as alike nowhere, whatever else is
// alike and wherever the wave stands: the DPP and SDWA forms, `v_mbcnt`,
// `v_cmpx`, the lane operations but the first-lane and lane reads, a VALU
// that names EXEC as a source (a lane mask read lane by lane), and the memory
// instructions but buffer and image loads (LDS loads, stores and atomics).
// `Alike::makers` neither marks nor follows such a value.
[[nodiscard]] bool alike_nowhere(const Inst& inst) {
  const std::string_view name = inst.name();
  if (std::holds_alternative<gfx10::fields::Sop>(inst.fields) ||
      std::holds_alternative<gfx10::fields::Smem>(inst.fields)) {
    return false;
  }
  if (const auto* v = std::get_if<gfx10::Valu>(&inst.fields)) {
    const bool reads_exec = std::ranges::any_of(v->src, [](const Operand& o) {
      return o.kind == Operand::Scalar && (o.code == ir::kExec || o.code == ir::kExec + 1);
    });
    return !(name == "v_readfirstlane_b32" || name == "v_readlane_b32") &&
           (v->dpp.has_value() || v->sdwa.has_value() || name.starts_with("v_mbcnt") ||
            name.starts_with("v_cmpx") || name.contains("lane") || reads_exec);
  }
  if (std::holds_alternative<gfx10::fields::Buffer>(inst.fields)) return !name.starts_with("buffer_load_");
  if (std::holds_alternative<gfx10::fields::Image>(inst.fields)) {
    return !(name.starts_with("image_load") || name.starts_with("image_sample") || name.starts_with("image_gather"));
  }
  return true;
}

// Whether instruction `i` of block `b` writes numbers alike in every lane of
// the console wave, and (a compare, a carry) lane bits alike in every lane,
// given what is alike so far.
[[nodiscard]] std::pair<bool, bool> rule(const Program& p, const Structured& st, const Alike& a, usize b, usize i,
                                         const Inst& inst, std::span<const Value> own_reads) {
  const std::string_view name = inst.name();
  // a lane mask as an operand: every lane's bit of it alike
  const auto mask_alike = [&](Value v) {
    const Value lo = low_of(st, v);
    const auto m = st.masks.find(lo);
    return m != st.masks.end() && bool_alike(st, a, m->second, b);
  };
  // every register the instruction reads as an operand (not EXEC, which
  // masks it, nor the old value of a VGPR it writes, which only lanes outside
  // EXEC keep)
  const auto operands = [&] {
    const std::vector<Reg> regs = ir::operand_reads(p, inst);
    for (const auto& [reg, x] : inst.reads) {
      if (std::ranges::find(regs, reg) == regs.end() || exec(reg)) continue;
      const bool ok = reg.is_s() && is_mask(st, x) ? mask_alike(x) : a.holds(x, b);
      if (!ok) return false;
    }
    return true;
  };
  // lanes outside EXEC keep the old value: alike only if every lane is
  // outside or none is, and the old value is alike too
  const auto guard = [&] {
    const std::optional<Bool> g = st.guards[b][i];
    if (!g) return true;
    if (!bool_alike(st, a, *g, b)) return false;
    for (const auto& w : inst.writes) {
      if (!w.first.is_v()) continue;
      const std::optional<Value> old = inst.read(w.first);
      if (old && !a.holds(*old, b)) return false;
    }
    return true;
  };
  if (std::holds_alternative<gfx10::fields::Sop>(inst.fields)) {
    const bool masky = std::ranges::any_of(
        inst.writes, [&](const auto& w) { return w.first.is_s() && (is_mask(st, w.second) || exec(w.first)); });
    if (masky) {
      // SCC of a mask operation as data is "some lane of the wave has it":
      // the halves exchange it where both stand
      return {a.all[b], false};
    }
    if (lower::reads_mask_as_data(st, inst)) {
      // a ballot: the halves exchange it where the mask is written, if both
      // stand there
      const bool ok = std::ranges::all_of(inst.reads, [&](const auto& r) {
        const auto& [reg, x] = r;
        if (exec(reg) || is_mask(st, x)) {
          const Value lo = low_of(st, x);
          const auto d = a.def.find(lo);
          return d == a.def.end() || a.all[d->second];
        }
        return a.holds(x, b);
      });
      return {ok, false};
    }
    return {std::ranges::all_of(inst.reads, [&](const auto& r) { return a.holds(r.second, b); }), false};
  }
  if (std::holds_alternative<gfx10::fields::Smem>(inst.fields)) {
    return {std::ranges::all_of(inst.reads, [&](const auto& r) { return a.holds(r.second, b); }), false};
  }
  if (const auto* v = std::get_if<gfx10::Valu>(&inst.fields)) {
    if (name == "v_readfirstlane_b32") {
      if (std::ranges::any_of(inst.writes, [&](const auto& w) {
            return std::ranges::find(own_reads, w.second) != own_reads.end();
          })) {
        return {false, false};
      }
      // of a value alike in every lane, the lane's own; else the halves
      // exchange the first lane's where both stand
      std::optional<Value> src;
      if (!v->src.empty() && v->src.front().kind == Operand::Vector) src = inst.read(Reg::v(v->src.front().code));
      return {(src && a.holds(*src, b)) || a.all[b], false};
    }
    // the lane that holds it gives it to both halves where both stand
    if (name == "v_readlane_b32") return {a.all[b], false};
    if (alike_nowhere(inst)) return {false, false};
    const bool ops = operands();
    return {ops && guard(), ops};
  }
  // a load at an address alike in every lane reads one value
  if ((std::holds_alternative<gfx10::fields::Buffer>(inst.fields) ||
       std::holds_alternative<gfx10::fields::Image>(inst.fields)) &&
      !alike_nowhere(inst)) {
    return {operands() && guard(), false};
  }
  return {false, false};
}

}  // namespace

bool Alike::holds(Value v, usize at) const { return same.contains(v) && one_round(v, at); }

bool Alike::one_round(Value v, usize at) const {
  const auto d = def.find(v);
  if (d == def.end()) return true;
  return std::ranges::all_of(inside[d->second], [&](usize l) { return loops[l].blocks[at] || left_together[l]; });
}

std::optional<std::vector<usize>> Alike::branches_around(const Program& p, const Structured& st,
                                                         std::span<const usize> needs) const {
  const auto wave_any = [&](usize d) { return d < st.wave_any.size() && st.wave_any[d].has_value(); };
  std::vector<usize> out;
  std::vector<bool> made(p.blocks.size(), false);
  std::set<Value> seen;
  for (const auto& [d, region] : regions) {
    if (together[d] ||
        !std::ranges::any_of(needs, [&](usize b) { return b < region.size() && region[b]; })) {
      continue;
    }
    if (wave_any(d)) {
      out.push_back(d);
    } else if (st.exits[d].kind == LaneExit::Branch) {
      for (const Atom& atom : st.bools.support(st.exits[d].when)) {
        if ((atom.kind == Atom::Uniform || atom.kind == Atom::Lane) && !holds(atom.value, d)) {
          makers(p, st, atom.value, made, seen);
        }
      }
    }
  }
  for (const auto& [d, region] : regions) {
    if (together[d] || !wave_any(d) || std::ranges::find(out, d) != out.end()) continue;
    bool any = false;
    for (usize k = 0; k < region.size() && k < made.size(); ++k) {
      if (region[k] && made[k]) {
        any = true;
        break;
      }
    }
    if (any) out.push_back(d);
  }
  return out;
}

void Alike::makers(const Program& p, const Structured& st, Value v0, std::vector<bool>& made,
                   std::set<Value>& seen) const {
  const auto mark = [&](usize b) {
    if (!all[b]) made[b] = true;
  };
  std::map<usize, std::map<usize, wave::Section>> sections;
  std::vector<Value> work{v0};
  while (!work.empty()) {
    const Value v = work.back();
    work.pop_back();
    // (a value once: SSA values have one writer, and a loop's joins lead back
    // to values already followed)
    if (!seen.insert(v).second) continue;
    const auto def_it = def.find(v);
    if (def_it == def.end()) continue;
    const usize d = def_it->second;
    const ir::Block& block = p.blocks[d];
    const auto phi = std::ranges::find_if(block.phis, [&](const ir::Phi& ph) { return ph.value == v; });
    if (phi != block.phis.end()) {
      for (usize k = 0; k < block.preds.size() && k < phi->args.size(); ++k) {
        const usize q = block.preds[k];
        const Value arg = phi->args[k];
        mark(q);
        if (!holds(arg, q)) work.push_back(arg);
      }
      continue;
    }
    const auto at = std::ranges::find_if(block.insts, [&](const Inst& i) {
      return std::ranges::any_of(i.writes, [&](const auto& w) { return w.second == v; });
    });
    if (at == block.insts.end()) continue;
    const usize i = static_cast<usize>(at - block.insts.begin());
    const Inst& inst = *at;
    std::vector<Value> from;
    const auto extend = [&] {
      for (const Value x : from) {
        if (!holds(x, d)) work.push_back(x);
      }
    };
    // inside a whole-wave section: by what the simulation found the value to
    // be, as `find` judges it (before any rule)
    auto in_block = sections.find(d);
    if (in_block == sections.end()) in_block = sections.emplace(d, wave::sections(p, d)).first;
    if (const wave::Section* sec = section_around(in_block->second, i)) {
      const auto shape = sec->shapes.find(v);
      if (shape != sec->shapes.end()) {
        if (shape->second.kind == Shape::Value) {
          from.push_back(shape->second.src);
        } else if (shape->second.kind == Shape::Active || shape->second.kind == Shape::ActiveF64) {
          // a reduction over the wave: the halves exchange it where both stand
          mark(d);
        }
        // a constant is alike, any other shape alike nowhere
      }
      extend();
      continue;
    }
    if (alike_nowhere(inst)) continue;
    const std::string_view name = inst.name();
    const bool valu = std::holds_alternative<gfx10::Valu>(inst.fields);
    const bool sop = std::holds_alternative<gfx10::fields::Sop>(inst.fields);
    if (valu && name == "v_readfirstlane_b32") {
      if (std::ranges::find(own, v) == own.end()) mark(d);
      continue;
    }
    if (valu && name == "v_readlane_b32") {
      mark(d);
      continue;
    }
    if (sop && std::ranges::any_of(inst.writes, [&](const auto& w) {
          return w.first.is_s() && (is_mask(st, w.second) || exec(w.first));
        })) {
      mark(d);
      continue;
    }
    if (sop && lower::reads_mask_as_data(st, inst)) {
      for (const auto& [r, x] : inst.reads) {
        if (exec(r) || is_mask(st, x)) {
          const Value lo = low_of(st, x);
          const auto w = def.find(lo);
          if (w != def.end()) mark(w->second);
        } else {
          from.push_back(x);
        }
      }
    } else {
      for (const auto& [r, x] : inst.reads) {
        if (exec(r)) continue;
        const Value lo = low_of(st, x);
        const auto m = st.masks.find(lo);
        if (m != st.masks.end() && r.is_s() && is_mask(st, x)) {
          for (const Atom& a : st.bools.support(m->second)) {
            if (a.kind == Atom::Uniform || a.kind == Atom::Lane) from.push_back(a.value);
          }
        } else {
          from.push_back(x);
        }
      }
    }
    extend();
  }
}

std::optional<Alike> find(const Program& p, const Structured& st, std::span<const Value> own_reads) {
  trace::record_rule(trace::RuleId::P8_WaveAnalysis);
  const usize n = p.blocks.size();
  auto regions_opt = lower::branch_regions(st, true);
  if (!regions_opt) return std::nullopt;
  const std::vector<usize> order = ir::reverse_postorder(p.blocks);
  std::vector<usize> index(n, kNoBlock);
  for (usize k = 0; k < order.size(); ++k) index[order[k]] = k;
  const std::vector<usize> idom = ir::idoms(p.blocks, order, index);
  const auto dominates = [&](usize a, usize b) {
    for (;;) {
      if (a == b) return true;
      const usize d = b < idom.size() ? idom[b] : kNoBlock;
      if (d == b || d == kNoBlock) return false;
      b = d;
    }
  };
  const auto succ = [&](usize b) -> std::vector<usize> {
    const LaneExit& e = st.exits[b];
    switch (e.kind) {
      case LaneExit::Jump:
        return {e.taken};
      case LaneExit::Branch:
        return {e.taken, e.not_taken};
      case LaneExit::End:
      case LaneExit::Indirect:
        break;
    }
    return {};
  };
  const auto reached = [&](usize b) { return index[b] != kNoBlock; };
  // ---- loops ----
  std::vector<Loop> loops;
  for (const usize h : order) {
    std::vector<usize> work;
    for (const usize q : p.blocks[h].preds) {
      if (reached(q) && dominates(h, q)) work.push_back(q);
    }
    if (work.empty()) continue;
    std::vector<bool> blocks(n, false);
    blocks[h] = true;
    while (!work.empty()) {
      const usize b = work.back();
      work.pop_back();
      if (!blocks[b]) {
        blocks[b] = true;
        for (const usize q : p.blocks[b].preds) {
          if (reached(q)) work.push_back(q);
        }
      }
    }
    std::vector<usize> exits;
    for (usize b = 0; b < n; ++b) {
      if (!blocks[b] || st.exits[b].kind != LaneExit::Branch) continue;
      const std::vector<usize> to = succ(b);
      if (std::ranges::any_of(to, [&](usize t) { return !blocks[t]; })) exits.push_back(b);
    }
    loops.push_back(Loop{h, std::move(blocks), std::move(exits)});
  }
  std::vector<std::vector<usize>> inside(n);
  for (usize b = 0; b < n; ++b) {
    for (usize l = 0; l < loops.size(); ++l) {
      if (loops[l].blocks[b]) inside[b].push_back(l);
    }
  }
  // ---- the blocks between a join and its dominator ----
  // (from the dominator on without passing the join, and from which the join
  // is reached without passing the dominator: where the lanes arriving at the
  // join may have parted)
  const auto between = [&](usize b) -> std::vector<usize> {
    const usize d = idom[b];
    if (d == kNoBlock || d == b) return {};
    std::vector<bool> fwd(n, false);
    std::vector<usize> work{d};
    while (!work.empty()) {
      const usize x = work.back();
      work.pop_back();
      if (fwd[x] || x == b) continue;
      fwd[x] = true;
      for (const usize t : succ(x)) work.push_back(t);
    }
    std::vector<bool> back(n, false);
    work = p.blocks[b].preds;
    while (!work.empty()) {
      const usize x = work.back();
      work.pop_back();
      if (back[x] || !reached(x)) continue;
      back[x] = true;
      if (x != d) {
        for (const usize q : p.blocks[x].preds) work.push_back(q);
      }
    }
    std::vector<usize> out;
    for (usize x = 0; x < n; ++x) {
      if (fwd[x] && back[x]) out.push_back(x);
    }
    return out;
  };
  std::map<usize, std::vector<usize>> joins;
  for (usize b = 0; b < n; ++b) {
    if (reached(b) && !p.blocks[b].phis.empty()) joins.emplace(b, between(b));
  }
  // ---- everything alike until a rule says otherwise ----
  std::map<Value, usize> def;
  std::set<Value> same;
  for (const auto& [reg, v] : p.inputs) {
    // (the wave's scalars on entry; not the lanes' thread ids)
    if (reg.is_s() && !exec(reg)) same.insert(v);
  }
  std::vector<std::map<usize, wave::Section>> sections;
  sections.reserve(n);
  for (usize b = 0; b < n; ++b) sections.push_back(wave::sections(p, b));
  for (usize b = 0; b < n; ++b) {
    const ir::Block& block = p.blocks[b];
    for (const ir::Phi& phi : block.phis) {
      def.insert_or_assign(phi.value, b);
      if (reached(b) && !exec(phi.reg) && !is_mask(st, phi.value)) same.insert(phi.value);
    }
    for (const Inst& inst : block.insts) {
      for (const auto& [reg, w] : inst.writes) {
        def.insert_or_assign(w, b);
        // A lane mask is no number. One a compare wrote stands for the lanes'
        // own bits of the compare (`Atom::Lane`), alike when what it compares is.
        const bool compare = std::holds_alternative<gfx10::Valu>(inst.fields) && reg.is_s() && is_mask(st, w);
        if (reached(b) && (compare || !is_mask(st, w)) && !exec(reg)) same.insert(w);
      }
    }
  }
  Alike a;
  a.same = std::move(same);
  a.def = std::move(def);
  a.left_together.assign(loops.size(), true);
  a.loops = std::move(loops);
  a.inside = std::move(inside);
  a.together.assign(n, true);
  a.regions = std::move(*regions_opt);
  a.all.assign(n, true);
  a.own.assign(own_reads.begin(), own_reads.end());
  for (;;) {
    // the branches the whole wave takes one way, and where it stands together
    std::vector<bool> together(n, true);
    for (usize b = 0; b < n; ++b) {
      if (st.exits[b].kind == LaneExit::Branch) {
        together[b] = st.wide.contains(b) || bool_alike(st, a, st.exits[b].when, b);
      }
    }
    a.together = std::move(together);
    std::vector<bool> left_together;
    left_together.reserve(a.loops.size());
    for (const Loop& l : a.loops) {
      left_together.push_back(std::ranges::all_of(l.exits, [&](usize e) { return a.together[e]; }));
    }
    a.left_together = std::move(left_together);
    std::vector<bool> all(n, true);
    for (const auto& [d, region] : a.regions) {
      if (!a.together[d]) {
        for (usize b = 0; b < n; ++b) {
          if (region[b]) all[b] = false;
        }
      }
    }
    a.all = std::move(all);
    std::vector<Value> struck;
    for (const usize b : order) {
      const ir::Block& block = p.blocks[b];
      // joins: every lane arrives by the same edge, with a value alike on it
      if (!block.phis.empty()) {
        const auto lp = std::ranges::find_if(a.loops, [&](const Loop& l) { return l.header == b; });
        usize latches = 0;
        usize arriving = 0;
        for (const usize q : block.preds) {
          if (reached(q)) {
            ++arriving;
            if (dominates(b, q)) ++latches;
          }
        }
        const std::vector<usize>& joined = joins.at(b);
        bool arrive;
        if (lp != a.loops.end()) {
          const Loop& lo = *lp;
          const usize entries = arriving - latches;
          bool inner = latches <= 1;
          if (!inner) {
            inner = true;
            for (usize x = 0; x < n; ++x) {
              if (lo.blocks[x] && !a.together[x]) {
                inner = false;
                break;
              }
            }
          }
          const bool outer = entries <= 1 || std::ranges::all_of(joined, [&](usize x) {
            return lo.blocks[x] || a.together[x];
          });
          arrive = inner && outer;
        } else {
          arrive = std::ranges::all_of(joined, [&](usize x) { return a.together[x]; });
        }
        for (const ir::Phi& phi : block.phis) {
          if (!a.same.contains(phi.value)) continue;
          bool ok = arrive;
          for (usize k = 0; ok && k < block.preds.size() && k < phi.args.size(); ++k) {
            const usize q = block.preds[k];
            ok = !reached(q) || a.holds(phi.args[k], q);
          }
          if (!ok) struck.push_back(phi.value);
        }
      }
      for (usize i = 0; i < block.insts.size(); ++i) {
        const Inst& inst = block.insts[i];
        if (!std::ranges::any_of(inst.writes, [&](const auto& w) { return a.same.contains(w.second); })) continue;
        // inside a whole-wave section: by what the simulation found the value to be
        if (const wave::Section* sec = section_around(sections[b], i)) {
          for (const auto& [reg, w] : inst.writes) {
            (void)reg;
            bool ok = false;
            const auto shape = sec->shapes.find(w);
            if (shape != sec->shapes.end()) {
              switch (shape->second.kind) {
                case Shape::K:
                  ok = true;
                  break;
                case Shape::Value:
                  ok = a.holds(shape->second.src, b);
                  break;
                // a reduction over the wave: the halves exchange it where both stand
                case Shape::Active:
                case Shape::ActiveF64:
                  ok = a.all[b];
                  break;
                case Shape::Masked:
                case Shape::Prefix:
                  break;
              }
            }
            if (!ok && a.same.contains(w)) struck.push_back(w);
          }
          continue;
        }
        const auto [numbers, bits] = rule(p, st, a, b, i, inst, own_reads);
        for (const auto& [reg, w] : inst.writes) {
          const bool compare = std::holds_alternative<gfx10::Valu>(inst.fields) && reg.is_s() && is_mask(st, w);
          const bool ok = compare ? bits : numbers;
          if (!ok && a.same.contains(w)) struck.push_back(w);
        }
      }
    }
    if (struck.empty()) return a;
    for (const Value v : struck) a.same.erase(v);
  }
}

}  // namespace larp::shader::emit::alike
