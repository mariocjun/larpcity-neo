#include "larp/shader/emit/threading.h"

#include <algorithm>
#include <string_view>
#include <unordered_map>

#include "larp/shader/resource.h"
#include "larp/shader/rule_trace.h"

namespace larp::shader::emit::threading {

using gfx10::Operand;
using gfx10::Valu;
using ir::Exit;
using ir::Inst;
using ir::Program;
using ir::Reg;
using ir::Value;
using structure::Atom;
using structure::Bool;
using structure::kFalse;
using structure::kTrue;
using structure::LaneExit;
using structure::Structured;
namespace gf = gfx10::fields;

namespace {

bool plain(const Valu& v) noexcept {
  return v.abs == 0 && v.neg == 0 && v.opsel == 0 && !v.clamp && v.omod == 0 && !v.sdwa && !v.dpp;
}

std::optional<u32> immediate(const Operand& op) noexcept {
  if (op.kind == Operand::Const) return resource::inline_constant(op.code);
  if (op.kind == Operand::Literal) return op.literal;
  return std::nullopt;
}

}  // namespace

std::optional<std::vector<Edge>> constant_edges(const Program& p, const Structured& st) {
  trace::record_rule(trace::RuleId::P8_WaveAnalysis);
  const auto& blocks = p.blocks;
  std::unordered_map<u32, u32> constants;
  for (usize b = 0; b < blocks.size(); ++b) {
    const auto& insts = blocks[b].insts;
    for (usize i = 0; i < insts.size(); ++i) {
      const Inst& inst = insts[i];
      if (inst.name() != "v_mov_b32") continue;
      if (b >= st.guards.size() || i >= st.guards[b].size()) return std::nullopt;
      if (st.guards[b][i]) continue;
      const auto* v = std::get_if<Valu>(&inst.fields);
      if (!v || !plain(*v) || v->src.size() != 1) continue;
      const auto word = immediate(v->src[0]);
      if (!word || inst.writes.size() != 1) continue;
      constants.insert_or_assign(inst.writes[0].second.id, *word);
    }
  }
  std::vector<Edge> edges;
  for (usize join = 0; join < blocks.size(); ++join) {
    const ir::Block& block = blocks[join];
    if (join >= st.exits.size()) return std::nullopt;
    const LaneExit& out = st.exits[join];
    if (out.kind != LaneExit::Branch) continue;
    const Bool when = out.when;
    if (when == kTrue || when == kFalse) continue;
    // Keep memory accesses and wave operations at their original
    // reconvergence point. Only duplicate scalar ALU and comparisons.
    if (!std::ranges::all_of(block.insts, [](const Inst& i) {
          if (std::holds_alternative<gf::Sop>(i.fields)) return true;
          if (std::holds_alternative<gf::Sopp>(i.fields)) return i.name().starts_with("s_cbranch_");
          if (std::holds_alternative<Valu>(i.fields)) return i.name().starts_with("v_cmp_");
          return false;
        }))
      continue;
    if (block.preds.size() != 2) continue;
    const usize a = block.preds[0];
    const usize b = block.preds[1];
    // A triangle has a direct edge from the fork to the join. A full diamond
    // has an unconditional jump at the end of each arm.
    if (a >= blocks.size() || b >= blocks.size()) return std::nullopt;
    const auto arm_from = [&](usize arm) -> std::optional<usize> {
      const ir::Block& x = blocks[arm];
      if (x.preds.size() == 1 && x.exit.kind == Exit::Jump && x.exit.taken == join) return x.preds[0];
      return std::nullopt;
    };
    const auto fa = arm_from(a);
    const auto fb = arm_from(b);
    usize fork = 0;
    if (fa && fb && *fa == *fb) fork = *fa;
    else if (fb && *fb == a) fork = *fb;
    else if (fa && *fa == b) fork = *fa;
    else continue;
    if (fork == join || a == b) continue;
    if (fork >= st.exits.size()) return std::nullopt;
    if (st.exits[fork].kind != LaneExit::Branch) continue;
    const auto support = st.bools.support(st.exits[fork].when);
    if (!std::ranges::all_of(support, [](const Atom& x) { return x.kind == Atom::Uniform; })) continue;
    for (usize edge = 0; edge < block.preds.size(); ++edge) {
      const usize pred = block.preds[edge];
      // Set where the Rust indexes a phi's arguments out of range.
      bool panicked = false;
      const auto value = [&](Value v) -> std::optional<u32> {
        Value input = v;
        for (const ir::Phi& f : block.phis) {
          if (f.value != v) continue;
          if (edge >= f.args.size()) {
            panicked = true;
            return std::nullopt;
          }
          input = f.args[edge];
          break;
        }
        const auto it = constants.find(input.id);
        return it != constants.end() ? std::optional<u32>{it->second} : std::nullopt;
      };
      // Restrict the branch's decision diagram to known comparisons. Unknown
      // tests stop the proof. Keep the original join for the other arm, which
      // may still go either way.
      Bool cond = when;
      for (;;) {
        const auto node = st.bools.node(cond);
        if (!node || std::get<0>(*node).kind != Atom::Lane) break;
        const Value id = std::get<0>(*node).value;
        const auto it = std::ranges::find_if(block.insts, [&](const Inst& i) {
          return std::ranges::any_of(i.writes, [&](const auto& w) { return w.second == id; });
        });
        if (it == block.insts.end()) break;
        const Inst& inst = *it;
        const auto* v = std::get_if<Valu>(&inst.fields);
        if (!v || v->src.size() != 2) break;
        const auto operand = [&](const Operand& op) -> std::optional<u32> {
          if (op.kind == Operand::Vector && op.dwords == 1) {
            const auto r = inst.read(Reg::v(op.code));
            return r ? value(*r) : std::nullopt;
          }
          return immediate(op);
        };
        const auto x = operand(v->src[0]);
        if (panicked) return std::nullopt;
        const auto y = operand(v->src[1]);
        if (panicked) return std::nullopt;
        if (!x || !y) break;
        if (!plain(*v)) break;
        const std::string_view name = inst.name();
        bool yes = false;
        if (name == "v_cmp_eq_u32" || name == "v_cmp_eq_i32") yes = *x == *y;
        else if (name == "v_cmp_ne_u32" || name == "v_cmp_ne_i32") yes = *x != *y;
        else break;
        cond = yes ? std::get<2>(*node) : std::get<1>(*node);
      }
      if (cond == kTrue || cond == kFalse) {
        edges.emplace_back(pred, join, cond == kTrue ? out.taken : out.not_taken);
        break;
      }
    }
  }
  return edges;
}

}  // namespace larp::shader::emit::threading
