#include "larp/shader/emit/counted.h"

#include <string_view>

#include "larp/shader/resource.h"
#include "larp/shader/rule_trace.h"

namespace larp::shader::emit::counted {

using gfx10::Operand;
using ir::Exit;
using ir::Inst;
using ir::Program;
using ir::Value;
namespace gf = gfx10::fields;

namespace {

enum class Rel : u8 { Eq, Ne, Gt, Ge, Lt, Le };

bool holds(Rel rel, bool is_signed, u32 a, u32 b) noexcept {
  const bool less = is_signed ? static_cast<i32>(a) < static_cast<i32>(b) : a < b;
  const bool equal = a == b;
  switch (rel) {
    case Rel::Eq: return equal;
    case Rel::Ne: return !equal;
    case Rel::Gt: return !less && !equal;
    case Rel::Ge: return !less;
    case Rel::Lt: return less;
    case Rel::Le: return less || equal;
  }
  return false;
}

// The 16-bit immediate of a SOPK instruction, sign-extended.
constexpr u32 sext16(u16 k) noexcept { return static_cast<u32>(static_cast<i32>(static_cast<i16>(k))); }

std::optional<u32> immediate(const Operand& op) noexcept {
  // (the integers 0 to 64 and -1 to -16; not the floats and the flags)
  if (op.kind == Operand::Const && op.code >= 128 && op.code <= 208) return resource::inline_constant(op.code);
  if (op.kind == Operand::Literal) return op.literal;
  return std::nullopt;
}

bool scalar1(const Operand& op) noexcept { return op.kind == Operand::Scalar && op.dwords == 1; }

// The value of the one register an instruction reads, a scalar one.
std::optional<Value> one_scalar_read(const Inst& inst) noexcept {
  if (inst.reads.size() != 1 || !inst.reads[0].first.is_s()) return std::nullopt;
  return inst.reads[0].second;
}

// A 32-bit scalar compare of a register with a constant: the relation,
// whether it is signed, the constant, and the register's value.
struct Compare {
  Rel rel;
  bool is_signed;
  u32 k;
  Value v;
};
std::optional<Compare> compare(const Inst& inst) noexcept {
  std::string_view rest = inst.name();
  bool immediate_form = false;
  if (rest.starts_with("s_cmpk_")) {
    immediate_form = true;
    rest.remove_prefix(7);
  } else if (rest.starts_with("s_cmp_")) {
    rest.remove_prefix(6);
  } else {
    return std::nullopt;
  }
  const usize cut = rest.find('_');
  if (cut == std::string_view::npos) return std::nullopt;
  const std::string_view rel_name = rest.substr(0, cut);
  const std::string_view ty = rest.substr(cut + 1);
  bool is_signed = false;
  if (ty == "i32") is_signed = true;
  else if (ty != "u32") return std::nullopt;
  Rel rel{};
  if (rel_name == "eq") rel = Rel::Eq;
  else if (rel_name == "lg") rel = Rel::Ne;
  else if (rel_name == "gt") rel = Rel::Gt;
  else if (rel_name == "ge") rel = Rel::Ge;
  else if (rel_name == "lt") rel = Rel::Lt;
  else if (rel_name == "le") rel = Rel::Le;
  else return std::nullopt;
  const auto* sop = std::get_if<gf::Sop>(&inst.fields);
  if (!sop) return std::nullopt;
  u32 k = 0;
  if (immediate_form && sop->src.size() == 1 && scalar1(sop->src[0]) && sop->imm) {
    k = is_signed ? sext16(*sop->imm) : u32{*sop->imm};
  } else if (!immediate_form && sop->src.size() == 2 && scalar1(sop->src[0])) {
    const auto x = immediate(sop->src[1]);
    if (!x) return std::nullopt;
    k = *x;
  } else {
    return std::nullopt;
  }
  const auto v = one_scalar_read(inst);
  if (!v) return std::nullopt;
  return Compare{rel, is_signed, k, *v};
}

// A register stepped by a constant: the value stepped and the step.
std::optional<std::pair<Value, u32>> stepped(const Inst& inst) noexcept {
  const auto* sop = std::get_if<gf::Sop>(&inst.fields);
  if (!sop) return std::nullopt;
  const auto from = one_scalar_read(inst);
  if (!from) return std::nullopt;
  const std::string_view name = inst.name();
  const auto& src = sop->src;
  std::optional<u32> step;
  if ((name == "s_add_i32" || name == "s_add_u32") && src.size() == 2 && scalar1(src[0])) {
    step = immediate(src[1]);
  } else if ((name == "s_add_i32" || name == "s_add_u32") && src.size() == 2 && scalar1(src[1])) {
    step = immediate(src[0]);
  } else if ((name == "s_sub_i32" || name == "s_sub_u32") && src.size() == 2 && scalar1(src[0])) {
    if (const auto k = immediate(src[1])) step = 0u - *k;
  } else if (name == "s_addk_i32" && src.empty() && sop->imm) {
    step = sext16(*sop->imm);
  }
  if (!step || *step == 0) return std::nullopt;
  return std::pair{*from, *step};
}

}  // namespace

Counted::Counted(const Program& p) : p_(&p) {
  usize writes = 0;
  for (const auto& block : p.blocks)
    for (const auto& inst : block.insts) writes += inst.writes.size();
  made_.reserve(writes);
  for (usize b = 0; b < p.blocks.size(); ++b) {
    const auto& insts = p.blocks[b].insts;
    for (usize i = 0; i < insts.size(); ++i)
      for (const auto& w : insts[i].writes) made_.insert_or_assign(w.second.id, std::pair{b, i});
  }
}

const Inst* Counted::inst(Value v) const {
  const auto it = made_.find(v.id);
  if (it == made_.end()) return nullptr;
  return &p_->blocks[it->second.first].insts[it->second.second];
}

Value Counted::source(Value v) const {
  for (int round = 0; round < 8; ++round) {
    const Inst* i = inst(v);
    if (!i) break;
    const auto* sop = std::get_if<gf::Sop>(&i->fields);
    if (!sop) break;
    if (i->name() != "s_mov_b32" || sop->src.size() != 1 || !scalar1(sop->src[0])) break;
    const auto from = one_scalar_read(*i);
    if (!from) break;
    v = *from;
  }
  return v;
}

std::pair<Value, u32> Counted::plus(Value v) const {
  v = source(v);
  u32 by = 0;
  for (int round = 0; round < 64; ++round) {
    const Inst* i = inst(v);
    if (!i) break;
    const auto step = stepped(*i);
    if (!step) break;
    by += step->second;
    v = source(step->first);
  }
  return {v, by};
}

std::optional<u32> Counted::constant(Value v) const {
  const Inst* i = inst(source(v));
  if (!i) return std::nullopt;
  const auto* sop = std::get_if<gf::Sop>(&i->fields);
  if (!sop) return std::nullopt;
  const std::string_view name = i->name();
  if (name == "s_mov_b32" && sop->src.size() == 1) return immediate(sop->src[0]);
  if (name == "s_movk_i32" && sop->src.empty() && sop->imm) return sext16(*sop->imm);
  return std::nullopt;
}

std::optional<u32> Counted::passes(usize header, const std::function<bool(usize)>& back) const {
  trace::record_rule(trace::RuleId::P8_WaveAnalysis);
  const auto& blocks = p_->blocks;
  if (header >= blocks.size()) return std::nullopt;
  const ir::Block& h = blocks[header];
  std::optional<usize> at;
  for (usize i = 0; i < h.preds.size(); ++i) {
    if (!back(h.preds[i])) continue;
    if (at) return std::nullopt;
    at = i;
  }
  if (!at) return std::nullopt;
  const usize latch = h.preds[*at];
  if (latch >= blocks.size()) return std::nullopt;
  const ir::Block& l = blocks[latch];
  if (l.exit.kind != Exit::Branch) return std::nullopt;
  const bool taken = l.exit.taken == header;
  if (taken == (l.exit.not_taken == header)) return std::nullopt;
  if (l.insts.empty()) return std::nullopt;
  const Inst& branch = l.insts.back();
  bool on = false;
  if (branch.name() == "s_cbranch_scc1") on = true;
  else if (branch.name() != "s_cbranch_scc0") return std::nullopt;
  // The back edge is taken while the compare gives this.
  const bool stays = on == taken;
  const auto scc = branch.read(ir::Reg::scc());
  if (!scc) return std::nullopt;
  const Inst* test = inst(*scc);
  if (!test) return std::nullopt;
  const auto cmp = compare(*test);
  if (!cmp) return std::nullopt;
  // The join the test reads, and what the back edge gives it.
  const auto [joined, ahead] = plus(cmp->v);
  const ir::Phi* join = nullptr;
  for (const ir::Phi& f : h.phis) {
    if (f.value == joined) {
      join = &f;
      break;
    }
  }
  if (!join || join->args.size() != h.preds.size()) return std::nullopt;
  std::optional<u32> start;
  u32 step = 0;
  for (usize i = 0; i < join->args.size(); ++i) {
    if (i == *at) {
      const auto [from, by] = plus(join->args[i]);
      if (from != join->value || by == 0) return std::nullopt;
      step = by;
    } else {
      const auto c = constant(join->args[i]);
      if (!c) return std::nullopt;
      if (start && *start != *c) return std::nullopt;
      start = c;
    }
  }
  if (!start) return std::nullopt;
  u32 c = *start;
  for (u32 n = 1; n <= kFollowed; ++n) {
    if (holds(cmp->rel, cmp->is_signed, c + ahead, cmp->k) != stays) return n;
    c += step;
  }
  return std::nullopt;
}

}  // namespace larp::shader::emit::counted
