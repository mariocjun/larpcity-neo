#include "larp/shader/spill.h"

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "larp/shader/rule_trace.h"

namespace larp::shader::spill {

using gfx10::Operand;
using ir::Inst;
using ir::Program;
using ir::Reg;
using ir::Value;
namespace gf = gfx10::fields;

namespace {
// The user-data index of the table's first dword.
constexpr u32 kFirst = 16;
// SGPR codes end here; no root signature reaches it.
constexpr u32 kLastSgpr = 105;

// The entries no register holds, as (first user-data index, dwords), if
// `native` is a compute program that keeps its root parameters in a spilled
// user-data table: the table starts at index 16 and the program has the two
// registers of its address.
std::optional<std::vector<std::pair<u32, u32>>> spilled(const NativeProgram& native) {
  const auto* cs = std::get_if<ComputeIo>(&native.io);
  if (!cs || native.stage != HwStage::Cs) return std::nullopt;
  const u32 registers = cs->user_sgprs();
  std::vector<std::pair<u32, u32>> table;
  std::optional<u32> first;
  for (const RootParam& e : native.layout) {
    if (e.sgprs == 0 || u32{e.user_data} < registers) continue;
    table.emplace_back(u32{e.user_data}, e.sgprs);
    if (!first || u32{e.user_data} < *first) first = e.user_data;
  }
  // Only the one arrangement seen: the table starts at index 16.
  if (first != std::optional<u32>(kFirst) || registers < 2) return std::nullopt;
  return table;
}

bool contains(const std::vector<Value>& set, Value v) { return std::find(set.begin(), set.end(), v) != set.end(); }

// Values some instruction or phi reads; instructions marked in `dropped` (if given) do not count.
std::unordered_set<u32> values_read(const Program& p, const std::vector<std::vector<bool>>* dropped) {
  std::unordered_set<u32> used;
  for (usize b = 0; b < p.blocks.size(); ++b) {
    const ir::Block& block = p.blocks[b];
    for (const ir::Phi& phi : block.phis)
      for (const Value a : phi.args) used.insert(a.id);
    for (usize i = 0; i < block.insts.size(); ++i) {
      if (dropped && (*dropped)[b][i]) continue;
      for (const auto& r : block.insts[i].reads) used.insert(r.second.id);
    }
  }
  return used;
}
}  // namespace

std::expected<Program, ShaderError> build(const NativeProgram& native, bool pair_reused) {
  trace::record_rule(trace::RuleId::P3_SsaSpill);
  // The code as the hardware runs it: each render target's export patched for its full
  // 32-bit format, and what emit/by_hash replaces.
  const auto patched = native.patched_code();
  if (!patched) return std::unexpected(ShaderError::malformed(kPatchPastCode));
  const std::vector<u8>& code = *patched;
  auto p = ir::build(code, native.wave64, native.vgprs, pair_reused);
  if (!p) return p;
  user_data(*p, native);
  return p;
}

bool is_spilled(const NativeProgram& native) { return spilled(native).has_value(); }

usize user_data(Program& p, const NativeProgram& native) {
  const auto table = spilled(native);
  if (!table) return 0;
  const auto entry = [&p](Reg reg) -> std::optional<Value> {
    for (const auto& in : p.inputs)
      if (in.first == reg) return in.second;
    return std::nullopt;
  };
  const std::optional<Value> low = entry(Reg::s(0));
  const std::optional<Value> high = entry(Reg::s(1));
  if (!low || !high) return 0;

  // The pointer's halves: s0 and its copies, s1 & 0xff and its copies.
  std::vector<Value> lows{*low};
  std::vector<Value> highs;
  std::vector<Value> raw_highs{*high};
  // Instructions that only form the pointer: dropped when nothing reads them any more.
  std::vector<std::pair<usize, usize>> forming;
  for (bool changed = true; changed;) {
    changed = false;
    for (usize b = 0; b < p.blocks.size(); ++b) {
      const ir::Block& block = p.blocks[b];
      for (usize i = 0; i < block.insts.size(); ++i) {
        const Inst& inst = block.insts[i];
        const auto* sop = std::get_if<gf::Sop>(&inst.fields);
        if (!sop || !sop->dst || sop->dst->kind != Operand::Scalar) continue;
        const std::optional<Value> out = inst.write(Reg::s(sop->dst->code));
        if (!out) continue;
        const auto read = [&inst](const Operand& op) -> std::optional<Value> {
          if (op.kind == Operand::Scalar && op.code != gfx10::kNull) return inst.read(Reg::s(op.code));
          return std::nullopt;
        };
        std::vector<Value>* found = nullptr;
        const std::string_view name = inst.name();
        if (name == "s_mov_b32" && sop->src.size() == 1) {
          if (const auto v = read(sop->src[0])) {
            if (contains(lows, *v)) found = &lows;
            else if (contains(highs, *v)) found = &highs;
            else if (contains(raw_highs, *v)) found = &raw_highs;
          }
        } else if (name == "s_and_b32" && sop->src.size() == 2) {
          const auto masked = [&](const Operand& a, const Operand& m) {
            if (m.kind != Operand::Literal || m.literal != 0xff) return false;
            const auto v = read(a);
            return v && contains(raw_highs, *v);
          };
          if (masked(sop->src[0], sop->src[1]) || masked(sop->src[1], sop->src[0])) found = &highs;
        }
        if (found && !contains(*found, *out)) {
          found->push_back(*out);
          forming.emplace_back(b, i);
          changed = true;
        }
      }
    }
  }
  if (highs.empty()) return 0;

  const std::unordered_set<u32> read_somewhere = values_read(p, nullptr);
  // The first value number free (wrapping, as the Rust's release arithmetic).
  u32 next = 0;
  const auto number = [&next](Value v) { next = std::max(next, v.id + 1); };
  for (const auto& in : p.inputs) number(in.second);
  for (const ir::Block& block : p.blocks) {
    for (const ir::Phi& phi : block.phis) number(phi.value);
    for (const Inst& inst : block.insts)
      for (const auto& w : inst.writes) number(w.second);
  }

  // Each load through the pointer: its dwords become entry values.
  std::unordered_map<u32, Value> replaced;
  std::vector<std::vector<bool>> dropped(p.blocks.size());
  usize gone = 0;
  ir::Access inputs = p.inputs;
  for (usize b = 0; b < p.blocks.size(); ++b) {
    const ir::Block& block = p.blocks[b];
    dropped[b].assign(block.insts.size(), false);
    for (usize i = 0; i < block.insts.size(); ++i) {
      const Inst& inst = block.insts[i];
      const auto* smem = std::get_if<gf::Smem>(&inst.fields);
      if (!smem || !smem->data || smem->data->kind != Operand::Scalar || smem->base.kind != Operand::Scalar) continue;
      const u8 first = smem->data->code;
      const u8 base = smem->base.code;
      const Operand& soffset = smem->soffset;
      const bool no_soffset = (soffset.kind == Operand::Scalar && soffset.code == gfx10::kNull) ||
                              (soffset.kind == Operand::Const && soffset.code == 128);
      if (!inst.name().starts_with("s_load_dword") || !no_soffset || smem->offset < 0 || smem->offset % 4 != 0)
        continue;
      const std::optional<Value> lo = inst.read(Reg::s(base));
      const std::optional<Value> hi = inst.read(Reg::s(static_cast<u8>(base + 1)));
      if (!lo || !contains(lows, *lo) || !hi || !contains(highs, *hi)) continue;

      ir::Access dwords;
      bool kept = false;
      for (const auto& [reg, v] : inst.writes) {
        if (!reg.is_s() || reg.n() < first) {
          kept = true;
          break;
        }
        const u32 index = kFirst + static_cast<u32>(smem->offset) / 4 + u32{reg.n()} - u32{first};
        const bool declared = std::ranges::any_of(*table, [index](const std::pair<u32, u32>& e) {
          return index >= e.first && index < static_cast<u32>(e.first + e.second);
        });
        if (!declared) {
          if (read_somewhere.contains(v.id)) {
            kept = true;
            break;
          }
          continue;
        }
        if (index > kLastSgpr) {
          kept = true;
          break;
        }
        dwords.emplace_back(Reg::s(index), v);
      }
      if (kept) continue;
      for (const auto& [reg, v] : dwords) {
        Value value;
        const auto known = std::ranges::find_if(inputs, [reg](const auto& e) { return e.first == reg; });
        if (known != inputs.end()) {
          value = known->second;
        } else {
          value = Value{next};
          next += 1;
          inputs.emplace_back(reg, value);
        }
        replaced.insert_or_assign(v.id, value);
      }
      dropped[b][i] = true;
      gone += 1;
    }
  }
  if (gone == 0) return 0;
  p.inputs = std::move(inputs);
  const auto renamed = [&replaced](Value& v) {
    if (const auto to = replaced.find(v.id); to != replaced.end()) v = to->second;
  };
  for (ir::Block& block : p.blocks) {
    for (ir::Phi& phi : block.phis)
      for (Value& a : phi.args) renamed(a);
    for (Inst& inst : block.insts)
      for (auto& r : inst.reads) renamed(r.second);
  }
  // The loads go, then what only formed the pointer.
  for (bool more = true; more;) {
    more = false;
    const std::unordered_set<u32> used = values_read(p, &dropped);
    for (const auto& [b, i] : forming) {
      if (dropped[b][i]) continue;
      const Inst& inst = p.blocks[b].insts[i];
      if (std::ranges::all_of(inst.writes, [&used](const auto& w) { return !used.contains(w.second.id); })) {
        dropped[b][i] = true;
        more = true;
      }
    }
  }
  for (usize b = 0; b < p.blocks.size(); ++b) {
    std::vector<Inst>& insts = p.blocks[b].insts;
    usize kept = 0;
    for (usize i = 0; i < insts.size(); ++i) {
      if (dropped[b][i]) continue;
      if (kept != i) insts[kept] = std::move(insts[i]);
      kept += 1;
    }
    insts.erase(insts.begin() + static_cast<std::ptrdiff_t>(kept), insts.end());
  }
  // The pointer's registers are no inputs once nothing reads them.
  const std::unordered_set<u32> read = values_read(p, nullptr);
  std::erase_if(p.inputs, [&read](const auto& in) { return in.first.i <= 1 && !read.contains(in.second.id); });
  return gone;
}

}  // namespace larp::shader::spill
