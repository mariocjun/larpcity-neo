#include "larp/shader/ir.h"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "larp/shader/emit/sites.h"

namespace larp::shader::ir {

namespace detail {
thread_local bool gone = false;
thread_local bool stall_guard_off = false;
thread_local bool still_wide = false;
namespace {
thread_local bool failed = false;
}
bool rename_failed() noexcept { return std::exchange(failed, false); }
}  // namespace detail

namespace {

using gfx10::Encoding;
using gfx10::Fields;
using gfx10::Instruction;
using gfx10::Operand;
namespace gf = gfx10::fields;
constexpr usize kNever = static_cast<usize>(-1);

std::unexpected<ShaderError> unsupported(usize at, std::string_view what) {
  return std::unexpected(ShaderError::unsupported(at, what));
}
std::unexpected<ShaderError> isa(usize at, std::string_view why) { return std::unexpected(ShaderError::isa(at, why)); }

bool has(std::string_view n, std::string_view part) { return n.find(part) != std::string_view::npos; }
template <class T>
bool contains_v(const std::vector<T>& v, const T& x) {
  return std::ranges::find(v, x) != v.end();
}

// ---- registers read and written -------------------------------------------

using Effects = std::pair<std::vector<Reg>, std::vector<Reg>>;

// Scheduling hints, performance counters and tracing: no effect on results.
constexpr std::string_view kDropped[] = {
    "s_nop",           "s_waitcnt",        "s_waitcnt_vscnt", "s_waitcnt_vmcnt", "s_waitcnt_expcnt",
    "s_waitcnt_lgkmcnt", "s_waitcnt_depctr", "s_wait_idle",   "s_inst_prefetch", "s_clause",
    "s_setprio",       "s_sleep",          "s_ttracedata",    "s_ttracedata_imm", "s_incperflevel",
    "s_decperflevel",  "v_nop",            "v_pipeflush",     "v_clrexcp",
};

// Appends the register dwords an operand names; reading vccz, execz, scc or
// lds_direct reads the register behind it. False: out of range.
bool add_regs(const Operand& op, u8 lanes, std::vector<Reg>& out) {
  switch (op.kind) {
    case Operand::Scalar: {
      if (op.code == gfx10::kNull) return true;
      const u32 end = u32{op.code} + op.dwords;
      // A machine operand ends within the machine's codes, a parked scalar within those past them.
      const u32 limit = op.code < kParked ? 128 : 256;
      if (end > limit) return false;
      for (u32 c = op.code; c < end; ++c) out.push_back(Reg::s(c));
      return true;
    }
    case Operand::Vector:
      if (u32{op.code} + op.dwords > 256) return false;
      for (u32 i = 0; i < op.dwords; ++i) out.push_back(Reg::v(op.code + i));
      return true;
    case Operand::Const:
      if (op.code == 251)
        for (u32 i = 0; i < lanes; ++i) out.push_back(Reg::s(kVcc + i));
      else if (op.code == 252)
        for (u32 i = 0; i < lanes; ++i) out.push_back(Reg::s(kExec + i));
      else if (op.code == 253)
        out.push_back(Reg::scc());
      else if (op.code == 254)
        out.push_back(Reg::s(kM0));
      return true;
    default: return true;
  }
}

// Scalar ALU opcodes that set SCC.
bool writes_scc(Encoding e, std::string_view name) {
  if (e == Encoding::Sopc) return true;
  if (e == Encoding::Sopk) return name.starts_with("s_cmpk_") || name == "s_addk_i32";
  std::string_view stem;
  if (const usize a = name.find('_'); a != std::string_view::npos) {
    const std::string_view rest = name.substr(a + 1);
    stem = rest.substr(0, rest.find('_'));
  }
  static constexpr std::string_view kStems[] = {
      "add",  "sub",  "addc",    "subb",  "min",   "max",   "and",   "or",    "xor",   "andn2",
      "orn2", "nand", "nor",     "xnor",  "lshl",  "lshr",  "ashr",  "bfe",   "absdiff", "lshl1",
      "lshl2", "lshl3", "lshl4", "not",   "wqm",   "bcnt0", "bcnt1", "quadmask", "abs"};
  return has(name, "saveexec") || has(name, "wrexec") || std::ranges::find(kStems, stem) != std::end(kStems);
}

// What an atomic with glc returns: the old value (for compare-and-swap, half the data operand).
Operand atomic_result(const Operand& data, std::string_view name) {
  if (data.kind == Operand::Vector && has(name, "cmpswap")) return Operand::vector(data.code, static_cast<u8>(data.dwords / 2));
  return data;
}

// Registers an instruction reads and writes, one per dword, or none if the IR drops it.
std::expected<std::optional<Effects>, ShaderError> effects(const Instruction& inst, const Fields& fields,
                                                           std::string_view name, u8 lanes, u16 vgprs) {
  if (std::ranges::find(kDropped, name) != std::end(kDropped)) return std::optional<Effects>{};
  const auto nope = [&] { return unsupported(inst.offset, name); };
  std::vector<Reg> r, w;
  const auto mask = [&](std::vector<Reg>& out, u8 code) {
    for (u32 i = 0; i < lanes; ++i) out.push_back(Reg::s(code + i));
  };
  bool bad = false;
  const auto regs = [&](const Operand& op, std::vector<Reg>& out) {
    if (!add_regs(op, lanes, out)) bad = true;
    return !bad;
  };
  const auto out_of_bounds = [&] { return isa(inst.offset, "register range out of bounds"); };
#define REGS(op, out) \
  if (!regs(op, out)) return out_of_bounds()
  const bool vector = !(std::holds_alternative<gf::Sop>(fields) || std::holds_alternative<gf::Sopp>(fields) ||
                        std::holds_alternative<gf::Smem>(fields));
  if (const auto* sop = std::get_if<gf::Sop>(&fields)) {
    if (name.starts_with("s_movrel") || name.starts_with("s_subvector_loop") || name == "s_call_b64" ||
        name == "s_rfe_b64")
      return nope();
    for (const auto& s : sop->src) REGS(s, r);
    if (sop->dst) {
      REGS(*sop->dst, w);
      // These change (or may keep) the destination's old value.
      if (name.starts_with("s_bitset") || name.starts_with("s_cmov") || name == "s_addk_i32" || name == "s_mulk_i32")
        REGS(*sop->dst, r);
    }
    if (name == "s_addc_u32" || name == "s_subb_u32" || name == "s_cmovk_i32" || name.starts_with("s_cselect_") ||
        name.starts_with("s_cmov_"))
      r.push_back(Reg::scc());
    if (has(name, "saveexec") || has(name, "wrexec")) {
      mask(r, kExec);
      mask(w, kExec);
    }
    if (writes_scc(inst.encoding, name)) w.push_back(Reg::scc());
  } else if (std::holds_alternative<gf::Sopp>(fields)) {
    if (name == "s_cbranch_scc0" || name == "s_cbranch_scc1") {
      r.push_back(Reg::scc());
    } else if (name == "s_cbranch_vccz" || name == "s_cbranch_vccnz") {
      mask(r, kVcc);
    } else if (name == "s_cbranch_execz" || name == "s_cbranch_execnz") {
      mask(r, kExec);
    } else if (name == "s_sendmsg" || name == "s_sendmsghalt") {
      r.push_back(Reg::s(kM0));
    } else {
      static constexpr std::string_view kNothing[] = {
          "s_endpgm", "s_endpgm_saved", "s_endpgm_ordered_ps_done", "s_code_end", "s_branch",
          "s_barrier", "s_icache_inv", "s_wakeup", "s_round_mode", "s_denorm_mode"};
      if (std::ranges::find(kNothing, name) == std::end(kNothing)) return nope();
    }
  } else if (const auto* smem = std::get_if<gf::Smem>(&fields)) {
    if (name == "s_memtime" || name == "s_memrealtime" || name == "s_get_waveid_in_workgroup") {
      if (!smem->data) return nope();
      REGS(*smem->data, w);
    } else if (name == "s_gl1_inv" || name == "s_dcache_inv" || name == "s_dcache_wb") {
    } else if (has(name, "_load_") || has(name, "_store_")) {
      REGS(smem->base, r);
      REGS(smem->soffset, r);
      if (!smem->data) return nope();
      if (has(name, "_load_")) {
        REGS(*smem->data, w);
      } else {
        REGS(*smem->data, r);
      }
    } else {
      return nope();
    }
  } else if (const auto* v = std::get_if<gfx10::Valu>(&fields)) {
    bool src_indexed = false, dst_indexed = false;
    if (name == "v_movrels_b32") src_indexed = true;
    else if (name == "v_movreld_b32") dst_indexed = true;
    else if (name == "v_movrelsd_b32" || name == "v_movrelsd_2_b32" || name == "v_swaprel_b32")
      src_indexed = dst_indexed = true;
    // v[reg + M0] for any M0 that stays inside the program's VGPRs.
    const auto indexed = [&](const Operand& op, std::vector<Reg>& out) {
      if (op.kind != Operand::Vector || u16{op.code} >= vgprs) return false;
      for (u32 reg = op.code; reg < vgprs; ++reg) out.push_back(Reg::v(reg));
      return true;
    };
    const auto relative_error = [&] { return isa(inst.offset, "relative VGPR base outside the program's VGPRs"); };
    for (usize i = 0; i < v->src.size(); ++i) {
      if (i == 0 && src_indexed) {
        if (!indexed(v->src[i], r)) return relative_error();
      } else {
        REGS(v->src[i], r);
      }
    }
    // GFX10 compares into EXEC write nothing else.
    if (name.starts_with("v_cmpx")) {
      mask(w, kExec);
    } else if (v->dst) {
      if (dst_indexed) {
        if (!indexed(*v->dst, w)) return relative_error();
      } else {
        REGS(*v->dst, w);
      }
    }
    if (v->carry) REGS(*v->carry, w);
    if (name == "v_swap_b32") {
      REGS(v->src[0], w);
      if (v->dst) REGS(*v->dst, r);
    } else if (name == "v_swaprel_b32") {
      if (!indexed(v->src[0], w)) return relative_error();
      if (v->dst && !indexed(*v->dst, r)) return relative_error();
    } else if (name == "v_div_fmas_f32" || name == "v_div_fmas_f64") {
      mask(r, kVcc);
    }
    if (name.starts_with("v_interp_") || src_indexed || dst_indexed) r.push_back(Reg::s(kM0));
  } else if (const auto* vi = std::get_if<gf::Vintrp>(&fields)) {
    REGS(vi->src, r);
    r.push_back(Reg::s(kM0));
    REGS(vi->dst, w);
  } else if (const auto* ds = std::get_if<gf::Ds>(&fields)) {
    if (ds->addr) REGS(*ds->addr, r);
    for (const auto& d : ds->data) REGS(d, r);
    if (ds->dst) REGS(*ds->dst, w);
    if (ds->gds || name.starts_with("ds_gws") || has(name, "addtid") || name == "ds_ordered_count" ||
        name == "ds_append" || name == "ds_consume")
      r.push_back(Reg::s(kM0));
  } else if (const auto* buf = std::get_if<gf::Buffer>(&fields)) {
    if (buf->offen || buf->idxen) REGS(buf->addr, r);
    REGS(buf->rsrc, r);
    REGS(buf->soffset, r);
    if (buf->lds) r.push_back(Reg::s(kM0));
    if (buf->data) {
      if (has(name, "_load_")) {
        if (!buf->lds) REGS(*buf->data, w);
      } else if (has(name, "_store_")) {
        REGS(*buf->data, r);
      } else if (has(name, "_atomic_")) {
        REGS(*buf->data, r);
        if (buf->cache.glc) REGS(atomic_result(*buf->data, name), w);
      } else {
        return nope();
      }
    }
  } else if (const auto* img = std::get_if<gf::Image>(&fields)) {
    for (const auto& a : img->addr) REGS(a, r);
    REGS(img->rsrc, r);
    if (img->sampler) REGS(*img->sampler, r);
    if (has(name, "_store")) {
      REGS(img->data, r);
    } else if (has(name, "_atomic_")) {
      REGS(img->data, r);
      if (img->cache.glc) REGS(atomic_result(img->data, name), w);
    } else {
      REGS(img->data, w);
    }
  } else if (const auto* flat = std::get_if<gf::Flat>(&fields)) {
    for (const auto* o : {&flat->addr, &flat->data, &flat->saddr})
      if (*o) REGS(**o, r);
    if (flat->dst) REGS(*flat->dst, w);
  } else if (const auto* ex = std::get_if<gf::Exp>(&fields)) {
    for (const auto& s : ex->src)
      if (s) REGS(*s, r);
  }
#undef REGS
  if (vector) mask(r, kExec);
  std::vector<Reg> unique;
  unique.reserve(r.size());
  for (const Reg reg : r)
    if (!contains_v(unique, reg)) unique.push_back(reg);
  return std::optional<Effects>(Effects{std::move(unique), std::move(w)});
}

// ---- register sets --------------------------------------------------------

using RegSet = std::array<u64, (kRegs + 63) / 64>;
void insert(RegSet& set, Reg r) { set[r.i / 64] |= u64{1} << (r.i % 64); }
bool contains(const RegSet& set, Reg r) { return (set[r.i / 64] >> (r.i % 64) & 1) != 0; }
// In Reg order, which is also index order.
std::vector<Reg> members(const RegSet& set) {
  std::vector<Reg> out;
  for (usize i = 0; i < kRegs; ++i)
    if ((set[i / 64] >> (i % 64) & 1) != 0) out.push_back(Reg{static_cast<u16>(i)});
  return out;
}
// `outs` is sorted by register.
Value lookup(const Access& outs, Reg r) {
  const auto it = std::ranges::lower_bound(outs, r, {}, &std::pair<Reg, Value>::first);
  return (it != outs.end() && it->first == r) ? it->second : kNone;
}

// ---- unspill ---------------------------------------------------------------

struct Park {
  bool save;
  u8 reg, code;
  u32 lane;
  friend constexpr bool operator==(const Park&, const Park&) = default;
};

// v_writelane_b32 vN, sX, K / v_readlane_b32 sX, vN, K.
std::optional<Park> parked(const Instruction& inst, const Fields& fields) {
  const auto* v = std::get_if<gfx10::Valu>(&fields);
  if (!v) return std::nullopt;
  if (v->abs != 0 || v->neg != 0 || v->opsel != 0 || v->clamp || v->omod != 0 || v->sdwa || v->dpp) return std::nullopt;
  const auto name = inst.name();
  if (!name || !v->dst || v->src.size() != 2) return std::nullopt;
  const Operand& k = v->src[1];
  if (k.kind != Operand::Const || k.code < 128 || k.code > 191) return std::nullopt;
  const u32 lane = k.code - 128u;
  if (*name == "v_writelane_b32" && v->dst->kind == Operand::Vector && v->src[0].kind == Operand::Scalar &&
      v->src[0].code < 105)
    return Park{true, v->dst->code, v->src[0].code, lane};
  if (*name == "v_readlane_b32" && v->dst->kind == Operand::Scalar && v->dst->code < 105 &&
      v->src[0].kind == Operand::Vector)
    return Park{false, v->src[0].code, v->dst->code, lane};
  return std::nullopt;
}

struct Move {
  usize index;
  u8 dst, src;
  friend constexpr auto operator<=>(const Move&, const Move&) = default;
};

// A compiler can use the same two lanes for a 64-bit mask at one
// point and independent scalars elsewhere. Recover a paired move only
// when every path to both restores reads the matching halves. Adapted
// from Bruno Magalhães' site_pairs (#432) and rufi's 3a02800df (#5459).
using Slot = std::pair<u8, u32>;

struct ParkPair {
  std::vector<std::pair<usize, usize>> moves;
  u8 code = 0;
};

template <class Partner>
std::vector<ParkPair> reused_pairs(const std::vector<Instruction>& list, const std::vector<usize>& leaders,
                                   std::span<const gfx10::Flow> flows, const std::vector<std::optional<Park>>& parks,
                                   const std::vector<Slot>& slots, const std::vector<Slot>& pairs,
                                   const Partner& partner) {
  // Cut at the same leaders as build(). An unknown edge invalidates the proof.
  std::vector<usize> block;
  block.reserve(list.size());
  for (const auto& inst : list)
    block.push_back(static_cast<usize>(std::ranges::upper_bound(leaders, inst.offset) - leaders.begin()) - 1);
  std::vector<std::vector<usize>> next(leaders.size());
  for (usize i = 0; i < list.size(); ++i) {
    if (i + 1 < list.size() && block[i] == block[i + 1]) continue;
    auto& succ = next[block[i]];
    const auto& flow = flows[i];
    if (flow.kind == gfx10::Flow::Jump || flow.kind == gfx10::Flow::Branch) {
      const auto it = std::ranges::lower_bound(leaders, flow.target);
      if (it == leaders.end() || *it != flow.target) return {};
      succ.push_back(static_cast<usize>(it - leaders.begin()));
    }
    if (flow.kind == gfx10::Flow::Next || flow.kind == gfx10::Flow::Branch) {
      if (i + 1 == list.size()) return {};
      succ.push_back(block[i + 1]);
    }
  }

  std::vector<ParkPair> result;
  std::vector<bool> claimed(list.size());
  for (const auto& [reg, lane] : slots) {
    if (!contains_v(slots, Slot{reg, lane + 1}) || contains_v(pairs, Slot{reg, lane}) ||
        contains_v(pairs, Slot{reg, lane + 1}) || (lane && contains_v(pairs, Slot{reg, lane - 1})))
      continue;
    std::vector<usize> sites;
    for (usize i = 0; i < parks.size(); ++i)
      if (parks[i] && parks[i]->reg == reg && (parks[i]->lane == lane || parks[i]->lane == lane + 1))
        sites.push_back(i);
    const usize n = sites.size();
    std::vector<usize> parent(n), mate(n, kNever);
    std::vector<bool> bad(n);
    for (usize j = 0; j < n; ++j) parent[j] = j;
    const auto root = [&](usize j) {
      while (parent[j] != j) {
        parent[j] = parent[parent[j]];
        j = parent[j];
      }
      return j;
    };
    // Join matching low/high operations within their block. A lone or
    // shared site disqualifies its whole connected component.
    for (usize j = 0; j < n; ++j) {
      if (parks[sites[j]]->lane != lane) continue;
      const auto high = partner(sites[j]);
      if (!high) continue;
      const auto it = std::ranges::lower_bound(sites, *high);
      if (it == sites.end() || *it != *high) continue;
      const usize k = static_cast<usize>(it - sites.begin());
      parent[root(j)] = root(k);
      if (mate[k] != kNever) bad[k] = true;
      mate[j] = k;
      mate[k] = j;
    }

    // Each bit names one save of this lane. Entry means that at least
    // one path arrives with no save. A loop can add further definitions.
    std::vector<std::vector<usize>> reads(n);
    const auto connect = [&](u32 which) {
      std::vector<usize> saves;
      std::vector<u64> last(next.size());
      for (usize j = 0; j < n; ++j) {
        const Park& p = *parks[sites[j]];
        if (p.lane != which || !p.save) continue;
        if (saves.size() >= 62) return false;
        last[block[sites[j]]] = u64{1} << saves.size();
        saves.push_back(j);
      }
      const u64 entry = u64{1} << saves.size();
      std::vector<u64> reach(next.size());
      reach[0] = entry;
      for (bool changed = true; changed;) {
        changed = false;
        for (usize b = 0; b < next.size(); ++b) {
          const u64 out = last[b] ? last[b] : reach[b];
          for (const usize succ : next[b]) {
            if ((out & ~reach[succ]) == 0) continue;
            reach[succ] |= out;
            changed = true;
          }
        }
      }
      // Transfer in instruction order so a later save in this block
      // cannot be mistaken for the one read by an earlier restore.
      usize saved = 0;
      for (usize j = 0; j < n; ++j) {
        const Park& p = *parks[sites[j]];
        if (p.lane != which) continue;
        u64& bits = reach[block[sites[j]]];
        if (p.save) {
          bits = u64{1} << saved++;
          continue;
        }
        if (!bits || (bits & entry)) bad[j] = true;
        for (usize k = 0; k < saves.size(); ++k) {
          if (!(bits & (u64{1} << k))) continue;
          reads[j].push_back(saves[k]);
          parent[root(j)] = root(saves[k]);
        }
      }
      return true;
    };
    if (!connect(lane) || !connect(lane + 1)) continue;

    std::map<usize, ParkPair> groups;
    std::set<usize> rejected;
    for (usize j = 0; j < n; ++j) {
      const usize group = root(j);
      if (bad[j] || claimed[sites[j]] || mate[j] == kNever) {
        rejected.insert(group);
        continue;
      }
      if (parks[sites[j]]->lane != lane) continue;
      if (!parks[sites[j]]->save) {
        std::vector<usize> expected;
        for (const usize save : reads[j]) expected.push_back(mate[save]);
        std::ranges::sort(expected);
        if (expected != reads[mate[j]]) rejected.insert(group);
      }
      groups[group].moves.emplace_back(sites[j], sites[mate[j]]);
    }
    for (auto& [key, group] : groups) {
      if (rejected.contains(key)) continue;
      if (std::ranges::none_of(group.moves, [&](const auto& op) { return !parks[op.first]->save; })) continue;
      for (const auto& [a, b] : group.moves) claimed[a] = claimed[b] = true;
      result.push_back(std::move(group));
    }
  }
  return result;
}

// Scalar registers the compiler parked in lanes of a VGPR, as scalar moves
// (see the Rust for the whole story). Returns the moves (index in `list`,
// destination code, source code) in order.
std::vector<Move> unspill(std::vector<Instruction>& list, const std::vector<usize>& leaders,
                          std::span<const gfx10::Flow> flows, bool wave64, u8 lanes, u16 vgprs, bool pair_reused) {
  // Scalar parking only ever matches v_writelane_b32 or v_readlane_b32: with
  // neither, nothing is parked.
  if (std::ranges::none_of(list, [](const Instruction& inst) {
        const auto name = inst.name();
        return name && (*name == "v_writelane_b32" || *name == "v_readlane_b32");
      }))
    return {};
  std::array<bool, 256> stores{}, other{};
  std::array<bool, 128> used{};
  std::vector<std::optional<Park>> parks;
  std::vector<std::vector<u8>> written, read;
  parks.reserve(list.size());
  for (const auto& inst : list) {
    const auto name = inst.name();
    if (!name) return {};
    const auto fields = gfx10::decode_fields(inst, wave64);
    const auto park = parked(inst, fields);
    const auto eff = effects(inst, fields, *name, lanes, vgprs);
    if (!eff) return {};
    std::vector<u8> codes, from;
    if (*eff) {
      const auto& [reads, writes] = **eff;
      for (const Reg reg : writes)
        if (reg.is_s()) codes.push_back(reg.n());
      for (const Reg reg : reads)
        if (reg.is_s()) from.push_back(reg.n());
      // An M0-relative read names every VGPR from its base up; it does not make those VGPRs ordinary ones.
      const bool relative = *name == "v_movrels_b32";
      const usize n_reads = reads.size();
      for (usize k = 0; k < n_reads + writes.size(); ++k) {
        const Reg reg = k < n_reads ? reads[k] : writes[k - n_reads];
        if (relative && k < n_reads && reg.is_v()) continue;
        if (reg.is_s()) used[reg.n()] = true;
        else if (reg.is_v() && park && park->reg == reg.n()) stores[reg.n()] = true;
        else if (reg.is_v()) other[reg.n()] = true;
      }
    }
    parks.push_back(park);
    written.push_back(std::move(codes));
    read.push_back(std::move(from));
  }
  for (auto& park : parks)
    if (park && other[park->reg]) park.reset();
  if (std::ranges::all_of(parks, [](const auto& p) { return !p.has_value(); })) return {};
  const auto leader = [&](usize i) { return std::ranges::binary_search(leaders, list[i].offset); };
  std::vector<std::pair<u8, u32>> slots;
  for (const auto& p : parks)
    if (p) slots.emplace_back(p->reg, p->lane);
  std::ranges::sort(slots);
  slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
  const auto partner = [&](usize i) -> std::optional<usize> {
    if (!parks[i]) return std::nullopt;
    const auto [save, reg, code, lane] = *parks[i];
    const u8 code1 = static_cast<u8>(code + 1);
    for (usize j = i + 1; j < list.size() && !leader(j); ++j) {
      if (parks[j] == std::optional<Park>(Park{save, reg, code1, lane + 1})) return j;
      const bool lanes_touched = parks[j] && (save || parks[j]->save) && parks[j]->reg == reg &&
                                 (parks[j]->lane == lane || parks[j]->lane == lane + 1);
      if (lanes_touched || contains_v(written[j], code) || contains_v(written[j], code1) ||
          (!save && contains_v(read[j], code1)))
        return std::nullopt;
    }
    return std::nullopt;
  };
  std::vector<std::pair<u8, u32>> pairs;
  for (const auto& [reg, lane] : slots) {
    const bool seen = std::ranges::any_of(pairs, [&](const auto& p) { return p.first == reg && p.second + 1 == lane; });
    if (!wave64 || seen || !contains_v(slots, std::pair<u8, u32>(reg, lane + 1))) continue;
    std::vector<usize> lower;
    for (usize i = 0; i < list.size(); ++i)
      if (parks[i] && parks[i]->reg == reg && parks[i]->lane == lane) lower.push_back(i);
    usize upper = 0;
    for (const auto& p : parks)
      if (p && p->reg == reg && p->lane == lane + 1) ++upper;
    bool all = true;
    std::vector<usize> distinct;
    for (const usize i : lower) {
      const auto q = partner(i);
      if (!q) all = false;
      else distinct.push_back(*q);
    }
    std::ranges::sort(distinct);
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    if (all && distinct.size() == lower.size() && upper == lower.size()) pairs.emplace_back(reg, lane);
  }
  // Codes for the parked scalars: the trap temporaries, then SGPRs the
  // program never names (from the top), then the codes past the machine's.
  constexpr usize past = kParked;
  std::array<bool, 256> spare{};
  for (usize c = 0; c < 105; ++c) spare[c] = !used[c];
  for (usize c = 108; c <= 123; ++c) spare[c] = !used[c];
  for (usize c = past; c < 255; ++c) spare[c] = true;
  std::vector<std::pair<std::pair<u8, u32>, u8>> codes;
  const auto take_pair = [&]() -> std::optional<u8> {
    std::optional<usize> at;
    const auto try_c = [&](usize c) {
      if (!at && spare[c] && spare[c + 1]) at = c;
    };
    for (usize c = 108; c < 123; ++c) try_c(c);
    for (usize c = 104; c-- > 0;) try_c(c);
    for (usize c = past; c < 254; ++c) try_c(c);
    if (!at) return std::nullopt;
    spare[*at] = spare[*at + 1] = false;
    return static_cast<u8>(*at);
  };
  for (const auto& [reg, lane] : pairs) {
    const auto at = take_pair();
    if (!at) return {};
    codes.push_back({{reg, lane}, *at});
    codes.push_back({{reg, lane + 1}, static_cast<u8>(*at + 1)});
  }
  std::vector<ParkPair> reused;
  if (pair_reused && wave64) {
    reused = reused_pairs(list, leaders, flows, parks, slots, pairs, partner);
    // Reserve all pairs before assigning the old scalar slots, or none
    // if that would starve a slot or leave a pair without two codes.
    const auto before = spare;
    bool fitted = true;
    for (auto& pair : reused) {
      const auto at = take_pair();
      if (!at) {
        fitted = false;
        break;
      }
      pair.code = *at;
    }
    if (!fitted || static_cast<usize>(std::ranges::count(spare, true)) < slots.size() - codes.size()) {
      spare = before;
      reused.clear();
    }
  }
  for (const auto& slot : slots) {
    if (std::ranges::any_of(codes, [&](const auto& c) { return c.first == slot; })) continue;
    std::optional<usize> at;
    for (usize c = 108; c <= 123 && !at; ++c)
      if (spare[c]) at = c;
    for (usize c = 105; c-- > 0 && !at;)
      if (spare[c]) at = c;
    for (usize c = past; c < 255 && !at; ++c)
      if (spare[c]) at = c;
    if (!at) return {};
    spare[*at] = false;
    codes.push_back({slot, static_cast<u8>(*at)});
  }
  const auto code_of = [&](u8 reg, u32 lane) -> std::optional<u8> {
    for (const auto& c : codes)
      if (c.first == std::pair<u8, u32>(reg, lane)) return c.second;
    return std::nullopt;
  };
  // s_mov_b32 / s_mov_b64 dst, src (SOP1, opcodes 3 and 4); s_nop. A code
  // from kParked up does not fit the word: s0 stands in for it there.
  const auto field = [](u8 code) -> u32 { return code < kParked ? code : 0; };
  const auto mov = [&](bool wide, u8 dst, u8 src) {
    return 0xBE80'0000u | field(dst) << 16 | (3u + (wide ? 1u : 0u)) << 8 | field(src);
  };
  struct Edit {
    usize at;
    std::optional<std::tuple<bool, u8, u8>> move;
  };
  std::vector<Edit> edits;
  for (const auto& pair : reused) {
    for (const auto& [lo, hi] : pair.moves) {
      const auto& p = *parks[lo];
      const u8 dst = p.save ? pair.code : p.code, src = p.save ? p.code : pair.code;
      edits.push_back({p.save ? hi : lo, std::tuple<bool, u8, u8>{true, dst, src}});
      edits.push_back({p.save ? lo : hi, std::nullopt});
      parks[lo].reset();
      parks[hi].reset();
    }
  }
  for (usize i = 0; i < list.size(); ++i) {
    if (!parks[i]) continue;
    const auto [save, reg, code, lane] = *parks[i];
    const auto slot = code_of(reg, lane);
    if (!slot) return {};
    if (contains_v(pairs, std::pair<u8, u32>(reg, lane))) {
      const auto j = partner(i);
      if (!j) return {};
      // A save moves the pair where its second half is saved; a restore where its first half is restored.
      const usize at = save ? *j : i, gone_at = save ? i : *j;
      const u8 dst = save ? *slot : code, src = save ? code : *slot;
      edits.push_back({at, std::tuple<bool, u8, u8>{true, dst, src}});
      edits.push_back({gone_at, std::nullopt});
    } else if (lane > 0 && contains_v(pairs, std::pair<u8, u32>(reg, lane - 1))) {
      // the upper half of a pair: moved with the lower
    } else {
      const u8 dst = save ? *slot : code, src = save ? code : *slot;
      edits.push_back({i, std::tuple<bool, u8, u8>{false, dst, src}});
    }
  }
  std::vector<Move> moves;
  for (const auto& e : edits) {
    Instruction& inst = list[e.at];
    if (e.move) {
      const auto [wide, dst, src] = *e.move;
      inst = Instruction{inst.offset, Encoding::Sop1, static_cast<u16>(3 + (wide ? 1 : 0)), {mov(wide, dst, src)}};
      moves.push_back({e.at, dst, src});
    } else {
      inst = Instruction{inst.offset, Encoding::Sopp, 0, {0xBF80'0000u}};
    }
  }
  std::ranges::sort(moves);
  return moves;
}

// ---- graph -----------------------------------------------------------------

// Recomputes every block's predecessors from the exits.
void link(std::vector<Block>& blocks) {
  for (auto& b : blocks) b.preds.clear();
  for (usize b = 0; b < blocks.size(); ++b)
    for (const usize s : blocks[b].exit.successors()) blocks[s].preds.push_back(b);
}

// A loop among the `inside` blocks entered at more than one block, with its entries.
std::optional<std::pair<std::vector<bool>, std::vector<usize>>> multi_entry_loop(const std::vector<Block>& blocks,
                                                                                 const std::vector<bool>& inside) {
  const usize n = blocks.size();
  const auto reach = [&](usize from, bool forward) {
    std::vector<bool> seen(n, false);
    std::vector<usize> stack{from};
    while (!stack.empty()) {
      const usize b = stack.back();
      stack.pop_back();
      const auto next = forward ? blocks[b].exit.successors() : blocks[b].preds;
      for (const usize x : next) {
        if (inside[x] && !seen[x]) {
          seen[x] = true;
          stack.push_back(x);
        }
      }
    }
    return seen;
  };
  std::vector<bool> done(n, false);
  for (usize v = 0; v < n; ++v) {
    if (!inside[v] || done[v]) continue;
    const auto ahead = reach(v, true), behind = reach(v, false);
    std::vector<bool> region(n);
    for (usize b = 0; b < n; ++b) region[b] = ahead[b] && behind[b];
    if (!region[v]) continue;
    std::vector<usize> entries;
    for (usize b = 0; b < n; ++b) {
      if (!region[b]) continue;
      done[b] = true;
    }
    for (usize b = 0; b < n; ++b)
      if (region[b] && std::ranges::any_of(blocks[b].preds, [&](usize p) { return !region[p]; })) entries.push_back(b);
    if (entries.size() == 1) {
      auto nested = region;
      nested[entries[0]] = false;
      if (auto found = multi_entry_loop(blocks, nested)) return found;
    } else if (entries.size() > 1) {
      return std::pair{std::move(region), std::move(entries)};
    }
  }
  return std::nullopt;
}

// Node splitting, before SSA: while a loop is entered at several blocks,
// another entry's outside predecessors move to a copy of everything that
// entry reaches in the loop before the header.
std::expected<void, ShaderError> split_irreducible(std::vector<Block>& blocks) {
  const usize limit = 4 * blocks.size() + 64;
  for (;;) {
    const auto order = reverse_postorder(blocks);
    std::vector<usize> index(blocks.size(), kNever);
    for (usize i = 0; i < order.size(); ++i) index[order[i]] = i;
    const auto edge = irreducible_edge(blocks, order, index);
    if (!edge) return {};
    auto found = multi_entry_loop(blocks, std::vector<bool>(blocks.size(), true));
    if (!found || blocks.size() >= limit) return unsupported(blocks[edge->first].offset, "irreducible control flow");
    auto& [region, entries] = *found;
    std::ranges::stable_sort(entries, {}, [&](usize e) { return index[e]; });
    const usize header = entries[0], entry = entries[1];
    std::vector<usize> copy(blocks.size(), kNever);
    std::vector<usize> copied;
    std::vector<usize> stack{entry};
    while (!stack.empty()) {
      const usize b = stack.back();
      stack.pop_back();
      if (copy[b] != kNever) continue;
      copy[b] = blocks.size() + copied.size();
      copied.push_back(b);
      for (const usize s : blocks[b].exit.successors())
        if (region[s] && s != header) stack.push_back(s);
    }
    const auto retarget = [](Exit& exit, auto&& to) {
      if (exit.kind == Exit::Jump) {
        exit.taken = to(exit.taken);
      } else if (exit.kind == Exit::Branch) {
        exit.taken = to(exit.taken);
        exit.not_taken = to(exit.not_taken);
      }
    };
    for (const usize b : copied) {
      Block block = blocks[b];
      retarget(block.exit, [&](usize s) { return copy[s] == kNever ? s : copy[s]; });
      blocks.push_back(std::move(block));
    }
    std::vector<usize> outside;
    for (const usize p : blocks[entry].preds)
      if (!region[p]) outside.push_back(p);
    for (const usize p : outside) retarget(blocks[p].exit, [&](usize s) { return s == entry ? copy[entry] : s; });
    link(blocks);
  }
}

// Registers live into and out of each block.
std::pair<std::vector<RegSet>, std::vector<RegSet>> liveness(const std::vector<Block>& blocks,
                                                             const std::vector<usize>& order) {
  const RegSet empty{};
  std::vector<RegSet> uses(blocks.size(), empty), defs(blocks.size(), empty);
  for (usize b = 0; b < blocks.size(); ++b) {
    for (const auto& inst : blocks[b].insts) {
      for (const auto& [reg, v] : inst.reads)
        if (!contains(defs[b], reg)) insert(uses[b], reg);
      for (const auto& [reg, v] : inst.writes) insert(defs[b], reg);
    }
  }
  std::vector<RegSet> live_in(blocks.size(), empty), live_out(blocks.size(), empty);
  for (bool changed = true; changed;) {
    changed = false;
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
      const usize b = *it;
      RegSet out = empty;
      for (const usize s : blocks[b].exit.successors())
        for (usize w = 0; w < out.size(); ++w) out[w] |= live_in[s][w];
      RegSet inn{};
      for (usize w = 0; w < inn.size(); ++w) inn[w] = uses[b][w] | (out[w] & ~defs[b][w]);
      if (inn != live_in[b] || out != live_out[b]) {
        live_in[b] = inn;
        live_out[b] = out;
        changed = true;
      }
    }
  }
  return {std::move(live_in), std::move(live_out)};
}

// Phis whose arguments are all one value (or the phi itself) are replaced by
// it. False where the Rust would index with kNone (a value never renamed).
bool remove_trivial_phis(std::vector<Block>& blocks, u32 values) {
  // The Rust indexes `replaced` with every phi argument and every read, also
  // the stale ones of blocks that can no longer be reached.
  for (const auto& block : blocks) {
    for (const auto& phi : block.phis)
      for (const Value a : phi.args)
        if (a.id >= values) return false;
    for (const auto& inst : block.insts)
      for (const auto& read : inst.reads)
        if (read.second.id >= values) return false;
  }
  std::vector<Value> replaced(values);
  for (u32 i = 0; i < values; ++i) replaced[i] = Value{i};
  const auto find = [&](Value v) {
    while (replaced[v.id] != v) v = replaced[v.id];
    return v;
  };
  for (bool changed = true; changed;) {
    changed = false;
    for (auto& block : blocks) {
      std::erase_if(block.phis, [&](const Phi& phi) {
        std::optional<Value> only;
        for (const Value raw : phi.args) {
          const Value a = find(raw);
          if (a == phi.value || only == a) continue;
          if (only) return false;
          only = a;
        }
        if (!only) return false;
        replaced[phi.value.id] = *only;
        changed = true;
        return true;
      });
    }
  }
  for (auto& block : blocks) {
    for (auto& phi : block.phis)
      for (auto& a : phi.args) a = find(a);
    for (auto& inst : block.insts)
      for (auto& [r, v] : inst.reads) v = find(v);
  }
  return true;
}

// Renames register reads and writes after changing edges in a reducible graph.
std::expected<Program, ShaderError> rename(std::vector<Block> blocks, bool wave64, u16 vgprs) {
  const auto order = reverse_postorder(blocks);
  const auto [live_in, live_out] = liveness(blocks, order);
  u32 values = 0;
  const auto new_value = [&] { return Value{values++}; };
  Access inputs;
  std::vector<Access> outs(blocks.size());
  std::array<Value, kRegs> current;
  for (const usize b : order) {
    current.fill(kNone);
    Block& block = blocks[b];
    for (const Reg reg : members(live_in[b])) {
      Value v;
      if (block.preds.empty()) {
        v = new_value();
        inputs.emplace_back(reg, v);
      } else if (block.preds.size() == 1) {
        // A single predecessor comes earlier in reverse postorder.
        v = lookup(outs[block.preds[0]], reg);
      } else {
        v = new_value();
        block.phis.push_back(Phi{reg, v, {}});
      }
      current[reg.i] = v;
    }
    for (auto& inst : block.insts) {
      for (auto& [reg, v] : inst.reads) v = current[reg.i];
      for (auto& [reg, v] : inst.writes) {
        v = new_value();
        current[reg.i] = v;
      }
    }
    for (const Reg reg : members(live_out[b])) outs[b].emplace_back(reg, current[reg.i]);
  }
  for (auto& block : blocks)
    for (auto& phi : block.phis) {
      phi.args.clear();
      for (const usize p : block.preds) phi.args.push_back(lookup(outs[p], phi.reg));
    }
  if (!remove_trivial_phis(blocks, values)) {
    detail::failed = true;
    return unsupported(0, kUnreachableJoin);
  }
  return Program{wave64, vgprs, std::move(blocks), std::move(inputs)};
}

// The natural loops of a reducible graph: per header, the blocks of its loop.
std::vector<std::pair<usize, std::vector<bool>>> loops(const std::vector<Block>& blocks) {
  const usize n = blocks.size();
  const auto order = reverse_postorder(blocks);
  std::vector<usize> index(n, kNever);
  for (usize i = 0; i < order.size(); ++i) index[order[i]] = i;
  std::vector<std::pair<usize, std::vector<bool>>> out;
  for (const usize q : order) {
    for (const usize h : blocks[q].exit.successors()) {
      if (index[h] > index[q]) continue;
      usize k = out.size();
      for (usize i = 0; i < out.size(); ++i)
        if (out[i].first == h) {
          k = i;
          break;
        }
      if (k == out.size()) {
        std::vector<bool> body(n, false);
        body[h] = true;
        out.emplace_back(h, std::move(body));
      }
      auto& body = out[k].second;
      std::vector<usize> stack{q};
      while (!stack.empty()) {
        const usize x = stack.back();
        stack.pop_back();
        if (body[x] || index[x] == kNever) continue;
        body[x] = true;
        stack.insert(stack.end(), blocks[x].preds.begin(), blocks[x].preds.end());
      }
    }
  }
  return out;
}

// The branches a stripped form left out that must stay branches after all.
std::vector<usize> unfit(const Program& p) {
  const usize n = p.blocks.size();
  const auto sites = left(p);
  if (sites.empty()) return {};
  const auto order = reverse_postorder(p.blocks);
  std::vector<usize> index(n, kNever);
  for (usize i = 0; i < order.size(); ++i) index[order[i]] = i;
  const auto idom = idoms(p.blocks, order, index);
  const auto w = ways(p);
  std::vector<usize> bad;
  for (const auto& site : sites) {
    bool behind = true;
    for (usize x0 = 0; x0 < n && behind; ++x0) {
      if (!site.region[x0]) continue;
      usize x = x0;
      for (;;) {
        if (x == site.block) break;
        if (idom[x] == x || idom[x] == kNever) {
          behind = false;
          break;
        }
        x = idom[x];
      }
    }
    const auto next = [&](usize x) {
      std::vector<usize> all;
      if (w[x] && site.region[w[x]->header]) all = {w[x]->to};
      else all = p.blocks[x].exit.successors();
      std::vector<usize> out;
      for (const usize t : all)
        if (site.region[t]) out.push_back(t);
      return out;
    };
    std::vector<u8> state(n, 0);  // 0 new, 1 on the stack, 2 done
    bool round = false;
    for (usize start = 0; start < n; ++start) {
      if (!site.region[start] || state[start] != 0) continue;
      std::vector<std::pair<usize, usize>> stack{{start, 0}};
      state[start] = 1;
      while (!stack.empty()) {
        auto& top = stack.back();
        const auto [x, k] = top;
        top.second += 1;
        const auto nx = next(x);
        if (k < nx.size()) {
          const usize t = nx[k];
          if (state[t] == 1) {
            round = true;
          } else if (state[t] == 0) {
            state[t] = 1;
            stack.emplace_back(t, 0);
          }
        } else {
          state[x] = 2;
          stack.pop_back();
        }
      }
    }
    if ((!behind || round) && !p.blocks[site.block].insts.empty())
      bad.push_back(p.blocks[site.block].insts.back().machine.offset);
  }
  return bad;
}

std::optional<usize> mark_of(const Program& p, usize b) {
  if (p.blocks[b].insts.empty()) return std::nullopt;
  return p.blocks[b].insts.back().machine.offset;
}

// `p` with the branches closing the blocks of `which` left out. Branches that
// turn out unfit are put back, until none is. None if no branch is left out
// (or, where the Rust panics, renaming fails: detail::rename_failed()).
std::optional<Program> strip(const Program& p, std::vector<usize> which) {
  for (;;) {
    if (which.empty()) return std::nullopt;
    auto blocks = p.blocks;
    for (const usize b : which) {
      if (blocks[b].exit.kind == Exit::Branch) {
        blocks[b].exit = Exit::jump(blocks[b].exit.not_taken);
        if (!gone_on()) blocks[b].insts.pop_back();
      }
    }
    for (auto& block : blocks) block.phis.clear();
    link(blocks);
    if (!split_irreducible(blocks)) return std::nullopt;
    auto stripped = rename(std::move(blocks), p.wave64, p.vgprs);
    if (!stripped) return std::nullopt;
    if (!gone_on()) return std::move(*stripped);
    const auto bad = unfit(*stripped);
    if (bad.empty()) return std::move(*stripped);
    const usize before = which.size();
    std::erase_if(which, [&](usize b) {
      const auto m = mark_of(p, b);
      return m && contains_v(bad, *m);
    });
    if (which.size() == before) return std::nullopt;
  }
}

bool ends_program(const Program& p, usize b) {
  return p.blocks[b].exit.kind == Exit::End &&
         std::ranges::all_of(p.blocks[b].insts, [](const Inst& i) { return std::holds_alternative<gf::Sopp>(i.fields); });
}

Inst make_inst(Instruction machine, Fields fields, Effects e) {
  auto [reads, writes] = std::move(e);
  // Lanes disabled in EXEC keep the old value.
  for (const Reg w : writes)
    if (w.is_v() && !contains_v(reads, w)) reads.push_back(w);
  Inst inst{std::move(machine), std::move(fields), {}, {}};
  for (const Reg r : reads) inst.reads.emplace_back(r, kNone);
  for (const Reg w : writes) inst.writes.emplace_back(w, kNone);
  return inst;
}

}  // namespace

std::vector<usize> Exit::successors() const {
  switch (kind) {
    case Jump: return {taken};
    case Branch: return {taken, not_taken};
    default: return {};
  }
}

std::optional<Value> Inst::read(Reg r) const noexcept {
  for (const auto& [reg, v] : reads)
    if (reg == r) return v;
  return std::nullopt;
}
std::optional<Value> Inst::write(Reg r) const noexcept {
  for (const auto& [reg, v] : writes)
    if (reg == r) return v;
  return std::nullopt;
}

std::vector<usize> reverse_postorder(std::span<const Block> blocks) {
  std::vector<bool> seen(blocks.size(), false);
  std::vector<usize> post;
  post.reserve(blocks.size());
  std::vector<std::pair<usize, usize>> stack{{0, 0}};
  seen[0] = true;
  while (!stack.empty()) {
    auto& top = stack.back();
    const auto [b, i] = top;
    top.second += 1;
    const auto succ = blocks[b].exit.successors();
    if (i < succ.size()) {
      if (!seen[succ[i]]) {
        seen[succ[i]] = true;
        stack.emplace_back(succ[i], 0);
      }
    } else {
      post.push_back(b);
      stack.pop_back();
    }
  }
  std::ranges::reverse(post);
  return post;
}

std::optional<std::pair<usize, usize>> irreducible_edge(std::span<const Block> blocks, std::span<const usize> order,
                                                        std::span<const usize> index) {
  if (order.empty()) return std::nullopt;
  const usize entry = order[0];
  const auto idom = idoms(blocks, order, index);
  for (const usize b : order) {
    for (const usize s : blocks[b].exit.successors()) {
      if (index[s] > index[b]) continue;
      usize d = b;
      while (d != s && d != entry) d = idom[d];
      if (d != s) return std::pair{b, s};
    }
  }
  return std::nullopt;
}

std::vector<usize> idoms(std::span<const Block> blocks, std::span<const usize> order, std::span<const usize> index) {
  std::vector<usize> idom(blocks.size(), kNever);
  if (order.empty()) return idom;
  idom[order[0]] = order[0];
  const auto intersect = [&](usize a, usize b) {
    while (a != b) {
      while (index[a] > index[b]) a = idom[a];
      while (index[b] > index[a]) b = idom[b];
    }
    return a;
  };
  for (bool changed = true; changed;) {
    changed = false;
    for (usize k = 1; k < order.size(); ++k) {
      const usize b = order[k];
      usize nw = kNever;
      for (const usize q : blocks[b].preds) {
        if (idom[q] == kNever) continue;
        nw = nw == kNever ? q : intersect(q, nw);
      }
      if (idom[b] != nw) {
        idom[b] = nw;
        changed = true;
      }
    }
  }
  return idom;
}

std::expected<Program, ShaderError> build(std::span<const u8> code, bool wave64, u16 vgprs, bool pair_reused) {
  auto decoded = gfx10::decode(code);
  if (!decoded) return isa(decoded.error().offset, decoded.error().reason);
  std::vector<Instruction> list = std::move(*decoded);
  const u8 lanes = wave64 ? 2 : 1;
  std::vector<gfx10::Flow> flows;
  flows.reserve(list.size());
  std::vector<usize> leaders{0};
  const std::function<const Instruction*(usize)> before = [&](usize at) -> const Instruction* {
    const auto it = std::ranges::partition_point(list, [&](const Instruction& i) { return i.offset < at; });
    return it == list.begin() ? nullptr : &*std::prev(it);
  };
  for (usize i = 0; i < list.size(); ++i) {
    const auto flow = gfx10::control(list[i], code.size(), before);
    if (!flow) return isa(flow.error().offset, flow.error().reason);
    if (flow->kind == gfx10::Flow::Jump || flow->kind == gfx10::Flow::Branch) leaders.push_back(flow->target);
    if (flow->kind != gfx10::Flow::Next && i + 1 < list.size()) leaders.push_back(list[i + 1].offset);
    flows.push_back(*flow);
  }
  std::ranges::sort(leaders);
  leaders.erase(std::unique(leaders.begin(), leaders.end()), leaders.end());
  const auto parked_moves = unspill(list, leaders, flows, wave64, lanes, vgprs, pair_reused);
  const auto block_at = [&](usize offset) -> std::expected<usize, ShaderError> {
    const auto it = std::ranges::lower_bound(leaders, offset);
    if (it == leaders.end() || *it != offset) return isa(offset, "jump into a block");
    return static_cast<usize>(it - leaders.begin());
  };
  std::vector<Block> blocks;
  for (const usize offset : leaders) blocks.push_back(Block{offset, {}, {}, {}, Exit::end()});
  for (usize n = 0; n < list.size(); ++n) {
    Instruction& machine = list[n];
    const gfx10::Flow flow = flows[n];
    const std::optional<usize> next = n + 1 < list.size() ? std::optional(list[n + 1].offset) : std::nullopt;
    const usize b = static_cast<usize>(std::ranges::upper_bound(leaders, machine.offset) - leaders.begin()) - 1;
    const auto nm = machine.name();
    if (!nm) return unsupported(machine.offset, "unknown opcode");
    const std::string_view name = *nm;
    Fields fields = gfx10::decode_fields(machine, wave64);
    // A move to or from a scalar parked in a VGPR lane: its codes may be ones the machine word cannot hold.
    const auto k = std::ranges::lower_bound(parked_moves, n, {}, &Move::index);
    if (k != parked_moves.end() && k->index == n) {
      if (auto* sop = std::get_if<gf::Sop>(&fields);
          sop && sop->dst && sop->dst->kind == Operand::Scalar && !sop->src.empty() &&
          sop->src[0].kind == Operand::Scalar) {
        sop->dst->code = k->dst;
        sop->src[0].code = k->src;
      }
    }
    const auto fallthrough = [&]() -> std::expected<usize, ShaderError> {
      if (!next) return isa(machine.offset, "falls off the code");
      return block_at(*next);
    };
    const bool ends = flow.kind != gfx10::Flow::Next || !next || std::ranges::binary_search(leaders, *next);
    if (ends) {
      switch (flow.kind) {
        case gfx10::Flow::Next: {
          const auto f = fallthrough();
          if (!f) return std::unexpected(f.error());
          blocks[b].exit = Exit::jump(*f);
          break;
        }
        case gfx10::Flow::Jump: {
          const auto t = block_at(flow.target);
          if (!t) return std::unexpected(t.error());
          blocks[b].exit = Exit::jump(*t);
          break;
        }
        case gfx10::Flow::Branch: {
          const auto t = block_at(flow.target);
          if (!t) return std::unexpected(t.error());
          const auto f = fallthrough();
          if (!f) return std::unexpected(f.error());
          blocks[b].exit = Exit::branch(*t, *f);
          break;
        }
        case gfx10::Flow::Stop: blocks[b].exit = name == "s_setpc_b64" ? Exit::indirect() : Exit::end(); break;
      }
    }
    auto eff = effects(machine, fields, name, lanes, vgprs);
    if (!eff) return std::unexpected(eff.error());
    if (*eff) blocks[b].insts.push_back(make_inst(std::move(machine), std::move(fields), std::move(**eff)));
  }
  link(blocks);
  if (!blocks[0].preds.empty()) return unsupported(0, "a branch to the program entry");
  if (auto s = split_irreducible(blocks); !s) return std::unexpected(s.error());
  return rename(std::move(blocks), wave64, vgprs);
}

std::expected<Program, ShaderError> rebuilt(
    const Program& p, const std::function<std::optional<std::string_view>(std::vector<Block>&)>& edit) {
  auto blocks = p.blocks;
  for (auto& b : blocks) b.phis.clear();
  if (const auto what = edit(blocks)) return unsupported(0, *what);
  link(blocks);
  if (auto s = split_irreducible(blocks); !s) return std::unexpected(s.error());
  return rename(std::move(blocks), p.wave64, p.vgprs);
}

std::expected<std::optional<Inst>, ShaderError> inst_of(Instruction machine, bool wave64, u16 vgprs) {
  const u8 lanes = wave64 ? 2 : 1;
  const auto nm = machine.name();
  if (!nm) return unsupported(machine.offset, "unknown opcode");
  Fields fields = gfx10::decode_fields(machine, wave64);
  auto eff = effects(machine, fields, *nm, lanes, vgprs);
  if (!eff) return std::unexpected(eff.error());
  if (!*eff) return std::optional<Inst>{};
  return std::optional<Inst>(make_inst(std::move(machine), std::move(fields), std::move(**eff)));
}

std::vector<Reg> operand_reads(const Program& p, const Inst& inst) {
  const u8 lanes = p.wave64 ? 2 : 1;
  if (const auto s = emit::sites::Synthetic::of(inst.machine)) return s->operand_reads(lanes);
  auto eff = effects(inst.machine, inst.fields, inst.name(), lanes, p.vgprs);
  if (!eff || !*eff) return {};
  return std::move((*eff)->first);
}

std::expected<Program, ShaderError> thread_edges(const Program& p,
                                                 std::span<const std::tuple<usize, usize, usize>> edges) {
  auto blocks = p.blocks;
  for (auto& b : blocks) b.phis.clear();
  for (const auto& [pred, join, dest] : edges) {
    Block copy = blocks[join];
    copy.exit = Exit::jump(dest);
    const usize target = blocks.size();
    Exit& e = blocks[pred].exit;
    if (e.kind == Exit::Jump) {
      e.taken = target;
    } else if (e.kind == Exit::Branch) {
      if (e.taken == join) e.taken = target;
      if (e.not_taken == join) e.not_taken = target;
    } else {
      return unsupported(0, "threading an edge from a block with no successor");
    }
    blocks.push_back(std::move(copy));
  }
  link(blocks);
  if (auto s = split_irreducible(blocks); !s) return std::unexpected(s.error());
  return rename(std::move(blocks), p.wave64, p.vgprs);
}

std::optional<Program> without_early_outs(const Program& p) {
  std::vector<usize> which;
  for (usize b = 0; b < p.blocks.size(); ++b) {
    const auto& block = p.blocks[b];
    if (block.exit.kind == Exit::Branch && ends_program(p, block.exit.taken) && !block.insts.empty() &&
        block.insts.back().name() == "s_cbranch_execz")
      which.push_back(b);
  }
  return strip(p, std::move(which));
}

std::optional<Program> without_skips(const Program& p, bool deep) {
  const usize n = p.blocks.size();
  struct Hash {
    usize operator()(Value v) const noexcept { return std::hash<u32>{}(v.id); }
  };
  // Scalars moved from register to register are the value they copy.
  std::unordered_map<Value, Value, Hash> copy;
  // Values something reads, directly or through joins.
  std::unordered_set<Value, Hash> live;
  const auto idle = [&](const Inst& inst) {
    const auto name = inst.name();
    return std::holds_alternative<gf::Sop>(inst.fields) &&
           !(name.starts_with("s_setpc") || name.starts_with("s_swappc") || name.starts_with("s_call") ||
             name.starts_with("s_rfe") || name.starts_with("s_movrel") || name.starts_with("s_subvector")) &&
           std::ranges::all_of(inst.writes, [&](const auto& w) { return !live.contains(w.second); });
  };
  for (const auto& block : p.blocks)
    for (const auto& inst : block.insts) {
      const auto name = inst.name();
      if ((name == "s_mov_b32" || name == "s_mov_b64") && inst.reads.size() == inst.writes.size() &&
          std::ranges::all_of(inst.reads, [](const auto& r) { return r.first.is_s(); }) &&
          std::ranges::all_of(inst.writes, [](const auto& r) { return r.first.is_s(); }))
        for (usize i = 0; i < inst.writes.size(); ++i) copy[inst.writes[i].second] = inst.reads[i].second;
    }
  for (bool changed = true; changed;) {
    changed = false;
    for (const auto& block : p.blocks) {
      for (const auto& inst : block.insts)
        if (!idle(inst))
          for (const auto& r : inst.reads) changed |= live.insert(r.second).second;
      for (const auto& phi : block.phis)
        if (live.contains(phi.value))
          for (const Value a : phi.args) changed |= live.insert(a).second;
    }
  }
  const auto root = [&](Value v) {
    while (deep) {
      const auto it = copy.find(v);
      if (it == copy.end()) break;
      v = it->second;
    }
    return v;
  };
  // Whether the region a skip of `b` to `target` leaves out holds a loop
  // that does not end when EXEC is empty (the title's water tiles: without
  // the skip the wave would spin there until the watchdog ends it).
  const auto stalls = [&](usize b, usize target, usize first, const std::vector<bool>& inside) {
    // Values known to be an empty lane mask, and SCC values known.
    struct Facts {
      std::set<Value> empty;
      std::map<Value, bool> scc;
      auto operator<=>(const Facts&) const = default;
    };
    struct State {
      usize block;
      usize from;
      Facts facts;
      auto operator<=>(const State&) const = default;
    };
    const auto exec = [](const std::pair<Reg, Value>& r) {
      return r.first.is_s() && (r.first.n() == kExec || r.first.n() == kExec + 1);
    };
    const auto empty_mask = [](const Inst& inst, const Facts& facts, u8 low) {
      bool any = false;
      for (const auto& r : inst.reads) {
        if (!(r.first.is_s() && (r.first.n() == low || r.first.n() == low + 1))) continue;
        any = true;
        if (!facts.empty.contains(r.second)) return false;
      }
      return any;
    };
    if (p.blocks[b].insts.empty()) return false;
    const Inst& branch = p.blocks[b].insts.back();
    Facts facts0;
    for (const auto& r : branch.reads)
      if (exec(r)) facts0.empty.insert(r.second);
    if (facts0.empty.empty()) return false;
    const auto set = [](Facts& facts, Value v, bool empty, std::optional<bool> scc) {
      if (empty) facts.empty.insert(v);
      else facts.empty.erase(v);
      if (scc) facts.scc[v] = *scc;
      else facts.scc.erase(v);
    };
    // One block for a wave with no lane: whether its exit is decided, and
    // the states that follow inside the region.
    const auto step = [&](State st) -> std::pair<bool, std::vector<State>> {
      const usize x = st.block;
      Facts facts = std::move(st.facts);
      const Block& block = p.blocks[x];
      const auto at_it = std::ranges::find(block.preds, st.from);
      const std::optional<usize> at =
          at_it == block.preds.end() ? std::nullopt : std::optional<usize>(static_cast<usize>(at_it - block.preds.begin()));
      struct Merged {
        Value v;
        bool empty;
        std::optional<bool> scc;
      };
      std::vector<Merged> merged;
      merged.reserve(block.phis.size());
      for (const auto& phi : block.phis) {
        if (at && *at < phi.args.size()) {
          const Value a = phi.args[*at];
          const auto it = facts.scc.find(a);
          merged.push_back({phi.value, facts.empty.contains(a),
                            it == facts.scc.end() ? std::nullopt : std::optional<bool>(it->second)});
        } else {
          merged.push_back({phi.value, false, std::nullopt});
        }
      }
      for (const auto& m : merged) set(facts, m.v, m.empty, m.scc);
      for (const auto& inst : block.insts) {
        const auto name = inst.name();
        const bool none = empty_mask(inst, facts, kExec);
        std::vector<bool> empty(inst.writes.size(), false);
        std::optional<bool> scc;
        if ((name == "s_mov_b32" || name == "s_mov_b64") && inst.reads.size() == inst.writes.size() &&
            std::ranges::all_of(inst.reads, [](const auto& r) { return r.first.is_s(); }) &&
            std::ranges::all_of(inst.writes, [](const auto& r) { return r.first.is_s(); })) {
          for (usize i = 0; i < empty.size(); ++i) empty[i] = facts.empty.contains(inst.reads[i].second);
        } else if (none && name.find("saveexec") != std::string_view::npos) {
          const bool narrows = name.starts_with("s_and_saveexec") || name.starts_with("s_andn1_saveexec");
          for (usize i = 0; i < empty.size(); ++i) {
            const auto& w = inst.writes[i];
            empty[i] = w.first.is_s() ? (exec(w) ? narrows : true) : false;
          }
          if (narrows) scc = false;
        } else if (none && name.starts_with("v_cmp")) {
          empty.assign(empty.size(), true);
        }
        for (usize i = 0; i < empty.size(); ++i) {
          const auto& w = inst.writes[i];
          set(facts, w.second, empty[i], w.first.is_scc() ? scc : std::nullopt);
        }
      }
      std::vector<State> next;
      const auto on = [&](usize t, Facts f) {
        if (t != target && inside[t]) next.push_back(State{t, x, std::move(f)});
      };
      switch (block.exit.kind) {
        case Exit::Jump:
          on(block.exit.taken, std::move(facts));
          return {true, std::move(next)};
        case Exit::Branch: {
          const usize taken = block.exit.taken;
          const usize not_taken = block.exit.not_taken;
          std::optional<usize> decided;
          if (!block.insts.empty()) {
            const Inst& last = block.insts.back();
            const auto name = last.name();
            if (name == "s_cbranch_execz") {
              if (empty_mask(last, facts, kExec)) decided = taken;
            } else if (name == "s_cbranch_execnz") {
              if (empty_mask(last, facts, kExec)) decided = not_taken;
            } else if (name == "s_cbranch_vccz") {
              if (empty_mask(last, facts, kVcc)) decided = taken;
            } else if (name == "s_cbranch_vccnz") {
              if (empty_mask(last, facts, kVcc)) decided = not_taken;
            } else if (name == "s_cbranch_scc0" || name == "s_cbranch_scc1") {
              if (const auto v = last.read(Reg::scc())) {
                if (const auto it = facts.scc.find(*v); it != facts.scc.end())
                  decided = it->second == (name == "s_cbranch_scc1") ? taken : not_taken;
              }
            }
          }
          if (decided) {
            on(*decided, std::move(facts));
            return {true, std::move(next)};
          }
          on(taken, facts);
          on(not_taken, std::move(facts));
          return {false, std::move(next)};
        }
        default:
          return {false, {}};
      }
    };
    // A cycle every branch of which is decided for a wave with no lane.
    const auto decided_cycle = [&](const State& from) {
      std::set<State> seen;
      std::vector<State> work{from};
      u32 budget = 20'000;
      while (!work.empty()) {
        State start = std::move(work.back());
        work.pop_back();
        if (!seen.insert(start).second) continue;
        std::vector<State> chain{start};
        State at = std::move(start);
        for (;;) {
          budget -= 1;
          if (budget == 0) return false;
          auto [decided, next] = step(std::move(at));
          if (!decided) {
            for (auto& s : next) work.push_back(std::move(s));
            break;
          }
          if (next.empty()) break;
          State nx = std::move(next.front());
          if (contains_v(chain, nx)) return true;
          if (!seen.insert(nx).second) break;
          chain.push_back(nx);
          at = std::move(nx);
        }
      }
      return false;
    };
    // Any cycle at all (or more states than the budget follows).
    const auto any_cycle = [&](const State& from) {
      std::set<State> visiting, finished;
      std::vector<std::pair<bool, State>> work;
      work.emplace_back(false, from);
      u32 budget = 20'000;
      while (!work.empty()) {
        auto [leaving, state] = std::move(work.back());
        work.pop_back();
        if (leaving) {
          visiting.erase(state);
          finished.insert(std::move(state));
          continue;
        }
        if (finished.contains(state)) continue;
        if (budget == 0 || !visiting.insert(state).second) return true;
        budget -= 1;
        auto [decided, next] = step(state);
        (void)decided;
        work.emplace_back(true, std::move(state));
        for (auto& s : next) work.emplace_back(false, std::move(s));
      }
      return false;
    };
    bool reads_lanes = false;
    for (usize x = 0; x < n && !reads_lanes; ++x) {
      if (!inside[x]) continue;
      reads_lanes = std::ranges::any_of(p.blocks[x].insts, [](const Inst& i) {
        return i.name().starts_with("v_readfirstlane") || i.name().starts_with("v_readlane");
      });
    }
    const State start{first, b, std::move(facts0)};
    // A loop that provably never ends for a wave with no lane is always
    // guarded. The second test (a region that reads lanes and has any loop
    // at all) is a cautious one that also holds for loops bounded by scalar
    // counters, which end on any wave; it is left out under stall_guard_off.
    return decided_cycle(start) || (!stall_guard_off() && reads_lanes && any_cycle(start));
  };
  // Whether a skip of `b` to `target` is pure.
  const auto skipped = [&](usize b, usize target, usize first) {
    std::vector<bool> inside(n, false);
    std::vector<usize> stack{first};
    while (!stack.empty()) {
      const usize x = stack.back();
      stack.pop_back();
      if (x == target || inside[x]) continue;
      if (x == b) return false;  // a loop back to the branch
      inside[x] = true;
      const Exit& e = p.blocks[x].exit;
      if (e.kind == Exit::End || e.kind == Exit::Indirect) return false;
      for (const usize s : e.successors()) stack.push_back(s);
    }
    // entered only through the branch
    for (usize x = 0; x < n; ++x)
      if (inside[x] && std::ranges::any_of(p.blocks[x].preds, [&](usize q) { return q != b && !inside[q]; }))
        return false;
    // the join sees no scalar the region changed
    const Block& join = p.blocks[target];
    for (const auto& phi : join.phis) {
      const bool scalar = phi.reg.is_scc() || (phi.reg.is_s() && phi.reg.n() != 126 && phi.reg.n() != 127);
      if (!scalar || (deep && !live.contains(phi.value))) continue;
      std::vector<Value> before;
      for (usize i = 0; i < join.preds.size(); ++i)
        if (join.preds[i] == b) before.push_back(root(phi.args[i]));
      for (usize i = 0; i < join.preds.size(); ++i)
        if (inside[join.preds[i]] && !contains_v(before, root(phi.args[i]))) return false;
    }
    if (!deep && std::ranges::any_of(join.preds, [&](usize q) { return q != b && !inside[q]; })) return false;
    if (stalls(b, target, first, inside)) return false;
    return true;
  };
  std::vector<usize> which;
  for (usize b = 0; b < n; ++b) {
    const Exit& e = p.blocks[b].exit;
    if (e.kind != Exit::Branch) continue;
    if (!p.blocks[b].insts.empty() && p.blocks[b].insts.back().name() == "s_cbranch_execz" &&
        (ends_program(p, e.taken) || skipped(b, e.taken, e.not_taken)))
      which.push_back(b);
  }
  return strip(p, std::move(which));
}

std::vector<std::optional<Way>> ways(const Program& p) {
  const usize n = p.blocks.size();
  const auto all = loops(p.blocks);
  const auto order = reverse_postorder(p.blocks);
  std::vector<usize> index(n, kNever);
  for (usize i = 0; i < order.size(); ++i) index[order[i]] = i;
  const auto size = [](const std::pair<usize, std::vector<bool>>& l) {
    return static_cast<usize>(std::ranges::count(l.second, true));
  };
  // per block: its innermost loop (the first of the smallest)
  std::vector<std::optional<usize>> inner(n);
  for (usize b = 0; b < n; ++b)
    for (usize l = 0; l < all.size(); ++l)
      if (all[l].second[b] && (!inner[b] || size(all[l]) < size(all[*inner[b]]))) inner[b] = l;
  std::vector<std::optional<Way>> out(n);
  for (usize l = 0; l < all.size(); ++l) {
    const auto& [header, body] = all[l];
    std::vector<usize> far(n, kNever);
    const auto step = [&](usize from, usize to) -> usize {
      if (!body[to]) return 0;
      if (index[to] <= index[from]) return kNever;
      return far[to];
    };
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
      const usize b = *it;
      if (!body[b]) continue;
      const auto succ = p.blocks[b].exit.successors();
      if (succ.empty()) {
        far[b] = kNever;
        continue;
      }
      usize nearest = kNever;
      for (const usize t : succ) nearest = std::min(nearest, step(b, t));
      far[b] = nearest == kNever ? kNever : nearest + 1;
    }
    for (usize b = 0; b < n; ++b) {
      if (inner[b] != l) continue;
      const Exit& e = p.blocks[b].exit;
      if (e.kind != Exit::Branch) continue;
      const usize taken = e.taken, not_taken = e.not_taken;
      const usize t = step(b, taken), f = step(b, not_taken);
      const auto way = [&](usize to, bool against) { return std::optional<Way>(Way{to, header, against}); };
      std::string_view last;
      if (!p.blocks[b].insts.empty()) last = p.blocks[b].insts.back().name();
      std::optional<std::tuple<usize, usize, usize, usize>> masked;
      if (last == "s_cbranch_execz" || last == "s_cbranch_vccz") masked = std::tuple{taken, t, not_taken, f};
      else if (last == "s_cbranch_execnz" || last == "s_cbranch_vccnz") masked = std::tuple{not_taken, f, taken, t};
      if (masked) {
        const auto [own, d, other, d2] = *masked;
        if (d != kNever) out[b] = way(own, false);
        else if (d2 != kNever) out[b] = way(other, true);
        else out[b] = std::nullopt;
      } else if (t < f) {
        out[b] = way(taken, false);
      } else if (t > f) {
        out[b] = way(not_taken, false);
      } else {
        out[b] = std::nullopt;
      }
    }
  }
  return out;
}

std::vector<Left> left(const Program& p) {
  const usize n = p.blocks.size();
  std::vector<Left> out;
  for (usize b = 0; b < n; ++b) {
    const Block& block = p.blocks[b];
    if (block.exit.kind != Exit::Jump || block.insts.empty()) continue;
    const Inst& last = block.insts.back();
    if (last.name() != "s_cbranch_execz") continue;
    const i64 next = static_cast<i64>(last.machine.offset) + 4 * static_cast<i64>(last.machine.words.size());
    const i64 target = next + 4 * static_cast<i64>(static_cast<i16>(static_cast<u16>(last.machine.words[0])));
    const auto at_target = [&](usize x) { return static_cast<i64>(p.blocks[x].offset) == target; };
    std::vector<bool> region(n, false);
    std::vector<usize> stack{block.exit.taken};
    while (!stack.empty()) {
      const usize x = stack.back();
      stack.pop_back();
      if (at_target(x) || region[x]) continue;
      region[x] = true;
      for (const usize s : p.blocks[x].exit.successors()) stack.push_back(s);
    }
    Left l{b, std::move(region), false, std::nullopt};
    for (usize x = 0; x < n; ++x) {
      if (!at_target(x)) continue;
      if (p.blocks[x].exit.kind == Exit::End) l.ends = true;
      if (!l.to) l.to = x;
    }
    out.push_back(std::move(l));
  }
  return out;
}

}  // namespace larp::shader::ir
