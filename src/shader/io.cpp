// Port of larp-shader io.rs: see larp/shader/io.h.
#include "larp/shader/io.h"

#include <algorithm>
#include <map>
#include <span>
#include <string_view>
#include <variant>

#include "larp/shader/gfx10_fields.h"
#include "larp/shader/rule_trace.h"

namespace larp::shader::io {
namespace {

using gfx10::Operand;
using ir::Inst;
using ir::Program;
using ir::Reg;
using ir::Value;

using Why = std::string_view;

// The pixel input VGPRs in hardware order: one entry per
// `SPI_PS_INPUT_ADDR` bit.
struct PsVgpr {
  u8 count;
  std::optional<Barycentric> kind;
};
const std::array<PsVgpr, 16> kPsVgprs = {{
    {2, Barycentric::PerspectiveSample},
    {2, Barycentric::PerspectiveCenter},
    {2, Barycentric::PerspectiveCentroid},
    {3, Barycentric::PerspectivePullModel},
    {2, Barycentric::LinearSample},
    {2, Barycentric::LinearCenter},
    {2, Barycentric::LinearCentroid},
    {1, std::nullopt},  // line stipple
    {1, std::nullopt},  // position x
    {1, std::nullopt},  // y
    {1, std::nullopt},  // z
    {1, std::nullopt},  // w
    {1, std::nullopt},  // front face
    {1, std::nullopt},  // ancillary
    {1, std::nullopt},  // sample coverage
    {1, std::nullopt},  // fixed-point position
}};

Input ps_system(usize bit) {
  switch (bit) {
    case 7:
      return Input::of(Input::LineStipple);
    case 8:
    case 9:
    case 10:
    case 11:
      return Input::position(static_cast<u8>(static_cast<u8>(bit) - 8));
    case 12:
      return Input::of(Input::FrontFace);
    case 13:
      return Input::of(Input::Ancillary);
    case 14:
      return Input::of(Input::SampleCoverage);
    default:
      return Input::of(Input::FixedPosition);
  }
}

// The pixel input VGPRs that `addr` enables, with their meaning.
std::vector<std::pair<u8, Input>> ps_vgprs(u32 addr) {
  std::vector<std::pair<u8, Input>> out;
  u8 next = 0;
  for (usize bit = 0; bit < kPsVgprs.size(); ++bit) {
    const PsVgpr& e = kPsVgprs[bit];
    if ((addr >> bit & 1) == 0) continue;
    for (u8 index = 0; index < e.count; ++index) {
      const Input input = e.kind ? Input::bary(*e.kind, index) : ps_system(bit);
      out.emplace_back(static_cast<u8>(next + index), input);
    }
    next = static_cast<u8>(next + e.count);
  }
  return out;
}

// An interpolation before its attribute is known: `barycentric` none
// when i or j is computed.
struct Pair {
  std::optional<Barycentric> barycentric;
  std::vector<Site> first;

  [[nodiscard]] Interp with(Attribute attribute) && {
    if (barycentric) return Interp::interpolated(attribute, *barycentric, std::move(first));
    return Interp::weighted(attribute);
  }
};

// Records interpolation `pair` at `site`, and its first halves too when
// they evaluate on their own (computed barycentrics).
void push_pair(Io& io, Site site, Pair pair, Attribute attribute) {
  if (!pair.barycentric) {
    for (const Site f : pair.first) {
      const bool have = std::ranges::any_of(io.interps, [&](const auto& s) { return s.first == f; });
      if (!have) io.interps.emplace_back(f, Interp::weighted(attribute));
    }
  }
  io.interps.emplace_back(site, std::move(pair).with(attribute));
}

template <class T>
bool contains(const std::vector<T>& v, const T& x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}

// Finds the first halves of interpolations.
struct Halves {
  const Program& p;
  const std::map<Value, Site>& defs;
  const std::map<Value, std::pair<usize, usize>>& phis;

  // The interpolation whose second half reads the first half's result
  // `acc`, the barycentric `j`, and attribute `attr`: every first half
  // must read the same attribute channel. With j and every first half's
  // i loaded as one kind's, the pair interpolates with that kind;
  // otherwise each half evaluates on its own (Interp::Weighted).
  template <class F>
  [[nodiscard]] std::expected<Pair, Why> pair(const Operand& attr, std::optional<Value> acc, std::optional<Value> j,
                                              const F& barycentric) const {
    std::vector<Site> first;
    if (!acc) return std::unexpected(Why{"an interpolation without its first half"});
    std::vector<Value> seen;
    if (auto r = sites(*acc, seen, first); !r) return std::unexpected(r.error());
    std::optional<Barycentric> kind;
    if (const std::optional<std::pair<Barycentric, u8>> bj = barycentric(j); bj && bj->second == 1) kind = bj->first;
    for (const auto& [b, i] : first) {
      const Inst& inst = p.blocks[b].insts[i];
      Operand a;
      std::optional<Value> iv;
      const auto* vi = std::get_if<gfx10::fields::Vintrp>(&inst.fields);
      const auto* va = std::get_if<gfx10::Valu>(&inst.fields);
      if (vi != nullptr && vi->src.kind == Operand::Vector && inst.name() == "v_interp_p1_f32") {
        a = vi->attr;
        iv = inst.read(Reg::v(vi->src.code));
      } else if (va != nullptr && inst.name() == "v_interp_p1ll_f16") {
        if (va->src.size() > 1 && va->src[1].kind == Operand::Vector) {
          a = va->src[0];
          iv = inst.read(Reg::v(va->src[1].code));
        } else {
          return std::unexpected(Why{"an interpolation without its first half"});
        }
      } else {
        return std::unexpected(Why{"an interpolation without its first half"});
      }
      if (a != attr) return std::unexpected(Why{"interpolation halves of different attributes"});
      if (kind && barycentric(iv) != std::optional{std::pair{*kind, u8{0}}}) kind = std::nullopt;
    }
    return Pair{kind, std::move(first)};
  }

  // The instructions `v` comes from, through phis (`seen`: phis on the
  // way; a loop back to one adds nothing).
  [[nodiscard]] std::expected<void, Why> sites(Value v, std::vector<Value>& seen, std::vector<Site>& out) const {
    if (const auto d = defs.find(v); d != defs.end()) {
      if (!contains(out, d->second)) out.push_back(d->second);
      return {};
    }
    const auto f = phis.find(v);
    if (f == phis.end()) return std::unexpected(Why{"an interpolation without its first half"});
    const auto [b, i] = f->second;
    if (!contains(seen, v)) {
      seen.push_back(v);
      for (const Value a : p.blocks[b].phis[i].args) {
        if (auto r = sites(a, seen, out); !r) return r;
      }
    }
    return {};
  }
};

}  // namespace

std::expected<Io, ShaderError> raise(const Program& p, const NativeProgram& native) {
  trace::record_rule(trace::RuleId::P5_ResourceIo);
  // (not ported: the profiler zone)
  const auto unsupported = [](usize offset, Why what) { return std::unexpected(ShaderError::unsupported(offset, what)); };
  std::vector<std::pair<Reg, Input>> loaded;
  std::span<const PsInput> ps_inputs;
  std::span<const VsOutput> params;
  if (const auto* ps = std::get_if<PsIo>(&native.io); ps != nullptr && native.stage == HwStage::Ps) {
    // A pixel shader exports no parameters; `[]` never reaches `Unread`.
    for (const auto& [r, i] : ps_vgprs(ps->input_addr)) loaded.emplace_back(Reg::v(r), i);
    ps_inputs = ps->inputs;
  } else if (const auto* vs = std::get_if<VsIo>(&native.io); vs != nullptr && native.stage == HwStage::Vs) {
    loaded = {
        {Reg::v(0), Input::of(Input::VertexId)},
        {Reg::v(2), Input::of(Input::PrimitiveId)},
        {Reg::v(3), Input::of(Input::InstanceId)},
    };
    for (const VsInput& i : vs->inputs) {
      for (u8 channel = 0; channel < 4; ++channel) {
        if ((i.mask >> channel & 1) == 0) continue;
        // (u8 addition wraps as the Rust's release build)
        loaded.emplace_back(Reg::v(static_cast<u8>(i.vgpr + channel)), Input::attribute(i.row, channel));
      }
    }
    params = vs->outputs;
  } else if (const auto* cs = std::get_if<ComputeIo>(&native.io); cs != nullptr && native.stage == HwStage::Cs) {
    // Compute: thread ids in v0-v2, group ids and the group info in the
    // SGPRs after the user data.
    const auto [ids, info] = cs->system_sgprs();
    for (u8 c = 0; c < cs->thread_id_vgprs(); ++c) loaded.emplace_back(Reg::v(c), Input::thread_id_in_group(c));
    for (usize c = 0; c < ids.size(); ++c) {
      if (ids[c]) loaded.emplace_back(Reg::s(*ids[c]), Input::group_id(static_cast<u8>(c)));
    }
    if (info) loaded.emplace_back(Reg::s(*info), Input::of(Input::GroupInfo));
  } else if (const auto* ms = std::get_if<MeshIo>(&native.io); ms != nullptr && native.stage == HwStage::Ms) {
    // The group input, and the phis that may carry it past a join.
    std::vector<Value> group;
    for (const auto& i : p.inputs) {
      if (i.first == Reg::v(5)) group.push_back(i.second);
    }
    // No lane is active over the EXEC-zero edge of s_cbranch_execz or
    // _execnz, the same case as a partial-EXEC write below.
    const auto no_lanes = [&](usize q, usize b) {
      const ir::Block& k = p.blocks[q];
      if (k.insts.empty() || k.exit.kind != ir::Exit::Branch) return false;
      const std::string_view name = k.insts.back().name();
      if (name == "s_cbranch_execz") return k.exit.taken == b && k.exit.not_taken != b;
      if (name == "s_cbranch_execnz") return k.exit.not_taken == b && k.exit.taken != b;
      return false;
    };
    for (;;) {
      std::optional<Value> found;
      for (usize b = 0; b < p.blocks.size() && !found; ++b) {
        for (const ir::Phi& f : p.blocks[b].phis) {
          bool carried = false;
          const usize n = std::min(f.args.size(), p.blocks[b].preds.size());
          for (usize k = 0; k < n && !carried; ++k) {
            carried = contains(group, f.args[k]) && !no_lanes(p.blocks[b].preds[k], b);
          }
          if (carried && !contains(group, f.value)) {
            found = f.value;
            break;
          }
        }
      }
      if (!found) break;
      group.push_back(*found);
    }
    // The group input holds the same value in every lane only as the
    // first lane reads it. A write to v5 reads its old value too, which
    // only lanes outside EXEC keep.
    // shortcut: writes that may keep the old v5 in active lanes
    // (v_fmac_f32's accumulator, a 16-bit half or d16 load,
    // v_writelane_b32, v_movreld_b32, DPP that skips lanes) and
    // partial-EXEC writes pass; check those too if a mesh program
    // writes v5 that way.
    for (const ir::Block& b : p.blocks) {
      for (const Inst& i : b.insts) {
        const std::optional<Value> r = i.read(Reg::v(5));
        if (!(r && contains(group, *r))) continue;
        if (i.name() == "v_readfirstlane_b32") continue;
        if (!i.write(Reg::v(5))) return unsupported(i.machine.offset, "the mesh group input read per lane");
        const std::vector<Reg> reads = ir::operand_reads(p, i);
        if (contains(reads, Reg::v(5))) return unsupported(i.machine.offset, "the mesh group input read per lane");
      }
    }
    loaded = {
        {Reg::v(5), Input::of(Input::MeshGroup)},
        {Reg::s(3), Input::of(Input::MergedWaveInfo)},
    };
    params = ms->outputs;
  } else {
    return unsupported(0, "I/O of this stage");
  }

  std::vector<std::pair<Value, Input>> inputs;
  for (const auto& [reg, v] : p.inputs) {
    const auto l = std::ranges::find_if(loaded, [&](const auto& e) { return e.first == reg; });
    if (l != loaded.end()) inputs.emplace_back(v, l->second);
  }
  const auto input_of = [&](Value v) -> std::optional<Input> {
    const auto i = std::ranges::find_if(inputs, [&](const auto& e) { return e.first == v; });
    if (i == inputs.end()) return std::nullopt;
    return i->second;
  };
  const auto attribute = [&](const Inst& inst, const Operand& attr) -> std::expected<Attribute, ShaderError> {
    if (attr.kind != Operand::Attr) return unsupported(inst.machine.offset, "an interpolation operand");
    const auto i = std::ranges::find_if(ps_inputs, [&](const PsInput& e) { return e.attr == attr.code; });
    if (i == ps_inputs.end()) {
      return unsupported(inst.machine.offset, "an interpolated attribute the stage data does not list");
    }
    return Attribute{i->usage, i->row, attr.dwords, attr.high};
  };
  // A VGPR value's barycentric kind and index, if it is one as loaded.
  const auto barycentric = [&](std::optional<Value> v) -> std::optional<std::pair<Barycentric, u8>> {
    if (!v) return std::nullopt;
    const std::optional<Input> i = input_of(*v);
    if (i && i->kind == Input::Barycentric) return std::pair{i->barycentric, i->index};
    return std::nullopt;
  };

  Io io;
  io.inputs = inputs;
  if (const auto* cs = std::get_if<ComputeIo>(&native.io)) io.initialized_sgprs = cs->initialized_sgprs();
  // (the Rust's hash maps are only looked up)
  std::map<Value, Site> defs;
  std::map<Value, std::pair<usize, usize>> phis;
  for (usize b = 0; b < p.blocks.size(); ++b) {
    const ir::Block& block = p.blocks[b];
    for (usize i = 0; i < block.insts.size(); ++i) {
      for (const auto& w : block.insts[i].writes) defs.insert_or_assign(w.second, Site{b, i});
    }
    for (usize i = 0; i < block.phis.size(); ++i) phis.insert_or_assign(block.phis[i].value, std::pair{b, i});
  }
  const Halves halves{p, defs, phis};
  for (usize b = 0; b < p.blocks.size(); ++b) {
    const ir::Block& block = p.blocks[b];
    for (usize i = 0; i < block.insts.size(); ++i) {
      const Inst& inst = block.insts[i];
      const Site site{b, i};
      const usize at = inst.machine.offset;
      const std::string_view name = inst.name();
      if (const auto* vi = std::get_if<gfx10::fields::Vintrp>(&inst.fields)) {
        const auto attr = attribute(inst, vi->attr);
        if (!attr) return std::unexpected(attr.error());
        if (name == "v_interp_mov_f32" && vi->src.kind == Operand::Const) {
          io.interps.emplace_back(site, Interp::of_vertex(*attr, vi->src.code));
        } else if (name == "v_interp_p1_f32") {
        } else if (name == "v_interp_p2_f32" && vi->src.kind == Operand::Vector) {
          if (vi->dst.kind != Operand::Vector) return unsupported(at, "an interpolation operand");
          // The first half's result is this one's old dst.
          auto interp =
              halves.pair(vi->attr, inst.read(Reg::v(vi->dst.code)), inst.read(Reg::v(vi->src.code)), barycentric);
          if (!interp) return unsupported(at, interp.error());
          push_pair(io, site, std::move(*interp), *attr);
        } else {
          return unsupported(at, "an interpolation form");
        }
      } else if (const auto* v = std::get_if<gfx10::Valu>(&inst.fields); v != nullptr && name.starts_with("v_interp_")) {
        if (name == "v_interp_p1ll_f16") {
        } else if (name == "v_interp_p2_f16") {
          const auto attr = attribute(inst, v->src[0]);
          if (!attr) return std::unexpected(attr.error());
          const auto read = [&](usize k) -> std::optional<Value> {
            if (k < v->src.size() && v->src[k].kind == Operand::Vector) return inst.read(Reg::v(v->src[k].code));
            return std::nullopt;
          };
          auto interp = halves.pair(v->src[0], read(2), read(1), barycentric);
          if (!interp) return unsupported(at, interp.error());
          push_pair(io, site, std::move(*interp), *attr);
        } else {
          return unsupported(at, "an interpolation form");
        }
      } else if (const auto* e = std::get_if<gfx10::fields::Exp>(&inst.fields)) {
        Target target;
        const u8 t = e->target;
        if (t <= 7) {
          target = Target::color(t);
        } else if (t == 8) {
          target = Target::of(Target::Depth);
        } else if (t == 9) {
          target = Target::of(Target::Null);
        } else if (t >= 12 && t <= 16) {
          target = Target::position(static_cast<u8>(t - 12));
        } else if (t == 20) {
          target = Target::of(Target::Primitive);
        } else if (t == 32 && params.empty()) {
          target = Target::of(Target::Unread);
        } else if (t >= 32 && t <= 63) {
          // Bit 7: a mesh program's per-primitive output.
          const auto o = std::ranges::find_if(params, [&](const VsOutput& x) { return (x.param & 0x7F) == t - 32; });
          if (o == params.end()) return unsupported(at, "a parameter export the stage data does not list");
          target = (o->param & 0x80) != 0 ? Target::primitive_param(o->usage, o->row) : Target::param(o->usage, o->row);
        } else {
          return unsupported(at, "an export target");
        }
        Export x;
        x.site = site;
        x.target = target;
        for (usize k = 0; k < 4; ++k) {
          const std::optional<Operand>& s = e->src[k];
          if (s && s->kind == Operand::Vector) x.values[k] = inst.read(Reg::v(s->code));
        }
        x.compressed = e->compr;
        x.done = e->done;
        io.exports.push_back(std::move(x));
      }
    }
  }
  return io;
}

}  // namespace larp::shader::io
