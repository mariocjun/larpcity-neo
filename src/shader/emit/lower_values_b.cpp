// The lowering's results and lanes (emit/lower.rs, `impl Lower`, `set` to
// `lds_float_pick`): register writes under guards, guarded code, thread ids,
// the mesh prologue, quad and lane reads, and LDS (`ds_*`).
#include <algorithm>  // (before lower_impl.h, whose Walked sorts)

#include "lower_impl.h"

#include <bit>
#include <string>

namespace larp::shader::emit::lower {

namespace {

using gfx10::Operand;

// `x.div_ceil(y)` (the Rust panics on a zero `y`).
[[nodiscard]] u32 div_ceil(u32 x, u32 y) {
  if (y == 0) panic("attempt to divide by zero");
  return x / y + (x % y != 0 ? 1 : 0);
}

// `s.trim_end_matches(suffix)`
[[nodiscard]] std::string_view trim_end_matches(std::string_view s, std::string_view suffix) {
  while (s.ends_with(suffix)) s.remove_suffix(suffix.size());
  return s;
}

// No (value inside, value outside) pairs for `end_guarded`.
constexpr std::span<const std::pair<V, V>> kNoValues{};

}  // namespace

// ---- results ----

void Lower::set(std::optional<ir::Value> v, Val val) {
  if (v) vals_.insert_or_assign(*v, val);
}

// Writes VGPR `reg` (or the SGPR of a lane read), under `guard`.
void Lower::write(const ir::Inst& inst, ir::Reg reg, V x, std::optional<V> guard) {
  if (const auto d = sdwa_dst(inst); d && reg.is_v()) x = place_bits(inst, reg, x, d->first, d->second);
  write_placed(inst, reg, x, guard);
}

// `write` of a dword already placed (SDWA applied).
void Lower::write_placed(const ir::Inst& inst, ir::Reg reg, V x, std::optional<V> guard) {
  const std::optional<ir::Value> new_ = inst.write(reg);
  if (!new_) return;
  // (the register's old value is the register's, not what the scalars made)
  const bool free = free_on_;
  free_on_ = false;
  if (free && reg.is_v()) free_.insert_or_assign(*new_, x);
  if (guard && reg.is_v()) {
    const V old = kept(inst, reg, false);
    x = s_.m.select(cur_, *guard, x, old);
  }
  free_on_ = free;
  vals_.insert_or_assign(*new_, Val::i32(x));
}

// What the lanes outside a guard keep in VGPR `reg`, as `inst` reads it: its value as
// an i32, or as an f32 (`float_`); zero where it has no DXIL form (the validator
// refuses reads of undef).
V Lower::kept(const ir::Inst& inst, ir::Reg reg, bool float_) {
  const std::optional<ir::Value> o = inst.read(reg);
  const bool read = o && read_phis_.contains(*o);
  std::optional<V> made;
  if (o) {
    const auto r = attempt([&] { return float_ ? float_of(*o) : i32_of(*o); });
    if (r) made = *r;
  }
  const V old = made ? *made : float_ ? s_.m.f32_const(0) : s_.m.i32_const(0);
  // What lanes outside the guard keep is zero where it has no DXIL form, so keeping
  // a join does not make it read: an edge that brings it no value gives those lanes
  // zero either way (`live_edges`).
  if (o && !read) read_phis_.erase(*o);
  return old;
}

// The SDWA destination selection: a byte or word, and what the other
// bits get (0 zeros, 1 the sign above the field, 2 the old bits).
std::optional<std::pair<u8, u8>> Lower::sdwa_dst(const ir::Inst& inst) {
  const auto* v = std::get_if<gfx10::Valu>(&inst.fields);
  if (v == nullptr || !v->sdwa) return std::nullopt;
  const gfx10::Sdwa& s = *v->sdwa;
  if (s.dst_sel < 6) return std::pair{s.dst_sel, s.dst_unused};
  return std::nullopt;
}

// The low byte or word of `x` placed at `sel` in VGPR `reg`.
V Lower::place_bits(const ir::Inst& inst, ir::Reg reg, V x, u8 sel, u8 unused) {
  const usize c = cur_;
  u32 width, at;
  if (sel < 4) {
    width = 8;
    at = 8 * u32{sel};
  } else {
    width = 16;
    at = 16 * u32{static_cast<u8>(sel - 4)};
  }
  const V left = s_.m.i32_const(32 - width);
  const V t = s_.m.bin(c, Bin::Shl, x, left);
  const V right = s_.m.i32_const(32 - width - at);
  if (unused == 1) {
    // Bits below the field shift in as zeros.
    return s_.m.bin(c, Bin::AShr, t, right);
  }
  const V field = s_.m.bin(c, Bin::LShr, t, right);
  if (unused != 2) return field;
  std::optional<V> read;
  if (const std::optional<ir::Value> o = inst.read(reg)) {
    const auto r = attempt([&] { return i32_of(*o); });
    if (r) read = *r;
  }
  V old = read ? *read : s_.m.i32_const(0);
  const V keep = s_.m.i32_const(~(static_cast<u32>((u64{1} << width) - 1) << (at & 31)));
  old = s_.m.bin(c, Bin::And, old, keep);
  return s_.m.bin(c, Bin::Or, old, field);
}

void Lower::write_f(const ir::Inst& inst, V f, std::optional<V> guard) {
  trace::record_rule(trace::RuleId::LowerValuFloat);
  const auto* v = std::get_if<gfx10::Valu>(&inst.fields);
  if (v == nullptr) panic("unreachable");
  if (v->omod != 0) {
    constexpr std::array<f32, 4> kFactors{1.0f, 2.0f, 4.0f, 0.5f};
    if (v->omod >= kFactors.size()) panic("index out of bounds");
    const f32 factor = kFactors[v->omod];
    const V c = s_.m.f32_const(std::bit_cast<u32>(factor));
    f = s_.m.bin(cur_, Bin::Mul, f, c);
  }
  if (v->clamp) f = unary(7, f);
  if (!v->dst || v->dst->kind != Operand::Vector) fail("a float result outside a VGPR");
  const ir::Reg reg = ir::Reg::v(v->dst->code);
  const std::optional<std::pair<u8, u8>> placed = sdwa_dst(inst);
  const std::optional<ir::Value> new_ = inst.write(reg);
  if (!guard && !placed && new_) {
    // The register's new value as a float too, which its float reads take as it is.
    const V x = as_int(f);
    write(inst, reg, x, std::nullopt);
    floats_.insert_or_assign(*new_, f);
  } else if (guard && !placed && new_) {
    // Under a guard, the pick between the result and the old value is made on
    // floats, and the next float read takes it without a cast back. The bits are
    // the same as those of a pick between i32s: a bitcast is one-to-one on 32
    // bits and a select moves bits without looking at them. Its i32 form goes
    // when nothing reads it (`opt::kDead`).
    // (the register's old value is the register's, not what the scalars made)
    const bool free = free_on_;
    free_on_ = false;
    if (free) {
      const V x = as_int(f);
      free_.insert_or_assign(*new_, x);
    }
    const V old = kept(inst, reg, true);
    const V picked = s_.m.select(cur_, *guard, f, old);
    const V x = as_int(picked);
    free_on_ = free;
    vals_.insert_or_assign(*new_, Val::i32(x));
    floats_.insert_or_assign(*new_, picked);
  } else {
    const V x = as_int(f);
    write(inst, reg, x, guard);
  }
}

void Lower::write_i(const ir::Inst& inst, V x, std::optional<V> guard) {
  const auto* v = std::get_if<gfx10::Valu>(&inst.fields);
  if (v == nullptr) panic("unreachable");
  if (v->clamp || v->omod != 0) fail("integer output modifiers");
  if (v->dst && v->dst->kind == Operand::Vector) {
    write(inst, ir::Reg::v(v->dst->code), x, guard);
  } else if (v->dst && v->dst->kind == Operand::Scalar) {
    write(inst, ir::Reg::s(v->dst->code), x, std::nullopt);
  } else {
    fail("a result without a register");
  }
}

// Starts code only the lanes where `guard` holds run (a store under a
// lane guard): returns where it started and the join block.
std::optional<std::pair<usize, usize>> Lower::begin_guarded(std::optional<V> guard) {
  if (!guard) return std::nullopt;
  const V g = *guard;
  const usize then = s_.m.new_block();
  const usize join = s_.m.new_block();
  s_.m.terminate(cur_, Term::cond_br(g, then, join));
  const usize head = cur_;
  cur_ = then;
  return std::pair{head, join};
}

// Ends guarded code; each (value inside, value outside) becomes a phi.
std::vector<V> Lower::end_guarded(std::optional<std::pair<usize, usize>> at,
                                  std::span<const std::pair<V, V>> values) {
  std::vector<V> out;
  out.reserve(values.size());
  if (!at) {
    for (const auto& v : values) out.push_back(v.first);
    return out;
  }
  const auto [head, join] = *at;
  const usize then = cur_;
  s_.m.terminate(then, Term::br(join));
  cur_ = join;
  for (const auto& [inside, outside] : values) {
    const bitcode::Ty ty = s_.m.type_of(inside);
    const V phi = s_.m.phi(join, ty);
    s_.m.set_phi(phi, {{inside, then}, {outside, head}});
    out.push_back(phi);
  }
  return out;
}

// Code that depends on the lane layout: wave operations, and in compute
// the console's wave size (lanes are thread ids in group order there).
// Pixel lanes match only within a quad.
void Lower::cross_lane(bool quad) {
  trace::record_rule(trace::RuleId::LowerWave);
  if (s_.mesh) {
    // shortcut: no wave size for mesh shaders in SM 6.6, so host
    // lanes cannot follow the console's; emulate through group-shared
    // memory if mesh programs turn out to need these.
    fail("a cross-lane operation in a mesh shader");
  }
  if (!s_.threads && !(quad && s_.pixel)) fail("a cross-lane operation outside compute");
  s_.flags |= flags::kWaveOps;
}

// Component `c` of the thread id in the group. With console lanes, the
// thread is relabelled so that its host lane is its console lane: the
// flat id is the wave's first lane's, rounded down to the wave size,
// plus the lane index. (A bijection while each host wave holds a
// wave-aligned run of flat ids, as the console's waves do.)
Val Lower::thread_id(u8 c) {
  if (!console_lanes_ && !s_.flat_group()) return compute_id("threadIdInGroup.i32", 95, c);
  const std::array<u32, 3> threads = must(s_.threads, "compute");
  const u32 x = threads[0];
  const u32 y = threads[1];
  const usize e = s_.entry;
  const bitcode::Ty i32t = s_.t.i32;
  // The component of the flat index `f`.
  const auto component = [&](V f) {
    const V xk = s_.m.i32_const(x);
    const V yk = s_.m.i32_const(y);
    const V xy = s_.m.i32_const(x * y);
    switch (c) {
      case 0:
        return Val::i32(s_.m.bin(e, Bin::URem, f, xk));
      case 1: {
        const V t = s_.m.bin(e, Bin::UDiv, f, xk);
        return Val::i32(s_.m.bin(e, Bin::URem, t, yk));
      }
      default:
        return Val::i32(s_.m.bin(e, Bin::UDiv, f, xy));
    }
  };
  if (!console_lanes_) {
    // The group is declared as one row (`Shader::host_threads`): the
    // thread's place in the console's group is its flat index's.
    const V f = s_.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, {});
    return component(f);
  }
  if (halves_) {
    const V f = console_thread();
    s_.flags |= flags::kWaveOps;
    return component(f);
  }
  const V flat = s_.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, {});
  const V first = s_.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, {flat});
  const u32 wave = must(s_.wave_size, "set with console lanes");
  const V mask = s_.m.i32_const(~(wave - 1));
  const V base = s_.m.bin(e, Bin::And, first, mask);
  const V lane = lane_index();
  const V f = s_.m.bin(e, Bin::Add, base, lane);
  s_.flags |= flags::kWaveOps;
  return component(f);
}

namespace {

// Prove the allocation and the actual export ranges together. A literal
// allocation alone does not prove that removing trailing slots is harmless.
// Require one straight-line request, with all positions and indices written
// exactly over the respective prefixes. No divergent barrier or LDS handoff.
std::optional<std::pair<u32, u32>> mesh_counts(const Parts& x, const Mesh& mesh, u32 threads) {
  if (x.p.blocks.size() != 1 || x.p.blocks[0].exit.kind != ir::Exit::End || !threads) return std::nullopt;
  const auto& insts = x.p.blocks[0].insts;
  std::map<ir::Value, u32> constants;
  // MergedWaveInfo is lowered as (group index / wave size) << 24.
  const u32 wave = x.native.wave64 ? 64 : 32;
  const u32 base_shift = x.native.wave64 ? 18 : 19;
  std::set<ir::Value> wave_info, wave_bases, low_counts, lane_ids, group_ids;
  for (const auto& [value, input] : x.io.inputs) {
    if (input.kind == io::Input::MergedWaveInfo) wave_info.insert(value);
  }
  const auto known = [](const ir::Inst& inst, Operand op, const std::set<ir::Value>& values) {
    if (op.kind != Operand::Scalar && op.kind != Operand::Vector) return false;
    const auto v = inst.read(op.kind == Operand::Scalar ? ir::Reg::s(op.code) : ir::Reg::v(op.code));
    return v && values.contains(*v);
  };
  std::map<ir::Value, u32> prefixes;
  std::optional<u32> request;
  const auto constant = [&](const ir::Inst& inst, Operand op) -> std::optional<u32> {
    if (op.kind == Operand::Literal) return op.literal;
    if (op.kind == Operand::Const) return resource::inline_constant(op.code);
    if (op.kind != Operand::Scalar && op.kind != Operand::Vector) return std::nullopt;
    const auto v = inst.read(op.kind == Operand::Scalar ? ir::Reg::s(op.code) : ir::Reg::v(op.code));
    if (!v || !constants.contains(*v)) return std::nullopt;
    return constants.at(*v);
  };
  for (usize i = 0; i < insts.size(); ++i) {
    const auto& inst = insts[i];
    const auto name = inst.name();
    if (const auto* f = std::get_if<gfx10::fields::Sopp>(&inst.fields)) {
      if ((name == "s_sendmsg" || name == "s_sendmsghalt") && (f->imm & 15) == kGsAllocReq) {
        const auto v = inst.read(ir::Reg::s(ir::kM0));
        if (request || name != "s_sendmsg" || !v || !constants.contains(*v)) return std::nullopt;
        request = constants.at(*v);
      }
    } else if (const auto* s = std::get_if<gfx10::fields::Sop>(&inst.fields)) {
      if (!s->dst || s->src.empty()) continue;
      const auto dst = inst.write(ir::Reg::s(s->dst->code));
      const auto a = constant(inst, s->src[0]);
      if (!dst) continue;
      if (name == "s_lshr_b32" && s->src.size() == 2 && known(inst, s->src[0], wave_info) &&
          constant(inst, s->src[1]) == base_shift) wave_bases.insert(*dst);
      if (!a) continue;
      if (name == "s_mov_b32") constants[*dst] = *a;
      if (s->src.size() == 2) {
        const auto b = constant(inst, s->src[1]);
        if (!b) continue;
        if (name == "s_lshl_b32") constants[*dst] = *a << (*b & 31);
        if (name == "s_or_b32") constants[*dst] = *a | *b;
      }
    } else if (const auto* v = std::get_if<gfx10::Valu>(&inst.fields)) {
      if (v->sdwa || v->dpp || v->abs || v->neg || v->omod || v->clamp || v->opsel ||
          v->src.empty() || x.st.guards[0][i]) continue;
      const auto a = constant(inst, v->src[0]);
      if (v->dst && v->dst->kind == Operand::Vector) {
        const auto dst = inst.write(ir::Reg::v(v->dst->code));
        if (!dst) continue;
        if (name == "v_mov_b32" && a) constants[*dst] = *a;
        if (v->src.size() != 2) continue;
        const auto b = v->src[1];
        // Count all bits below the lane (both halves for wave64).
        if (name == "v_mbcnt_lo_u32_b32" && a == 0xffff'ffff && constant(inst, b) == 0u) {
          low_counts.insert(*dst);
          if (wave == 32 || threads <= 32) lane_ids.insert(*dst);
        }
        if (name == "v_mbcnt_hi_u32_b32" && a == 0xffff'ffff && known(inst, b, low_counts)) {
          lane_ids.insert(*dst);
        }
        if (threads <= wave && lane_ids.contains(*dst)) group_ids.insert(*dst);
        if (name == "v_add_nc_u32" && known(inst, v->src[0], wave_bases) && known(inst, b, lane_ids)) {
          group_ids.insert(*dst);
        }
      }
      if (name == "v_cmpx_gt_u32" && a && v->src.size() == 2 && v->src[1].kind == Operand::Vector) {
        const auto index = inst.read(ir::Reg::v(v->src[1].code));
        const auto mask = inst.write(ir::Reg::s(ir::kExec));
        if (mask && index && group_ids.contains(*index)) prefixes[*mask] = *a;
      }
    } else if (std::holds_alternative<gfx10::fields::Exp>(inst.fields) && !request) {
      return std::nullopt;
    }
  }
  if (!request) return std::nullopt;
  const u32 vertices = *request & 0xfff;
  const u32 primitives = *request >> 12;
  if (vertices > std::min(threads, mesh.max_vertices) || primitives > std::min(threads, mesh.max_primitives) ||
      (!vertices && primitives)) return std::nullopt;
  if (vertices && std::ranges::none_of(x.outputs, [](const auto& e) { return e.kind == 3 && e.cols == 4; })) {
    return std::nullopt;
  }
  bool position = false, indices = false;
  for (const auto& e : x.io.exports) {
    const auto kind = e.target.kind;
    const bool prim = kind == io::Target::Primitive || kind == io::Target::PrimitiveParam;
    const auto guard = x.st.guards[0][e.site.second];
    u32 count = threads;
    if (guard) {
      const auto node = x.st.bools.node(*guard);
      if (!node) return std::nullopt;
      const auto& [atom, lo, hi] = *node;
      if (atom.kind != structure::Atom::Lane || lo != structure::kFalse || hi != structure::kTrue ||
          !prefixes.contains(atom.value)) return std::nullopt;
      count = std::min(threads, prefixes.at(atom.value));
    }
    if (count != (prim ? primitives : vertices)) return std::nullopt;
    if (kind == io::Target::Position && e.target.index == 0) {
      if (!std::ranges::all_of(e.values, [](const auto& v) { return v.has_value(); })) return std::nullopt;
      position = true;
    }
    if (kind == io::Target::Primitive) {
      if (!e.values[0]) return std::nullopt;
      // The old emit_indices already culls indices >= min(threads, max_vertices).
      // Below that bound we also need proof no index names a removed vertex.
      if (vertices < std::min(threads, mesh.max_vertices)) {
        if (!constants.contains(*e.values[0])) return std::nullopt;
        const u32 tri = constants.at(*e.values[0]);
        for (unsigned shift : {0u, 10u, 20u}) {
          if (((tri >> shift) & corner_index_mask()) >= vertices) return std::nullopt;
        }
      }
      indices = true;
    }
  }
  if ((vertices && !position) || (primitives && !indices)) return std::nullopt;
  return std::pair{vertices, primitives};
}

}  // namespace

// Otherwise use the declared maxima and start every primitive culled.
void Lower::mesh_prologue(const emit::Mesh& mesh_in) {
  trace::record_rule(trace::RuleId::LowerMesh);
  emit::Mesh mesh = mesh_in;
  const u32 threads = must(s_.threads, "mesh")[0];
  if (mesh.topology != 2) fail("a mesh shader not drawing triangles");
  if (threads > 128 || mesh.max_vertices > 256 || mesh.max_primitives > 256) {
    fail("a mesh shader beyond the host's limits");
  }
  // D3D12 caps the outputs of the declared maxima at 32 KiB. Lane n
  // writes only vertex n and primitive n, so maxima past the lanes are
  // never reached: they come down to the lane count when the outputs
  // do not fit.
  const auto fits = [&](const emit::Mesh& m) {
    return container::mesh_output_bytes(s_.outputs, s_.prims, m.max_vertices, m.max_primitives) <=
           container::kMeshOutputLimit;
  };
  if (!fits(mesh)) {
    mesh.max_vertices = std::min(mesh.max_vertices, threads);
    mesh.max_primitives = std::min(mesh.max_primitives, threads);
    // Keep the generic stage intact when even this exceeds the limit.
    // Only the host pipeline knows which outputs its pixel stage reads.
    s_.mesh = mesh;
  }
  const usize e = s_.entry;
  const bitcode::Ty void_ = s_.t.void_;
  if (x_.options.mesh_counts) {
    if (const auto counts = mesh_counts(x_, mesh, threads)) {
      const V vertices = s_.m.i32_const(counts->first);
      const V primitives = s_.m.i32_const(counts->second);
      s_.op(e, "setMeshOutputCounts", Attr::NoUnwind, void_, 168, {vertices, primitives});
      return;  // Every promised primitive has its own emitIndices.
    }
  }
  const V v = s_.m.i32_const(mesh.max_vertices);
  const V p = s_.m.i32_const(mesh.max_primitives);
  s_.op(e, "setMeshOutputCounts", Attr::NoUnwind, void_, 168, {v, p});
  const V flat = mesh_thread();
  const V z = s_.m.i32_const(0);
  // Every primitive of the declared count starts culled, also those
  // past the lanes (a count of 256 with 128 lanes): lane n culls
  // primitives n, n + lanes, ... The host draws all it was promised,
  // and one never written has whatever indices its memory held: long
  // triangles over the whole target, each pixel of them shaded.
  const u32 passes = div_ceil(mesh.max_primitives, std::max(threads, u32{1}));
  for (u32 pass = 0; pass < passes; ++pass) {
    V index;
    if (pass == 0) {
      index = flat;
    } else {
      const V past = s_.m.i32_const(pass * threads);
      index = s_.m.bin(cur_, Bin::Add, flat, past);
    }
    std::optional<V> guard;
    if ((pass + 1) * threads > mesh.max_primitives) guard = s_.m.cmp(cur_, pred::kIult, index, p);
    const auto at = begin_guarded(guard);
    s_.op(cur_, "emitIndices", Attr::NoUnwind, void_, 169, {index, z, z, z});
    end_guarded(at, kNoValues);
  }
}

// Mesh: the thread's index in the group, which is its vertex and
// primitive index.
V Lower::mesh_thread() {
  if (flat_) return *flat_;
  const usize e = s_.entry;
  const V f = s_.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s_.t.i32, 96, {});
  flat_ = f;
  return f;
}

// The console wave size.
u32 Lower::wave() { return x_.native.wave64 ? 64 : 32; }

V Lower::lane_index() {
  if (s_.mesh) {
    // The console's lane: mesh code reads no other lanes, so host
    // waves need not match the console's.
    const V f = mesh_thread();
    const V m = s_.m.i32_const(wave() - 1);
    return s_.m.bin(s_.entry, Bin::And, f, m);
  }
  return s_.op(cur_, "waveGetLaneIndex", Attr::ReadOnly, s_.t.i32, 111, {});
}

// `x` of lane `src` (in this lane's quad) through quad reads, whose
// lane must be a constant.
V Lower::quad_pick(V x, V src) {
  trace::record_rule(trace::RuleId::LowerWave);
  s_.flags |= flags::kWaveOps;
  const usize c = cur_;
  const V three = s_.m.i32_const(3);
  const V q = s_.m.bin(c, Bin::And, src, three);
  V r = x;
  for (u32 n = 0; n < 4; ++n) {
    const V kn = s_.m.i32_const(n);
    const V read = s_.op(c, "quadReadLaneAt.i32", Attr::NoUnwind, s_.t.i32, 122, {x, kn});
    const V is = s_.m.cmp(c, pred::kEq, q, kn);
    r = s_.m.select(c, is, read, r);
  }
  return r;
}

// A pixel program's read of `x` across its quad: the lane at quad position `p` takes `x`
// of quad position `pick[p]`, the same pattern in every quad. On the console a cross-lane
// read takes its source lane's value whether or not that lane is a helper lane; the
// host's quad operations read helper lanes as any other, where a wave read of a helper
// lane (`WaveReadLaneAt`) has no defined value. A pattern that is one lane for the
// whole quad is a quad read of that lane; one that is a fixed exchange (across x,
// across y, the diagonal) is that quad operation; any other takes, by this lane's
// position, its own value or that of one such exchange.
V Lower::quad_read(V x, std::array<u32, 4> pick) {
  trace::record_rule(trace::RuleId::LowerWave);
  s_.flags |= flags::kWaveOps;
  const usize c = cur_;
  const bitcode::Ty i32t = s_.t.i32;
  if (std::all_of(pick.begin(), pick.end(), [&](u32 q) { return q == pick[0]; })) {
    const V k = s_.m.i32_const(pick[0]);
    return s_.op(c, "quadReadLaneAt.i32", Attr::NoUnwind, i32t, 122, {x, k});
  }
  // the exchange each position reads through: 0 its own lane, 1 across x, 2 across y,
  // 3 the diagonal
  std::array<u32, 4> by{};
  for (u32 p = 0; p < 4; ++p) by[p] = pick[p] ^ p;
  // (`across` has four entries: an exchange past them is the Rust's index panic)
  std::array<std::optional<V>, 4> across{};
  across[0] = x;
  for (const u32 d : by) {
    if (d >= across.size()) panic("index out of bounds");
    if (!across[d]) {
      const V op = s_.m.i8_const(static_cast<u8>(static_cast<u8>(d) - 1));
      across[d] = s_.op(c, "quadOp.i32", Attr::NoUnwind, i32t, 123, {x, op});
    }
  }
  const auto read = [&](u32 d) { return must(across[d], "made above"); };
  if (std::all_of(by.begin(), by.end(), [&](u32 d) { return d == by[0]; })) return read(by[0]);
  const V pos = quad_position();
  V r = read(by[0]);
  for (u32 p = 1; p < 4; ++p) {
    if (by[p] != by[0]) {
      const V kp = s_.m.i32_const(p);
      const V is = s_.m.cmp(c, pred::kEq, pos, kp);
      r = s_.m.select(c, is, read(by[p]), r);
    }
  }
  return r;
}

// `x`, the value of the VGPR value `v`, in lanes 0, 1 and 2 of this lane's quad (lanes
// 4k..4k+3: a program with such samples keeps the console's lanes, `implicit_derivatives`),
// for a compute program's sample with derivatives.
//
// The console's sampler takes them from the registers of the quad's lanes, those outside
// EXEC there included, which hold what they last wrote; a host lane that is not at the
// read has no value to give. So the lanes are read where every lane of the host wave is:
// here if every lane runs this block, else where `v` was made if every lane runs that
// block (a lane outside EXEC here holds `v` from there, as on the console, unless what it
// ran since wrote that register).
// shortcut: where neither holds they are read here, a lane that is not here as the host
// gives it.
std::array<V, 3> Lower::quad_lanes(ir::Value v, V x) {
  trace::record_rule(trace::RuleId::LowerWave);
  s_.flags |= flags::kWaveOps;
  if (!quad_every_) quad_every_ = all_lane_blocks(x_.st);
  const std::optional<std::vector<bool>> every = *quad_every_;
  const auto runs = [&](usize b) { return every.has_value() && b < every->size() && (*every)[b]; };
  usize at;
  if (runs(cur_ir_)) {
    at = cur_;
  } else {
    const auto d = def_block_.find(v);
    if (d == def_block_.end()) {
      // (a program input: there on entry)
      at = s_.entry;
    } else if (runs(d->second)) {
      at = tail_[d->second].value_or(cur_);
    } else {
      at = cur_;
    }
  }
  const bitcode::Ty i32t = s_.t.i32;
  // read earlier: the value as made there (`x` may be made here of it)
  if (at != cur_) {
    const auto it = vals_.find(v);
    if (it != vals_.end() && it->second.kind == Val::I32) {
      x = it->second.v;
    } else if (it != vals_.end() && it->second.kind == Val::Bit) {
      x = s_.m.cast(at, Cast::ZExt, it->second.v, i32t);
    } else {
      at = cur_;
    }
  }
  const V lane = s_.op(at, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, {});
  const V not3 = s_.m.i32_const(~u32{3});
  const V first = s_.m.bin(at, Bin::And, lane, not3);
  std::array<V, 3> r{x, x, x};
  for (u32 k = 0; k < 3; ++k) {
    V src;
    if (k == 0) {
      src = first;
    } else {
      const V kk = s_.m.i32_const(k);
      src = s_.m.bin(at, Bin::Or, first, kk);
    }
    r[k] = s_.op(at, "waveReadLaneAt.i32", Attr::NoUnwind, i32t, 117, {x, src});
  }
  return r;
}

// This pixel lane's position in its quad (0 top left, 1 top right, 2 bottom left, 3
// bottom right): the quad lane whose lane index is this lane's, asked at the program's
// entry, where every lane of the quad is.
V Lower::quad_position() {
  trace::record_rule(trace::RuleId::LowerWave);
  if (quad_pos_) return *quad_pos_;
  const usize e = s_.entry;
  const bitcode::Ty i32t = s_.t.i32;
  const V lane = s_.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, {});
  V pos = s_.m.i32_const(0);
  for (u32 n = 1; n < 4; ++n) {
    const V kn = s_.m.i32_const(n);
    const V theirs = s_.op(e, "quadReadLaneAt.i32", Attr::NoUnwind, i32t, 122, {lane, kn});
    const V is = s_.m.cmp(e, pred::kEq, theirs, lane);
    pos = s_.m.select(e, is, kn, pos);
  }
  quad_pos_ = pos;
  return pos;
}

// `Atom::QuadLive` of the live mask `v`: whether some lane of this lane's quad is
// live, the lane's condition for going on past the kill that wrote `v`.
//
// Taken at the kill's branch, in the block that writes `v`, where the lanes of a quad
// are there together (`quad_blocks`): this lane's live bit, asked of the four lanes
// of the quad. A host helper lane counts as not live (the console's live mask starts
// as EXEC before whole-quad mode, without its helpers). The lanes of a quad with a
// live lane go on, as in the console's whole-quad mode; those of the other quads leave
// there, as they are out of the console's EXEC from there on.
//
// Everywhere else it is true: a lane past the kill's branch has gone on there, so it
// holds, and other lanes do not ask (it stands in what the lanes past it know). Where
// a quad's lanes may be apart at the kill (in a per-lane branch), a lane cannot ask
// the others: there every lane goes on, the killed ones until the export, which
// discards them (approximate: the lanes of a quad without a live lane run on where the
// console's are out of EXEC).
V Lower::quad_live(ir::Value v) {
  if (const auto it = quad_live_.find(v); it != quad_live_.end()) return it->second;
  const V t = s_.m.bool_const(true);
  std::optional<usize> at;
  if (const auto it = def_block_.find(v); it != def_block_.end()) at = it->second;
  if (!s_.pixel || at != std::optional<usize>(cur_ir_)) return t;
  if (!quad_whole_) quad_whole_ = quad_blocks(x_.st);
  const std::optional<std::vector<bool>>& whole = *quad_whole_;
  std::optional<structure::Bool> live;
  if (const auto it = x_.st.masks.find(v); it != x_.st.masks.end()) live = it->second;
  if (!(whole.has_value() && (*whole)[cur_ir_]) || !live) {
    if (quad_live_on_.insert(v).second) detail::switches.live_quads[1] += 1;
    return t;
  }
  const usize c = cur_;
  V own = boolean(*live, c);
  s_.flags |= flags::kWaveOps;
  const V helper = s_.op(c, "isHelperLane.i1", Attr::ReadOnly, s_.t.i1, 221, {});
  const V not_helper = s_.m.bin(c, Bin::Xor, helper, t);
  own = s_.m.bin(c, Bin::And, own, not_helper);
  own = s_.m.cast(c, Cast::ZExt, own, s_.t.i32);
  V any = own;
  for (u32 n = 0; n < 4; ++n) {
    const V kn = s_.m.i32_const(n);
    const V read = s_.op(c, "quadReadLaneAt.i32", Attr::NoUnwind, s_.t.i32, 122, {own, kn});
    any = s_.m.bin(c, Bin::Or, any, read);
  }
  const V z = s_.m.i32_const(0);
  const V q = s_.m.cmp(c, pred::kNe, any, z);
  detail::switches.live_quads[0] += 1;
  quad_live_.insert_or_assign(v, q);
  return q;
}

// [from larp/main 9d5ce7a8] `v_readfirstlane_b32`'s result `first` of `own` in a pixel
// shader: a helper lane takes its own value instead.
//
// On the console, whole-quad mode puts helper lanes in EXEC, so a waterfall loop (read the
// first lane's value, run the lanes with that value, take them out of EXEC) serves helper
// lanes too. On the host, wave operations leave helper lanes out: once only helper lanes
// are left in such a loop, `WaveReadLaneFirst` reads no lane, no lane matches, and the loop
// runs to `kLoopLimit` in every such lane: draws of 0.3 to 1.3 s each, then DEVICE_HUNG.
// With its own value a helper lane matches in the first pass and leaves; what a helper lane
// computes only feeds derivatives, and its stores are dropped.
V Lower::helper_reads_own(V own, V first) {
  if (!s_.pixel) return first;
  const usize c = cur_;
  const V helper = s_.op(c, "isHelperLane.i1", Attr::ReadOnly, s_.t.i1, 221, {});
  return s_.m.select(c, helper, own, first);
}

// `x` in the first lane of this host wave where `guard` holds, and whether it has such a
// lane: the console reads the first lane of EXEC, and a lane that got here with EXEC clear
// (a guard, not a branch) is not one. With none, `x` of the wave's first lane here.
std::pair<V, V> Lower::first_lane(V x, std::optional<V> guard) {
  const usize c = cur_;
  const bitcode::Ty i32t = s_.t.i32;
  s_.flags |= flags::kWaveOps;
  const V first = s_.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, {x});
  if (!guard) {
    const V t = s_.m.bool_const(true);
    return {first, t};
  }
  const V g = *guard;
  const bitcode::Ty four = s_.m.named_struct("dx.types.fouri32", std::vector<bitcode::Ty>(4, i32t));
  const V r = s_.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, {g});
  const V lo = s_.m.extract(c, r, 0);
  const V hi = s_.m.extract(c, r, 1);
  const V z = s_.m.i32_const(0);
  const V k32 = s_.m.i32_const(32);
  // FirstbitLo (dx.op 32): the lowest set bit
  const V flo = s_.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, {lo});
  V fhi = s_.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, {hi});
  fhi = s_.m.bin(c, Bin::Add, fhi, k32);
  const V in_lo = s_.m.cmp(c, pred::kNe, lo, z);
  const V in_hi = s_.m.cmp(c, pred::kNe, hi, z);
  const V any = s_.m.bin(c, Bin::Or, in_lo, in_hi);
  V lane = s_.m.select(c, in_lo, flo, fhi);
  // no lane in EXEC: read this lane (one that is here); the read is not used
  // (lane pairs: lane 0, which is here as every lane is, so that the lane read is one
  // value for the wave)
  const V me = emit::detail::lane_pairs ? z : s_.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, {});
  lane = s_.m.select(c, any, lane, me);
  const V at = read_lane(x, lane);
  const V picked = s_.m.select(c, any, at, first);
  return {picked, any};
}

V Lower::read_lane(V x, V lane) {
  return s_.op(cur_, "waveReadLaneAt.i32", Attr::NoUnwind, s_.t.i32, 117, {x, lane});
}

// `by_hash` batched lane reads: the lane read `inst` (`x` of console lane `lane`) of a console
// wave run as two host waves, in a block every lane runs. As one read alone: the lane
// that holds the value stores it to LDS, the group meets, every lane loads it, and the
// group meets again before the dword is written anew. The reads that follow it in the
// block, of the same lane and of values that already stand (SSA: the same then as where
// the read is), are fetched with it, each through a dword of its own, between the same
// two barriers; they take their value from here when their turn comes.
V Lower::lane_reads(const ir::Inst& inst, V x, V lane) {
  const usize b = cur_ir_;
  if (const auto it = lane_batch_.find({b, inst.machine.offset}); it != lane_batch_.end()) return it->second;
  const auto [first, per] = must(batch_slots_, "checked by the caller");
  const std::vector<ir::Inst>& insts = x_.p.blocks[b].insts;
  usize at = insts.size();
  for (usize j = 0; j < insts.size(); ++j) {
    if (&insts[j] == &inst) {
      at = j;
      break;
    }
  }
  std::vector<std::pair<usize, V>> batch{{inst.machine.offset, x}};
  const std::optional<V> src0 = src0_;
  src0_.reset();
  for (usize j = at + 1; j < insts.size(); ++j) {
    const ir::Inst& q = insts[j];
    if (static_cast<u32>(batch.size()) == per) break;
    bool in_section = false;
    if (const auto m = sections_.find(b); m != sections_.end()) {
      for (const auto& [s, sec] : m->second) in_section = in_section || (j >= s && j <= sec.end);
    }
    if (q.name() != "v_readlane_b32" || in_section) continue;
    // (a value written between here and the read does not stand yet)
    const auto xq = attempt([&] { return src(q, 0); });
    const auto lq = attempt([&] { return src(q, 1); });
    if (xq && lq && *lq == lane) batch.push_back({q.machine.offset, *xq});
  }
  src0_ = src0;
  // this console wave's dwords
  const usize e = s_.entry;
  const V thread = console_thread();
  const V six = s_.m.i32_const(6);
  const V wave = s_.m.bin(e, Bin::LShr, thread, six);
  const V n = s_.m.i32_const(per);
  const V skip = s_.m.bin(e, Bin::Mul, wave, n);
  const V k0 = s_.m.i32_const(first);
  const V base = s_.m.bin(e, Bin::Add, k0, skip);
  const V cl = console_lane();
  const V is = s_.m.cmp(cur_, pred::kEq, cl, lane);
  const V lds = s_.lds();
  const auto guarded = begin_guarded(is);
  for (usize k = 0; k < batch.size(); ++k) {
    const V kk = s_.m.i32_const(static_cast<u32>(k));
    const V index = s_.m.bin(cur_, Bin::Add, base, kk);
    const V ptr = s_.m.element(cur_, lds, index);
    s_.m.store(cur_, ptr, batch[k].second);
  }
  end_guarded(guarded, kNoValues);
  const usize c = cur_;
  group_sync(c);
  V mine = x;
  for (usize k = 0; k < batch.size(); ++k) {
    const V kk = s_.m.i32_const(static_cast<u32>(k));
    const V index = s_.m.bin(c, Bin::Add, base, kk);
    const V ptr = s_.m.element(c, lds, index);
    const V r = s_.m.load(c, ptr);
    lane_batch_.insert_or_assign({b, batch[k].first}, r);
    if (k == 0) mine = r;
  }
  // the dwords are written again only after every thread read them
  group_sync(c);
  return mine;
}

// The float value of a register value.
V Lower::float_of(ir::Value v) {
  if (const auto it = floats_.find(v); it != floats_.end()) return it->second;
  const V x = i32_of(v);
  return as_float(x);
}

// The values of VGPRs `reg..reg + n` as `inst` reads them.
std::vector<V> Lower::vgprs(const ir::Inst& inst, const gfx10::Operand& op, u8 n) {
  if (op.kind != Operand::Vector) fail("a vector operand");
  std::vector<V> out;
  out.reserve(n);
  for (u8 k = 0; k < n; ++k) {
    const ir::Value v = some_or(inst.read(ir::Reg::v(static_cast<u8>(op.code + k))), "an unread operand");
    out.push_back(i32_of(v));
  }
  return out;
}

// Port of Darner `first_thread_init` (`water_shading:CS_TransmissionVolumetrics_Tiled`,
// Issue #24): ensures thread (0,0) of a compute group always initializes constant LDS
// setup writes even when its own pixel left early (e.g. next to boat hulls / horizon),
// preventing uninitialized PC shared memory from creating dark mosaic slabs on water.
std::optional<std::pair<V, std::vector<std::pair<u32, u32>>>> Lower::first_thread_init(
    usize b, usize i, const gfx10::Operand* addr, std::span<const gfx10::Operand> data,
    std::span<const std::pair<u32, u32>> elements) {
  const auto* cs = std::get_if<ComputeIo>(&x_.native.io);
  if (cs == nullptr) return std::nullopt;
  const ir::Program& p = x_.p;
  const std::vector<ir::Inst>& insts = p.blocks[b].insts;
  std::optional<usize> found;
  for (usize j = i; j-- > 0;) {
    if (insts[j].write(ir::Reg::s(ir::kExec))) {
      found = j;
      break;
    }
  }
  if (!found) return std::nullopt;
  const usize j = *found;
  const auto* cmp = std::get_if<gfx10::Valu>(&insts[j].fields);
  if (cmp == nullptr) return std::nullopt;
  if (insts[j].name() != "v_cmpx_eq_u32") return std::nullopt;
  std::optional<ir::Value> placed;
  if (cmp->src.size() == 2) {
    const Operand& s0 = cmp->src[0];
    const Operand& s1 = cmp->src[1];
    if (s0.kind == Operand::Const && s0.code == 128 && s1.kind == Operand::Vector) {
      placed = insts[j].read(ir::Reg::v(s1.code));
    } else if (s0.kind == Operand::Vector && s1.kind == Operand::Const && s1.code == 128) {
      placed = insts[j].read(ir::Reg::v(s0.code));
    } else {
      return std::nullopt;
    }
  } else {
    return std::nullopt;
  }
  if (!placed) return std::nullopt;
  const ir::Value place = *placed;
  const auto input = [&](ir::Value v) -> std::optional<u8> {
    for (const auto& in : p.inputs) {
      if (in.second != v) continue;
      if (in.first.is_v() && in.first.n() <= 2) return in.first.n();
      return std::nullopt;
    }
    return std::nullopt;
  };
  std::vector<u8> parts;
  std::vector<ir::Value> open{place};
  while (!open.empty()) {
    const ir::Value v = open.back();
    open.pop_back();
    if (const std::optional<u8> c = input(v)) {
      parts.push_back(*c);
      continue;
    }
    const ir::Inst* made = nullptr;
    for (const ir::Block& blk : p.blocks) {
      for (const ir::Inst& k : blk.insts) {
        if (std::any_of(k.writes.begin(), k.writes.end(), [&](const auto& w) { return w.second == v; })) {
          made = &k;
          break;
        }
      }
      if (made != nullptr) break;
    }
    if (made == nullptr) return std::nullopt;
    const auto* or_ = std::get_if<gfx10::Valu>(&made->fields);
    if (or_ == nullptr) return std::nullopt;
    if (made->name() != "v_or_b32" || or_->sdwa || or_->dpp) return std::nullopt;
    for (const Operand& op : or_->src) {
      if (op.kind != Operand::Vector) return std::nullopt;
      const std::optional<ir::Value> r = made->read(ir::Reg::v(op.code));
      if (!r) return std::nullopt;
      open.push_back(*r);
    }
    if (parts.size() + open.size() > 3) return std::nullopt;
  }
  for (u8 c = 0; c < 3; ++c) {
    if (cs->threads[c] > 1 && std::find(parts.begin(), parts.end(), c) == parts.end()) return std::nullopt;
  }
  const auto constant = [&](const Operand& op) -> std::optional<u32> {
    if (op.kind != Operand::Vector) return std::nullopt;
    std::optional<usize> at;
    for (usize k = i; k-- > j + 1;) {
      if (insts[k].write(ir::Reg::v(op.code))) {
        at = k;
        break;
      }
    }
    if (!at) return std::nullopt;
    const usize k = *at;
    const auto* mov = std::get_if<gfx10::Valu>(&insts[k].fields);
    if (mov == nullptr) return std::nullopt;
    if (insts[k].name() != "v_mov_b32" || mov->sdwa || mov->dpp) return std::nullopt;
    if (mov->src.size() != 1) return std::nullopt;
    if (mov->src[0].kind == Operand::Const) return resource::inline_constant(mov->src[0].code);
    if (mov->src[0].kind == Operand::Literal) return mov->src[0].literal;
    return std::nullopt;
  };
  if (addr == nullptr) return std::nullopt;
  const std::optional<u32> at = constant(*addr);
  if (!at) return std::nullopt;
  std::vector<std::pair<u32, u32>> out;
  for (usize e = 0; e < elements.size(); ++e) {
    const auto [off, w] = elements[e];
    if (w != 1) return std::nullopt;
    if (*at > 0xFFFF'FFFFu - off) return std::nullopt;
    const u32 bytes = *at + off;
    if (bytes % 4 != 0 || bytes / 4 >= cs->lds_bytes() / 4) return std::nullopt;
    if (e >= data.size()) return std::nullopt;
    const std::optional<u32> x = constant(data[e]);
    if (!x) return std::nullopt;
    out.push_back({bytes, *x});
  }
  V flat;
  if (console_lanes_) {
    s_.flags |= flags::kWaveOps;
    flat = console_thread();
  } else {
    const usize e = s_.entry;
    const bitcode::Ty i32t = s_.t.i32;
    flat = s_.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, {});
  }
  const usize c = cur_;
  const V zero = s_.m.i32_const(0);
  const V first = s_.m.cmp(c, pred::kEq, flat, zero);
  return std::pair{first, std::move(out)};
}

// LDS (thread-group shared memory) and `ds_swizzle`.
void Lower::ds(const ir::Inst& inst, usize b, usize i) {
  const auto* f = std::get_if<gfx10::fields::Ds>(&inst.fields);
  if (f == nullptr) panic("unreachable");
  const std::optional<Operand>& dst = f->dst;
  const std::optional<Operand>& addr = f->addr;
  const std::vector<Operand>& data = f->data;
  const u8 offset0 = f->offset0;
  const u8 offset1 = f->offset1;
  if (f->gds) fail("GDS");
  const std::string_view name = inst.name();
  const std::optional<V> guard = this->guard(b, i);
  const usize c = cur_;
  const u32 offset = u32{offset0} | u32{offset1} << 8;
  std::optional<u8> dst_reg;
  if (dst && dst->kind == Operand::Vector) dst_reg = dst->code;
  if (name == "ds_swizzle_b32") {
    // Bit 15 set: each lane of a quad picks a lane of it; else lanes
    // of each group of 32 combine their index with and/or/xor masks.
    const bool quad = quad_swizzle(offset);
    // Mesh: host quads are threads 4n..4n+3 of a 1D group, as the
    // console's, so quad-local swizzles read through quad operations.
    const bool mesh_quad = s_.mesh.has_value() && quad;
    if (!mesh_quad) cross_lane(quad);
    // The source sits in the address field.
    if (!addr) fail("a swizzle source");
    V x = vgprs(inst, *addr, 1)[0];
    // A source lane outside EXEC gives 0. The guard is each lane's own EXEC bit, so
    // this is right where every lane of the wave is at this instruction; a lane that
    // left through a branch is read as the host gives it, as before.
    if (guard && rules_.swizzle_exec) {
      const V z = s_.m.i32_const(0);
      x = s_.m.select(c, *guard, x, z);
    }
    if (s_.pixel && quad) {
      // the quad position each position reads: the 2-bit selectors, or the
      // and/or/xor masks on the two low bits (the others keep the quad)
      std::array<u32, 4> pick{};
      for (u32 p = 0; p < 4; ++p) {
        if ((offset & 0x8000) != 0) {
          pick[p] = offset >> (2 * p) & 3;
        } else {
          const u32 and_ = offset & 3;
          const u32 or_ = offset >> 5 & 3;
          const u32 xor_ = offset >> 10 & 3;
          pick[p] = ((p & and_) | or_) ^ xor_;
        }
      }
      const V r = quad_read(x, pick);
      const u8 reg = some_or(dst_reg, "a swizzle result");
      write(inst, ir::Reg::v(reg), r, guard);
      return;
    }
    const V lane = lane_index();
    const auto k = [&](u32 v) { return s_.m.i32_const(v); };
    V src;
    if ((offset & 0x8000) != 0) {
      const V three = k(3);
      const V one = k(1);
      const V sel = s_.m.bin(c, Bin::And, lane, three);
      const V sh = s_.m.bin(c, Bin::Shl, sel, one);
      const V pattern = k(offset & 0xFF);
      V pick = s_.m.bin(c, Bin::LShr, pattern, sh);
      pick = s_.m.bin(c, Bin::And, pick, three);
      const V not3 = k(~u32{3});
      const V base = s_.m.bin(c, Bin::And, lane, not3);
      src = s_.m.bin(c, Bin::Or, base, pick);
    } else {
      const V and_ = k((offset & 0x1F) | ~u32{0x1F});
      const V or_ = k(offset >> 5 & 0x1F);
      const V xor_ = k(offset >> 10 & 0x1F);
      V t = s_.m.bin(c, Bin::And, lane, and_);
      t = s_.m.bin(c, Bin::Or, t, or_);
      src = s_.m.bin(c, Bin::Xor, t, xor_);
    }
    const V r = mesh_quad ? quad_pick(x, src) : read_lane(x, src);
    const u8 reg = some_or(dst_reg, "a swizzle result");
    write(inst, ir::Reg::v(reg), r, guard);
    return;
  }
  if (name == "ds_bpermute_b32") {
    // Backward permute: no LDS is touched. Each lane takes the data
    // register of the lane its address names, (address + offset) / 4
    // within its 32-lane half (a wave of 64 permutes as two waves of
    // 32: lane (own lane & 32) | (index & 31)); a source lane outside
    // EXEC gives 0. (the title's checkerboard shadow-mask generators
    // read their neighbours' samples with it; without them every
    // shadowed light was multiplied by an empty mask.)
    // shortcut: a source lane that is not at this instruction on the
    // host (it left through a branch, not a guard) is read as the
    // host gives it; the console reads 0.
    cross_lane(false);
    if (!addr) fail("a permute address");
    V at = vgprs(inst, *addr, 1)[0];
    if (data.empty()) fail("a permute source");
    V x = vgprs(inst, data.front(), 1)[0];
    const V o = s_.m.i32_const(offset);
    at = s_.m.bin(c, Bin::Add, at, o);
    const V two = s_.m.i32_const(2);
    V src = s_.m.bin(c, Bin::LShr, at, two);
    const V k31 = s_.m.i32_const(31);
    src = s_.m.bin(c, Bin::And, src, k31);
    if (wave() == 64) {
      // the half this lane is in: on host waves of 64 lanes the host lane's bit 5;
      // on host waves of 32 each host wave is one half, whose lanes are 0..31
      const V lane = lane_index();
      const V k32 = s_.m.i32_const(32);
      const V half = s_.m.bin(c, Bin::And, lane, k32);
      src = s_.m.bin(c, Bin::Or, src, half);
    }
    if (guard) {
      const V z = s_.m.i32_const(0);
      x = s_.m.select(c, *guard, x, z);
    }
    const V r = read_lane(x, src);
    const u8 reg = some_or(dst_reg, "a permute result");
    write(inst, ir::Reg::v(reg), r, guard);
    return;
  }
  if (s_.lds_dwords == 0) fail("LDS the program does not allocate");
  trace::record_rule(trace::RuleId::LowerLds);
  if (!addr) fail("an LDS address");
  const V a = vgprs(inst, *addr, 1)[0];
  // A read is a load every lane that gets here makes, whose result a lane outside EXEC
  // drops (`write`): such a lane's address register holds whatever it last got (a
  // texel's float bits in CS_ScanMip0 at 0x424), and the load would follow it out of
  // the group's memory. A console wave run as two host waves has its skips left out so
  // that every lane walks to the barriers, which puts many lanes there outside EXEC:
  // for the programs named (`with_idle_lds_reads`) they read dword 0 instead.
  std::optional<V> idle;
  if (guard && detail::switches.idle_lds_reads && name.starts_with("ds_read")) idle = guard;
  // shortcut: LDS addresses are taken as dword-aligned and in bounds
  // (out-of-bounds console accesses read 0 and drop writes).
  const auto dword = [&](u32 bytes) -> V {
    const usize c = cur_;
    const V o = s_.m.i32_const(bytes);
    const V at = s_.m.bin(c, Bin::Add, a, o);
    const V two = s_.m.i32_const(2);
    V index = s_.m.bin(c, Bin::LShr, at, two);
    if (idle) {
      const V z = s_.m.i32_const(0);
      index = s_.m.select(c, *idle, index, z);
    }
    const V lds = s_.lds();
    return s_.m.element(c, lds, index);
  };
  const auto width = [](std::string_view n) -> u32 {
    const usize cut = n.rfind('_');
    const std::string_view last = cut == std::string_view::npos ? n : n.substr(cut + 1);
    if (last == "b64") return 2;
    if (last == "b96") return 3;
    if (last == "b128") return 4;
    return 1;
  };
  // (byte offset, dwords) per element; read2/write2 scale their two
  // offsets by the element size (×64 for st64).
  const auto pair = [&](std::string_view n) -> std::vector<std::pair<u32, u32>> {
    const u32 w = width(n);
    const u32 scale = 4 * w * (n.find("st64") != std::string_view::npos ? 64 : 1);
    return {{u32{offset0} * scale, w}, {u32{offset1} * scale, w}};
  };
  // Bytes and halves: the dword holding them, and their bit position
  // in it (naturally aligned, so they never straddle dwords).
  // `_d16` reads fill a register's low half (`_d16_hi` its high half)
  // and keep the other; `_d16_hi` writes take the data's high half.
  const std::string_view base = trim_end_matches(trim_end_matches(name, "_hi"), "_d16");
  std::optional<u32> sub;
  if (base == "ds_read_u8" || base == "ds_read_i8" || base == "ds_write_b8") {
    sub = 8;
  } else if (base == "ds_read_u16" || base == "ds_read_i16" || base == "ds_write_b16") {
    sub = 16;
  }
  if (sub && !(base == name || (name.ends_with("_d16") && base.starts_with("ds_read")) || name.ends_with("_d16_hi"))) {
    sub.reset();
  }
  if (sub) {
    const u32 bits = *sub;
    const V p = dword(offset);
    const V o = s_.m.i32_const(offset);
    const V at = s_.m.bin(c, Bin::Add, a, o);
    const V three = s_.m.i32_const(3);
    const V byte = s_.m.bin(c, Bin::And, at, three);
    const V sh = s_.m.bin(c, Bin::Shl, byte, three);
    const V mask = s_.m.i32_const((u32{1} << bits) - 1);
    if (name.starts_with("ds_read")) {
      const u8 reg = some_or(dst_reg, "an LDS read result");
      const V w = s_.m.load(c, p);
      V x = s_.m.bin(c, Bin::LShr, w, sh);
      if (base.find("_i") != std::string_view::npos) {
        const V k = s_.m.i32_const(32 - bits);
        x = s_.m.bin(c, Bin::Shl, x, k);
        x = s_.m.bin(c, Bin::AShr, x, k);
      } else {
        x = s_.m.bin(c, Bin::And, x, mask);
      }
      if (base != name) {
        V old;
        if (const std::optional<ir::Value> v = inst.read(ir::Reg::v(reg))) {
          old = i32_of(*v);
        } else {
          old = s_.m.i32_const(0);
        }
        const V half = s_.m.i32_const(0xFFFF);
        x = s_.m.bin(c, Bin::And, x, half);
        V keep;
        if (name.ends_with("_hi")) {
          const V k16 = s_.m.i32_const(16);
          x = s_.m.bin(c, Bin::Shl, x, k16);
          keep = half;
        } else {
          keep = s_.m.i32_const(0xFFFF'0000);
        }
        old = s_.m.bin(c, Bin::And, old, keep);
        x = s_.m.bin(c, Bin::Or, old, x);
      }
      write(inst, ir::Reg::v(reg), x, guard);
    } else {
      // Clear, then set: two atomics, so lanes writing other
      // bytes of the dword keep theirs.
      if (data.empty()) fail("an LDS write");
      V x = vgprs(inst, data.front(), 1)[0];
      if (name != base) {
        // The data's high half.
        const V k16 = s_.m.i32_const(16);
        x = s_.m.bin(c, Bin::LShr, x, k16);
      }
      x = s_.m.bin(c, Bin::And, x, mask);
      x = s_.m.bin(c, Bin::Shl, x, sh);
      const V m = s_.m.bin(c, Bin::Shl, mask, sh);
      const V ones = s_.m.i32_const(0xFFFF'FFFF);
      const V keep = s_.m.bin(c, Bin::Xor, m, ones);
      const auto at = begin_guarded(guard);
      s_.m.atomic(cur_, Rmw::And, p, keep);
      s_.m.atomic(cur_, Rmw::Or, p, x);
      end_guarded(at, kNoValues);
    }
    return;
  }
  const auto whole = [](std::string_view rest) {
    return rest == "_b32" || rest == "_b64" || rest == "_b96" || rest == "_b128";
  };
  if (name.starts_with("ds_read")) {
    const std::string_view rest = name.substr(7);
    std::vector<std::pair<u32, u32>> elements;
    if (rest.starts_with('2')) {
      elements = pair(name);
    } else if (whole(rest)) {
      elements = {{offset, width(name)}};
    } else {
      fail("an LDS read of bytes or halves");
    }
    const u8 reg = some_or(dst_reg, "an LDS read result");
    u8 n = 0;
    for (const auto& [off, w] : elements) {
      for (u32 k = 0; k < w; ++k) {
        const V p = dword(off + 4 * k);
        const V x = s_.m.load(cur_, p);
        write(inst, ir::Reg::v(static_cast<u8>(reg + n)), x, guard);
        n = static_cast<u8>(n + 1);
      }
    }
    return;
  }
  if (name.starts_with("ds_write")) {
    const std::string_view rest = name.substr(8);
    std::vector<std::pair<u32, u32>> elements;
    if (rest.starts_with('2')) {
      elements = pair(name);
    } else if (whole(rest)) {
      elements = {{offset, width(name)}};
    } else {
      fail("an LDS write of bytes or halves");
    }
    if (const auto init = first_thread_init(b, i, addr ? &*addr : nullptr, data, elements)) {
      const auto& [first, constants] = *init;
      const auto at = begin_guarded(first);
      for (const auto& [bytes, value] : constants) {
        const V index = s_.m.i32_const(bytes / 4);
        const V x = s_.m.i32_const(value);
        const V lds = s_.lds();
        const V ptr = s_.m.element(cur_, lds, index);
        s_.m.store(cur_, ptr, x);
      }
      end_guarded(at, kNoValues);
      return;
    }
    std::vector<std::pair<u32, V>> stores;
    for (usize e = 0; e < elements.size(); ++e) {
      const auto [off, w] = elements[e];
      if (e >= data.size()) fail("an LDS write");
      const std::vector<V> vals = vgprs(inst, data[e], static_cast<u8>(w));
      for (usize k = 0; k < vals.size(); ++k) stores.push_back({off + 4 * static_cast<u32>(k), vals[k]});
    }
    const auto at = begin_guarded(guard);
    for (const auto& [off, x] : stores) {
      const V p = dword(off);
      s_.m.store(cur_, p, x);
    }
    end_guarded(at, kNoValues);
    return;
  }
  // Atomics: the old value returns with `_rtn`.
  if (!name.starts_with("ds_")) fail("an LDS operation");
  std::string op(name.substr(3));
  for (usize at = op.find("_rtn"); at != std::string::npos; at = op.find("_rtn", at)) op.erase(at, 4);
  std::optional<Rmw> rmw;
  if (op == "add_u32") {
    rmw = Rmw::Add;
  } else if (op == "sub_u32") {
    rmw = Rmw::Sub;
  } else if (op == "and_b32") {
    rmw = Rmw::And;
  } else if (op == "or_b32") {
    rmw = Rmw::Or;
  } else if (op == "xor_b32") {
    rmw = Rmw::Xor;
  } else if (op == "min_i32") {
    rmw = Rmw::Min;
  } else if (op == "max_i32") {
    rmw = Rmw::Max;
  } else if (op == "min_u32") {
    rmw = Rmw::UMin;
  } else if (op == "max_u32") {
    rmw = Rmw::UMax;
  } else if (op == "wrxchg_b32") {
    rmw = Rmw::Xchg;
  } else if (op == "cmpst_b32" || op == "max_f32" || op == "min_f32") {
    // (no atomic of its own)
  } else {
    fail("an LDS operation");
  }
  if (data.empty()) fail("an LDS atomic");
  const V v0 = vgprs(inst, data.front(), 1)[0];
  std::optional<V> v1;
  if (data.size() > 1) v1 = vgprs(inst, data[1], 1)[0];
  std::optional<ir::Value> old_reg;
  if (dst_reg) old_reg = inst.read(ir::Reg::v(*dst_reg));
  V outside;
  if (old_reg) {
    // (the Rust's `unwrap_or` makes the zero whether or not it is used)
    const auto r = attempt([&] { return i32_of(*old_reg); });
    const V zero = s_.m.i32_const(0);
    outside = r ? *r : zero;
  } else {
    outside = s_.m.i32_const(0);
  }
  const V p = dword(offset);
  if (op == "max_f32" || op == "min_f32") {
    const bool max = op == "max_f32";
    const auto at = begin_guarded(guard);
    V r = lds_float_min_max(p, v0, max);
    const std::array<std::pair<V, V>, 1> values{{{r, outside}}};
    r = end_guarded(at, values)[0];
    if (dst_reg) write(inst, ir::Reg::v(*dst_reg), r, std::nullopt);
    return;
  }
  const auto at = begin_guarded(guard);
  V r;
  if (rmw == std::optional<Rmw>(Rmw::Add) && by_hash::current_lowering().exchanged_adds) {
    r = lds_exchanged_add(p, v0);
  } else if (rmw) {
    r = s_.m.atomic(cur_, *rmw, p, v0);
  } else {
    // Compare with data0, store data1.
    const V to = some_or(v1, "an LDS compare");
    r = s_.m.cmpxchg(cur_, p, v0, to);
  }
  const std::array<std::pair<V, V>, 1> values{{{r, outside}}};
  r = end_guarded(at, values)[0];
  if (dst_reg) write(inst, ir::Reg::v(*dst_reg), r, std::nullopt);
}

// `ds_add_u32` on the LDS dword at `p` with `data`, as a compare-exchange
// loop (`by_hash` exchanged adds): the dword's value is read, and the sum
// is stored if the dword still holds it, else the loop goes round with
// what it holds. The value the sum was made from returns, as an atomic
// add's old value does.
V Lower::lds_exchanged_add(V p, V data) {
  const usize pre = cur_;
  const V init = s_.m.load(pre, p);
  const usize lp = s_.m.new_block();
  const usize exit = s_.m.new_block();
  s_.m.terminate(pre, Term::br(lp));
  const bitcode::Ty i32t = s_.t.i32;
  const V old = s_.m.phi(lp, i32t);
  const V new_ = s_.m.bin(lp, Bin::Add, old, data);
  const V prev = s_.m.cmpxchg(lp, p, old, new_);
  const V done = s_.m.cmp(lp, pred::kEq, prev, old);
  s_.m.set_phi(old, {{init, pre}, {prev, lp}});
  s_.m.terminate(lp, Term::cond_br(done, exit, lp));
  cur_ = exit;
  return old;
}

// `ds_max_f32` (`max`) or `ds_min_f32` on the LDS dword at `p` with
// the float bits `data`; the old bits return.
//
// DXIL has no float atomics on group-shared memory, so this is a
// compare-exchange loop around `lds_float_pick`, which gives
// what RDNA2 writes (measured on gfx1036, reported on the pull
// request): an sNaN, data first, then memory, is written quieted;
// otherwise a NaN loses to a number (two quiet NaNs give the data);
// numbers compare as floats with -0 below +0.
// shortcut: f32 denormals compare as kept; with the console's MODE
// flushing them they would order as ±0 first (MODE is not modelled).
V Lower::lds_float_min_max(V p, V data, bool max) {
  const usize pre = cur_;
  const V init = s_.m.load(pre, p);
  const usize lp = s_.m.new_block();
  const usize exit = s_.m.new_block();
  s_.m.terminate(pre, Term::br(lp));
  const bitcode::Ty i32t = s_.t.i32;
  const V old = s_.m.phi(lp, i32t);
  cur_ = lp;
  const V new_ = lds_float_pick(old, data, max);
  const V prev = s_.m.cmpxchg(lp, p, old, new_);
  const V done = s_.m.cmp(lp, pred::kEq, prev, old);
  s_.m.set_phi(old, {{init, pre}, {prev, lp}});
  s_.m.terminate(lp, Term::cond_br(done, exit, lp));
  cur_ = exit;
  return old;
}

// What `ds_max_f32` (`max`) or `ds_min_f32` writes over the dword
// `mem` with `data` (float bits; see `lds_float_min_max`).
V Lower::lds_float_pick(V mem, V data, bool max) {
  const usize c = cur_;
  const auto k = [&](u32 v) { return s_.m.i32_const(v); };
  const V abs_mask = k(0x7FFF'FFFF);
  const V inf = k(0x7F80'0000);
  const V quiet = k(0x40'0000);
  const V zero = k(0);
  const auto nan = [&](V x) {
    const V m = s_.m.bin(c, Bin::And, x, abs_mask);
    return s_.m.cmp(c, pred::kIugt, m, inf);
  };
  const auto snan = [&](V x) {
    const V n = nan(x);
    const V q = s_.m.bin(c, Bin::And, x, quiet);
    const V sig = s_.m.cmp(c, pred::kEq, q, zero);
    return s_.m.bin(c, Bin::And, n, sig);
  };
  // A total order of the numbers as signed integers, -0 below +0:
  // negative floats' magnitude bits reversed.
  const auto key = [&](V x) {
    const V k31 = s_.m.i32_const(31);
    const V sign = s_.m.bin(c, Bin::AShr, x, k31);
    const V flip = s_.m.bin(c, Bin::And, sign, abs_mask);
    return s_.m.bin(c, Bin::Xor, x, flip);
  };
  const V dk = key(data);
  const V mk = key(mem);
  const V take = s_.m.cmp(c, max ? pred::kSgt : pred::kSlt, dk, mk);
  V r = s_.m.select(c, take, data, mem);
  const V dn = nan(data);
  const V mn = nan(mem);
  // One NaN: the number; two quiet NaNs: the data.
  r = s_.m.select(c, mn, data, r);
  const V both = s_.m.bin(c, Bin::And, dn, mn);
  const V t = s_.m.bool_const(true);
  const V not_both = s_.m.bin(c, Bin::Xor, both, t);
  const V only_data = s_.m.bin(c, Bin::And, dn, not_both);
  r = s_.m.select(c, only_data, mem, r);
  // Signalling NaNs win, quieted: the data's first.
  const V qm = s_.m.bin(c, Bin::Or, mem, quiet);
  const V sm = snan(mem);
  r = s_.m.select(c, sm, qm, r);
  const V qd = s_.m.bin(c, Bin::Or, data, quiet);
  const V sd = snan(data);
  return s_.m.select(c, sd, qd, r);
}

}  // namespace larp::shader::emit::lower
