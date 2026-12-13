// The translate driver (port of larp-shader emit/mod.rs: `translate`, `emit`
// and the forms they try). A console vertex, pixel, compute or mesh shader as
// a PC DXIL container (SM 6.6) that host D3D12 accepts. Compute shaders keep
// the console's thread-group size; one that depends on the lane layout
// (cross-lane operations) declares the console's wave size (`WaveSize`), so
// the host device must support it.
//
// Not ported: diagnostics (tracy zones, the tests' WIDENED count).
#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>

#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/by_hash.h"
#include "larp/shader/emit/container.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/lower.h"
#include "larp/shader/emit/rect.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/emit/sites.h"
#include "larp/shader/emit/threading.h"
#include "larp/shader/rule_trace.h"
#include "larp/shader/spill.h"

namespace larp::shader::emit {

namespace {

// The translated program, and the wave size it requires of the host.
using Emitted = std::expected<std::pair<HostShader, std::optional<u32>>, ShaderError>;
using Translated = std::expected<HostShader, ShaderError>;

// Why the last `translate_built` on this thread left its killed lanes leaving at the kill, if
// it did (`live_quads_fell_back`).
thread_local std::optional<ShaderError> fell_back;

// `r.map(|(shader, _)| shader)`
Translated shader_of(Emitted&& r) {
  if (!r) return std::unexpected(r.error());
  return std::move(r->first);
}

// `Err(ShaderError::Unsupported { what, .. })`: its `what`.
std::optional<std::string_view> unsupported_what(const ShaderError& e) {
  if (e.kind != ShaderError::Unsupported) return std::nullopt;
  return e.reason;
}
template <class T>
std::optional<std::string_view> unsupported_what(const std::expected<T, ShaderError>& r) {
  if (r) return std::nullopt;
  return unsupported_what(r.error());
}

// Per-element interpolation modes from a console container's `PSV0` part, keyed by
// `(allocated, row, col, unallocated_kind)`.
using PsvKey = std::tuple<bool, u32, u8, u8>;
std::optional<std::map<PsvKey, u8>> psv_interps(std::span<const u8> d, bool inputs) {
  // (`usize` sums that would overflow: none, as the Rust's `checked_*`)
  const auto add = [](std::optional<usize> a, std::optional<usize> b) -> std::optional<usize> {
    if (!a || !b || *a > ~usize{0} - *b) return std::nullopt;
    return *a + *b;
  };
  const auto mul = [](usize a, usize b) -> std::optional<usize> {
    if (a != 0 && b > ~usize{0} / a) return std::nullopt;
    return a * b;
  };
  const auto word = [&](usize at) -> std::optional<usize> {
    const auto v = ::larp::shader::detail::u32_at(d, at);
    if (!v) return std::nullopt;
    return usize{*v};
  };
  const auto info_sz = word(0);
  if (!info_sz) return std::nullopt;
  if (*info_sz < 36 || 4 + *info_sz > d.size()) return std::nullopt;
  if (4 + 28 >= d.size()) return std::nullopt;
  const usize in_el = d[4 + 28];
  if (4 + 29 >= d.size()) return std::nullopt;
  const usize out_el = d[4 + 29];
  usize pos = 4 + *info_sz;
  const auto res_cnt = word(pos);
  if (!res_cnt) return std::nullopt;
  pos += 4;
  if (*res_cnt > 0) {
    const auto res_sz = word(pos);
    if (!res_sz) return std::nullopt;
    const auto next = add(add(pos, usize{4}), mul(*res_cnt, *res_sz));
    if (!next) return std::nullopt;
    pos = *next;
  }
  const auto str_len = word(pos);
  if (!str_len) return std::nullopt;
  {
    const auto next = add(add(pos, usize{4}), *str_len);
    if (!next) return std::nullopt;
    pos = *next;
  }
  const auto idx_cnt = word(pos);
  if (!idx_cnt) return std::nullopt;
  {
    const auto next = add(add(pos, usize{4}), mul(*idx_cnt, 4));
    if (!next) return std::nullopt;
    pos = *next;
  }
  if (pos >= d.size()) return std::map<PsvKey, u8>{};
  const auto el_sz = word(pos);
  if (!el_sz) return std::nullopt;
  pos += 4;
  if (*el_sz < 14) return std::nullopt;
  const usize start = inputs ? 0 : in_el;
  const usize count = inputs ? in_el : out_el;
  const usize end = start + count;  // (two bytes: no overflow)
  const auto last = add(pos, mul(end, *el_sz));
  if (!last || *last > d.size()) return std::nullopt;
  std::map<PsvKey, u8> out;
  for (usize k = start; k < end; ++k) {
    const std::span<const u8> e = d.subspan(pos + k * *el_sz, *el_sz);
    const bool alloc = (e[10] >> 6 & 1) != 0;
    const PsvKey key = alloc ? PsvKey{true, u32{e[9]}, static_cast<u8>((e[10] >> 4) & 3), u8{0}}
                             : PsvKey{false, u32{0}, u8{0}, e[11]};
    out.insert_or_assign(key, e[13]);
  }
  return out;
}

// The translated program, and the wave size it requires of the host.
Emitted emit_program(const Container& c, const NativeProgram& native, const ir::Program& p,
                     const structure::Structured& st, const io::Io& io, const resource::Resources& res) {
  const auto sig = [&](FourCC f) -> std::expected<std::vector<container::SigElement>, ShaderError> {
    const Part* part = c.part(f);
    if (part) return signature(part->data);
    return std::vector<container::SigElement>{};
  };
  const bool pixel = native.stage == HwStage::Ps;
  auto inputs_r = sig(fourcc::kIsg1);
  if (!inputs_r) return std::unexpected(inputs_r.error());
  std::vector<container::SigElement> inputs = std::move(*inputs_r);
  auto outputs_r = sig(fourcc::kOsg1);
  if (!outputs_r) return std::unexpected(outputs_r.error());
  std::vector<container::SigElement> outputs = std::move(*outputs_r);
  // Interpolation as the console container's PSV0 declares it, falling back to DXC's
  // defaults when no PSV0 is present; pixel inputs that are read also get the mode their
  // barycentrics say.
  std::optional<std::map<PsvKey, u8>> psv_modes;
  if (const Part* psv = c.part(fourcc::kPsv0)) psv_modes = psv_interps(psv->data, pixel);
  for (container::SigElement& e : pixel ? inputs : outputs) {
    std::optional<u8> from_psv;
    if (psv_modes) {
      const PsvKey key = e.row ? PsvKey{true, *e.row, e.col, u8{0}} : PsvKey{false, u32{0}, u8{0}, e.kind};
      const auto it = psv_modes->find(key);
      if (it != psv_modes->end() && it->second != 0) from_psv = it->second;
    }
    if (from_psv) {
      e.interp = *from_psv;
    } else if (e.kind == 3) {
      e.interp = 4;
    } else if (e.kind == 13) {
      // Constant, as DXC declares it (the AMD compiler crashed on a front face without a mode).
      e.interp = 1;
    } else if (e.kind == 28) {
      // Until a read says which mode (`lower`).
      e.interp = 2;
    } else if ((e.kind == 0 || e.kind == 6 || e.kind == 7) && e.comp == 9) {
      e.interp = 2;
    } else if (e.kind == 0) {
      e.interp = 1;
    } else {
      e.interp = 0;
    }
  }
  // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL wants the
  // position centroid (or per sample), as DXC declares it then.
  if (pixel && std::ranges::any_of(outputs, [](const auto& e) { return e.kind == 18 || e.kind == 19; })) {
    for (container::SigElement& e : inputs) {
      if (e.kind != 3) continue;
      if (!(e.interp == 5 || e.interp == 7)) e.interp = 5;
    }
  }
  // Per-primitive outputs are constant. The console never exports a primitive id or cull
  // flag a mesh shader writes (it culls with the primitive export), so those rows are left
  // out.
  auto prims_r = sig(fourcc::kPsg1);
  if (!prims_r) return std::unexpected(prims_r.error());
  std::vector<container::SigElement> prims = std::move(*prims_r);
  std::erase_if(prims, [](const auto& e) { return e.kind == 10 || e.kind == 30; });
  for (container::SigElement& e : prims) e.interp = 1;
  // A mesh group's id arrives multiplied by max(threads, vertices, primitives) (the code
  // divides by that); the thread count is in PSV0 from runtime info version 2 on.
  // shortcut: older containers fall back to the group's lane count, right when the HLSL
  // group fills its waves (the title's do).
  u32 mesh_stride = 0;
  if (const MeshIo* ms = std::get_if<MeshIo>(&native.io)) {
    std::optional<u32> threads;
    if (const Part* psv = c.part(fourcc::kPsv0)) {
      const auto n = ::larp::shader::detail::u32_at(psv->data, 0);
      if (n && *n >= 48) {
        const auto t = ::larp::shader::detail::u32_at(psv->data, 4 + 36);
        if (t) threads = *t;
      }
    }
    mesh_stride = threads ? std::max({*threads, ms->max_vertices, ms->max_primitives}) : ms->threads;
  }
  const lower::Parts parts{
      .native = native,
      .p = p,
      .st = st,
      .io = io,
      .res = res,
      .inputs = std::move(inputs),
      .outputs = std::move(outputs),
      .prims = std::move(prims),
      .mesh_stride = mesh_stride,
  };
  auto lowered = lower::with_idle_lds_reads(by_hash::idle_lds_reads(c), [&] { return lower::lower(parts); });
  if (!lowered) return std::unexpected(lowered.error());
  lower::Lowered& l = *lowered;
  const std::optional<u32> wave_size = l.wave_size;
  HostShader shader;
  shader.stage = native.stage;
  shader.dxil = std::move(l.dxil);
  shader.user_data = std::move(l.user_data);
  shader.static_samplers.reserve(l.samplers.size());
  for (usize n = 0; n < l.samplers.size(); ++n) {
    StaticSampler s = StaticSampler::from_words(l.samplers[n]);
    // (the Rust's release shift: the amount modulo 64)
    if ((l.cmp_samplers >> (n & 63) & 1) != 0) s.filter |= 0x80;
    shader.static_samplers.push_back(s);
  }
  shader.samplers = std::move(l.samplers);
  shader.root_cbvs = std::move(l.root_cbvs);
  shader.table_cbvs = std::move(l.table_cbvs);
  shader.root_srvs = std::move(l.root_srvs);
  shader.root_uavs = std::move(l.root_uavs);
  shader.root_indexed_views = res.root_indexed_views;
  shader.half_views = std::move(l.half_views);
  shader.half_accesses = l.half_accesses;
  shader.lds_meetings = l.lds_meetings;
  shader.constant_reads = std::move(l.constant_reads);
  shader.slot_views = std::move(l.slot_views);
  return std::pair{std::move(shader), wave_size};
}

// The caller's structure, IO and resources of a program.
struct First {
  const structure::Structured* st;
  const io::Io* io;
  const resource::Resources* res;
};

// `widen`, with the branches of `initial_wide` wide from the first round on. `first`: the
// caller's structure, IO and resources of `p` (`structure(p)`, no branch wide), taken for the
// first round when it has none wide rather than made again.
Emitted widen_with(const Container& c, const NativeProgram& native, const ir::Program& p, bool per_lane_resources,
                   std::vector<usize> initial_wide, std::optional<First> first) {
  const ShaderError kNot =
      ShaderError::unsupported(0, "wave-wide branches in a thread group of several console waves");
  if (const ComputeIo* cs = std::get_if<ComputeIo>(&native.io)) {
    // (a program whose waves are the host's meets no one: no barrier, any group)
    if (!(native.wave64 && host_uses_wave32())) {
    } else if (cs->threads[0] * cs->threads[1] * cs->threads[2] == 64) {
    } else {
      return std::unexpected(kNot);
    }
  } else {
    return std::unexpected(kNot);
  }
  std::set<usize> wide(initial_wide.begin(), initial_wide.end());
  std::optional<resource::Resources> per_lane;
  if (per_lane_resources) {
    const auto st = structure::structure(p);
    if (!st) return std::unexpected(st.error());
    auto tracked = resource::track(p, native.layout, native.stage, &*st);
    if (!tracked) return std::unexpected(tracked.error());
    per_lane = std::move(*tracked);
  }
  // (a first round with no branch wide is `structure(p)`: the caller's, when it has it)
  if (!(!per_lane_resources && wide.empty())) first.reset();
  for (;;) {
    std::optional<structure::Structured> made_st;
    std::optional<io::Io> made_io;
    std::optional<resource::Resources> tracked;
    const structure::Structured* st = nullptr;
    const io::Io* io = nullptr;
    const resource::Resources* res = nullptr;
    if (first) {
      st = first->st;
      io = first->io;
      res = first->res;
      first.reset();
    } else {
      auto s = structure::structure_wide(p, wide);
      if (!s) return std::unexpected(s.error());
      made_st = std::move(*s);
      auto i = io::raise(p, native);
      if (!i) return std::unexpected(i.error());
      made_io = std::move(*i);
      if (per_lane) {
        res = &*per_lane;
      } else {
        auto t = resource::track(p, native.layout, native.stage, &*made_st);
        if (!t) return std::unexpected(t.error());
        tracked = std::move(*t);
        res = &*tracked;
      }
      st = &*made_st;
      io = &*made_io;
    }
    (void)lower::take_needs();
    Emitted r = emit_program(c, native, p, *st, *io, *res);
    const std::vector<usize> needs = lower::take_needs();
    // (or translated for 64-lane waves still: shared memory read and written where not
    // every lane runs, whose blocks the lowering names too)
    const auto what = unsupported_what(r);
    const bool stuck = (what && (lower::needs_every_lane(*what) || (*what == lower::kLaneMask && !needs.empty()))) ||
                       (r && r->second == std::optional<u32>(64) && !needs.empty());
    if (!stuck) {
      // The console-wave form (`lower::with_made`) gives every thread the console wave's
      // scalars only if none written where some lanes run is read where the others run too
      // (a thread that skipped the writer would hold another value): refused otherwise.
      if (lower::made_on() && r) {
        const auto escapes = lower::scalar_escapes(p, *st);
        if (!escapes || !escapes->empty()) {
          return std::unexpected(ShaderError::unsupported(
              0, "a scalar written where some lanes run, read where the others run"));
        }
      }
      return r;
    }
    std::vector<usize> more;
    if (auto around = lower::branches_around_of(p, *st, *res, needs)) {
      for (const usize b : *around) {
        if (!wide.contains(b)) more.push_back(b);
      }
    }
    if (more.empty()) return r;
    wide.insert(more.begin(), more.end());
  }
}

// `p` (a console wave64 compute program on a host of 32-lane waves) with the per-lane
// branches around its cross-lane code taken wave-wide (`structure::structure_wide`): the
// lowering names the blocks where the two host waves must meet and could not
// (`lower::take_needs`), the branches whose regions hold them are widened, and so on until
// it translates or a branch cannot be widened. Only where a thread group is one console
// wave: with several, the waves of a group would decide differently and a barrier inside
// such a branch would wait for threads that never come.
//
// `per_lane_resources`: the resources are tracked on the per-lane form of the program
// instead of the widened one. A waterfall loop is proven on what a lane knows where it
// enters the loop (`resource::track`); inside a widened branch a lane knows nothing of its
// own EXEC bit, the proof fails, and the loop's first-lane read would be exchanged between
// the host waves inside a loop each lane leaves on its own. The loop is the same console
// code either way: a lane in EXEC is served on the pass that reads its own value, and a
// lane outside EXEC (which the per-lane form does not bring there) has every instruction of
// the loop masked off and leaves after one pass.
Emitted widen(const Container& c, const NativeProgram& native, const ir::Program& p, bool per_lane_resources,
              std::optional<First> first) {
  return widen_with(c, native, p, per_lane_resources, {}, first);
}

// A console wave64 compute program for a host of 32-lane waves, exact and without a group
// barrier in its body: the program as the console runs it, each host thread running two
// console lanes.
//
// Every branch on a lane mask is taken by the whole wave (`structure::structure_wide` with
// all of them), so the lanes of a wave stay together from the first instruction to the last
// as on the console, EXEC is a guard on each vector instruction, and a scalar register
// holds the wave's one value. Lowered as for a host of 64-lane waves, that is the console's
// program lane for lane. `with_lane_pairs` then gives each host thread lanes `n` and
// `n + 32` of a console wave: a host wave of 32 holds all 64, and a ballot, a reduction, a
// first-lane read is the console wave's without anything crossing between host waves.
//
// For a thread group of whole console waves that uses no group memory (the console waves of
// a group then share nothing; each is a host wave of the group's `threads / 2` host
// threads).
Emitted lane_pairs(const Container& c, const NativeProgram& native, const ir::Program& p) {
  const auto per_lane = structure::structure(p);
  if (!per_lane) return std::unexpected(per_lane.error());
  std::set<usize> wide;
  for (usize b = 0; b < p.blocks.size(); ++b) {
    if (b < per_lane->wave_any.size() && per_lane->wave_any[b].has_value()) wide.insert(b);
  }
  const auto st = structure::structure_wide(p, wide);
  if (!st) return std::unexpected(st.error());
  const auto io = io::raise(p, native);
  if (!io) return std::unexpected(io.error());
  const auto res = resource::track(p, native.layout, native.stage, &*st);
  if (!res) return std::unexpected(res.error());
  (void)lower::take_needs();
  Emitted r = with_lane_pairs([&] { return emit_program(c, native, p, *st, *io, *res); });
  (void)lower::take_needs();
  return r;
}

// A program in another form, with its structure, IO and resources.
struct Form {
  ir::Program p;
  structure::Structured st;
  io::Io io;
  resource::Resources res;
};

// `emit`: the forms tried.
Translated emit_forms(const Container& c, const NativeProgram& native, const ir::Program& p,
                      const structure::Structured& st, const io::Io& io, const resource::Resources& res) {
  // (what an earlier program's lowering on this thread left behind)
  (void)lower::take_needs();
  (void)lower::take_live_quads();
  // the rules of this one program, for every form of it tried below
  const by_hash::Entered rules_entered(by_hash::rules(c));
  const by_hash::EnteredHash hash_entered(by_hash::hash(c));
  // and its lowering details by its own hash (`by_hash::Lowering`)
  const by_hash::EnteredLowering lowering_entered(by_hash::lowering(c));
  // A program named in by_hash: each host wave as a wave of its own, where its wave-wide
  // values are the allocation idiom's (`lower::wave_local`), before the form that has the
  // two host waves exchange them.
  if (by_hash::rule(c) == std::optional(by_hash::Rule::LocalWaves) && native.stage == HwStage::Cs &&
      native.wave64 && host_uses_wave32() && !lower::wave_local(p, st).has_value()) {
    Emitted local = lower::with_local_waves([&] { return emit_program(c, native, p, st, io, res); });
    if (local && local->second != std::optional<u32>(64)) return shader_of(std::move(local));
  }
  Emitted original = emit_program(c, native, p, st, io, res);
  // A console wave64 compute program on a host of 32-lane waves that still needs 64 lanes,
  // or whose cross-lane code sits where not every lane runs: once more with its early-outs
  // left out (`ir::without_early_outs`), which is what usually keeps the whole body from
  // being a block every lane runs.
  const auto original_what = unsupported_what(original);
  const bool stuck = original ? original->second == std::optional<u32>(64)
                              : (original_what ? lower::needs_every_lane(*original_what) : false);
  // (a mask with lanes elsewhere is only helped by the exact forms: not by each half-wave
  // on its own)
  const bool exact_only = original_what && *original_what == lower::kMaskElsewhere;
  const auto form = [&](std::optional<ir::Program> p) -> std::unique_ptr<Form> {
    if (!p) return nullptr;
    auto f = std::make_unique<Form>();
    f->p = std::move(*p);
    auto st = structure::structure(f->p);
    if (!st) return nullptr;
    f->st = std::move(*st);
    auto io = io::raise(f->p, native);
    if (!io) return nullptr;
    f->io = std::move(*io);
    auto res = resource::track(f->p, native.layout, native.stage, &f->st);
    if (!res) return nullptr;
    f->res = std::move(*res);
    return f;
  };
  // A native 64-lane wave can encounter the same EXECZ early return as
  // two 32-lane waves. A wrapper may report NVIDIA even when the device
  // supports 64 lanes. Keep the original refusal unless the retried form
  // proves every lane participates and actually emits a full wave.
  if (native.stage == HwStage::Cs && native.wave64 && original_what &&
      *original_what == "a wave sum of 16-bit floats where not every lane runs" && !host_uses_wave32() &&
      (host_amd() || nvidia_wave64(host_vendor(), host_max_wave()))) {
    if (auto full = form(ir::without_early_outs(p))) {
      Emitted again = emit_program(c, native, full->p, full->st, full->io, full->res);
      if (again && again->second == std::optional<u32>(64)) return shader_of(std::move(again));
    }
  }
  if (stuck && native.stage == HwStage::Cs && native.wave64 && host_uses_wave32()) {
    const auto done = [](const Emitted& r) { return r && r->second != std::optional<u32>(64); };
    // A program named in by_hash: as the console runs it, two console lanes to a host
    // thread (`lane_pairs`).
    if (by_hash::rule(c) == std::optional(by_hash::Rule::LanePairs)) {
      Emitted paired = lane_pairs(c, native, p);
      if (done(paired)) return shader_of(std::move(paired));
    }
    // Each host wave as a wave of its own (`lower::with_local_waves`), for programs still
    // stopped where not every lane runs. Where the wave operations are the allocation idiom
    // (`lower::wave_local`) that is exact. Other programs are taken the same way last of
    // all, each half-wave giving its own results (approximate: a tile-wide result becomes
    // two half-tile ones).
    const auto idiom = [](const ir::Program& p, const structure::Structured& st) {
      return !lower::wave_local(p, st).has_value();
    };
    // A program named in by_hash: as the console runs it. No skip is left out (a lane the
    // console keeps out of a region stays out of it), the per-lane branches around its
    // cross-lane code are the whole wave's (`widen`), and the two host waves exchange there.
    if (by_hash::rule(c) == std::optional(by_hash::Rule::WaveWide)) {
      Emitted again = widen(c, native, p, false, First{&st, &io, &res});
      if (done(again)) return shader_of(std::move(again));
    }
    // A program named in by_hash: as the console runs it. No skip is left out (a lane the
    // console keeps out of a region stays out of it), the per-lane branches around its
    // cross-lane code are the whole wave's (`widen`), the two host waves exchange there, and
    // first-lane reads of values made of scalars need no exchange (`lower::with_made`).
    if (by_hash::rule(c) == std::optional(by_hash::Rule::WaveWideMade)) {
      Emitted again = lower::with_made([&] { return widen(c, native, p, false, First{&st, &io, &res}); });
      if (done(again)) return shader_of(std::move(again));
    }
    std::array<std::unique_ptr<Form>, 2> forms;
    forms[0] = form(ir::without_early_outs(p));
    forms[1] = form(ir::without_skips(p, false));
    for (const auto& f : forms) {
      if (f) {
        Emitted again = emit_program(c, native, f->p, f->st, f->io, f->res);
        if (done(again)) return shader_of(std::move(again));
      }
    }
    // The form with every skip left out that the code after it cannot see
    // (`ir::without_skips`): made where it is first tried (below), taken again last.
    std::optional<std::unique_ptr<Form>> deep;
    // exact first: each host wave on its own where that is exact (the idiom, every form; no
    // barriers), then the other exact forms; then approximate
    for (const bool exact : {true, false}) {
      if (!exact) {
        // Before anything approximate, the exact forms that cost group barriers. Every skip
        // left out that the code after it cannot see (`ir::without_skips`, `deep`): most of
        // the body is then code every lane runs, where the two host waves can exchange.
        if (!deep) deep = form(ir::without_skips(p, true));
        if (const Form* f = deep->get()) {
          Emitted again = emit_program(c, native, f->p, f->st, f->io, f->res);
          if (done(again)) return shader_of(std::move(again));
        }
        // A program named in by_hash: as the console runs it. The branches around its
        // wave-wide values are taken by the whole console wave (`widen`, on the program as
        // it is: no skip is left out, so a wave with no lane left for a region stays out of
        // it as on the console), and the two host waves exchange those values there.
        if (by_hash::rule(c) == std::optional(by_hash::Rule::ConsoleBranches)) {
          Emitted again =
              lower::with_console_branches([&] { return widen(c, native, p, true, std::nullopt); });
          if (done(again)) return shader_of(std::move(again));
        }
      }
      if (exact_only) continue;
      // The program as it is before its other forms: a host wave on its own may leave at an
      // early-out as the console's wave does, so nothing is gained by leaving the early-outs
      // out, and without them the lanes and groups the console drops after a few loads walk
      // every loop on whatever their records hold (counts and offsets read from the heap, in
      // loops nested three deep).
      if (idiom(p, st) == exact) {
        Emitted local = lower::with_local_waves([&] { return emit_program(c, native, p, st, io, res); });
        if (done(local)) return shader_of(std::move(local));
      }
      for (const auto& f : forms) {
        if (f && idiom(f->p, f->st) == exact) {
          Emitted local =
              lower::with_local_waves([&] { return emit_program(c, native, f->p, f->st, f->io, f->res); });
          if (done(local)) return shader_of(std::move(local));
        }
      }
    }
    if (!exact_only) {
      // Last: every mask and lane read per host wave.
      for (const auto& f : forms) {
        if (f) {
          Emitted local =
              lower::with_local_waves_any([&] { return emit_program(c, native, f->p, f->st, f->io, f->res); });
          if (done(local)) return shader_of(std::move(local));
        }
      }
      Emitted local = lower::with_local_waves_any([&] { return emit_program(c, native, p, st, io, res); });
      if (done(local)) return shader_of(std::move(local));
    }
    // Last of all: the per-lane branches around the places still stopped taken as the
    // console takes them, by the whole wave at once (`widen`), at two group barriers per
    // such branch, for a program every other form left at 64 lanes. It comes after every
    // other form because it puts group barriers inside branches and loops, and four runs
    // lost the card in a submission of two programs that had just moved to it; those
    // programs are taken by an earlier form and never get here. A program left at 64 lanes
    // is refused by a host of 32-lane waves (its pipeline fails, E_INVALIDARG), so it never
    // runs either way.
    if (!deep) deep = form(ir::without_skips(p, true));
    const std::array<const ir::Program*, 4> bases = {
        deep->get() ? &deep->get()->p : nullptr,
        forms[1] ? &forms[1]->p : nullptr,
        forms[0] ? &forms[0]->p : nullptr,
        &p,
    };
    for (const ir::Program* base : bases) {
      if (!base) continue;
      const std::optional<First> first = base == &p ? std::optional(First{&st, &io, &res}) : std::nullopt;
      Emitted again = widen(c, native, *base, false, first);
      if (done(again)) return shader_of(std::move(again));
      break;
    }
    // Still at 64 lanes: the host refuses the pipeline (E_INVALIDARG) and the program never
    // runs. Once more without the cautious half of the stall guard of `ir::without_skips`
    // (a skip kept in front of any region that reads lanes and has a loop; one in front of a
    // loop that provably never ends for an empty wave stays): with it some programs keep the
    // skip in front of a thread-0 prefix sum over the group's waves, whose two loops are
    // bounded by scalar counters and end on any wave, and a host of 32-lane waves refused
    // them.
    if (original && original->second == std::optional<u32>(64)) {
      if (ir::stall_guard_off()) {
        ir::note_still_wide();
      } else {
        auto [again, wide] = ir::without_stall_guard([&] { return emit_forms(c, native, p, st, io, res); });
        if (again && !wide) return std::move(again);
      }
    }
  }
  // SCC of a mask operation joined with a scalar test behind a per-lane skip (the 32-lane
  // trace programs), or a scalar descriptor joined there (`Lower::split_join`): right once
  // the wave takes that skip together (`widen`; the lowering has named the skipped blocks).
  if (native.stage == HwStage::Cs && original_what && *original_what == lower::kLaneMask) {
    const std::vector<usize> initial_needs = lower::take_needs();
    std::vector<usize> initial_wide;
    if (!initial_needs.empty()) {
      if (auto around = lower::branches_around_of(p, st, res, initial_needs)) initial_wide = std::move(*around);
    }
    Emitted again = widen_with(c, native, p, false, std::move(initial_wide), First{&st, &io, &res});
    if (again) {
      original = std::move(again);
    } else {
      // (a descriptor joined after a per-lane skip: each lane's own, non-uniform, rather
      // than no translation)
      original = lower::with_split_joins([&] { return emit_program(c, native, p, st, io, res); });
    }
  }
  Translated result = shader_of(std::move(original));
  // Retry unsupported programs only. Threading can separate an unknown register value from
  // its apparent use on a mutually exclusive path.
  if (!(!result && result.error().kind == ShaderError::Unsupported)) return result;
  const auto edges = threading::constant_edges(p, st);
  // (none: the Rust indexes out of range and panics)
  if (!edges) return std::unexpected(ShaderError::unsupported(0, lower::kPanicked));
  if (edges->empty()) return result;
  const auto threaded = ir::thread_edges(p, *edges);
  if (!threaded) return std::unexpected(threaded.error());
  const auto st2 = structure::structure(*threaded);
  if (!st2) return std::unexpected(st2.error());
  const auto io2 = io::raise(*threaded, native);
  if (!io2) return std::unexpected(io2.error());
  const auto res2 = resource::track(*threaded, native.layout, native.stage, &*st2);
  if (!res2) return std::unexpected(res2.error());
  Emitted r = emit_program(c, native, *threaded, *st2, *io2, *res2);
  // (a descriptor joined after a per-lane skip, as above: each lane's own rather than no
  // translation)
  if (const auto what = unsupported_what(r); what && *what == lower::kLaneMask) {
    r = lower::with_split_joins([&] { return emit_program(c, native, *threaded, *st2, *io2, *res2); });
  }
  return shader_of(std::move(r));
}

// `translate_built` of one structurisation.
Translated translate_structured(const Container& c, const NativeProgram& native, const ir::Program& p) {
  // Structurisation first: tracing per-lane descriptors needs it (its failure is reported
  // after the earlier stages').
  const auto st = structure::structure(p);
  const auto res = resource::track(p, native.layout, native.stage, st ? &*st : nullptr);
  if (!res) return std::unexpected(res.error());
  const auto io = io::raise(p, native);
  if (!io) return std::unexpected(io.error());
  if (!st) return std::unexpected(st.error());
  return emit(c, native, p, *st, *io, *res);
}

// `translate` of the program built. A pixel program whose killed lanes go on with their quad
// (`structure::live_quad_sources`) and does not translate so is translated with them leaving
// at the kill (`structure::without_live_quads`), as before they went on.
Translated translate_built(const Container& c, const NativeProgram& native, const ir::Program& p) {
  fell_back.reset();
  const auto early = [&] {
    return structure::without_live_quads([&] { return translate_structured(c, native, p); });
  };
  // Whole-quad mode is a pixel program's. Explicit requests use the existing
  // fallback directly, without touching the independent sample-mask variant.
  if (native.stage != HwStage::Ps) return early();
  const auto& selected = no_live_quads();
  if (selected.all || (!selected.named.empty() && selected.takes(by_hash::hash(c)))) return early();
  Translated r = translate_structured(c, native, p);
  if (!r && !structure::live_quad_sources(p).empty()) {
    fell_back = r.error();
    return early();
  }
  return r;
}

}  // namespace

std::expected<HostShader, ShaderError> translate(std::span<const u8> container) {
  const auto c = Container::parse(container);
  if (!c) return std::unexpected(c.error());
  const auto native = translated_program(*c);
  if (!native) return std::unexpected(native.error());
  const auto p = spill::build(*native);
  if (!p) return std::unexpected(p.error());
  // Host ray queries in place of listed structure walks (sites); as before if that form does
  // not translate.
  if (const auto q = sites::substituted(*c, *native, *p)) {
    Translated shader = translate_built(*c, *native, *q);
    if (shader) return shader;
    sites::note(by_hash::hash(*c), "translated with its walks: " + shader.error().message());
  }
  Translated result = translate_built(*c, *native, *p);
  // A parked 64-bit mask split into scalar moves can force a numeric
  // ballot in a divergent region. Retry only after the original forms
  // refused it, with the same host policy as the native wave64 sum.
  if (!result && unsupported_what(result) == lower::kMaskElsewhere && native->stage == HwStage::Cs &&
      native->wave64 && !host_uses_wave32() && (host_amd() || nvidia_wave64(host_vendor(), host_max_wave()))) {
    auto paired = spill::build(*native, true);
    if (paired && *paired != *p) {
      Translated retry = translate_built(*c, *native, *paired);
      if (retry) return retry;
    }
  }
  return result;
}

std::expected<HostShader, ShaderError> translate_quad_masked(std::span<const u8> container) {
  trace::record_rule(trace::RuleId::QuadMaskPs);
  return lower::with_quad_mask([&] { return translate(container); });
}

std::expected<HostShader, ShaderError> quad_mask_ps(std::span<const u8> first) {
  trace::record_rule(trace::RuleId::QuadMaskPs);
  const auto c = Container::parse(first);
  if (!c) return std::unexpected(c.error());
  std::vector<container::SigElement> outputs;
  if (const Part* part = c->part(fourcc::kOsg1)) {
    auto sig = signature(part->data);
    if (!sig) return std::unexpected(sig.error());
    outputs = std::move(*sig);
  }
  const auto found = std::ranges::find_if(outputs, [](const auto& e) { return e.kind == 3; });
  if (found == outputs.end()) return std::unexpected(ShaderError::malformed("a first stage that writes no position"));
  container::SigElement position = std::move(*found);
  position.interp = 4;
  position.usage = 0;
  shader::Shader s(true);
  s.inputs = {std::move(position)};
  const usize b = s.entry;
  const bitcode::V h = s.user_data_handle();
  s.user_data = 1;
  const bitcode::V row = s.m.i32_const(0);
  const bitcode::V r = s.op(b, "cbufferLoadLegacy.i32", bitcode::Attr::ReadOnly, s.t.cbuf_ret, 59, {h, row});
  const bitcode::V mask = s.m.extract(b, r, 0);
  s.kill_by_quad_mask(b, 0, mask);
  s.m.terminate(b, bitcode::Term::ret());
  HostShader out;
  out.stage = HwStage::Ps;
  out.dxil = s.finish();
  out.user_data = {UserData{.index = 0, .slot = 0, .root = static_cast<RootType>(shader::kUserQuadMask), .dword = 0}};
  return out;
}

std::optional<ShaderError> live_quads_fell_back() { return std::exchange(fell_back, std::nullopt); }

std::array<u32, 2> live_quads_lowered() { return lower::take_live_quads(); }

usize live_quad_kills(std::span<const u8> container) {
  const auto c = Container::parse(container);
  if (!c) return 0;
  const auto native = translated_program(*c);
  if (!native) return 0;
  if (native->stage != HwStage::Ps) return 0;
  const auto p = spill::build(*native);
  if (!p) return 0;
  const std::set<ir::Value> sources = structure::live_quad_sources(*p);
  // (the Rust's set is only looked up)
  std::set<ir::Value> read;
  for (const ir::Block& b : p->blocks) {
    for (const ir::Inst& i : b.insts) {
      if (!i.name().starts_with("s_cbranch_scc")) continue;
      if (const auto v = i.read(ir::Reg::scc())) read.insert(*v);
    }
  }
  usize count = 0;
  for (const ir::Block& b : p->blocks) {
    for (const ir::Inst& i : b.insts) {
      const auto scc = i.write(ir::Reg::scc());
      if (!(scc && read.contains(*scc))) continue;
      if (std::ranges::any_of(i.writes, [&](const auto& w) { return w.first.is_s() && sources.contains(w.second); }))
        ++count;
    }
  }
  return count;
}

std::array<usize, 3> lane_reads(std::span<const u8> container) {
  const auto c = Container::parse(container);
  if (!c) return {};
  const auto native = translated_program(*c);
  if (!native) return {};
  const auto p = spill::build(*native);
  if (!p) return {};
  return lower::lane_reads(*p, native->stage, native->wave64);
}

std::expected<HostShader, ShaderError> emit(const Container& c, const NativeProgram& native, const ir::Program& p,
                                            const structure::Structured& st, const io::Io& io,
                                            const resource::Resources& res) {
  return ir::with_gone(by_hash::stripped_gone(c), [&] {
    Translated r = emit_forms(c, native, p, st, io, res);
    // A descriptor only measured: once more with eight-dword loads taken for 2D images
    // (`lower::with_measured_descriptors`).
    if (const auto what = unsupported_what(r); what && *what == lower::kOnlyData) {
      return lower::with_measured_descriptors([&] { return emit_forms(c, native, p, st, io, res); });
    }
    return r;
  });
}

}  // namespace larp::shader::emit
