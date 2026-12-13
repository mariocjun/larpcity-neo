// The synthetic instructions of emit/sites as inline DXIL ray queries
// (`AllocateRayQuery`, `TraceRayInline`, `Proceed`, `CommittedStatus`), and the counting
// of the sites with a candidate body (diagnostics builds). Port of larp-shader
// emit/rayquery.rs.
//
// The query of a site without a candidate body, under the instruction's lane guard:
//
//   ray valid (no NaN among t min, t max, origin, direction; t min <= t max):
//       q = AllocateRayQuery(flags); TraceRayInline(q, structure, flags, mask, ray)
//       while Proceed(q) {}      (triangles only, all opaque: no candidate to look at)
//       hit = CommittedStatus(q) == triangle
//       t = CommittedRayT(q)    (when an output gives it)
//   else: a miss
//
// A site with a candidate body is a loop the program's own control flow makes
// (sites' substitution); each synthetic instruction of it does one step, under its
// lane guard:
//
//   E (Trace):          q = AllocateRayQuery(flags); traced = guard and ray valid;
//                       where traced: TraceRayInline(q, ...)
//   P (Proceed):        flag = traced and Proceed(q)        (in every lane)
//   P' (Candidate):     candidate registers and fields from q's candidate getters -> C
//   J (Commit):         where the decision register holds a commit value:
//                       CommitNonOpaqueTriangleHit(q)        -> P
//   X' (Committed):     outputs and committed fields from q's committed getters, the
//                       outputs' values at E where it missed -> X
#include <algorithm>
#include <bit>
#include <cmath>

#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/rayquery.h"
#include "lower_impl.h"

namespace larp::shader::emit::lower {

using sites::Kind;
using sites::Meaning;
using sites::Synthetic;

// A synthetic instruction of `sites`.
void Lower::synthetic(const ir::Inst& inst, usize b, usize i, Synthetic s) {
  trace::record_rule(trace::RuleId::LowerBvhRayQuery);
  const sites::Site& site = some_or(sites::site(s.site), "a ray-query site not in the table");
  switch (s.kind) {
    case Kind::Init: {
      V zero = s_.m.i32_const(0);
      for (u8 k = 0; k < sites::kSpares; ++k) {
        write_placed(inst, ir::Reg::v(static_cast<u8>(s.spare + k)), zero, std::nullopt);
      }
      return;
    }
    case Kind::Query: {
      std::optional<V> guard = this->guard(b, i);
      Traced q = ray_query(inst, s, site, guard);
      for (const sites::Output& o : site.outputs) {
        V v = output(inst, o.reg, o.meaning, q.hit, q.t);
        write_placed(inst, ir::Reg::v(o.reg), v, guard);
      }
      return;
    }
    case Kind::Trace: return ray_trace(inst, b, i, s, site);
    case Kind::Proceed: return ray_proceed(inst, s);
    case Kind::Candidate: return ray_candidate(inst, b, i, s, site);
    case Kind::Commit: return ray_commit(inst, b, i, s, site);
    case Kind::Committed: return ray_committed(inst, b, i, s, site);
  }
  panic("a synthetic instruction of no kind");
}

// The value of output `reg` with this meaning after the query: `hit` and the committed
// t (when the site gives it), the register's value at E read from `inst`.
V Lower::output(const ir::Inst& inst, u8 reg, Meaning meaning, V hit, std::optional<V> t) {
  V one = s_.m.i32_const(1);
  V zero = s_.m.i32_const(0);
  switch (meaning) {
    case Meaning::Hit: return s_.m.select(cur_, hit, one, zero);
    case Meaning::Zero: return zero;
    case Meaning::CommittedTOrEntry: {
      ir::Value entry_v = some_or(inst.read(ir::Reg::v(reg)), "an unread committed-t output");
      V entry = i32_of(entry_v);
      V tf = some_or(t, "a committed-t output without the query's t");
      V ti = as_int(tf);
      return s_.m.select(cur_, hit, ti, entry);
    }
    default: fail("an output a query without a candidate body cannot give");
  }
}

// A triangle hit alone may read CommittedRayT on Intel Xe2. A status-only
// query needs no split. Preserve the original unguarded instruction order.
detail::RayAnswers detail::ray_result(Shader& s, usize start, usize done, usize join, V rq, V hit, V fls, V no_t,
                                      bool needs_t, bool guarded) {
  const bool split = needs_t && guarded;
  const V yes = split ? s.m.bool_const(true) : hit;
  const usize read = split ? s.m.new_block() : done;
  if (split) s.m.terminate(done, Term::cond_br(hit, read, join));
  std::optional<V> t;
  if (needs_t) t = s.op(read, "rayQuery_StateScalar.f32", Attr::ReadOnly, s.t.f32, 200, {rq});
  s.m.terminate(read, Term::br(join));
  const auto merge = [&](V value, V miss) {
    const V phi = s.m.phi(join, s.m.type_of(miss));
    if (split)
      s.m.set_phi(phi, {{value, read}, {miss, done}, {miss, start}});
    else
      s.m.set_phi(phi, {{value, done}, {miss, start}});
    return phi;
  };
  RayAnswers values{{merge(yes, fls), fls}};
  if (t) values.push_back({merge(*t, no_t), no_t});
  return values;
}

// The query of site `s` in the lanes `guard` lets through (`Traced`). Ends in a block
// of its own (`cur_`).
Traced Lower::ray_query(const ir::Inst& inst, Synthetic s, const sites::Site& site, std::optional<V> guard) {
  SiteRay r = site_ray(inst, s, site);
  V handle = r.handle, tmax = r.tmax, tmin = r.tmin;
  std::array<V, 3> origin = r.origin, direction = r.direction;
  auto i1 = s_.t.i1;
  auto i32t = s_.t.i32;
  V fls = s_.m.bool_const(false);
  V no_t = s_.m.f32_const(0);
  auto gate = begin_guarded(guard);
  usize c = cur_;
  const auto [valid, clamped] = ray_valid(tmin, r.clamp_tmin, tmax, origin, direction);
  tmin = clamped;
  usize trace = s_.m.new_block();
  usize walk = s_.m.new_block();
  usize done = s_.m.new_block();
  usize join = s_.m.new_block();
  s_.m.terminate(c, Term::cond_br(valid, trace, join));
  V flags = s_.m.i32_const(site.flags | kRayFlagSkipProceduralPrimitives);
  V rq = s_.op(trace, "allocateRayQuery", Attr::NoUnwind, i32t, 178, {flags});
  V mask = s_.m.i32_const(site.mask);
  emit_trace_ray_inline(s_, trace, rq, handle, flags, mask, origin, tmin, direction, tmax);
  s_.m.terminate(trace, Term::br(walk));
  // Every candidate is an opaque triangle: nothing to decide between the steps.
  V more = s_.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, {rq});
  s_.m.terminate(walk, Term::cond_br(more, walk, done));
  V status = s_.op(done, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, {rq});
  // (COMMITTED_TRIANGLE_HIT)
  V one = s_.m.i32_const(1);
  V hit = s_.m.cmp(done, pred::kEq, status, one);
  const auto values = detail::ray_result(s_, c, done, join, rq, hit, fls, no_t, site.needs_t(), committed_guard());
  cur_ = join;
  std::vector<V> out = end_guarded(gate, values);
  Traced traced;
  traced.hit = out[0];
  if (site.needs_t()) traced.t = out[1];
  return traced;
}

// The structure site `s` traces against and its ray, as `inst` (at E) reads them.
SiteRay Lower::site_ray(const ir::Inst& inst, Synthetic s, const sites::Site& site) {
  u32 k = some_or(sites::view_slot(s.site), "a ray-query site not in the table");
  if (k >= u32{sites::kRtasViews}) fail("more structure views in a program than structure slots");
  // The structure the site's view names: the host's, bound at `t<kSlotRtas + k>`; the
  // user-data dword tells the host which view that is.
  auto [slot, dword] = rtas_view(site.view);
  host_word(static_cast<RootType>(sites::kUserRtas + k), slot, dword);
  V handle = s_.rtas_handle(static_cast<u8>(sites::kSlotRtas + static_cast<u8>(k)));
  std::vector<V> bits;
  bits.reserve(8);
  for (u8 r : site.ray) {
    ir::Value v = some_or(inst.read(ir::Reg::v(r)), "an unread ray register");
    bits.push_back(i32_of(v));
  }
  V tmin_bits{};
  if (!site.tmin.in_register) {
    tmin_bits = s_.m.i32_const(std::bit_cast<u32>(site.tmin.value));
  } else {
    ir::Value v = some_or(inst.read(ir::Reg::v(site.tmin.reg)), "an unread t min register");
    tmin_bits = i32_of(v);
  }
  bits.push_back(tmin_bits);
  std::vector<V> x;
  x.reserve(bits.size());
  for (V b : bits) x.push_back(as_float(b));
  SiteRay ray;
  ray.handle = handle;
  ray.tmax = x[0];
  ray.origin = {x[1], x[2], x[3]};
  ray.direction = {x[4], x[5], x[6]};
  ray.tmin = x[7];
  // (a t min that is not a constant at or above +0 may be negative, undefined in TraceRayInline: clamped)
  ray.clamp_tmin = site.tmin.in_register ||
                   !(!std::isnan(site.tmin.value) && site.tmin.value >= 0.0f && !std::signbit(site.tmin.value));
  // (as samples keep it: origin, direction, t min, t max)
  ray.ray = {bits[1], bits[2], bits[3], bits[4], bits[5], bits[6], bits[7], bits[0]};
  return ray;
}

}  // namespace larp::shader::emit::lower

namespace larp::shader::emit {

using bitcode::Attr;
using bitcode::Bin;
using bitcode::Cast;
using bitcode::V;
namespace pred = bitcode::pred;

// Port of Rust main's emit_ray_valid (9d77f0d4 negative t min, #3586; 3c5225dc subnormal endpoints, #4550), in its
// order of operations so the module comes out alike.
std::pair<V, V> emit_ray_valid(shader::Shader& s, usize c, V tmin, bool clamp_tmin, V tmax, std::array<V, 3> origin,
                               std::array<V, 3> direction, bool amd) {
  const auto with_ordered_vectors = [&](V valid) {
    for (const std::array<V, 3>* part : {&origin, &direction}) {
      for (V v : *part) {
        V ordered = s.m.cmp(c, pred::kOrd, v, v);
        valid = s.m.bin(c, Bin::And, valid, ordered);
      }
    }
    return valid;
  };
  if (!amd) return {with_ordered_vectors(s.m.cmp(c, pred::kOle, tmin, tmax)), tmin};

  const V inf = s.m.i32_const(0x7f80'0000u);
  const V max_bits = s.m.cast(c, Cast::Bitcast, tmax, s.t.i32);
  const V neg_zero = s.m.i32_const(0x8000'0000u);
  const V max_is_neg_zero = s.m.cmp(c, pred::kEq, max_bits, neg_zero);
  V valid{};
  V clamped = tmin;
  const std::optional<f32> k = s.m.float_k(tmin);
  if (!clamp_tmin && k && std::bit_cast<u32>(*k) == 0) {
    // Most sites start at literal +0. The allowed t max encodings are +0 through +inf, plus -0.
    const V non_negative = s.m.cmp(c, pred::kIule, max_bits, inf);
    valid = s.m.bin(c, Bin::Or, non_negative, max_is_neg_zero);
  } else {
    const V zero = s.m.i32_const(0);
    const V min_bits = s.m.cast(c, Cast::Bitcast, tmin, s.t.i32);
    V bits = min_bits;
    if (clamp_tmin) {
      const V non_negative = s.m.cmp(c, pred::kIule, min_bits, inf);
      bits = s.m.select(c, non_negative, min_bits, zero);
      clamped = s.m.cast(c, Cast::Bitcast, bits, s.t.f32);
    }
    // A signed comparison rejects a negative t max, except that -0 is the same endpoint as +0.
    const V max_key = s.m.select(c, max_is_neg_zero, zero, max_bits);
    const V in_order = s.m.cmp(c, pred::kSle, bits, max_key);
    const V ordered = s.m.cmp(c, pred::kOrd, tmin, tmax);
    valid = s.m.bin(c, Bin::And, ordered, in_order);
  }
  return {with_ordered_vectors(valid), clamped};
}

std::vector<V> emit_trace_ray_inline(shader::Shader& s, usize block, V rq, V handle, V flags, V mask,
                                     std::array<V, 3> origin, V tmin, std::array<V, 3> direction, V tmax) {
  std::vector<V> args{rq, handle, flags, mask};
  args.insert(args.end(), origin.begin(), origin.end());
  args.push_back(tmin);
  args.insert(args.end(), direction.begin(), direction.end());
  args.push_back(tmax);
  s.op(block, "rayQuery_TraceRayInline", Attr::NoUnwind, s.t.void_, 179, std::span<const V>(args));
  return args;
}

}  // namespace larp::shader::emit

namespace larp::shader::emit::lower {

// Whether the ray is valid, with the t min to trace (emit_ray_valid, in `cur_`).
std::pair<V, V> Lower::ray_valid(V tmin, bool clamp_tmin, V tmax, std::array<V, 3> origin,
                                 std::array<V, 3> direction) {
  return emit_ray_valid(s_, cur_, tmin, clamp_tmin, tmax, origin, direction, host_amd());
}

// The root parameter slot and table dword of the structure view the scalar load at
// `offset` reads (as `view_address` takes it).
std::pair<u8, u32> Lower::rtas_view(usize offset) {
  std::optional<resource::Site> at;
  for (usize b = 0; b < x_.p.blocks.size() && !at; ++b) {
    const auto& insts = x_.p.blocks[b].insts;
    for (usize i = 0; i < insts.size(); ++i) {
      if (insts[i].machine.offset == offset) {
        at = resource::Site{b, i};
        break;
      }
    }
  }
  if (!at) fail("a ray-query site's structure view load is gone");
  auto found = scalar_.find(*at);
  if (found == scalar_.end()) fail("an untracked structure view load");
  const resource::Address a = found->second;
  if (a.param >= x_.native.layout.size()) fail("a structure view not in a table");
  const RootParam rp = x_.native.layout[a.param];
  if (rp.root != RootType::Table || a.dynamic.has_value() || a.offset % 32 != 0) {
    fail("a structure view not at a fixed place of a table");
  }
  return {rp.slot, a.offset / 4};
}

// A site with a candidate body, at E: allocates its query and traces the ray in the
// lanes of the guard whose ray is valid; diagnostics builds count them.
void Lower::ray_trace(const ir::Inst& inst, usize b, usize i, Synthetic s, const sites::Site& site) {
  std::optional<V> guard = this->guard(b, i);
  SiteRay r = site_ray(inst, s, site);
  auto i32t = s_.t.i32;
  usize c = cur_;
  V flags = s_.m.i32_const(site.flags | kRayFlagSkipProceduralPrimitives);
  V rq = s_.op(c, "allocateRayQuery", Attr::NoUnwind, i32t, 178, {flags});
  const auto [valid, clamped] = ray_valid(r.tmin, r.clamp_tmin, r.tmax, r.origin, r.direction);
  r.tmin = clamped;
  // Only the AMD path changed the sampled minimum. Other hosts already
  // have the original bits in slot 6 and need no extra cast.
  if (host_amd()) r.ray[6] = as_int(clamped);
  V traced = guard ? s_.m.bin(c, Bin::And, *guard, valid) : valid;
  usize trace = s_.m.new_block();
  usize join = s_.m.new_block();
  s_.m.terminate(c, Term::cond_br(traced, trace, join));
  V mask = s_.m.i32_const(site.mask);
  emit_trace_ray_inline(s_, trace, rq, r.handle, flags, mask, r.origin, r.tmin, r.direction, r.tmax);
  if (sites::counted()) body_count(trace, s, 0);
  s_.m.terminate(trace, Term::br(join));
  cur_ = join;
  ray_queries_.insert_or_assign(s.site, OpenQuery{rq, traced, r.ray});
}

// The query of a site with a candidate body (its `Kind::Trace` came first: E
// dominates the loop).
std::tuple<V, V, std::array<V, 8>> Lower::open_query(Synthetic s) {
  auto q = ray_queries_.find(s.site);
  if (q == ray_queries_.end()) fail("a ray query used before its trace");
  return {q->second.rq, q->second.traced, q->second.ray};
}

// At the loop head: the proceed flag, 1 where the query has a candidate (in the lanes
// that traced), else 0, in every lane; diagnostics builds count the candidates.
void Lower::ray_proceed(const ir::Inst& inst, Synthetic s) {
  auto [rq, traced, ray_] = open_query(s);
  (void)ray_;
  auto i1 = s_.t.i1;
  auto i32t = s_.t.i32;
  usize c = cur_;
  usize step = s_.m.new_block();
  usize join = s_.m.new_block();
  s_.m.terminate(c, Term::cond_br(traced, step, join));
  V more = s_.op(step, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, {rq});
  V fls = s_.m.bool_const(false);
  std::vector<std::pair<V, usize>> into{{fls, c}, {more, step}};
  if (sites::counted()) {
    usize count = s_.m.new_block();
    s_.m.terminate(step, Term::cond_br(more, count, join));
    body_count(count, s, 1);
    s_.m.terminate(count, Term::br(join));
    into.push_back({more, count});
  } else {
    s_.m.terminate(step, Term::br(join));
  }
  cur_ = join;
  V phi = s_.m.phi(join, i1);
  s_.m.set_phi(phi, std::move(into));
  V flag = s_.m.cast(join, Cast::ZExt, phi, i32t);
  write_placed(inst, s.proceed(), flag, std::nullopt);
}

// The field registers' values from the query's getters (`committed`: the committed
// hit's, else the candidate's), in `sites::field_slot` order, in block `c`.
static std::vector<V> query_fields(Shader& s_, usize c, V rq, bool committed) {
  auto i32t = s_.t.i32;
  // (Candidate / Committed InstanceID, InstanceContributionToHitGroupIndex,
  // InstanceIndex, GeometryIndex, PrimitiveIndex)
  static constexpr std::array<std::pair<u32, u32>, 5> ops = {{{202, 208}, {214, 215}, {201, 207}, {203, 209}, {204, 210}}};
  std::vector<V> out;
  out.reserve(ops.size());
  for (usize slot = 0; slot < ops.size(); ++slot) {
    u32 op = committed ? ops[slot].second : ops[slot].first;
    V v = s_.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, op, {rq});
    if (slot == 3) {
      // (the geometry's word holds its index from bit 8)
      V eight = s_.m.i32_const(8);
      v = s_.m.bin(c, Bin::Shl, v, eight);
    }
    out.push_back(v);
  }
  return out;
}

// The triangle's barycentrics (`committed`: the committed hit's), in block `c`.
static std::array<V, 2> query_barycentrics(Shader& s_, usize c, V rq, bool committed) {
  auto f32t = s_.t.f32;
  u32 op = committed ? 194 : 193;
  V i = s_.m.i8_const(0);
  V j = s_.m.i8_const(1);
  V bi = s_.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, {rq, i});
  V bj = s_.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, {rq, j});
  return {bi, bj};
}

// The hit kind of a triangle hit: 0xFE front face, 0xFF back face.
V Lower::hit_kind(usize c, V front) {
  V f = s_.m.i32_const(0xFE);
  V k = s_.m.i32_const(0xFF);
  return s_.m.select(c, front, f, k);
}

// At P', under the guard: the candidate registers and the candidate's field registers.
void Lower::ray_candidate(const ir::Inst& inst, usize b, usize i, Synthetic s, const sites::Site& site) {
  if (!site.body) fail("a candidate at a site without a body");
  const sites::Body& body = *site.body;
  auto [rq, traced_, ray_] = open_query(s);
  (void)traced_;
  (void)ray_;
  auto i1 = s_.t.i1;
  auto f32t = s_.t.f32;
  std::optional<V> guard = this->guard(b, i);
  auto gate = begin_guarded(guard);
  usize c = cur_;
  V zero = s_.m.i32_const(0);
  V t = s_.op(c, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, {rq});
  V front = s_.op(c, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, {rq});
  bool any_bary = false;
  for (const sites::Output& o : body.candidates) {
    any_bary = any_bary || o.meaning == Meaning::BaryI || o.meaning == Meaning::BaryJ;
  }
  std::optional<std::array<V, 2>> bary;
  if (any_bary) bary = query_barycentrics(s_, c, rq, false);
  std::vector<ir::Reg> regs;
  std::vector<std::pair<V, V>> values;
  for (const sites::Output& o : body.candidates) {
    V v{};
    switch (o.meaning) {
      case Meaning::T: v = as_int(t); break;
      case Meaning::HitKind: v = hit_kind(c, front); break;
      case Meaning::Hit:
      case Meaning::Instance: v = s_.m.i32_const(1); break;
      case Meaning::BaryI:
      case Meaning::BaryJ: {
        std::array<V, 2> ij = some_or(bary, "barycentrics not read");
        v = as_int(o.meaning == Meaning::BaryI ? ij[0] : ij[1]);
        break;
      }
      case Meaning::Zero: v = zero; break;
      case Meaning::CommittedTOrEntry: fail("a candidate register the query cannot give");
    }
    regs.push_back(ir::Reg::v(o.reg));
    values.push_back({v, zero});
  }
  {
    // (the Rust zips the field registers with the getters' values: the registers are made
    // first, and no more values are kept than there are registers)
    std::vector<ir::Reg> field_regs = s.candidate_fields();
    std::vector<V> fields = query_fields(s_, c, rq, false);
    for (usize n = 0; n < field_regs.size() && n < fields.size(); ++n) {
      regs.push_back(field_regs[n]);
      values.push_back({fields[n], zero});
    }
  }
  std::vector<V> out = end_guarded(gate, values);
  for (usize n = 0; n < regs.size() && n < out.size(); ++n) {
    write_placed(inst, regs[n], out[n], guard);
  }
}

// At J: `CommitNonOpaqueTriangleHit` where the decision register holds the commit
// value, under J's guard; diagnostics builds count the commits.
void Lower::ray_commit(const ir::Inst& inst, usize b, usize i, Synthetic s, const sites::Site& site) {
  if (!site.body) fail("a commit at a site without a body");
  const sites::Body& body = *site.body;
  auto [rq, traced_, ray_] = open_query(s);
  (void)traced_;
  (void)ray_;
  auto void_ = s_.t.void_;
  std::optional<V> guard = this->guard(b, i);
  ir::Value dv = some_or(inst.read(ir::Reg::v(body.decision)), "an unread decision register");
  V d = i32_of(dv);
  usize c = cur_;
  u8 p = body.commit.kind == sites::Commit::Eq ? pred::kEq : pred::kNe;
  u32 value = body.commit.value;
  V want = s_.m.i32_const(value);
  V yes = s_.m.cmp(c, p, d, want);
  if (guard) yes = s_.m.bin(c, Bin::And, *guard, yes);
  usize commit = s_.m.new_block();
  usize join = s_.m.new_block();
  s_.m.terminate(c, Term::cond_br(yes, commit, join));
  s_.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void_, 182, {rq});
  if (sites::counted()) body_count(commit, s, 2);
  s_.m.terminate(commit, Term::br(join));
  cur_ = join;
}

// Only the hit block reads the committed fields. The comparison dominates
// both paths, so it needs no phi until the caller closes the outer guard.
detail::RayAnswers detail::committed_result(Shader& s, usize& block, V rq, V hit, bool needs_bary, bool guarded) {
  const usize status = block;
  const usize read = guarded ? s.m.new_block() : status;
  const usize join = guarded ? s.m.new_block() : status;
  if (guarded) s.m.terminate(status, Term::cond_br(hit, read, join));
  const V t = s.op(read, "rayQuery_StateScalar.f32", Attr::ReadOnly, s.t.f32, 200, {rq});
  const V front = s.op(read, "rayQuery_StateScalar.i1", Attr::ReadOnly, s.t.i1, 192, {rq});
  std::optional<std::array<V, 2>> bary;
  if (needs_bary) bary = query_barycentrics(s, read, rq, true);
  const auto fields = query_fields(s, read, rq, true);
  // Diagnostics also need the unshifted geometry index.
  const V geometry = s.op(read, "rayQuery_StateScalar.i32", Attr::ReadOnly, s.t.i32, 209, {rq});
  const V fls = s.m.bool_const(false);
  const V zero = s.m.i32_const(0);
  const V no_t = s.m.f32_const(0);
  RayAnswers values{{hit, fls}, {t, no_t}, {front, fls}, {geometry, zero}};
  if (bary) {
    for (V v : *bary) values.push_back({v, no_t});
  }
  for (V v : fields) values.push_back({v, zero});
  if (guarded) {
    s.m.terminate(read, Term::br(join));
    block = join;
    for (usize n = 1; n < values.size(); ++n) {
      auto& [value, miss] = values[n];
      const V phi = s.m.phi(join, s.m.type_of(miss));
      s.m.set_phi(phi, {{value, read}, {miss, status}});
      value = phi;
    }
  }
  return values;
}

// At X', under the guard: the outputs and the committed field registers from the
// committed hit, in lanes that traced; a miss elsewhere. Diagnostics builds count the
// hits and keep samples of them.
void Lower::ray_committed(const ir::Inst& inst, usize b, usize i, Synthetic s, const sites::Site& site) {
  auto [rq, traced, ray] = open_query(s);
  auto i32t = s_.t.i32;
  std::optional<V> guard = this->guard(b, i);
  usize c = cur_;
  V run = guard ? s_.m.bin(c, Bin::And, *guard, traced) : traced;
  auto gate = begin_guarded(run);
  usize d = cur_;
  V status = s_.op(d, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, {rq});
  // (COMMITTED_TRIANGLE_HIT)
  V one = s_.m.i32_const(1);
  V hit0 = s_.m.cmp(d, pred::kEq, status, one);
  const bool guarded = committed_guard();
  const bool needs_bary = std::ranges::any_of(site.outputs, [](const sites::Output& o) {
    return o.meaning == Meaning::BaryI || o.meaning == Meaning::BaryJ;
  });
  const auto values = detail::committed_result(s_, cur_, rq, hit0, needs_bary, guarded);
  const V zero = values[3].second;
  std::vector<V> out = end_guarded(gate, values);
  usize j = cur_;
  V hit = out[0];
  V t = as_int(out[1]);
  V front = out[2];
  V geometry = out[3];
  usize nb = 2 * usize{needs_bary};
  if (out.size() < 4 + nb) panic("a slice out of range");
  std::vector<V> bary;
  for (usize n = 4; n < 4 + nb; ++n) bary.push_back(as_int(out[n]));
  std::vector<V> fields;
  for (usize n = 4 + nb; n < out.size(); ++n)
    fields.push_back(guarded ? out[n] : s_.m.select(j, hit, out[n], zero));
  V kind = hit_kind(j, front);
  std::vector<ir::Reg> regs;
  std::vector<V> vals;
  for (const sites::Output& o : site.outputs) {
    u8 reg = o.reg;
    Meaning meaning = o.meaning;
    auto at_e = [&]() -> V {
      ir::Value v = some_or(inst.read(ir::Reg::v(reg)), "an unread output register");
      return i32_of(v);
    };
    V v{};
    switch (meaning) {
      case Meaning::Hit:
      case Meaning::Instance: v = s_.m.select(j, hit, one, zero); break;
      case Meaning::Zero: v = zero; break;
      case Meaning::CommittedTOrEntry: {
        V e = at_e();
        v = s_.m.select(j, hit, t, e);
        break;
      }
      case Meaning::HitKind: {
        V e = at_e();
        v = s_.m.select(j, hit, kind, e);
        break;
      }
      case Meaning::BaryI:
      case Meaning::BaryJ: {
        V e = at_e();
        usize which = usize{meaning == Meaning::BaryJ};
        if (which >= bary.size()) panic("index out of range");
        V bv = bary[which];
        v = s_.m.select(j, hit, bv, e);
        break;
      }
      case Meaning::T: fail("an output the committed hit cannot give");
    }
    regs.push_back(ir::Reg::v(reg));
    vals.push_back(v);
  }
  {
    std::vector<ir::Reg> more = s.committed_fields();
    regs.insert(regs.end(), more.begin(), more.end());
  }
  vals.insert(vals.end(), fields.begin(), fields.end());
  if (sites::counted()) {
    usize count = s_.m.new_block();
    usize after = s_.m.new_block();
    s_.m.terminate(j, Term::cond_br(hit, count, after));
    body_count(count, s, 3);
    s_.m.terminate(count, Term::br(after));
    cur_ = after;
    if (s.site < sites::kSampleSites) {
      V front_word = s_.m.cast(after, Cast::ZExt, front, i32t);
      if (fields.size() < 5) panic("index out of range");
      V index = fields[2], id = fields[0], primitive = fields[4];
      V geometry_hit = s_.m.select(after, hit, geometry, zero);
      V none = s_.m.i32_const(0);
      std::vector<V> record(ray.begin(), ray.end());
      for (V v : {t, index, id, geometry_hit, primitive, front_word, none, none}) record.push_back(v);
      body_sample(s, hit, record);
    }
  }
  for (usize n = 0; n < regs.size() && n < vals.size(); ++n) {
    write_placed(inst, regs[n], vals[n], guard);
  }
}

// Adds 1 to cell `cell` of site `s`'s counts, in block `block`.
void Lower::body_count(usize block, Synthetic s, u32 cell) {
  auto i32t = s_.t.i32;
  V h = s_.root_uav_handle(sites::kSlotRtCounts);
  V zero = s_.m.i32_const(0);
  V one = s_.m.i32_const(1);
  V byte = s_.m.i32_const((s.site * 4 + cell) * 4);
  V iu = s_.m.undef(i32t);
  s_.op(block, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, {h, zero, byte, iu, iu, one});
}

// A site with a candidate body, at X': where it hit, the lane's sample (kSamplesAt)
// if it is among the first: `record` (the ray, the committed hit's t, instance index,
// instance ID, geometry, primitive and front face, two dwords 0).
void Lower::body_sample(Synthetic s, V hit, std::span<const V> record) {
  auto i32t = s_.t.i32;
  auto void_ = s_.t.void_;
  usize c = cur_;
  u32 area = sites::kSamplesAt + s.site * sites::kSiteSamples;
  usize take = s_.m.new_block();
  usize store = s_.m.new_block();
  usize join = s_.m.new_block();
  s_.m.terminate(c, Term::cond_br(hit, take, join));
  V h = s_.root_uav_handle(sites::kSlotRtCounts);
  V iu = s_.m.undef(i32t);
  V zero = s_.m.i32_const(0);
  V one = s_.m.i32_const(1);
  V four = s_.m.i32_const(4);
  V counter = s_.m.i32_const(area * 4);
  V n = s_.op(take, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, {h, zero, counter, iu, iu, one});
  V limit = s_.m.i32_const(sites::kSamplesKept);
  V room = s_.m.cmp(take, pred::kIult, n, limit);
  s_.m.terminate(take, Term::cond_br(room, store, join));
  V stride = s_.m.i32_const(sites::kSampleDwords);
  V first = s_.m.i32_const(area + 1);
  V at = s_.m.bin(store, Bin::Mul, n, stride);
  at = s_.m.bin(store, Bin::Add, first, at);
  at = s_.m.bin(store, Bin::Mul, at, four);
  V mask = s_.m.i8_const(0xF);
  V align = s_.m.i32_const(4);
  for (usize q = 0; q * 4 < record.size(); ++q) {
    std::span<const V> quad = record.subspan(q * 4, std::min<usize>(4, record.size() - q * 4));
    V off = s_.m.i32_const(16 * static_cast<u32>(q));
    V byte = s_.m.bin(store, Bin::Add, at, off);
    std::vector<V> args{h, byte, iu};
    args.insert(args.end(), quad.begin(), quad.end());
    args.push_back(mask);
    args.push_back(align);
    s_.op(store, "rawBufferStore.i32", Attr::NoUnwind, void_, 140, std::span<const V>(args));
  }
  s_.m.terminate(store, Term::br(join));
  cur_ = join;
}

}  // namespace larp::shader::emit::lower
