// The console's ray-tracing node test, `image_bvh_intersect_ray` and
// `image_bvh64_intersect_ray`, as inline DXIL: the host has no instruction
// that tests one ray against one node of the title's own structures. Port of
// larp-shader emit/intersect.rs.
//
// bvh.h says what the instruction computes. The code made here does its
// float operations in a fixed order (DXIL float operations carry no
// fast-math flags, so the host may not reorder or fuse them).
//
// The title's nodes are in title memory, named by address: they are read
// through the host's copies of title memory (`Lower::memory`), one look in
// its directory per node (two for a 128-byte box node).
//
// Shape of the code, under the instruction's lane guard:
//
//   kind = pointer & 7
//   box (4, 5):  4 child pointers; 24 box floats (kind 5) or 24 halves widened (kind 4);
//                four slab tests; the sorting network
//   triangle (0-3): the id dword, three vertices at the bytes it names; the watertight test
//   other (6, 7): a triangle miss
//
// Each lane reads only the dwords its node's kind needs: 28 for a 32-bit
// box node, 16 for a 16-bit one, 10 for a triangle.
#include <algorithm>
#include <bit>
#include <limits>

#include "larp/shader/bvh.h"
#include "lower_impl.h"

namespace larp::shader::emit::lower {

using gfx10::Operand;
using resource::BvhNodes;

// `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.
void Lower::bvh(const ir::Inst& inst, usize b, usize i) {
  trace::record_rule(trace::RuleId::LowerBvhRayQuery);
  const gfx10::fields::Image* im = std::get_if<gfx10::fields::Image>(&inst.fields);
  if (im == nullptr) panic("unreachable: a node test that is no image instruction");
  if (im->a16 || im->d16 || im->tfe || im->lwe || im->dmask != 0xf) {
    fail("a ray-tracing node test with 16-bit operands or a partial result");
  }
  bool wide = inst.name() == "image_bvh64_intersect_ray";
  // Operand VGPRs in order: the node pointer (two dwords in the
  // 64-bit form), the ray's extent, origin, direction and inverse
  // direction.
  std::vector<u8> regs;
  for (const Operand& a : im->addr) {
    if (a.kind == Operand::Vector) {
      for (u8 k = 0; k < a.dwords; ++k) regs.push_back(static_cast<u8>(a.code + k));
    }
  }
  if (regs.size() != (wide ? 12u : 11u)) fail("a ray-tracing node test's operands");
  if (im->data.kind != Operand::Vector) fail("a ray-tracing node test's result");
  u8 dst = im->data.code;
  resource::Site site{b, i};
  std::optional<BvhNodes> found;
  for (const auto& n : x_.res.bvh) {
    if (n.first == site) {
      found = n.second;
      break;
    }
  }
  BvhNodes nodes = some_or(found, "an untracked ray-tracing structure");
  bool sort = true, barycentrics = true;
  if (nodes.kind == BvhNodes::Memory) {
    sort = (nodes.word1 & bvh::kBoxSort) != 0;
    barycentrics = (nodes.word3 & bvh::kReturnBarycentrics) != 0;
  }
  if (!barycentrics) {
    // Mode 0 returns a triangle id and a hit status in the last two
    // dwords; no program of the title asks for it.
    fail("a ray-tracing structure that returns triangle ids");
  }
  std::optional<V> guard = this->guard(b, i);
  std::vector<V> x;
  x.reserve(regs.size());
  for (u8 r : regs) {
    ir::Value v = some_or(inst.read(ir::Reg::v(r)), "an unread operand");
    x.push_back(i32_of(v));
  }
  V pointer = x[0];
  std::optional<V> pointer_high;
  if (wide) pointer_high = x[1];
  std::vector<V> f;
  for (usize n = 1 + usize{wide}; n < x.size(); ++n) f.push_back(as_float(x[n]));
  BvhRay ray;
  ray.extent = f[0];
  ray.origin = {f[1], f[2], f[3]};
  ray.direction = {f[4], f[5], f[6]};
  ray.inverse = {f[7], f[8], f[9]};
  usize c = cur_;
  NodeAt at;
  if (nodes.kind == BvhNodes::Resource) {
    auto d = descriptors_.find({site, false});
    if (d == descriptors_.end()) fail("an untracked ray-tracing structure");
    const resource::Source& src = *d->second;
    V handle = this->handle(site, src, false, {11, 0});
    // (pointer >> 3) << 6 from the buffer's start.
    V kind_bits = s_.m.i32_const(~u32{7});
    V k3 = s_.m.i32_const(3);
    V byte = s_.m.bin(c, Bin::And, pointer, kind_bits);
    byte = s_.m.bin(c, Bin::Shl, byte, k3);
    // Plus the bytes the host's raw view begins early by, as
    // every raw read through a view from a table or the heap
    // (shader.h kSlotShifts).
    std::optional<V> shift = view_shift(src);
    if (shift) byte = shifted(byte, *shift);
    at.kind = NodeAt::Buffer;
    at.handle = handle;
    at.byte = byte;
  } else {
    if (im->rsrc.kind != Operand::Scalar) fail("a ray-tracing structure descriptor not in SGPRs");
    u8 code = im->rsrc.code;
    std::array<V, 2> words{pointer, pointer};
    for (usize k = 0; k < 2; ++k) {
      ir::Value v = some_or(inst.read(ir::Reg::s(static_cast<u8>(code + static_cast<u8>(k)))), "an unread operand");
      words[k] = i32_of(v);
    }
    auto [low, high] = bvh_address(words[0], words[1], pointer, pointer_high);
    // One look for the node's copy, before the branches: a
    // node is 64 bytes on 64, so its first half lies in one
    // 64 KiB page whatever its kind.
    auto [handle, byte] = memory(low, high, guard);
    at.kind = NodeAt::Memory;
    at.handle = handle;
    at.byte = byte;
    at.low = low;
    at.high = high;
  }
  V zero = s_.m.i32_const(0);
  auto gate = begin_guarded(guard);
  usize head = cur_;
  V k4 = s_.m.i32_const(4);
  V k6 = s_.m.i32_const(6);
  V k7 = s_.m.i32_const(7);
  V kind = s_.m.bin(head, Bin::And, pointer, k7);
  V pair = s_.m.bin(head, Bin::And, pointer, k6);
  V is_box = s_.m.cmp(head, pred::kEq, pair, k4);
  V is_triangle = s_.m.cmp(head, pred::kIult, kind, k4);
  usize box_block = s_.m.new_block();
  usize leaf_block = s_.m.new_block();
  usize triangle_block = s_.m.new_block();
  usize join = s_.m.new_block();
  s_.m.terminate(head, Term::cond_br(is_box, box_block, leaf_block));
  s_.m.terminate(leaf_block, Term::cond_br(is_triangle, triangle_block, join));
  cur_ = box_block;
  std::array<V, 4> boxes = bvh_boxes(at, kind, ray, sort);
  usize box_end = cur_;
  s_.m.terminate(box_end, Term::br(join));
  cur_ = triangle_block;
  std::array<V, 4> triangle = bvh_triangle(at, kind, ray);
  usize triangle_end = cur_;
  s_.m.terminate(triangle_end, Term::br(join));
  cur_ = join;
  // Kinds 6 and 7 (an instance, a procedural primitive): not known
  // what the console returns; the title's programs do not read it.
  std::array<V, 4> other{};
  for (usize k = 0; k < 4; ++k) other[k] = s_.m.i32_const(std::bit_cast<u32>(bvh::kMiss[k]));
  auto i32t = s_.t.i32;
  std::vector<std::pair<V, V>> results;
  results.reserve(4);
  for (usize k = 0; k < 4; ++k) {
    V phi = s_.m.phi(join, i32t);
    s_.m.set_phi(phi, {{boxes[k], box_end}, {triangle[k], triangle_end}, {other[k], leaf_block}});
    results.push_back({phi, zero});
  }
  std::vector<V> out = end_guarded(gate, results);
  for (usize k = 0; k < out.size(); ++k) {
    write(inst, ir::Reg::v(static_cast<u8>(dst + static_cast<u8>(k))), out[k], guard);
  }
}

// `count` dwords of the node from its byte `base` + `offset` (`base`
// computed, `offset` fixed; none of the node's bytes past 127), read
// four at a time. Bytes from 64 on end in another block
// (`Lower::memory`): `cur_` is where they are.
std::vector<V> Lower::bvh_node_words(NodeAt at, std::optional<V> base, u32 offset, u32 count) {
  V undef = s_.m.undef(s_.t.i32);
  V align = s_.m.i32_const(4);
  // The second half of a 128-byte node may lie in the next 64 KiB
  // page, which may be in another copy: its own look, made once.
  std::optional<std::pair<V, V>> second;
  std::vector<V> out;
  out.reserve(count);
  for (u32 start = 0; start < count; start += 4) {
    u32 n = std::min<u32>(count - start, 4);
    u32 node_byte = offset + 4 * start;
    V handle{}, byte{};
    if (at.kind == NodeAt::Buffer || node_byte < 64) {
      handle = at.handle;
      byte = at.byte;
    } else {
      if (!second) {
        auto [low, high] = address_plus(at.low, at.high, 64);
        // Every lane in this block runs the instruction.
        auto [h2, b2] = memory(low, high, std::nullopt);
        V k64 = s_.m.i32_const(64);
        V moved = s_.m.bin(cur_, Bin::Sub, b2, k64);
        second = std::pair<V, V>{h2, moved};
      }
      handle = second->first;
      byte = second->second;
    }
    usize c = cur_;
    if (base) byte = s_.m.bin(c, Bin::Add, byte, *base);
    V k = s_.m.i32_const(node_byte);
    byte = s_.m.bin(c, Bin::Add, byte, k);
    V mask = s_.m.i8_const(static_cast<u8>((u32{1} << n) - 1));
    V r = s_.op(c, "rawBufferLoad.f32", Attr::ReadOnly, s_.t.res_ret, 139, {handle, byte, undef, mask, align});
    for (u32 e = 0; e < n; ++e) {
      V fl = s_.m.extract(c, r, e);
      out.push_back(as_int(fl));
    }
  }
  return out;
}

// The node's title address: the descriptor's
// base (dword 0 and the low byte of dword 1, in 256-byte units) plus
// `(pointer >> 3) << 6`.
std::pair<V, V> Lower::bvh_address(V word0, V word1, V pointer, std::optional<V> pointer_high) {
  usize c = cur_;
  auto i64t = s_.m.int_ty(64);
  V zero = s_.m.i32_const(0);
  V byte = s_.m.i32_const(0xff);
  V base_high = s_.m.bin(c, Bin::And, word1, byte);
  V base = join64(word0, base_high);
  V k8 = s_.m.int_const(i64t, 8);
  base = s_.m.bin(c, Bin::Shl, base, k8);
  V p = join64(pointer, pointer_high.value_or(zero));
  V k3 = s_.m.int_const(i64t, 3);
  V k6 = s_.m.int_const(i64t, 6);
  p = s_.m.bin(c, Bin::LShr, p, k3);
  p = s_.m.bin(c, Bin::Shl, p, k6);
  V a = s_.m.bin(c, Bin::Add, base, p);
  s_.flags |= flags::kInt64;
  return split64(a);
}

// The box test: four result dwords, the child pointers of the boxes the
// ray enters before its extent (bvh::kNone for the others), nearest
// entry first when `sort`, in child order otherwise; a box whose
// minimum x is NaN is switched off. Starts in the current block and
// leaves `cur_` at the block it ends in.
std::array<V, 4> Lower::bvh_boxes(NodeAt at, V kind, const BvhRay& ray, bool sort) {
  std::vector<V> children = bvh_node_words(at, std::nullopt, 0, 4);
  usize head = cur_;
  V k5 = s_.m.i32_const(5);
  V wide = s_.m.cmp(head, pred::kEq, kind, k5);
  usize wide_block = s_.m.new_block();
  usize half_block = s_.m.new_block();
  usize join = s_.m.new_block();
  s_.m.terminate(head, Term::cond_br(wide, wide_block, half_block));
  // 32-bit floats: 24 dwords from byte 16.
  cur_ = wide_block;
  V k16 = s_.m.i32_const(16);
  std::vector<V> words = bvh_node_words(at, std::nullopt, 16, 24);
  std::vector<V> floats;
  floats.reserve(words.size());
  for (V w : words) floats.push_back(as_float(w));
  // The second half's look ends in a block of its own.
  usize wide_end = cur_;
  s_.m.terminate(wide_end, Term::br(join));
  // 16-bit floats: 24 halves in 12 dwords from byte 16, the low half
  // of a dword first.
  cur_ = half_block;
  words = bvh_node_words(at, std::nullopt, 16, 12);
  half_block = cur_;
  auto f32t = s_.t.f32;
  std::vector<V> halves;
  halves.reserve(24);
  for (usize n = 0; n < 24; ++n) {
    V h = words[n / 2];
    if (n % 2 == 1) h = s_.m.bin(half_block, Bin::LShr, h, k16);
    // The conversion reads the low 16 bits.
    halves.push_back(s_.op(half_block, "legacyF16ToF32", Attr::ReadNone, f32t, 131, {h}));
  }
  s_.m.terminate(half_block, Term::br(join));
  cur_ = join;
  std::vector<V> coords;
  coords.reserve(24);
  for (usize n = 0; n < 24; ++n) {
    V phi = s_.m.phi(join, f32t);
    s_.m.set_phi(phi, {{floats[n], wide_end}, {halves[n], half_block}});
    coords.push_back(phi);
  }
  // The inverse direction held finite: an infinite inverse (a
  // direction component of 0) would turn an origin exactly on a box's
  // face into a NaN. (Maximum then minimum: a NaN becomes the lower
  // bound, where a clamp would keep it.)
  V most = s_.m.f32_const(std::bit_cast<u32>(std::numeric_limits<f32>::max()));
  V least = s_.m.f32_const(std::bit_cast<u32>(-std::numeric_limits<f32>::max()));
  std::array<V, 3> inverse{};
  for (usize a = 0; a < 3; ++a) {
    V x = binary(35, ray.inverse[a], least);
    inverse[a] = binary(36, x, most);
  }
  usize c = join;
  V none = s_.m.i32_const(bvh::kNone);
  V infinity = s_.m.f32_const(std::bit_cast<u32>(std::numeric_limits<f32>::infinity()));
  V fzero = s_.m.f32_const(0);
  std::array<V, 4> ids{none, none, none, none};
  std::array<V, 4> distances{infinity, infinity, infinity, infinity};
  for (usize n = 0; n < 4; ++n) {
    const V* bx = &coords[6 * n];
    std::array<V, 3> near_{fzero, fzero, fzero};
    std::array<V, 3> far_{fzero, fzero, fzero};
    for (usize a = 0; a < 3; ++a) {
      V low = s_.m.bin(c, Bin::Sub, bx[a], ray.origin[a]);
      low = s_.m.bin(c, Bin::Mul, low, inverse[a]);
      V high = s_.m.bin(c, Bin::Sub, bx[3 + a], ray.origin[a]);
      high = s_.m.bin(c, Bin::Mul, high, inverse[a]);
      near_[a] = binary(36, low, high);
      far_[a] = binary(35, low, high);
    }
    V enter = binary(35, near_[0], near_[1]);
    enter = binary(35, enter, near_[2]);
    V leave = binary(36, far_[0], far_[1]);
    leave = binary(36, leave, far_[2]);
    V from = binary(35, enter, fzero);
    // Ordered compares: a NaN anywhere is a miss.
    V through = s_.m.cmp(c, pred::kOge, leave, from);
    V before = s_.m.cmp(c, pred::kOlt, enter, ray.extent);
    V off = is_nan_f32(bx[0]);
    V on = s_.m.bool_const(true);
    on = s_.m.bin(c, Bin::Xor, off, on);
    V hit = s_.m.bin(c, Bin::And, through, before);
    hit = s_.m.bin(c, Bin::And, hit, on);
    ids[n] = s_.m.select(c, hit, children[n], none);
    distances[n] = s_.m.select(c, hit, enter, infinity);
  }
  if (sort) {
    static constexpr std::array<std::pair<usize, usize>, 5> network = {{{0, 1}, {2, 3}, {0, 2}, {1, 3}, {1, 2}}};
    for (auto [a, b] : network) {
      V swap = s_.m.cmp(c, pred::kOlt, distances[b], distances[a]);
      V da = distances[a], db = distances[b];
      distances[a] = s_.m.select(c, swap, db, da);
      distances[b] = s_.m.select(c, swap, da, db);
      V ia = ids[a], ib = ids[b];
      ids[a] = s_.m.select(c, swap, ib, ia);
      ids[b] = s_.m.select(c, swap, ia, ib);
    }
  }
  return ids;
}

// The triangle test: four result dwords, made in the current block: the
// hit distance's numerator, the denominator, and the numerators of the
// weights I and J; bvh::kMiss otherwise. Watertight: the vertices
// are sheared so the ray runs along its largest axis, and the signs of
// the three edge functions decide, so a ray between two triangles that
// share an edge cannot miss both. Any NaN misses, and so does a
// triangle seen edge-on.
std::array<V, 4> Lower::bvh_triangle(NodeAt at, V kind, const BvhRay& ray) {
  usize c = cur_;
  auto k = [&](u32 v) { return s_.m.i32_const(v); };
  // The triangle's byte of the dword at byte 60: which of its
  // vertices barycentric I and J weigh.
  V id = bvh_node_words(at, std::nullopt, 60, 1)[0];
  V k2 = k(2);
  V k3 = k(3);
  V k12 = k(12);
  V k15 = k(15);
  V shift = s_.m.bin(c, Bin::Shl, kind, k3);
  id = s_.m.bin(c, Bin::LShr, id, shift);
  V i = s_.m.bin(c, Bin::And, id, k3);
  V j = s_.m.bin(c, Bin::LShr, id, k2);
  j = s_.m.bin(c, Bin::And, j, k3);
  V first = s_.m.bin(c, Bin::Sub, k3, i);
  first = s_.m.bin(c, Bin::Sub, first, j);
  first = s_.m.bin(c, Bin::And, first, k3);
  // The node's vertices the triangle is made of, four bits each.
  V k0 = k(0);
  V k1 = k(1);
  std::array<V, 4> maps{};
  for (u32 n = 0; n < 4; ++n) maps[n] = k(bvh::vertex_map(n));
  V is0 = s_.m.cmp(c, pred::kEq, kind, k0);
  V is1 = s_.m.cmp(c, pred::kEq, kind, k1);
  V is2 = s_.m.cmp(c, pred::kEq, kind, k2);
  V map = s_.m.select(c, is2, maps[2], maps[3]);
  map = s_.m.select(c, is1, maps[1], map);
  map = s_.m.select(c, is0, maps[0], map);
  std::vector<std::array<V, 3>> p;
  p.reserve(3);
  for (V n : {first, i, j}) {
    V nibble = s_.m.bin(c, Bin::Shl, n, k2);
    V vertex = s_.m.bin(c, Bin::LShr, map, nibble);
    vertex = s_.m.bin(c, Bin::And, vertex, k15);
    V byte = s_.m.bin(c, Bin::Mul, vertex, k12);
    std::vector<V> words = bvh_node_words(at, byte, 0, 3);
    // Relative to the ray's origin.
    std::array<V, 3> r{};
    for (usize a = 0; a < 3; ++a) {
      V fl = as_float(words[a]);
      r[a] = s_.m.bin(c, Bin::Sub, fl, ray.origin[a]);
    }
    p.push_back(r);
  }
  // The ray's largest axis z, and x and y after it in an order that
  // keeps the winding.
  V fzero = s_.m.f32_const(0);
  std::array<V, 3> size{};
  for (usize a = 0; a < 3; ++a) size[a] = unary(6, ray.direction[a]);
  V xy = s_.m.cmp(c, pred::kOge, size[0], size[1]);
  V xz = s_.m.cmp(c, pred::kOge, size[0], size[2]);
  V yz = s_.m.cmp(c, pred::kOge, size[1], size[2]);
  V z0 = s_.m.bin(c, Bin::And, xy, xz);
  V on = s_.m.bool_const(true);
  V not_xy = s_.m.bin(c, Bin::Xor, xy, on);
  V z1 = s_.m.bin(c, Bin::And, not_xy, yz);
  // Component (kz + n) % 3 of `q`.
  auto pick = [&](const std::array<V, 3>& q, usize n) {
    V rest = s_.m.select(c, z1, q[(1 + n) % 3], q[(2 + n) % 3]);
    return s_.m.select(c, z0, q[n % 3], rest);
  };
  V dz = pick(ray.direction, 0);
  V backwards = s_.m.cmp(c, pred::kOlt, dz, fzero);
  // (x, y, z) of `q`: the two after the largest axis, swapped for a
  // ray that runs backwards along it.
  auto axes = [&](const std::array<V, 3>& q) {
    V x = pick(q, 1);
    V y = pick(q, 2);
    V r0 = s_.m.select(c, backwards, y, x);
    V r1 = s_.m.select(c, backwards, x, y);
    V r2 = pick(q, 0);
    return std::array<V, 3>{r0, r1, r2};
  };
  std::array<V, 3> d = axes(ray.direction);
  V sz = pick(ray.inverse, 0);
  V sx = s_.m.bin(c, Bin::Mul, d[0], sz);
  V sy = s_.m.bin(c, Bin::Mul, d[1], sz);
  std::vector<std::array<V, 3>> sheared;
  sheared.reserve(3);
  for (const std::array<V, 3>& r0 : p) {
    std::array<V, 3> r = axes(r0);
    V x = s_.m.bin(c, Bin::Mul, sx, r[2]);
    x = s_.m.bin(c, Bin::Sub, r[0], x);
    V y = s_.m.bin(c, Bin::Mul, sy, r[2]);
    y = s_.m.bin(c, Bin::Sub, r[1], y);
    V z = s_.m.bin(c, Bin::Mul, sz, r[2]);
    sheared.push_back({x, y, z});
  }
  V ax = sheared[0][0], ay = sheared[0][1], az = sheared[0][2];
  V bx = sheared[1][0], by = sheared[1][1], bz = sheared[1][2];
  V cx = sheared[2][0], cy = sheared[2][1], cz = sheared[2][2];
  // p * q - r * s.
  auto cross = [&](V p, V q, V r, V s) {
    V a = s_.m.bin(c, Bin::Mul, p, q);
    V b = s_.m.bin(c, Bin::Mul, r, s);
    return s_.m.bin(c, Bin::Sub, a, b);
  };
  V u = cross(cx, by, cy, bx);
  V v = cross(ax, cy, ay, cx);
  V w = cross(bx, ay, by, ax);
  auto any = [&](u8 p) {
    V a = s_.m.cmp(c, p, u, fzero);
    V b = s_.m.cmp(c, p, v, fzero);
    V d = s_.m.cmp(c, p, w, fzero);
    a = s_.m.bin(c, Bin::Or, a, b);
    return s_.m.bin(c, Bin::Or, a, d);
  };
  V behind = any(pred::kOlt);
  V before = any(pred::kOgt);
  V outside = s_.m.bin(c, Bin::And, behind, before);
  V inside = s_.m.bin(c, Bin::Xor, outside, on);
  V det = s_.m.bin(c, Bin::Add, v, w);
  det = s_.m.bin(c, Bin::Add, u, det);
  V t = s_.m.bin(c, Bin::Mul, u, az);
  V t2 = s_.m.bin(c, Bin::Mul, v, bz);
  t = s_.m.bin(c, Bin::Add, t, t2);
  t2 = s_.m.bin(c, Bin::Mul, w, cz);
  t = s_.m.bin(c, Bin::Add, t, t2);
  // The distance is not negative: the numerator has the
  // denominator's sign (or is 0). Ordered compares: a denominator
  // of 0 or a NaN is a miss.
  V front = s_.m.cmp(c, pred::kOgt, det, fzero);
  V front_ahead = s_.m.cmp(c, pred::kOge, t, fzero);
  front = s_.m.bin(c, Bin::And, front, front_ahead);
  V back = s_.m.cmp(c, pred::kOlt, det, fzero);
  V back_ahead = s_.m.cmp(c, pred::kOle, t, fzero);
  back = s_.m.bin(c, Bin::And, back, back_ahead);
  V ahead = s_.m.bin(c, Bin::Or, front, back);
  V hit = s_.m.bin(c, Bin::And, inside, ahead);
  std::array<V, 4> miss{};
  for (usize n = 0; n < 4; ++n) miss[n] = s_.m.f32_const(std::bit_cast<u32>(bvh::kMiss[n]));
  std::array<V, 4> out{t, det, v, w};
  std::array<V, 4> result{};
  for (usize n = 0; n < 4; ++n) {
    V fl = s_.m.select(c, hit, out[n], miss[n]);
    result[n] = as_int(fl);
  }
  return result;
}

}  // namespace larp::shader::emit::lower
