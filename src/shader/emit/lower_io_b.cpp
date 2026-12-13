// `impl Lower`, lower.rs 13614 to 14311: what reads an image load, a cube's
// direction and buffer accesses (`image_load_read_as_int`, `cube_direction`,
// `buffer_atomic`, `buffer`).
#include <algorithm>
#include <bit>
#include <string>

#include "lower_impl.h"

namespace larp::shader::emit::lower {

namespace {

using gfx10::Operand;

// `Reg::V(reg + k as u8)`: the register number wraps at 8 bits as the Rust's release build.
[[nodiscard]] ir::Reg vreg(u8 reg, usize k) { return ir::Reg::v(static_cast<u8>(reg + static_cast<u8>(k))); }

// `1u8 << count` less one, as the Rust's release build (the shift amount modulo 8).
[[nodiscard]] u8 low_mask(u32 count) { return static_cast<u8>(static_cast<u8>(1u << (count & 7)) - 1); }

}  // namespace

// Whether `inst` is an `image_load`/`image_load_mip` (non-d16) whose
// loaded channels are consumed exclusively as integer values.
//
// Declaring integer textures (`R32_UINT`, `R16_UINT`, `R8_UINT`, ...) with
// `ElementType::F32` (`0x409`) and `textureLoad.f32` compiles under Vulkan
// (`vkd3d-proton`) to `OpTypeImage %float` + `OpImageFetch %v4float` against
// a `VK_FORMAT_*_UINT` view (`VUID-vkCmdDraw-None-08611`), corrupting
// integer texel reads such as local-light shadow masks and tiled light
// grids. When every use of the loaded value(s) is integer-only (after
// following type-neutral moves/selects/bitwise ops), lower the load with
// `ElementType::U32` (`0x405`) and `textureLoad.i32` instead.
bool Lower::image_load_read_as_int(const ir::Inst& inst) {
  const auto* f = std::get_if<gfx10::fields::Image>(&inst.fields);
  if (f == nullptr || f->data.kind != Operand::Vector) return false;
  const u8 reg = f->data.code;
  const std::string_view name = inst.name();
  if (f->d16 || !(name == "image_load" || name == "image_load_mip")) return false;
  const u8 count = static_cast<u8>(std::popcount(f->dmask));
  if (count == 0) return false;
  const ir::Program& p = x_.p;
  const Readers& r = readers_;
  std::set<ir::Value> seen;
  std::vector<ir::Value> work;
  for (u8 k = 0; k < count; ++k) {
    if (const std::optional<ir::Value> v = inst.write(vreg(reg, k))) {
      if (seen.insert(*v).second) work.push_back(*v);
    }
  }
  if (work.empty()) return false;
  bool saw_int = false;
  while (!work.empty()) {
    const ir::Value val = work.back();
    work.pop_back();
    if (const auto phis = r.phis.find(val); phis != r.phis.end()) {
      for (const ir::Value phi : phis->second) {
        if (seen.insert(phi).second) work.push_back(phi);
      }
    }
    const auto insts = r.insts.find(val);
    if (insts == r.insts.end()) continue;
    for (const auto& [b, i] : insts->second) {
      const ir::Inst& u = p.blocks[b].insts[i];
      const std::vector<ir::Reg> operands = ir::operand_reads(p, u);
      std::vector<ir::Reg> regs;
      for (const auto& rd : u.reads) {
        if (rd.second == val && std::find(operands.begin(), operands.end(), rd.first) != operands.end()) {
          regs.push_back(rd.first);
        }
      }
      if (regs.empty()) continue;
      if (is_type_neutral_passthrough(u, regs)) {
        for (const auto& [wr, w] : u.writes) {
          if ((wr.is_v() || wr.is_s()) && seen.insert(w).second) work.push_back(w);
        }
        continue;
      }
      if (is_int_only_consumer(u, regs)) {
        saw_int = true;
        continue;
      }
      return false;
    }
  }
  return saw_int;
}

// The direction a cube sample's face coordinates stand for: the
// console takes s and t in [1, 2] (`v_cubesc`/`v_cubetc` over
// `|v_cubema|`, plus 1.5) and the face id (`v_cubeid`), which the
// host's cube sampling turns back into the same texel.
// shortcut: the view is taken as a cube, not a cube array (whose face
// operand adds 8 x the slice).
std::array<V, 3> Lower::cube_direction(V s, V t, V face) {
  const usize c = cur_;
  const auto k = [&](f32 v) -> V { return s_.m.f32_const(std::bit_cast<u32>(v)); };
  const V two = k(2.0f);
  const V three = k(3.0f);
  V u = s_.m.bin(c, Bin::Mul, s, two);
  u = s_.m.bin(c, Bin::Sub, u, three);
  V v = s_.m.bin(c, Bin::Mul, t, two);
  v = s_.m.bin(c, Bin::Sub, v, three);
  const V z = s_.m.f32_const(0x8000'0000u);
  const V nu = s_.m.bin(c, Bin::Sub, z, u);
  const V nv = s_.m.bin(c, Bin::Sub, z, v);
  const V one = k(1.0f);
  const V mone = k(-1.0f);
  const V f = s_.m.cast(c, Cast::FpToUi, face, s_.t.i32);
  // Per face +x, -x, +y, -y, +z, -z.
  const std::array<std::array<V, 6>, 3> table{{
      {one, mone, u, u, u, nu},
      {nv, nv, one, mone, nv, nv},
      {nu, u, v, nv, one, mone},
  }};
  std::array<V, 3> out{};
  for (usize row = 0; row < 3; ++row) {
    V r = table[row][0];
    for (usize n = 1; n < 6; ++n) {
      const V kn = s_.m.i32_const(static_cast<u32>(n));
      const V is = s_.m.cmp(c, pred::kEq, f, kn);
      r = s_.m.select(c, is, table[row][n], r);
    }
    out[row] = r;
  }
  return out;
}

// A buffer atomic `op` (an `atomicBinOp` operation, or `u32::MAX` for
// compare-exchange, whose `vals` are new then compare) through `h` at
// `coords`, in the current block: the value the memory held.
V Lower::buffer_atomic(u32 op, V h, std::array<V, 3> coords, std::span<const V> vals) {
  const bitcode::Ty i32t = s_.t.i32;
  if (op == 0xFFFF'FFFFu) {
    std::vector<V> args{h};
    args.insert(args.end(), coords.begin(), coords.end());
    args.push_back(vals[1]);
    args.push_back(vals[0]);
    return s_.op(cur_, "atomicCompareExchange.i32", Attr::NoUnwind, i32t, 79, args);
  }
  const V code = s_.m.i32_const(op);
  std::vector<V> args{h, code};
  args.insert(args.end(), coords.begin(), coords.end());
  args.push_back(vals[0]);
  return s_.op(cur_, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, args);
}

void Lower::buffer(const ir::Inst& inst, usize b, usize i) {
  trace::record_rule(trace::RuleId::LowerBuf);
  const auto* fields = std::get_if<gfx10::fields::Buffer>(&inst.fields);
  if (fields == nullptr) panic("unreachable");
  const std::optional<Operand>& data = fields->data;
  const Operand addr = fields->addr;
  const Operand soffset = fields->soffset;
  const u16 offset = fields->offset;
  const bool offen = fields->offen;
  const bool idxen = fields->idxen;
  const std::optional<u8> format = fields->format;
  const std::string_view name = inst.name();
  if (name == "buffer_gl0_inv" || name == "buffer_gl1_inv") {
    // The host has no console buffer cache to invalidate.
    return;
  }
  if (fields->lds || fields->tfe) fail("a buffer access to LDS or with tfe");
  if (format.has_value() && !name.starts_with("tbuffer_load_format_")) fail(name);
  const resource::Site site{b, i};
  const std::optional<V> guard = this->guard(b, i);
  const usize c = cur_;
  const bool store = name.starts_with("buffer_store_");
  // DXIL atomic operations: add, and, or, xor, signed and unsigned
  // min and max, exchange; compare-exchange apart.
  std::optional<u32> atomic;
  if (name.starts_with("buffer_atomic_")) {
    const std::string_view op = name.substr(14);
    if (op == "add") {
      atomic = 0;
    } else if (op == "and") {
      atomic = 1;
    } else if (op == "or") {
      atomic = 2;
    } else if (op == "xor") {
      atomic = 3;
    } else if (op == "smin") {
      atomic = 4;
    } else if (op == "smax") {
      atomic = 5;
    } else if (op == "umin") {
      atomic = 6;
    } else if (op == "umax") {
      atomic = 7;
    } else if (op == "swap") {
      atomic = 8;
    } else if (op == "cmpswap") {
      atomic = 0xFFFF'FFFFu;
    } else {
      fail(name);
    }
  }
  // Byte and 16-bit accesses: bits, and whether a load sign-extends.
  std::optional<std::pair<u32, bool>> narrow;
  if (name == "buffer_load_ubyte" || name == "buffer_store_byte") {
    narrow = {8, false};
  } else if (name == "buffer_load_sbyte") {
    narrow = {8, true};
  } else if (name == "buffer_load_ushort" || name == "buffer_store_short") {
    narrow = {16, false};
  } else if (name == "buffer_load_sshort") {
    narrow = {16, true};
  }
  // d16: two 16-bit channels per VGPR, low half first.
  const bool d16 = name.starts_with("buffer_") && name.find("_format_d16_") != std::string_view::npos;
  std::string plain(name);
  for (usize at = plain.find("_format_d16_"); at != std::string::npos; at = plain.find("_format_d16_", at + 8)) {
    plain.replace(at, 12, "_format_");
  }
  bool typed = false;
  u32 count = 0;
  {
    std::optional<std::string_view> rest;
    const std::string_view pv = plain;
    if (pv.starts_with("buffer_load_")) {
      rest = pv.substr(12);
    } else if (pv.starts_with("buffer_store_")) {
      rest = pv.substr(13);
    } else if (pv.starts_with("tbuffer_load_")) {
      rest = pv.substr(13);
    }
    if (atomic.has_value() || narrow.has_value()) {
      typed = false, count = 1;
    } else if (rest == "dword") {
      typed = false, count = 1;
    } else if (rest == "dwordx2") {
      typed = false, count = 2;
    } else if (rest == "dwordx3") {
      typed = false, count = 3;
    } else if (rest == "dwordx4") {
      typed = false, count = 4;
    } else if (rest == "format_x") {
      typed = true, count = 1;
    } else if (rest == "format_xy") {
      typed = true, count = 2;
    } else if (rest == "format_xyz") {
      typed = true, count = 3;
    } else if (rest == "format_xyzw") {
      typed = true, count = 4;
    } else {
      fail(name);
    }
  }
  if (addr.kind != Operand::Vector) fail("a buffer address");
  const u8 areg = addr.code;
  const auto vaddr = [&](u8 k) -> V {
    const ir::Value v = some_or(inst.read(vreg(areg, k)), "a buffer address");
    return i32_of(v);
  };
  std::optional<V> index;
  if (idxen) index = vaddr(0);
  V off = s_.m.i32_const(u32{offset});
  if (offen) {
    const V o = vaddr(idxen ? 1 : 0);
    off = s_.m.bin(c, Bin::Add, off, o);
  }
  if (!((soffset.kind == Operand::Scalar && soffset.code == gfx10::kNull) ||
        (soffset.kind == Operand::Const && soffset.code == 128))) {
    const V so = operand(inst, soffset);
    off = s_.m.bin(c, Bin::Add, off, so);
  }
  const auto src_at = descriptors_.find({site, false});
  if (src_at == descriptors_.end()) fail("an untracked buffer");
  const resource::Source& src = *src_at->second;
  const UsedResource* used = used_kind(src);
  bool scalar_uint = typed && !d16 && used != nullptr && used->kind == ResourceType::Uav;
  if (scalar_uint) {
    scalar_uint = by_hash::current_lowering().uint_buffer ==
                  std::optional<std::pair<u8, u32>>(std::pair<u8, u32>{used->user_data, used->table_offset_dwords});
  }
  if (scalar_uint) {
    const auto place = table_place(src);
    scalar_uint = place.has_value() && place->second == used->table_offset_dwords;
  }
  // Sixteen bits a channel through a view loaded from a fixed place of
  // a table, where every access through that place moves halves: the
  // bits go as they are, as unsigned integers through an unsigned
  // handle, and the host is told the place, where it shows a 16-bit
  // float or signed view as its unsigned twin
  // (`HostShader::half_views`).
  std::optional<std::pair<u8, u32>> half;
  if (typed) half = half_place(src, inst);
  const bool halves = half.has_value();
  const auto [base, extra] = built_offset(src);
  if (base != 0) {
    const V bk = s_.m.i32_const(base);
    off = s_.m.bin(c, Bin::Add, off, bk);
  }
  if (extra) off = s_.m.bin(c, Bin::Add, off, *extra);
  // A buffer the program picks from the view heap by an index it
  // computes: no used-resource entry gives its stride, the host's
  // table by heap slot does; the access becomes a raw one at the
  // element's byte. (Also tells the host this shader reads such
  // buffers.)
  const std::optional<V> heap_stride = slot_stride(src);
  if (heap_stride && index && !typed && used == nullptr) {
    const V at = s_.m.bin(c, Bin::Mul, *index, *heap_stride);
    off = s_.m.bin(c, Bin::Add, at, off);
    index = std::nullopt;
  }
  // A structured buffer by its used-resource entry's stride: raw
  // bytes too. The host makes its buffer views raw (a raw read
  // through a structured view gives zeros on NVIDIA), and one kind
  // of view can then serve every shader that reads the buffer.
  if (index && used != nullptr && !typed && used->kind != ResourceType::Cbv && used->stride >= 4 &&
      used->stride % 4 == 0) {
    const V k = s_.m.i32_const(used->stride);
    const V at = s_.m.bin(c, Bin::Mul, *index, k);
    off = s_.m.bin(c, Bin::Add, at, off);
    index = std::nullopt;
  }
  if (used != nullptr && used->kind == ResourceType::Cbv && !typed) {
    // A constant buffer read per lane (a dynamically indexed array).
    // shortcut: the console's CBV descriptor is taken to have a 16-byte
    // stride, as the vector loads of whole rows suggest.
    V byte = off;
    if (index) {
      const V sixteen = s_.m.i32_const(16);
      const V rows = s_.m.bin(c, Bin::Mul, *index, sixteen);
      byte = s_.m.bin(c, Bin::Add, rows, off);
    }
    if (!data || data->kind != Operand::Vector) fail("a buffer result");
    const u8 reg = data->code;
    // A table's constant view: its bytes where they lie
    // (`table_constants`).
    const std::optional<std::pair<V, V>> placed = table_constants(src);
    if (placed) note_constants(src, std::nullopt);
    const V h = placed ? placed->first : handle(site, src, false, {13u, 0x1'0000u});
    for (u32 k = 0; k < count; ++k) {
      const V four = s_.m.i32_const(4 * k);
      const V a = s_.m.bin(c, Bin::Add, byte, four);
      const V x = placed ? constants_dword(h, placed->second, a) : cbuffer_dword(h, a);
      write(inst, vreg(reg, k), x, guard);
    }
    return;
  }
  const bool uav = store || atomic.has_value() || (used != nullptr && used->kind == ResourceType::Uav);
  const u32 u = uav ? 0x1000u : 0u;
  const V iu = s_.m.undef(s_.t.i32);
  // A raw buffer (stride 1) by index: the index is the byte.
  if (!typed && index && used != nullptr && used->stride == 1) {
    off = s_.m.bin(c, Bin::Add, *index, off);
    index = std::nullopt;
  }
  // Every access through a raw handle (all but typed ones through a
  // format view) reads and writes at its byte plus the bytes the
  // host's raw view begins before the console's view
  // (`shader.rs` `SLOT_SHIFTS`). One kind of view, raw, then serves
  // every access to an untyped buffer. (An access still by index has
  // no stride the code or the host knows, and stops below.)
  if ((!typed || format.has_value()) && !index) {
    if (const std::optional<V> shift = view_shift(src)) off = shifted(off, *shift);
  }
  if (narrow) {
    const u32 bits = narrow->first;
    const bool signed_ = narrow->second;
    // Below a dword: raw buffers are read and written in dwords on
    // 4 bytes, so the dword that holds the value is read and
    // shifted, or changed with two atomic operations that touch
    // only the value's own bits (other lanes may write the rest of
    // the dword at the same time). A 16-bit value at a dword's
    // last byte continues in the next dword.
    if (index) fail("a byte or 16-bit buffer access by index");
    const V byte = off;
    const V h = handle(site, src, false, {11u | u, 0u});
    const V k3 = s_.m.i32_const(3);
    const V within = s_.m.bin(c, Bin::And, byte, k3);
    const V aligned = s_.m.bin(c, Bin::Sub, byte, within);
    const V shift = s_.m.bin(c, Bin::Shl, within, k3);
    const V four = s_.m.i32_const(4);
    const V next = s_.m.bin(c, Bin::Add, aligned, four);
    const V ones = s_.m.i32_const(bits == 8 ? 0xffu : 0xffffu);
    const V zero = s_.m.i32_const(0);
    const V k8 = s_.m.i32_const(8);
    const V straddles = s_.m.cmp(c, pred::kEq, within, k3);
    if (!store) {
      const V mask = s_.m.i8_const(1);
      const V align = s_.m.i32_const(4);
      const auto dword = [&](V at) -> V {
        const V r = s_.op(c, "rawBufferLoad.f32", Attr::ReadOnly, s_.t.res_ret, 139, {h, at, iu, mask, align});
        const V f = s_.m.extract(c, r, 0);
        return as_int(f);
      };
      const V low = dword(aligned);
      V x = s_.m.bin(c, Bin::LShr, low, shift);
      if (bits == 16) {
        V high = dword(next);
        high = s_.m.bin(c, Bin::Shl, high, k8);
        high = s_.m.select(c, straddles, high, zero);
        x = s_.m.bin(c, Bin::Or, x, high);
      }
      x = s_.m.bin(c, Bin::And, x, ones);
      if (signed_) {
        const V up = s_.m.i32_const(32 - bits);
        x = s_.m.bin(c, Bin::Shl, x, up);
        x = s_.m.bin(c, Bin::AShr, x, up);
      }
      if (!data || data->kind != Operand::Vector) fail("a buffer result");
      write(inst, ir::Reg::v(data->code), x, guard);
      return;
    }
    const Operand d = some_or(data, "buffer store data");
    V v = vgprs(inst, d, 1)[0];
    v = s_.m.bin(c, Bin::And, v, ones);
    const V all = s_.m.i32_const(0xFFFF'FFFFu);
    const V clear = s_.m.bin(c, Bin::Shl, ones, shift);
    const V keep = s_.m.bin(c, Bin::Xor, clear, all);
    const V set = s_.m.bin(c, Bin::Shl, v, shift);
    const V keep_next = s_.m.i32_const(0xffff'ff00u);
    const V set_next = s_.m.bin(c, Bin::LShr, v, k8);
    const V and_ = s_.m.i32_const(1);
    const V or_ = s_.m.i32_const(2);
    const bitcode::Ty i32t = s_.t.i32;
    const auto at = begin_guarded(guard);
    {
      const std::array<std::pair<V, V>, 2> steps{{{and_, keep}, {or_, set}}};
      for (const auto& [op, x] : steps) {
        s_.op(cur_, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, {h, op, aligned, iu, iu, x});
      }
    }
    if (bits == 16) {
      const auto second = begin_guarded(straddles);
      const std::array<std::pair<V, V>, 2> steps{{{and_, keep_next}, {or_, set_next}}};
      for (const auto& [op, x] : steps) {
        s_.op(cur_, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, {h, op, next, iu, iu, x});
      }
      (void)end_guarded(second, {});
    }
    (void)end_guarded(at, {});
    return;
  }
  if (atomic) {
    const u32 op = *atomic;
    const Operand d = some_or(data, "buffer atomic data");
    const std::vector<V> vals = vgprs(inst, d, op == 0xFFFF'FFFFu ? 2 : 1);
    if (index) fail("a structured buffer of unknown stride");
    const V h = handle(site, src, false, {11u | u, 0u});
    const std::array<V, 3> coords{off, iu, iu};
    if (d.kind != Operand::Vector) fail("buffer atomic data");
    const u8 reg = d.code;
    const bool returns = fields->cache.glc;
    V old{};
    {
      const std::optional<ir::Value> v = inst.read(ir::Reg::v(reg));
      if (v && returns) {
        old = i32_of(*v);
      } else {
        old = s_.m.i32_const(0);
      }
    }
    // A view the program picks from the heap that the host made
    // typed: the title's view of a 32-bit integer format (the
    // host's table of strides marks it, `integer_view`,
    // with a stride of 4), as `RWBuffer<uint>` atomics reach it.
    // The console's atomics ignore the view's format; the host's
    // raw access through a typed view is not defined (GPU-based
    // validation: "UAV Dimension Expected: RawBuffer, UAV Dimension
    // In Descriptor: TypedBuffer"). Through such a view the atomic
    // is a typed one at the element, the byte over 4; through any
    // other it stays raw.
    std::optional<std::tuple<V, V, V>> typed_view;
    {
      const std::optional<std::pair<V, V>> integer = integer_view(src);
      if (heap_stride && integer) {
        const V four = s_.m.i32_const(4);
        const V by_four = s_.m.cmp(c, pred::kEq, *heap_stride, four);
        const V typed_v = s_.m.bin(c, Bin::And, integer->first, by_four);
        const V two = s_.m.i32_const(2);
        const V element = s_.m.bin(c, Bin::LShr, off, two);
        typed_view = std::tuple<V, V, V>{typed_v, integer->second, element};
      }
    }
    const auto at = begin_guarded(guard);
    V r{};
    if (!typed_view) {
      r = buffer_atomic(op, h, coords, vals);
    } else {
      const auto [typed_v, signed_, element] = *typed_view;
      const usize on_typed = s_.m.new_block();
      const usize on_uint = s_.m.new_block();
      const usize on_sint = s_.m.new_block();
      const usize on_raw = s_.m.new_block();
      const usize join = s_.m.new_block();
      s_.m.terminate(cur_, Term::cond_br(typed_v, on_typed, on_raw));
      s_.m.terminate(on_typed, Term::cond_br(signed_, on_sint, on_uint));
      // One 32-bit integer a element, of the view's sign: a
      // handle of the other is a mismatch of its own ("Component
      // Type Expected: UINT, Component Type In Descriptor: SINT").
      std::vector<std::pair<V, usize>> ends;
      const std::array<std::pair<usize, u32>, 2> sides{{{on_uint, 0x105u}, {on_sint, 0x104u}}};
      for (const auto& [block, component] : sides) {
        cur_ = block;
        const V th = handle(site, src, false, {10u | 0x1000u, component});
        const V ra = buffer_atomic(op, th, {element, iu, iu}, vals);
        ends.emplace_back(ra, cur_);
        s_.m.terminate(cur_, Term::br(join));
      }
      cur_ = on_raw;
      const V ra = buffer_atomic(op, h, coords, vals);
      ends.emplace_back(ra, cur_);
      s_.m.terminate(cur_, Term::br(join));
      cur_ = join;
      const bitcode::Ty i32t = s_.t.i32;
      const V phi = s_.m.phi(join, i32t);
      s_.m.set_phi(phi, std::move(ends));
      r = phi;
    }
    const std::pair<V, V> pairs[] = {{r, old}};
    r = end_guarded(at, pairs)[0];
    if (returns) write(inst, ir::Reg::v(reg), r, std::nullopt);
    return;
  }
  if (store) {
    const u32 regs = d16 ? (count + 1) / 2 : count;
    const Operand d = some_or(data, "buffer store data");
    std::vector<V> vals = vgprs(inst, d, static_cast<u8>(regs));
    if (d16) {
      // Moving halves (`halves`), each 16 bits as they are.
      // Otherwise d16 data is taken as f16, widened for the 32-bit
      // float store; through a view of an integer format the
      // program picks from the heap, as the host's table of
      // strides marks it (`integer_view`), it is a 16-bit
      // integer, zero- or sign-extended (VIctory 4243a96a, by
      // cool_fox 9a6c829d6: the face network keeps its tensors in
      // UINT views). The handle stays a float one, whose bits the
      // drivers pass.
      // shortcut: a view a table holds at a place not every access
      // through which moves halves, or that the program picks from
      // a table at run time, is still taken as one of floats.
      std::optional<std::pair<V, V>> integer;
      if (typed && !halves) integer = integer_view(src);
      std::vector<V> wide;
      for (u32 k = 0; k < count; ++k) {
        V x = vals[k / 2];
        if (k % 2 == 1) {
          const V k16 = s_.m.i32_const(16);
          x = s_.m.bin(c, Bin::LShr, x, k16);
        }
        if (halves) {
          const V low = s_.m.i32_const(0xffff);
          wide.push_back(s_.m.bin(c, Bin::And, x, low));
          continue;
        }
        const bitcode::Ty f32t = s_.t.f32;
        const V f = s_.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, {x});
        V w = as_int(f);
        if (integer) {
          const auto [int_, signed_] = *integer;
          const V k16 = s_.m.i32_const(16);
          const V low = s_.m.i32_const(0xFFFF);
          const V zero_ext = s_.m.bin(c, Bin::And, x, low);
          const V up = s_.m.bin(c, Bin::Shl, x, k16);
          const V sign_ext = s_.m.bin(c, Bin::AShr, up, k16);
          const V n = s_.m.select(c, signed_, sign_ext, zero_ext);
          w = s_.m.select(c, int_, n, w);
        }
        wide.push_back(w);
      }
      vals = std::move(wide);
    }
    std::vector<V> args;
    u32 op = 0;
    std::string_view op_name;
    if (typed) {
      // shortcut: typed stores are taken to write all four channels
      // of a float format.
      if (count != 4 || offen || offset != 0) fail("a typed buffer store of some channels or at an offset");
      if (scalar_uint) {
        // DXIL requires a full typed-store mask even for a scalar UAV.
        args.push_back(handle(site, src, false, {10u | u, 0x105u}));
        // (`unwrap_or` makes its zero whether or not there is an index)
        const V zero = s_.m.i32_const(0);
        args.push_back(index.value_or(zero));
        args.push_back(iu);
        args.insert(args.end(), vals.begin(), vals.end());
        op = 69, op_name = "bufferStore.i32";
      } else if (half) {
        // Four unsigned integers.
        half_views_.insert(*half);
        half_accesses_ += 1;
        args.push_back(handle(site, src, false, {10u | u, 0x405u}));
        const V zero = s_.m.i32_const(0);
        args.push_back(index.value_or(zero));
        args.push_back(iu);
        args.insert(args.end(), vals.begin(), vals.end());
        op = 69, op_name = "bufferStore.i32";
      } else {
        args.push_back(handle(site, src, false, {10u | u, 0x409u}));
        const V zero = s_.m.i32_const(0);
        args.push_back(index.value_or(zero));
        args.push_back(iu);
        for (const V x : vals) args.push_back(as_float(x));
        op = 69, op_name = "bufferStore.f32";
      }
    } else {
      if (index) fail("a structured buffer of unknown stride");
      args.push_back(handle(site, src, false, {11u | u, 0u}));
      args.push_back(off);
      args.push_back(iu);
      args.insert(args.end(), vals.begin(), vals.end());
      args.resize(3 + 4, iu);
      op = 140, op_name = "rawBufferStore.i32";
    }
    args.push_back(s_.m.i8_const(typed ? u8{0xF} : low_mask(count)));
    if (!typed) args.push_back(s_.m.i32_const(4));
    const auto at = begin_guarded(guard);
    const bitcode::Ty void_ = s_.t.void_;
    s_.op(cur_, op_name, Attr::NoUnwind, void_, op, args);
    (void)end_guarded(at, {});
    return;
  }
  if (format) {
    const u8 f = *format;
    if (index) fail("a typed-format load by index");
    const V h = handle(site, src, false, {11u | u, 0u});
    if (!data || data->kind != Operand::Vector) fail("a buffer result");
    const u8 reg = data->code;
    const std::vector<V> xs = format_load(h, off, f, count);
    for (usize k = 0; k < xs.size(); ++k) write(inst, vreg(reg, k), xs[k], guard);
    return;
  }
  V r{};
  if (typed) {
    if (offen || off.kind == V::Inst || offset != 0) fail("a typed buffer load at an offset");
    if (uav) s_.flags |= flags::kTypedUavLoads;
    // (`unwrap_or` makes its zero whether or not there is an index)
    const V zero = s_.m.i32_const(0);
    const V element = index.value_or(zero);
    if (scalar_uint || halves) {
      if (half) {
        half_views_.insert(*half);
        half_accesses_ += 1;
      }
      const u32 kind = scalar_uint ? 0x105u : 0x405u;
      const V h = handle(site, src, false, {10u | u, kind});
      const bitcode::Ty i32t = s_.t.i32;
      const bitcode::Ty ret = s_.m.named_struct("dx.types.ResRet.i32", std::vector<bitcode::Ty>(5, i32t));
      r = s_.op(c, "bufferLoad.i32", Attr::ReadOnly, ret, 68, {h, element, iu});
    } else {
      const V h = handle(site, src, false, {10u | u, 0x409u});
      r = s_.op(c, "bufferLoad.f32", Attr::ReadOnly, s_.t.res_ret, 68, {h, element, iu});
    }
  } else {
    const V mask = s_.m.i8_const(low_mask(count));
    const V align = s_.m.i32_const(4);
    if (index) fail("a structured buffer of unknown stride");
    const V h = handle(site, src, false, {11u | u, 0u});
    r = s_.op(c, "rawBufferLoad.f32", Attr::ReadOnly, s_.t.res_ret, 139, {h, off, iu, mask, align});
  }
  if (!data || data->kind != Operand::Vector) fail("a buffer result");
  const u8 reg = data->code;
  if (d16) {
    // Two f16 channels per VGPR (an odd last high half 0); moving
    // halves (`halves`), the 16 bits of each as they are, and so
    // the low 16 bits of each through an integer view the program
    // picks from the heap (see the stores above).
    std::optional<std::pair<V, V>> integer;
    if (typed && !halves) integer = integer_view(src);
    const V k16 = s_.m.i32_const(16);
    for (u32 k = 0; k < (count + 1) / 2; ++k) {
      std::optional<V> x;
      const u32 end = std::min(2 * k + 2, count);
      for (u32 ch = end; ch-- > 2 * k;) {
        const V f = s_.m.extract(c, r, ch);
        V h{};
        if (halves) {
          const V low = s_.m.i32_const(0xffff);
          h = s_.m.bin(c, Bin::And, f, low);
        } else {
          // (rounded to nearest even by the memory unit, as image d16 data)
          const V hb = f16_bits(f, false);
          if (integer) {
            const V bits = as_int(f);
            V low = s_.m.i32_const(0xffff);
            low = s_.m.bin(c, Bin::And, bits, low);
            h = s_.m.select(c, integer->first, low, hb);
          } else {
            h = hb;
          }
        }
        if (x) {
          const V hi = s_.m.bin(c, Bin::Shl, *x, k16);
          x = s_.m.bin(c, Bin::Or, h, hi);
        } else {
          x = h;
        }
      }
      write(inst, vreg(reg, k), must(x, "a channel"), guard);
    }
    return;
  }
  for (u32 k = 0; k < count; ++k) {
    V x = s_.m.extract(c, r, k);
    if (!(scalar_uint || halves)) x = as_int(x);
    write(inst, vreg(reg, k), x, guard);
  }
}

}  // namespace larp::shader::emit::lower
