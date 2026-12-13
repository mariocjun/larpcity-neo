// `impl Lower`, lower.rs 12508 to 13612: interpolations and image accesses
// (`interp`, `per_vertex`, `interpolated`, `eval_channel`, `vertex_input`,
// `low_half`, `image`).
#include <algorithm>
#include <bit>
#include <string>

#include "larp/shader/emit/sampler.h"
#include "lower_impl.h"

namespace larp::shader::emit::lower {

namespace {

using gfx10::Operand;

// `Reg::V(reg + k as u8)`: the register number wraps at 8 bits as the Rust's release build.
[[nodiscard]] ir::Reg vreg(u8 reg, usize k) { return ir::Reg::v(static_cast<u8>(reg + static_cast<u8>(k))); }

[[nodiscard]] u32 count_ones(u8 x) { return static_cast<u32>(std::popcount(x)); }
[[nodiscard]] u32 trailing_zeros(u8 x) { return x == 0 ? 8u : static_cast<u32>(std::countr_zero(x)); }
[[nodiscard]] usize div_ceil2(usize n) { return (n + 1) / 2; }

// Whether the console's immediate sampler with words 0 and 2 (SQ_IMG_SAMP_WORD0-3) takes a
// point sample by rounding its scaled coordinate from one level (#4426): truncation bit (word 0,
// bit 27) clear, point magnification and minification (word 2, bits 20-23), and point or no mip
// filter (word 2, bits 26-27).
[[nodiscard]] constexpr bool point_rounds(u32 word0, u32 word2) noexcept {
  return (word0 & (u32{1} << 27)) == 0 && ((word2 >> 20) & 0xFu) == 0 && ((word2 >> 26) & 3u) <= 1u;
}
static_assert(point_rounds(2u | (2u << 3) | (2u << 6), 0u));
static_assert(!point_rounds((2u | (2u << 3) | (2u << 6)) | (u32{1} << 27), 0u));
static_assert(!point_rounds(2u | (2u << 3) | (2u << 6), u32{1} << 20));
static_assert(!point_rounds(2u | (2u << 3) | (2u << 6), u32{1} << 22));
static_assert(!point_rounds(2u | (2u << 3) | (2u << 6), u32{2} << 26));

}  // namespace

void Lower::interp(const ir::Inst& inst, resource::Site site) {
  trace::record_rule(trace::RuleId::LowerInterpExport);
  const auto found = interps_.find(site);
  if (found == interps_.end()) fail("the first half of an interpolation");
  const io::Interp& interp = *found->second;
  const std::string_view name = inst.name();
  Operand dst;
  std::optional<Operand> src;
  if (const auto* f = std::get_if<gfx10::fields::Vintrp>(&inst.fields)) {
    dst = f->dst;
    src = f->src;
  } else if (const auto* v = std::get_if<gfx10::Valu>(&inst.fields)) {
    if (v->abs != 0 || v->neg != 0) fail("interpolation operand modifiers");
    dst = some_or(v->dst, "an interpolation");
    src = v->src.size() > 1 ? std::optional<Operand>(v->src[1]) : std::nullopt;
  } else {
    panic("unreachable");
  }
  if (dst.kind != Operand::Vector) fail("an interpolation");
  const u8 reg = dst.code;
  // A float operand of the instruction.
  const auto float_ = [&](std::optional<Operand> op) -> V {
    const Operand o = some_or(op, "an interpolation operand");
    const V x = operand(inst, o);
    return as_float(x);
  };
  // What the result adds to the evaluated channel (a second half's
  // first half, when the halves evaluate on their own).
  std::optional<V> add;
  io::Attribute attribute{};
  Eval eval{};
  if (interp.kind == io::Interp::Interpolated) {
    attribute = interp.attribute;
    const io::Barycentric barycentric = interp.barycentric;
    const u8 mode = some_or(interp_mode(barycentric), "pull-model interpolation");
    if (per_vertex(attribute.row)) {
      // The element is read per vertex elsewhere, so it is
      // constant: weigh its vertices with SV_Barycentrics.
      std::array<std::optional<V>, 2> ij{};
      for (usize index = 0; index < 2; ++index) {
        const Val val = this->barycentric(barycentric, static_cast<u8>(index));
        V x{};
        switch (val.kind) {
          case Val::I32:
            x = val.v;
            break;
          case Val::Missing:
            fail(val.why);
          case Val::Bit:
            panic("unreachable");
        }
        ij[index] = as_float(x);
      }
      eval = Eval::weights(true, ij[0], ij[1]);
    } else {
      eval = Eval::of_mode(mode);
    }
  } else if (interp.kind == io::Interp::Vertex && interp.vertex == 2) {
    // P0, the provoking vertex: a flat (nointerpolation) input.
    attribute = interp.attribute;
    eval = Eval::of_mode(1);
  } else if (interp.kind == io::Interp::Vertex && interpolated(interp.attribute.row)) {
    // P10 and P20: what the first and second halves weigh, P1 - P0
    // and P2 - P0, which is what the hardware holds for an
    // attribute the program also interpolates.
    attribute = interp.attribute;
    const std::optional<V> one = s_.m.f32_const(0x3F80'0000u);
    if (interp.vertex == 0) {
      eval = Eval::weights(false, one, std::nullopt);
    } else {
      eval = Eval::weights(false, std::nullopt, one);
    }
  } else if (interp.kind == io::Interp::Vertex) {
    fail("a non-provoking vertex value");
  } else if (name.starts_with("v_interp_p1")) {
    // A half of an interpolation with computed i or j: P0 + i P10,
    // or the old dst (f16: the third operand) + j P20.
    attribute = interp.attribute;
    const std::optional<V> i = float_(src);
    eval = Eval::weights(true, i, std::nullopt);
  } else {
    attribute = interp.attribute;
    std::optional<Operand> old;
    if (const auto* v = std::get_if<gfx10::Valu>(&inst.fields)) {
      old = v->src.size() > 2 ? std::optional<Operand>(v->src[2]) : std::nullopt;
    } else {
      old = dst;
    }
    add = float_(old);
    const std::optional<V> j = float_(src);
    eval = Eval::weights(false, std::nullopt, j);
  }
  std::optional<std::pair<bool, std::vector<std::pair<u8, std::optional<u8>>>>> packing;
  if (const auto* ps = std::get_if<PsIo>(&x_.native.io)) {
    for (const PsInput& i : ps->inputs) {
      if (i.row == attribute.row && i.fp16) {
        std::vector<std::pair<u8, std::optional<u8>>> packs;
        if (i.pack2) packs = input_packs(x_.native.io, s_.inputs);
        packing = std::pair{i.pack2, std::move(packs)};
        break;
      }
    }
  }
  const bool f16 = name.ends_with("_f16");
  // The evaluated channel plus `add`, as a float.
  const auto total = [&](u8 row, u8 ch) -> V {
    const V bits = eval_channel(row, ch, eval);
    const V x = as_float(bits);
    if (add) return s_.m.bin(cur_, Bin::Add, *add, x);
    return x;
  };
  V x{};
  if (!packing) {
    if (f16 || attribute.high) fail("a 16-bit read of a 32-bit input");
    const V t = total(attribute.row, attribute.channel);
    x = as_int(t);
  } else {
    const bool pack2 = packing->first;
    const auto& packs = packing->second;
    // 16-bit values: one in the low half of each dword, or two
    // per dword (`packed_half`); the host's are 32-bit floats.
    const auto half = [&](u8 h) -> std::optional<V> {
      std::optional<std::pair<u8, u8>> from;
      if (pack2) {
        from = packed_half(s_.inputs, packs, attribute.row, h);
      } else if (h % 2 == 0) {
        from = std::pair<u8, u8>{attribute.row, static_cast<u8>(h / 2)};
      }
      if (from) return total(from->first, from->second);
      return std::nullopt;
    };
    const auto to_f16 = [&](V f) -> V { return f16_narrow(f); };
    const u8 h = static_cast<u8>(2 * attribute.channel + (attribute.high ? 1 : 0));
    const usize c = cur_;
    if (name == "v_interp_p1ll_f16") {
      // An f32 result from 16-bit vertex values.
      const V f = some_or(half(h), "a packed input half no element holds");
      x = as_int(f);
    } else if (f16) {
      const V f = some_or(half(h), "a packed input half no element holds");
      const V lo = to_f16(f);
      x = low_half(inst, reg, lo);
    } else if (eval.kind == Eval::Mode && eval.mode == 1) {
      // The whole dword of a flat input: both halves.
      const u8 h0 = static_cast<u8>(2 * attribute.channel);
      const V z = s_.m.i32_const(0);
      V lo = z;
      if (const std::optional<V> f = half(h0)) lo = to_f16(*f);
      V hi = z;
      if (const std::optional<V> f = half(static_cast<u8>(h0 + 1))) hi = to_f16(*f);
      const V k16 = s_.m.i32_const(16);
      hi = s_.m.bin(c, Bin::Shl, hi, k16);
      x = s_.m.bin(c, Bin::Or, lo, hi);
    } else {
      fail("32-bit interpolation of a 16-bit input");
    }
  }
  // A pixel interpolates in every lane; guards only hide inactive ones.
  write(inst, ir::Reg::v(reg), x, std::nullopt);
}

// Whether the program reads attribute row `row` per vertex (an
// interpolation with computed barycentrics, or P10 or P20): then its
// element is declared constant and read with `attributeAtVertex`.
bool Lower::per_vertex(u8 row) {
  for (const auto& [site, i] : x_.io.interps) {
    switch (i.kind) {
      case io::Interp::Weighted:
        if (i.attribute.row == row) return true;
        break;
      case io::Interp::Vertex:
        if (i.attribute.row == row && i.vertex != 2 && interpolated(row)) return true;
        break;
      case io::Interp::Interpolated:
        break;
    }
  }
  return false;
}

// Whether the program interpolates attribute row `row` (so the
// hardware holds P1 - P0 and P2 - P0 for it).
bool Lower::interpolated(u8 row) {
  for (const auto& [site, i] : x_.io.interps) {
    switch (i.kind) {
      case io::Interp::Interpolated:
      case io::Interp::Weighted:
        if (i.attribute.row == row) return true;
        break;
      case io::Interp::Vertex:
        break;
    }
  }
  return false;
}

// Channel `ch` of input row `row` evaluated as `eval` says, as raw bits.
V Lower::eval_channel(u8 row, u8 ch, Eval eval) {
  const auto [id, col] = some_or(find_input(row, ch), "an input the signature lacks");
  const u8 mode = eval.kind == Eval::Mode ? eval.mode : u8{1};
  {
    container::SigElement& e = s_.inputs[id];
    if (e.interp != mode && e.usage != 0) fail("one input interpolated two ways");
    e.interp = mode;
  }
  if (eval.kind != Eval::Weights) {
    const Val val = load_any_input(id, col);
    if (val.kind == Val::I32) return val.v;
    fail("an input");
  }
  const V v0 = vertex_input(id, col, 0);
  const usize c = cur_;
  std::optional<V> acc = eval.p0 ? std::optional<V>(v0) : std::nullopt;
  const std::array<std::pair<u8, std::optional<V>>, 2> weights{{{u8{1}, eval.i}, {u8{2}, eval.j}}};
  for (const auto& [k, w] : weights) {
    if (!w) continue;
    const V vk = vertex_input(id, col, k);
    const V d = s_.m.bin(c, Bin::Sub, vk, v0);
    if (acc) {
      acc = fmad(*w, d, *acc);
    } else {
      acc = s_.m.bin(c, Bin::Mul, *w, d);
    }
  }
  const V sum = some_or(acc, "an interpolation");
  return as_int(sum);
}

// Vertex `k` (0 the provoking vertex, as `barycentric` orders them)
// of a constant input element's channel, as a float.
V Lower::vertex_input(usize id, u8 col, u8 k) {
  container::SigElement& e = s_.inputs[id];
  e.usage = static_cast<u8>(e.usage | static_cast<u8>(1u << (col & 7)));
  const bool int_ = e.comp != 9;
  const bitcode::Ty ty = int_ ? s_.t.i32 : s_.t.f32;
  const std::string_view suffix = int_ ? ".i32" : ".f32";
  s_.flags |= flags::kBarycentrics;
  const usize entry = s_.entry;
  const V a0 = s_.m.i32_const(static_cast<u32>(id));
  const V a1 = s_.m.i32_const(0);
  const V a2 = s_.m.i8_const(col);
  const V a3 = s_.m.i8_const(k);
  std::string op_name = "attributeAtVertex";
  op_name += suffix;
  const V v = s_.op(entry, op_name, Attr::ReadNone, ty, 137, {a0, a1, a2, a3});
  if (int_) return s_.m.cast(entry, Cast::Bitcast, v, s_.t.f32);
  return v;
}

// `x` (an f16 in the low bits) as the low half of VGPR `reg`: 16-bit
// results keep the register's high half (GFX10).
V Lower::low_half(const ir::Inst& inst, u8 reg, V x) {
  const usize c = cur_;
  V old{};
  bool have = false;
  if (const std::optional<ir::Value> o = inst.read(ir::Reg::v(reg))) {
    const auto r = attempt([&] { return i32_of(*o); });
    if (r) {
      old = *r;
      have = true;
    }
  }
  if (!have) old = s_.m.i32_const(0);
  const V high = s_.m.i32_const(0xFFFF'0000u);
  const V low = s_.m.i32_const(0xFFFF);
  old = s_.m.bin(c, Bin::And, old, high);
  x = s_.m.bin(c, Bin::And, x, low);
  return s_.m.bin(c, Bin::Or, old, x);
}

void Lower::image(const ir::Inst& inst, usize b, usize i) {
  const auto* fields = std::get_if<gfx10::fields::Image>(&inst.fields);
  if (fields == nullptr) panic("unreachable");
  const Operand data = fields->data;
  const std::vector<Operand>& addr = fields->addr;
  const u8 dim = fields->dim;
  const bool unorm = fields->unorm;
  const bool a16 = fields->a16;
  const bool d16 = fields->d16;
  if (fields->tfe || fields->lwe) fail("an image access with tfe or lwe");
  const std::string_view name = inst.name();
  // A load or sample with no channel enabled returns the first.
  const u8 dmask = fields->dmask == 0 ? u8{1} : fields->dmask;
  const resource::Site site{b, i};
  const std::optional<V> guard = this->guard(b, i);
  const usize c = cur_;
  u32 kind = 0;
  usize coords = 0;
  switch (dim) {
    case 0:
      kind = 1, coords = 1;
      break;
    case 1:
      kind = 2, coords = 2;
      break;
    case 2:
      kind = 4, coords = 3;
      break;
    case 3:
      // Sampled (face coordinates and face, see `cube_direction`) or
      // sized only.
      if (name.starts_with("image_sample") || name.starts_with("image_gather") || name == "image_get_resinfo") {
        kind = 5, coords = 3;
      } else {
        fail("an image dimension (cube loads or MSAA)");
      }
      break;
    case 4:
      kind = 6, coords = 2;
      break;
    case 5:
      kind = 7, coords = 3;
      break;
    default:
      fail("an image dimension (cube loads or MSAA)");
  }
  // Address VGPRs in order.
  std::vector<u8> regs;
  for (const Operand& a : addr) {
    if (a.kind == Operand::Vector) {
      for (u8 k = 0; k < a.dwords; ++k) regs.push_back(static_cast<u8>(a.code + k));
    }
  }
  // Full 32-bit address VGPR at `reg_idx` (offset, bias, z-compare).
  const auto addr_u32 = [&](usize reg_idx) -> V {
    if (reg_idx >= regs.size()) fail("an image address");
    const u8 r = regs[reg_idx];
    const ir::Value v = some_or(inst.read(ir::Reg::v(r)), "an image address");
    return i32_of(v);
  };
  // With a16, two 16-bit components per VGPR starting at `base_reg`, low half first.
  const auto addr_packed = [&](usize base_reg, usize k) -> V {
    V x = addr_u32(base_reg + (a16 ? k / 2 : k));
    if (!a16) return x;
    const usize c = cur_;
    const V sh = s_.m.i32_const(16 * (static_cast<u32>(k) % 2));
    const V mask = s_.m.i32_const(0xFFFF);
    x = s_.m.bin(c, Bin::LShr, x, sh);
    return s_.m.bin(c, Bin::And, x, mask);
  };
  const auto addr_val = [&](usize k) -> V { return addr_packed(0, k); };
  const auto src_at = descriptors_.find({site, false});
  if (src_at == descriptors_.end()) fail("an untracked image");
  const resource::Source& src = *src_at->second;
  const bool store = name.starts_with("image_store");
  bool uav = store;
  if (!uav) {
    const UsedResource* u = used_kind(src);
    uav = u != nullptr && u->kind == ResourceType::Uav;
  }
  const std::pair<u32, u32> props{kind | (uav ? 0x1000u : 0u), 0x409u};
  if (name.starts_with("image_atomic_")) {
    trace::record_rule(trace::RuleId::LowerImage);
    const std::string_view op = name.substr(13);
    // GLC returns the old value. DXIL implements subtraction by adding
    // the two's complement of the operand at the same width.
    u32 code = 0;
    if (op == "add" || op == "sub") {
      code = 0;
    } else if (op == "and") {
      code = 1;
    } else if (op == "or") {
      code = 2;
    } else if (op == "xor") {
      code = 3;
    } else if (op == "smin") {
      code = 4;
    } else if (op == "smax") {
      code = 5;
    } else if (op == "umin") {
      code = 6;
    } else if (op == "umax") {
      code = 7;
    } else if (op == "swap") {
      code = 8;
    } else if (op == "cmpswap") {
      code = 0xFFFF'FFFFu;
    } else {
      fail(name);
    }
    const gfx10::Cache cache = fields->cache;
    if (d16 || a16) fail("a 16-bit image atomic");
    // Compare-exchange consumes a replacement followed by a comparand.
    const bool compare = code == 0xFFFF'FFFFu;
    bool wide = false;
    if ((!compare && dmask == 1) || (compare && dmask == 3)) {
      wide = false;
    } else if ((!compare && dmask == 3) || (compare && dmask == 15)) {
      wide = true;
    } else {
      fail("an image atomic data mask");
    }
    const V iu = s_.m.undef(s_.t.i32);
    std::vector<V> cs(3, iu);
    for (usize k = 0; k < cs.size() && k < coords; ++k) cs[k] = addr_val(k);
    if (data.kind != Operand::Vector) fail("image atomic data");
    const u8 reg = data.code;
    const u8 width = wide ? 2 : 1;
    const std::vector<V> vals = vgprs(inst, data, compare ? static_cast<u8>(2 * width) : width);
    bitcode::Ty ty{};
    u32 component = 0;
    if (wide) {
      s_.flags |= flags::kInt64 | flags::kAtomicTyped64 | flags::kAtomicHeap64;
      ty = s_.m.int_ty(64);
      component = 0x107;  // one uint64_t in an R32G32_UINT view
    } else {
      ty = s_.t.i32;
      component = 0x105;
    }
    const V original = wide ? join64(vals[0], vals[1]) : vals[0];
    V value = original;
    if (op == "sub") {
      const V zero = s_.m.int_const(ty, 0);
      value = s_.m.bin(c, Bin::Sub, zero, original);
    }
    const V h = handle(site, src, false, {kind | 0x1000u, component});
    std::vector<V> args{h};
    std::string_view intrinsic;
    u32 opcode = 0;
    if (compare) {
      const V comparand = wide ? join64(vals[2], vals[3]) : vals[1];
      args.insert(args.end(), cs.begin(), cs.end());
      args.push_back(comparand);
      args.push_back(value);
      intrinsic = wide ? "atomicCompareExchange.i64" : "atomicCompareExchange.i32";
      opcode = 79;
    } else {
      args.push_back(s_.m.i32_const(code));
      args.insert(args.end(), cs.begin(), cs.end());
      args.push_back(value);
      intrinsic = wide ? "atomicBinOp.i64" : "atomicBinOp.i32";
      opcode = 78;
    }
    const auto at = begin_guarded(guard);
    const V r = s_.op(cur_, intrinsic, Attr::NoUnwind, ty, opcode, args);
    if (cache.glc) {
      const std::pair<V, V> pairs[] = {{r, original}};
      const V old = end_guarded(at, pairs)[0];
      if (wide) {
        const auto [lo, hi] = split64(old);
        write(inst, ir::Reg::v(reg), lo, std::nullopt);
        write(inst, vreg(reg, 1), hi, std::nullopt);
      } else {
        write(inst, ir::Reg::v(reg), old, std::nullopt);
      }
    } else {
      (void)end_guarded(at, {});
    }
    return;
  }
  if (store) {
    if (name != "image_store") fail("an image store to a mip level");
    // shortcut: stores are taken to write all four channels of a
    // float format (the console converts by the view's format).
    if (dmask != 0xF) fail("an image store of some channels");
    const V iu = s_.m.undef(s_.t.i32);
    std::vector<V> cs(3, iu);
    for (usize k = 0; k < cs.size() && k < coords; ++k) cs[k] = addr_val(k);
    if (data.kind != Operand::Vector) fail("image store data");
    const u8 reg = data.code;
    std::vector<V> vals;
    for (u8 k = 0; k < 4; ++k) {
      // d16: two f16 channels per VGPR, low half first.
      const u8 r = d16 ? static_cast<u8>(k / 2) : k;
      const ir::Value v = some_or(inst.read(vreg(reg, r)), "image store data");
      if (d16) {
        V x = i32_of(v);
        if (k % 2 == 1) {
          const V k16 = s_.m.i32_const(16);
          x = s_.m.bin(cur_, Bin::LShr, x, k16);
        }
        const bitcode::Ty f32t = s_.t.f32;
        vals.push_back(s_.op(cur_, "legacyF16ToF32", Attr::ReadNone, f32t, 131, {x}));
      } else {
        vals.push_back(float_of(v));
      }
    }
    const V h = handle(site, src, false, props);
    const auto at = begin_guarded(guard);
    std::vector<V> args{h};
    args.insert(args.end(), cs.begin(), cs.end());
    args.insert(args.end(), vals.begin(), vals.end());
    args.push_back(s_.m.i8_const(0xF));
    const bitcode::Ty void_ = s_.t.void_;
    s_.op(cur_, "textureStore.f32", Attr::NoUnwind, void_, 67, args);
    trace::record_rule(trace::RuleId::LowerImage);
    (void)end_guarded(at, {});
    return;
  }
  const bool has_cl = name.ends_with("_cl");
  u32 op = 0;
  bool sample = false;
  if (name == "image_sample" || name == "image_sample_o" || name == "image_sample_cl") {
    op = 60, sample = true;
  } else if (name == "image_sample_lz" || name == "image_sample_l" || name == "image_sample_lz_o") {
    op = 62, sample = true;
  } else if (name == "image_sample_b" || name == "image_sample_b_cl") {
    op = 61, sample = true;
  } else if (name == "image_sample_c_lz") {
    op = 65, sample = true;
  } else if (name == "image_sample_d" || name == "image_sample_d_cl") {
    op = 63, sample = true;
  } else if (name == "image_get_lod" && s_.pixel) {
    op = 81, sample = true;
  } else if (name == "image_sample_c" && s_.pixel) {
    // Implicit derivatives: pixel shaders only.
    op = 64, sample = true;
  } else if (name == "image_sample_c_cl" && s_.pixel) {
    op = 64, sample = true;
  } else if (name == "image_gather4" || name == "image_gather4_lz" || name == "image_gather4_lz_o" ||
             name == "image_gather4_l" || name == "image_gather4_l_o") {
    op = 73, sample = true;
  } else if (name == "image_load" || name == "image_load_mip") {
    op = 66, sample = false;
  } else if (name == "image_get_resinfo") {
    op = 72, sample = false;
  } else {
    fail(name);
  }
  trace::record_rule(sample ? trace::RuleId::LowerSample : trace::RuleId::LowerImage);
  if (op == 72) {
    // Width, height, depth or layers, levels (per dmask) of the level
    // in the first address: DXIL's dimensions; a channel DXIL leaves
    // out reads 1 (UAVs: one level).
    const V h = handle(site, src, false, props);
    const V mip = uav ? s_.m.undef(s_.t.i32) : addr_val(0);
    const bitcode::Ty i32t = s_.t.i32;
    const bitcode::Ty dims = s_.m.named_struct("dx.types.Dimensions", std::vector<bitcode::Ty>(4, i32t));
    const V d = s_.op(c, "getDimensions", Attr::ReadOnly, dims, 72, {h, mip});
    const V one = s_.m.i32_const(1);
    std::array<bool, 4> present{true, true, true, true};
    if (kind == 1) {
      present = {true, false, false, true};
    } else if (kind == 2 || kind == 5 || kind == 6) {
      present = {true, true, false, true};
    }
    if (data.kind != Operand::Vector) fail("an image result");
    const u8 reg = data.code;
    usize k = 0;
    for (u32 ch = 0; ch < 4; ++ch) {
      if (((dmask >> ch) & 1) == 0) continue;
      const V x = ((ch == 3 && uav) || !present[ch]) ? one : s_.m.extract(c, d, ch);
      write(inst, vreg(reg, k), x, guard);
      ++k;
    }
    return;
  }
  if (uav && op != 66) fail("sampling a UAV");
  const bool int_load = !sample && !d16 && image_load_read_as_int(inst);
  const std::pair<u32, u32> load_props =
      int_load ? std::pair<u32, u32>{kind | (uav ? 0x1000u : 0u), 0x405u} : props;
  const V h = handle(site, src, false, load_props);
  const V fu = s_.m.undef(s_.t.f32);
  const V iu = s_.m.undef(s_.t.i32);
  // A gather at a named level, done as four texel reads (below).
  std::optional<std::array<V, 4>> gathered;
  // The results to take the channels from: one, or one per sampler a branch chooses
  // between, with the number of the chosen one (`chosen_samplers`).
  std::optional<V> chosen;
  std::vector<V> rs;
  if (sample) {
    const auto ss_at = descriptors_.find({site, true});
    if (ss_at == descriptors_.end()) fail("an untracked sampler");
    const resource::Source& ss = *ss_at->second;
    // Comparison: the reference value is the first address after
    // the bias, and the sampler is a comparison sampler.
    const bool cmp = op == 64 || op == 65;
    if (cmp && (a16 || count_ones(dmask) != 1)) {
      fail("a comparison sample of 16-bit coordinates or several channels");
    }
    const std::pair<u32, u32> sprops{14u | (cmp ? 0x8000u : 0u), 0u};
    std::vector<V> shs;
    if (auto picked = chosen_samplers(site, ss, sprops)) {
      chosen = picked->second;
      shs = std::move(picked->first);
    } else {
      shs.push_back(handle(site, ss, true, sprops));
    }
    const V sh = shs[0];
    // Texel offsets (`_o`) come first: x in bits 0-5, y in 8-13,
    // signed (programmable offsets: gathers only).
    const bool offset_word = name.ends_with("_o");
    const usize first =
        usize{offset_word} + usize{name.starts_with("image_sample_b")} + usize{cmp};
    // Coordinates the size divides (not the array slice); explicit
    // gradients (x then y) come before the coordinates.
    const usize spatial = coords - usize{kind == 6 || kind == 7};
    // A cube's gradients are the two of its face coordinates.
    const usize grads = kind == 5 ? 2 : spatial;
    const usize deriv_regs = op == 63 ? (a16 ? div_ceil2(grads) : grads) : 0;
    const usize coord_base = first + 2 * deriv_regs;
    // With a16, sampling coordinates, gradients, LOD and clamp are f16.
    const auto to_float = [&](V x) -> V {
      if (a16) {
        const bitcode::Ty f = s_.t.f32;
        return s_.op(cur_, "legacyF16ToF32", Attr::ReadNone, f, 131, {x});
      }
      return as_float(x);
    };
    if (kind == 5 && (unorm || op == 81)) fail("a cube sample with texel coordinates or a level query");
    // The coordinates the host's sampler takes, of the coordinate VGPRs' values `raw`
    // (from `coord_base`): the f16 halves under a16, a cube's direction, texel
    // coordinates divided by the size of level 0.
    const auto make_coords = [&](std::span<const V> raw) -> std::vector<V> {
      std::vector<V> cs(4, fu);
      for (usize k = 0; k < cs.size() && k < coords; ++k) {
        V x = raw[a16 ? k / 2 : k];
        if (a16) {
          const usize c = cur_;
          const V sh = s_.m.i32_const(16 * (static_cast<u32>(k) % 2));
          const V mask = s_.m.i32_const(0xFFFF);
          const V t = s_.m.bin(c, Bin::LShr, x, sh);
          x = s_.m.bin(c, Bin::And, t, mask);
        }
        cs[k] = to_float(x);
      }
      if (kind == 5) {
        const std::array<V, 3> dir = cube_direction(cs[0], cs[1], cs[2]);
        cs[0] = dir[0], cs[1] = dir[1], cs[2] = dir[2];
      }
      if (unorm) {
        // Texel coordinates: divided by the size of level 0.
        const bitcode::Ty i32t = s_.t.i32;
        const bitcode::Ty dims = s_.m.named_struct("dx.types.Dimensions", std::vector<bitcode::Ty>(4, i32t));
        const V z = s_.m.i32_const(0);
        const V d = s_.op(c, "getDimensions", Attr::ReadOnly, dims, 72, {h, z});
        for (usize k = 0; k < cs.size() && k < spatial; ++k) {
          V n = s_.m.extract(c, d, static_cast<u32>(k));
          n = s_.m.cast(c, Cast::UiToFp, n, s_.t.f32);
          cs[k] = s_.m.bin(c, Bin::SDiv, cs[k], n);
        }
      }
      return cs;
    };
    const usize coord_regs = a16 ? div_ceil2(coords) : coords;
    std::vector<V> raw;
    for (usize j = 0; j < coord_regs; ++j) raw.push_back(addr_u32(coord_base + j));
    std::vector<V> cs = make_coords(raw);
    if (op == 81 && shs.size() > 1) fail("a level query with a sampler chosen by control flow");
    if (op == 81) {
      // The clamped then the unclamped level of detail.
      if (data.kind != Operand::Vector) fail("an image result");
      const u8 reg = data.code;
      // Only the spatial coordinates: an array's layer must be
      // undef (DXIL validation).
      for (usize k = spatial; k < cs.size(); ++k) cs[k] = fu;
      const bitcode::Ty f32t = s_.t.f32;
      usize k = 0;
      for (u32 ch = 0; ch < 2; ++ch) {
        if (((dmask >> ch) & 1) == 0) continue;
        const V clamped = s_.m.bool_const(ch == 0);
        const V lod = s_.op(c, "calculateLOD.f32", Attr::ReadOnly, f32t, 81, {h, sh, cs[0], cs[1], cs[2], clamped});
        const V x = as_int(lod);
        write(inst, vreg(reg, k), x, guard);
        ++k;
      }
      return;
    }
    const usize offsets = kind == 5 ? 0 : std::min<usize>(coords - usize{kind == 6 || kind == 7}, 3);
    const V zero = s_.m.i32_const(0);
    std::vector<V> os(3, iu);
    for (usize k = 0; k < os.size() && k < offsets; ++k) os[k] = zero;
    if (offset_word && offsets > 0) {
      // The offset word is always 32-bit (6-bit signed X/Y/Z in bits
      // 0..5, 8..13, 16..21), even under `a16`. DXIL `sample*` ops
      // require immediate constant offsets in -8..=7; fold constant
      // words in range directly, and keep dynamic extraction for
      // programmable gathers / out-of-range offsets.
      const V w = addr_u32(0);
      std::optional<std::vector<i32>> folded;
      if (const std::optional<i64> wv = s_.m.int_value(w)) {
        const u32 word = static_cast<u32>(static_cast<u64>(*wv));
        std::vector<i32> fs;
        bool in_range = true;
        for (usize k = 0; k < offsets; ++k) {
          const i32 x = static_cast<i32>((word >> (8 * k)) & 0x3F);
          const i32 f = x >= 32 ? x - 64 : x;
          fs.push_back(f);
          in_range = in_range && f >= -8 && f <= 7;
        }
        if (in_range) folded = std::move(fs);
      }
      if (folded) {
        for (usize k = 0; k < os.size() && k < folded->size(); ++k) {
          os[k] = s_.m.i32_const(static_cast<u32>((*folded)[k]));
        }
      } else {
        const std::array<std::pair<usize, u32>, 3> fields_at{{{0, 26}, {1, 18}, {2, 10}}};
        for (usize n = 0; n < fields_at.size() && n < offsets; ++n) {
          const auto [k, at] = fields_at[n];
          // Bits at..at+5 sign-extended: shift up, then down.
          const V left = s_.m.i32_const(at);
          const V t = s_.m.bin(c, Bin::Shl, w, left);
          const V k26 = s_.m.i32_const(26);
          os[k] = s_.m.bin(c, Bin::AShr, t, k26);
        }
      }
    }
    if (op == 62 && by_hash::current_lowering().rounded_points && !unorm && kind != 5 &&
        ss.kind == resource::Source::Constant && ss.constant.size() >= 4 &&
        point_rounds(ss.constant[0], ss.constant[2])) {
      const bitcode::Ty i32t = s_.t.i32;
      const bitcode::Ty f32t = s_.t.f32;
      const bitcode::Ty dims = s_.m.named_struct("dx.types.Dimensions", std::vector<bitcode::Ty>(4, i32t));
      const StaticSampler sampler =
          StaticSampler::from_words({ss.constant[0], ss.constant[1], ss.constant[2], ss.constant[3]});
      const bool named_level = name == "image_sample_l";
      V mip = zero;
      if (!((sampler.max_lod == 0.0f && sampler.min_lod == 0.0f) ||
            (!named_level && sampler.mip_lod_bias <= 0.0f && sampler.min_lod == 0.0f))) {
        const V bias = s_.m.f32_const(std::bit_cast<u32>(sampler.mip_lod_bias));
        V biased = bias;
        if (named_level) {
          const V lod_raw = addr_packed(coord_base, coords);
          const V lod_f = to_float(lod_raw);
          biased = s_.m.bin(c, Bin::Add, lod_f, bias);
        }
        const V hi = s_.m.f32_const(std::bit_cast<u32>(sampler.max_lod));
        const V lo = s_.m.f32_const(std::bit_cast<u32>(sampler.min_lod));
        V lod = binary(36, biased, hi);  // min
        lod = binary(35, lod, lo);       // max
        const V half = s_.m.f32_const(std::bit_cast<u32>(0.5f));
        lod = s_.m.bin(c, Bin::Add, lod, half);
        const V mip_raw = s_.m.cast(c, Cast::FpToUi, lod, i32t);
        const V base = s_.op(c, "getDimensions", Attr::ReadOnly, dims, 72, {h, zero});
        const V levels = s_.m.extract(c, base, 3);
        const V one_i = s_.m.i32_const(1);
        const V last = s_.m.bin(c, Bin::Sub, levels, one_i);
        mip = s_.op(c, "binary.i32", Attr::ReadNone, i32t, 40, {mip_raw, last});  // UMin
      }
      const V d = s_.op(c, "getDimensions", Attr::ReadOnly, dims, 72, {h, mip});
      const V step = s_.m.f32_const(std::bit_cast<u32>(1.0f / 512.0f));
      for (usize k = 0; k < cs.size() && k < spatial; ++k) {
        V n = s_.m.extract(c, d, static_cast<u32>(k));
        n = s_.m.cast(c, Cast::UiToFp, n, f32t);
        const V by = s_.m.bin(c, Bin::SDiv, step, n);
        cs[k] = s_.m.bin(c, Bin::Add, cs[k], by);
      }
    }
    std::vector<V> args{h, sh};
    args.insert(args.end(), cs.begin(), cs.end());
    V clamp = fu;
    if (has_cl) {
      const V x = addr_packed(coord_base, coords);
      clamp = to_float(x);
    }
    // With a16 the bias is an f16 in the low half of its word (the word is whole, the
    // value is not).
    const auto read_bias = [&]() -> V {
      V bias = addr_u32(usize{offset_word});
      if (a16) {
        const V low = s_.m.i32_const(0xFFFF);
        bias = s_.m.bin(c, Bin::And, bias, low);
        return to_float(bias);
      }
      return as_float(bias);
    };
    // The operation and its opcode, or none where the reads are made here (a gather at a
    // level).
    std::optional<std::pair<std::string_view, u32>> call;
    if ((op == 60 || op == 61) && s_.threads.has_value() && !s_.mesh.has_value()) {
      // A compute program: the console runs it in whole-quad mode and its sampler takes
      // the derivatives from the lanes of each quad (lanes 4k..4k+3, in the order top
      // left, top right, bottom left, bottom right). The host's compute programs have
      // no screen derivatives (the validator refuses `sample` there), so the sample is
      // made by gradients: across x lane 1's coordinates less lane 0's, across y lane
      // 2's less lane 0's, the same for the four lanes of the quad (`quad_lanes`),
      // of the coordinates the host's sampler takes (a cube's direction, not the array
      // layer). A bias scales both gradients by 2^bias: the level they select is the
      // one the bias moves to, and their ratio (anisotropy) is kept.
      cross_lane(false);
      std::optional<V> bias;
      if (op == 61) bias = read_bias();
      std::array<std::vector<V>, 3> lanes;
      for (usize j = 0; j < raw.size(); ++j) {
        const V x = raw[j];
        if (coord_base + j >= regs.size()) fail("an image address");
        const u8 r = regs[coord_base + j];
        const ir::Value v = some_or(inst.read(ir::Reg::v(r)), "an image address");
        const std::array<V, 3> q = quad_lanes(v, x);
        for (usize l = 0; l < 3; ++l) lanes[l].push_back(q[l]);
      }
      const std::vector<V> c0 = make_coords(lanes[0]);
      const std::vector<V> c1 = make_coords(lanes[1]);
      const std::vector<V> c2 = make_coords(lanes[2]);
      std::optional<V> scale;
      if (bias) scale = unary(21, *bias);  // 2^bias (Exp is base 2)
      std::vector<V> g(6, fu);
      const usize count = kind == 5 ? 3 : spatial;
      for (usize k = 0; k < count; ++k) {
        V dx = s_.m.bin(c, Bin::Sub, c1[k], c0[k]);
        V dy = s_.m.bin(c, Bin::Sub, c2[k], c0[k]);
        if (scale) {
          dx = s_.m.bin(c, Bin::Mul, dx, *scale);
          dy = s_.m.bin(c, Bin::Mul, dy, *scale);
        }
        g[k] = dx;
        g[3 + k] = dy;
      }
      args.insert(args.end(), os.begin(), os.end());
      args.insert(args.end(), g.begin(), g.end());
      args.push_back(clamp);
      call = {"sampleGrad.f32", 63};
    } else if (op == 60 && !s_.pixel) {
      // A vertex or mesh program has no derivatives.
      // shortcut: such a sample reads level 0 (a bias: that level).
      args.insert(args.end(), os.begin(), os.end());
      args.push_back(s_.m.f32_const(0));
      call = {"sampleLevel.f32", 62};
    } else if (op == 60) {
      args.insert(args.end(), os.begin(), os.end());
      args.push_back(clamp);
      call = {"sample.f32", 60};
    } else if (op == 61) {
      const V bias = read_bias();
      args.insert(args.end(), os.begin(), os.end());
      if (s_.pixel) {
        args.push_back(bias);
        args.push_back(clamp);
        call = {"sampleBias.f32", 61};
      } else {
        // As above: the bias is the level.
        args.push_back(bias);
        call = {"sampleLevel.f32", 62};
      }
    } else if (op == 63 && kind == 5) {
      // A cube with explicit gradients: the host wants them
      // as changes of the direction, the console gives the
      // changes of the face coordinates (the face is one
      // unit wide). The level they select is taken from the
      // longer of the two, in texels, and sampled directly.
      // shortcut: no anisotropic filtering for these samples
      // (the longer axis alone decides the level).
      std::array<V, 2> len{fu, fu};
      for (usize axis = 0; axis < 2; ++axis) {
        V sum = s_.m.f32_const(0);
        for (usize k = 0; k < 2; ++k) {
          const V bits = addr_packed(first + axis * deriv_regs, k);
          const V x = to_float(bits);
          const V sq = s_.m.bin(c, Bin::Mul, x, x);
          sum = s_.m.bin(c, Bin::Add, sum, sq);
        }
        len[axis] = unary(24, sum);  // square root
      }
      const V longer = binary(35, len[0], len[1]);  // maximum
      const bitcode::Ty i32t = s_.t.i32;
      const bitcode::Ty dims = s_.m.named_struct("dx.types.Dimensions", std::vector<bitcode::Ty>(4, i32t));
      const V z = s_.m.i32_const(0);
      const V d = s_.op(c, "getDimensions", Attr::ReadOnly, dims, 72, {h, z});
      V width = s_.m.extract(c, d, 0);
      width = s_.m.cast(c, Cast::UiToFp, width, s_.t.f32);
      const V texels = s_.m.bin(c, Bin::Mul, longer, width);
      // DXIL unary opcode 23 (`Log`) is base-2 log (`log2`); a
      // length of 0 gives minus infinity, which the sampler
      // clamps to level 0.
      const V lod = unary(23, texels);
      args.insert(args.end(), os.begin(), os.end());
      args.push_back(lod);
      call = {"sampleLevel.f32", 62};
    } else if (op == 63) {
      std::vector<V> g(6, fu);
      for (usize k = 0; k < spatial; ++k) {
        const V x = addr_packed(first, k);
        g[k] = to_float(x);
        const V y = addr_packed(first + deriv_regs, k);
        g[3 + k] = to_float(y);
      }
      args.insert(args.end(), os.begin(), os.end());
      args.insert(args.end(), g.begin(), g.end());
      args.push_back(clamp);
      call = {"sampleGrad.f32", 63};
    } else if (op == 64 || op == 65) {
      // (`first - 1` wraps as the Rust's release build; `first` is at least 1 here.)
      V reference = addr_u32(first - 1);
      reference = as_float(reference);
      args.insert(args.end(), os.begin(), os.end());
      args.push_back(reference);
      std::string_view op_name;
      if (op == 64) {
        args.push_back(clamp);
        op_name = "sampleCmp.f32";
      } else {
        op_name = "sampleCmpLevelZero.f32";
      }
      call = {op_name, op};
    } else if (op == 62) {
      V lod{};
      if (name == "image_sample_l") {
        const V x = addr_packed(coord_base, coords);
        lod = to_float(x);
      } else {
        lod = s_.m.f32_const(0);
      }
      args.insert(args.end(), os.begin(), os.end());
      args.push_back(lod);
      call = {"sampleLevel.f32", 62};
    } else {
      if (name == "image_gather4") fail("a gather with implicit level");
      if (count_ones(dmask) != 1) fail("a gather of several channels");
      if ((name == "image_gather4_l" || name == "image_gather4_l_o") && coords == 2 && spatial == 2) {
        // The host's gather has no level: it read level 0
        // where the title names one (the depth pyramid its
        // occlusion tests read: most of the world was
        // culled against the wrong depths). The four texels
        // are read at the level instead, in the gather's
        // order: (u0,v1) (u1,v1) (u1,v0) (u0,v0).
        // With an offset too (`image_gather4_l_o`): the
        // offset is in texels of that level.
        // The title's meshlet culling takes a 4x4 block of
        // the pyramid as one gather and three offset ones
        // ((2,0), (0,2), (2,2)); the three read level 0,
        // two texels beside the first one's place, so a
        // meshlet three or four texels wide was tested
        // against a quarter of what it covers.
        // shortcut: the level is rounded to a whole one and
        // coordinates past the edge are clamped, whatever
        // the sampler says.
        V lod = addr_packed(coord_base, coords);
        lod = to_float(lod);
        const bitcode::Ty i32t = s_.t.i32;
        const bitcode::Ty f32t = s_.t.f32;
        const V fzero = s_.m.f32_const(0);
        lod = binary(35, lod, fzero);  // maximum
        lod = unary(26, lod);          // round to nearest
        const V mip = s_.m.cast(c, Cast::FpToUi, lod, i32t);
        const bitcode::Ty dims = s_.m.named_struct("dx.types.Dimensions", std::vector<bitcode::Ty>(4, i32t));
        const V d = s_.op(c, "getDimensions", Attr::ReadOnly, dims, 72, {h, mip});
        const V half = s_.m.f32_const(0x3F00'0000u);
        const V one = s_.m.f32_const(0x3F80'0000u);
        std::array<V, 2> lo{iu, iu};
        std::array<V, 2> hi{iu, iu};
        for (usize k = 0; k < 2; ++k) {
          V n = s_.m.extract(c, d, static_cast<u32>(k));
          n = s_.m.cast(c, Cast::UiToFp, n, f32t);
          const V last = s_.m.bin(c, Bin::Sub, n, one);
          V t = s_.m.bin(c, Bin::Mul, cs[k], n);
          t = s_.m.bin(c, Bin::Sub, t, half);
          V texel = unary(27, t);  // round down
          // The offset word's field (0 without one).
          const V by = s_.m.cast(c, Cast::SiToFp, os[k], f32t);
          texel = s_.m.bin(c, Bin::Add, texel, by);
          const V next = s_.m.bin(c, Bin::Add, texel, one);
          const std::array<std::pair<V*, V>, 2> both{{{&lo[k], texel}, {&hi[k], next}}};
          for (const auto& [slot, x0] : both) {
            V x = binary(35, x0, fzero);  // maximum
            x = binary(36, x, last);      // minimum
            *slot = s_.m.cast(c, Cast::FpToSi, x, i32t);
          }
        }
        const u32 ch = trailing_zeros(dmask);
        std::array<V, 4> g{fu, fu, fu, fu};
        const std::array<std::pair<V, V>, 4> texels{{{lo[0], hi[1]}, {hi[0], hi[1]}, {hi[0], lo[1]}, {lo[0], lo[1]}}};
        for (usize n = 0; n < 4; ++n) {
          const auto [x, y] = texels[n];
          const V r = s_.op(c, "textureLoad.f32", Attr::ReadOnly, s_.t.res_ret, 66, {h, mip, x, y, iu, iu, iu, iu});
          g[n] = s_.m.extract(c, r, ch);
        }
        gathered = g;
        call = std::nullopt;
      } else {
        args.push_back(os[0]);
        args.push_back(os[1]);
        args.push_back(s_.m.i32_const(trailing_zeros(dmask)));
        call = {"textureGather.f32", 73};
      }
    }
    if (call) {
      const auto [op_name, opcode] = *call;
      // SampleLevel has no minimum-LOD argument. Apply it to the final level
      // for vertex/mesh samples and cubes with explicit gradients.
      if (opcode == 62 && has_cl) args.back() = binary(35, args.back(), clamp);  // FMax
      for (const V each : shs) {
        args[1] = each;
        rs.push_back(s_.op(c, op_name, Attr::ReadOnly, s_.t.res_ret, opcode, args));
      }
    }
  } else {
    std::vector<V> cs(3, iu);
    for (usize k = 0; k < cs.size() && k < coords; ++k) cs[k] = addr_val(k);
    V mip{};
    if (name == "image_load_mip") {
      mip = addr_val(coords);
    } else if (uav) {
      // Our declarations have four channels.
      s_.flags |= flags::kTypedUavLoads;
      mip = iu;
    } else {
      mip = s_.m.i32_const(0);
    }
    std::vector<V> args{h, mip};
    args.insert(args.end(), cs.begin(), cs.end());
    args.push_back(iu);
    args.push_back(iu);
    args.push_back(iu);
    if (int_load) {
      const bitcode::Ty i32t = s_.t.i32;
      const bitcode::Ty ret = s_.m.named_struct("dx.types.ResRet.i32", std::vector<bitcode::Ty>(5, i32t));
      rs.push_back(s_.op(c, "textureLoad.i32", Attr::ReadOnly, ret, 66, args));
    } else {
      rs.push_back(s_.op(c, "textureLoad.f32", Attr::ReadOnly, s_.t.res_ret, 66, args));
    }
  }
  if (data.kind != Operand::Vector) fail("an image result");
  const u8 reg = data.code;
  std::vector<u32> channels;
  if (op == 73) {
    channels = {0, 1, 2, 3};
  } else {
    for (u32 ch = 0; ch < 4; ++ch) {
      if (((dmask >> ch) & 1) != 0) channels.push_back(ch);
    }
  }
  std::vector<V> xs;
  for (const u32 ch : channels) {
    V x{};
    if (gathered) {
      x = (*gathered)[ch];
    } else {
      // The channel of the last result, or of the result the number picks.
      if (rs.empty()) fail("an image access without a result");
      const V last = rs.back();
      x = s_.m.extract(c, last, ch);
      if (chosen) {
        const V edge = *chosen;
        for (usize k = rs.size() - 1; k-- > 0;) {
          const V y = s_.m.extract(c, rs[k], ch);
          const V kk = s_.m.i32_const(static_cast<u32>(k));
          const V is = s_.m.cmp(c, pred::kEq, edge, kk);
          x = s_.m.select(c, is, y, x);
        }
      }
    }
    if (d16) {
      // shortcut: d16 results are taken as floats, rounded to nearest even by
      // the memory unit (not by MODE, untested); integer formats would keep 16 bits.
      xs.push_back(f16_bits(x, false));
    } else if (int_load) {
      xs.push_back(x);
    } else {
      xs.push_back(as_int(x));
    }
  }
  if (d16) {
    // Two channels per VGPR, low half first (an odd last high half 0).
    const V k16 = s_.m.i32_const(16);
    std::vector<V> packed;
    for (usize at = 0; at < xs.size(); at += 2) {
      if (at + 1 < xs.size()) {
        const V lo = xs[at];
        const V hi = s_.m.bin(c, Bin::Shl, xs[at + 1], k16);
        packed.push_back(s_.m.bin(c, Bin::Or, lo, hi));
      } else {
        packed.push_back(xs[at]);
      }
    }
    xs = std::move(packed);
  }
  for (usize k = 0; k < xs.size(); ++k) write(inst, vreg(reg, k), xs[k], guard);
}

}  // namespace larp::shader::emit::lower
