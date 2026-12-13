// lower.rs `impl Lower`, the VALU instructions (2 of 4): `valu_op`
// (lower.rs 10276 to 11184 at release 06c7b857). The Rust's `match name`
// is a chain of `if`s in the arms' order, each ending in a return.
#include <algorithm>
#include <bit>

#include "lower_impl.h"

namespace larp::shader::emit::lower {

namespace {

using gfx10::Operand;
using ir::Reg;

// `let Fields::Valu(v) = &inst.fields else { unreachable!() }`
const gfx10::Valu& valu_fields(const ir::Inst& inst) {
  const gfx10::Valu* v = std::get_if<gfx10::Valu>(&inst.fields);
  if (v == nullptr) panic("unreachable: not a VALU instruction");
  return *v;
}

// `let Some(Operand::Vector { reg, .. }) = v.dst else { return Err(why) }`
u8 dst_vgpr(const gfx10::Valu& v, Why why) {
  if (!(v.dst && v.dst->kind == Operand::Vector)) fail(why);
  return v.dst->code;
}

// A register number plus an offset, wrapping at 8 bits as the Rust's release build.
u8 plus(u8 reg, u32 k) { return static_cast<u8>(reg + k); }

bool one_of(std::string_view name, std::initializer_list<std::string_view> names) {
  return std::find(names.begin(), names.end(), name) != names.end();
}

}  // namespace

void Lower::valu_op(const ir::Inst& inst, std::optional<V> guard) {
  const gfx10::Valu& v = valu_fields(inst);
  const std::string_view name = inst.name();
  const usize c = cur_;
  const auto f = [&](usize k) { return fsrc(inst, k); };
  const auto s = [&](usize k) { return src(inst, k); };
  const auto float_ = [&](V r) { write_f(inst, r, guard); };
  const auto int_ = [&](V r) { write_i(inst, r, guard); };
  // `self.vals.entry(w).or_insert(Val::Missing("a lane mask read as data"))` for every write.
  const auto masks_as_data = [&] {
    for (const auto& w : inst.writes) vals_.try_emplace(w.second, Val::missing("a lane mask read as data"));
  };
  // The value src0 reads, when src0 is a VGPR.
  const auto src0_value = [&]() -> std::optional<ir::Value> {
    if (v.src.empty() || v.src[0].kind != Operand::Vector) return std::nullopt;
    return inst.read(Reg::v(v.src[0].code));
  };
  if (valu16(inst, name, guard)) return;
  if (name.starts_with("v_pk_")) {
    packed16(inst, name.substr(5), guard);
    return;
  }
  if (name == "v_mad_u64_u32") {
    trace::record_rule(trace::RuleId::LowerValuInt);
    // a * b + c, c and the result 64 bits wide; the carry out
    // of the sum is this lane's bit of the mask it names.
    V a = s(0);
    V b = s(1);
    const V x = src64(inst, 2);
    const bitcode::Ty i64t = s_.m.int_ty(64);
    s_.flags |= flags::kInt64;
    a = s_.m.cast(c, Cast::ZExt, a, i64t);
    b = s_.m.cast(c, Cast::ZExt, b, i64t);
    const V product = s_.m.bin(c, Bin::Mul, a, b);
    const V r = s_.m.bin(c, Bin::Add, product, x);
    const V carry = s_.m.cmp(c, pred::kIult, r, x);
    const u8 reg = dst_vgpr(v, "a 64-bit result");
    const auto [lo, hi] = split64(r);
    write(inst, Reg::v(reg), lo, guard);
    write(inst, Reg::v(plus(reg, 1)), hi, guard);
    if (v.carry && v.carry->kind == Operand::Scalar) {
      if (const std::optional<ir::Value> w = inst.write(Reg::s(v.carry->code))) lane_bits_.insert_or_assign(*w, carry);
    }
    masks_as_data();
    return;
  }
  if (name == "v_lshlrev_b64" || name == "v_lshrrev_b64" || name == "v_ashrrev_i64") {
    trace::record_rule(trace::RuleId::LowerValuInt);
    V n = s(0);
    const V x = src64(inst, 1);
    const bitcode::Ty i64t = s_.m.int_ty(64);
    const V k63 = s_.m.i32_const(63);
    n = s_.m.bin(c, Bin::And, n, k63);
    n = s_.m.cast(c, Cast::ZExt, n, i64t);
    const Bin op = name == "v_lshlrev_b64" ? Bin::Shl : name == "v_lshrrev_b64" ? Bin::LShr : Bin::AShr;
    const V r = s_.m.bin(c, op, x, n);
    const u8 reg = dst_vgpr(v, "a 64-bit result");
    const auto [lo, hi] = split64(r);
    write(inst, Reg::v(reg), lo, guard);
    write(inst, Reg::v(plus(reg, 1)), hi, guard);
    return;
  }
  if (name == "v_cubeid_f32" || name == "v_cubesc_f32" || name == "v_cubetc_f32" || name == "v_cubema_f32") {
    // Cube-map face coordinates (AMD's ISA): the major axis is z
    // when |z| >= |x| and |z| >= |y|, else y when |y| >= |x|,
    // else x.
    const V x = f(0);
    const V y = f(1);
    const V z = f(2);
    const V ax = unary(6, x);
    const V ay = unary(6, y);
    const V az = unary(6, z);
    const V zx = s_.m.cmp(c, pred::kOge, az, ax);
    const V zy = s_.m.cmp(c, pred::kOge, az, ay);
    const V zmaj = s_.m.bin(c, Bin::And, zx, zy);
    const V ymaj = s_.m.cmp(c, pred::kOge, ay, ax);
    const V zero = s_.m.f32_const(0);
    const auto neg = [&](V val) { return s_.m.cmp(c, pred::kOlt, val, zero); };
    const auto minus = [&](V val) {
      const V nz = s_.m.f32_const(0x8000'0000);
      return s_.m.bin(c, Bin::Sub, nz, val);
    };
    const auto pick = [&](V zv, V yv, V xv) {
      const V t = s_.m.select(c, ymaj, yv, xv);
      return s_.m.select(c, zmaj, zv, t);
    };
    V r{};
    if (name == "v_cubeid_f32") {
      const auto k = [&](f32 val) { return s_.m.f32_const(std::bit_cast<u32>(val)); };
      const V nz = neg(z);
      const V ny = neg(y);
      const V nx = neg(x);
      const V f5 = k(5.0f);
      const V f4 = k(4.0f);
      const V f3 = k(3.0f);
      const V f2 = k(2.0f);
      const V f1 = k(1.0f);
      const V f0 = k(0.0f);
      const V zf = s_.m.select(c, nz, f5, f4);
      const V yf = s_.m.select(c, ny, f3, f2);
      const V xf = s_.m.select(c, nx, f1, f0);
      r = pick(zf, yf, xf);
    } else if (name == "v_cubesc_f32") {
      const V nz = neg(z);
      const V nx = neg(x);
      const V mx = minus(x);
      const V mz = minus(z);
      const V zf = s_.m.select(c, nz, mx, x);
      const V xf = s_.m.select(c, nx, z, mz);
      r = pick(zf, x, xf);
    } else if (name == "v_cubetc_f32") {
      const V ny = neg(y);
      const V my = minus(y);
      const V mz = minus(z);
      const V yf = s_.m.select(c, ny, mz, z);
      r = pick(my, yf, my);
    } else {
      const V t = pick(z, y, x);
      const V two = s_.m.f32_const(std::bit_cast<u32>(2.0f));
      r = s_.m.bin(c, Bin::Mul, t, two);
    }
    float_(r);
    return;
  }
  if (name == "v_movrels_b32" || name == "v_movreld_b32" || name == "v_movrelsd_b32") {
    // M0 indexes the source (movrels), the destination (movreld)
    // or both, from the encoded register up to the program's
    // VGPR count (the registers the instruction reads or writes).
    const ir::Value m0v = some_or(inst.read(Reg::s(ir::kM0)), "M0");
    const V m0 = i32_of(m0v);
    if (!(!v.src.empty() && v.src[0].kind == Operand::Vector && v.dst && v.dst->kind == Operand::Vector)) {
      fail("an M0-relative move");
    }
    const u8 sreg = v.src[0].code;
    const u8 dreg = v.dst->code;
    const bool indexed_src = name != "v_movreld_b32";
    V value{};
    if (indexed_src) {
      std::vector<V> regs;
      for (u32 k = 0; k <= 255u - sreg; ++k) {
        const std::optional<ir::Value> x = inst.read(Reg::v(sreg + k));
        if (!x) break;
        regs.push_back(i32_of(*x));
      }
      value = indexed_read(c, m0, regs);
    } else {
      value = s(0);
    }
    if (name == "v_movrels_b32") {
      int_(value);
      return;
    }
    for (u32 k = 0; k <= 255u - dreg; ++k) {
      if (!inst.write(Reg::v(dreg + k))) break;
      const std::optional<ir::Value> o = inst.read(Reg::v(dreg + k));
      const V old = o ? i32_of(*o) : s_.m.i32_const(0);
      const V kk = s_.m.i32_const(k);
      const V is = s_.m.cmp(c, pred::kEq, m0, kk);
      const V x = s_.m.select(c, is, value, old);
      write_placed(inst, Reg::v(dreg + k), x, guard);
    }
    return;
  }
  if (name == "v_swap_b32") {
    if (!(!v.src.empty() && v.src[0].kind == Operand::Vector && v.dst && v.dst->kind == Operand::Vector)) {
      fail("v_swap_b32");
    }
    const u8 sreg = v.src[0].code;
    const u8 dreg = v.dst->code;
    const V a = i32_of(some_or(inst.read(Reg::v(dreg)), "v_swap_b32"));
    const V b = i32_of(some_or(inst.read(Reg::v(sreg)), "v_swap_b32"));
    write_placed(inst, Reg::v(dreg), b, guard);
    if (dreg != sreg) write_placed(inst, Reg::v(sreg), a, guard);
    return;
  }
  if (name == "v_ffbh_u32" || name == "v_ffbh_i32") {
    // Counted from the top bit, -1 when none (DXIL's too).
    const V a = s(0);
    const u32 op = name == "v_ffbh_u32" ? 33 : 34;
    const V r = s_.op(c, "unaryBits.i32", Attr::ReadNone, s_.t.i32, op, {a});
    int_(r);
    return;
  }
  if (name == "v_mov_b32") {
    if (v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0) {
      const V a = f(0);
      float_(a);
      return;
    }
    const V a = s(0);
    int_(a);
    return;
  }
  if (one_of(name, {"v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_mul_legacy_f32", "v_max_f32",
                    "v_min_f32"})) {
    const V a = f(0);
    const V bb = f(1);
    V r{};
    if (name == "v_add_f32") {
      r = s_.m.bin(c, Bin::Add, a, bb);
    } else if (name == "v_sub_f32") {
      r = s_.m.bin(c, Bin::Sub, a, bb);
    } else if (name == "v_subrev_f32") {
      r = s_.m.bin(c, Bin::Sub, bb, a);
    } else if (name == "v_mul_f32") {
      r = s_.m.bin(c, Bin::Mul, a, bb);
    } else if (name == "v_mul_legacy_f32") {
      r = legacy_mul(inst, a, bb);
    } else if (name == "v_max_f32") {
      r = max_min(true, a, bb);
    } else {
      r = max_min(false, a, bb);
    }
    float_(r);
    return;
  }
  if (name == "v_fma_f32" || name == "v_fmaak_f32" || name == "v_fmamk_f32") {
    // shortcut: DXIL has no fused f32 multiply-add; FMad lets the driver fuse.
    const V a = f(0);
    const V bb = f(1);
    const V cc = f(2);
    const V r = fmad(a, bb, cc);
    float_(r);
    return;
  }
  if (name == "v_div_scale_f32") {
    // RDNA2 ISA: src0 = value to scale, src1 = denominator, src2 = numerator.
    const V a = f(0);
    const V den = f(1);
    const V num = f(2);
    const V ai = as_int(a);
    const V ni = as_int(num);
    const V di = as_int(den);
    const V k23 = s_.m.i32_const(23);
    const V k255 = s_.m.i32_const(0xFF);
    const V kabs = s_.m.i32_const(0x7FFF'FFFF);
    const V zero = s_.m.i32_const(0);
    const V k23_exp = s_.m.i32_const(23);
    const V k232_exp = s_.m.i32_const(232);
    const V k96 = s_.m.i32_const(96);
    const auto exp_of = [&](V x) {
      const V sh = s_.m.bin(c, Bin::LShr, x, k23);
      return s_.m.bin(c, Bin::And, sh, k255);
    };
    const V e1 = exp_of(ni);
    const V e2 = exp_of(di);
    const V n_abs = s_.m.bin(c, Bin::And, ni, kabs);
    const V d_abs = s_.m.bin(c, Bin::And, di, kabs);
    const V z1 = s_.m.cmp(c, pred::kEq, n_abs, zero);
    const V z2 = s_.m.cmp(c, pred::kEq, d_abs, zero);
    const V any_zero = s_.m.bin(c, Bin::Or, z1, z2);
    const V s1 = s_.m.cmp(c, pred::kEq, e1, k255);
    const V s2 = s_.m.cmp(c, pred::kEq, e2, k255);
    const V a12 = s_.m.bin(c, Bin::Or, s1, s2);
    const V special = s_.m.bin(c, Bin::Or, a12, any_zero);
    const V is_den = s_.m.cmp(c, pred::kEq, ai, di);
    const V diff = s_.m.bin(c, Bin::Sub, e2, e1);
    const V den_tiny = s_.m.cmp(c, pred::kIule, e2, k23_exp);
    const V den_huge = s_.m.cmp(c, pred::kIuge, e2, k232_exp);
    const V num_tiny_exp = s_.m.cmp(c, pred::kIule, e1, k23_exp);
    const V num_huge = s_.m.cmp(c, pred::kIuge, e1, k232_exp);
    V num_gap = s_.m.cmp(c, pred::kSge, diff, k96);
    const V t1 = s_.m.bool_const(true);
    const V not_den_huge = s_.m.bin(c, Bin::Xor, den_huge, t1);
    num_gap = s_.m.bin(c, Bin::And, num_gap, not_den_huge);
    const V num_tiny = s_.m.bin(c, Bin::Or, num_tiny_exp, num_gap);
    const V up_raw = s_.m.select(c, is_den, den_tiny, num_tiny);
    const V dn_raw = s_.m.select(c, is_den, den_huge, num_huge);
    const V t2 = s_.m.bool_const(true);
    const V not_special = s_.m.bin(c, Bin::Xor, special, t2);
    const V up = s_.m.bin(c, Bin::And, up_raw, not_special);
    const V dn = s_.m.bin(c, Bin::And, dn_raw, not_special);
    const V x_tiny = s_.m.bin(c, Bin::Xor, den_tiny, num_tiny);
    const V x_huge = s_.m.bin(c, Bin::Xor, den_huge, num_huge);
    const V uncancelled = s_.m.bin(c, Bin::Or, x_tiny, x_huge);
    const V flag_raw = s_.m.select(c, is_den, uncancelled, up_raw);
    const V flag = s_.m.bin(c, Bin::And, flag_raw, not_special);
    const V k_up = s_.m.f32_const(0x5F80'0000);
    const V k_dn = s_.m.f32_const(0x1F80'0000);
    const V a_up = s_.m.bin(c, Bin::Mul, a, k_up);
    const V a_dn = s_.m.bin(c, Bin::Mul, a, k_dn);
    V r = s_.m.select(c, dn, a_dn, a);
    r = s_.m.select(c, up, a_up, r);
    const V qnan = s_.m.f32_const(0x7FC0'0000);
    r = s_.m.select(c, any_zero, qnan, r);
    float_(r);
    if (v.carry && v.carry->kind == Operand::Scalar) {
      if (const std::optional<ir::Value> w = inst.write(Reg::s(v.carry->code))) lane_bits_.insert_or_assign(*w, flag);
    }
    masks_as_data();
    return;
  }
  if (name == "v_div_fmas_f32") {
    const V a = f(0);
    const V bb = f(1);
    const V cc = f(2);
    std::optional<structure::Bool> mask;
    if (const std::optional<ir::Value> vcc = inst.read(Reg::s(ir::kVcc))) {
      const auto it = x_.st.masks.find(*vcc);
      if (it != x_.st.masks.end()) mask = it->second;
    }
    const structure::Bool m = some_or(mask, "v_div_fmas_f32 without VCC");
    const V vcc = boolean(m, c);
    const V tmp = fmad(a, bb, cc);
    const V ci = as_int(cc);
    const V k23 = s_.m.i32_const(23);
    const V k255 = s_.m.i32_const(0xFF);
    const V k128 = s_.m.i32_const(128);
    const V sh = s_.m.bin(c, Bin::LShr, ci, k23);
    const V exp = s_.m.bin(c, Bin::And, sh, k255);
    const V exp_ge = s_.m.cmp(c, pred::kIuge, exp, k128);
    const V k_up = s_.m.f32_const(0x5F80'0000);
    const V k_dn = s_.m.f32_const(0x1F80'0000);
    const V scale = s_.m.select(c, exp_ge, k_up, k_dn);
    const V scaled = s_.m.bin(c, Bin::Mul, tmp, scale);
    const V r = s_.m.select(c, vcc, scaled, tmp);
    float_(r);
    return;
  }
  if (name == "v_div_fixup_f32") {
    const V q = f(0);
    const V den = f(1);
    const V num = f(2);
    const V qi = as_int(q);
    const V di = as_int(den);
    const V ni = as_int(num);
    const V ksign = s_.m.i32_const(0x8000'0000);
    const V kabs = s_.m.i32_const(0x7FFF'FFFF);
    const V kinf = s_.m.i32_const(0x7F80'0000);
    const V kqnan_bit = s_.m.i32_const(0x0040'0000);
    const V kneg_qnan = s_.m.i32_const(0xFFC0'0000);
    const V zero = s_.m.i32_const(0);
    const V sx = s_.m.bin(c, Bin::Xor, ni, di);
    const V sign = s_.m.bin(c, Bin::And, sx, ksign);
    const V q_abs = s_.m.bin(c, Bin::And, qi, kabs);
    const V d_abs = s_.m.bin(c, Bin::And, di, kabs);
    const V n_abs = s_.m.bin(c, Bin::And, ni, kabs);
    const V q_nan = s_.m.cmp(c, pred::kIugt, q_abs, kinf);
    const V d_nan = s_.m.cmp(c, pred::kIugt, d_abs, kinf);
    const V n_nan = s_.m.cmp(c, pred::kIugt, n_abs, kinf);
    const V d_inf = s_.m.cmp(c, pred::kEq, d_abs, kinf);
    const V n_inf = s_.m.cmp(c, pred::kEq, n_abs, kinf);
    const V d_zero = s_.m.cmp(c, pred::kEq, d_abs, zero);
    const V n_zero = s_.m.cmp(c, pred::kEq, n_abs, zero);
    const V both_inf = s_.m.bin(c, Bin::And, n_inf, d_inf);
    const V both_zero = s_.m.bin(c, Bin::And, n_zero, d_zero);
    const V invalid = s_.m.bin(c, Bin::Or, both_inf, both_zero);
    const V make_inf = s_.m.bin(c, Bin::Or, n_inf, d_zero);
    const V make_zero = s_.m.bin(c, Bin::Or, d_inf, n_zero);
    const V signed_q = s_.m.bin(c, Bin::Or, sign, q_abs);
    const V signed_inf = s_.m.bin(c, Bin::Or, sign, kinf);
    const V n_qnan = s_.m.bin(c, Bin::Or, ni, kqnan_bit);
    const V d_qnan = s_.m.bin(c, Bin::Or, di, kqnan_bit);
    // Priority (highest to lowest): n_nan, d_nan, invalid (0/0 or
    // Inf/Inf), make_inf (n_inf or d_zero), make_zero (d_inf or
    // n_zero), q_nan (overflowed quotient -> signed Inf), signed_q.
    // `q_nan` must stay below `make_zero` because `v_div_scale_f32`
    // and `v_fma_f32(-Inf, 0, 1)` produce qNaN on `0 / x` and `x / Inf`.
    V r = s_.m.select(c, q_nan, signed_inf, signed_q);
    r = s_.m.select(c, make_zero, sign, r);
    r = s_.m.select(c, make_inf, signed_inf, r);
    r = s_.m.select(c, invalid, kneg_qnan, r);
    r = s_.m.select(c, d_nan, d_qnan, r);
    r = s_.m.select(c, n_nan, n_qnan, r);
    const V rf = as_float(r);
    float_(rf);
    return;
  }
  if (name == "v_fmac_f32" || name == "v_mac_f32" || name == "v_mac_legacy_f32") {
    const V a = f(0);
    const V bb = f(1);
    const u8 reg = dst_vgpr(v, "an accumulator");
    const ir::Value accv = some_or(inst.read(Reg::v(reg)), "an accumulator");
    V acc{};
    if (const auto it = floats_.find(accv); it != floats_.end()) {
      acc = it->second;
    } else {
      const V x = i32_of(accv);
      acc = as_float(x);
    }
    V r{};
    if (name == "v_fmac_f32") {
      r = fmad(a, bb, acc);
    } else if (name == "v_mac_f32") {
      const V m = s_.m.bin(c, Bin::Mul, a, bb);
      r = s_.m.bin(c, Bin::Add, m, acc);
    } else {
      const V m = legacy_mul(inst, a, bb);
      r = s_.m.bin(c, Bin::Add, m, acc);
    }
    float_(r);
    return;
  }
  if (name == "v_mad_f32" || name == "v_madak_f32" || name == "v_madmk_f32" || name == "v_mad_legacy_f32") {
    const V a = f(0);
    const V bb = f(1);
    const V cc = f(2);
    const V m = name == "v_mad_legacy_f32" ? legacy_mul(inst, a, bb) : s_.m.bin(c, Bin::Mul, a, bb);
    const V r = s_.m.bin(c, Bin::Add, m, cc);
    float_(r);
    return;
  }
  if (name == "v_max3_f32" || name == "v_min3_f32" || name == "v_med3_f32") {
    const V a = f(0);
    const V bb = f(1);
    const V cc = f(2);
    V r{};
    if (name == "v_max3_f32") {
      const V t = max_min(true, a, bb);
      r = max_min(true, t, cc);
    } else if (name == "v_min3_f32") {
      const V t = max_min(false, a, bb);
      r = max_min(false, t, cc);
    } else {
      r = med3(a, bb, cc);
    }
    float_(r);
    return;
  }
  if (name == "v_rcp_f32" || name == "v_rcp_iflag_f32") {
    // The host's f32 divide is not exact (D3D allows 2.5 ULP; NVIDIA's `1/x` is
    // off by one ULP for some x). Where a rounding to a whole number reads the
    // reciprocal soon after (rcp_quantized) that ULP can be a whole step: the title
    // takes `ceil(w * rcp(w / 2))` for a scale of 2, which one ULP high makes 3 (1/984
    // at a 1968 wide render). There the quotient is corrected to the rounded reciprocal
    // (rcp_rounded); about 1 in 90 of the title's reciprocals. `v_rcp_iflag_f32` is
    // left as it is: its common use is the unsigned divide's estimate, which the divide
    // corrects itself. (Neo patch upstream/0101.)
    const V a = f(0);
    const V one = s_.m.f32_const(std::bit_cast<u32>(1.0f));
    V r = s_.m.bin(c, Bin::SDiv, one, a);
    if (name == "v_rcp_f32" && rcp_quantized(inst)) r = rcp_rounded(a, r);
    float_(r);
    return;
  }
  if (one_of(name, {"v_rsq_f32", "v_sqrt_f32", "v_log_f32", "v_exp_f32", "v_fract_f32", "v_trunc_f32", "v_floor_f32",
                    "v_ceil_f32", "v_rndne_f32", "v_sin_f32", "v_cos_f32"})) {
    const V a = f(0);
    const u32 op = name == "v_rsq_f32"     ? 25
                   : name == "v_sqrt_f32"  ? 24
                   : name == "v_log_f32"   ? 23
                   : name == "v_exp_f32"   ? 21
                   : name == "v_fract_f32" ? 22
                   : name == "v_trunc_f32" ? 29
                   : name == "v_floor_f32" ? 27
                   : name == "v_ceil_f32"  ? 28
                   : name == "v_rndne_f32" ? 26
                   : name == "v_sin_f32"   ? 13
                                           : 12;
    V r{};
    if (op == 12 || op == 13) {
      r = trig_turns(a, op == 12);
    } else if (op == 22) {
      r = fract(a, 1.0f, std::bit_cast<f32>(u32{0x3F7F'FFFF}));
    } else {
      r = unary(op, a);
    }
    float_(r);
    return;
  }
  if (name == "v_cvt_i32_f32" || name == "v_cvt_u32_f32" || name == "v_cvt_flr_i32_f32" ||
      name == "v_cvt_rpi_i32_f32") {
    V a = f(0);
    if (name == "v_cvt_rpi_i32_f32") {
      const V h = s_.m.f32_const(std::bit_cast<u32>(0.5f));
      a = s_.m.bin(c, Bin::Add, a, h);
    }
    if (name != "v_cvt_i32_f32" && name != "v_cvt_u32_f32") a = unary(27, a);
    // D3D's conversions saturate and give 0 for NaN, as the
    // hardware does (checked on the RX 6700 XT and WARP).
    const Cast op = name == "v_cvt_u32_f32" ? Cast::FpToUi : Cast::FpToSi;
    const V r = s_.m.cast(c, op, a, s_.t.i32);
    int_(r);
    return;
  }
  if (name == "v_permlane16_b32" || name == "v_permlanex16_b32") {
    // Each lane reads src0 of a lane of its own 32-lane half,
    // picked by nibble (lane & 15) of {src2, src1}: within its
    // own row of 16 (`v_permlane16`) or the other row of its
    // half (`v_permlanex16`). The pick stays inside a half, so a
    // console wave of 64 run as two host waves of 32 needs no
    // exchange.
    // shortcut: a source lane with EXEC clear is read as the host
    // gives it (the console keeps vdst unless op_sel's fetch
    // inactive bit is set).
    cross_lane(false);
    const V x = s(0);
    const V s1 = s(1);
    const V s2 = s(2);
    const bitcode::Ty i32t = s_.t.i32;
    const V lane = s_.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, {});
    const V k15 = s_.m.i32_const(15);
    const V k8 = s_.m.i32_const(8);
    const V k7 = s_.m.i32_const(7);
    const V k2 = s_.m.i32_const(2);
    const V k16 = s_.m.i32_const(16);
    const V not31 = s_.m.i32_const(~u32{31});
    const V not15 = s_.m.i32_const(~u32{15});
    const V low = s_.m.bin(c, Bin::And, lane, k15);
    // nibble `low` of the 64-bit selector: src1 holds lanes 0-7
    const V hi_word = s_.m.cmp(c, pred::kIuge, low, k8);
    const V word = s_.m.select(c, hi_word, s2, s1);
    const V n = s_.m.bin(c, Bin::And, low, k7);
    const V sh = s_.m.bin(c, Bin::Shl, n, k2);
    V pick = s_.m.bin(c, Bin::LShr, word, sh);
    pick = s_.m.bin(c, Bin::And, pick, k15);
    V row{};
    if (name == "v_permlanex16_b32") {
      // the other row of this half
      const V half = s_.m.bin(c, Bin::And, lane, not31);
      V other = s_.m.bin(c, Bin::And, lane, k16);
      other = s_.m.bin(c, Bin::Xor, other, k16);
      row = s_.m.bin(c, Bin::Or, half, other);
    } else {
      row = s_.m.bin(c, Bin::And, lane, not15);
    }
    const V from = s_.m.bin(c, Bin::Or, row, pick);
    const V r = read_lane(x, from);
    int_(r);
    return;
  }
  if (name == "v_cvt_f32_f64") {
    const auto [lo, hi] = f64_pair(inst, 0);
    const V bits = f64_to_f32_bits(lo, hi);
    const V r = as_float(bits);
    float_(r);
    return;
  }
  if (one_of(name, {"v_cvt_f32_i32", "v_cvt_f32_u32", "v_cvt_f32_ubyte0", "v_cvt_f32_ubyte1", "v_cvt_f32_ubyte2",
                    "v_cvt_f32_ubyte3"})) {
    V a = s(0);
    if (name.starts_with("v_cvt_f32_ubyte")) {
      const std::string_view n = name.substr(15);
      const V sh = s_.m.i32_const(8 * u32{static_cast<u8>(static_cast<u8>(n[0]) - u8{'0'})});
      const V ff = s_.m.i32_const(0xff);
      a = s_.m.bin(c, Bin::LShr, a, sh);
      a = s_.m.bin(c, Bin::And, a, ff);
    }
    const Cast op = name == "v_cvt_f32_i32" ? Cast::SiToFp : Cast::UiToFp;
    const V r = s_.m.cast(c, op, a, s_.t.f32);
    float_(r);
    return;
  }
  if (name == "v_fma_mix_f32" || name == "v_fma_mixlo_f16" || name == "v_fma_mixhi_f16") {
    // Each source is f32, or with op_sel_hi the low (op_sel: high)
    // f16 half; neg_hi is the absolute value here.
    std::vector<V> xs;
    for (usize i = 0; i < 3; ++i) {
      if (i >= v.src.size()) fail("a missing operand");
      const Operand& op = v.src[i];
      V x{};
      if ((v.opsel_hi >> i & 1) != 0) {
        const V xi = f16_operand(inst, op);
        V h = xi;
        if ((v.opsel >> i & 1) != 0) {
          const V k16 = s_.m.i32_const(16);
          h = s_.m.bin(c, Bin::LShr, xi, k16);
        }
        x = s_.op(c, "legacyF16ToF32", Attr::ReadNone, s_.t.f32, 131, {h});
      } else {
        const V xi = operand(inst, op);
        x = as_float(xi);
      }
      if ((v.neg_hi >> i & 1) != 0) x = unary(6, x);
      if ((v.neg >> i & 1) != 0) {
        const V z = s_.m.f32_const(0x8000'0000);
        x = s_.m.bin(c, Bin::Sub, z, x);
      }
      xs.push_back(x);
    }
    V r = fmad(xs[0], xs[1], xs[2]);
    if (name == "v_fma_mix_f32") {
      float_(r);
      return;
    }
    if (v.clamp) r = unary(7, r);
    // The f16 result goes to one half; the other half stays.
    const u8 reg = dst_vgpr(v, "a mixed-precision result");
    // An old value with none of its own (a first interpolation half the second
    // half recomputes) keeps zero, as in `write_half`.
    V old{};
    {
      std::optional<V> o;
      if (const std::optional<ir::Value> ov = inst.read(Reg::v(reg))) {
        const auto got = attempt([&] { return i32_of(*ov); });
        if (got) o = *got;
      }
      old = o ? *o : s_.m.i32_const(0);
    }
    V h = f16_narrow(r);
    u32 keep = 0;
    if (name == "v_fma_mixhi_f16") {
      const V k16 = s_.m.i32_const(16);
      keep = 0xFFFF;
      h = s_.m.bin(c, Bin::Shl, h, k16);
    } else {
      keep = 0xFFFF'0000;
    }
    const V keepv = s_.m.i32_const(keep);
    old = s_.m.bin(c, Bin::And, old, keepv);
    const V x = s_.m.bin(c, Bin::Or, old, h);
    write(inst, Reg::v(reg), x, guard);
    return;
  }
  if (name == "v_cvt_pkrtz_f16_f32") {
    const V a = f(0);
    const V bb = f(1);
    // (toward zero whatever MODE says)
    const V lo = f16_bits(a, true);
    V hi = f16_bits(bb, true);
    const V sh = s_.m.i32_const(16);
    hi = s_.m.bin(c, Bin::Shl, hi, sh);
    const V r = s_.m.bin(c, Bin::Or, lo, hi);
    int_(r);
    return;
  }
  if (name == "v_cvt_f16_f32" && v.opsel == 0) {
    // Rounded as MODE says (nearest even by default) into the low half
    // (`f16_narrow`).
    const V a = f(0);
    V r = f16_narrow(a);
    const u8 reg = dst_vgpr(v, "a 16-bit result outside a VGPR");
    r = low_half(inst, reg, r);
    int_(r);
    return;
  }
  if (name == "v_pack_b32_f16") {
    // Two f16 sources (op_sel: their high halves; abs and neg on
    // the sign bit) into the low and high half.
    std::vector<V> halves;
    for (usize k = 0; k < 2; ++k) {
      if (k >= v.src.size()) fail("a missing operand");
      const Operand& op = v.src[k];
      V x = f16_operand(inst, op);
      if ((v.opsel >> k & 1) != 0) {
        const V k16 = s_.m.i32_const(16);
        x = s_.m.bin(c, Bin::LShr, x, k16);
      }
      const V mask = s_.m.i32_const((v.abs >> k & 1) != 0 ? 0x7FFF : 0xFFFF);
      x = s_.m.bin(c, Bin::And, x, mask);
      if ((v.neg >> k & 1) != 0) {
        const V sign = s_.m.i32_const(0x8000);
        x = s_.m.bin(c, Bin::Xor, x, sign);
      }
      halves.push_back(x);
    }
    const V k16 = s_.m.i32_const(16);
    const V hi = s_.m.bin(c, Bin::Shl, halves[1], k16);
    const V r = s_.m.bin(c, Bin::Or, halves[0], hi);
    int_(r);
    return;
  }
  if (name == "v_cvt_f32_f16" && v.opsel == 0) {
    const V a = s(0);
    const V r = s_.op(c, "legacyF16ToF32", Attr::ReadNone, s_.t.f32, 131, {a});
    float_(r);
    return;
  }
  if (name == "v_cndmask_b32") {
    std::optional<ir::Value> mask;
    if (v.src.size() > 2 && v.src[2].kind == Operand::Scalar) mask = inst.read(Reg::s(v.src[2].code));
    constexpr Why kUntracked = "a select on an untracked mask";
    // a select among values made of scalars: on the compare's answer, which every
    // thread has, not on the lane's bit of the mask (clear outside EXEC)
    std::optional<V> answer;
    if (mask && free_on_ && free_bits_.contains(*mask)) {
      if (const auto it = lane_bits_.find(*mask); it != lane_bits_.end()) answer = it->second;
    }
    if (!answer) free_on_ = false;
    std::optional<structure::Bool> tracked;
    if (mask) {
      if (const auto it = x_.st.masks.find(*mask); it != x_.st.masks.end()) tracked = it->second;
    }
    V cond{};
    if (answer) {
      cond = *answer;
    } else if (tracked) {
      cond = boolean(*tracked, c);
    } else if (mask_data_ == MaskData::Console) {
      // A mask the code holds as a number (a constant bit
      // pattern: every other lane, every other pair...):
      // this lane's bit of it. Exact where host lanes are
      // the console's.
      // Each host wave taken as a wave of its own has no
      // console lane numbers to pick the bits by.
      if (local_) fail("a constant lane mask in a half-wave");
      const ir::Value m = some_or(mask, kUntracked);
      const auto lo_r = attempt([&] { return i32_of(m); });
      if (!lo_r) fail(kUntracked);
      const V lo = *lo_r;
      // wave64: the register after it holds lanes 32-63.
      std::optional<ir::Value> high;
      if (v.src.size() > 2 && v.src[2].kind == Operand::Scalar && x_.native.wave64) {
        high = some_or(inst.read(Reg::s(plus(v.src[2].code, 1))), kUntracked);
      }
      std::optional<V> hi;
      if (high) {
        const auto hi_r = attempt([&] { return i32_of(*high); });
        if (!hi_r) fail(kUntracked);
        hi = *hi_r;
      }
      cross_lane(false);
      cond = lane_bit(c, lo, hi);
    } else {
      fail(kUntracked);
    }
    if (v.abs != 0 || v.neg != 0) {
      const V a = f(0);
      const V bb = f(1);
      const V r = s_.m.select(c, cond, bb, a);
      float_(r);
      return;
    }
    const V a = s(0);
    const V bb = s(1);
    const V r = s_.m.select(c, cond, bb, a);
    int_(r);
    return;
  }
  if (one_of(name, {"v_add_co_u32", "v_sub_co_u32", "v_subrev_co_u32", "v_add_co_ci_u32", "v_sub_co_ci_u32",
                    "v_subrev_co_ci_u32"})) {
    // The carry (borrow) out is a lane mask: this lane's bit.
    V a = s(0);
    V bb = s(1);
    if (name.find("subrev") != std::string_view::npos) std::swap(a, bb);
    std::optional<V> cin;
    if (name.ends_with("_ci_u32")) {
      std::optional<ir::Value> mv;
      if (v.src.size() > 2 && v.src[2].kind == Operand::Scalar) mv = inst.read(Reg::s(v.src[2].code));
      std::optional<structure::Bool> mb;
      if (mv) {
        if (const auto it = x_.st.masks.find(*mv); it != x_.st.masks.end()) mb = it->second;
      }
      const structure::Bool m = some_or(mb, "a carry-in from an untracked mask");
      cin = boolean(m, c);
    }
    const auto [r, carry] = add_sub_carry(c, name.starts_with("v_add"), a, bb, cin);
    int_(r);
    if (v.carry && v.carry->kind == Operand::Scalar) {
      if (const std::optional<ir::Value> w = inst.write(Reg::s(v.carry->code))) lane_bits_.insert_or_assign(*w, carry);
    }
    masks_as_data();
    return;
  }
  if (name == "v_readlane_b32") {
    const V a = s(0);
    const V lane = s(1);
    // A computed lane in a pixel or vertex program is a host lane
    // (from a mask or `v_mbcnt`); a constant one is the console's.
    if (mask_data_ == MaskData::Host && lane.kind != V::Const) {
      s_.flags |= flags::kWaveOps;
    } else {
      cross_lane(false);
    }
    if (exchange_) {
      const u32 slot = std::get<0>(*exchange_);
      if (local_ && local_any_) {
        // this host wave's lane of that number (lanes 32..63 are 0..31 here)
        const V k31 = s_.m.i32_const(31);
        const V here = s_.m.bin(cur_, Bin::And, lane, k31);
        const V r = read_lane(a, here);
        int_(r);
        return;
      }
      if (local_) fail("a lane read in a half-wave");
      if (std::get<1>(*exchange_)) {
        // a group of 32 or fewer: the lane is in this host wave
        const V r = read_lane(a, lane);
        int_(r);
        return;
      }
      // the lane that holds it may be in the other host wave: it gives it through LDS
      if (!all_lanes(cur_ir_)) {
        need(cur_ir_);
        fail("a lane read where not every lane runs");
      }
      if (batch_slots_) {
        const V r = lane_reads(inst, a, lane);
        int_(r);
        return;
      }
      const V cl = console_lane();
      const V is = s_.m.cmp(cur_, pred::kEq, cl, lane);
      const V k = exchange_pair(slot);
      const auto at = begin_guarded(is);
      const V lds = s_.lds();
      V ptr = s_.m.element(cur_, lds, k);
      s_.m.store(cur_, ptr, a);
      end_guarded(at, {});
      const usize c2 = cur_;
      group_sync(c2);
      ptr = s_.m.element(c2, lds, k);
      const V r = s_.m.load(c2, ptr);
      group_sync(c2);
      int_(r);
      return;
    }
    const V r = read_lane(a, lane);
    int_(r);
    return;
  }
  if (name == "v_writelane_b32") {
    // The lane given takes the scalar; the others keep their value.
    const V a = s(0);
    const V lane = s(1);
    const u8 reg = dst_vgpr(v, "a lane write");
    const std::optional<ir::Value> o = inst.read(Reg::v(reg));
    const V old = o ? i32_of(*o) : s_.m.i32_const(0);
    cross_lane(false);
    if (local_ && !local_any_) fail("a lane write in a half-wave");
    const V me = console_lane();
    const V is = s_.m.cmp(c, pred::kEq, me, lane);
    const V r = s_.m.select(c, is, a, old);
    int_(r);
    return;
  }
  if (name == "v_readfirstlane_b32") {
    const auto& wreads = x_.res.waterfall.reads;
    if (!inst.writes.empty() &&
        std::find(wreads.begin(), wreads.end(), inst.writes.front().second) != wreads.end()) {
      // A waterfall loop's read of a descriptor dword: the lane's own.
      const V a = s(0);
      int_(a);
      return;
    }
    const std::optional<ir::Value> x0 = src0_value();
    if (x0 && own_bits_.alike.contains(*x0)) {
      // The bits a loop over a wave OR has still to visit (`own_bits`): every lane of
      // the host wave holds the same, so the first lane's is the lane's own.
      const V a = s(0);
      int_(a);
      return;
    }
    if (made_of_.reads.contains(cur_site_) && x0 && made_.contains(*x0)) {
      // A value made of scalars, which the lanes in EXEC hold: the number it was made
      // as, which every lane of the console wave computed for itself.
      const V m = made_.at(*x0);
      int_(m);
      return;
    }
    if (scalars_.reads.contains({cur_ir_, cur_inst_}) && x0 && free_.contains(*x0)) {
      // A value made of scalars alone, which every lane of EXEC holds: what this
      // thread's scalars make of it, with no wave operation (`made`).
      const V made = free_.at(*x0);
      int_(made);
      return;
    }
    const V a = s(0);
    // two host waves that exchange: the console's first lane may be in the other
    // one, unless every lane holds the same value
    bool alike = true;
    if (!v.src.empty() && v.src[0].kind == Operand::Vector) {
      const std::optional<ir::Value> x = inst.read(Reg::v(v.src[0].code));
      alike = x && (alike_ ? alike_->holds(*x, cur_ir_) : uniform_.contains(*x));
    }
    if (alike && alike_) {
      // Every lane of the console wave holds the same there (`alike`), inside
      // EXEC or not: the first lane's value is this lane's own. No other lane
      // is asked, so it does not matter which lanes the host runs together.
      int_(a);
      return;
    }
    const auto [mine, any] = first_lane(a, guard);
    const bool halves = exchange_ && !std::get<1>(*exchange_) && !local_;
    V r{};
    if (halves && !alike) {
      if (!all_lanes(cur_ir_)) {
        // shortcut: this takes the host wave's own first lane, exact when
        // the value is the same in every lane of the console wave (the
        // ray-tracing builder's scans read a sum of scalars this way, inside
        // a loop whose exit is per console wave).
        int_(mine);
        return;
      }
      const usize c = cur_;
      if (!guard && (emit::shader_opt() & bitcode::opt::kFirst) != 0) {
        // Every lane is in EXEC: the console's first lane is
        // lane 0, which the lower half of every console wave
        // has. No half needs to ask the other whether it has
        // a lane (an exchange of the constant 1: two group
        // barriers), and the lower half's value is the answer.
        const auto lo_hi = exchange_halves(c, mine);
        r = lo_hi.first;
      } else {
        const bitcode::Ty i32t = s_.t.i32;
        const V has = s_.m.cast(c, Cast::ZExt, any, i32t);
        const auto [lo_has, hi_has] = exchange_halves(c, has);
        const auto [lo, hi0] = exchange_halves(c, mine);
        const V z = s_.m.i32_const(0);
        const V in_lo = s_.m.cmp(c, pred::kNe, lo_has, z);
        const V in_hi = s_.m.cmp(c, pred::kNe, hi_has, z);
        // neither half has a lane in EXEC: the console reads lane 0
        const V hi = s_.m.select(c, in_hi, hi0, lo);
        r = s_.m.select(c, in_lo, lo, hi);
      }
    } else {
      r = mine;
    }
    r = helper_reads_own(a, r);
    int_(r);
    return;
  }
  const V r = integer(inst, name);
  int_(r);
}

}  // namespace larp::shader::emit::lower
