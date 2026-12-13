// lower.rs `impl Lower`, the VALU instructions (3 of 4): 64-bit and 16-bit
// operands and operations (`src64` to `packed16`, lower.rs 11185 to 11972 at
// release 06c7b857).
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

// A register number plus one, wrapping at 8 bits as the Rust's release build.
u8 next(u8 reg) { return static_cast<u8>(reg + 1); }

bool one_of(std::string_view name, std::span<const std::string_view> names) {
  return std::find(names.begin(), names.end(), name) != names.end();
}

constexpr std::string_view kFloat2[] = {
    "v_add_f16", "v_sub_f16", "v_subrev_f16", "v_mul_f16", "v_max_f16", "v_min_f16",
};
constexpr std::string_view kFloat3[] = {
    "v_fma_f16", "v_mad_f16", "v_fmac_f16", "v_mac_f16", "v_max3_f16", "v_min3_f16", "v_med3_f16",
};
constexpr std::string_view kFloat1[] = {
    "v_rcp_f16",   "v_sqrt_f16",  "v_rsq_f16",  "v_log_f16",   "v_exp_f16", "v_fract_f16", "v_trunc_f16",
    "v_floor_f16", "v_ceil_f16",  "v_rndne_f16", "v_sin_f16",  "v_cos_f16", "v_cvt_f16_u16", "v_cvt_f16_i16",
};
constexpr std::string_view kInt[] = {
    "v_add_nc_u16",  "v_sub_nc_u16",  "v_subrev_nc_u16", "v_mul_lo_u16",  "v_lshlrev_b16",
    "v_lshrrev_b16", "v_ashrrev_i16", "v_max_u16",       "v_max_i16",     "v_min_u16",
    "v_min_i16",     "v_cvt_u16_f16", "v_cvt_i16_f16",   "v_cvt_norm_i16_f16", "v_cvt_norm_u16_f16",
};

}  // namespace

// A 64-bit source (a register pair; inline constants sign-extend).
V Lower::src64(const ir::Inst& inst, usize k) {
  const gfx10::Valu& v = valu_fields(inst);
  if ((v.abs >> k & 1) != 0 || (v.neg >> k & 1) != 0 || v.sdwa || v.dpp) fail("64-bit operand modifiers");
  const usize c = cur_;
  const bitcode::Ty i64t = s_.m.int_ty(64);
  s_.flags |= flags::kInt64;
  if (k >= v.src.size()) fail("a missing operand");
  const Operand op = v.src[k];
  const auto pair = [&](Reg r, Reg r1) {
    const V lo = i32_of(some_or(inst.read(r), "an unread operand"));
    const V hi = i32_of(some_or(inst.read(r1), "an unread operand"));
    return join64(lo, hi);
  };
  if (op.kind == Operand::Vector) return pair(Reg::v(op.code), Reg::v(next(op.code)));
  if (op.kind == Operand::Scalar && op.code != gfx10::kNull) return pair(Reg::s(op.code), Reg::s(next(op.code)));
  if (op.kind == Operand::Const && op.code >= 128 && op.code <= 208) {
    const u32 x = some_or(resource::inline_constant(op.code), "a special operand");
    return s_.m.int_const(i64t, i64{static_cast<i32>(x)});
  }
  // Literals and the null register: zero-extended.
  const V x = operand(inst, op);
  return s_.m.cast(c, Cast::ZExt, x, i64t);
}

// Reads an IEEE-754 binary64 operand as `(lo, hi)` 32-bit words, applying
// `abs` and `neg` input modifiers on operand `k`.
std::pair<V, V> Lower::f64_pair(const ir::Inst& inst, usize k) {
  const gfx10::Valu& v = valu_fields(inst);
  if (v.sdwa || v.dpp) fail("64-bit operand modifiers");
  if (k >= v.src.size()) fail("a missing operand");
  const Operand op = v.src[k];
  V lo{};
  V hi{};
  const auto pair = [&](Reg r, Reg r1) {
    lo = i32_of(some_or(inst.read(r), "an unread operand"));
    hi = i32_of(some_or(inst.read(r1), "an unread operand"));
  };
  if (op.kind == Operand::Vector) {
    pair(Reg::v(op.code), Reg::v(next(op.code)));
  } else if (op.kind == Operand::Scalar && op.code != gfx10::kNull) {
    pair(Reg::s(op.code), Reg::s(next(op.code)));
  } else if (op.kind == Operand::Const && op.code == 128) {
    lo = s_.m.i32_const(0);
    hi = s_.m.i32_const(0);
  } else if (op.kind == Operand::Const && op.code >= 240 && op.code <= 248) {
    constexpr f64 kInlineF64[9] = {
        0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0, 1.0 / 6.28318530717958647692528676655900577,
    };
    const u64 bits = std::bit_cast<u64>(kInlineF64[op.code - 240]);
    lo = s_.m.i32_const(static_cast<u32>(bits));
    hi = s_.m.i32_const(static_cast<u32>(bits >> 32));
  } else if (op.kind == Operand::Literal) {
    // GFX10 places a 32-bit literal in the high 32 bits of a 64-bit float operand.
    lo = s_.m.i32_const(0);
    hi = s_.m.i32_const(op.literal);
  } else {
    fail("a 64-bit float operand");
  }
  const usize c = cur_;
  if ((v.abs >> k & 1) != 0) {
    const V mask = s_.m.i32_const(0x7FFF'FFFF);
    hi = s_.m.bin(c, Bin::And, hi, mask);
  }
  if ((v.neg >> k & 1) != 0) {
    const V sign = s_.m.i32_const(0x8000'0000);
    hi = s_.m.bin(c, Bin::Xor, hi, sign);
  }
  return {lo, hi};
}

// Converts IEEE-754 binary64 `(lo, hi)` to binary32 bits with round-to-nearest-even,
// without requiring host `DOUBLES` (`f64`) support.
V Lower::f64_to_f32_bits(V lo, V hi) {
  const usize c = cur_;
  const V k0 = s_.m.i32_const(0);
  const V k1 = s_.m.i32_const(1);
  const V sign_mask = s_.m.i32_const(0x8000'0000);
  const V sign = s_.m.bin(c, Bin::And, hi, sign_mask);

  const V k20 = s_.m.i32_const(20);
  const V k7ff = s_.m.i32_const(0x7FF);
  V exp64 = s_.m.bin(c, Bin::LShr, hi, k20);
  exp64 = s_.m.bin(c, Bin::And, exp64, k7ff);

  const V frac_mask = s_.m.i32_const(0x000F'FFFF);
  const V frac_hi = s_.m.bin(c, Bin::And, hi, frac_mask);
  const V frac_any = s_.m.bin(c, Bin::Or, frac_hi, lo);
  const V frac_nz = s_.m.cmp(c, pred::kNe, frac_any, k0);

  const V k3 = s_.m.i32_const(3);
  const V k29 = s_.m.i32_const(29);
  const V m23_hi = s_.m.bin(c, Bin::Shl, frac_hi, k3);
  const V m23_lo = s_.m.bin(c, Bin::LShr, lo, k29);
  const V m23 = s_.m.bin(c, Bin::Or, m23_hi, m23_lo);

  const V rem_mask = s_.m.i32_const(0x1FFF'FFFF);
  const V rem = s_.m.bin(c, Bin::And, lo, rem_mask);
  const V half_rem = s_.m.i32_const(0x1000'0000);
  const V gt_half = s_.m.cmp(c, pred::kIugt, rem, half_rem);
  const V eq_half = s_.m.cmp(c, pred::kEq, rem, half_rem);
  const V m23_odd_bit = s_.m.bin(c, Bin::And, m23, k1);
  const V m23_odd = s_.m.cmp(c, pred::kNe, m23_odd_bit, k0);
  const V tie_up = s_.m.bin(c, Bin::And, eq_half, m23_odd);
  const V norm_round = s_.m.bin(c, Bin::Or, gt_half, tie_up);
  const V norm_inc = s_.m.select(c, norm_round, k1, k0);

  // Normal range: exp64 in [897, 1150] -> exp32 in [1, 254].
  const V k896 = s_.m.i32_const(896);
  const V k23 = s_.m.i32_const(23);
  const V exp32 = s_.m.bin(c, Bin::Sub, exp64, k896);
  const V exp32_sh = s_.m.bin(c, Bin::Shl, exp32, k23);
  V norm_body = s_.m.bin(c, Bin::Add, exp32_sh, m23);
  norm_body = s_.m.bin(c, Bin::Add, norm_body, norm_inc);
  const V norm_res = s_.m.bin(c, Bin::Or, sign, norm_body);

  // Subnormal range: exp64 in [874, 896] -> shift in [1, 23].
  const V k897 = s_.m.i32_const(897);
  const V k32 = s_.m.i32_const(32);
  const V k31 = s_.m.i32_const(31);
  const V imp = s_.m.i32_const(0x0080'0000);
  const V sig24 = s_.m.bin(c, Bin::Or, imp, m23);
  const V raw_shift = s_.m.bin(c, Bin::Sub, k897, exp64);
  // Clamp shift to [1, 23] so shifts never produce poison outside the subnormal branch.
  const V lt1 = s_.m.cmp(c, pred::kIult, raw_shift, k1);
  V shift = s_.m.select(c, lt1, k1, raw_shift);
  const V gt23 = s_.m.cmp(c, pred::kIugt, shift, k23);
  shift = s_.m.select(c, gt23, k23, shift);
  const V sub_m = s_.m.bin(c, Bin::LShr, sig24, shift);
  const V inv_shift = s_.m.bin(c, Bin::Sub, k32, shift);
  const V lost = s_.m.bin(c, Bin::Shl, sig24, inv_shift);
  const V round_bit = s_.m.bin(c, Bin::LShr, lost, k31);
  const V round_on = s_.m.cmp(c, pred::kNe, round_bit, k0);
  const V low31 = s_.m.i32_const(0x7FFF'FFFF);
  const V lost_lo = s_.m.bin(c, Bin::And, lost, low31);
  const V sticky = s_.m.bin(c, Bin::Or, lost_lo, rem);
  const V sticky_on = s_.m.cmp(c, pred::kNe, sticky, k0);
  const V sub_odd_bit = s_.m.bin(c, Bin::And, sub_m, k1);
  const V sub_odd = s_.m.cmp(c, pred::kNe, sub_odd_bit, k0);
  const V sub_tie = s_.m.bin(c, Bin::Or, sticky_on, sub_odd);
  const V sub_round = s_.m.bin(c, Bin::And, round_on, sub_tie);
  const V sub_inc = s_.m.select(c, sub_round, k1, k0);
  const V sub_body = s_.m.bin(c, Bin::Add, sub_m, sub_inc);
  const V sub_res = s_.m.bin(c, Bin::Or, sign, sub_body);

  // Underflow range: exp64 < 874. Only exp64 == 873 with non-zero fraction rounds up to min subnormal (1).
  const V k873 = s_.m.i32_const(873);
  const V eq873 = s_.m.cmp(c, pred::kEq, exp64, k873);
  const V round_min = s_.m.bin(c, Bin::And, eq873, frac_nz);
  const V min_bit = s_.m.select(c, round_min, k1, k0);
  const V under_res = s_.m.bin(c, Bin::Or, sign, min_bit);

  // Overflow / Inf / NaN: exp64 >= 1151.
  const V is_exp_all = s_.m.cmp(c, pred::kEq, exp64, k7ff);
  const V is_nan = s_.m.bin(c, Bin::And, is_exp_all, frac_nz);
  const V inf_bits = s_.m.i32_const(0x7F80'0000);
  const V qnan_bits = s_.m.i32_const(0x7FC0'0000);
  const V nan_body = s_.m.bin(c, Bin::Or, qnan_bits, m23);
  const V over_body = s_.m.select(c, is_nan, nan_body, inf_bits);
  const V over_res = s_.m.bin(c, Bin::Or, sign, over_body);

  // Select final result by exponent range.
  const V k874 = s_.m.i32_const(874);
  const V k1151 = s_.m.i32_const(1151);
  const V is_under = s_.m.cmp(c, pred::kIult, exp64, k874);
  const V is_sub = s_.m.cmp(c, pred::kIult, exp64, k897);
  const V is_over = s_.m.cmp(c, pred::kIuge, exp64, k1151);
  V r = s_.m.select(c, is_over, over_res, norm_res);
  r = s_.m.select(c, is_sub, sub_res, r);
  return s_.m.select(c, is_under, under_res, r);
}

V Lower::join64(V lo, V hi) {
  const usize c = cur_;
  const bitcode::Ty ty = s_.m.int_ty(64);
  lo = s_.m.cast(c, Cast::ZExt, lo, ty);
  hi = s_.m.cast(c, Cast::ZExt, hi, ty);
  const V shift = s_.m.int_const(ty, 32);
  hi = s_.m.bin(c, Bin::Shl, hi, shift);
  return s_.m.bin(c, Bin::Or, lo, hi);
}

// The low and high dwords of an i64.
std::pair<V, V> Lower::split64(V x) {
  const usize c = cur_;
  const bitcode::Ty i64t = s_.m.int_ty(64);
  const V k32 = s_.m.int_const(i64t, 32);
  const V lo = s_.m.cast(c, Cast::Trunc, x, s_.t.i32);
  V hi = s_.m.bin(c, Bin::LShr, x, k32);
  hi = s_.m.cast(c, Cast::Trunc, hi, s_.t.i32);
  return {lo, hi};
}

// Source `k` of a 16-bit operation in the low 16 bits (the rest 0):
// op_sel (or an SDWA word select) picks the high half; inline float
// constants are f16 values here.
V Lower::half_src(const ir::Inst& inst, usize k) {
  const gfx10::Valu& v = valu_fields(inst);
  if (k >= v.src.size()) fail("a missing operand");
  const Operand op = v.src[k];
  bool high = (v.opsel >> k & 1) != 0;
  if (v.sdwa) {
    const u8 sel = k < v.sdwa->src_sel.size() ? v.sdwa->src_sel[k] : u8{6};
    switch (sel) {
      case 4:
        break;
      case 5:
        high = true;
        break;
      case 6:
        break;
      default:
        fail("a byte select on a 16-bit operation");
    }
  }
  V x = src0_ && k == 0 ? *src0_ : f16_operand(inst, op);
  const usize c = cur_;
  if (high) {
    const V k16 = s_.m.i32_const(16);
    x = s_.m.bin(c, Bin::LShr, x, k16);
  }
  const V m = s_.m.i32_const(0xFFFF);
  return s_.m.bin(c, Bin::And, x, m);
}

// An f16 source as an f32 (exact), with its abs/neg modifiers.
V Lower::half_fsrc(const ir::Inst& inst, usize k) {
  const gfx10::Valu& v = valu_fields(inst);
  const V h = half_src(inst, k);
  const bitcode::Ty f32t = s_.t.f32;
  V f = s_.op(cur_, "legacyF16ToF32", Attr::ReadNone, f32t, 131, {h});
  if ((v.abs >> k & 1) != 0) f = unary(6, f);
  if ((v.neg >> k & 1) != 0) {
    const V z = s_.m.f32_const(0x8000'0000);
    f = s_.m.bin(cur_, Bin::Sub, z, f);
  }
  return f;
}

// Writes a 16-bit result (low bits of `x`) into the destination's low
// half, or its high half with op_sel bit 3 (or an SDWA WORD_1 select);
// the other half is kept (GFX10).
void Lower::write_half(const ir::Inst& inst, V x, std::optional<V> guard) {
  const gfx10::Valu& v = valu_fields(inst);
  const u8 reg = dst_vgpr(v, "a 16-bit result outside a VGPR");
  bool high = (v.opsel >> 3 & 1) != 0;
  // SDWA: the word written, the other one kept (preserve) or zero
  // (pad; a sign extension above the high word adds nothing).
  bool keep = true;
  if (v.sdwa) {
    const u8 sel = v.sdwa->dst_sel;
    const u8 unused = v.sdwa->dst_unused;
    if (sel == 4 && unused == 2) {
    } else if (sel == 5 && unused == 2) {
      high = true;
    } else if (sel == 4 || sel == 6) {
      keep = false;
    } else if (sel == 5) {
      high = true;
      keep = false;
    } else {
      fail("an SDWA destination of a 16-bit operation");
    }
  }
  const usize c = cur_;
  V old{};
  {
    std::optional<V> o;
    if (const std::optional<ir::Value> ov = inst.read(Reg::v(reg))) {
      const auto got = attempt([&] { return i32_of(*ov); });
      if (got && keep) o = *got;
    }
    old = o ? *o : s_.m.i32_const(0);
  }
  const V k16 = s_.m.i32_const(16);
  const V low = s_.m.i32_const(0xFFFF);
  x = s_.m.bin(c, Bin::And, x, low);
  V r{};
  if (high) {
    const V o = s_.m.bin(c, Bin::And, old, low);
    const V xs = s_.m.bin(c, Bin::Shl, x, k16);
    r = s_.m.bin(c, Bin::Or, o, xs);
  } else {
    const V keepv = s_.m.i32_const(0xFFFF'0000);
    const V o = s_.m.bin(c, Bin::And, old, keepv);
    r = s_.m.bin(c, Bin::Or, o, x);
  }
  write_placed(inst, Reg::v(reg), r, guard);
}

bool Lower::use_native_half(const gfx10::Valu& v) const {
  return !x_.options.convert_half && x_.options.native_f16 && x_.options.supports_f16 && mode16_ == u8{0} && !v.clamp &&
         v.omod == 0 && !emit::detail::lane_pairs;
}

// Inputs are exact widenings (including source modifiers). Branch before doing
// any narrow arithmetic. Never use a half NaN, infinity or subnormal, or allow
// a nonzero result below 2^-14. The slow arm keeps the original NaN payload,
// denormal and overflow handling, including FMad's two roundings.
V Lower::half_arithmetic(std::string_view op, V a, V b, std::optional<V> acc) {
  if (op == "subrev_f16") std::swap(a, b);
  const Bin bin = op == "add_f16" ? Bin::Add : op == "mul_f16" ? Bin::Mul : Bin::Sub;
  auto& m = s_.m;
  const auto k = [&](u32 x) { return m.i32_const(x); };
  const auto mag = [&](V f) { return m.bin(cur_, Bin::And, as_int(f), k(0x7fff'ffff)); };
  // Add/sub operands >= 2^-4 are multiples of 2^-14. Multiplication
  // needs only 2^-7. Limit magnitudes to < 128 to avoid overflow.
  const auto in_range = [&](V x, u32 lower) {
    const V offset = m.bin(cur_, Bin::Sub, x, k(lower));
    return m.cmp(cur_, pred::kIult, offset, k(0x4300'0000 - lower));
  };
  const V x = mag(a);
  const V y = mag(b);
  const u32 lower = acc ? 0x3e80'0000 : bin == Bin::Mul ? 0x3c00'0000 : 0x3d80'0000;
  const V ok_a = in_range(x, lower);
  const V ok_b = in_range(y, lower);
  V safe = m.bin(cur_, Bin::And, ok_a, ok_b);
  if (acc) {
    // For FMad insist on an exactly representable half product. A
    // power-of-two factor and both inputs >= 1/4 give that, with
    // product >= 1/16. Fused and split execution then agree.
    const auto power = [&](V t) {
      const V frac = m.bin(cur_, Bin::And, t, k(0x7f'ffff));
      return m.cmp(cur_, pred::kEq, frac, k(0));
    };
    const V pa = power(x);
    const V pb = power(y);
    const V exact = m.bin(cur_, Bin::Or, pa, pb);
    const V ok_c = in_range(mag(*acc), 0x3d80'0000);
    safe = m.bin(cur_, Bin::And, safe, m.bin(cur_, Bin::And, exact, ok_c));
  }

  const usize fast = m.new_block();
  const usize slow = m.new_block();
  const usize join = m.new_block();
  m.terminate(cur_, Term::cond_br(safe, fast, slow));
  s_.flags |= flags::kNative16;
  const auto half = m.half_ty();
  const auto narrow = [&](V f) { return m.cast(fast, Cast::FpTrunc, f, half); };
  const V ha = narrow(a);
  const V hb = narrow(b);
  const V h = acc ? s_.op(fast, "tertiary.f16", Attr::ReadNone, half, 46, {ha, hb, narrow(*acc)})
                  : m.bin(fast, bin, ha, hb);
  const V bits = m.cast(fast, Cast::Bitcast, h, m.int_ty(16));
  const V result = m.cast(fast, Cast::ZExt, bits, s_.t.i32);
  m.terminate(fast, Term::br(join));

  cur_ = slow;
  const V wide = acc ? fmad(a, b, *acc) : m.bin(slow, bin, a, b);
  const V fallback = f16_narrow(wide);
  m.terminate(slow, Term::br(join));
  cur_ = join;
  const V phi = m.phi(join, s_.t.i32);
  m.set_phi(phi, {{result, fast}, {fallback, slow}});
  return phi;
}

// 16-bit operations, computed in f32 or i32: f16 sums, differences and
// products are exact there and round once to f16 (f32 has the 2 x 11 +
// 2 bits that make double rounding harmless); false if `name` is none.
bool Lower::valu16(const ir::Inst& inst, std::string_view name, std::optional<V> guard) {
  if (!(one_of(name, kFloat1) || one_of(name, kFloat2) || one_of(name, kFloat3) || one_of(name, kInt)) &&
      !(name == "v_cvt_f16_f32" || name == "v_cvt_f32_f16")) {
    return false;
  }
  valu16_op(inst, name, guard, kFloat1, kFloat2, kFloat3);
  return true;
}

void Lower::valu16_op(const ir::Inst& inst, std::string_view name, std::optional<V> guard,
                      std::span<const std::string_view> float1, std::span<const std::string_view> float2,
                      std::span<const std::string_view> float3) {
  const bool is_f16 = name == "v_cvt_f32_f16" || name == "v_cvt_f16_f32" || one_of(name, float1) ||
                      one_of(name, float2) || one_of(name, float3);
  trace::record_rule(is_f16 ? trace::RuleId::LowerValuFloat : trace::RuleId::LowerValuInt);
  const gfx10::Valu& v = valu_fields(inst);
  const usize c = cur_;
  const bitcode::Ty i32t = s_.t.i32;
  const bitcode::Ty f32t = s_.t.f32;
  if (name == "v_cvt_f32_f16") {
    const V f = half_fsrc(inst, 0);
    write_f(inst, f, guard);
    return;
  }
  const auto float_result = [&](V f) {
    if (v.omod != 0) {
      constexpr f32 kFactors[4] = {1.0f, 2.0f, 4.0f, 0.5f};
      if (v.omod >= 4) panic("index out of bounds: the output modifier");
      const V k = s_.m.f32_const(std::bit_cast<u32>(kFactors[v.omod]));
      f = s_.m.bin(cur_, Bin::Mul, f, k);
    }
    if (v.clamp) f = unary(7, f);
    // Rounded as MODE says (`f16_narrow`).
    const V h = f16_narrow(f);
    write_half(inst, h, guard);
  };
  if (name == "v_cvt_f16_f32") {
    const V f = fsrc(inst, 0);
    float_result(f);
    return;
  }
  if (one_of(name, float2)) {
    const V a = half_fsrc(inst, 0);
    const V b = half_fsrc(inst, 1);
    V r{};
    if (use_native_half(v) && name != "v_max_f16" && name != "v_min_f16") {
      const V h = half_arithmetic(name.substr(2), a, b, std::nullopt);
      write_half(inst, h, guard);
      return;
    }
    if (name == "v_add_f16") {
      r = s_.m.bin(c, Bin::Add, a, b);
    } else if (name == "v_sub_f16") {
      r = s_.m.bin(c, Bin::Sub, a, b);
    } else if (name == "v_subrev_f16") {
      r = s_.m.bin(c, Bin::Sub, b, a);
    } else if (name == "v_mul_f16") {
      r = s_.m.bin(c, Bin::Mul, a, b);
    } else if (name == "v_max_f16") {
      r = max_min(true, a, b);
    } else {
      r = max_min(false, a, b);
    }
    float_result(r);
    return;
  }
  if (one_of(name, float3)) {
    const V a = half_fsrc(inst, 0);
    const V b = half_fsrc(inst, 1);
    V acc{};
    if (name == "v_fmac_f16" || name == "v_mac_f16") {
      // The accumulator is the destination's half that is written.
      const u8 reg = dst_vgpr(v, "an accumulator");
      V x = i32_of(some_or(inst.read(Reg::v(reg)), "an accumulator"));
      if ((v.opsel >> 3 & 1) != 0) {
        const V k16 = s_.m.i32_const(16);
        x = s_.m.bin(c, Bin::LShr, x, k16);
      }
      const V m = s_.m.i32_const(0xFFFF);
      x = s_.m.bin(c, Bin::And, x, m);
      acc = s_.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, {x});
    } else {
      acc = half_fsrc(inst, 2);
    }
    V r{};
    if (name == "v_fma_f16" || name == "v_fmac_f16" || name == "v_mad_f16" || name == "v_mac_f16") {
      if (use_native_half(v) && (name == "v_fma_f16" || name == "v_fmac_f16")) {
        const V h = half_arithmetic("fma_f16", a, b, acc);
        write_half(inst, h, guard);
        return;
      }
      // shortcut: fused f16 multiply-adds as FMad in f32 (the
      // product is exact; the sum rounds twice).
      r = fmad(a, b, acc);
    } else if (name == "v_max3_f16") {
      const V t = max_min(true, a, b);
      r = max_min(true, t, acc);
    } else if (name == "v_min3_f16") {
      const V t = max_min(false, a, b);
      r = max_min(false, t, acc);
    } else {
      r = med3(a, b, acc);
    }
    float_result(r);
    return;
  }
  if (one_of(name, float1)) {
    V r{};
    if (name == "v_cvt_f16_u16" || name == "v_cvt_f16_i16") {
      V x = half_src(inst, 0);
      Cast op = Cast::UiToFp;
      if (name == "v_cvt_f16_i16") {
        const V k16 = s_.m.i32_const(16);
        const V t = s_.m.bin(c, Bin::Shl, x, k16);
        x = s_.m.bin(c, Bin::AShr, t, k16);
        op = Cast::SiToFp;
      }
      r = s_.m.cast(c, op, x, f32t);
    } else if (name == "v_rcp_f16") {
      const V a = half_fsrc(inst, 0);
      const V one = s_.m.f32_const(std::bit_cast<u32>(1.0f));
      r = s_.m.bin(c, Bin::SDiv, one, a);
    } else {
      const V a = half_fsrc(inst, 0);
      const u32 op = name == "v_sqrt_f16"    ? 24
                     : name == "v_rsq_f16"   ? 25
                     : name == "v_log_f16"   ? 23
                     : name == "v_exp_f16"   ? 21
                     : name == "v_fract_f16" ? 22
                     : name == "v_trunc_f16" ? 29
                     : name == "v_floor_f16" ? 27
                     : name == "v_ceil_f16"  ? 28
                     : name == "v_rndne_f16" ? 26
                     : name == "v_sin_f16"   ? 13
                                             : 12;
      if (op == 12 || op == 13) {
        r = trig_turns(a, op == 12);
      } else if (op == 22) {
        // Any f16 in (-2^-11, 0) has fract >= 1 - 2^-12; clamp to 0x3bff (1 - 2^-11).
        r = fract(a, 1.0f - 1.0f / 4096.0f, 1.0f - 1.0f / 2048.0f);
      } else {
        r = unary(op, a);
      }
    }
    float_result(r);
    return;
  }
  if (name == "v_cvt_u16_f16" || name == "v_cvt_i16_f16") {
    if (v.clamp || v.omod != 0) fail("modifiers on a 16-bit integer operation");
    // Toward zero, saturating at the 16-bit range (infinities
    // included); NaN gives 0. Clamped in f32 first, where every
    // f16 is exact, so the conversion never leaves i32's range
    // (upstream PR #384's arithmetic; the source's abs and neg
    // modifiers are applied by `half_fsrc`, as before).
    const V a = half_fsrc(inst, 0);
    const bool u = name == "v_cvt_u16_f16";
    const f32 lo_f = u ? 0.0f : -32768.0f;
    const f32 hi_f = u ? 65535.0f : 32767.0f;
    const V lo = s_.m.f32_const(std::bit_cast<u32>(lo_f));
    const V hi = s_.m.f32_const(std::bit_cast<u32>(hi_f));
    V t = binary(35, a, lo);
    t = binary(36, t, hi);
    V r = s_.m.cast(c, Cast::FpToSi, t, i32t);
    const V nan = s_.m.cmp(c, pred::kUno, a, a);
    const V z = s_.m.i32_const(0);
    r = s_.m.select(c, nan, z, r);
    write_half(inst, r, guard);
    return;
  }
  if (name == "v_cvt_norm_i16_f16" || name == "v_cvt_norm_u16_f16") {
    if (v.clamp || v.omod != 0) fail("modifiers on a 16-bit integer operation");
    const V r = cvt_norm16(inst, name == "v_cvt_norm_i16_f16");
    write_half(inst, r, guard);
    return;
  }
  // 16-bit integers: computed on the low halves, the low 16 bits kept.
  if (v.clamp || v.omod != 0 || v.abs != 0 || v.neg != 0) fail("modifiers on a 16-bit integer operation");
  V r{};
  {
    V a = half_src(inst, 0);
    V b = half_src(inst, 1);
    const V k16 = s_.m.i32_const(16);
    const auto sext = [&](V x) {
      const V t = s_.m.bin(c, Bin::Shl, x, k16);
      return s_.m.bin(c, Bin::AShr, t, k16);
    };
    if (name.ends_with("_i16")) {
      a = sext(a);
      b = sext(b);
    }
    const V k15 = s_.m.i32_const(15);
    if (name == "v_add_nc_u16") {
      r = s_.m.bin(c, Bin::Add, a, b);
    } else if (name == "v_sub_nc_u16") {
      r = s_.m.bin(c, Bin::Sub, a, b);
    } else if (name == "v_subrev_nc_u16") {
      r = s_.m.bin(c, Bin::Sub, b, a);
    } else if (name == "v_mul_lo_u16") {
      r = s_.m.bin(c, Bin::Mul, a, b);
    } else if (name == "v_lshlrev_b16" || name == "v_lshrrev_b16" || name == "v_ashrrev_i16") {
      // src0 is the shift (4 bits), src1 the value.
      const V sh = s_.m.bin(c, Bin::And, a, k15);
      const V x = name == "v_ashrrev_i16" ? sext(b) : b;
      const Bin op = name == "v_lshlrev_b16" ? Bin::Shl : name == "v_lshrrev_b16" ? Bin::LShr : Bin::AShr;
      r = s_.m.bin(c, op, x, sh);
    } else {
      const u8 p = name == "v_max_u16"   ? pred::kIugt
                   : name == "v_min_u16" ? pred::kIult
                   : name == "v_max_i16" ? pred::kSgt
                                         : pred::kSlt;
      const V t = s_.m.cmp(c, p, a, b);
      r = s_.m.select(c, t, a, b);
    }
  }
  write_half(inst, r, guard);
}

// `v_cvt_norm_i16_f16` / `v_cvt_norm_u16_f16`: the f16 source (with its
// abs/neg modifiers) clamped to [-1, 1] or [0, 1], times 32767 or 65535,
// rounded to nearest even once from the exact product; NaN gives 0.
// Worked on the f16's bits in integers, because in f32 the product
// (up to 26 significant bits) would round before the rounding to an
// integer.
V Lower::cvt_norm16(const ir::Inst& inst, bool signed_) {
  const gfx10::Valu& v = valu_fields(inst);
  const usize c = cur_;
  const auto k = [&](u32 x) { return s_.m.i32_const(x); };
  V h = half_src(inst, 0);
  if ((v.abs & 1) != 0) {
    const V m = k(0x7FFF);
    h = s_.m.bin(c, Bin::And, h, m);
  }
  if ((v.neg & 1) != 0) {
    const V m = k(0x8000);
    h = s_.m.bin(c, Bin::Xor, h, m);
  }
  const u32 scale = signed_ ? 0x7FFF : 0xFFFF;
  const V k0 = k(0);
  const V k1 = k(1);
  const V k10 = k(10);
  const V mag_mask = k(0x7FFF);
  const V mag = s_.m.bin(c, Bin::And, h, mag_mask);
  const V k15 = k(15);
  V neg = s_.m.bin(c, Bin::LShr, h, k15);
  neg = s_.m.cmp(c, pred::kNe, neg, k0);
  // |x| < 1: x = m * 2^-s with m < 2^11 and 11 <= s <= 24.
  const V exp = s_.m.bin(c, Bin::LShr, mag, k10);
  const V man_mask = k(0x3FF);
  const V man = s_.m.bin(c, Bin::And, mag, man_mask);
  const V implicit = k(0x400);
  const V normal = s_.m.bin(c, Bin::Or, man, implicit);
  const V sub = s_.m.cmp(c, pred::kEq, exp, k0);
  const V m = s_.m.select(c, sub, man, normal);
  const V k25 = k(25);
  const V s_norm = s_.m.bin(c, Bin::Sub, k25, exp);
  const V k24 = k(24);
  const V sh = s_.m.select(c, sub, k24, s_norm);
  const V ks = k(scale);
  const V p = s_.m.bin(c, Bin::Mul, m, ks);
  const V q = s_.m.bin(c, Bin::LShr, p, sh);
  const V one_s = s_.m.bin(c, Bin::Shl, k1, sh);
  const V low_mask = s_.m.bin(c, Bin::Sub, one_s, k1);
  const V rem = s_.m.bin(c, Bin::And, p, low_mask);
  const V half = s_.m.bin(c, Bin::LShr, one_s, k1);
  const V above = s_.m.cmp(c, pred::kIugt, rem, half);
  const V tie = s_.m.cmp(c, pred::kEq, rem, half);
  V odd = s_.m.bin(c, Bin::And, q, k1);
  odd = s_.m.cmp(c, pred::kNe, odd, k0);
  const V tie_up = s_.m.bin(c, Bin::And, tie, odd);
  const V up = s_.m.bin(c, Bin::Or, above, tie_up);
  V r = s_.m.select(c, up, k1, k0);
  r = s_.m.bin(c, Bin::Add, q, r);
  // |x| >= 1 (and infinity) saturates; NaN gives 0.
  const V one_h = k(0x3C00);
  const V big = s_.m.cmp(c, pred::kIuge, mag, one_h);
  r = s_.m.select(c, big, ks, r);
  const V inf = k(0x7C00);
  const V nan = s_.m.cmp(c, pred::kIugt, mag, inf);
  r = s_.m.select(c, nan, k0, r);
  if (signed_) {
    const V n = s_.m.bin(c, Bin::Sub, k0, r);
    r = s_.m.select(c, neg, n, r);
  } else {
    r = s_.m.select(c, neg, k0, r);
  }
  const V m16 = k(0xFFFF);
  return s_.m.bin(c, Bin::And, r, m16);
}

// Half `high` of source `k` of a packed (VOP3P) operation, in the low
// 16 bits: op_sel picks the half the low result reads, op_sel_hi the
// half the high result reads. Packed integer instructions see the f32
// bits of an inline float constant.
V Lower::packed_src(const ir::Inst& inst, usize k, bool high, bool float_) {
  const gfx10::Valu& v = valu_fields(inst);
  if (k >= v.src.size()) fail("a missing operand");
  const Operand op = v.src[k];
  const bool sel = ((high ? v.opsel_hi : v.opsel) >> k & 1) != 0;
  V x = float_ ? f16_operand(inst, op) : operand(inst, op);
  const usize c = cur_;
  if (sel) {
    const V k16 = s_.m.i32_const(16);
    x = s_.m.bin(c, Bin::LShr, x, k16);
  }
  const V m = s_.m.i32_const(0xFFFF);
  return s_.m.bin(c, Bin::And, x, m);
}

// Packed 16-bit operations (`v_pk_*`): each half computed as the
// 16-bit operation does, f16 through f32 as in `valu16`.
void Lower::packed16(const ir::Inst& inst, std::string_view op, std::optional<V> guard) {
  const gfx10::Valu& v = valu_fields(inst);
  const bool float_ = op.ends_with("_f16");
  trace::record_rule(float_ ? trace::RuleId::LowerValuFloat : trace::RuleId::LowerValuInt);
  constexpr std::string_view kThree[] = {"fma_f16", "mad_u16", "mad_i16"};
  constexpr std::string_view kTwo[] = {
      "add_f16", "mul_f16", "min_f16", "max_f16", "add_u16", "sub_u16", "add_i16", "sub_i16",
      "mul_lo_u16", "lshlrev_b16", "lshrrev_b16", "ashrrev_i16", "max_u16", "min_u16", "max_i16", "min_i16",
  };
  usize n = 0;
  if (one_of(op, kThree)) {
    n = 3;
  } else if (one_of(op, kTwo)) {
    n = 2;
  } else {
    fail("a packed 16-bit operation");
  }
  if (v.omod != 0 || (!float_ && (v.clamp || v.neg != 0 || v.neg_hi != 0))) {
    fail("modifiers on a packed integer operation");
  }
  usize c = cur_;
  const bitcode::Ty f32t = s_.t.f32;
  std::vector<V> halves;
  for (const bool high : {false, true}) {
    std::vector<V> xs;
    for (usize k = 0; k < n; ++k) {
      const V h = packed_src(inst, k, high, float_);
      if (float_) {
        V f = s_.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, {h});
        const u8 neg = high ? v.neg_hi : v.neg;
        if ((neg >> k & 1) != 0) {
          const V z = s_.m.f32_const(0x8000'0000);
          f = s_.m.bin(c, Bin::Sub, z, f);
        }
        xs.push_back(f);
      } else {
        xs.push_back(h);
      }
    }
    V r{};
    if (float_ && use_native_half(v) && op != "max_f16" && op != "min_f16") {
      r = half_arithmetic(op, xs[0], xs[1], n == 3 ? std::optional<V>(xs[2]) : std::nullopt);
      c = cur_;
    } else if (float_) {
      V f{};
      if (op == "add_f16") {
        f = s_.m.bin(c, Bin::Add, xs[0], xs[1]);
      } else if (op == "mul_f16") {
        f = s_.m.bin(c, Bin::Mul, xs[0], xs[1]);
      } else if (op == "min_f16") {
        f = max_min(false, xs[0], xs[1]);
      } else if (op == "max_f16") {
        f = max_min(true, xs[0], xs[1]);
      } else {
        // shortcut: FMad in f32, as v_fma_f16.
        f = fmad(xs[0], xs[1], xs[2]);
      }
      if (v.clamp) f = unary(7, f);
      r = f16_narrow(f);
    } else {
      const V k16 = s_.m.i32_const(16);
      const auto sext = [&](V x) {
        const V t = s_.m.bin(c, Bin::Shl, x, k16);
        return s_.m.bin(c, Bin::AShr, t, k16);
      };
      if (op.ends_with("_i16")) {
        for (V& x : xs) x = sext(x);
      }
      const V k15 = s_.m.i32_const(15);
      if (op == "add_u16" || op == "add_i16") {
        r = s_.m.bin(c, Bin::Add, xs[0], xs[1]);
      } else if (op == "sub_u16" || op == "sub_i16") {
        r = s_.m.bin(c, Bin::Sub, xs[0], xs[1]);
      } else if (op == "mul_lo_u16") {
        r = s_.m.bin(c, Bin::Mul, xs[0], xs[1]);
      } else if (op == "mad_u16" || op == "mad_i16") {
        const V m = s_.m.bin(c, Bin::Mul, xs[0], xs[1]);
        r = s_.m.bin(c, Bin::Add, m, xs[2]);
      } else if (op == "lshlrev_b16" || op == "lshrrev_b16" || op == "ashrrev_i16") {
        const V sh = s_.m.bin(c, Bin::And, xs[0], k15);
        const Bin o = op == "lshlrev_b16" ? Bin::Shl : op == "lshrrev_b16" ? Bin::LShr : Bin::AShr;
        const V x = op == "ashrrev_i16" ? sext(xs[1]) : xs[1];
        r = s_.m.bin(c, o, x, sh);
      } else {
        const u8 p = op == "max_u16"   ? pred::kIugt
                     : op == "min_u16" ? pred::kIult
                     : op == "max_i16" ? pred::kSgt
                                       : pred::kSlt;
        const V t = s_.m.cmp(c, p, xs[0], xs[1]);
        r = s_.m.select(c, t, xs[0], xs[1]);
      }
    }
    const V m = s_.m.i32_const(0xFFFF);
    halves.push_back(s_.m.bin(c, Bin::And, r, m));
  }
  const V k16 = s_.m.i32_const(16);
  const V hi = s_.m.bin(c, Bin::Shl, halves[1], k16);
  const V r = s_.m.bin(c, Bin::Or, halves[0], hi);
  const u8 reg = dst_vgpr(v, "a packed result outside a VGPR");
  write(inst, Reg::v(reg), r, guard);
}

}  // namespace larp::shader::emit::lower
