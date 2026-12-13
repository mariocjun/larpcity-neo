// lower.rs `impl Lower`, the VALU instructions (4 of 4): integer operations,
// compares and lane bits (`integer` to `lane_bits_for`, lower.rs 11973 to
// 12507 at release 06c7b857).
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

bool one_of(std::string_view name, std::initializer_list<std::string_view> names) {
  return std::find(names.begin(), names.end(), name) != names.end();
}

}  // namespace

V Lower::integer(const ir::Inst& inst, std::string_view name) {
  trace::record_rule(trace::RuleId::LowerValuInt);
  const usize c = cur_;
  const auto s = [&](usize k) { return src(inst, k); };
  const auto k = [&](u32 x) { return s_.m.i32_const(x); };
  const auto m31 = [&](V x) {
    const V k31 = s_.m.i32_const(31);
    return s_.m.bin(c, Bin::And, x, k31);
  };
  if (one_of(name, {"v_and_b32", "v_or_b32", "v_xor_b32", "v_add_nc_u32", "v_sub_nc_u32", "v_subrev_nc_u32",
                    "v_mul_lo_u32"})) {
    const V a = s(0);
    const V b = s(1);
    if (name == "v_and_b32") return s_.m.bin(c, Bin::And, a, b);
    if (name == "v_or_b32") return s_.m.bin(c, Bin::Or, a, b);
    if (name == "v_xor_b32") return s_.m.bin(c, Bin::Xor, a, b);
    if (name == "v_add_nc_u32") return s_.m.bin(c, Bin::Add, a, b);
    if (name == "v_sub_nc_u32") return s_.m.bin(c, Bin::Sub, a, b);
    if (name == "v_subrev_nc_u32") return s_.m.bin(c, Bin::Sub, b, a);
    return s_.m.bin(c, Bin::Mul, a, b);
  }
  if (name == "v_xnor_b32") {
    const V a = s(0);
    const V b = s(1);
    const V x = s_.m.bin(c, Bin::Xor, a, b);
    const V ones = k(0xFFFF'FFFF);
    return s_.m.bin(c, Bin::Xor, x, ones);
  }
  if (name == "v_not_b32") {
    const V a = s(0);
    const V ones = k(0xFFFF'FFFF);
    return s_.m.bin(c, Bin::Xor, a, ones);
  }
  if (name == "v_lshlrev_b32" || name == "v_lshrrev_b32" || name == "v_ashrrev_i32") {
    V sh = s(0);
    const V a = s(1);
    sh = m31(sh);
    const Bin op = name == "v_lshlrev_b32" ? Bin::Shl : name == "v_lshrrev_b32" ? Bin::LShr : Bin::AShr;
    return s_.m.bin(c, op, a, sh);
  }
  if (one_of(name, {"v_lshl_add_u32", "v_lshl_or_b32", "v_add_lshl_u32", "v_and_or_b32", "v_or3_b32", "v_xad_u32",
                    "v_add3_u32", "v_xor3_b32"})) {
    const V a = s(0);
    V b = s(1);
    V d = s(2);
    if (name == "v_lshl_add_u32" || name == "v_lshl_or_b32") {
      b = m31(b);
      const V t = s_.m.bin(c, Bin::Shl, a, b);
      const Bin op = name == "v_lshl_add_u32" ? Bin::Add : Bin::Or;
      return s_.m.bin(c, op, t, d);
    }
    if (name == "v_add_lshl_u32") {
      const V t = s_.m.bin(c, Bin::Add, a, b);
      d = m31(d);
      return s_.m.bin(c, Bin::Shl, t, d);
    }
    Bin o1 = Bin::Xor;
    Bin o2 = Bin::Xor;
    if (name == "v_and_or_b32") {
      o1 = Bin::And;
      o2 = Bin::Or;
    } else if (name == "v_or3_b32") {
      o1 = Bin::Or;
      o2 = Bin::Or;
    } else if (name == "v_xad_u32") {
      o1 = Bin::Xor;
      o2 = Bin::Add;
    } else if (name == "v_add3_u32") {
      o1 = Bin::Add;
      o2 = Bin::Add;
    }
    const V t = s_.m.bin(c, o1, a, b);
    return s_.m.bin(c, o2, t, d);
  }
  if (name == "v_mul_u32_u24" || name == "v_mul_i32_i24") {
    V a = s(0);
    V b = s(1);
    const V sh = k(8);
    const Bin op = name == "v_mul_i32_i24" ? Bin::AShr : Bin::LShr;
    a = s_.m.bin(c, Bin::Shl, a, sh);
    a = s_.m.bin(c, op, a, sh);
    b = s_.m.bin(c, Bin::Shl, b, sh);
    b = s_.m.bin(c, op, b, sh);
    return s_.m.bin(c, Bin::Mul, a, b);
  }
  if (name == "v_bfe_u32" || name == "v_bfe_i32") {
    const V a = s(0);
    const V off = s(1);
    V w = s(2);
    w = m31(w);
    return bfe(a, off, w, name == "v_bfe_i32");
  }
  if (name == "v_bfi_b32") {
    const V m = s(0);
    const V a = s(1);
    const V b = s(2);
    const V ones = k(0xFFFF'FFFF);
    const V nm = s_.m.bin(c, Bin::Xor, m, ones);
    const V x = s_.m.bin(c, Bin::And, m, a);
    const V y = s_.m.bin(c, Bin::And, nm, b);
    return s_.m.bin(c, Bin::Or, x, y);
  }
  if (name == "v_max_i32" || name == "v_min_i32" || name == "v_max_u32" || name == "v_min_u32") {
    const V a = s(0);
    const V b = s(1);
    const u8 p = name == "v_max_i32"   ? pred::kSgt
                 : name == "v_min_i32" ? pred::kSlt
                 : name == "v_max_u32" ? pred::kIugt
                                       : pred::kIult;
    const V t = s_.m.cmp(c, p, a, b);
    return s_.m.select(c, t, a, b);
  }
  if (name == "v_mul_hi_u32" || name == "v_mul_hi_i32") {
    const V a = s(0);
    const V b = s(1);
    return mul_hi(a, b, name == "v_mul_hi_i32");
  }
  if (name == "v_alignbit_b32" || name == "v_alignbyte_b32") {
    // The low dword of {a, b} >> shift.
    const V a = s(0);
    const V b = s(1);
    V sh = s(2);
    if (name == "v_alignbyte_b32") {
      const V three = k(3);
      const V t = s_.m.bin(c, Bin::And, sh, three);
      const V k3 = k(3);
      sh = s_.m.bin(c, Bin::Shl, t, k3);
    } else {
      sh = m31(sh);
    }
    const V k32 = k(32);
    const V lo = s_.m.bin(c, Bin::LShr, b, sh);
    V left = s_.m.bin(c, Bin::Sub, k32, sh);
    left = m31(left);
    V hi = s_.m.bin(c, Bin::Shl, a, left);
    const V zero = k(0);
    const V none = s_.m.cmp(c, pred::kEq, sh, zero);
    hi = s_.m.select(c, none, zero, hi);
    return s_.m.bin(c, Bin::Or, lo, hi);
  }
  if (name == "v_bfrev_b32") {
    const V a = s(0);
    return s_.op(c, "unary.i32", Attr::ReadNone, s_.t.i32, 30, {a});
  }
  if (name == "v_bcnt_u32_b32") {
    const V a = s(0);
    const V b = s(1);
    const V n = s_.op(c, "unaryBits.i32", Attr::ReadNone, s_.t.i32, 31, {a});
    return s_.m.bin(c, Bin::Add, n, b);
  }
  if (name == "v_mad_u32_u24" || name == "v_mad_i32_i24") {
    V a = s(0);
    V b = s(1);
    const V d = s(2);
    const V sh = k(8);
    const Bin op = name == "v_mad_i32_i24" ? Bin::AShr : Bin::LShr;
    a = s_.m.bin(c, Bin::Shl, a, sh);
    a = s_.m.bin(c, op, a, sh);
    b = s_.m.bin(c, Bin::Shl, b, sh);
    b = s_.m.bin(c, op, b, sh);
    const V m = s_.m.bin(c, Bin::Mul, a, b);
    return s_.m.bin(c, Bin::Add, m, d);
  }
  if (one_of(name, {"v_min3_i32", "v_max3_i32", "v_min3_u32", "v_max3_u32", "v_med3_i32", "v_med3_u32"})) {
    const V a = s(0);
    const V b = s(1);
    const V d = s(2);
    const bool signed_ = name.ends_with("i32");
    const u8 lt = signed_ ? pred::kSlt : pred::kIult;
    const u8 gt = signed_ ? pred::kSgt : pred::kIugt;
    const auto pick = [&](u8 p, V x, V y) {
      const V t = s_.m.cmp(c, p, x, y);
      return s_.m.select(c, t, x, y);
    };
    const std::string_view which = name.substr(2, 4);
    if (which == "min3") {
      const V t = pick(lt, a, b);
      return pick(lt, t, d);
    }
    if (which == "max3") {
      const V t = pick(gt, a, b);
      return pick(gt, t, d);
    }
    const V lo = pick(lt, a, b);
    const V hi = pick(gt, a, b);
    const V t = pick(lt, hi, d);
    return pick(gt, lo, t);
  }
  if (name == "v_perm_b32") {
    // Byte i of the result is byte S of {src0, src1} (src1 the
    // low dword) for selector byte S below 8; 8-11 repeat the
    // sign of bytes 1 and 3 of src1, then of src0; 12 is 0x00,
    // higher 0xFF.
    const gfx10::Valu& v = valu_fields(inst);
    std::optional<u32> sel;
    if (v.src.size() > 2 && v.src[2].kind == Operand::Literal) {
      sel = v.src[2].literal;
    } else if (v.src.size() > 2 && v.src[2].kind == Operand::Const) {
      sel = some_or(resource::inline_constant(v.src[2].code), name);
    }
    const V a = s(0);
    const V b = s(1);
    if (!sel) {
      const V sv = s(2);
      const std::optional<std::pair<u32, u64>> kv = s_.m.int_k(sv);
      if (kv && kv->first == 32) {
        sel = static_cast<u32>(kv->second);
      } else {
        return perm_dynamic(a, b, sv);
      }
    }
    return perm_constant(a, b, *sel);
  }
  if (name == "v_bfm_b32") {
    // ((1 << src0[4:0]) - 1) << src1[4:0]
    V a = s(0);
    V b = s(1);
    const V one = k(1);
    a = m31(a);
    b = m31(b);
    V m = s_.m.bin(c, Bin::Shl, one, a);
    m = s_.m.bin(c, Bin::Sub, m, one);
    return s_.m.bin(c, Bin::Shl, m, b);
  }
  if (name == "v_cvt_pk_u8_f32") {
    // src0 rounded to nearest even and saturated to a byte, into
    // byte src1[1:0] of src2.
    V f = fsrc(inst, 0);
    const V b = s(1);
    V d = s(2);
    f = unary(26, f);
    const V zero = s_.m.f32_const(0);
    const V max = s_.m.f32_const(std::bit_cast<u32>(255.0f));
    f = binary(35, f, zero);
    f = binary(36, f, max);
    V x = s_.m.cast(c, Cast::FpToUi, f, s_.t.i32);
    const V three = k(3);
    const V k3 = k(3);
    V sh = s_.m.bin(c, Bin::And, b, three);
    sh = s_.m.bin(c, Bin::Shl, sh, k3);
    x = s_.m.bin(c, Bin::Shl, x, sh);
    const V ff = k(0xFF);
    V hole = s_.m.bin(c, Bin::Shl, ff, sh);
    const V ones = k(0xFFFF'FFFF);
    hole = s_.m.bin(c, Bin::Xor, hole, ones);
    d = s_.m.bin(c, Bin::And, d, hole);
    return s_.m.bin(c, Bin::Or, d, x);
  }
  if (name == "v_ffbl_b32") {
    // -1 for zero, as DXIL's first-bit-low.
    const V a = s(0);
    return s_.op(c, "unaryBits.i32", Attr::ReadNone, s_.t.i32, 32, {a});
  }
  if (name == "v_mbcnt_lo_u32_b32" || name == "v_mbcnt_hi_u32_b32") {
    // Bits of the mask's low (high) half below this lane, plus src1:
    // with an all-ones mask, the lane index.
    const V a = s(0);
    const V b = s(1);
    // Mesh lanes are the console's by construction; pixel and
    // vertex lanes are the host's, as their masks are.
    bool every_lane = false;
    if (mask_data_ == MaskData::Host) {
      // Host lanes: the mask must be one (a ballot) or all lanes.
      const gfx10::Valu& v = valu_fields(inst);
      bool host = false;
      if (!v.src.empty() && v.src[0].kind == Operand::Const && v.src[0].code == 193) {
        every_lane = true;
        host = true;
      } else if (!v.src.empty() && v.src[0].kind == Operand::Scalar) {
        const std::optional<ir::Value> m = inst.read(Reg::s(v.src[0].code));
        host = m && (x_.st.masks.contains(*m) || x_.st.highs.contains(*m));
      }
      if (!host) fail("v_mbcnt of a mask that is no ballot (console lane layout)");
      s_.flags |= flags::kWaveOps;
    } else if (!s_.mesh) {
      cross_lane(false);
    }
    V lane = console_lane();
    if (every_lane && !x_.native.wave64) {
      // The lane's own number in a wave32 program is 0 to 31, and a
      // host wave of 64 is two of its waves: lanes 32 to 63 are 0 to
      // 31 of the second. Left as the host's lane, the count below
      // stopped at 32 in the whole upper half of a host wave. A pixel
      // program dithers with the number (the glass program
      // `b37565055f2f7d3b` adds a frame counter to it at 0x574c and
      // takes the sum's low three bits as the corner of the light
      // grid's cell it reads): on RADV, whose pixel waves are 64
      // lanes, the upper half of each wave, 4 rows of every 8, read
      // one corner in every pixel, another each frame, and windows
      // showed bands that flickered. Nothing changes in a host wave
      // of 32.
      lane = m31(lane);
    }
    V below{};
    if (name == "v_mbcnt_lo_u32_b32") {
      below = lane;
    } else {
      const V k32 = k(32);
      const V z = k(0);
      const V t = s_.m.bin(c, Bin::Sub, lane, k32);
      const V low = s_.m.cmp(c, pred::kIult, lane, k32);
      below = s_.m.select(c, low, z, t);
    }
    // (1 << below) - 1, all ones from 32 on.
    const V one = k(1);
    const V k32 = k(32);
    const V ones = k(0xFFFF'FFFF);
    const V sh = m31(below);
    V m = s_.m.bin(c, Bin::Shl, one, sh);
    m = s_.m.bin(c, Bin::Sub, m, one);
    const V full = s_.m.cmp(c, pred::kIuge, below, k32);
    m = s_.m.select(c, full, ones, m);
    const V x = s_.m.bin(c, Bin::And, a, m);
    const V n = s_.op(c, "unaryBits.i32", Attr::ReadNone, s_.t.i32, 31, {x});
    return s_.m.bin(c, Bin::Add, n, b);
  }
  fail(name);
}

void Lower::compare(const ir::Inst& inst, std::string_view rest) {
  trace::record_rule(trace::RuleId::LowerCmp);
  const usize split = rest.rfind('_');
  if (split == std::string_view::npos) fail("a compare");
  const std::string_view op = rest.substr(0, split);
  const std::string_view ty = rest.substr(split + 1);
  const usize c = cur_;
  V r{};
  if ((ty == "f32" || ty == "f16") && op == "class") {
    // Bit k of src1 tests class k: signalling NaN, quiet NaN,
    // -inf, -normal, -denormal, -0, +0, +denormal, +normal, +inf.
    const bool f16 = ty == "f16";
    V x{};
    if (f16) {
      const gfx10::Valu& v = valu_fields(inst);
      V h = half_src(inst, 0);
      if ((v.abs & 1) != 0) {
        const V m = s_.m.i32_const(0x7FFF);
        h = s_.m.bin(c, Bin::And, h, m);
      }
      if ((v.neg & 1) != 0) {
        const V sgn = s_.m.i32_const(0x8000);
        h = s_.m.bin(c, Bin::Xor, h, sgn);
      }
      x = h;
    } else {
      const V xf = fsrc(inst, 0);
      x = as_int(xf);
    }
    const V mask = src(inst, 1);
    const auto k = [&](u32 val) { return s_.m.i32_const(val); };
    const u32 exp_sh = f16 ? 10 : 23;
    const u32 sign_sh = f16 ? 15 : 31;
    const u32 exp_mask = f16 ? 0x1F : 0xFF;
    const u32 mant_mask = f16 ? 0x03FF : 0x7F'FFFF;
    const u32 quiet_bit = f16 ? 0x0200 : 0x40'0000;
    const V k_exp = k(exp_sh);
    const V k_sign = k(sign_sh);
    const V k_emax = k(exp_mask);
    const V mant = k(mant_mask);
    const V quiet = k(quiet_bit);
    V e = s_.m.bin(c, Bin::LShr, x, k_exp);
    e = s_.m.bin(c, Bin::And, e, k_emax);
    const V m = s_.m.bin(c, Bin::And, x, mant);
    const V neg = s_.m.bin(c, Bin::LShr, x, k_sign);
    const V zero = k(0);
    const V e0 = s_.m.cmp(c, pred::kEq, e, zero);
    const V emax = s_.m.cmp(c, pred::kEq, e, k_emax);
    const V m0 = s_.m.cmp(c, pred::kEq, m, zero);
    V q = s_.m.bin(c, Bin::And, x, quiet);
    q = s_.m.cmp(c, pred::kNe, q, zero);
    // Positive classes 6-9; negative ones are 11 minus those.
    const V normal = k(8);
    const V inf = k(9);
    const V zero_c = k(6);
    const V denorm = k(7);
    V t = s_.m.select(c, m0, zero_c, denorm);
    t = s_.m.select(c, e0, t, normal);
    t = s_.m.select(c, emax, inf, t);
    const V eleven = k(11);
    const V mirrored = s_.m.bin(c, Bin::Sub, eleven, t);
    const V is_neg = s_.m.cmp(c, pred::kNe, neg, zero);
    t = s_.m.select(c, is_neg, mirrored, t);
    const V one = k(1);
    const V snan = k(0);
    const V nan_class = s_.m.select(c, q, one, snan);
    const V yes = s_.m.bool_const(true);
    V nan = s_.m.bin(c, Bin::Xor, m0, yes);
    nan = s_.m.bin(c, Bin::And, nan, emax);
    t = s_.m.select(c, nan, nan_class, t);
    V bit = s_.m.bin(c, Bin::LShr, mask, t);
    bit = s_.m.bin(c, Bin::And, bit, one);
    r = s_.m.cmp(c, pred::kNe, bit, zero);
  } else if (ty == "f32" || ty == "f16") {
    // Always false or true, NaNs included: constants, as for the
    // integer compares. As `fcmp false`/`fcmp true`, which DXC
    // never emits, WARP removes its device at the first dispatch.
    if (op == "f" || op == "tru") {
      lane(inst, op == "tru");
      return;
    }
    V a{};
    V b{};
    if (ty == "f16") {
      a = half_fsrc(inst, 0);
      b = half_fsrc(inst, 1);
    } else {
      a = fsrc(inst, 0);
      b = fsrc(inst, 1);
    }
    if (op == "lg") {
      // Ordered and not equal, false for a NaN, as `olt | ogt`.
      // `fcmp one` means the same, but the AMD D3D12 driver
      // runs it as unordered (true for a NaN) where NVIDIA
      // and WARP do not; olt and ogt agree on all three.
      const V lt = s_.m.cmp(c, pred::kOlt, a, b);
      const V gt = s_.m.cmp(c, pred::kOgt, a, b);
      r = s_.m.bin(c, Bin::Or, lt, gt);
    } else {
      u8 p = 0;
      if (op == "lt") {
        p = pred::kOlt;
      } else if (op == "eq") {
        p = pred::kOeq;
      } else if (op == "le") {
        p = pred::kOle;
      } else if (op == "gt") {
        p = pred::kOgt;
      } else if (op == "ge") {
        p = pred::kOge;
      } else if (op == "o") {
        p = pred::kOrd;
      } else if (op == "u") {
        p = pred::kUno;
      } else if (op == "nge") {
        p = pred::kUlt;
      } else if (op == "nlg") {
        p = pred::kUeq;
      } else if (op == "ngt") {
        p = pred::kUle;
      } else if (op == "nle") {
        p = pred::kUgt;
      } else if (op == "neq") {
        p = pred::kUne;
      } else if (op == "nlt") {
        p = pred::kUge;
      } else {
        fail(inst.name());
      }
      r = s_.m.cmp(c, p, a, b);
    }
  } else if (ty == "u64" || ty == "i64") {
    const V a = src64(inst, 0);
    const V b = src64(inst, 1);
    const bool signed_ = ty == "i64";
    u8 p = 0;
    if (op == "eq") {
      p = pred::kEq;
    } else if (op == "ne" || op == "lg") {
      p = pred::kNe;
    } else if (op == "lt") {
      p = signed_ ? pred::kSlt : pred::kIult;
    } else if (op == "le") {
      p = signed_ ? pred::kSle : pred::kIule;
    } else if (op == "gt") {
      p = signed_ ? pred::kSgt : pred::kIugt;
    } else if (op == "ge") {
      p = signed_ ? pred::kSge : pred::kIuge;
    } else {
      fail("a 64-bit compare");
    }
    r = s_.m.cmp(c, p, a, b);
  } else if (ty == "u32" || ty == "i32" || ty == "u16" || ty == "i16") {
    V a{};
    V b{};
    if (ty.ends_with("16")) {
      a = half_src(inst, 0);
      b = half_src(inst, 1);
      if (ty == "i16") {
        const V k16 = s_.m.i32_const(16);
        for (V* x : {&a, &b}) {
          const V t = s_.m.bin(c, Bin::Shl, *x, k16);
          *x = s_.m.bin(c, Bin::AShr, t, k16);
        }
      }
    } else {
      a = src(inst, 0);
      b = src(inst, 1);
    }
    const bool signed_ = ty == "i32" || ty == "i16";
    u8 p = 0;
    if (op == "eq") {
      p = pred::kEq;
    } else if (op == "ne" || op == "lg") {
      p = pred::kNe;
    } else if (op == "lt") {
      p = signed_ ? pred::kSlt : pred::kIult;
    } else if (op == "le") {
      p = signed_ ? pred::kSle : pred::kIule;
    } else if (op == "gt") {
      p = signed_ ? pred::kSgt : pred::kIugt;
    } else if (op == "ge") {
      p = signed_ ? pred::kSge : pred::kIuge;
    } else if (op == "f" || op == "t") {
      lane(inst, op == "t");
      return;
    } else {
      fail("an integer compare");
    }
    r = s_.m.cmp(c, p, a, b);
  } else {
    fail(inst.name());
  }
  lane_bits_for(inst, r);
}

void Lower::lane(const ir::Inst& inst, std::optional<bool> value) {
  const V b = s_.m.bool_const(value == std::optional<bool>(true));
  lane_bits_for(inst, b);
}

void Lower::lane_bits_for(const ir::Inst& inst, V r) {
  const gfx10::Valu* v = std::get_if<gfx10::Valu>(&inst.fields);
  if (v == nullptr) return;
  std::optional<u8> code;
  if (inst.name().starts_with("v_cmpx")) {
    code = ir::kExec;
  } else if (v->dst && v->dst->kind == Operand::Scalar) {
    code = v->dst->code;
  }
  if (code) {
    if (const std::optional<ir::Value> lo = inst.write(Reg::s(*code))) lane_bits_.insert_or_assign(*lo, r);
  }
  for (const auto& w : inst.writes) vals_.try_emplace(w.second, Val::missing("a lane mask read as data"));
}

}  // namespace larp::shader::emit::lower
