// `v_perm_b32` and `v_movrels_b32` for the DXIL emitter (port of larp-shader
// emit/lower/perm.rs).
//
// For `v_perm_b32`, each result byte is a byte of `{src0, src1}` (`src1` the low dword) picked by
// the matching selector byte of `src2`; 8-11 repeat the sign of bytes 1 and 3 of `src1`, then of
// `src0`; 12 is `0x00`, higher `0xFF`.
//
// For `v_movrels_b32`, `regs[m0]` (or `0` when `M0` names no register in `regs`) lowers as a
// `log2(regs.len())`-deep binary select tree instead of a linear chain of compares and selects.
#include <algorithm>
#include <bit>

#include "lower_impl.h"

namespace larp::shader::emit::lower {

Byte byte(u32 pick) {
  if (pick <= 3) return {Byte::Data, false, pick, false};
  if (pick <= 7) return {Byte::Data, true, pick - 4, false};
  if (pick <= 11) return {Byte::Sign, pick >= 10, 0, pick % 2 == 1};
  if (pick == 12) return {Byte::Zero, false, 0, false};
  return {Byte::Ones, false, 0, false};
}

// `v_perm_b32` with selector `sel` known at translation time: result bytes coming from the
// same source moved by the same distance become one shift and one mask (omitted when the shift
// already clears every other bit), sign bytes of one source become one arithmetic shift and
// a mask (omitted for `0xFFFF_FFFF`), and `0xFF` bytes fold into one constant.
V Lower::perm_constant(V a, V b, u32 sel) {
  trace::record_rule(trace::RuleId::LowerValuInt);
  usize c = cur_;
  // (source, left shift in bits, negative right) -> result bit mask
  struct Move {
    bool src;
    i32 shift;
    u32 mask;
  };
  struct Sign {
    bool src;
    bool high;
    u32 mask;
  };
  std::vector<Move> moves;
  std::vector<Sign> signs;
  u32 ones = 0;
  for (u32 i = 0; i < 4; ++i) {
    u32 at = u32{0xFF} << (8 * i);
    Byte what = byte(sel >> (8 * i) & 0xFF);
    switch (what.kind) {
      case Byte::Data: {
        i32 shift = 8 * (static_cast<i32>(i) - static_cast<i32>(what.j));
        bool found = false;
        for (Move& m : moves) {
          if (m.src == what.src && m.shift == shift) {
            m.mask |= at;
            found = true;
            break;
          }
        }
        if (!found) moves.push_back({what.src, shift, at});
        break;
      }
      case Byte::Sign: {
        bool found = false;
        for (Sign& s : signs) {
          if (s.src == what.src && s.high == what.high) {
            s.mask |= at;
            found = true;
            break;
          }
        }
        if (!found) signs.push_back({what.src, what.high, at});
        break;
      }
      case Byte::Zero: break;
      case Byte::Ones: ones |= at; break;
    }
  }
  std::vector<V> parts;
  for (const Move& mv : moves) {
    V x = mv.src ? a : b;
    u32 live = 0xFFFF'FFFFu;
    if (mv.shift > 0) {
      V k = s_.m.i32_const(static_cast<u32>(mv.shift));
      x = s_.m.bin(c, Bin::Shl, x, k);
      live = 0xFFFF'FFFFu << mv.shift;
    } else if (mv.shift < 0) {
      V k = s_.m.i32_const(static_cast<u32>(-mv.shift));
      x = s_.m.bin(c, Bin::LShr, x, k);
      live = 0xFFFF'FFFFu >> -mv.shift;
    }
    if ((live & ~mv.mask) == 0) {
      parts.push_back(x);
    } else {
      V m = s_.m.i32_const(mv.mask);
      parts.push_back(s_.m.bin(c, Bin::And, x, m));
    }
  }
  for (const Sign& sg : signs) {
    V x = sg.src ? a : b;
    if (!sg.high) {
      V k16 = s_.m.i32_const(16);
      x = s_.m.bin(c, Bin::Shl, x, k16);
    }
    V k31 = s_.m.i32_const(31);
    x = s_.m.bin(c, Bin::AShr, x, k31);
    if (sg.mask == 0xFFFF'FFFFu) {
      parts.push_back(x);
    } else {
      V m = s_.m.i32_const(sg.mask);
      parts.push_back(s_.m.bin(c, Bin::And, x, m));
    }
  }
  if (ones != 0 || parts.empty()) parts.push_back(s_.m.i32_const(ones));
  V r = parts[0];
  for (usize n = 1; n < parts.size(); ++n) r = s_.m.bin(c, Bin::Or, r, parts[n]);
  return r;
}

// `v_perm_b32` with a selector known only at run time. Selector bytes 0-15 index the 16 bytes
// of four dwords: `src1`, `src0`, the sign bytes (8-11) and `0xFFFF_FF00` (12 is `0x00`,
// 13-15 `0xFF`); a byte above 15 counts as 15. Per result byte: the selector byte, an
// unsigned minimum (`UMin`), a choice of dword among the four, a shift and a mask.
V Lower::perm_dynamic(V a, V b, V sv) {
  trace::record_rule(trace::RuleId::LowerValuInt);
  usize c = cur_;
  auto k = [&](u32 x) { return s_.m.i32_const(x); };
  // The sign bytes: bit 15 then 31 of src1, then of src0.
  std::optional<V> sx_acc;
  const std::array<std::pair<V, bool>, 4> sources{{{b, false}, {b, true}, {a, false}, {a, true}}};
  for (u32 i = 0; i < 4; ++i) {
    V x = sources[i].first;
    if (!sources[i].second) {
      V k16 = k(16);
      x = s_.m.bin(c, Bin::Shl, x, k16);
    }
    V k31 = k(31);
    x = s_.m.bin(c, Bin::AShr, x, k31);
    V m = k(u32{0xFF} << (8 * i));
    x = s_.m.bin(c, Bin::And, x, m);
    sx_acc = sx_acc ? s_.m.bin(c, Bin::Or, *sx_acc, x) : x;
  }
  V sx = must(sx_acc, "four sign bytes");
  V fixed = k(0xFFFF'FF00u);
  V ff = k(0xFF);
  V fifteen = k(15);
  V seven = k(7);
  V four = k(4);
  V three = k(3);
  V zero = k(0);
  std::optional<V> r;
  for (u32 i = 0; i < 4; ++i) {
    V s = sv;
    if (i > 0) {
      V at = k(8 * i);
      s = s_.m.bin(c, Bin::LShr, s, at);
    }
    if (i < 3) s = s_.m.bin(c, Bin::And, s, ff);
    auto i32t = s_.t.i32;
    s = s_.op(c, "binary.i32", Attr::ReadNone, i32t, 40, {s, fifteen});
    V high = s_.m.cmp(c, pred::kIugt, s, seven);
    V odd = s_.m.bin(c, Bin::And, s, four);
    odd = s_.m.cmp(c, pred::kNe, odd, zero);
    V low_word = s_.m.select(c, odd, a, b);
    V high_word = s_.m.select(c, odd, fixed, sx);
    V word = s_.m.select(c, high, high_word, low_word);
    V n = s_.m.bin(c, Bin::And, s, three);
    n = s_.m.bin(c, Bin::Shl, n, three);
    V x = s_.m.bin(c, Bin::LShr, word, n);
    x = s_.m.bin(c, Bin::And, x, ff);
    if (i > 0) {
      V at = k(8 * i);
      x = s_.m.bin(c, Bin::Shl, x, at);
    }
    r = r ? s_.m.bin(c, Bin::Or, *r, x) : x;
  }
  return must(r, "four bytes");
}

// `regs[m0]`, or 0 when `M0` names no register of `regs` (`v_movrels_b32`): a tree of selects
// on `M0`'s bits, `log2(regs.len())` deep, rather than a linear compare-and-select chain.
V Lower::indexed_read(usize c, V m0, std::vector<V> regs) {
  trace::record_rule(trace::RuleId::LowerValuInt);
  V zero = s_.m.i32_const(0);
  if (regs.empty()) return zero;
  u32 levels = static_cast<u32>(std::countr_zero(std::bit_ceil(regs.size())));
  std::vector<V> level = std::move(regs);
  V one = s_.m.i32_const(1);
  for (u32 bit = 0; bit < levels; ++bit) {
    V at = s_.m.i32_const(bit);
    V shifted = s_.m.bin(c, Bin::LShr, m0, at);
    V low = s_.m.bin(c, Bin::And, shifted, one);
    V set = s_.m.cmp(c, pred::kNe, low, zero);
    std::vector<V> next;
    next.reserve((level.size() + 1) / 2);
    for (usize n = 0; n < level.size(); n += 2) {
      V hi = n + 1 < level.size() ? level[n + 1] : zero;
      next.push_back(s_.m.select(c, set, hi, level[n]));
    }
    level = std::move(next);
  }
  // Past the last power of two the tree covers: no register.
  V span = s_.m.i32_const(u32{1} << levels);
  V within = s_.m.cmp(c, pred::kIult, m0, span);
  return s_.m.select(c, within, level[0], zero);
}

}  // namespace larp::shader::emit::lower
