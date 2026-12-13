// The geometry shader that completes the console's rectangle lists (list
// topology 17, pipeline topology type 19). A rectangle comes as three
// vertices, three corners of a screen-aligned rectangle; the hardware draws
// the whole rectangle and continues every vertex shader output linearly into
// the fourth corner. The host has no such topology: the draw goes out as a
// triangle list with this shader behind the translated vertex shader, so
// vertex counts, vertex numbers, indices and indirect arguments stay the
// title's, and each rectangle arrives here as one triangle.
//
// Which vertex is the corner between the other two varies: the title's
// full-screen rectangles come as top left, bottom left, bottom right (the
// second), its tiled lighting as top left, bottom left, top right (the
// first). The corner is the vertex that shares x with one of the others and y
// with the other; the fourth vertex lies opposite it, `a + b - corner` for
// the position and every float output. That holds for three vertices with one
// positive w (then it is the same in clip space and on the screen, whatever
// the interpolation mode); three that differ in w, or are not such corners,
// stay the triangle they make.
//
// Flat values are the first vertex's: both triangles start with it (the
// halves on either side of the diagonal through it, turning as the three
// vertices do), which is the vertex the host takes a flat input from, and the
// fourth vertex's integer outputs are the first vertex's.
//
// shortcut: that the console takes a rectangle's flat values from its first
// vertex follows from the hardware's provoking-vertex setting for triangles;
// it is not measured on a rectangle.
//
// Port of larp-shader emit/rect.rs, with `signature` of emit/mod.rs.
#include "larp/shader/emit/rect.h"

#include <algorithm>
#include <array>
#include <bit>
#include <string>
#include <utility>

#include "larp/shader/dxbc.h"
#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/rule_trace.h"

namespace larp::shader::emit {
namespace {

using bitcode::Attr;
using bitcode::Bin;
using bitcode::Term;
using bitcode::V;
using container::SigElement;
using shader::Geometry;
using shader::Shader;

// Vertices emitted per rectangle: two triangles.
constexpr u32 kVertices = 6;

// The scalars a geometry shader may emit per invocation (vertices times
// output components).
constexpr u32 kMaxScalars = 1024;

// `(1 << cols) - 1` as the Rust's release build computes it in a u8.
constexpr u8 all_columns(u8 cols) noexcept { return static_cast<u8>((u32{1} << (cols & 7)) - 1); }

// The Rust's `String::from_utf8_lossy`: every maximal ill-formed part
// becomes U+FFFD.
std::string utf8_lossy(std::span<const u8> s) {
  std::string out;
  usize i = 0;
  const usize n = s.size();
  const auto bad = [&] { out += "\xEF\xBF\xBD"; };
  while (i < n) {
    const u8 b0 = s[i];
    if (b0 < 0x80) {
      out.push_back(static_cast<char>(b0));
      ++i;
      continue;
    }
    usize need = 0;
    u8 lo = 0x80, hi = 0xBF;
    if (b0 >= 0xC2 && b0 <= 0xDF) {
      need = 1;
    } else if (b0 >= 0xE0 && b0 <= 0xEF) {
      need = 2;
      if (b0 == 0xE0) lo = 0xA0;
      if (b0 == 0xED) hi = 0x9F;
    } else if (b0 >= 0xF0 && b0 <= 0xF4) {
      need = 3;
      if (b0 == 0xF0) lo = 0x90;
      if (b0 == 0xF4) hi = 0x8F;
    } else {
      bad();
      ++i;
      continue;
    }
    usize k = 1;
    bool ok = true;
    for (; k <= need; ++k) {
      if (i + k >= n) {
        ok = false;
        break;
      }
      const u8 c = s[i + k];
      const u8 from = k == 1 ? lo : u8{0x80};
      const u8 to = k == 1 ? hi : u8{0xBF};
      if (c < from || c > to) {
        ok = false;
        break;
      }
    }
    if (ok) {
      for (usize j = 0; j <= need; ++j) out.push_back(static_cast<char>(s[i + j]));
      i += need + 1;
    } else {
      // The lead byte and the continuation bytes that were valid: one mark.
      bad();
      i += k;
    }
  }
  return out;
}

std::expected<std::vector<SigElement>, ShaderError> sig(std::span<const u8> dxil, FourCC fourcc) {
  LARP_TRY_LET(c, Container::parse(dxil));
  if (const Part* part = c.part(fourcc)) return signature(part->data);
  return std::vector<SigElement>{};
}

// Column `col` of input `id` at vertex `vertex` of the triangle.
V load(Shader& s, usize id, u8 col, u32 vertex) {
  const bool is_float = s.inputs[id].comp == 9;
  const std::string_view name = is_float ? "loadInput.f32" : "loadInput.i32";
  const bitcode::Ty ty = is_float ? s.t.f32 : s.t.i32;
  const std::array<V, 4> args{
      s.m.i32_const(static_cast<u32>(id)),
      s.m.i32_const(0),
      s.m.i8_const(col),
      s.m.i32_const(vertex),
  };
  const usize entry = s.entry;
  return s.op(entry, name, Attr::ReadNone, ty, 4, std::span<const V>(args));
}

// Two floats are equal.
V same(Shader& s, V a, V b) {
  const usize entry = s.entry;
  return s.m.cmp(entry, bitcode::pred::kOeq, a, b);
}

V both(Shader& s, V a, V b) {
  const usize entry = s.entry;
  return s.m.bin(entry, Bin::And, a, b);
}

V either(Shader& s, V a, V b) {
  const usize entry = s.entry;
  return s.m.bin(entry, Bin::Or, a, b);
}

V negate(Shader& s, V a) {
  const usize entry = s.entry;
  const V on = s.m.bool_const(true);
  return s.m.bin(entry, Bin::Xor, a, on);
}

// rect_list_gs from the vertex shader's outputs and the pixel shader's
// inputs.
std::expected<std::vector<u8>, ShaderError> build(std::vector<SigElement> outputs,
                                                  std::span<const SigElement> ps_inputs) {
  const auto unsupported = [](std::string_view what) { return std::unexpected(ShaderError::unsupported(0, what)); };
  if (std::any_of(outputs.begin(), outputs.end(), [](const SigElement& e) { return !e.row; })) {
    return unsupported("a rectangle list output without a register");
  }
  const auto found = std::find_if(outputs.begin(), outputs.end(),
                                  [](const SigElement& e) { return e.kind == 3 && e.comp == 9 && e.cols == 4; });
  if (found == outputs.end()) return unsupported("a rectangle list without a four-component position");
  const usize position = static_cast<usize>(found - outputs.begin());
  for (SigElement& e : outputs) {
    // Interpolation as `emit_program` declares a vertex shader's outputs; a
    // geometry shader's inputs carry the same modes.
    if (e.kind == 3) {
      e.interp = 4;
    } else if ((e.kind == 0 || e.kind == 6 || e.kind == 7) && e.comp == 9) {
      e.interp = 2;
    } else if (e.kind == 0) {
      e.interp = 1;
    } else {
      e.interp = 0;
    }
    e.usage = all_columns(e.cols);
  }
  Shader s(false);
  s.geometry = Geometry{kVertices};
  s.inputs = outputs;
  // The primitive id the pixel shader declares, as one more output.
  const SigElement* wanted = nullptr;
  for (const SigElement& e : ps_inputs) {
    if (e.kind == 10 && e.row) {
      wanted = &e;
      break;
    }
  }
  if (wanted && std::any_of(outputs.begin(), outputs.end(), [](const SigElement& o) { return o.kind == 10; })) {
    wanted = nullptr;
  }
  std::optional<usize> primitive;
  if (wanted) {
    const SigElement& e = *wanted;
    // Alone in its columns, and in a row of constant elements.
    const bool clash = std::any_of(outputs.begin(), outputs.end(), [&](const SigElement& o) {
      // (u8 sums, wrapping as the Rust's release build)
      const bool overlap = o.col < static_cast<u8>(e.col + e.cols) && e.col < static_cast<u8>(o.col + o.cols);
      return o.row == e.row && (o.interp != 1 || overlap);
    });
    if (clash) {
      return unsupported("a rectangle list whose primitive id shares a register with a vertex output");
    }
    SigElement added = e;
    added.interp = 1;
    added.usage = all_columns(e.cols);
    outputs.push_back(std::move(added));
    primitive = outputs.size() - 1;
  }
  u32 scalars = 0;
  for (const SigElement& e : outputs) scalars += u32{e.cols};
  if (scalars * kVertices > kMaxScalars) {
    return unsupported("a rectangle list with more output components than a geometry shader emits");
  }
  s.outputs = std::move(outputs);
  const usize b = s.entry;

  // Every input of the three vertices: [element][column][vertex].
  std::vector<std::vector<std::array<V, 3>>> corners;
  for (usize id = 0; id < s.inputs.size(); ++id) {
    std::vector<std::array<V, 3>> columns;
    for (u8 col = 0; col < s.inputs[id].cols; ++col) {
      const V v0 = load(s, id, col, 0);
      const V v1 = load(s, id, col, 1);
      const V v2 = load(s, id, col, 2);
      columns.push_back({v0, v1, v2});
    }
    corners.push_back(std::move(columns));
  }

  // One positive w, and no two vertices in one place. (The position has four
  // columns: checked above.)
  const std::array<V, 3> x = corners[position][0];
  const std::array<V, 3> y = corners[position][1];
  const std::array<V, 3> w = corners[position][3];
  const V zero = s.m.f32_const(0);
  V plain = s.m.cmp(b, bitcode::pred::kOgt, w[0], zero);
  for (usize k = 1; k < 3; ++k) {
    const V one_w = same(s, w[k], w[0]);
    plain = both(s, plain, one_w);
  }
  static constexpr std::pair<usize, usize> kPairs[] = {{0, 1}, {0, 2}, {1, 2}};
  for (const auto& [i, j] : kPairs) {
    const V same_x = same(s, x[i], x[j]);
    const V same_y = same(s, y[i], y[j]);
    const V together = both(s, same_x, same_y);
    const V apart = negate(s, together);
    plain = both(s, plain, apart);
  }
  // corner[i]: vertex i is the corner between the other two (the first that
  // shares x with one of them and y with the other).
  std::vector<V> corner;
  for (usize i = 0; i < 3; ++i) {
    const usize a = (i + 1) % 3;
    const usize c = (i + 2) % 3;
    const V xa = same(s, x[i], x[a]);
    const V yc = same(s, y[i], y[c]);
    const V xc = same(s, x[i], x[c]);
    const V ya = same(s, y[i], y[a]);
    const V one = both(s, xa, yc);
    const V other = both(s, xc, ya);
    const V shares = either(s, one, other);
    V here = both(s, shares, plain);
    for (const V earlier_corner : corner) {
      const V earlier = negate(s, earlier_corner);
      here = both(s, here, earlier);
    }
    corner.push_back(here);
  }

  // What the six emitted vertices carry: [element][column][vertex].
  std::vector<std::vector<std::array<V, 6>>> emitted;
  for (usize id = 0; id < corners.size(); ++id) {
    const bool is_float = s.inputs[id].comp == 9;
    std::vector<std::array<V, 6>> out;
    for (const std::array<V, 3>& column : corners[id]) {
      const V p0 = column[0];
      const V p1 = column[1];
      const V p2 = column[2];
      // The fourth vertex: `a + b - corner`. Integers (flat), and three
      // vertices without a corner, keep the first vertex's value; the second
      // triangle of the latter is then empty.
      V fourth = p0;
      if (is_float) {
        const std::array<std::array<V, 3>, 3> turns{{{p1, p2, p0}, {p2, p0, p1}, {p0, p1, p2}}};
        for (usize k = 0; k < 3; ++k) {
          const V sum = s.m.bin(b, Bin::Add, turns[k][0], turns[k][1]);
          const V opposite = s.m.bin(b, Bin::Sub, sum, turns[k][2]);
          fourth = s.m.select(b, corner[k], opposite, fourth);
        }
      }
      // Corner first: (v0, v1, v3), (v0, v3, v2). Second: (v0, v1, v2), (v0,
      // v2, v3). Third: (v0, v1, v2), (v0, v3, v1).
      const V third = s.m.select(b, corner[0], fourth, p2);
      const V fifth = s.m.select(b, corner[1], p2, fourth);
      V sixth = s.m.select(b, corner[0], p2, p1);
      sixth = s.m.select(b, corner[1], fourth, sixth);
      out.push_back({p0, p1, third, p0, fifth, sixth});
    }
    emitted.push_back(std::move(out));
  }

  // The rectangle's number: the triangle's, three vertices a rectangle.
  std::optional<std::pair<usize, V>> number;
  if (primitive) {
    const V n = s.op(b, "primitiveID.i32", Attr::ReadNone, s.t.i32, 108, std::span<const V>{});
    number = std::pair<usize, V>{*primitive, n};
  }
  const V stream = s.m.i8_const(0);
  for (usize vertex = 0; vertex < kVertices; ++vertex) {
    for (usize id = 0; id < emitted.size(); ++id) {
      const std::string_view name = s.outputs[id].comp == 9 ? "storeOutput.f32" : "storeOutput.i32";
      const auto& columns = emitted[id];
      for (usize col = 0; col < columns.size(); ++col) {
        const std::array<V, 4> args{
            s.m.i32_const(static_cast<u32>(id)),
            s.m.i32_const(0),
            s.m.i8_const(static_cast<u8>(col)),
            columns[col][vertex],
        };
        s.op(b, name, Attr::NoUnwind, s.t.void_, 5, std::span<const V>(args));
      }
    }
    if (number) {
      const std::array<V, 4> args{
          s.m.i32_const(static_cast<u32>(number->first)),
          s.m.i32_const(0),
          s.m.i8_const(0),
          number->second,
      };
      s.op(b, "storeOutput.i32", Attr::NoUnwind, s.t.void_, 5, std::span<const V>(args));
    }
    s.op(b, "emitStream", Attr::NoUnwind, s.t.void_, 97, {stream});
    // The strip ends after the first triangle.
    if (vertex == 2) s.op(b, "cutStream", Attr::NoUnwind, s.t.void_, 98, {stream});
  }
  s.m.terminate(b, Term::ret());
  return s.finish();
}

}  // namespace

std::expected<std::vector<SigElement>, ShaderError> signature(std::span<const u8> part) {
  using detail::u32_at;
  LARP_TRY_LET(count32, u32_at(part, 0));
  LARP_TRY_LET(base32, u32_at(part, 4));
  const usize count = count32;
  const usize base = base32;
  std::vector<SigElement> out;
  for (usize i = 0; i < count; ++i) {
    const usize at = base + 32 * i;
    LARP_TRY_LET(name_at32, u32_at(part, at + 4));
    const usize name_at = name_at32;
    if (name_at > part.size()) return std::unexpected(ShaderError::malformed("signature name out of bounds"));
    std::span<const u8> name = part.subspan(name_at);
    name = name.first(static_cast<usize>(std::find(name.begin(), name.end(), u8{0}) - name.begin()));
    // (`at + 24` is in bounds: the dword at `at + 4` was read)
    if (at + 24 >= part.size() || at + 24 < at) return std::unexpected(ShaderError::malformed("truncated"));
    const u8 mask = part[at + 24];
    LARP_TRY_LET(precision, u32_at(part, at + 28));
    if (precision != 0) {
      return std::unexpected(ShaderError::unsupported(0, "a minimum-precision signature element"));
    }
    LARP_TRY_LET(stream, u32_at(part, at));
    if (stream != 0) {
      return std::unexpected(ShaderError::unsupported(0, "a signature element of another stream"));
    }
    LARP_TRY_LET(semantic, u32_at(part, at + 12));
    u8 kind = 0;
    switch (semantic) {
      case 0: kind = 0; break;
      case 1: kind = 3; break;
      case 2: kind = 6; break;
      case 3: kind = 7; break;
      case 4: kind = 4; break;
      case 5: kind = 5; break;
      case 6: kind = 1; break;
      case 7: kind = 10; break;
      case 8: kind = 2; break;
      case 9: kind = 13; break;
      case 10: kind = 12; break;
      case 64: kind = 16; break;
      case 65: kind = 17; break;
      case 66: kind = 14; break;
      case 67: kind = 19; break;
      case 68: kind = 18; break;
      case 69: kind = 20; break;
      case 70: kind = 15; break;
      case 23: kind = 28; break;  // barycentrics
      case 25: kind = 30; break;  // cull primitive
      default:
        return std::unexpected(ShaderError::unsupported(0, "a system value in the signature"));
    }
    // 16-bit elements are declared 32-bit; reading or writing one converts
    // (16-bit values travel packed on the console).
    LARP_TRY_LET(raw, u32_at(part, at + 16));
    u8 comp = 0;
    if (kind == 13) {
      // DXIL declares the front face a uint (the validator insists).
      comp = 5;
    } else if (raw == 1 || raw == 4) {
      comp = 5;
    } else if (raw == 2 || raw == 5) {
      comp = 4;
    } else if (raw == 3 || raw == 6) {
      comp = 9;
    } else {
      return std::unexpected(ShaderError::unsupported(
          0, raw == 0 ? "a signature element of unknown type" : "a 64-bit signature element"));
    }
    LARP_TRY_LET(reg, u32_at(part, at + 20));
    LARP_TRY_LET(index, u32_at(part, at + 8));
    SigElement e;
    e.name = utf8_lossy(name);
    e.index = index;
    e.kind = kind;
    e.comp = comp;
    e.interp = 0;
    if (reg != 0xFFFF'FFFFu) e.row = reg;
    e.col = static_cast<u8>(std::min(std::countr_zero(mask), 3));
    e.cols = static_cast<u8>(std::max(std::popcount(mask), 1));
    e.usage = 0;
    e.half = raw >= 4 && raw <= 6;
    out.push_back(std::move(e));
  }
  return out;
}

std::expected<std::vector<u8>, ShaderError> rect_list_gs(std::span<const u8> vs,
                                                         std::optional<std::span<const u8>> ps) {
  trace::record_rule(trace::RuleId::RectListGs);
  LARP_TRY_LET(outputs, sig(vs, fourcc::kOsg1));
  std::vector<SigElement> wanted;
  if (ps) {
    LARP_TRY_LET(ins, sig(*ps, fourcc::kIsg1));
    wanted = std::move(ins);
  }
  return build(std::move(outputs), wanted);
}

}  // namespace larp::shader::emit
