// Console texture layouts against the Rust texture.rs: the format table and
// the first 300 cases of the refdiff generator (texture_cases.h), each line
// the exact text the Rust harness printed (see design/PROGRESS.md row 9).
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "formats/texture_cases.h"
#include "larp/core/hash.h"
#include "larp/core/platform.h"
#include "larp/formats/texture.h"

using namespace larp;

namespace {
const char* const kGolden[] = {
#include "formats_texture_golden.inc"
};

tex::Desc desc_of(tex::Dimension dimension, u32 w, u32 h, u32 d, u32 mips, u32 bytes, tex::Swizzle sw) {
  tex::Desc desc;
  desc.dimension = dimension;
  desc.width = w;
  desc.height = h;
  desc.depth = d;
  desc.mips = mips;
  desc.element_bytes = bytes;
  desc.block = 1;
  desc.samples = 1;
  desc.swizzle = sw;
  return desc;
}
}  // namespace

TEST(texture_matches_rust) {
  usize i = 0;
  usize different = 0;
  texcases::texture_cases(300, [&](const std::string& line) {
    if (i < std::size(kGolden) && line != kGolden[i]) {
      if (different++ < 5) std::printf("  line %zu:\n    c++  %s\n    rust %s\n", i, line.c_str(), kGolden[i]);
    }
    ++i;
  });
  CHECK(different == 0);
  CHECK(i == std::size(kGolden));
  CHECK(i == 500);  // 200 formats + 300 cases
}

// Every element of every mip and slice has its own bytes inside the
// texture, and tile() then detile() gives the rows back.
TEST(texture_addresses_are_disjoint_and_copies_round_trip) {
  using tex::Dimension;
  using tex::Swizzle;
  const tex::Desc descs[] = {
      desc_of(Dimension::Tex2d, 37, 21, 3, 6, 4, Swizzle::kLinear),
      desc_of(Dimension::Tex2d, 37, 21, 3, 6, 4, Swizzle::k256bS),
      desc_of(Dimension::Tex2d, 70, 45, 2, 7, 2, Swizzle::k4kbS),
      desc_of(Dimension::Tex2d, 70, 45, 1, 7, 16, Swizzle::k4kbD),
      desc_of(Dimension::Tex2d, 300, 130, 1, 9, 1, Swizzle::k64kbS),
      desc_of(Dimension::Tex2d, 129, 65, 2, 8, 8, Swizzle::k64kbD),
      desc_of(Dimension::Tex1d, 100, 1, 2, 7, 4, Swizzle::k4kbS),
      desc_of(Dimension::Tex3d, 20, 12, 9, 3, 1, Swizzle::k4kbS),
      desc_of(Dimension::Tex3d, 33, 18, 20, 5, 4, Swizzle::k64kbS),
      desc_of(Dimension::Tex3d, 9, 7, 5, 4, 2, Swizzle::kLinear),
  };
  for (const tex::Desc& desc : descs) {
    const auto made = tex::Layout::make(desc);
    REQUIRE(made.has_value());
    const tex::Layout& l = *made;
    REQUIRE(l.addressable());
    REQUIRE(l.mips.size() == desc.mips);
    const bool three_d = desc.dimension == Dimension::Tex3d;
    std::vector<u64> offsets;
    for (u32 mip = 0; mip < desc.mips; ++mip) {
      const tex::Mip& m = l.mips[mip];
      const u32 depth = three_d ? m.depth : desc.depth;
      for (u32 z = 0; z < depth; ++z) {
        for (u32 y = 0; y < m.height; ++y) {
          for (u32 x = 0; x < m.width; ++x) {
            const auto at = l.offset(mip, x, y, z);
            REQUIRE(at.has_value());
            offsets.push_back(*at);
          }
        }
      }
    }
    std::sort(offsets.begin(), offsets.end());
    bool disjoint = offsets.back() + desc.element_bytes <= l.size;
    for (usize k = 1; k < offsets.size(); ++k) disjoint = disjoint && offsets[k] - offsets[k - 1] >= desc.element_bytes;
    CHECK(disjoint);

    std::vector<u8> tiled(static_cast<usize>(l.size), 0);
    u64 s = 0x7e57;
    for (u32 mip = 0; mip < desc.mips; ++mip) {
      const tex::Mip& m = l.mips[mip];
      const usize row_pitch = usize{m.width} * desc.element_bytes + 3;
      const usize depth_pitch = row_pitch * m.height + 5;
      for (u32 slice = 0; slice < (three_d ? 1u : desc.depth); ++slice) {
        std::vector<u8> rows(depth_pitch * m.depth);
        for (u8& b : rows) b = static_cast<u8>(mix64(s += 0x9e3779b97f4a7c15ULL));
        REQUIRE(l.tile(tiled, mip, slice, rows, row_pitch, depth_pitch).has_value());
        std::vector<u8> back(rows.size(), 0);
        REQUIRE(l.detile(tiled, mip, slice, back, row_pitch, depth_pitch).has_value());
        bool same = true;
        for (u32 z = 0; z < m.depth; ++z) {
          for (u32 y = 0; y < m.height; ++y) {
            const usize row = z * depth_pitch + y * row_pitch;
            same = same && std::equal(rows.begin() + static_cast<std::ptrdiff_t>(row),
                                      rows.begin() + static_cast<std::ptrdiff_t>(row + usize{m.width} * desc.element_bytes),
                                      back.begin() + static_cast<std::ptrdiff_t>(row));
          }
        }
        CHECK(same);
        // The copy reads the same bytes offset() names.
        const auto at = l.offset(mip, m.width - 1, m.height - 1, three_d ? m.depth - 1 : slice);
        REQUIRE(at.has_value());
        const usize last = (usize{m.depth} - 1) * depth_pitch + (usize{m.height} - 1) * row_pitch +
                           (usize{m.width} - 1) * desc.element_bytes;
        CHECK(tiled[static_cast<usize>(*at)] == rows[last]);
      }
    }
  }
}

TEST(texture_errors_carry_the_rust_variant) {
  using tex::Dimension;
  using tex::Swizzle;
  const auto site = [](const auto& r) { return r.has_value() ? u16{99} : r.error().site; };
  // Invalid: no such mode, zero size, 3D in a 2D-only mode.
  CHECK(site(tex::Layout::make(desc_of(Dimension::Tex2d, 8, 8, 1, 1, 4, Swizzle{3}))) == 0);
  CHECK(site(tex::Layout::make(desc_of(Dimension::Tex2d, 0, 8, 1, 1, 4, Swizzle::k4kbS))) == 0);
  CHECK(site(tex::Layout::make(desc_of(Dimension::Tex3d, 8, 8, 8, 1, 4, Swizzle::k4kbD))) == 0);
  CHECK(tex::Layout::make(desc_of(Dimension::Tex2d, 0, 8, 1, 1, 4, Swizzle::k4kbS)).error().code == Errc::Malformed);

  // Unsupported: XOR modes have sizes but no addresses.
  const auto x = tex::Layout::make(desc_of(Dimension::Tex2d, 64, 64, 1, 3, 4, Swizzle::k64kbSX));
  REQUIRE(x.has_value());
  CHECK(!x->addressable());
  CHECK(site(x->offset(0, 0, 0, 0)) == 1);
  CHECK(x->offset(0, 0, 0, 0).error().code == Errc::Unsupported);
  CHECK(site(x->offset(0, 64, 0, 0)) == 0);  // outside comes first
  CHECK(site(x->offset(3, 0, 0, 0)) == 0);

  // TooSmall: either buffer, or rows closer than a row's bytes.
  const auto l = tex::Layout::make(desc_of(Dimension::Tex2d, 16, 16, 1, 1, 4, Swizzle::k4kbS));
  REQUIRE(l.has_value());
  std::vector<u8> tiled(static_cast<usize>(l->size)), rows(16 * 16 * 4);
  CHECK(l->detile(tiled, 0, 0, rows, 64, 0).has_value());
  CHECK(site(l->detile(std::span<const u8>(tiled).first(tiled.size() - 1), 0, 0, rows, 64, 0)) == 2);
  CHECK(site(l->detile(tiled, 0, 0, std::span<u8>(rows).first(rows.size() - 1), 64, 0)) == 2);
  CHECK(site(l->detile(tiled, 0, 0, rows, 63, 0)) == 2);
  CHECK(site(l->tile(tiled, 0, 0, rows, ~usize{0}, 0)) == 2);
  CHECK(l->detile(tiled, 0, 0, rows, 63, 0).error().code == Errc::OutOfRange);
  CHECK(site(l->detile(tiled, 1, 0, rows, 64, 0)) == 0);
  CHECK(site(l->detile(tiled, 0, 1, rows, 64, 0)) == 0);
  CHECK(l->subresource_depth(0) == 1);
  CHECK(l->subresource_depth(1) == 0);
}

TEST(texture_planes_and_formats) {
  CHECK(tex::Swizzle::k64kbRX.block_log2() == 16u);
  CHECK(tex::Swizzle::k4kbSX.block_log2() == 12u);
  CHECK(tex::Swizzle::k256bD.block_log2() == 8u);
  CHECK(tex::Swizzle::kLinear.block_log2() == 0u);
  CHECK(!tex::Swizzle{4}.block_log2().has_value());
  CHECK(tex::Swizzle::k64kbST.xor_() && !tex::Swizzle::k64kbD.xor_());
  CHECK(!tex::format(0).has_value());
  CHECK((tex::format(71) == tex::Format{8, 4, false}));   // BC1
  CHECK((tex::format(98) == tex::Format{16, 4, false}));  // BC7
  CHECK((tex::format(45) == tex::Format{4, 1, true}));    // D24S8

  // Depth-stencil: a 4-byte depth plane, then the 1-byte stencil plane.
  tex::TextureDesc desc;
  desc.dimension = tex::Dimension::Tex2d;
  desc.width = 1920;
  desc.height = 1080;
  desc.depth_or_array = 1;
  desc.mips = 1;
  desc.format = 45;
  desc.samples = 1;
  desc.swizzle = tex::Swizzle::k64kbZX;
  const auto t = tex::Texture::make(desc);
  REQUIRE(t.has_value());
  REQUIRE(t->planes.size() == 2);
  CHECK(!t->planes[0].stencil && t->planes[1].stencil);
  CHECK(t->planes[0].layout.desc.element_bytes == 4 && t->planes[1].layout.desc.element_bytes == 1);
  CHECK(t->planes[1].offset == t->planes[0].layout.size);
  CHECK(t->size == t->planes[1].offset + t->planes[1].layout.size);
  CHECK(t->alignment == 65536);

  // 0 mips: the full chain.
  desc.format = 71;
  desc.mips = 0;
  desc.swizzle = tex::Swizzle::k64kbS;
  const auto chain = tex::Texture::make(desc);
  REQUIRE(chain.has_value());
  CHECK(chain->planes.size() == 1 && chain->planes[0].layout.mips.size() == 11);
  CHECK(chain->planes[0].layout.mips[0].width == 480 && chain->planes[0].layout.mips[0].height == 270);
}

// Layout and pitch cases adapted from leixner's Neo PR #201 (c088cd8).
TEST(texture_thick_3d_mip_chain_shrinks_and_round_trips) {
  tex::TextureDesc desc;
  desc.dimension = tex::Dimension::Tex3d;
  desc.width = desc.height = 128;
  desc.depth_or_array = 64;
  desc.mips = 0;  // The full chain.
  desc.format = 28;  // RGBA8
  desc.samples = 1;
  desc.swizzle = tex::Swizzle::k64kbS;
  const auto made = tex::Texture::make(desc);
  REQUIRE(made.has_value() && made->planes.size() == 1);
  const tex::Layout& l = made->planes[0].layout;
  REQUIRE(l.thick && l.mips.size() == 8);
  CHECK((l.block == std::array<u32, 3>{32, 32, 16}));
  CHECK(l.first_tail_mip == 3 && l.alignment == 64 * 1024);
  CHECK(l.mips[2].offset == 64 * 1024);
  CHECK(l.mips[1].offset == 128 * 1024);
  CHECK(l.mips[0].offset == 640 * 1024);
  REQUIRE(l.size == 4736 * 1024);

  // Fill every level before reading any back so an overlapping mip cannot
  // pass by reading its own most recent write.
  std::vector<u8> tiled(static_cast<usize>(l.size));
  std::array<std::vector<u8>, 8> levels;
  u64 end = l.size;
  u64 seed = 17;
  for (u32 mip = 0; mip < levels.size(); ++mip) {
    const tex::Mip& m = l.mips[mip];
    REQUIRE(m.tail.has_value() == (mip >= 3));
    if (m.tail) {
      const auto at = l.offset(mip, 0, 0, 0);
      CHECK(at.has_value() && *at == m.tail->offset);
    } else {
      const u64 bytes = u64{m.pitch} * m.rows * m.depth_pitch * 4;
      CHECK(m.offset >= l.alignment && m.offset + bytes == end);
      end = m.offset;
    }
    const usize row = usize{m.width} * 4, slice = row * m.height;
    levels[mip].resize(slice * m.depth);
    for (u8& b : levels[mip]) b = static_cast<u8>(mix64(seed += 0x9e3779b97f4a7c15ULL));
    REQUIRE(l.tile(tiled, mip, 0, levels[mip], row, slice).has_value());
  }
  CHECK(end == l.alignment);
  for (u32 mip = 0; mip < levels.size(); ++mip) {
    const tex::Mip& m = l.mips[mip];
    const usize row = usize{m.width} * 4, slice = row * m.height;
    std::vector<u8> back(levels[mip].size());
    REQUIRE(l.detile(tiled, mip, 0, back, row, slice).has_value());
    CHECK(back == levels[mip]);
  }

  // Width and height fit from the start. Depth first fits at mip 2.
  desc.width = desc.height = 16;
  const auto tall = tex::Texture::make(desc);
  REQUIRE(tall.has_value() && tall->planes.size() == 1);
  const tex::Layout& depth = tall->planes[0].layout;
  REQUIRE(depth.thick && depth.mips.size() == 7);
  CHECK(depth.first_tail_mip == 2);
  CHECK(!depth.mips[0].tail && !depth.mips[1].tail && depth.mips[2].tail);
}

// Compare both copy directions to scalar offsets. A round trip alone
// would miss a permutation used by both copies. Check padding and guards
// on both buffers, including the bytes immediately outside the spans.
TEST(texture_swizzle_matches_scalar_offsets) {
  using tex::Dimension;
  using tex::Swizzle;
  u64 seed = 0xC0457E7AULL;
  enum class Pitch { Padded, Tight, Upload };
  const auto verify = [&](const tex::Desc& d, usize extra, Pitch pitch = Pitch::Padded) {
    const auto made = tex::Layout::make(d);
    REQUIRE(made.has_value());
    const tex::Layout& l = *made;
    REQUIRE(l.addressable());
    REQUIRE(l.mips.size() == d.mips);
    const bool volume = d.dimension == Dimension::Tex3d;
    const usize eb = d.element_bytes;
    for (const u32 side : l.block) CHECK(std::has_single_bit(side));
    const usize full = static_cast<usize>(l.size);
    const usize start = pitch == Pitch::Upload ? 0 : 1;
    std::vector<u8> source(full + 2);
    for (u8& b : source) b = static_cast<u8>(mix64(seed += 0x9e3779b97f4a7c15ULL));
    for (u32 mip = 0; mip < d.mips; ++mip) {
      const tex::Mip& m = l.mips[mip];
      const usize resident = static_cast<usize>(l.bytes_from(mip));
      REQUIRE(resident <= l.size);
      const auto tiled = std::span<const u8>(source).subspan(start, full);
      const usize row_bytes = usize{m.width} * eb + extra;
      const usize row_pitch = pitch == Pitch::Upload ? (row_bytes + 255) / 256 * 256 : row_bytes;
      const usize depth_pitch = row_pitch * m.height + (pitch == Pitch::Padded ? 7 : 0);
      for (u32 slice = 0; slice < (volume ? 1u : d.depth); ++slice) {
        std::vector<u8> linear(depth_pitch * m.depth + 2, 0xA5);
        std::vector<u8> retiled(full + 2, 0x5A);
        auto expected_linear = linear;
        auto expected_tiled = retiled;
        for (u32 z = 0; z < m.depth; ++z) {
          for (u32 y = 0; y < m.height; ++y) {
            const usize row = start + usize{z} * depth_pitch + usize{y} * row_pitch;
            for (u32 x = 0; x < m.width; ++x) {
              const auto off = l.offset(mip, x, y, volume ? z : slice);
              REQUIRE(off.has_value() && *off <= resident && eb <= resident - *off);
              const usize at = static_cast<usize>(*off);
              std::memcpy(expected_linear.data() + row + usize{x} * eb, tiled.data() + at, eb);
              std::memcpy(expected_tiled.data() + start + at, tiled.data() + at, eb);
            }
          }
        }
        const auto rows = std::span<u8>(linear).subspan(start, linear.size() - 2);
        const auto copy = [&](usize bytes) {
          const auto out = std::span<u8>(retiled).subspan(start, bytes);
          REQUIRE(l.detile(tiled.first(bytes), mip, slice, rows, row_pitch, depth_pitch).has_value());
          CHECK(linear == expected_linear);
          REQUIRE(l.tile(out, mip, slice, rows, row_pitch, depth_pitch).has_value());
          CHECK(retiled == expected_tiled);
        };
        copy(resident);
        if (resident < full) {
          std::fill(linear.begin(), linear.end(), u8{0xA5});
          std::fill(retiled.begin(), retiled.end(), u8{0x5A});
          copy(full);
        }
      }
    }
  };

  for (u32 eb : {1u, 2u, 4u, 8u, 16u}) {
    for (const auto sw : {Swizzle::k256bS, Swizzle::k256bD, Swizzle::k4kbS, Swizzle::k4kbD,
                          Swizzle::k64kbS, Swizzle::k64kbD}) {
      verify(desc_of(Dimension::Tex2d, 128, 64, 1, 1, eb, sw), 0);
      verify(desc_of(Dimension::Tex2d, 73, 39, 1, 1, eb, sw), 11);
    }
    for (const auto sw : {Swizzle::k4kbS, Swizzle::k64kbS})
      verify(desc_of(Dimension::Tex3d, 35, 19, 19, 4, eb, sw), 3);
  }
  auto bc = desc_of(Dimension::Tex2d, 260 * 4, 132 * 4, 1, 5, 16, Swizzle::k64kbD);
  bc.block = 4;
  verify(bc, 512);
  verify(desc_of(Dimension::Tex1d, 137, 1, 3, 3, 4, Swizzle::k4kbS), 3);

  // Tight rows on odd addresses, including an unaligned end of row.
  verify(desc_of(Dimension::Tex2d, 133, 71, 1, 1, 4, Swizzle::k64kbS), 3, Pitch::Tight);
  verify(desc_of(Dimension::Tex2d, 37, 19, 1, 2, 4, Swizzle::kLinear), 0, Pitch::Tight);
  verify(desc_of(Dimension::Tex2d, 128, 64, 1, 2, 4, Swizzle::k64kbS), 0, Pitch::Tight);
  verify(desc_of(Dimension::Tex2d, 64, 32, 1, 2, 16, Swizzle::k64kbD), 0, Pitch::Tight);
  verify(desc_of(Dimension::Tex3d, 32, 16, 12, 2, 4, Swizzle::k64kbS), 0, Pitch::Tight);

  // Upload rows align to 256 bytes. Include small tails, multiple array
  // slices, compressed blocks and rows with two additional alignment units.
  struct Shape {
    u32 w, h, depth, mips;
  };
  constexpr Shape shapes[] = {{1, 1, 1, 1}, {3, 5, 1, 1}, {13, 7, 1, 4},
                              {65, 67, 1, 7}, {128, 128, 2, 8}, {260, 132, 1, 5}};
  for (u32 eb : {1u, 2u, 4u, 8u, 16u}) {
    const u32 block = eb >= 8 ? 4 : 1;
    for (const auto sw : {Swizzle::kLinear, Swizzle::k256bS, Swizzle::k256bD, Swizzle::k4kbS,
                          Swizzle::k4kbD, Swizzle::k64kbS, Swizzle::k64kbD}) {
      for (const Shape& shape : shapes) {
        auto d = desc_of(Dimension::Tex2d, shape.w * block, shape.h * block, shape.depth, shape.mips, eb, sw);
        d.block = block;
        verify(d, 0, Pitch::Upload);
      }
    }
    for (const auto sw : {Swizzle::k64kbS, Swizzle::k64kbD, Swizzle::k4kbS, Swizzle::k4kbD})
      verify(desc_of(Dimension::Tex2d, 197, 131, 1, 4, eb, sw), 512, Pitch::Upload);
    for (const auto sw : {Swizzle::kLinear, Swizzle::k4kbS, Swizzle::k64kbS})
      verify(desc_of(Dimension::Tex3d, 35, 19, 19, 4, eb, sw), 0, Pitch::Upload);
  }
  for (u32 eb : {1u, 4u, 16u})
    for (const auto sw : {Swizzle::kLinear, Swizzle::k256bS, Swizzle::k4kbS, Swizzle::k64kbS})
      verify(desc_of(Dimension::Tex1d, 137, 1, 3, 3, eb, sw), 0, Pitch::Upload);
}

TEST(texture_swizzle_rejects_inconsistent_block_geometry_before_copy) {
  const auto made = tex::Layout::make(desc_of(tex::Dimension::Tex2d, 32, 32, 1, 1, 4, tex::Swizzle::k4kbS));
  REQUIRE(made.has_value());
  std::vector<u8> tiled(static_cast<usize>(made->size), 0x55);
  std::vector<u8> linear(32 * 32 * 4, 0xAA);
  for (u32 field = 0; field < 3; ++field) {
    auto layout = *made;
    if (field == 0) layout.alignment /= 2;
    if (field == 1) layout.block[1] *= 2;
    if (field == 2) layout.desc.element_bytes /= 2;
    const auto r = layout.detile(tiled, 0, 0, linear, 128, 0);
    CHECK(!r && r.error().site == tex::kSiteInternal);
    const auto w = layout.tile(tiled, 0, 0, linear, 128, 0);
    CHECK(!w && w.error().site == tex::kSiteInternal);
    CHECK(std::all_of(tiled.begin(), tiled.end(), [](u8 b) { return b == 0x55; }));
    CHECK(std::all_of(linear.begin(), linear.end(), [](u8 b) { return b == 0xAA; }));
  }
}

TEST(texture_volume_depth_pitch_must_cover_the_last_active_row) {
  using tex::Swizzle;
  const auto site_of = [](const Result<void>& r) { return r.has_value() ? u16{99} : r.error().site; };
  const u8 pixels[12] = {1, 2, 0xcc, 0xcc, 3, 4, 5, 6, 0xcc, 0xcc, 7, 8};
  for (const Swizzle swizzle : {Swizzle::kLinear, Swizzle::k4kbS}) {
    const auto made = tex::Layout::make(desc_of(tex::Dimension::Tex3d, 2, 2, 2, 2, 1, swizzle));
    REQUIRE(made.has_value());
    const tex::Layout& layout = *made;
    std::vector<u8> tiled(static_cast<usize>(layout.size), 0xaa);
    u8 back[12];
    std::memset(back, 0xcc, sizeof back);
    for (const usize pitch : {usize{0}, usize{5}}) {
      CHECK(site_of(layout.tile(tiled, 0, 0, pixels, 4, pitch)) == 2);
      CHECK(std::all_of(tiled.begin(), tiled.end(), [](u8 b) { return b == 0xaa; }));
      CHECK(site_of(layout.detile(tiled, 0, 0, back, 4, pitch)) == 2);
      CHECK(std::all_of(std::begin(back), std::end(back), [](u8 b) { return b == 0xcc; }));
    }
    // The next slice may start right after the last active pixel.
    CHECK(layout.tile(tiled, 0, 0, pixels, 4, 6).has_value());
    CHECK(layout.detile(tiled, 0, 0, back, 4, 6).has_value());
    CHECK(std::memcmp(back, pixels, 12) == 0);
    // Mip 1 has one slice and needs no depth pitch.
    const u8 one[1] = {42};
    CHECK(layout.tile(tiled, 1, 0, one, 1, 0).has_value());
    u8 mip[1] = {0};
    CHECK(layout.detile(tiled, 1, 0, mip, 1, 0).has_value());
    CHECK(mip[0] == 42);
  }
}

namespace larp::tex::detail {
struct DetileBandsStats {
  u64 banded_calls = 0;
  u64 helper_tasks = 0;
  u64 inline_calls = 0;
  usize max_active_helpers = 0;
};
bool detile_bands_enabled() noexcept;
void reset_detile_bands_for_tests() noexcept;
DetileBandsStats detile_bands_stats() noexcept;
u32 claim_detile_helpers_for_tests(usize want) noexcept;
void release_detile_helpers_for_tests(u32 mask) noexcept;
usize active_detile_helpers_for_tests() noexcept;
Result<void> detile_with_bands(const Layout& layout, std::span<const u8> tiled, u32 mip, u32 slice,
                               std::span<u8> linear, usize row_pitch, usize depth_pitch, usize max_bands);
}  // namespace larp::tex::detail

namespace {

void set_detile_bands_env(const char* val) {
#if defined(_WIN32)
  _putenv_s("LARP_NEO_DETILE_BANDS", val != nullptr ? val : "");
#else
  if (val != nullptr && *val != '\0') {
    setenv("LARP_NEO_DETILE_BANDS", val, 1);
  } else {
    unsetenv("LARP_NEO_DETILE_BANDS");
  }
#endif
  tex::detail::reset_detile_bands_for_tests();
}

struct DetileBandsEnvGuard {
  std::string saved;
  bool had = false;

  DetileBandsEnvGuard() {
    if (const char* raw = std::getenv("LARP_NEO_DETILE_BANDS")) {
      saved = raw;
      had = true;
    }
  }
  ~DetileBandsEnvGuard() { set_detile_bands_env(had ? saved.c_str() : nullptr); }
};

void fill_prng_bytes(std::span<u8> out, u64 seed) noexcept {
  u64 s = seed;
  usize i = 0;
  for (; i + 8 <= out.size(); i += 8) {
    const u64 w = mix64(s += 0x9e3779b97f4a7c15ULL);
    std::memcpy(out.data() + i, &w, 8);
  }
  if (i < out.size()) {
    const u64 w = mix64(s += 0x9e3779b97f4a7c15ULL);
    std::memcpy(out.data() + i, &w, out.size() - i);
  }
}

double percentile_sorted(const std::vector<double>& sorted, double p) noexcept {
  if (sorted.empty()) return 0.0;
  const double idx = p * static_cast<double>(sorted.size() - 1);
  const usize lo = static_cast<usize>(idx);
  const usize hi = std::min(lo + 1, sorted.size() - 1);
  const double frac = idx - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

}  // namespace

TEST(texture_detile_bands_switch_adherence) {
  const DetileBandsEnvGuard guard;

  tex::Desc bc7_1m = desc_of(tex::Dimension::Tex2d, 1024, 1024, 1, 1, 16, tex::Swizzle::k64kbS);
  bc7_1m.block = 4;
  const auto made_1m = tex::Layout::make(bc7_1m);
  REQUIRE(made_1m.has_value());
  REQUIRE(made_1m->size == (u64{1} << 20));

  std::vector<u8> tiled(static_cast<usize>(made_1m->size));
  fill_prng_bytes(tiled, 0x51a7c0deULL);
  std::vector<u8> out_off(tiled.size(), 0);
  std::vector<u8> out_on(tiled.size(), 0);

  // Default (unset): off, zero helper dispatches.
  set_detile_bands_env(nullptr);
  CHECK(!tex::detail::detile_bands_enabled());
  REQUIRE(made_1m->detile(tiled, 0, 0, out_off, 256 * 16, 0).has_value());
  const auto st_unset = tex::detail::detile_bands_stats();
  CHECK(st_unset.banded_calls == 0);
  CHECK(st_unset.helper_tasks == 0);
  CHECK(st_unset.inline_calls == 1);

  set_detile_bands_env("0");
  CHECK(!tex::detail::detile_bands_enabled());
  set_detile_bands_env(" off ");
  CHECK(!tex::detail::detile_bands_enabled());

  // Whitespace-trimmed "1" and case-insensitive "on" enable row-band detile.
  set_detile_bands_env(" 1 ");
  CHECK(tex::detail::detile_bands_enabled());
  REQUIRE(made_1m->detile(tiled, 0, 0, out_on, 256 * 16, 0).has_value());
  const auto st_on = tex::detail::detile_bands_stats();
  CHECK(st_on.banded_calls == 1);
  CHECK(st_on.helper_tasks >= 1);
  CHECK(st_on.inline_calls == 0);
  CHECK(blake3_256(out_off) == blake3_256(out_on));

  set_detile_bands_env("\tON\r\n");
  CHECK(tex::detail::detile_bands_enabled());

  // Below the 1 MiB surface floor (512 KiB BC7), detile stays inline even when =1.
  tex::Desc bc7_512k = desc_of(tex::Dimension::Tex2d, 1024, 512, 1, 1, 16, tex::Swizzle::k64kbS);
  bc7_512k.block = 4;
  const auto made_small = tex::Layout::make(bc7_512k);
  REQUIRE(made_small.has_value());
  std::vector<u8> small_tiled(static_cast<usize>(made_small->size), 0x3c);
  std::vector<u8> small_out(small_tiled.size(), 0);
  tex::detail::reset_detile_bands_for_tests();
  set_detile_bands_env("1");
  REQUIRE(made_small->detile(small_tiled, 0, 0, small_out, 256 * 16, 0).has_value());
  const auto st_small = tex::detail::detile_bands_stats();
  CHECK(st_small.banded_calls == 0);
  CHECK(st_small.helper_tasks == 0);
}

TEST(texture_detile_bands_blake3_parity_all_bpp_and_unaligned) {
  const DetileBandsEnvGuard guard;
  using tex::Dimension;
  using tex::Swizzle;

  struct CaseSpec {
    Dimension dim;
    u32 w;
    u32 h;
    u32 d;
    u32 elem_bytes;
    u32 block;
    Swizzle swizzle;
  };

  // Covers all 5 element sizes (8, 16, 32, 64, 128 bpp), block=1 and block=4,
  // 4 KiB and 64 KiB Standard/Display swizzles (all 4 StripKinds), odd/unaligned
  // extents, and thick 3D multi-slice surfaces >= 1 MiB.
  const CaseSpec cases[] = {
      {Dimension::Tex2d, 1031, 1029, 1, 1, 1, Swizzle::k64kbS},   // 8 bpp Standard, odd
      {Dimension::Tex2d, 1103, 997, 1, 1, 1, Swizzle::k4kbD},     // 8 bpp Display SingleRow, odd
      {Dimension::Tex2d, 1027, 523, 1, 2, 1, Swizzle::k64kbS},    // 16 bpp Standard, odd
      {Dimension::Tex2d, 733, 751, 1, 2, 1, Swizzle::k64kbD},     // 16 bpp Display, odd
      {Dimension::Tex2d, 517, 521, 1, 4, 1, Swizzle::k64kbS},     // 32 bpp Standard, odd
      {Dimension::Tex2d, 531, 509, 1, 4, 1, Swizzle::k64kbD},     // 32 bpp Display, odd
      {Dimension::Tex2d, 515, 263, 1, 8, 1, Swizzle::k64kbS},     // 64 bpp Standard, odd
      {Dimension::Tex2d, 2053, 1037, 1, 8, 4, Swizzle::k64kbS},   // 64 bpp BC1 (block=4), odd texels
      {Dimension::Tex2d, 373, 367, 1, 8, 1, Swizzle::k64kbD},     // 64 bpp Display Rows2x16, odd
      {Dimension::Tex2d, 259, 261, 1, 16, 1, Swizzle::k64kbS},    // 128 bpp Standard, odd
      {Dimension::Tex2d, 1037, 1029, 1, 16, 4, Swizzle::k64kbS},  // 128 bpp BC7 (block=4), odd texels
      {Dimension::Tex2d, 1044, 1036, 1, 16, 4, Swizzle::k64kbD},  // 128 bpp BC7 Display Rows2x32, odd blocks
      {Dimension::Tex3d, 131, 129, 17, 4, 1, Swizzle::k64kbS},    // 32 bpp 3D thick multi-slab, odd X/Y/Z
  };

  set_detile_bands_env("1");
  u64 seed = 0x123456789abcdef0ULL;
  for (const CaseSpec& c : cases) {
    tex::Desc d = desc_of(c.dim, c.w, c.h, c.d, 1, c.elem_bytes, c.swizzle);
    d.block = c.block;
    const auto made = tex::Layout::make(d);
    REQUIRE(made.has_value());
    const tex::Layout& l = *made;
    const tex::Mip& m = l.mips[0];

    // Add unaligned row_pitch padding, slice padding, and trailing sentinel bytes
    // so BLAKE3 proves both exact texel bytes and zero out-of-band / padding writes.
    const usize row_pitch = usize{m.width} * c.elem_bytes + 19;
    const usize depth_pitch = row_pitch * usize{m.height} + 29;
    const usize total_buf = depth_pitch * usize{m.depth} + 64;

    std::vector<u8> tiled(static_cast<usize>(l.size));
    fill_prng_bytes(tiled, seed += 0x9e3779b97f4a7c15ULL);

    std::vector<u8> ref_linear(total_buf, 0xa5);
    REQUIRE(tex::detail::detile_with_bands(l, tiled, 0, 0, ref_linear, row_pitch, depth_pitch, 1).has_value());
    const auto ref_hash = blake3_256(ref_linear);

    for (const usize bands : {usize{2}, usize{3}, usize{4}}) {
      std::vector<u8> cand_linear(total_buf, 0xa5);
      REQUIRE(tex::detail::detile_with_bands(l, tiled, 0, 0, cand_linear, row_pitch, depth_pitch, bands).has_value());
      CHECK(blake3_256(cand_linear) == ref_hash);
    }

    // Also exercise Layout::detile directly under LARP_NEO_DETILE_BANDS=1.
    std::vector<u8> env_linear(total_buf, 0xa5);
    REQUIRE(l.detile(tiled, 0, 0, env_linear, row_pitch, depth_pitch).has_value());
    CHECK(blake3_256(env_linear) == ref_hash);
  }
}

TEST(texture_detile_bands_concurrency_and_helper_cap) {
  const DetileBandsEnvGuard guard;
  set_detile_bands_env("1");

  tex::Desc bc7_4m = desc_of(tex::Dimension::Tex2d, 2048, 2048, 1, 1, 16, tex::Swizzle::k64kbS);
  bc7_4m.block = 4;
  const auto made = tex::Layout::make(bc7_4m);
  REQUIRE(made.has_value());
  const tex::Layout& l = *made;
  const usize pitch = usize{l.mips[0].width} * 16;

  std::vector<u8> tiled(static_cast<usize>(l.size));
  fill_prng_bytes(tiled, 0xc0ffee42ULL);

  std::vector<u8> ref_out(static_cast<usize>(l.size), 0);
  REQUIRE(tex::detail::detile_with_bands(l, tiled, 0, 0, ref_out, pitch, 0, 1).has_value());
  const auto ref_hash = blake3_256(ref_out);

  // 1. Deterministic 3-helper budget test: claiming 8 yields at most 3 helpers,
  // and a contended detile falls back inline cleanly without blocking.
  const u32 held = tex::detail::claim_detile_helpers_for_tests(8);
  CHECK(std::popcount(held) == 3);
  CHECK(tex::detail::active_detile_helpers_for_tests() == 3);
  CHECK(tex::detail::claim_detile_helpers_for_tests(2) == 0);

  tex::detail::reset_detile_bands_for_tests();
  set_detile_bands_env("1");
  std::vector<u8> fallback_out(static_cast<usize>(l.size), 0);
  REQUIRE(l.detile(tiled, 0, 0, fallback_out, pitch, 0).has_value());
  CHECK(blake3_256(fallback_out) == ref_hash);
  const auto st_fb = tex::detail::detile_bands_stats();
  CHECK(st_fb.banded_calls == 0);
  CHECK(st_fb.inline_calls == 1);

  tex::detail::release_detile_helpers_for_tests(held);
  CHECK(tex::detail::active_detile_helpers_for_tests() == 0);

  // 2. Multi-threaded contention: 6 caller threads detiling 4 MiB BC7 surfaces
  // simultaneously never exceed the 3-helper cap and all match BLAKE3 100%.
  tex::detail::reset_detile_bands_for_tests();
  set_detile_bands_env("1");
  constexpr usize kCallers = 6;
  std::atomic<u32> ready{0};
  std::atomic<u32> go{0};
  std::atomic<u32> bad{0};
  std::vector<std::thread> callers;
  callers.reserve(kCallers);
  for (usize t = 0; t < kCallers; ++t) {
    callers.emplace_back([&]() {
      std::vector<u8> local_out(static_cast<usize>(l.size), 0);
      ready.fetch_add(1u, std::memory_order_acq_rel);
      while (go.load(std::memory_order_acquire) == 0u) {
        thread::wait_on(go, 0u, 10);
      }
      for (usize iter = 0; iter < 4; ++iter) {
        const auto res = l.detile(tiled, 0, 0, local_out, pitch, 0);
        if (!res.has_value() || blake3_256(local_out) != ref_hash) {
          bad.fetch_add(1u, std::memory_order_relaxed);
        }
      }
    });
  }
  while (ready.load(std::memory_order_acquire) < kCallers) {
    thread::wait_on(ready, ready.load(std::memory_order_relaxed), 1);
  }
  go.store(1u, std::memory_order_release);
  thread::wake_all(go);
  for (std::thread& th : callers) th.join();

  CHECK(bad.load(std::memory_order_relaxed) == 0u);
  const auto st_mt = tex::detail::detile_bands_stats();
  CHECK(st_mt.max_active_helpers <= 3);
  CHECK(st_mt.banded_calls + st_mt.inline_calls == kCallers * 4);
}

TEST(texture_detile_bands_abba_benchmark) {
  const DetileBandsEnvGuard guard;

  struct BenchSurface {
    const char* label;
    u32 texels;
    usize expected_bytes;
  };
  const BenchSurface surfaces[] = {
      {"4MiB-BC7-2048x2048", 2048, usize{4} << 20},
      {"16MiB-BC7-4096x4096", 4096, usize{16} << 20},
  };

  constexpr usize kRounds = 7;  // 7x ABBA = 14 paired A legs + 14 paired B legs
  for (const BenchSurface& s : surfaces) {
    tex::Desc d = desc_of(tex::Dimension::Tex2d, s.texels, s.texels, 1, 1, 16, tex::Swizzle::k64kbS);
    d.block = 4;
    const auto made = tex::Layout::make(d);
    REQUIRE(made.has_value());
    const tex::Layout& l = *made;
    REQUIRE(l.size == s.expected_bytes);
    const usize pitch = usize{l.mips[0].width} * 16;

    std::vector<u8> tiled(s.expected_bytes);
    fill_prng_bytes(tiled, 0x77aa55cc00ULL ^ s.expected_bytes);
    std::vector<u8> out_a(s.expected_bytes, 0);
    std::vector<u8> out_b(s.expected_bytes, 0);

    // Warm up both paths (starts persistent helper threads before timing).
    set_detile_bands_env("0");
    REQUIRE(l.detile(tiled, 0, 0, out_a, pitch, 0).has_value());
    set_detile_bands_env("1");
    REQUIRE(l.detile(tiled, 0, 0, out_b, pitch, 0).has_value());
    CHECK(blake3_256(out_a) == blake3_256(out_b));

    std::vector<double> samples_a;
    std::vector<double> samples_b;
    samples_a.reserve(kRounds * 2);
    samples_b.reserve(kRounds * 2);

    const auto measure_leg = [&](usize bands, std::span<u8> out) -> double {
      const u64 t0 = thread::now_ns();
      const auto r = tex::detail::detile_with_bands(l, tiled, 0, 0, out, pitch, 0, bands);
      const u64 t1 = thread::now_ns();
      CHECK(r.has_value());
      return static_cast<double>(t1 - t0) / 1000.0;
    };

    tex::detail::reset_detile_bands_for_tests();
    for (usize round = 0; round < kRounds; ++round) {
      samples_a.push_back(measure_leg(1, out_a));
      samples_b.push_back(measure_leg(4, out_b));
      samples_b.push_back(measure_leg(4, out_b));
      samples_a.push_back(measure_leg(1, out_a));
    }
    CHECK(blake3_256(out_a) == blake3_256(out_b));
    const auto st = tex::detail::detile_bands_stats();
    CHECK(st.banded_calls == kRounds * 2);
    CHECK(st.helper_tasks > 0);

    std::sort(samples_a.begin(), samples_a.end());
    std::sort(samples_b.begin(), samples_b.end());
    const double med_a = percentile_sorted(samples_a, 0.50);
    const double iqr_a = percentile_sorted(samples_a, 0.75) - percentile_sorted(samples_a, 0.25);
    const double med_b = percentile_sorted(samples_b, 0.50);
    const double iqr_b = percentile_sorted(samples_b, 0.75) - percentile_sorted(samples_b, 0.25);
    const double gib = static_cast<double>(s.expected_bytes) / static_cast<double>(usize{1} << 30);
    const double gib_s_a = med_a > 0.0 ? (gib / (med_a * 1e-6)) : 0.0;
    const double gib_s_b = med_b > 0.0 ? (gib / (med_b * 1e-6)) : 0.0;
    const double speedup = med_b > 0.0 ? (med_a / med_b) : 0.0;

    std::printf(
        "  [detile-bands 7x ABBA] %s: A(1-band)=%.1f us (IQR %.1f, %.2f GiB/s) vs "
        "B(4-bands)=%.1f us (IQR %.1f, %.2f GiB/s) -> %.2fx\n",
        s.label, med_a, iqr_a, gib_s_a, med_b, iqr_b, gib_s_b, speedup);
  }
}
