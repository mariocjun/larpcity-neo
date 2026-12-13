// xg (the texture computer against formats/texture.h), apu (the command and
// result queue around a decoder given by the test) and the layer's settings
// (the file and the environment into a settings block).
#include <windows.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "check.h"
#include "larp/formats/texture.h"
#include "larp/game/settings.h"
#include "larp/hle/modules/apu.h"
#include "larp/hle/modules/xg.h"
#include "larp/hle/registry.h"
#include "larp/hle/settings.h"

using namespace larp;
namespace xg = larp::hle::xg;
namespace apu = larp::hle::apu;
namespace settings = larp::hle::settings;

namespace {

constexpr u32 kRgba8 = 28;  // 4 bytes a texel
constexpr u32 kBc1 = 71;    // 8 bytes a 4x4 block

xg::ResourceDesc desc_2d(u64 width, u32 height, u16 array, u16 mips, u32 format, u32 layout, u32 flags = 0) {
  xg::ResourceDesc d{};
  d.dimension = xg::kTexture2d;
  d.width = width;
  d.height = height;
  d.depth_or_array = array;
  d.mips = mips;
  d.format = format;
  d.samples = 1;
  d.layout = layout;
  d.flags = flags;
  return d;
}

tex::Texture texture_2d(u32 width, u32 height, u32 array, u32 mips, u32 format, tex::Swizzle swizzle) {
  return *tex::Texture::make(tex::TextureDesc{tex::Dimension::Tex2d, width, height, array, mips, format, 1, swizzle});
}

struct Held {
  xg::Computer* c = nullptr;
  ~Held() {
    if (c != nullptr) xg::method<xg::AddRefFn>(c, 1)(c);
  }
};

}  // namespace

TEST(xg_registered_and_suggests) {
  CHECK(hle::lookup("xg_xs.dll", "XGCreateTextureComputer").has_value());
  CHECK(hle::lookup("XG_XS.dll", "XGSuggestSwizzleMode").has_value());
  u32 layout = 0;
  xg::ResourceDesc d = desc_2d(256, 256, 1, 0, kRgba8, 0);
  CHECK(xg::XGSuggestSwizzleMode(&d, 0, &layout) == 0 && layout == (0x100 | tex::Swizzle::k4kbS.value));
  d.flags = xg::kAllowRenderTarget;
  CHECK(xg::XGSuggestSwizzleMode(&d, 0, &layout) == 0 && layout == (0x100 | tex::Swizzle::k64kbRX.value));
  d.flags = xg::kAllowDepthStencil | xg::kAllowRenderTarget;
  CHECK(xg::XGSuggestSwizzleMode(&d, 0, &layout) == 0 && layout == (0x100 | tex::Swizzle::k64kbZX.value));
  d.dimension = xg::kTexture1d;
  CHECK(xg::XGSuggestSwizzleMode(&d, 0, &layout) == 0 && layout == 0x100);
  CHECK(xg::XGSuggestSwizzleMode(nullptr, 0, &layout) != 0);
  CHECK(xg::XGSuggestSwizzleMode(&d, 0, nullptr) != 0);
  // No layout: a dimension that is none, a layout word that is no mode.
  xg::Computer* c = nullptr;
  xg::ResourceDesc bad = desc_2d(64, 64, 1, 1, kRgba8, 0);
  bad.dimension = 1;
  CHECK(xg::XGCreateTextureComputer(&bad, &c) != 0);
  bad = desc_2d(64, 64, 1, 1, kRgba8, 0x205);
  CHECK(xg::XGCreateTextureComputer(&bad, &c) != 0);
  CHECK(xg::XGCreateTextureComputer(nullptr, &c) != 0);
}

TEST(xg_layout_matches_formats) {
  struct Case {
    u32 width, height, array, mips, format;
    tex::Swizzle swizzle;
  };
  const Case cases[] = {
      {256, 256, 1, 0, kRgba8, tex::Swizzle::k4kbS},  {512, 256, 3, 0, kBc1, tex::Swizzle::k64kbS},
      {128, 4, 1, 1, kRgba8, tex::Swizzle::k4kbS},    {1024, 1024, 1, 0, kBc1, tex::Swizzle::k64kbD},
      {100, 60, 2, 4, kRgba8, tex::Swizzle::kLinear},
  };
  for (const Case& k : cases) {
    const tex::Texture want = texture_2d(k.width, k.height, k.array, k.mips, k.format, k.swizzle);
    const u32 layout_word = k.swizzle == tex::Swizzle::kLinear ? xg::kRowMajor : 0x100 | k.swizzle.value;
    const xg::ResourceDesc d =
        desc_2d(k.width, k.height, static_cast<u16>(k.array), static_cast<u16>(k.mips), k.format, layout_word);
    Held held;
    REQUIRE(xg::XGCreateTextureComputer(&d, &held.c) == 0);
    std::vector<xg::LayoutOut> out(1);
    REQUIRE(xg::method<xg::LayoutFn>(held.c, 2)(held.c, out.data()) == 0);
    const xg::LayoutOut& o = out[0];
    const tex::Layout& l = want.planes[0].layout;
    CHECK(o.size == want.size && o.alignment == want.alignment);
    CHECK(o.planes == want.planes.size() && o.mips == l.mips.size() && o.dimension == xg::kTexture2d);
    const xg::PlaneOut& p = o.plane[0];
    CHECK(p.usage == 1 && p.size == l.size && p.slice_size == l.slice_size && p.offset == 0);
    CHECK(p.element_bytes == l.desc.element_bytes);
    CHECK(p.standard_mips == l.first_tail_mip && p.standard_mips + p.tail_mips == o.mips);
    for (usize i = 0; i < l.mips.size(); ++i) {
      const tex::Mip& m = l.mips[i];
      const xg::MipOut& mo = p.mips[i];
      CHECK(mo.elements[0] == m.width && mo.elements[1] == m.height);
      CHECK(mo.padded[0] == m.pitch && mo.padded[1] == m.rows && mo.padded[2] == k.array);
      CHECK(mo.pitch_bytes == m.pitch * l.desc.element_bytes && mo.pitch_texels == m.pitch * l.desc.block);
      CHECK(mo.texels[0] == (k.width >> i > 1 ? k.width >> i : 1));
      CHECK(mo.in_tail == (m.tail ? 1u : 0u));
      if (m.tail) {
        CHECK(mo.offset == m.tail->offset && mo.alignment == 256 && mo.swizzle == tex::Swizzle::k256bS.value + (k.swizzle.display() ? 1 : 0));
      } else {
        CHECK(mo.offset == m.offset && mo.alignment == l.alignment && mo.swizzle == k.swizzle.value);
        CHECK(mo.slice_size == u64{m.pitch} * m.rows * l.desc.element_bytes && mo.size == mo.slice_size);
      }
    }
    // Slot 0x30: an element's offset is the layout's.
    u32 bit = 7;
    const u32 x = l.mips[0].width - 1, y = l.mips[0].height / 2;
    const u64 at = xg::method<xg::ElementOffsetFn>(held.c, 6)(held.c, 0, 0, x, y, 0, 0, &bit);
    CHECK(bit == 0 && at == *l.offset(0, x, y, 0));
    CHECK(xg::method<xg::ElementOffsetFn>(held.c, 6)(held.c, 0, 0, u64{1} << 40, 0, 0, 0, nullptr) == 0);
    CHECK(xg::method<xg::ElementOffsetFn>(held.c, 6)(held.c, 9, 0, 0, 0, 0, 0, nullptr) == 0);
    // A slot the title does not call.
    CHECK(xg::method<xg::UnusedFn>(held.c, 3)(held.c) == static_cast<i32>(0x80004001u));
  }
}

TEST(xg_copies_match_formats) {
  const u32 width = 96, height = 40, array = 2, mips = 4;
  const tex::Texture want = texture_2d(width, height, array, mips, kRgba8, tex::Swizzle::k4kbS);
  const tex::Layout& l = want.planes[0].layout;
  const xg::ResourceDesc d = desc_2d(width, height, array, mips, kRgba8, 0x100 | tex::Swizzle::k4kbS.value);
  Held held;
  REQUIRE(xg::XGCreateTextureComputer(&d, &held.c) == 0);
  std::vector<u8> ours(want.size, 0xEE), theirs(want.size, 0xEE);
  for (u32 slice = 0; slice < array; ++slice) {
    for (u32 mip = 0; mip < mips; ++mip) {
      const tex::Mip& m = l.mips[mip];
      // Rows with padding between them.
      const u32 row = m.width * 4 + 12;
      std::vector<u8> linear(usize{row} * m.height);
      for (usize i = 0; i < linear.size(); ++i) linear[i] = static_cast<u8>(i * 7 + mip * 31 + slice * 101);
      const u32 subresource = slice * mips + mip;
      REQUIRE(xg::method<xg::CopyIntoFn>(held.c, 8)(held.c, ours.data(), 0, subresource, linear.data(), row, 0) == 0);
      const usize used = usize{row} * (m.height - 1) + usize{m.width} * 4;
      REQUIRE(l.tile(theirs, mip, slice, std::span<const u8>(linear.data(), used), row, 0).has_value());
      std::vector<u8> back(linear.size(), 0);
      REQUIRE(xg::method<xg::CopyFromFn>(held.c, 9)(held.c, back.data(), 0, subresource, 0, ours.data(), row, 0) == 0);
      bool same = true;
      for (u32 y = 0; y < m.height; ++y)
        same = same && std::memcmp(back.data() + usize{y} * row, linear.data() + usize{y} * row, usize{m.width} * 4) == 0;
      CHECK(same);
    }
  }
  CHECK(ours == theirs);
  // Outside the texture: a plane and a mip it does not have, null memory.
  u8 one[16] = {};
  CHECK(xg::method<xg::CopyIntoFn>(held.c, 8)(held.c, ours.data(), 3, 0, one, 4, 0) != 0);
  CHECK(xg::method<xg::CopyIntoFn>(held.c, 8)(held.c, nullptr, 0, 0, one, 4, 0) != 0);
  CHECK(xg::method<xg::CopyFromFn>(held.c, 9)(held.c, nullptr, 0, 0, 0, ours.data(), 4, 0) != 0);
  // Two references: the first release leaves the computer.
  CHECK(xg::method<xg::AddRefFn>(held.c, 0)(held.c) == 2);
  CHECK(xg::method<xg::AddRefFn>(held.c, 1)(held.c) == 1);
}

TEST(xg_tiling_of_64k_modes) {
  const u32 width = 2048, height = 1024, array = 3;
  const tex::Texture want = texture_2d(width, height, array, 0, kBc1, tex::Swizzle::k64kbS);
  const tex::Layout& l = want.planes[0].layout;
  const xg::ResourceDesc d = desc_2d(width, height, array, 0, kBc1, 0x100 | tex::Swizzle::k64kbS.value);
  Held held;
  REQUIRE(xg::XGCreateTextureComputer(&d, &held.c) == 0);
  const u32 standard = l.first_tail_mip;
  REQUIRE(standard > 0 && standard < l.mips.size());
  u32 tiles = 0;
  xg::PackedMips packed{};
  std::array<u32, 3> shape{};
  std::vector<xg::SubresourceTiling> tilings(64);
  u32 count = static_cast<u32>(tilings.size());
  REQUIRE(xg::method<xg::TilingFn>(held.c, 10)(held.c, &tiles, &packed, &shape, &count, 0, tilings.data()) == 0);
  CHECK(tiles == l.size / 65536);
  CHECK(packed.standard == standard && packed.packed == l.mips.size() - standard && packed.start == 0);
  CHECK(packed.tiles == l.mips[standard - 1].offset / 65536);
  CHECK(shape[0] == l.block[0] * 4 && shape[1] == l.block[1] * 4 && shape[2] == l.block[2]);
  // With a tail: two slices at most, all but the first zeroed.
  REQUIRE(count == standard * 2);
  for (u32 mip = 0; mip < standard; ++mip) {
    const tex::Mip& m = l.mips[mip];
    CHECK(tilings[mip].width == m.pitch / l.block[0] && tilings[mip].height == m.rows / l.block[1]);
    CHECK(tilings[mip].depth == 1 && tilings[mip].start == m.offset / 65536);
    CHECK(tilings[standard + mip].width == 0 && tilings[standard + mip].start == 0);
  }
  // From an index on, into less room.
  count = 1;
  REQUIRE(xg::method<xg::TilingFn>(held.c, 10)(held.c, nullptr, nullptr, nullptr, &count, 1, tilings.data()) == 0);
  CHECK(count == 1 && tilings[0].start == l.mips[1].offset / 65536);
  // Not a 64 KiB mode: fails, as on the console.
  const xg::ResourceDesc small = desc_2d(256, 256, 1, 0, kRgba8, 0x100 | tex::Swizzle::k4kbS.value);
  Held other;
  REQUIRE(xg::XGCreateTextureComputer(&small, &other.c) == 0);
  CHECK(xg::method<xg::TilingFn>(other.c, 10)(other.c, &tiles, nullptr, nullptr, nullptr, 0, nullptr) == xg::kFail);
}

// ---- apu

namespace {

constexpr apu::Hresult kInvalidArg = static_cast<apu::Hresult>(0x80070057u);  // E_INVALIDARG

// A decoder of the test's: a packet's first byte is the frames it gives (in
// tens), its second where the samples start counting; -1 for a first byte
// of 0xFF. Sample `i` of channel `c` is `base + i + c / 2`.
struct Fake {
  u32 channels;
  u32 resets = 0;
};
int g_fakes_alive = 0;
void* fake_create(u32 channels) {
  ++g_fakes_alive;
  return new Fake{channels};
}
void fake_destroy(void* d) {
  --g_fakes_alive;
  delete static_cast<Fake*>(d);
}
bool fake_reset(void* d) {
  ++static_cast<Fake*>(d)->resets;
  return true;
}
i32 fake_decode(void* d, const u8* packet, usize len, f32* pcm, usize max_frames) {
  const Fake& f = *static_cast<Fake*>(d);
  if (len < 2 || packet[0] == 0xFF) return -1;
  const usize frames = usize{packet[0]} * 10;
  if (frames > max_frames) return -1;
  for (usize i = 0; i < frames; ++i)
    for (u32 c = 0; c < f.channels; ++c) pcm[i * f.channels + c] = static_cast<f32>(packet[1] + i) + 0.5f * static_cast<f32>(c);
  return static_cast<i32>(frames);
}
constexpr apu::Decoder kFake{&fake_create, &fake_destroy, &fake_reset, &fake_decode};

apu::CommandId id_of(u32 kind, u32 stream, u32 sequence, u32 options = 0) {
  return apu::CommandId{kind, stream, sequence, options, 0x1122334455667788ull};
}

apu::Connection* connect(u32 streams, u32 per_stream, u32 options, apu::ConnectOutput* out) {
  const apu::ConnectInput in{apu::kDecodeOpus, streams, per_stream, 1 << 16, 0, options};
  apu::Connection* c = nullptr;
  return apu::XApuConnect(&in, out, &c) == 0 ? c : nullptr;
}

apu::ApuResult run(apu::Connection* c, const apu::CommandId* command) {
  apu::ApuResult r{};
  u32 total = 0;
  CHECK(apu::XApuEnqueueCommand(c, command, &total) == 0);
  CHECK(apu::XApuDequeueResult(c, &r) == 0);
  return r;
}

}  // namespace

TEST(apu_connect_and_queue) {
  CHECK(hle::lookup("xapu.dll", "XApuConnect").has_value());
  CHECK(hle::lookup("xapu.dll", "XApuGetResultCount").has_value());
  apu::ConnectOutput out{};
  apu::Connection* c = nullptr;
  apu::ConnectInput in{apu::kDecodeOpus, 4, 2, 4096, 0, 0};
  CHECK(apu::XApuConnect(nullptr, &out, &c) != 0);
  in.streams = 0;
  CHECK(apu::XApuConnect(&in, &out, &c) != 0);
  in.streams = 501;
  CHECK(apu::XApuConnect(&in, &out, &c) != 0);
  in.streams = 4;
  in.commands_per_stream = 17;
  CHECK(apu::XApuConnect(&in, &out, &c) != 0);
  in.commands_per_stream = 2;
  // Converted outputs come in one of five sizes; decoding alone has none.
  // A kind that is none of the three is not implemented.
  in.process = apu::kDecodeConvertOpus;
  CHECK(apu::XApuConnect(&in, &out, &c) == kInvalidArg);
  in.process = apu::kConvertPcm;
  in.frames_per_output = 300;
  CHECK(apu::XApuConnect(&in, &out, &c) == kInvalidArg);
  in.process = 4;
  CHECK(apu::XApuConnect(&in, &out, &c) == apu::kNotImpl);
  in.process = 0;
  in.frames_per_output = 0;
  CHECK(apu::XApuConnect(&in, &out, &c) == apu::kNotImpl);
  in.process = apu::kDecodeOpus;
  in.frames_per_output = 480;
  CHECK(apu::XApuConnect(&in, &out, &c) == kInvalidArg);
  for (const u32 size : {256u, 480u, 512u, 960u, 1024u}) {
    in.process = apu::kConvertPcm;
    in.frames_per_output = size;
    REQUIRE(apu::XApuConnect(&in, &out, &c) == 0);
    CHECK(apu::XApuDisconnect(c) == 0);
  }

  apu::set_decoder(kFake);
  c = connect(4, 2, apu::kResultEvent, &out);
  REQUIRE(c != nullptr);
  REQUIRE(out.memory != nullptr && out.result_event != nullptr);
  CHECK(reinterpret_cast<uptr>(out.memory) % 16 == 0 && static_cast<const u8*>(out.memory)[4095] == 0);
  apu::ApuResult r{};
  CHECK(apu::XApuDequeueResult(c, &r) == apu::kPendingResults);
  u32 total = 99;
  CHECK(apu::XApuGetResultCount(c, &total) == 0 && total == 0);
  // The order of results is the order of commands; a stream holds two.
  apu::CommandId a = id_of(apu::kNotify, 1, 10, apu::kSignal), b = id_of(apu::kNotify, 3, 11), over = id_of(apu::kNotify, 1, 12);
  CHECK(apu::XApuEnqueueCommand(c, &a, &total) == 0 && total == 1);
  CHECK(WaitForSingleObject(out.result_event, 0) == WAIT_OBJECT_0);
  CHECK(apu::XApuEnqueueCommand(c, &b, &total) == 0 && total == 2);
  CHECK(WaitForSingleObject(out.result_event, 0) == WAIT_TIMEOUT);
  CHECK(apu::XApuEnqueueCommand(c, &over, nullptr) == 0);
  CHECK(apu::XApuEnqueueCommand(c, &over, nullptr) == apu::kQueueFull);
  apu::CommandId wild = id_of(apu::kNotify, 4, 0), odd = id_of(77, 0, 0);
  CHECK(apu::XApuEnqueueCommand(c, &wild, nullptr) == apu::kInvalidStream);
  CHECK(apu::XApuEnqueueCommand(c, &odd, nullptr) == apu::kInvalidCommand);
  CHECK(apu::XApuGetResultCount(c, &total) == 3 && total == 0);
  REQUIRE(apu::XApuDequeueResult(c, &r) == 0);
  CHECK(r.id.sequence == 10 && r.id.stream == 1 && r.id.context == 0x1122334455667788ull && r.error == 0 && r.pitch == 1.0f);
  REQUIRE(apu::XApuDequeueResult(c, &r) == 0);
  CHECK(r.id.sequence == 11 && r.id.stream == 3);
  CHECK(apu::XApuEnqueueCommand(c, &over, nullptr) == 0);
  CHECK(apu::XApuGetResultCount(c, &total) == 2 && total == 2);
  CHECK(apu::XApuDisconnect(c) == 0);
  CHECK(apu::XApuDisconnect(nullptr) != 0);
  apu::set_decoder({});
}

TEST(apu_streams_decode) {
  apu::set_decoder(kFake);
  apu::ConnectOutput out{};
  apu::Connection* c = connect(2, 4, apu::kDeinterleavedOutput, &out);
  REQUIRE(c != nullptr);
  u8* const memory = static_cast<u8*>(out.memory);
  u8* const packet = memory;
  u8* const output = memory + 256 + 1;  // not aligned for floats
  // A packet for a stream not active.
  apu::Process p{};
  p.id = id_of(apu::kProcess, 0, 1);
  p.first_frame = 0;
  p.frame_count = 1000;
  p.input = packet;
  p.input_length = 2;
  p.output = output;
  p.output_length = 4096;
  packet[0] = 3;
  packet[1] = 100;
  CHECK(run(c, &p.id).error == apu::kInvalidStream);
  // Activation: 1 or 2 channels, once.
  apu::Activate act{};
  act.id = id_of(apu::kActivate, 0, 2);
  act.channels = 3;
  CHECK(run(c, &act.id).error != 0);
  act.channels = 2;
  CHECK(run(c, &act.id).error == 0);
  CHECK(run(c, &act.id).error == apu::kAlreadyActive);
  act.id.stream = 1;
  act.channels = 1;
  CHECK(run(c, &act.id).error == 0);
  CHECK(g_fakes_alive == 2);
  // Stereo, deinterleaved: 30 frames decoded, 20 kept from the 5th on.
  p.first_frame = 5;
  p.frame_count = 20;
  apu::ApuResult r = run(c, &p.id);
  CHECK(r.error == 0 && r.frames == 20 && r.output_length == 20 * 2 * 4);
  CHECK(r.output == output && r.input == packet && r.input_length == 2);
  f32 left[20], right[20];
  std::memcpy(left, output, sizeof left);
  std::memcpy(right, output + sizeof left, sizeof right);
  CHECK(left[0] == 105.0f && right[0] == 105.5f && left[19] == 124.0f && right[19] == 124.5f);
  // The output's room bounds the frames.
  p.first_frame = 0;
  p.frame_count = 1000;
  p.output_length = 8 * 7 + 3;
  r = run(c, &p.id);
  CHECK(r.error == 0 && r.frames == 7 && r.output_length == 56);
  // Mono: interleaved is the only order.
  p.id.stream = 1;
  p.output_length = 4096;
  r = run(c, &p.id);
  CHECK(r.error == 0 && r.frames == 30);
  std::memcpy(left, output, sizeof left);
  CHECK(left[0] == 100.0f && left[19] == 119.0f);
  // A packet that does not decode, one with nothing, and null buffers.
  packet[0] = 0xFF;
  CHECK(run(c, &p.id).error == apu::kBadPacket);
  packet[0] = 3;
  p.first_frame = 500;
  r = run(c, &p.id);
  CHECK(r.error == 0 && r.frames == 0 && r.output_length == 0);
  p.input = nullptr;
  CHECK(run(c, &p.id).error != 0);
  p.input = packet;
  // Reset keeps the stream, deactivation ends it.
  apu::CommandId reset = id_of(apu::kReset, 1, 9), off = id_of(apu::kDeactivate, 1, 10);
  CHECK(run(c, &reset).error == 0);
  CHECK(run(c, &off).error == 0);
  CHECK(g_fakes_alive == 1);
  CHECK(run(c, &p.id).error == apu::kInvalidStream);
  CHECK(apu::XApuDisconnect(c) == 0);
  CHECK(g_fakes_alive == 0);
  apu::set_decoder({});
}

TEST(apu_without_a_decoder) {
  apu::set_decoder({});
  CHECK(!apu::has_decoder());
  apu::ConnectOutput out{};
  apu::Connection* c = connect(1, 4, 0, &out);
  REQUIRE(c != nullptr);
  u8* const memory = static_cast<u8*>(out.memory);
  apu::Activate act{};
  act.id = id_of(apu::kActivate, 0, 1);
  act.channels = 2;
  CHECK(run(c, &act.id).error == 0);
  apu::Process p{};
  p.id = id_of(apu::kProcess, 0, 2);
  p.frame_count = 960;
  p.input = memory;
  p.input_length = 8;
  p.output = memory + 1024;
  p.output_length = 8192;
  const apu::ApuResult r = run(c, &p.id);
  CHECK(r.error == apu::kNotImpl && r.frames == 0 && r.output_length == 0);
  CHECK(apu::XApuDisconnect(c) == 0);
}

TEST(apu_converter_nonfinite_ramp_preserves_the_next_packet) {
  using apu::detail::Converter;
  constexpr f32 inf = std::numeric_limits<f32>::infinity();
  for (const f32 bad : {std::numeric_limits<f32>::quiet_NaN(), inf, -inf}) {
    for (const f32 target : {0.5f, 2.0f}) {
      // A single interpolation exposes a bad next pitch before advancing by it.
      Converter actual(1, 1.0f), expected(1, 1.0f);
      actual.input = expected.input = {0.125f, -0.25f};
      const usize used = actual.run(target, bad);
      CHECK(used == expected.run(target, 0.0f));
      REQUIRE(actual.pitch == target);
      CHECK(actual.output == expected.output);
      actual.input.insert(actual.input.end(), {0.375f, -0.5f, 0.625f, -0.75f});
      expected.input.insert(expected.input.end(), {0.375f, -0.5f, 0.625f, -0.75f});
      CHECK(actual.run(1.0f, 0.125f) == expected.run(1.0f, 0.125f));
      CHECK(actual.output == expected.output);
      CHECK(actual.pitch == expected.pitch && actual.pos == expected.pos);
      CHECK(actual.input_frames() == expected.input_frames());
    }
  }
}

// apu.rs `the_converter_follows_its_pitch` and
// `converter_compacts_input_lazily_and_reuses_capacity`.
TEST(apu_converter_follows_its_pitch) {
  using apu::detail::Converter;
  {
    // Pitch 1: the input as it is (behind by the one frame it needs).
    Converter c(1, 1.0f);
    for (int i = 0; i < 100; ++i) c.input.push_back(static_cast<f32>(i));
    CHECK(c.run(1.0f, 0.0f) == 99);
    REQUIRE(c.output.size() == 99);
    bool same = true;
    for (usize i = 0; i < 99; ++i) same = same && c.output[i] == static_cast<f32>(i);
    CHECK(same);
  }
  {
    // Pitch 2: every other frame; half as many.
    Converter c(2, 2.0f);
    for (int i = 0; i < 200; ++i) {
      c.input.push_back(static_cast<f32>(i));
      c.input.push_back(-static_cast<f32>(i));
    }
    c.run(2.0f, 0.0f);
    CHECK(c.output.size() / 2 == 100);
    CHECK(c.output[2] == 2.0f && c.output[3] == -2.0f);
  }
  {
    // Pitch 0.5: between frames, twice as many.
    Converter c(1, 0.5f);
    c.input = {0.0f, 1.0f, 2.0f};
    c.run(0.5f, 0.0f);
    REQUIRE(c.output.size() == 4);
    CHECK(c.output[0] == 0.0f && c.output[1] == 0.5f && c.output[2] == 1.0f && c.output[3] == 1.5f);
  }
  {
    // A ramp moves the pitch by its rate per output frame, up to the target.
    Converter c(1, 1.0f);
    c.input.assign(50, 0.0f);
    c.run(1.5f, 0.01f);
    CHECK(std::abs(c.pitch - 1.4f) < 0.02f || c.pitch == 1.5f);
    c.input.insert(c.input.end(), 500, 0.0f);
    c.run(1.5f, 0.01f);
    CHECK(c.pitch == 1.5f);
    // Pitches outside 1/8 to 8 are taken to the nearest; one that is no
    // number is 1.
    CHECK(Converter(1, 20.0f).pitch == 8.0f);
    CHECK(Converter(1, 0.0f).pitch == 0.125f);
    CHECK(Converter(1, std::numeric_limits<f32>::quiet_NaN()).pitch == 1.0f);
  }
  {
    Converter conv(2, 1.0f);
    for (int f = 0; f < 8; ++f) {
      conv.input.push_back(static_cast<f32>(f));
      conv.input.push_back(-static_cast<f32>(f));
    }
    // Half or more used up: the rest moves to the front.
    CHECK(conv.run(1.0f, 0.0f) == 7);
    CHECK(conv.input_head == 0);
    CHECK(conv.input_frames() == 1);
    CHECK(conv.input == std::vector<f32>({7.0f, -7.0f}));
    for (int f = 8; f < 20; ++f) {
      conv.input.push_back(static_cast<f32>(f));
      conv.input.push_back(-static_cast<f32>(f));
    }
    // Less than half used up: stays where it is.
    conv.input_head = 4;
    conv.compact_input();
    CHECK(conv.input_head == 4);
    CHECK(conv.input_frames() == 11);
    conv.reset();
    CHECK(conv.input_head == 0 && conv.input_frames() == 0 && conv.output.empty());
  }
}

namespace {

apu::Connection* connect_kind(u32 process, u32 chunk, u32 options, apu::ConnectOutput* out) {
  const apu::ConnectInput in{process, 2, 4, 0x40000, chunk, options};
  apu::Connection* c = nullptr;
  return apu::XApuConnect(&in, out, &c) == 0 ? c : nullptr;
}

apu::Activate activate_of(u32 stream, u32 channels, f32 pitch) {
  apu::Activate a{};
  a.id = id_of(apu::kActivate, stream, 1);
  a.channels = channels;
  a.start_pitch = pitch;
  return a;
}

}  // namespace

// apu.rs `pcm_converts_in_whole_outputs`: float PCM converted at pitch 1
// comes out in whole outputs of the connection's size, the rest kept;
// `Flush` gives out what there is. No decoder is needed.
TEST(apu_pcm_converts_in_whole_outputs) {
  apu::set_decoder({});
  for (const bool deinterleaved : {false, true}) {
    apu::ConnectOutput out{};
    apu::Connection* c = connect_kind(apu::kConvertPcm, 256, deinterleaved ? apu::kDeinterleavedOutput : 0, &out);
    REQUIRE(c != nullptr);
    u8* const base = static_cast<u8*>(out.memory);
    apu::Activate start = activate_of(0, 2, 1.0f);
    CHECK(run(c, &start.id).error == 0);
    // 200 stereo frames: left counts up, right down.
    const usize frames = 200;
    std::vector<f32> samples;
    for (usize i = 0; i < frames; ++i) {
      samples.push_back(static_cast<f32>(i));
      samples.push_back(-static_cast<f32>(i));
    }
    std::memcpy(base, samples.data(), samples.size() * 4);
    apu::Process command{};
    command.id = id_of(apu::kProcess, 0, 2);
    command.pitch_ramp = 0.0f;
    command.target_pitch = 1.0f;
    command.frame_count = static_cast<u32>(frames);
    command.input_length = static_cast<u32>(samples.size() * 4);
    command.input = base;
    command.output_length = 256 * 2 * 4;
    command.output = base + 0x10000;
    // 199 converted: less than an output, kept.
    const apu::ApuResult first = run(c, &command.id);
    CHECK(first.error == 0 && first.frames == 0 && first.output_length == 0);
    CHECK((first.state & apu::kNeedMoreInput) != 0 && (first.state & apu::kOutputReady) == 0);
    CHECK((first.state_data & 0xffff) == 199);
    CHECK(((first.state_data >> 16) & 0xffff) == 199 && (first.state_data >> 48) == 1);
    // 399 converted: one output of 256 frames, 143 kept.
    const apu::ApuResult second = run(c, &command.id);
    CHECK(second.frames == 256 && (second.state & apu::kOutputReady) != 0);
    CHECK(second.output_length == (deinterleaved ? (256u + 256u) * 4 : 256u * 2 * 4));
    CHECK((second.state_data & 0xffff) == 143);
    CHECK(second.pitch == 1.0f);
    f32 pcm[512];
    std::memcpy(pcm, base + 0x10000, sizeof pcm);
    bool right = true;
    for (const usize i : {usize{0}, usize{1}, usize{199}, usize{200}, usize{255}}) {
      const f32 l = deinterleaved ? pcm[i] : pcm[2 * i];
      const f32 r = deinterleaved ? pcm[256 + i] : pcm[2 * i + 1];
      right = right && l == static_cast<f32>(i % 200) && r == -static_cast<f32>(i % 200);
    }
    CHECK(right);
    // Flush: the 143 kept (and what this command adds) at once.
    command.id.options = apu::kFlush;
    command.input_length = 0;
    const apu::ApuResult flushed = run(c, &command.id);
    CHECK(flushed.frames == 143);
    CHECK(flushed.output_length == (deinterleaved ? (256u + 143u) * 4 : 143u * 2 * 4));
    // A reset takes the converter back to as activated; one of the decoder
    // only leaves it.
    command.id.options = 0;
    command.input_length = static_cast<u32>(samples.size() * 4);
    CHECK((run(c, &command.id).state_data & 0xffff) == 200);
    apu::CommandId decoder_only = id_of(apu::kReset, 0, 5, apu::kResetDecoder), whole = id_of(apu::kReset, 0, 6);
    CHECK(run(c, &decoder_only).error == 0);
    command.input_length = 0;
    CHECK((run(c, &command.id).state_data & 0xffff) == 200);
    CHECK(run(c, &whole).error == 0);
    CHECK((run(c, &command.id).state_data & 0xffff) == 0);
    CHECK(apu::XApuDisconnect(c) == 0);
  }
  // Deinterleaved input: the second channel follows the first.
  apu::ConnectOutput out{};
  apu::Connection* c = connect_kind(apu::kConvertPcm, 256, apu::kDeinterleavedInput, &out);
  REQUIRE(c != nullptr);
  u8* const base = static_cast<u8*>(out.memory);
  apu::Activate start = activate_of(0, 2, 1.0f);
  CHECK(run(c, &start.id).error == 0);
  const f32 planar[6] = {1.0f, 2.0f, 3.0f, -1.0f, -2.0f, -3.0f};
  std::memcpy(base + 1, planar, sizeof planar);  // not aligned for floats
  apu::Process command{};
  command.id = id_of(apu::kProcess, 0, 2, apu::kFlush);
  command.target_pitch = 1.0f;
  command.input_length = sizeof planar;
  command.input = base + 1;
  command.output_length = 256 * 2 * 4;
  command.output = base + 0x10001;
  const apu::ApuResult r = run(c, &command.id);
  CHECK(r.error == 0 && r.frames == 2 && r.output_length == 16);
  f32 got[4];
  std::memcpy(got, base + 0x10001, sizeof got);
  CHECK(got[0] == 1.0f && got[1] == -1.0f && got[2] == 2.0f && got[3] == -2.0f);
  // No output buffer, or a length with no input, is refused in the result.
  command.input = nullptr;
  CHECK(run(c, &command.id).error == kInvalidArg);
  command.input = base + 1;
  command.output = nullptr;
  CHECK(run(c, &command.id).error == kInvalidArg);
  CHECK(apu::XApuDisconnect(c) == 0);
}

// apu.rs `decoded_opus_converts_at_its_pitch` and
// `decode_convert_opus_drains_and_flushes_empty_input_without_plc`, with the
// test's decoder in place of Opus.
TEST(apu_decoded_frames_convert) {
  apu::set_decoder(kFake);
  {
    apu::ConnectOutput out{};
    apu::Connection* c = connect_kind(apu::kDecodeConvertOpus, 480, 0, &out);
    REQUIRE(c != nullptr);
    u8* const base = static_cast<u8*>(out.memory);
    apu::Activate start = activate_of(1, 1, 2.0f);
    CHECK(run(c, &start.id).error == 0);
    base[0] = 96;  // 960 frames
    base[1] = 0;
    apu::Process command{};
    command.id = id_of(apu::kProcess, 1, 2);
    command.target_pitch = 2.0f;
    command.frame_count = 0xFFFFFFFFu;
    command.input_length = 2;
    command.input = base;
    command.output_length = 480 * 4;
    command.output = base + 0x10000;
    // 960 frames at pitch 2: 480 out, one whole output.
    const apu::ApuResult r = run(c, &command.id);
    CHECK(r.error == 0 && r.frames == 480 && r.pitch == 2.0f);
    f32 pcm[480];
    std::memcpy(pcm, base + 0x10000, sizeof pcm);
    CHECK(pcm[0] == 0.0f && pcm[1] == 2.0f && pcm[479] == 958.0f);
    // A packet that does not decode.
    base[0] = 0xFF;
    CHECK(run(c, &command.id).error == apu::kBadPacket);
    CHECK(apu::XApuDisconnect(c) == 0);
  }
  {
    apu::ConnectOutput out{};
    apu::Connection* c = connect_kind(apu::kDecodeConvertOpus, 256, 0, &out);
    REQUIRE(c != nullptr);
    u8* const base = static_cast<u8*>(out.memory);
    apu::Activate start = activate_of(1, 1, 1.0f);
    CHECK(run(c, &start.id).error == 0);
    base[0] = 96;
    base[1] = 0;
    apu::Process command{};
    command.id = id_of(apu::kProcess, 1, 2);
    command.target_pitch = 1.0f;
    command.frame_count = 0xFFFFFFFFu;
    command.input_length = 2;
    command.input = base;
    command.output_length = 256 * 4;
    command.output = base + 0x10000;
    // 960 frames decoded: 256 given, 703 kept (one frame held for the next).
    const apu::ApuResult first = run(c, &command.id);
    CHECK(first.error == 0 && first.frames == 256);
    CHECK((first.state & apu::kMoreOutputAvailable) != 0);
    const u32 kept1 = static_cast<u32>(first.state_data & 0xffff);
    CHECK(kept1 == 703);
    // Draining with no input (null or not) succeeds and decodes nothing.
    command.input = nullptr;
    command.input_length = 0;
    const apu::ApuResult second = run(c, &command.id);
    CHECK(second.error == 0 && second.frames == 256 && (second.state_data & 0xffff) == kept1 - 256);
    command.input = base;
    const apu::ApuResult third = run(c, &command.id);
    CHECK(third.error == 0 && third.frames == 256 && (third.state_data & 0xffff) == kept1 - 512);
    // Flush gives the exact tail.
    command.id.options = apu::kFlush;
    command.input = nullptr;
    const apu::ApuResult flushed = run(c, &command.id);
    CHECK(flushed.error == 0 && flushed.frames == kept1 - 512 && (flushed.state_data & 0xffff) == 0);
    // A length with a null input is still refused.
    command.id.options = 0;
    command.input_length = 4;
    CHECK(run(c, &command.id).error == kInvalidArg);
    CHECK(apu::XApuDisconnect(c) == 0);
  }
  CHECK(g_fakes_alive == 0);
  // Without a decoder a decoding kind's packets fail; activation is taken.
  apu::set_decoder({});
  apu::ConnectOutput out{};
  apu::Connection* c = connect_kind(apu::kDecodeConvertOpus, 256, 0, &out);
  REQUIRE(c != nullptr);
  u8* const base = static_cast<u8*>(out.memory);
  apu::Activate start = activate_of(0, 1, 1.0f);
  CHECK(run(c, &start.id).error == 0);
  apu::Process command{};
  command.id = id_of(apu::kProcess, 0, 2);
  command.input_length = 2;
  command.input = base;
  command.output_length = 256 * 4;
  command.output = base + 0x10000;
  CHECK(run(c, &command.id).error == apu::kNotImpl);
  CHECK(apu::XApuDisconnect(c) == 0);
}

// ---- settings

namespace {

struct Asked {
  int reflex = -1;
  int texture_drop = -1;
  bool upscaler_has = true;
  double scale = -1.0;
};
Asked g_asked;

void write_field(u8* block, usize at, u32 v) { std::memcpy(block + at, &v, 4); }
u32 read_field(const u8* block, usize at) {
  u32 v;
  std::memcpy(&v, block + at, 4);
  return v;
}

}  // namespace

TEST(settings_file_and_environment_into_a_block) {
  using game::settings::Kind;
  using game::settings::Setting;
  using Tag = game::settings::Target::Tag;
  // Whatever the test's environment has: none of the options' variables.
  const Setting* frame_rate = nullptr;
  const Setting* resolution = nullptr;
  const Setting* field = nullptr;  // a u32 field of the file, with no variable
  for (const Setting& s : game::settings::SETTINGS) {
    if (s.env) _putenv_s(std::string(*s.env).c_str(), "");
    if (s.key == "frame_rate") frame_rate = &s;
    if (s.target.tag == Tag::OutputSize) resolution = &s;
    if (field == nullptr && !s.env && s.target.tag == Tag::Field && s.target.kind == Kind::U32 && s.choices.size() > 1)
      field = &s;
  }
  REQUIRE(frame_rate != nullptr && resolution != nullptr && field != nullptr);
  REQUIRE(frame_rate->target.tag == Tag::Field);
  const game::settings::Choice& choice = field->choices.back();

  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("larp_settings_test_" + std::to_string(GetCurrentProcessId()));
  std::filesystem::create_directories(dir);
  const std::filesystem::path path = dir / "settings.ini";
  std::filesystem::remove(path);

  settings::detail::reset_for_test();
  settings::set_layer(settings::Layer{
      .reflex_set = [](u8 mode) { g_asked.reflex = mode; },
      .dlssfg_ask = nullptr,
      .dlss_ask_upscaler = [](bool has, u32) { g_asked.upscaler_has = has; },
      .dlss_ask_scale = [](double scale) { g_asked.scale = scale; },
      .sharpen_ask = nullptr,
      .dlssfg_ask_generator = nullptr,
      .cardmem_ask_texture_drop = [](u32 levels) { g_asked.texture_drop = static_cast<int>(levels); },
  });

  // No file: written with its defaults; nothing of ours goes into a block.
  settings::load(path);
  CHECK(std::filesystem::exists(path));
  CHECK(!settings::output_size().has_value());
  CHECK(g_asked.reflex == 1 && g_asked.texture_drop == 0 && !g_asked.upscaler_has && g_asked.scale == 0.5);
  std::vector<u8> block(game::settings::BLOCK_SIZE, 0);
  write_field(block.data(), resolution->target.width_at, 3840);
  write_field(block.data(), resolution->target.height_at, 2160);
  write_field(block.data(), frame_rate->target.at, 30);
  write_field(block.data(), field->target.at, 0xABCD);
  block[0x638] = 1;
  const std::vector<u8> before = block;
  settings::applying(block.data());
  // Nothing asked: the block is the title's, its UI plane too.
  CHECK(block == before);

  // The file's values and the environment's.
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "; a comment\n[picture]\n"
        << std::string(field->key) << " = " << std::string(choice.text) << "\n"
        << "reflex = boost\ntexture_detail = 2\nnot_a_key = 1\nstray line\n";
  }
  _putenv_s("LARP_FRAME_RATE", "48");
  _putenv_s("LARP_RESOLUTION", std::string(resolution->choices.front().text).c_str());
  settings::detail::reset_for_test();
  settings::load(path);
  const auto size = game::settings::size_of(resolution->choices.front().value);
  REQUIRE(settings::output_size().has_value());
  CHECK(settings::output_size()->first == size.v0 && settings::output_size()->second == size.v1);
  CHECK(g_asked.reflex == 2 && g_asked.texture_drop == 2);
  block = before;
  settings::applying(block.data());
  CHECK(read_field(block.data(), frame_rate->target.at) == 48);
  CHECK(read_field(block.data(), field->target.at) == static_cast<u32>(choice.value));
  CHECK(read_field(block.data(), resolution->target.width_at) == size.v0);
  CHECK(read_field(block.data(), resolution->target.height_at) == size.v1);
  if (size.v0 != 3840) {
    CHECK(block[0x638] == 1 && read_field(block.data(), 0x63C) == 3840 && read_field(block.data(), 0x640) == 2160);
  }
  // A later apply of a block the title made puts ours in again.
  block = before;
  settings::applying(block.data());
  CHECK(read_field(block.data(), frame_rate->target.at) == 48);
  // Nothing waits for the manager: asking touches nothing (no manager read).
  settings::asking(0);

  _putenv_s("LARP_FRAME_RATE", "");
  _putenv_s("LARP_RESOLUTION", "");
  settings::set_layer({});
  settings::detail::reset_for_test();
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
}

// ---- apu on a worker (LARP_AUDIO_DECODE_THREAD, larp/hle/perf_switch.h)

#include <atomic>
#include <cstdio>
#include <thread>

#include "larp/hle/perf_switch.h"
#include "larp/hle/worker.h"

namespace {

// The switch for one test, and the environment's answer again after it.
struct AudioWorker {
  explicit AudioWorker(bool on) { larp::hle::perfsw::audio_decode_thread.force(on); }
  ~AudioWorker() { larp::hle::perfsw::audio_decode_thread.force(std::nullopt); }
};

// A decoder with a state: every packet's samples depend on the packets
// before it on the same stream (as a real codec's do), so a command run out
// of order or twice gives other samples.
struct Chained {
  u32 channels;
  u32 state = 1;
};
void* chained_create(u32 channels) { return new Chained{channels}; }
void chained_destroy(void* d) { delete static_cast<Chained*>(d); }
bool chained_reset(void* d) {
  static_cast<Chained*>(d)->state = 1;
  return true;
}
i32 chained_decode(void* d, const u8* packet, usize len, f32* pcm, usize max_frames) {
  Chained& c = *static_cast<Chained*>(d);
  if (len < 2 || packet[0] == 0xFF) return -1;
  const usize frames = usize{packet[0]} * 10;
  if (frames > max_frames) return -1;
  for (usize i = 0; i < frames * c.channels; ++i) {
    c.state = c.state * 1'664'525u + 1'013'904'223u + packet[1];
    pcm[i] = static_cast<f32>(static_cast<i32>(c.state >> 8) % 20'000) / 20'000.0f;
  }
  return static_cast<i32>(frames);
}
constexpr apu::Decoder kChained{&chained_create, &chained_destroy, &chained_reset, &chained_decode};

// Waits for the next result (the worker path completes later): by the clock,
// ten seconds, since a count of polls runs out while the machine is busy and
// the worker has not had its turn. (The connection's event is set only for a
// command that asks for it, so it cannot be waited on for every result.)
apu::ApuResult next_result(apu::Connection* c) {
  apu::ApuResult r{};
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  for (int k = 0;; ++k) {
    if (apu::XApuDequeueResult(c, &r) == 0) return r;
    if (std::chrono::steady_clock::now() >= deadline) break;
    // A few polls at once for the inline path, then the processor is given up.
    if (k > 200) Sleep(k > 2000 ? 1 : 0);
  }
  CHECK(false);
  return r;
}

struct Outcome {
  std::vector<apu::ApuResult> results;
  std::vector<std::vector<u8>> pcm;
  bool on_worker = false;
};

// One session, the same whatever path runs it: two streams (stereo and
// mono) of a connection of `process`, `rounds` packets each in bursts of up
// to three a stream, every command's output in a place of its own.
Outcome session(u32 process, bool worker, int rounds) {
  const AudioWorker w(worker);
  Outcome o;
  apu::ConnectOutput out{};
  const apu::ConnectInput in{process, 2, 4, 0x200000, process == apu::kDecodeOpus ? 0u : 256u, apu::kResultEvent};
  apu::Connection* c = nullptr;
  if (!(apu::XApuConnect(&in, &out, &c) == 0)) {
    CHECK(false);
    return o;
  }
  o.on_worker = apu::detail::on_worker(c);
  u8* const base = static_cast<u8*>(out.memory);
  const auto take = [&](const apu::ApuResult& r) {
    o.results.push_back(r);
    o.pcm.emplace_back(r.output != nullptr ? r.output : base, (r.output != nullptr ? r.output : base) + r.output_length);
  };
  for (u32 s = 0; s < 2; ++s) {
    apu::Activate a{};
    a.id = id_of(apu::kActivate, s, 100 + s, s == 0 ? apu::kSignal : 0);
    a.channels = s == 0 ? 2 : 1;
    a.start_pitch = 1.0f;
    if (!(apu::XApuEnqueueCommand(c, &a.id, nullptr) == 0)) {
    CHECK(false);
    return o;
  }
    take(next_result(c));
  }
  u32 seed = 12345;
  u32 sequence = 1;
  usize out_at = 0x100000;
  usize in_at = 0;
  int sent = 0;
  while (sent < rounds) {
    seed = seed * 1'664'525u + 1'013'904'223u;
    const int burst = 1 + static_cast<int>((seed >> 24) % 3);
    int queued = 0;
    for (int b = 0; b < burst && sent < rounds; ++b, ++sent) {
      for (u32 s = 0; s < 2; ++s) {
        seed = seed * 1'664'525u + 1'013'904'223u;
        apu::Process p{};
        p.id = id_of(apu::kProcess, s, sequence++, (seed >> 20) % 4 == 0 ? apu::kSignal : 0);
        u8* const packet = base + in_at;
        in_at = (in_at + 128) % 0x8000;  // a packet is 96 bytes at most
        if (process == apu::kConvertPcm) {
          // 12 frames of PCM for the stream's channels.
          const u32 channels = s == 0 ? 2 : 1;
          f32 pcm[24];
          for (u32 i = 0; i < 12 * channels; ++i) pcm[i] = static_cast<f32>((seed >> (i % 13)) & 0xff) / 256.0f;
          std::memcpy(packet, pcm, 12 * channels * 4);
          p.input_length = 12 * channels * 4;
        } else {
          packet[0] = static_cast<u8>(1 + (seed >> 16) % 48);  // 10 to 480 frames
          packet[1] = static_cast<u8>(seed >> 8);
          if ((seed >> 4) % 29 == 0) packet[0] = 0xFF;  // now and then one that does not decode
          p.input_length = 2;
        }
        p.input = packet;
        p.first_frame = process == apu::kDecodeOpus ? (seed >> 12) % 7 : 0;
        p.frame_count = 0xFFFFFFFFu;
        p.target_pitch = 0.75f + static_cast<f32>((seed >> 9) % 5) * 0.25f;
        p.pitch_ramp = 0.001f;
        p.output = base + out_at;
        p.output_length = 480 * 2 * 4;
        out_at += 480 * 2 * 4;
        if (out_at + 480 * 2 * 4 > 0x200000) out_at = 0x100000;
        if (!(apu::XApuEnqueueCommand(c, &p.id, nullptr) == 0)) {
    CHECK(false);
    return o;
  }
        ++queued;
      }
    }
    // The burst's results, in the order queued; their samples copied before
    // the next burst may use the place again.
    for (int k = 0; k < queued; ++k) take(next_result(c));
  }
  // A reset, a notification and the ends.
  apu::CommandId reset = id_of(apu::kReset, 1, 9000, apu::kResetDecoder);
  apu::CommandId note = id_of(apu::kNotify, 0, 9001, apu::kSignal);
  apu::CommandId off = id_of(apu::kDeactivate, 0, 9002);
  for (apu::CommandId* id : {&reset, &note, &off}) {
    if (!(apu::XApuEnqueueCommand(c, id, nullptr) == 0)) {
    CHECK(false);
    return o;
  }
    take(next_result(c));
  }
  CHECK(apu::XApuDisconnect(c) == 0);
  // Addresses are the connection's: compared as offsets.
  for (apu::ApuResult& r : o.results) {
    if (r.output != nullptr) r.output = reinterpret_cast<u8*>(static_cast<uptr>(r.output - base));
    if (r.input != nullptr) r.input = reinterpret_cast<const u8*>(static_cast<uptr>(r.input - base));
    r.usec = 0;
  }
  return o;
}

}  // namespace

TEST(audio_latency_counts_use_a_strict_reference_and_reset) {
  const u64 limit = hle::OverQuantum::limit_ticks();
  const double reference = 256.0 * 1e9 / 48000.0;
  CHECK(thread::ticks_to_ns(limit) <= reference + 0.001);
  CHECK(thread::ticks_to_ns(limit + 1) >= reference - 0.001);
  hle::Spent spent;
  spent.add(0);
  spent.add(limit);
  spent.add(limit + 1);
  const auto sample = spent.take();
  CHECK(sample.count == 3 && sample.over == 1 && sample.longest == limit + 1);
  CHECK(spent.take().over == 0);

  // Two individually short stages can span a whole quantum together.
  REQUIRE(limit > 1);
  hle::OverQuantum combined;
  spent.add(limit / 2);
  spent.add(limit - limit / 2 + 1);
  combined.add(limit + 1);
  CHECK(spent.take().over == 0);
  CHECK(combined.take() == 1);
  CHECK(combined.take() == 0);
}

TEST(apu_queue_full_returns_include_retries_on_both_paths) {
  for (const bool worker : {false, true}) {
    const AudioWorker w(worker);
    apu::ConnectOutput out{};
    apu::Connection* c = connect(1, 1, 0, &out);
    REQUIRE(c != nullptr);
    CHECK(apu::detail::on_worker(c) == worker);
    (void)apu::detail::take_figures();
    const auto note = id_of(apu::kNotify, 0, 1);
    CHECK(apu::XApuEnqueueCommand(c, &note, nullptr) == 0);
    CHECK(apu::XApuEnqueueCommand(c, &note, nullptr) == apu::kQueueFull);
    CHECK(apu::XApuEnqueueCommand(c, &note, nullptr) == apu::kQueueFull);
    CHECK(apu::XApuDisconnect(c) == 0);
    const auto figures = apu::detail::take_figures();
    CHECK(figures.calls == 3 && figures.queue_full_returns == 2);
    CHECK(figures.caller_over <= figures.calls);
    CHECK(figures.queue_to_end_over <= figures.worker_commands);
    CHECK(apu::detail::take_figures().queue_full_returns == 0);
  }
}

// The oracle: the worker path gives the results and the samples of the
// inline path, bit for bit, for each kind of connection.
TEST(apu_worker_gives_the_inline_path_s_samples_bit_for_bit) {
  apu::set_decoder(kChained);
  for (const u32 process : {apu::kDecodeOpus, apu::kDecodeConvertOpus, apu::kConvertPcm}) {
    const Outcome inline_path = session(process, false, 400);
    const Outcome worker_path = session(process, true, 400);
    CHECK(!inline_path.on_worker);
    CHECK(worker_path.on_worker);
    REQUIRE(inline_path.results.size() == worker_path.results.size());
    CHECK(inline_path.results.size() > 800);
    usize different_results = 0;
    usize different_samples = 0;
    usize samples = 0;
    usize failed = 0;
    for (usize i = 0; i < inline_path.results.size(); ++i) {
      const apu::ApuResult& a = inline_path.results[i];
      const apu::ApuResult& b = worker_path.results[i];
      if (std::memcmp(&a, &b, sizeof(apu::ApuResult)) != 0) {
        if (different_results++ == 0)
          std::printf("  first different result: kind %u, #%zu: sequence %u/%u error %x/%x frames %u/%u length %u/%u "
                      "state %x/%x data %llx/%llx pitch %g/%g\n",
                      process, i, a.id.sequence, b.id.sequence, static_cast<unsigned>(a.error),
                      static_cast<unsigned>(b.error), a.frames, b.frames, a.output_length, b.output_length, a.state,
                      b.state, static_cast<unsigned long long>(a.state_data),
                      static_cast<unsigned long long>(b.state_data), a.pitch, b.pitch);
      }
      if (inline_path.pcm[i] != worker_path.pcm[i]) {
        if (different_samples++ == 0) std::printf("  first different samples: kind %u, #%zu\n", process, i);
      }
      samples += inline_path.pcm[i].size();
      if (a.error != 0) ++failed;
    }
    CHECK(different_results == 0);
    CHECK(different_samples == 0);
    // (PCM conversion gives whole outputs of 256 frames: fewer bytes.)
    CHECK(samples > (process == apu::kConvertPcm ? 20'000u : 100'000u));
    // The session has failing packets too, and they fail the same.
    if (process != apu::kConvertPcm) CHECK(failed > 0);
  }
  apu::set_decoder({});
}

// The queue's rules on the worker path are the inline path's: the limit a
// stream, the counts, results in the order queued, the event.
TEST(apu_worker_keeps_the_queue_s_rules) {
  const AudioWorker w(true);
  static std::atomic<u32> decoded{0};
  decoded.store(0);
  auto counted = kChained;
  counted.decode = [](void* d, const u8* packet, usize len, f32* pcm, usize max_frames) {
    decoded.fetch_add(1);
    return chained_decode(d, packet, len, pcm, max_frames);
  };
  apu::set_decoder(counted);
  apu::ConnectOutput out{};
  apu::Connection* c = connect(4, 2, apu::kResultEvent, &out);
  REQUIRE(c != nullptr);
  REQUIRE(apu::detail::on_worker(c));
  apu::ApuResult r{};
  CHECK(apu::XApuDequeueResult(c, &r) == apu::kPendingResults);
  apu::CommandId wild = id_of(apu::kNotify, 4, 0), odd = id_of(77, 0, 0);
  CHECK(apu::XApuEnqueueCommand(c, &wild, nullptr) == apu::kInvalidStream);
  CHECK(apu::XApuEnqueueCommand(c, &odd, nullptr) == apu::kInvalidCommand);
  CHECK(apu::XApuEnqueueCommand(c, nullptr, nullptr) != 0);
  // Two a stream; the third is refused until one is dequeued.
  u32 total = 0;
  apu::CommandId a = id_of(apu::kNotify, 1, 10, apu::kSignal), b = id_of(apu::kNotify, 1, 11), over = id_of(apu::kNotify, 1, 12);
  CHECK(apu::XApuEnqueueCommand(c, &a, &total) == 0 && total == 1);
  CHECK(apu::XApuEnqueueCommand(c, &b, &total) == 0 && total == 2);
  CHECK(apu::XApuEnqueueCommand(c, &over, nullptr) == apu::kQueueFull);
  // The event is set once the signalling command's result is there.
  CHECK(WaitForSingleObject(static_cast<HANDLE>(out.result_event), 5000) == WAIT_OBJECT_0);
  r = next_result(c);
  CHECK(r.id.sequence == 10 && r.id.context == 0x1122334455667788ull);
  CHECK(apu::XApuEnqueueCommand(c, &over, nullptr) == 0);
  r = next_result(c);
  CHECK(r.id.sequence == 11);
  r = next_result(c);
  CHECK(r.id.sequence == 12);
  CHECK(apu::XApuDequeueResult(c, &r) == apu::kPendingResults);
  CHECK(apu::XApuGetResultCount(c, &total) == 0 && total == 3);  // none waiting, three dequeued
  // Disconnect drains accepted commands before freeing the stream and
  // connection memory, even if the final command has not started yet.
  apu::Activate act{};
  act.id = id_of(apu::kActivate, 0, 1);
  act.channels = 2;
  act.start_pitch = 1.0f;
  CHECK(apu::XApuEnqueueCommand(c, &act.id, nullptr) == 0);
  u8* const base = static_cast<u8*>(out.memory);
  base[0] = 48;
  base[1] = 1;
  apu::Process p{};
  p.id = id_of(apu::kProcess, 0, 2);
  p.frame_count = 0xFFFFFFFFu;
  p.input = base;
  p.input_length = 2;
  p.output = base + 4096;
  p.output_length = 480 * 8;
  CHECK(apu::XApuEnqueueCommand(c, &p.id, nullptr) == 0);
  CHECK(apu::XApuDisconnect(c) == 0);
  CHECK(decoded.load() == 1);
  apu::set_decoder({});
}

// A signal on the last command guarantees all preceding results are ready.
// Reuse every slot to check the ready count separately from the running total.
TEST(apu_worker_result_count_follows_the_published_ring) {
  const AudioWorker w(true);
  apu::ConnectOutput out{};
  constexpr u32 kCapacity = 4;
  apu::Connection* c = connect(1, kCapacity, apu::kResultEvent, &out);
  REQUIRE(c != nullptr);
  CHECK(apu::detail::on_worker(c));
  u32 taken = 0;
  for (u32 batch = 0; batch < 8; ++batch) {
    for (u32 i = 0; i < kCapacity; ++i) {
      const auto note = id_of(apu::kNotify, 0, taken + i, i + 1 == kCapacity ? apu::kSignal : 0);
      CHECK(apu::XApuEnqueueCommand(c, &note, nullptr) == 0);
    }
    const bool ready = WaitForSingleObject(out.result_event, 5000) == WAIT_OBJECT_0;
    CHECK(ready);
    if (!ready) break;
    for (u32 left = kCapacity; left != 0; --left) {
      u32 total = 0;
      CHECK(apu::XApuGetResultCount(c, &total) == left && total == taken);
      apu::ApuResult r{};
      CHECK(apu::XApuDequeueResult(c, &r) == 0 && r.id.sequence == taken);
      ++taken;
    }
    CHECK(apu::XApuGetResultCount(c, nullptr) == 0);
  }
  CHECK(apu::XApuDisconnect(c) == 0);
}

// Two threads of the title's on one connection (one queues, one dequeues),
// as its mixer and its voice owner do.
TEST(apu_worker_with_a_queueing_and_a_dequeueing_thread) {
  const AudioWorker w(true);
  apu::set_decoder(kChained);
  apu::ConnectOutput out{};
  constexpr u32 kCapacity = 8;
  apu::Connection* c = connect(1, kCapacity, 0, &out);
  REQUIRE(c != nullptr);
  (void)apu::detail::take_figures();
  constexpr u32 kCommands = 5000;
  std::atomic<u32> in_order{0};
  u32 bad_counts = 0;  // Only the reader writes this, checked after join.
  std::thread reader([&] {
    u32 expected = 1;
    apu::ApuResult r{};
    while (expected <= kCommands) {
      if (apu::XApuDequeueResult(c, &r) != 0) {
        Sleep(0);
        continue;
      }
      if (r.id.sequence == expected) in_order.fetch_add(1);
      // Poll immediately after a pop while the producer can still be active.
      u32 total = 0;
      const u32 ready = apu::XApuGetResultCount(c, &total);
      if (total != expected || ready > kCapacity || ready > kCommands - expected) ++bad_counts;
      ++expected;
    }
  });
  u32 refused = 0;
  for (u32 n = 1; n <= kCommands;) {
    apu::CommandId note = id_of(apu::kNotify, 0, n);
    const apu::Hresult hr = apu::XApuEnqueueCommand(c, &note, nullptr);
    if (hr == 0) {
      ++n;
    } else {
      CHECK(hr == apu::kQueueFull);
      ++refused;
      Sleep(0);
    }
  }
  reader.join();
  CHECK(in_order.load() == kCommands);
  CHECK(bad_counts == 0);
  // The worker records timing after publishing its result.
  CHECK(apu::XApuDisconnect(c) == 0);
  const apu::detail::Figures figures = apu::detail::take_figures();
  CHECK(figures.worker_commands == kCommands);
  CHECK(figures.queue_full_returns == refused);
  CHECK(figures.calls >= kCommands);
  apu::set_decoder({});
}

// LARP_SOUND_THREADS (larp/hle/sound_class.h): off, a thread is left as it
// is; on, it joins the class once and keeps the priority it had.
#include "larp/hle/sound_class.h"

TEST(sound_threads_join_the_class_only_when_asked) {
  namespace sound = larp::hle::sound_class;
  bool off_joined = true;
  bool on_joined = false;
  bool again = false;
  int before = 0;
  int after = 0;
  {
    larp::hle::perfsw::sound_threads.force(false);
    std::thread t([&] { off_joined = sound::join("a test's thread"); });
    t.join();
  }
  {
    larp::hle::perfsw::sound_threads.force(true);
    std::thread t([&] {
      ::SetThreadPriority(::GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
      before = ::GetThreadPriority(::GetCurrentThread());
      on_joined = sound::join("a test's thread");
      again = sound::join("a test's thread");
      after = ::GetThreadPriority(::GetCurrentThread());
    });
    t.join();
  }
  larp::hle::perfsw::sound_threads.force(std::nullopt);
  CHECK(!off_joined);
  // The class is the host's service (MMCSS): where it runs, the thread is in.
  CHECK(on_joined == again);
  if (on_joined) CHECK(before == THREAD_PRIORITY_ABOVE_NORMAL);
  CHECK(after != THREAD_PRIORITY_ERROR_RETURN);
  CHECK(!larp::hle::perfsw::sound_threads.by_default());
}
