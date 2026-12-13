// `xg_xs.dll`: the console's texture layout library (port of larp-hle
// modules/xg.rs), served from larp/formats/texture.h.
#include "larp/hle/modules/xg.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <optional>
#include <span>

#include "larp/core/log.h"
#include "larp/formats/texture.h"
#include "larp/hle/modules/xasync.h"

namespace larp::hle::xg {

// The first word is the method table, as the title reads it.
struct Computer {
  const void* const* vtable;
  std::atomic<u32> refs;
  ResourceDesc desc;
  u32 mips;
  tex::Texture texture;
};

namespace {

using tex::Swizzle;
using xasync::kInvalidArg;
using xasync::kNotImpl;
using xgameruntime::kOk;

constexpr u64 kTile = 64 << 10;

// The mode the console's library picks for a description: linear for 1D, the
// XOR render and depth modes for targets, else 4 KiB standard (streamed
// textures without a mode of their own use it).
//
// shortcut: the rule of the library's older optimal-mode function (any
// size, 2D, 3D and cubes alike); `XGSuggestSwizzleMode` itself is newer than
// every copy we could check. Revisit if streamed textures come out scrambled.
Swizzle suggested(const ResourceDesc& desc) noexcept {
  if (desc.dimension == kTexture1d) return Swizzle::kLinear;
  if (desc.flags & kAllowDepthStencil) return Swizzle::k64kbZX;
  if (desc.flags & kAllowRenderTarget) return Swizzle::k64kbRX;
  return Swizzle::k4kbS;
}

std::optional<tex::Texture> texture_of(const ResourceDesc& desc) {
  tex::Dimension dimension;
  switch (desc.dimension) {
    case kTexture1d: dimension = tex::Dimension::Tex1d; break;
    case kTexture2d: dimension = tex::Dimension::Tex2d; break;
    case kTexture3d: dimension = tex::Dimension::Tex3d; break;
    default: return std::nullopt;
  }
  Swizzle swizzle;
  if (desc.layout == 0) {
    swizzle = suggested(desc);
  } else if (desc.layout == kRowMajor) {
    swizzle = Swizzle::kLinear;
  } else if ((desc.layout & ~0xffu) == kSwizzled) {
    swizzle = Swizzle{desc.layout & 0xff};
  } else {
    return std::nullopt;
  }
  if (desc.width > 0xFFFF'FFFFu) return std::nullopt;
  Result<tex::Texture> texture = tex::Texture::make(tex::TextureDesc{
      .dimension = dimension,
      .width = static_cast<u32>(desc.width),
      .height = desc.height,
      .depth_or_array = desc.depth_or_array,
      .mips = desc.mips,
      .format = desc.format,
      .samples = std::max<u32>(desc.samples, 1),
      .swizzle = swizzle,
  });
  if (!texture) return std::nullopt;
  // The layout struct has room for 15 mips.
  if (texture->planes[0].layout.mips.size() > kMips) return std::nullopt;
  return std::move(*texture);
}

// The mode a tail mip is reported in: the 256-byte one of its kind (3 for
// the render kind, which GFX10 lacks), the depth mode itself.
u32 tail_swizzle(Swizzle swizzle) noexcept {
  switch (swizzle.value) {
    case 2: case 6: case 10: case 18: case 22: case 26: return Swizzle::k256bD.value;
    case 23: case 27: return 3;
    case 24: return swizzle.value;
    default: return Swizzle::k256bS.value;
  }
}

MipOut mip_out(const ResourceDesc& desc, const tex::Layout& l, usize i) noexcept {
  const tex::Mip& m = l.mips[i];
  const u64 bpe = l.desc.element_bytes;
  const u32 block = l.desc.block;
  const bool three_d = desc.dimension == kTexture3d;
  const u32 array = std::max<u32>(desc.depth_or_array, 1);
  MipOut out{};
  out.pitch_texels = m.pitch * block;
  out.pitch_bytes = m.pitch * l.desc.element_bytes;
  out.padded[0] = m.pitch;
  out.padded[1] = m.rows;
  out.padded[2] = three_d ? m.depth_pitch : array;
  out.elements[0] = m.width;
  out.elements[1] = m.height;
  out.texels[0] = std::max<u32>(static_cast<u32>(desc.width >> i), 1);
  out.texels[1] = std::max<u32>(desc.height >> i, 1);
  out.depth_or_array = three_d ? m.depth : array;
  out.samples = l.desc.samples;
  out.slice_depth = l.block[2];
  const u64 slice = u64{m.pitch} * u64{m.rows} * bpe;
  const u64 depth = three_d ? m.depth_pitch : 1;
  if (!m.tail) {
    out.offset = m.offset;
    out.slice_size = slice * u64{l.desc.samples};
    out.size = out.slice_size * depth;
    out.alignment = static_cast<u32>(l.alignment);
    out.swizzle = l.desc.swizzle.value;
  } else {
    out.in_tail = 1;
    out.alignment = 256;
    out.swizzle = tail_swizzle(l.desc.swizzle);
    if (l.thick) {
      // A 3D tail mip is placed by position, not by offset.
      out.slice_size = l.alignment / u64{l.block[2]};
      out.tail_position = m.tail->x | m.tail->y << 11;
    } else {
      out.offset = m.tail->offset;
      out.slice_size = slice;
    }
    out.size = out.slice_size * depth;
  }
  return out;
}

u32 add_ref(Computer* c) { return c->refs.fetch_add(1, std::memory_order_relaxed) + 1; }

u32 release(Computer* c) {
  const u32 left = c->refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
  // Made by `new` in XGCreateTextureComputer; the last reference is gone.
  if (left == 0) delete c;
  return left;
}

Hresult layout(Computer* c, LayoutOut* out) {
  if (out == nullptr) return kInvalidArg;
  // The title passes room for the layout; every field is plain data.
  std::memset(out, 0, sizeof(*out));
  out->size = c->texture.size;
  out->alignment = c->texture.alignment;
  out->mips = c->mips;
  out->planes = static_cast<u32>(c->texture.planes.size());
  out->dimension = c->desc.dimension;
  // The library calls a depth plane "depth" only beside stencil or without mips.
  const bool depth = (c->desc.flags & kAllowDepthStencil) != 0 && (c->texture.planes.size() > 1 || c->mips == 1);
  const usize planes = std::min<usize>(c->texture.planes.size(), 4);
  for (usize n = 0; n < planes; ++n) {
    const tex::Plane& p = c->texture.planes[n];
    const tex::Layout& l = p.layout;
    PlaneOut& plane = out->plane[n];
    plane.usage = p.stencil ? 8 : depth ? 7 : 1;
    plane.size = l.size;
    plane.slice_size = l.slice_size;
    plane.offset = p.offset;
    plane.alignment = l.alignment;
    plane.element_bytes = l.desc.element_bytes;
    plane.standard_mips = l.first_tail_mip;
    plane.tail_mips = c->mips - l.first_tail_mip;
    const usize mips = std::min<usize>(l.mips.size(), kMips);
    for (usize i = 0; i < mips; ++i) plane.mips[i] = mip_out(c->desc, l, i);
  }
  return kOk;
}

// The plane's layout, its mip and array slice for a subresource index, and
// the tiled bytes and the linear bytes the copy touches.
struct CopyArgs {
  const tex::Layout* layout;
  u32 mip;
  u32 slice;
  usize tiled;
  usize linear;
};

std::optional<CopyArgs> copy_args(const Computer& c, u32 plane, u32 subresource, u32 row, u32 depth) noexcept {
  if (plane >= c.texture.planes.size()) return std::nullopt;
  const tex::Plane& p = c.texture.planes[plane];
  const tex::Layout& l = p.layout;
  const u32 mip = subresource % c.mips;
  const u32 slice = subresource / c.mips;
  if (mip >= l.mips.size()) return std::nullopt;
  const tex::Mip& m = l.mips[mip];
  const usize bytes = usize{m.width} * usize{l.desc.element_bytes};
  const usize depths = l.subresource_depth(mip);
  const usize linear = (depths - 1) * usize{depth} + (usize{m.height} - 1) * usize{row} + bytes;
  return CopyArgs{&l, mip, slice, static_cast<usize>(p.offset + l.size), linear};
}

Hresult result(const Result<void>& r) noexcept {
  if (r) return kOk;
  return r.error().site == static_cast<u16>(tex::TexError::Unsupported) ? kNotImpl : kInvalidArg;
}

void copy_failed(const char* what, const Computer& c, u32 subresource, const Result<void>& r) {
  const u32 variant = r.error().site;
  LARP_LOG(Warn, "larp_hle::modules::xg", "texture computer: copy failed", log_arg("which", what),
           log_arg("error", variant), LARP_KV(subresource), log_arg("width", c.desc.width),
           log_arg("height", c.desc.height), log_arg("format", c.desc.format));
  LARP_LOG(Warn, "larp_hle::modules::xg", "texture computer: failed copy layout", log_arg("which", what),
           log_arg("error", variant), LARP_KV(subresource), log_arg("layout", c.desc.layout));
}

// `(tiled base, plane, subresource, linear, row pitch, depth pitch)`.
Hresult copy_into(Computer* c, u8* tiled, u32 plane, u32 subresource, const u8* linear, u32 row, u32 depth) {
  const std::optional<CopyArgs> a = copy_args(*c, plane, subresource, row, depth);
  if (!a) return kInvalidArg;
  if (tiled == nullptr || linear == nullptr) return kInvalidArg;
  const usize offset = static_cast<usize>(c->texture.planes[plane].offset);
  // The title's memory holds the whole texture and its rows.
  const Result<void> r = a->layout->tile(std::span<u8>(tiled + offset, a->tiled - offset), a->mip, a->slice,
                                         std::span<const u8>(linear, a->linear), row, depth);
  if (!r) copy_failed("into a texture", *c, subresource, r);
  return result(r);
}

// `(linear, plane, subresource, sample, tiled base, row pitch, depth pitch)`.
Hresult copy_from(Computer* c, u8* linear, u32 plane, u32 subresource, u32 /*sample*/, const u8* tiled, u32 row,
                  u32 depth) {
  const std::optional<CopyArgs> a = copy_args(*c, plane, subresource, row, depth);
  if (!a) return kInvalidArg;
  if (tiled == nullptr || linear == nullptr) return kInvalidArg;
  const usize offset = static_cast<usize>(c->texture.planes[plane].offset);
  // The title's memory holds the whole texture and its rows.
  const Result<void> r = a->layout->detile(std::span<const u8>(tiled + offset, a->tiled - offset), a->mip, a->slice,
                                           std::span<u8>(linear, a->linear), row, depth);
  if (!r) copy_failed("out of a texture", *c, subresource, r);
  return result(r);
}

// `(total tiles, packed mips, tile shape in texels, in: room / out: count,
// first, subresource tilings)`, in 64 KiB tiles of plane 0, for 2D 64 KiB
// modes only (others fail, as on the console). The mip tail is the packed
// part, tile 0 of each slice; tilings list the standard mips of every slice
// in turn. With a tail the console's library lists two slices at most and
// zeroes all but the first; so do we (the title reads slice 0 only).
Hresult tiling(Computer* c, u32* tiles, PackedMips* packed, std::array<u32, 3>* shape, u32* count, u32 first,
               SubresourceTiling* out) {
  const tex::Layout& l = c->texture.planes[0].layout;
  if (l.alignment != kTile) return kFail;
  if (l.thick) return kNotImpl;
  const u32 standard = l.first_tail_mip;
  const bool tail = standard < c->mips;
  u64 tail_tiles = 0;
  if (standard == 0) {
    tail_tiles = l.slice_size / kTile;
  } else if (standard < c->mips) {
    tail_tiles = l.mips[standard - 1].offset / kTile;
  }
  const u32 block = l.desc.block;
  // Each output is null or room for its value; `out` has room for `*count` entries.
  if (tiles != nullptr) *tiles = static_cast<u32>(l.size / kTile);
  if (packed != nullptr) {
    packed->standard = static_cast<u8>(standard);
    packed->packed = static_cast<u8>(c->mips - standard);
    packed->tiles = static_cast<u32>(tail_tiles);
    packed->start = 0;
  }
  if (shape != nullptr) *shape = {l.block[0] * block, l.block[1] * block, l.block[2]};
  if (count != nullptr) {
    const u32 slices = tail ? std::min<u32>(l.slices, 2) : l.slices;
    const u32 all = standard * slices;
    const u32 wanted = std::min<u32>(all > first ? all - first : 0, *count);
    for (u32 i = 0; i < wanted; ++i) {
      const u32 slice = (first + i) / standard;
      const u32 mip = (first + i) % standard;
      const tex::Mip& m = l.mips[mip];
      SubresourceTiling entry{};
      if (!(tail && slice > 0)) {
        entry.width = m.pitch / l.block[0];
        entry.height = static_cast<u16>(m.rows / l.block[1]);
        entry.depth = 1;
        entry.start = static_cast<u32>((u64{slice} * l.slice_size + m.offset) / kTile);
      }
      out[i] = entry;
    }
    *count = wanted;
  }
  return kOk;
}

// Slot 0x30 `(plane, mip, x, y, z or slice, sample, bit position)`: an
// element's byte offset from the texture's start. The title reads texels of
// a small 4 KiB-mode texture on the CPU through it; an error returned as an
// offset made it read wild memory. 0 if outside.
u64 element_offset(Computer* c, u32 plane, u32 mip, u64 x, u32 y, u32 z, u32 /*sample*/, u32* bit) {
  // The caller passes room for the bit position or null.
  if (bit != nullptr) *bit = 0;
  if (plane >= c->texture.planes.size()) return 0;
  const tex::Plane& p = c->texture.planes[plane];
  const u32 x32 = x > 0xFFFF'FFFFu ? 0xFFFF'FFFFu : static_cast<u32>(x);
  const Result<u64> at = p.layout.offset(mip, x32, y, z);
  if (!at) {
    const u32 variant = at.error().site;
    LARP_LOG(Warn, "larp_hle::modules::xg", "texture computer: texel outside its texture", log_arg("error", variant),
             LARP_KV(mip), log_arg("x", x32), LARP_KV(y), LARP_KV(z));
    return 0;
  }
  return p.offset + *at;
}

// Slots the title does not call: size, alignment, offsets, coordinates, view
// descriptor, tiled-resource query.
Hresult unused(Computer* c) {
  LARP_LOG(Warn, "larp_hle::modules::xg", "texture computer: method not implemented",
           log_arg("width", c->desc.width), log_arg("height", c->desc.height), log_arg("format", c->desc.format),
           log_arg("layout", c->desc.layout));
  return kNotImpl;
}

const void* const kVtable[13] = {
    LARP_HLE_SLOT(add_ref),         // 0x00
    LARP_HLE_SLOT(release),         // 0x08
    LARP_HLE_SLOT(layout),          // 0x10
    LARP_HLE_SLOT(unused),          // 0x18 size
    LARP_HLE_SLOT(unused),          // 0x20 alignment
    LARP_HLE_SLOT(unused),          // 0x28 mip offset
    LARP_HLE_SLOT(element_offset),  // 0x30
    LARP_HLE_SLOT(unused),          // 0x38 element coordinate
    LARP_HLE_SLOT(copy_into),       // 0x40
    LARP_HLE_SLOT(copy_from),       // 0x48
    LARP_HLE_SLOT(tiling),          // 0x50
    LARP_HLE_SLOT(unused),          // 0x58 view descriptor
    LARP_HLE_SLOT(unused),          // 0x60 tiled resource?
};

constexpr std::string_view kDlls[] = {"xg_xs.dll"};

}  // namespace

Hresult XGSuggestSwizzleMode(const ResourceDesc* desc, u32 /*flags*/, u32* out) {
  // The title passes a description and room for the layout (either may be null).
  if (desc == nullptr || out == nullptr) return kInvalidArg;
  *out = kSwizzled | suggested(*desc).value;
  return kOk;
}

Hresult XGCreateTextureComputer(const ResourceDesc* desc, Computer** out) {
  // The title passes a description and room for a pointer.
  if (desc == nullptr || out == nullptr) return kInvalidArg;
  std::optional<tex::Texture> texture = texture_of(*desc);
  if (!texture) {
    LARP_LOG(Warn, "larp_hle::modules::xg", "texture computer: no layout for the description",
             log_arg("dimension", desc->dimension), log_arg("width", desc->width), log_arg("height", desc->height),
             log_arg("depth_or_array", desc->depth_or_array), log_arg("mips", desc->mips),
             log_arg("format", desc->format));
    LARP_LOG(Warn, "larp_hle::modules::xg", "texture computer: rejected layout properties",
             log_arg("dimension", desc->dimension), log_arg("format", desc->format),
             log_arg("samples", desc->samples), log_arg("layout", desc->layout), log_arg("flags", desc->flags));
    return kInvalidArg;
  }
  LARP_LOG(Trace, "larp_hle::modules::xg", "texture computer: made", log_arg("width", desc->width),
           log_arg("height", desc->height), log_arg("format", desc->format), log_arg("layout", desc->layout),
           log_arg("size", texture->size));
  const u32 mips = static_cast<u32>(texture->planes[0].layout.mips.size());
  *out = new Computer{kVtable, 1, *desc, mips, std::move(*texture)};
  return kOk;
}

HleModule module() {
  HleModule m;
  m.name = "xg";
  m.dlls = kDlls;
  m.exports = {
      LARP_HLE_EXPORT(XGCreateTextureComputer),
      LARP_HLE_EXPORT(XGSuggestSwizzleMode),
  };
  return m;
}

}  // namespace larp::hle::xg
