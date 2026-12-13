// Host textures for the textures the title places, cut from heaps that stay
// (port of larp-gpu texheap.rs and its d3d12ma/shim.cpp).
//
// A committed texture is an allocation of the graphics kernel's on
// Microsoft's runtime, and the title places textures by the thousand a
// second while it streams. A texture placed in a heap that is there already
// asks the kernel for nothing.
//
// The heaps and their pieces are D3D12 Memory Allocator's
// (third_party/d3d12ma): heaps of kBlock bytes in three pools of the layer's
// (textures that are no targets, targets, and textures placed on 4 KiB), and
// a piece taken back when the host destroys the texture placed in it (the
// piece is the texture's private data). The pools have a fixed heap size,
// which keeps the allocator's own budget rule out: whether a pool may make a
// heap is the caller's word.
//
// Whether a heap may be made for a texture is the budget's word
// (cardmem::may_grow): while the card's use with one more heap is at or
// under the target, it may; from there a texture takes free space of the
// heaps there are, which gpu/mips.h holds free by dropping kept textures. A
// texture that finds no room there has a heap made all the same, counted. A
// texture larger than a heap has a heap of its own, counted.
//
// A texture that takes 128 KiB or less at the default 64 KiB is placed on
// 4 KiB instead where the host allows it and it then takes less; such
// textures have heaps of their own, so that their coming and going leaves
// the larger textures' heaps whole spaces. Counted with the budget's line.
//
// The host device and made's line go through TexheapHooks.
#pragma once

#include <array>
#include <optional>
#include <source_location>
#include <utility>
#include <vector>

#include "larp/core/base.h"

struct D3D12_RESOURCE_DESC;
struct ID3D12Device;
struct ID3D12Resource;

namespace larp::gpu::texheap {

// The size of a heap of the pools' on a card of 10 GiB or more: textures of up
// to this are cut from such heaps.
inline constexpr u64 kBlock = u64{64} << 20;
// The size of a heap on a smaller card (< 10 GiB) when streaming pressure is
// enabled (upstream #5690): half the size leaves half as much stranded in a
// heap with one texture left and lets emptied heaps return twice as soon.
inline constexpr u64 kSmallCardBlock = u64{32} << 20;
inline constexpr u64 kSmallCard = u64{10} << 30;

[[nodiscard]] constexpr u64 block_for(u64 dedicated) noexcept {
  return dedicated != 0 && dedicated < kSmallCard ? kSmallCardBlock : kBlock;
}
[[nodiscard]] u64 block() noexcept;

// LARP_TEXTURE_PACK=1 separates ordinary textures through 4 MiB from
// larger ones. These and the 4 KiB placement pool use smaller heaps.
inline constexpr u64 kPackedBlock = u64{8} << 20;
bool packed() noexcept;

inline constexpr u64 kCompactSlackBlocks = 3;

// Z3-verified overflow-free stranded-space predicate (exact match to arbitrary
// precision `free >= 3 * block && 4 * free >= heaps` across all 2^192 u64 inputs).
[[nodiscard]] constexpr bool compaction_wanted(u64 heaps, u64 taken, u64 block) noexcept {
  const u64 free_bytes = heaps > taken ? heaps - taken : 0;
  const u64 quarter_ceil = (heaps >> 2) + ((heaps & 3) != 0 ? 1 : 0);
  return block != 0 && (free_bytes / kCompactSlackBlocks) >= block && free_bytes >= quarter_ceil;
}

// Z3-verified per-pool block sparsity predicate (prevents 8 MiB packed blocks
// under LARP_TEXTURE_PACK=1 from being falsely classified against 32/64 MiB blocks).
[[nodiscard]] constexpr bool is_block_sparse(u64 taken, u64 pool_block, u64 most_milli) noexcept {
  return pool_block != 0 && taken <= pool_block && (taken * 1000 <= pool_block * most_milli);
}

// Opt-in Neo switch LARP_NEO_TEX_COMPACT=1 (default off; upstream 2527ad7f + CompactGuard).
[[nodiscard]] bool compact_enabled();

// Active main pool block size in bytes.
[[nodiscard]] u64 block_bytes() noexcept;

// Non-zero pool heap identifier where `texture` resides; nullopt for committed
// single-texture heaps or resources not placed here.
[[nodiscard]] std::optional<u64> heap_of(ID3D12Resource* texture);

// Non-target pool heaps holding at most `most_milli` thousandths of their pool's
// block size (sparsest first, up to `cap`), paired with total free bytes across
// denser non-target heaps.
[[nodiscard]] std::optional<std::pair<std::vector<u64>, u64>> sparse(u64 most_milli, usize cap);

// Places a new texture with `old`'s description in COPY_DEST inside an existing
// denser heap of the same pool (NEVER_ALLOCATE; never creates a new block).
[[nodiscard]] std::optional<std::pair<ID3D12Resource*, u64>> relocate(
    ID3D12Device* device, ID3D12Resource* old,
    const std::source_location& caller = std::source_location::current());

// A host texture of `desc` (the host's layout) in `state`
// (D3D12_RESOURCE_STATES), placed in a piece of a heap of the allocator's.
// Null, said once, if the allocator or the host refuses it. The caller owns
// the reference returned.
[[nodiscard]] ID3D12Resource* texture(const D3D12_RESOURCE_DESC* desc, u32 state,
                                      const std::source_location& caller = std::source_location::current());

// The bytes of the heaps on the card and, of them, those in pieces taken
// (the allocator's own counts); none before the first texture.
[[nodiscard]] std::optional<std::array<u64, 2>> bytes();
// The pools' heaps, their count and bytes, and the bytes of all the
// allocator's heaps (the rest are heaps of one texture); none before the
// first texture. A pass over the heaps: for a line, not a frame.
[[nodiscard]] std::optional<std::array<u64, 3>> blocks();

namespace detail {
// The caller owns the allocation until the texture holds it. Destroy an unattached
// placed resource before giving its storage back to the allocator.
template <class Texture, class Allocation>
void finish_placement(Texture*& texture, Allocation* allocation, bool attached) noexcept {
  if (!attached && texture != nullptr) {
    texture->Release();
    texture = nullptr;
  }
  allocation->Release();
}
}  // namespace detail

struct TexheapHooks {
  // host::host()'s device (null: no host, no texture).
  ID3D12Device* (*host_device)() = nullptr;
  // made::at("texture placed in a heap", bytes), for `caller`.
  void (*made_at)(const char* what, u64 bytes, const std::source_location& caller) = nullptr;
};
void set_texheap_hooks(const TexheapHooks& hooks) noexcept;
[[nodiscard]] const TexheapHooks& texheap_hooks() noexcept;

// Fills texheap's entries of the resource and mips hook tables.
void install();

namespace detail {
void reset_compact_switch() noexcept;
}  // namespace detail

}  // namespace larp::gpu::texheap
