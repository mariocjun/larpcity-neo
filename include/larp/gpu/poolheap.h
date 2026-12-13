// The title's alias pool on the host: its resources' host copies share
// memory where the title has them share physical pages (poolheap.rs).
//
// The title's render targets, the other textures its passes write and its
// pass-lifetime buffers lie in one reservation, the alias pool, whose
// address pages show few physical pages: resources whose passes do not
// overlap are given the same pages. A host copy of memory of its own for
// each resource holds what the addresses come to, not what the pages do.
//
// Here the pool's resources are placed in one heap, and two of them overlap
// in it only if the title has them share a physical page. That restriction
// is what makes the title's own records enough: the title takes a resource
// into use by a barrier from the undefined layout, and at that barrier puts
// every resource that shares a page with it back to undefined, which is what
// D3D12 asks of resources that share memory. The title's pages cannot be
// followed page by page (it gives a resource pages that are not next to each
// other, and a placed resource is one range of its heap), so the layer packs
// them itself under the restriction.
//
// The members are the title's objects at addresses in the pool (member, gone
// at their end). The layout of a reservation is made at the first host copy
// asked for in it (texture, buffer): each member's size and alignment from
// the device, the physical pages under it from the runtime, the members
// packed largest first at the lowest offset where everything they would
// overlap shares a page with them (or in another order where that packs the
// heap in fewer bytes: place_min), and a heap of what that comes to. A host
// whose heaps hold one kind of resource gets a heap for targets, one for
// other textures and one for buffers. A member made after the layout, or
// whose description is not the one laid out, gets memory of its own
// (counted).
//
// A placed resource holds its heap (private data), so a layout whose
// reservation the title freed is dropped here and its heap goes with the
// last resource in it.
//
// Sharing is for a card that has no room for a host copy each
// (cardmem::share_pool); with room, nothing here is used.
#pragma once

#include <array>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"

struct D3D12_RESOURCE_DESC;
struct ID3D12CommandQueue;
struct ID3D12Device;
struct ID3D12Heap;
struct ID3D12Object;
struct ID3D12Resource;

namespace larp::gpu::poolheap {

// The title made `object`, of host description `desc`, at [address, end) (a
// buffer's: its bytes on 64 KiB): a member, if the address is in the pool.
// `casts`: the formats a texture's host copy is made castable to.
void member(usize object, usize address, usize end, const D3D12_RESOURCE_DESC& desc, std::span<const u32> casts);
// `object` at `address` ended.
void gone(usize object, usize address);

// Where a host copy is placed: the heap (a reference of the caller's) and
// the offset in it.
struct Placed {
  ID3D12Heap* heap = nullptr;
  u64 offset = 0;
};
// Where the host copy of the texture at `address`, of host description
// `desc`, is placed. None: it is made with memory of its own.
[[nodiscard]] std::optional<Placed> texture(usize address, const D3D12_RESOURCE_DESC& desc);
// As texture, for the host copy of the buffer at `address` of `size` bytes
// (on 64 KiB).
[[nodiscard]] std::optional<Placed> buffer(usize address, u64 size);
// A placement the host refused: the caller made the copy on its own.
void refused() noexcept;
// `resource`, placed in `heap`, holds it until the host destroys it. False
// where it cannot be made to (said once): the caller lets the resource go
// and makes the copy on its own.
[[nodiscard]] bool hold(ID3D12Resource* resource, ID3D12Heap* heap);
// The description of a host buffer of `size` bytes, as the host's
// unordered-access buffers are made.
void buffer_desc(u64 size, D3D12_RESOURCE_DESC* out) noexcept;

// Whether LARP_NEO_TILED_POOLHEAP is enabled ("1" or "on", ASCII/Unicode
// whitespace-trimmed; default off so placed resources stay untouched).
[[nodiscard]] bool tiled_enabled();

// Creates and binds the host copy of the alias-pool buffer at `address` of
// `size` bytes: when LARP_NEO_TILED_POOLHEAP=1 and the host device supports
// D3D12_TILED_RESOURCES_TIER_2 (or higher), creates a reserved buffer via
// CreateReservedResource, holds its physical heap, and issues a single batched
// UpdateTileMappings call on `queue` over its coalesced 64 KiB tile runs;
// otherwise falls back to CreatePlacedResource. Returns null when not in the
// layout or refused.
[[nodiscard]] ID3D12Resource* create_buffer(usize address, u64 size, ID3D12CommandQueue* queue);

// Pending tiled-buffer hooks for Host::owned_title_buffer + submission sends:
// `buffer(address, size)` records the current thread's tiled buffer ticket when
// the member was laid out in 64 KiB tiles, `create_pending_tiled_buffer` makes
// the reserved buffer and queues its coalesced tile runs, and
// `flush_tile_mappings` issues one batched UpdateTileMappings per queued buffer
// ahead of the next submission on the graphics queue.
#ifdef _WIN32
[[nodiscard]] bool has_pending_tiled_buffer(ID3D12Heap* heap, u64 offset, u64 size) noexcept;
[[nodiscard]] ID3D12Resource* create_pending_tiled_buffer(ID3D12Device* device, ID3D12Heap* heap, u64 size);
[[nodiscard]] bool has_pending_tile_mappings() noexcept;
void flush_tile_mappings(ID3D12CommandQueue* queue);
#else
[[nodiscard]] inline bool has_pending_tiled_buffer(ID3D12Heap*, u64, u64) noexcept { return false; }
[[nodiscard]] inline ID3D12Resource* create_pending_tiled_buffer(ID3D12Device*, ID3D12Heap*, u64) { return nullptr; }
[[nodiscard]] inline bool has_pending_tile_mappings() noexcept { return false; }
inline void flush_tile_mappings(ID3D12CommandQueue*) {}
#endif

// A 64 KiB page of title memory that shows a physical page: its address and
// that page as two numbers, the same for one physical page at every address
// it is mapped at.
struct Page {
  usize at = 0;
  std::array<usize, 2> page{};
};

struct PoolheapHooks {
  // host::host()'s device, borrowed (null: no host).
  ID3D12Device* (*host_device)() = nullptr;
  // host::name(object, what).
  void (*host_name)(ID3D12Object* object, std::string_view what) = nullptr;
  // regions::pool_range_of(address): the alias pool's reservation that holds
  // it (false: none).
  bool (*regions_pool_range_of)(usize address, usize* start, usize* end) = nullptr;
  // regions::pool_placements(): how many times the title has reserved its
  // alias pool.
  u64 (*regions_pool_placements)() = nullptr;
  // regions::pool_ranges(): the alias pool's reservations now.
  std::vector<std::pair<usize, usize>> (*regions_pool_ranges)() = nullptr;
  // regions::pool_pages(from, to): the pages there that show a physical
  // page, in address order; false where the runtime cannot say without
  // waiting.
  bool (*regions_pool_pages)(usize from, usize to, std::vector<Page>* out) = nullptr;
};
void set_poolheap_hooks(const PoolheapHooks& hooks) noexcept;
[[nodiscard]] const PoolheapHooks& poolheap_hooks() noexcept;

// Fills the hooks of the modules that call into this one: ResourceHooks'
// poolheap_texture, _hold, _refused, _gone and _member.
void install();

namespace detail {

inline constexpr usize kPage = usize{64} << 10;

// A member to lay out: its title memory.
struct Span {
  usize address = 0;
  usize end = 0;
};
// What the device says a member's host copy takes, and which heap it goes
// in.
struct Size {
  u64 size = 0;
  u64 alignment = 0;
  usize heap = 0;
};
// A member laid out: its index among those asked, what it takes, and its
// offset in its heap.
struct One {
  usize index = 0;
  u64 size = 0;
  u64 alignment = 0;
  usize heap = 0;
  u64 offset = 0;
};
struct Packing {
  std::vector<One> ones;
  // Each heap's bytes and alignment.
  std::vector<std::pair<u64, u64>> heaps;
  // place_min only: each heap's lower bound, the bytes of the heaviest set
  // found of its members that pairwise may not overlap.
  std::vector<u64> bounds;
};

// A square matrix of bits, rows of 64-bit words.
class BitMatrix {
 public:
  constexpr BitMatrix() = default;
  constexpr explicit BitMatrix(usize n) : n_(n), words_((n + 63) / 64), bits_(n * ((n + 63) / 64), 0) {}
  [[nodiscard]] constexpr usize size() const noexcept { return n_; }
  [[nodiscard]] constexpr usize words() const noexcept { return words_; }
  [[nodiscard]] constexpr bool test(usize i, usize j) const noexcept {
    return ((bits_[i * words_ + j / 64] >> (j % 64)) & 1) != 0;
  }
  constexpr void set(usize i, usize j) noexcept { bits_[i * words_ + j / 64] |= u64{1} << (j % 64); }
  constexpr void reset(usize i, usize j) noexcept { bits_[i * words_ + j / 64] &= ~(u64{1} << (j % 64)); }
  [[nodiscard]] constexpr std::span<const u64> row(usize i) const noexcept {
    return {bits_.data() + i * words_, words_};
  }
  [[nodiscard]] constexpr std::span<u64> row(usize i) noexcept { return {bits_.data() + i * words_, words_}; }

 private:
  usize n_ = 0;
  usize words_ = 0;
  std::vector<u64> bits_;
};

// Which placer pack uses: the reference (poolheap.rs: largest first, each at
// the lowest offset it fits, what refdiff's golden pins), or the reference's
// layout unless one of a few other orders gives a heap of fewer bytes.
enum class Placer : u8 { Reference, Smallest };

// The layout's arithmetic: of `members` (in address order) those with a page
// of `pages` (in address order) under them whose size `size_of(index)` gives
// (none: the device has none for it, and it is left out), packed largest
// first in `heaps_n` heaps, each at the lowest offset (0, or the end of one
// placed) where everything placed that it would overlap shares a page with
// it.
template <class SizeOf>
[[nodiscard]] Packing pack(std::span<const Span> members, std::span<const Page> pages, usize heaps_n, SizeOf&& size_of,
                           Placer placer = Placer::Reference);

// pack's two halves: the members with pages under them and which of them
// share one (`shares.test(i, j)`), and their offsets.
struct Sharing {
  std::vector<One> ones;
  BitMatrix shares;
};
[[nodiscard]] Packing place_all(Sharing sharing, usize heaps_n);
// As place_all, each heap's layout the reference's unless another order of
// its members (by alignment, by the bytes of those it may not overlap, a
// heavy set of those that pairwise may not, a saturation order, and the
// member on top moved first) packs it in fewer bytes; never more.
[[nodiscard]] Packing place_min(Sharing sharing, usize heaps_n);
// The indices into `pages` of the pages under [from, to).
[[nodiscard]] std::pair<usize, usize> under(std::span<const Page> pages, usize from, usize to) noexcept;
[[nodiscard]] BitMatrix shares_of(const std::vector<std::vector<std::array<usize, 2>>>& pages_of);

template <class SizeOf>
Packing pack(std::span<const Span> members, std::span<const Page> pages, usize heaps_n, SizeOf&& size_of,
             Placer placer) {
  Sharing sharing;
  // The pages under each one laid out.
  std::vector<std::vector<std::array<usize, 2>>> pages_of;
  for (usize index = 0; index < members.size(); ++index) {
    // One the title gave no pages has no memory of the pool's.
    const auto [first, last] = under(pages, members[index].address, members[index].end);
    if (first == last) continue;
    const std::optional<Size> size = size_of(index);
    if (!size) continue;
    sharing.ones.push_back(One{index, size->size, size->alignment, size->heap, 0});
    std::vector<std::array<usize, 2>>& mine = pages_of.emplace_back();
    for (usize p = first; p < last; ++p) mine.push_back(pages[p].page);
  }
  sharing.shares = shares_of(pages_of);
  return placer == Placer::Reference ? place_all(std::move(sharing), heaps_n) : place_min(std::move(sharing), heaps_n);
}

// One 64 KiB virtual tile of a reserved buffer mapped to a 64 KiB physical
// tile of its heap.
struct TileMapping {
  u32 virtual_tile = 0;
  u32 heap_tile = 0;

  friend constexpr bool operator==(const TileMapping&, const TileMapping&) = default;
};

// Maximal contiguous stretch of virtual 64 KiB tiles [virtual_tile,
// virtual_tile + count) mapped to contiguous physical heap tiles [heap_tile,
// heap_tile + count), for a single batched UpdateTileMappings call.
struct TileRun {
  u32 virtual_tile = 0;
  u32 heap_tile = 0;
  u32 count = 0;

  friend constexpr bool operator==(const TileRun&, const TileRun&) = default;
};

[[nodiscard]] std::vector<TileRun> coalesce_tile_runs(std::span<const TileMapping> mappings);
[[nodiscard]] std::vector<TileRun> coalesce_tile_runs(std::span<const u32> heap_tiles);

// A member laid out in a mixed placed + 64 KiB tiled reservation: `tiled`
// members carry their coalesced 64 KiB virtual-to-heap tile runs (`runs`),
// while `!tiled` members carry their contiguous byte `offset`.
struct TiledOne {
  usize index = 0;
  u64 size = 0;
  u64 alignment = 0;
  usize heap = 0;
  u64 offset = 0;
  bool tiled = false;
  std::vector<TileRun> runs;
};

struct TiledPacking {
  std::vector<TiledOne> ones;
  // Each heap's bytes and alignment.
  std::vector<std::pair<u64, u64>> heaps;
};

struct TiledSharing {
  std::vector<TiledOne> ones;
  std::vector<std::vector<std::array<usize, 2>>> unique_pages;
  std::vector<std::vector<std::pair<u32, std::array<usize, 2>>>> virtual_pages;
  BitMatrix shares;
};

[[nodiscard]] TiledPacking place_all_tiled(TiledSharing sharing, usize heaps_n, Placer placer = Placer::Reference);

template <class SizeOf, class IsTiled>
[[nodiscard]] TiledPacking pack_tiled(std::span<const Span> members, std::span<const Page> pages, usize heaps_n,
                                      SizeOf&& size_of, IsTiled&& is_tiled, Placer placer = Placer::Reference) {
  TiledSharing sharing;
  for (usize index = 0; index < members.size(); ++index) {
    const auto [first, last] = under(pages, members[index].address, members[index].end);
    if (first == last) continue;
    const std::optional<Size> size = size_of(index);
    if (!size) continue;
    const bool member_tiled = static_cast<bool>(is_tiled(index));
    const u64 virtual_limit = (size->size + kPage - 1) / kPage;
    const usize base_page = members[index].address & ~(kPage - 1);
    std::vector<std::array<usize, 2>> uniq;
    std::vector<std::pair<u32, std::array<usize, 2>>> vpages;
    for (usize p = first; p < last; ++p) {
      const auto& phys = pages[p].page;
      bool seen = false;
      for (const auto& existing : uniq) {
        if (existing == phys) {
          seen = true;
          break;
        }
      }
      if (!seen) uniq.push_back(phys);
      if (member_tiled && pages[p].at >= base_page) {
        const u64 v = (pages[p].at - base_page) / kPage;
        if (v < virtual_limit) {
          const u32 vt = static_cast<u32>(v);
          if (!vpages.empty() && vpages.back().first == vt) {
            vpages.back().second = phys;
          } else {
            vpages.emplace_back(vt, phys);
          }
        }
      }
    }
    if (member_tiled && vpages.empty()) continue;
    sharing.ones.push_back(TiledOne{index, size->size, size->alignment, size->heap, 0, member_tiled, {}});
    sharing.unique_pages.push_back(std::move(uniq));
    sharing.virtual_pages.push_back(std::move(vpages));
  }
  sharing.shares = shares_of(sharing.unique_pages);
  return place_all_tiled(std::move(sharing), heaps_n, placer);
}

struct TiledStats {
  u64 tiled_layouts = 0;
  u64 tiled_buffers = 0;
  u64 update_calls = 0;
  u64 coalesced_runs = 0;
  u64 mapped_tiles = 0;
};
[[nodiscard]] TiledStats tiled_stats() noexcept;
// Overrides the device's D3D12_TILED_RESOURCES_TIER in tests (nullopt: query
// the real device; cleared by reset()).
void set_tiled_tier_override(std::optional<u32> tier) noexcept;

// Since the start: layouts made, textures and buffers placed, host copies
// asked for that the layout does not have (made after it) and whose
// description is not the one laid out, layouts put off as the pages could
// not be asked without waiting, heaps refused, placements refused.
inline constexpr usize kLaidOut = 0, kPlacedTextures = 1, kPlacedBuffers = 2, kLate = 3, kUnlike = 4, kBusy = 5,
                       kNoHeap = 6, kRefused = 7, kCounts = 8;
[[nodiscard]] std::array<u64, kCounts> counts() noexcept;
// Of the layout made last: members, the bytes of a host copy each, the
// heaps' bytes.
[[nodiscard]] std::array<u64, 3> last() noexcept;
// No members, no layouts (tests).
void reset();

}  // namespace detail

}  // namespace larp::gpu::poolheap
