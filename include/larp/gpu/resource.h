// Heaps, committed and placed resources, and resource sizes (port of
// larp-gpu resource.rs; its format tables are gpu/formats.h).
//
// Heaps and resources are host memory and a resource's GPU address is its
// CPU address, as on the console; textures also get a host copy (made at
// their first use), and buffers a host copy when a draw reads them
// (`shadow`).
//
// What a resource asks of parts not ported yet (the host device, hostmem,
// texheap, poolheap, formatviews, texevents, descriptor, pieces, shadow,
// texture, copyback, mips, pager) goes through ResourceHooks; with none set
// there is no host, so no texture gets a host copy. The pure state and
// layout helpers of host.rs and barriers.rs it needs are gpu/layouts.h.
//
// Not ported: what the Rust builds only with its `diagnostics` feature (the
// memory line's census, describe_at, the 40-bit address warning, the list
// write notes).
//
// Arithmetic on sizes the title passes wraps where the Rust's release build
// wraps (shift counts are masked likewise).
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "larp/formats/texture.h"
#include "larp/gpu/formats.h"
#include "larp/gpu/object.h"
#include "larp/gpu/pageable.h"

struct ID3D12Device;
struct ID3D12Device10;
struct ID3D12Heap;
struct ID3D12Resource;

namespace larp::gpu::resource {

using formats::ResourceDesc;
using object::Hresult;
using object::Iid;
using object::This;

// A resource description as 14 words (how placed views carry one).
using Words = std::array<u32, 14>;

inline constexpr std::array<Iid, 4> kHeapIids = {
    object::guid(0x6b3b2502, 0x6e51, 0x45b3, {0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3}),
    kPageableIids[0],
    kPageableIids[1],
    kPageableIids[2],
};
inline constexpr std::array<Iid, 4> kResourceIids = {
    object::guid(0x696442be, 0xa72e, 0x4059, {0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad}),
    kPageableIids[0],
    kPageableIids[1],
    kPageableIids[2],
};

struct HeapProperties {
  u32 kind;
  u32 cpu_pages;
  u32 pool;
  u32 creation_nodes;
  u32 visible_nodes;
  friend constexpr bool operator==(const HeapProperties&, const HeapProperties&) = default;
};
struct HeapDesc {
  u64 size;
  HeapProperties properties;
  u64 alignment;
  u32 flags;
};
struct AllocationInfo {
  u64 size;
  u64 alignment;
  friend constexpr bool operator==(const AllocationInfo&, const AllocationInfo&) = default;
};
static_assert(sizeof(HeapProperties) == 20 && sizeof(HeapDesc) == 48 && sizeof(AllocationInfo) == 16);

// The newer description (D3D12_RESOURCE_DESC1, 64 bytes; its layout is
// checked against d3d12.h's in resource_win.cpp): the plain description's
// fields, then the sampler feedback mip region (width, height, depth) where
// the plain one has its 4 bytes of tail padding. The title's pointers to one
// need not be aligned: the entry points read them byte by byte.
//
// Sampler feedback resources (the two DXGI_FORMAT_SAMPLER_FEEDBACK_* formats)
// are refused at every entry point that takes one (u64 max from
// allocation_info2, E_NOTIMPL from create_committed3 and create_at_address),
// so the mip region is never dropped from a resource that needs it.
struct ResourceDesc1 {
  u32 dimension;
  u64 alignment;
  u64 width;
  u32 height;
  u16 depth_or_array_size;
  u16 mip_levels;
  u32 format;
  u32 sample_count;
  u32 sample_quality;
  u32 layout;
  u32 flags;
  u32 mip_region[3];

  [[nodiscard]] constexpr bool is_sampler_feedback() const noexcept {
    // DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE, _MIP_REGION_USED_OPAQUE.
    return format == 189 || format == 190;
  }
  // The plain description of one that is not a sampler feedback resource.
  [[nodiscard]] constexpr ResourceDesc as_desc() const noexcept {
    ResourceDesc d{};
    d.dimension = dimension;
    d.alignment = alignment;
    d.width = width;
    d.height = height;
    d.depth_or_array_size = depth_or_array_size;
    d.mip_levels = mip_levels;
    d.format = format;
    d.sample_count = sample_count;
    d.sample_quality = sample_quality;
    d.layout = layout;
    d.flags = flags;
    return d;
  }
  // With no mip region.
  [[nodiscard]] static constexpr ResourceDesc1 from_desc(const ResourceDesc& d) noexcept {
    return {d.dimension, d.alignment, d.width, d.height, d.depth_or_array_size, d.mip_levels,
            d.format,    d.sample_count, d.sample_quality, d.layout, d.flags, {0, 0, 0}};
  }
};
static_assert(sizeof(ResourceDesc1) == 64 && alignof(ResourceDesc1) == 8 && offsetof(ResourceDesc1, flags) == 48 &&
              offsetof(ResourceDesc1, mip_region) == 52);

// Where one resource goes in allocation_info2's placement.
struct AllocationInfo1 {
  u64 offset;
  u64 alignment;
  u64 size;
  friend constexpr bool operator==(const AllocationInfo1&, const AllocationInfo1&) = default;
};

struct PlacedFootprint {
  u64 offset;
  u32 format;
  u32 width;
  u32 height;
  u32 depth;
  u32 row_pitch;

  // The bytes it spans in a buffer: every row pitched but the last.
  [[nodiscard]] std::optional<u64> bytes() const noexcept;

  // For a read back through a host buffer: this footprint at offset 0 with
  // its rows pitched as the host wants them (multiples of 256 bytes), then
  // the bytes that buffer needs, the bytes of a row, the rows, and the
  // title's own pitch.
  struct HostRows;
  [[nodiscard]] std::optional<HostRows> host_rows() const noexcept;

  friend constexpr bool operator==(const PlacedFootprint&, const PlacedFootprint&) = default;
};
struct PlacedFootprint::HostRows {
  PlacedFootprint host;
  std::array<u64, 4> sizes;
};
static_assert(sizeof(PlacedFootprint) == 32);

// A texture's layout in console memory, as the console's layout library
// gives it: the description's layout field is `0x100 | swizzle mode`, 1
// linear, 0 the library's pick.
[[nodiscard]] std::optional<tex::Texture> texture_layout(const ResourceDesc& desc);

// Bytes and alignment a resource takes: buffers their width (64 KiB
// aligned), textures their console layout (formats it does not know: every
// mip of every array slice and sample, packed, 64 KiB aligned), rounded up
// to the alignment.
[[nodiscard]] std::optional<AllocationInfo> footprint(const ResourceDesc& desc);

// ---- Device methods (slots in device_win.cpp's table) ----

// 0x130: where each subresource goes in an upload buffer, rows 256-byte and
// subresources 512-byte aligned, as on PC. Unknown sizes give the
// documented all-ones values.
void copyable_footprints(This device, const ResourceDesc* desc, u32 first, u32 count, u64 base,
                         PlacedFootprint* layouts, u32* rows, u64* row_sizes, u64* total);
// 0xc8: the footprint of resources placed one after another. Returns a
// 16-byte value, through a hidden first argument. Invalid input gives the
// documented size u64 max.
AllocationInfo* allocation_info(AllocationInfo* out, This device, u32 visible, u32 count, const ResourceDesc* descs);
// 0x360 (ID3D12Device8): allocation_info for newer descriptions, also
// telling where each resource goes.
AllocationInfo* allocation_info2(AllocationInfo* out, This device, u32 visible, u32 count,
                                 const ResourceDesc1* descs, AllocationInfo1* each);
// 0xd0 GetCustomHeapProperties, returning its struct through a hidden first
// argument: what a standard heap type is as a custom heap.
HeapProperties* custom_heap_properties(HeapProperties* out, This device, u32 nodes, u32 kind);
// 0xe0.
Hresult create_heap(This device, const HeapDesc* desc, const Iid* iid, This* out);
// 0xd8 and 0x260.
Hresult create_committed(This device, const HeapProperties* heap, u32 heap_flags, const ResourceDesc* desc,
                         u32 state, const void* clear, const Iid* iid, This* out);
// 0x3f8: the committed resource creation of the enhanced-barrier
// interfaces, (heap, heap flags, desc1, initial layout, clear value,
// protected session, castable format count, castable formats, iid, out).
Hresult create_committed3(This device, const HeapProperties* heap, u32 heap_flags, const ResourceDesc1* desc,
                          u32 layout, const void* clear, This protected_session, u32 castable_count,
                          const u32* castable, const Iid* iid, This* out);
// 0xe8.
Hresult create_placed(This device, This heap, u64 offset, const ResourceDesc* desc, u32 state, const void* clear,
                      const Iid* iid, This* out);
// 0x428: a resource at a virtual address the title mapped itself,
// (address, desc1, initial barrier layout, clear value, iid, out). GPU
// addresses are CPU addresses, so the resource is a view of that memory. At
// a handle (`mips`), an object whose texture is the handle's. A null
// `device` is the layer's own call (texture_at).
Hresult create_at_address(This device, u64 address, const ResourceDesc1* desc, u32 layout, const void* clear,
                          const Iid* iid, This* out);

// ---- Memory ----

// Zeroed host memory standing in for GPU memory.
class Memory {
 public:
  // `size` zeroed bytes aligned to `alignment` (a power of two).
  [[nodiscard]] static std::expected<Memory, Hresult> zeroed(u64 size, u64 alignment);
  // A committed resource's memory: from the title's allocator if the
  // runtime named one, else our own; zeroed either way.
  [[nodiscard]] static std::expected<Memory, Hresult> for_resource(AllocationInfo info, u32 heap_kind);

  Memory(Memory&& other) noexcept;
  Memory& operator=(Memory&& other) noexcept;
  Memory(const Memory&) = delete;
  Memory& operator=(const Memory&) = delete;
  ~Memory();

  [[nodiscard]] u64 address() const noexcept { return reinterpret_cast<u64>(ptr_); }
  [[nodiscard]] u8* data() const noexcept { return ptr_; }
  // Set when the memory came from the title's allocator: its attributes.
  [[nodiscard]] std::optional<u64> attributes() const noexcept { return attributes_; }

 private:
  Memory(u8* ptr, std::optional<u64> attributes) noexcept : ptr_(ptr), attributes_(attributes) {}
  void free() noexcept;
  u8* ptr_ = nullptr;
  std::optional<u64> attributes_;
};

using AllocRoutine = void* (*)(usize size, u64 attributes);
using FreeRoutine = void (*)(void* at, u64 attributes);
// Committed resources get their memory from the title's general allocator,
// as on the console, where titles hook it to place graphics memory
// themselves. The runtime names it before the device exists; the first
// naming stays.
void use_allocator(AllocRoutine alloc, FreeRoutine free);

// ---- Host textures ----

namespace detail {
struct Maker;
void reset_allocator() noexcept;  // tests: use_allocator's naming undone
}  // namespace detail

// The host texture has a single known layout until a barrier splits it.
struct SubresourceLayouts {
  u32 all = 0;
  std::vector<u32> each;

  // As barrier ranges: the whole texture, or each subresource by its index.
  [[nodiscard]] std::vector<std::pair<std::array<u32, 6>, u32>> ranges() const;
  // A barrier leaves the subresources `sub` (a barrier's range) of a texture of `shape` (mips, slices, planes) in
  // `layout`. A count may be u32 max (all that remain): ends are added saturating and clamped to the shape. An index
  // or range outside the shape leaves it alone. A full range restores one shared layout.
  void stated(const std::array<u32, 3>& shape, const std::array<u32, 6>& sub, u32 layout);
};

// A list holds its texture until reset, even if the application releases it first.
class HostTexture {
 public:
  // The host texture (a reference of this object's).
  ID3D12Resource* const texture;

  HostTexture(const HostTexture&) = delete;
  HostTexture& operator=(const HostTexture&) = delete;
  ~HostTexture();

  // The state it rests in, if it is a texture of the layer's own (a depth
  // texture's twins, the texture of a loaded handle): the legacy state it
  // is in whenever no command of a list is using it otherwise.
  [[nodiscard]] std::optional<u32> rest() const noexcept { return rest_; }
  // The layout each of its subresources has after the lists submitted so
  // far, as barrier ranges: the whole texture, or each subresource by its
  // index.
  [[nodiscard]] std::vector<std::pair<std::array<u32, 6>, u32>> layouts() const;
  // A barrier of the title's in a list now submitted leaves the
  // subresources `sub` (a barrier's range) in host layout `layout`.
  void stated(const std::array<u32, 6>& sub, u32 layout);
  // Its mips, array slices (one for a volume) and planes.
  [[nodiscard]] std::array<u32, 3> shape() const noexcept { return shape_; }
  // The bytes the host gives it.
  [[nodiscard]] u64 bytes() const noexcept { return bytes_; }
  // The formats outside its family it was made castable to.
  [[nodiscard]] std::span<const u32> casts() const noexcept { return casts_; }
  // A view in one of its castable formats was made of it: counted once.
  void note_cast_view() noexcept;
  // The host texture's resource flags, as made.
  [[nodiscard]] u32 flags() const noexcept { return flags_; }
  [[nodiscard]] u32 skin_candidate() const noexcept { return skin_candidate_; }
  // Whether its contents come from title memory (the memory line's).
  [[nodiscard]] bool filled() const noexcept { return filled_; }
  // Whether its contents go up at the title's events.
  [[nodiscard]] bool fed() const noexcept { return fed_.load(std::memory_order_relaxed); }
  // Its contents go up at the title's events from now on; whether they did before.
  bool feed() noexcept { return fed_.exchange(true, std::memory_order_relaxed); }

 private:
  friend struct detail::Maker;
  HostTexture(ID3D12Resource* texture, u32 layout);

  using Layouts = SubresourceLayouts;
  mutable std::mutex mu_;
  Layouts layouts_;
  std::array<u32, 3> shape_{};
  u64 bytes_ = 0;
  u32 flags_ = 0;
  u32 skin_candidate_ = 0;
  bool filled_ = false;
  std::atomic<bool> fed_{false};
  std::vector<u32> casts_;
  std::atomic<bool> cast_viewed_{false};
  std::optional<u32> rest_;
};

// The colour twin of a depth texture the title also writes as unordered
// access. The console allows both on one texture; the host gives a depth
// texture no unordered access, so shaders write a colour texture of the
// same size and format family instead. A depth texture with a stencil plane
// gets a twin for each plane.
struct Twin {
  // The colour texture.
  std::shared_ptr<HostTexture> colour;
  // For a depth texture with a stencil plane, `colour` is the twin of that
  // plane (8 bits a texel) and this the buffer the two are copied through
  // (a reference of this object's; else null).
  ID3D12Resource* through = nullptr;
  // The copyable footprints of the stencil plane's mips and slices in
  // `through` (D3D12_PLACED_SUBRESOURCE_FOOTPRINT's layout), asked of the
  // host once, when the twin is made. Empty with no stencil plane.
  std::vector<PlacedFootprint> through_rows;
  // For a depth texture with a stencil plane: the twin of its depth plane.
  std::shared_ptr<HostTexture> plane;

  Twin() = default;
  Twin(const Twin&) = delete;
  Twin& operator=(const Twin&) = delete;
  ~Twin();
};

namespace detail {
// Tests and refdiffs: the host texture of `texture` (the caller's reference taken) in host layout `layout`,
// resting in legacy state `rest` where given (a texture of the layer's own).
[[nodiscard]] std::shared_ptr<HostTexture> texture_for_tests(ID3D12Resource* texture, u32 layout,
                                                            std::optional<u32> rest);
}  // namespace detail

// What a title texture has on the host: its host copy and, for a depth
// texture shaders also write, the colour twin. Empty: no host side.
struct Made {
  std::shared_ptr<HostTexture> host;
  std::shared_ptr<Twin> twin;
  explicit operator bool() const noexcept { return host != nullptr; }
};

// Depth textures the title also asks unordered access for: how many were
// made, and how often such a texture was bound as the depth target, cleared
// as depth, and asked for an unordered access view the host could not give.
inline constinit std::array<std::atomic<u64>, 4> g_depth_unordered{};
// Colour twins alive, depth textures with unordered access left without
// one, and the copies recorded into depth textures and into twins since the
// last frame-rate line.
inline constinit std::array<std::atomic<u64>, 4> g_twins{};
// Depth planes drawn from their twins by the pass since the last frame-rate
// line; and since the start, how often a depth plane's twin lacked what was
// written to the plane.
inline constinit std::array<std::atomic<u64>, 2> g_planes{};
// Host copies of title textures made since the start.
inline constinit std::atomic<u64> g_copies_made{0};
// Host textures alive (the title's and the twins) and the bytes the host
// gives them.
inline constinit std::array<std::atomic<u64>, 2> g_host_textures{};

// ---- Resources, by object ----

// How a title texture came to be, for the texture events' counts.
enum class Creation : u8 {
  Address,     // the title's object at an address of its own (device 0x428)
  Committed,   // a committed resource: memory of ours
  Heap,        // placed in a heap (memory of ours)
  PlacedView,  // made by texture_at for views placed at an object's memory
};

// Whether `self` is one of our resources (a pointer the title hands back).
[[nodiscard]] bool is_resource(This self) noexcept;

// A short-lived reference to the exact registered texture object supplied by
// the title. Its backing memory, including a shared alias, is never a key.
class TextureHold {
 public:
  explicit TextureHold(usize candidate);
  TextureHold(const TextureHold&) = delete;
  TextureHold& operator=(const TextureHold&) = delete;
  ~TextureHold();

  [[nodiscard]] explicit operator bool() const noexcept { return self_ != nullptr; }
  // Drop the hold. True only if a reference outside readback setup remained.
  [[nodiscard]] bool release();

 private:
  This self_ = nullptr;
};

// How `self` (a texture) came to be.
[[nodiscard]] Creation creation(This self);
// Whether `self` takes its contents from the title's texture events.
[[nodiscard]] bool evented(This self);
// Whether `self` is one of the title's own texture objects at an address.
[[nodiscard]] bool addressed(This self);
// Whether `self` is a texture texture_at made for views placed in memory.
[[nodiscard]] bool made_for_views(This self);
// Whether the title fills texture `self` itself: the host neither renders
// to it nor writes it (no target, depth or unordered access flag).
[[nodiscard]] bool title_fills(This self);
// Whether the title asked for both depth and unordered access for `self`.
[[nodiscard]] bool depth_and_unordered(This self);
// The title wrote texture `self`, one the host writes or wrote, by a lock:
// its lock writes are its content events from now on. Whether this is the first.
bool follow_locks(This self);
// Why a lock's write of texture `self` cannot go into its host copy, if it
// cannot: "depth" or "multisampled".
[[nodiscard]] std::optional<std::string_view> lock_excluded(This self);
// Texture `self`'s description as a line names it.
[[nodiscard]] std::string shape(This self);
// Whether the host wrote texture `self` by a copy or resolve.
[[nodiscard]] bool host_wrote(This self);
// The host writes texture `self` by a copy or resolve: whether it had not before.
bool note_host_written(This self);
// A texture's console memory and description; none for buffers and for an
// object at a loaded handle, which has no memory.
[[nodiscard]] std::optional<std::pair<const u8*, ResourceDesc>> texture_memory(This self);
// A buffer's host memory and size; none for textures.
[[nodiscard]] std::optional<std::pair<u8*, u64>> buffer_bytes(This self);

// Whether `self` is a texture whose host copy is not made yet (and may
// still be): a descriptor slot written with a view of it waits.
[[nodiscard]] bool host_waits(This self);
// The host GPU's copy of a title resource, if it has one: made now if this
// is the texture's first use. Asking is a use. Borrowed: the resource holds
// it until the title releases it.
[[nodiscard]] ID3D12Resource* host_resource(This self);
// A title texture's host copy, shared, for a list to hold.
[[nodiscard]] std::shared_ptr<HostTexture> host_copy(This self);
// A title texture's host copy and twin, made now if this is its first use.
[[nodiscard]] Made host_side(This self);
// A title texture's host copy if it is made, without making it.
[[nodiscard]] std::shared_ptr<HostTexture> host_copy_made(This self);
// A statement of the title's said the memory of texture `self` written
// while it had no host copy: if slots wait for its copy, the copy is made
// now. Whether it was. `self` may be gone by now: it is looked up under the
// table's lock, which a texture leaves before it is freed.
bool host_copy_stated(This self);
// The twin's texture, for the unordered access views of `self` (borrowed).
[[nodiscard]] ID3D12Resource* twin_resource(This self);
// The texture of the twin of the depth plane of `self`, a depth texture
// with a stencil plane (borrowed).
[[nodiscard]] ID3D12Resource* twin_plane_resource(This self);
// Whether the host copy of the title texture `self` is in a stand-in
// format (formats::target_format): its texels are not laid out as the title's.
[[nodiscard]] bool stands_in(This self);
// The format a view of a title texture must name when its host copy is
// typeless: the title's own; none if the host copy is typed.
[[nodiscard]] std::optional<u32> view_format(This self);

// ---- Textures by address ----

// For `self`, a texture made for a view the title placed in memory: the
// title texture the host writes that lies in the same memory, if there is
// one of the same size, levels and layers with texels of the same width.
[[nodiscard]] This alias_of(This self);

// Why a shader view placed in the memory of a texture the host writes, in a
// format the pair table casts that texture's format to, is left to the copy.
enum class Left : u8 {
  Shape,        // a shape alias_of would not take either
  NotCastable,  // the texture's host copy is not castable to the format
};
struct Cast {
  This written;
  std::shared_ptr<HostTexture> copy;
};
// For a shader view placed at `address` with the resource description
// `desc`, in `format` (the view's): the title texture the host writes
// there, if the pair table casts its format to `format`. A value: that
// texture and its host copy (made now if it is not), castable to `format`.
// An error: why the view is left to the copy. None: no such pair there.
[[nodiscard]] std::optional<std::expected<Cast, Left>> cast_at(u64 address, const Words& desc, u32 format);

// A title texture whose memory starts at an address (textures_at).
struct AtAddress {
  // The resource; a key only once the lock that found it is let go.
  This resource;
  // Made by texture_at for placed views (else the title's object).
  bool placed;
  ResourceDesc desc;
  // Its host copy if one is made (asking is not a use).
  std::shared_ptr<HostTexture> host;
};
// The textures the title fills whose memory starts at `address`: those
// placed views there are shown through (texture_at, one per description),
// then those it created there itself.
[[nodiscard]] std::vector<AtAddress> textures_at(u64 address);

// The kind of texture object object_at found.
enum class ObjectAt : u8 { HostWritten, Created };
// What title texture object has its memory at `address`, if any: one the
// host writes (target, depth, unordered access) wherever its memory is, or
// one the title created there.
[[nodiscard]] std::optional<ObjectAt> object_at(u64 address);

// The resource for a texture placed at `address` with the resource
// description `desc` (whatever its filler words: placed_desc_key), made on
// first use and kept for the run. Null: a buffer's description, or not made.
//
// With LARP_TEXTURE_AT_CACHE=1 (or on / true / yes; off by default) each
// recording thread keeps what it found by address and key, so that a draw
// repeated neither takes the table's lock nor walks it: the table only
// grows, so what a thread found stays good for the run.
[[nodiscard]] This texture_at(u64 address, const Words& desc);
// How many textures placed in title memory have a resource of ours (never
// released), for the memory lines.
[[nodiscard]] u64 placed_textures();

namespace detail {
// Whether LARP_TEXTURE_AT_CACHE's value (none: not set) turns the per-thread
// cache on: 1, on, true or yes (any case, blanks around ignored).
[[nodiscard]] bool parse_texture_at_cache(std::optional<std::string_view> raw) noexcept;
// The most entries a thread keeps before it starts over.
inline constexpr usize kTextureAtTlsMax = 16'384;
// A thread's bounded cache of texture_at's answers by address and key
// (placed_desc_key's). What is not found is not kept.
class TextureAtCache {
 public:
  explicit TextureAtCache(usize max) : max_(max) {}
  // The entry for (address, key), from `lookup(address, key)` (a This, null
  // for none) where the cache has none.
  template <class Lookup>
  [[nodiscard]] This get_or_insert_with(u64 address, const Words& key, Lookup&& lookup) {
    const Key k{address, key};
    if (const auto it = entries_.find(k); it != entries_.end()) return it->second;
    const This r = lookup(address, key);
    if (r == nullptr) return nullptr;
    if (entries_.size() >= max_) entries_.clear();
    entries_.emplace(k, r);
    return r;
  }
  [[nodiscard]] usize size() const noexcept { return entries_.size(); }

 private:
  using Key = std::pair<u64, Words>;
  struct Hash {
    [[nodiscard]] usize operator()(const Key& k) const noexcept {
      u64 h = k.first * 0x9e37'79b9'7f4a'7c15u;
      for (const u32 w : k.second) h = (h ^ w) * 0x0000'0100'0000'01b3u;
      return static_cast<usize>(h ^ (h >> 32));
    }
  };
  std::unordered_map<Key, This, Hash> entries_;
  usize max_;
};
// The 14 words of the plain description in the 64 bytes at `desc` (which
// need not be aligned): word 1 (the padding after the dimension) and word 13
// (the mip region's width, the plain description's tail padding) are 0, so
// nothing the caller left in them reaches a key.
[[nodiscard]] Words desc1_words(const ResourceDesc1* desc) noexcept;
}  // namespace detail

// ---- Placed descriptions ----

// `desc` (of a texture of `mips` levels) with its levels from `first` on as
// the whole texture. Each skipped level halves width, height and volume
// depth down to 1. Array layers stay in the texture at every level.
[[nodiscard]] Words placed_desc_from(const Words& desc, u32 first, u32 mips) noexcept;
// The console layout of plane 0 of a texture with the description `desc`;
// none for a buffer or a description the layout library does not know.
[[nodiscard]] std::optional<tex::Layout> placed_layout(const Words& desc);
// The host's description of the texture the title describes with `desc`
// (in D3D12_RESOURCE_DESC's layout, which is ResourceDesc's): what its host
// texture is made with.
[[nodiscard]] ResourceDesc host_desc(const ResourceDesc& desc) noexcept;
// host_desc of a description as words; none for a buffer's.
[[nodiscard]] std::optional<ResourceDesc> placed_host_desc(const Words& desc) noexcept;
// A host texture for a texture the title placed in memory, made in the copy
// destination state (a reference of the caller's, or null).
[[nodiscard]] ID3D12Resource* placed_host_texture(const Words& desc);
// The bytes of title memory a texture with the description `desc` takes
// where the title placed it; none for a buffer and for a description
// without a size.
[[nodiscard]] std::optional<u64> placed_bytes(const Words& desc);
// Normalizes a placed resource description for keying: words 1 and 13 are
// struct padding where the title leaves uninitialized stack values.
[[nodiscard]] Words placed_desc_key(const Words& desc) noexcept;
// The bytes of title memory the mips from `first` on of a texture with the
// description `desc` take where the title placed it.
[[nodiscard]] std::optional<u64> placed_bytes_from(const Words& desc, u32 first);
// The first mip a placed texture's view shows (at most 15).
[[nodiscard]] u32 first_mip(std::span<const u32> view) noexcept;

// ---- Hooks into parts not ported yet ----

// The answer to an object asked for at a handle (mips::object_asked).
struct AtHandle {
  enum Kind : u8 {
    Mip,      // a mip handle, or one not known: success with no object
    Loaded,   // a loaded handle: an object whose texture is `texture`, resting in `rest`
    Refused,  // refused (said)
  } kind = Mip;
  // Loaded: the handle's texture (a reference handed to the resource).
  ID3D12Resource* texture = nullptr;
  u32 rest = 0;
};

// formatviews::N, the counters resource.rs moves.
enum class CastCount : u8 { Made, Alive, AliveBytes, AliveViewed, NoCap, Failed, TitleLists };

// The bit every handle of `mips` has set and no address has (mips::HANDLE).
inline constexpr u64 kHandleBit = u64{1} << 62;

// Each is named for the Rust function it stands for; null: the part is not
// there (no host device, nothing waits, nothing is told).
struct ResourceHooks {
  // host.rs
  ID3D12Device* (*host_device)() = nullptr;      // host::host()'s device
  ID3D12Device10* (*host_device10)() = nullptr;  // Host::device10
  // Host::uav_buffer(Pool::Textures, bytes): a reference of the caller's, or null.
  ID3D12Resource* (*host_uav_buffer)(u64 bytes) = nullptr;
  void (*host_note_texture)(const char* what, ID3D12Resource* texture) = nullptr;
  // host::retire: dropped once no running submission may read it (null: at once).
  void (*host_retire)(std::shared_ptr<void> object) = nullptr;
  // hostmem.rs: committed(Pool::Textures, a default heap, resource)
  void (*hostmem_committed)(ID3D12Resource* resource) = nullptr;
  // texheap.rs: texture(host, desc, state): `desc` in D3D12_RESOURCE_DESC's
  // layout; a reference of the caller's, or null.
  ID3D12Resource* (*texheap_texture)(const ResourceDesc* desc, u32 state) = nullptr;
  // poolheap.rs. texture: `desc` in D3D12_RESOURCE_DESC's layout; true with
  // the pool's heap (a reference of the caller's) and the offset in it.
  bool (*poolheap_texture)(usize address, const ResourceDesc* desc, ID3D12Heap** heap, u64* offset) = nullptr;
  bool (*poolheap_hold)(ID3D12Resource* resource, ID3D12Heap* heap) = nullptr;
  void (*poolheap_refused)() = nullptr;
  void (*poolheap_gone)(usize object, usize address) = nullptr;
  // member(object, address, end, desc, casts). `desc` null: a buffer's,
  // poolheap::buffer_desc(buffer_size).
  void (*poolheap_member)(usize object, usize address, usize end, const ResourceDesc* desc, u64 buffer_size,
                          std::span<const u32> casts) = nullptr;
  // formatviews.rs
  bool (*formatviews_pair)(u32 written, u32 read) = nullptr;
  std::vector<u32> (*formatviews_casts_for)(u32 format, u32 flags, u32 samples, std::span<const u32> title) = nullptr;
  bool (*formatviews_casting)() = nullptr;  // casting().is_some()
  void (*formatviews_add)(CastCount n, u64 by) = nullptr;
  void (*formatviews_sub)(CastCount n, u64 by) = nullptr;
  // texevents.rs
  void (*texevents_object_created)(This resource, Creation kind) = nullptr;
  void (*texevents_object_made)(This resource, const std::shared_ptr<HostTexture>& host) = nullptr;
  void (*texevents_object_released)(This resource) = nullptr;
  void (*texevents_object_mapped)(This resource) = nullptr;
  void (*texevents_object_unmapped)(This resource) = nullptr;
  // descriptor.rs
  void (*descriptor_texture_made)(usize resource) = nullptr;
  bool (*descriptor_waits)(usize resource) = nullptr;
  void (*descriptor_forget)(usize resource) = nullptr;
  void (*descriptor_stage_changed)(u64 start, u64 end) = nullptr;  // descriptor::stage::changed
  // pieces.rs
  bool (*pieces_holds)(u64 at, u64 len) = nullptr;
  u64 (*pieces_readable_map)(u64 at, u64 len) = nullptr;  // readable(at, len, Reader::Map)
  // shadow.rs
  void (*shadow_register)(usize resource, u64 start, u64 len) = nullptr;
  void (*shadow_unregister)(usize resource, u64 start) = nullptr;
  // texture.rs
  void (*texture_forget)(usize resource) = nullptr;
  void (*texture_placed_in_host_written)(u64 address, const Words& desc) = nullptr;
  // copyback.rs
  void (*copyback_buffers_forget)(usize resource) = nullptr;
  u8* (*copyback_mapped)(This resource, const void* read, u8** out) = nullptr;  // null: not answered
  // mips.rs (null object_asked: every handle is a mip handle)
  AtHandle (*mips_object_asked)(u64 handle, const Words& desc, u32 layout) = nullptr;
  void (*mips_arena_texture)(u64 address, bool view, const Words& desc) = nullptr;
  void (*mips_object_gone)(u64 handle) = nullptr;
  void (*mips_object_mapped)(u64 handle) = nullptr;
  // pager.rs
  bool (*pager_in_arena)(usize at, usize len) = nullptr;
};
// Set before any resource is made (start-up); not while other threads run
// resource calls.
void set_resource_hooks(const ResourceHooks& hooks) noexcept;
[[nodiscard]] const ResourceHooks& resource_hooks() noexcept;

}  // namespace larp::gpu::resource
