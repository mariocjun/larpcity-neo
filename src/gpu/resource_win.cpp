#include "larp/gpu/resource.h"

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <format>
#include <limits>
#include <map>

#include "larp/core/log.h"
#include "larp/core/prof.h"
#include "larp/gpu/layouts.h"
#include "larp/gpu/skinstat.h"
#include "larp/gpu/residency.h"

namespace larp::gpu::resource {
namespace {

using formats::kBuffer;
using formats::kTexture1d;
using formats::kTexture2d;
using formats::kTexture3d;
using object::Object;

static_assert(sizeof(ResourceDesc) == sizeof(D3D12_RESOURCE_DESC));
static_assert(offsetof(ResourceDesc, format) == offsetof(D3D12_RESOURCE_DESC, Format));
static_assert(offsetof(ResourceDesc, flags) == offsetof(D3D12_RESOURCE_DESC, Flags));
static_assert(sizeof(D3D12_CLEAR_VALUE) == 5 * sizeof(u32));
static_assert(sizeof(Words) == sizeof(ResourceDesc));

constexpr u64 kKib64 = u64{64} << 10;
constexpr u64 kMib4 = u64{4} << 20;
constexpr u64 kMax = std::numeric_limits<u64>::max();

// Bind flags of a description.
constexpr u32 kTarget = 0x1;
constexpr u32 kDepth = 0x2;
constexpr u32 kUnordered = 0x4;
constexpr u32 kDenyShaderResource = 0x8;

ResourceHooks g_hooks;

// ---- Arithmetic as the Rust's ----

std::optional<u64> checked_mul(u64 a, u64 b) noexcept {
  if (a != 0 && b > kMax / a) return std::nullopt;
  return a * b;
}
std::optional<u64> checked_add(u64 a, u64 b) noexcept {
  if (b > kMax - a) return std::nullopt;
  return a + b;
}
// `m` is not 0. Wraps on overflow, as the release build.
u64 next_multiple(u64 v, u64 m) noexcept {
  const u64 r = v % m;
  return r == 0 ? v : v + (m - r);
}
std::optional<u64> checked_next_multiple(u64 v, u64 m) noexcept {
  if (m == 0) return std::nullopt;
  const u64 r = v % m;
  return r == 0 ? std::optional<u64>(v) : checked_add(v, m - r);
}
u64 div_ceil(u64 a, u64 b) noexcept { return a / b + (a % b != 0 ? 1 : 0); }
std::optional<u32> to_u32(u64 v) noexcept {
  if (v > std::numeric_limits<u32>::max()) return std::nullopt;
  return static_cast<u32>(v);
}

ResourceDesc from_words(const Words& w) noexcept {
  ResourceDesc d;
  std::memcpy(&d, w.data(), sizeof d);
  return d;
}
static_assert(sizeof(ResourceDesc1) == sizeof(D3D12_RESOURCE_DESC1) &&
              alignof(ResourceDesc1) == alignof(D3D12_RESOURCE_DESC1) &&
              offsetof(ResourceDesc1, dimension) == offsetof(D3D12_RESOURCE_DESC1, Dimension) &&
              offsetof(ResourceDesc1, alignment) == offsetof(D3D12_RESOURCE_DESC1, Alignment) &&
              offsetof(ResourceDesc1, width) == offsetof(D3D12_RESOURCE_DESC1, Width) &&
              offsetof(ResourceDesc1, height) == offsetof(D3D12_RESOURCE_DESC1, Height) &&
              offsetof(ResourceDesc1, depth_or_array_size) == offsetof(D3D12_RESOURCE_DESC1, DepthOrArraySize) &&
              offsetof(ResourceDesc1, mip_levels) == offsetof(D3D12_RESOURCE_DESC1, MipLevels) &&
              offsetof(ResourceDesc1, format) == offsetof(D3D12_RESOURCE_DESC1, Format) &&
              offsetof(ResourceDesc1, sample_count) == offsetof(D3D12_RESOURCE_DESC1, SampleDesc.Count) &&
              offsetof(ResourceDesc1, sample_quality) == offsetof(D3D12_RESOURCE_DESC1, SampleDesc.Quality) &&
              offsetof(ResourceDesc1, layout) == offsetof(D3D12_RESOURCE_DESC1, Layout) &&
              offsetof(ResourceDesc1, flags) == offsetof(D3D12_RESOURCE_DESC1, Flags) &&
              offsetof(ResourceDesc1, mip_region) == offsetof(D3D12_RESOURCE_DESC1, SamplerFeedbackMipRegion) &&
              sizeof(ResourceDesc1::mip_region) == sizeof(D3D12_MIP_REGION));
static_assert(sizeof(PlacedFootprint) == sizeof(D3D12_PLACED_SUBRESOURCE_FOOTPRINT) &&
              offsetof(PlacedFootprint, row_pitch) == offsetof(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, Footprint.RowPitch));

// The description at `desc`, which need not be aligned.
ResourceDesc1 read_desc1(const ResourceDesc1* desc) noexcept {
  ResourceDesc1 d;
  std::memcpy(&d, desc, sizeof d);
  return d;
}

void warn_sampler_feedback(const ResourceDesc1& d) {
  LARP_LOG(Warn, "gpu", "resource: sampler feedback resources are not supported", log_arg("format", d.format),
           log_arg("width", d.width), log_arg("height", d.height), log_arg("mip_levels", d.mip_levels),
           log_arg("flags", d.flags));
}

D3D12_RESOURCE_DESC plain_desc(const ResourceDesc& d) noexcept {
  D3D12_RESOURCE_DESC p;
  std::memcpy(&p, &d, sizeof p);
  return p;
}

// A reference to a host object, let go at the end of the scope.
template <class T>
struct Com {
  T* p = nullptr;
  Com() = default;
  explicit Com(T* taken) noexcept : p(taken) {}
  Com(Com&& o) noexcept : p(std::exchange(o.p, nullptr)) {}
  Com& operator=(Com&& o) noexcept {
    if (this != &o) {
      reset();
      p = std::exchange(o.p, nullptr);
    }
    return *this;
  }
  Com(const Com&) = delete;
  Com& operator=(const Com&) = delete;
  ~Com() { reset(); }
  void reset() noexcept {
    if (p != nullptr) p->Release();
    p = nullptr;
  }
  [[nodiscard]] T* take() noexcept { return std::exchange(p, nullptr); }
};

// host::name: names a host object where host objects are named.
template <class F>
void host_name(IUnknown* object, F&& text) {
  const auto names_on = object::object_hooks().names_on;
  if (names_on == nullptr || !names_on()) return;
  Com<ID3D12Object> o;
  if (FAILED(object->QueryInterface(__uuidof(ID3D12Object), reinterpret_cast<void**>(&o.p))) || o.p == nullptr) return;
  const std::string s = text();
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
  std::wstring w(static_cast<usize>(std::max(n, 0)), L'\0');
  if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
  o.p->SetName(w.c_str());
}

void note_texture(const char* what, ID3D12Resource* texture) {
  if (g_hooks.host_note_texture != nullptr) g_hooks.host_note_texture(what, texture);
}
void hostmem_committed(ID3D12Resource* texture) {
  if (g_hooks.hostmem_committed != nullptr) g_hooks.hostmem_committed(texture);
}
void cast_add(CastCount n, u64 by) {
  if (g_hooks.formatviews_add != nullptr) g_hooks.formatviews_add(n, by);
}
void cast_sub(CastCount n, u64 by) {
  if (g_hooks.formatviews_sub != nullptr) g_hooks.formatviews_sub(n, by);
}
bool casting() { return g_hooks.formatviews_casting != nullptr && g_hooks.formatviews_casting(); }
std::vector<u32> casts_for(u32 format, u32 flags, u32 samples, std::span<const u32> title) {
  if (g_hooks.formatviews_casts_for == nullptr) return {};
  return g_hooks.formatviews_casts_for(format, flags, samples, title);
}

// A resource description, for a log line.
#define LARP_DESC_ARGS(d)   log_arg("width", (d).width), log_arg("height", (d).height), log_arg("format", (d).format), log_arg("flags", (d).flags)

// ---- Sizes ----

// One subresource's size in an upload buffer: footprint (offset 0), rows
// and bytes per row. Planes of depth-stencil formats are not told apart.
struct Subresource {
  PlacedFootprint footprint;
  u32 rows;
  u64 row_size;
};
std::optional<Subresource> subresource(const ResourceDesc& desc, u32 index) noexcept {
  constexpr u64 kPitch = 256;
  if (desc.dimension == kBuffer) {
    const auto width = to_u32(desc.width);
    if (!width) return std::nullopt;
    const auto pitch = to_u32(next_multiple(desc.width, kPitch));
    if (!pitch) return std::nullopt;
    if (index != 0) return std::nullopt;
    return Subresource{{0, 0, *width, 1, 1, *pitch}, 1, desc.width};
  }
  const u32 mips = formats::mip_count(desc);
  const u32 slices = desc.dimension == kTexture3d ? 1 : std::max<u32>(desc.depth_or_array_size, 1);
  const u32 mip = index % mips;
  const u32 slice = index / mips;
  if (slice >= slices) return std::nullopt;
  const auto el = formats::element(desc.format);
  if (!el) return std::nullopt;
  const auto [element, block] = *el;
  const u64 width = next_multiple(std::max<u64>(desc.width >> (mip & 63), 1), block);
  const u64 height = next_multiple(std::max<u64>(u64{desc.height} >> (mip & 63), 1), block);
  const u32 depth = desc.dimension == kTexture3d ? std::max<u32>(u32{desc.depth_or_array_size} >> (mip & 31), 1) : 1;
  const u64 row_size = width / block * element;
  const auto w = to_u32(width);
  const auto h = to_u32(height);
  const auto pitch = to_u32(next_multiple(row_size, kPitch));
  const auto rows = to_u32(height / block);
  if (!w || !h || !pitch || !rows) return std::nullopt;
  return Subresource{{0, desc.format, *w, *h, depth, *pitch}, *rows, row_size};
}

constexpr PlacedFootprint kNoFootprint = {kMax, 0, 0, 0, 0, 0};

// Resources placed one after another: the whole footprint, telling `each`
// where every resource goes. Unknown sizes (and a description `desc_at` has
// none for: an optional) give u64 max.
template <class Desc, class Each>
AllocationInfo place(u32 count, Desc&& desc_at, Each&& each) {
  AllocationInfo total{0, kKib64};
  for (u32 i = 0; i < count; ++i) {
    const std::optional<ResourceDesc> desc = desc_at(i);
    std::optional<AllocationInfo> one;
    if (desc) {
      one = footprint(*desc);
      if (!one) LARP_LOG(Warn, "gpu", "resource: no size for this resource", LARP_DESC_ARGS(*desc));
    }
    if (!one) {
      each(i, AllocationInfo1{kMax, 0, kMax});
      return {kMax, 0};
    }
    const u64 offset = next_multiple(total.size, one->alignment);
    each(i, AllocationInfo1{offset, one->alignment, one->size});
    total.size = offset + one->size;
    total.alignment = std::max(total.alignment, one->alignment);
  }
  return total;
}

// ---- Memory ----

std::mutex g_allocator_mu;
std::atomic<AllocRoutine> g_alloc{nullptr};
std::atomic<FreeRoutine> g_free{nullptr};

// What Rust's Layout::from_size_align takes: a power of two, and a size that
// rounded up to it stays under isize's most.
bool layout_ok(u64 size, u64 alignment) noexcept {
  constexpr u64 kMost = static_cast<u64>(std::numeric_limits<i64>::max());
  return std::has_single_bit(alignment) && alignment <= kMost && size <= kMost - (alignment - 1);
}

// Zeroed bytes from the process heap (untouched pages of a large block cost
// nothing until used), aligned; the block's start is kept just below.
u8* heap_zeroed(usize size, usize alignment) noexcept {
  alignment = std::max<usize>(alignment, MEMORY_ALLOCATION_ALIGNMENT);
  auto* raw = static_cast<u8*>(HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, size + alignment));
  if (raw == nullptr) return nullptr;
  const uptr at = reinterpret_cast<uptr>(raw);
  u8* aligned = raw + (alignment - (at & (alignment - 1)));
  std::memcpy(aligned - sizeof(u8*), &raw, sizeof raw);
  return aligned;
}
void heap_free(u8* aligned) noexcept {
  u8* raw;
  std::memcpy(&raw, aligned - sizeof(u8*), sizeof raw);
  HeapFree(GetProcessHeap(), 0, raw);
}

// Allocation attributes for resource memory: allocator id, page size (bits
// 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2 (bits
// 24-28) and memory type (bits 29-32: write-combined for GPU-only heaps,
// cacheable for the CPU-visible ones).
// shortcut: the console runtime's own choice of page size and memory type
// is not known; this is the plausible one.
u64 resource_attributes(AllocationInfo info, u32 heap_kind) noexcept {
  constexpr u64 kGraphicsAllocator = u64{128} << 16;
  constexpr u32 kDefaultHeap = 1;
  const u64 pages = info.size >= (u64{2} << 20) ? 2 : 1;
  const u64 memory = heap_kind == kDefaultHeap ? 1 : 3;
  const u64 alignment = static_cast<u64>(std::countr_zero(std::max<u64>(info.alignment, 1)));
  return kGraphicsAllocator | pages << 14 | alignment << 24 | memory << 29;
}

// ---- Objects ----

struct Heap {
  Object header;
  HeapDesc desc;
  Memory memory;
};

// A resource's memory: its own, or a range of a heap it holds a reference
// to, or memory the title mapped itself, or none (an object at a loaded
// handle, whose texture is the handle's; the handle stands where an address
// would be).
struct Backing {
  enum class Kind : u8 { Committed, Placed, Address, Handle } kind;
  std::optional<Memory> memory{};  // Committed
  This heap = nullptr;           // Placed
  u64 offset = 0;                // Placed
  u8* address = nullptr;         // Address
  u64 handle = 0;                // Handle

  static Backing committed(Memory m) {
    Backing b{Kind::Committed};
    b.memory.emplace(std::move(m));
    return b;
  }
  static Backing placed(This heap, u64 offset) {
    Backing b{Kind::Placed};
    b.heap = heap;
    b.offset = offset;
    return b;
  }
  static Backing at_address(u8* at) {
    Backing b{Kind::Address};
    b.address = at;
    return b;
  }
  static Backing at_handle(u64 handle) {
    Backing b{Kind::Handle};
    b.handle = handle;
    return b;
  }
};

// A title texture's host side. The host copy is made when something first
// uses the texture, not when the title creates it (a title creates
// thousands of textures of which a frame's lists name some hundreds).
struct Hosted {
  // The host copy (and twin) once made. Taken out again only when the
  // title releases the resource.
  std::mutex mu;
  Made made;
  // The layout (a D3D12_BARRIER_LAYOUT; for a creation with a legacy state,
  // the layout of that state) and clear value the title created it with.
  u32 layout = 0;
  std::optional<std::array<u32, 5>> clear;
  // The host refused to make it: not tried again.
  std::atomic<bool> refused{false};
  // A texture texture_at made.
  std::atomic<bool> placed{false};
  // Its contents come from the title's events.
  std::atomic<bool> evented{false};
  // The host wrote it by a copy or resolve.
  std::atomic<bool> host_written{false};
  // The title wrote it by a lock although its contents are the host's.
  std::atomic<bool> locked{false};
  // The formats the title's own castable list names (device 0x3f8).
  std::vector<u32> casts;
};

struct Resource {
  Object header;
  ResourceDesc desc;
  HeapProperties heap;
  u32 heap_flags;
  Backing backing;
  Hosted host;

  Resource(const ResourceDesc& d, const HeapProperties& h, u32 flags, Backing&& b);
  ~Resource();
  Resource(const Resource&) = delete;
  Resource& operator=(const Resource&) = delete;

  [[nodiscard]] u8* data() const noexcept {
    switch (backing.kind) {
      case Backing::Kind::Committed: return backing.memory->data();
      // Placement checked the range lies inside the heap.
      case Backing::Kind::Placed: return reinterpret_cast<const Heap*>(backing.heap)->memory.data() + backing.offset;
      case Backing::Kind::Address: return backing.address;
      // Not memory: what the object's GPU address answers.
      default: return reinterpret_cast<u8*>(backing.handle);
    }
  }
};
static_assert(offsetof(Resource, desc) == 16 && offsetof(Resource, heap) == 72 && offsetof(Resource, heap_flags) == 92);
static_assert(offsetof(Heap, desc) == 16);

Resource& res(This self) noexcept { return *reinterpret_cast<Resource*>(const_cast<Object*>(self)); }
usize key(const Resource& r) noexcept { return reinterpret_cast<usize>(&r); }
This as_this(usize at) noexcept { return reinterpret_cast<This>(at); }

// Every title texture alive (not buffers), by address; the title textures
// the host renders to or writes, by the address of their memory; texture
// objects the title created at an address of its own, by address; textures
// the title placed in its own memory and views without a resource object,
// by address and description (kept for the run); and the placed textures
// asked for with filler words set, as asked. A texture leaves the first
// three before it is freed.
struct Tables {
  std::mutex textures_mu;
  // Object address -> temporary readback holds. These references keep the
  // object alive during setup but cannot own the CPU pointer afterwards.
  std::map<usize, u32> textures;
  std::mutex targets_mu;
  std::map<u64, usize> targets_at;
  std::mutex addressed_mu;
  std::map<u64, std::vector<usize>> addressed;
  std::mutex placed_mu;
  std::map<std::pair<u64, Words>, usize> placed;
};
Tables& tables() {
  static Tables* const t = new Tables;
  return *t;
}

// The resources of the placed textures at `address`, every description.
std::vector<usize> placed_at(u64 address) {
  Tables& t = tables();
  std::vector<usize> found;
  std::lock_guard lock(t.placed_mu);
  for (auto it = t.placed.lower_bound({address, Words{}}); it != t.placed.end() && it->first.first == address; ++it)
    found.push_back(it->second);
  return found;
}

// Whether a texture described by `desc` takes its contents from title
// memory: one the host neither renders to nor writes.
bool fills(const ResourceDesc& desc) noexcept {
  return desc.dimension != kBuffer && (desc.flags & (kTarget | kDepth | kUnordered)) == 0;
}

// Whether `d` describes a texture of a counted level chain and layers and
// one sample (a level count of 0 asks for a full chain: not counted here).
bool one_texture(const ResourceDesc& d) noexcept {
  return d.dimension != kBuffer && d.mip_levels >= 1 && d.depth_or_array_size >= 1 && d.sample_count <= 1;
}

// Whether a texture the host writes, described by `written`, and a view's
// texture placed in its memory, described by `read`, have the same
// dimension, size, levels and layers and uncompressed texels of one width.
bool same_shape(const ResourceDesc& written, const ResourceDesc& read) noexcept {
  if (!(one_texture(written) && written.dimension == read.dimension && written.width == read.width &&
        written.height == read.height && written.mip_levels == read.mip_levels &&
        written.depth_or_array_size == read.depth_or_array_size && (written.flags & kDepth) == 0 &&
        formats::target_format(written.format) == written.format))
    return false;
  const auto e = formats::element(written.format);
  return e && e->second == 1 && e == formats::element(read.format);
}

// Whether placed texture `placed` lies within `size` bytes of its start.
bool within(This placed, u64 size) {
  const auto f = footprint(res(placed).desc);
  return f && f->size <= size;
}

// What object_at says for `address` may be another answer from now on: a
// staged view of a placed texture there is made again at its next use.
void object_changed(u64 address) {
  if (g_hooks.descriptor_stage_changed != nullptr) g_hooks.descriptor_stage_changed(address, address + 1);
}

// ---- The host side ----

// The bytes the host allocates for a texture described by `desc`.
u64 host_bytes(const D3D12_RESOURCE_DESC& desc) {
  ID3D12Device* const device = g_hooks.host_device != nullptr ? g_hooks.host_device() : nullptr;
  if (device == nullptr) return 0;
  return device->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
}

// The mips, array slices (one for a volume) and planes of host texture
// `texture`, of description `desc`.
std::array<u32, 3> shape_of(ID3D12Resource* texture, const D3D12_RESOURCE_DESC& desc) {
  D3D12_FEATURE_DATA_FORMAT_INFO info{desc.Format, 1};
  Com<ID3D12Device> device;
  if (SUCCEEDED(texture->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(&device.p))) &&
      device.p != nullptr) {
    if (FAILED(device.p->CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, &info, sizeof info))) info.PlaneCount = 1;
  }
  const u32 slices = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1 : u32{desc.DepthOrArraySize};
  return {std::max<u32>(desc.MipLevels, 1), std::max<u32>(slices, 1), std::max<u32>(info.PlaneCount, 1)};
}

}  // namespace

namespace detail {
struct Maker {
  // The host copy of a title texture, made in host layout `layout`. Takes
  // the caller's reference to `texture`.
  static std::shared_ptr<HostTexture> make(ID3D12Resource* texture, u32 layout) {
    return std::shared_ptr<HostTexture>(new HostTexture(texture, layout));
  }
  // A texture of the layer's own that rests in legacy state `rest`.
  static std::shared_ptr<HostTexture> own(ID3D12Resource* texture, u32 rest) {
    auto t = make(texture, barriers::kLayoutCommon);
    t->rest_ = rest;
    return t;
  }
  // The host copy of a resource object at a loaded handle: the handle's own
  // texture, which rests in `rest`. Its bytes on the card are counted with
  // the handle's texture (`texevents`), not here.
  static std::shared_ptr<HostTexture> at_handle(ID3D12Resource* texture, u32 rest) {
    auto t = own(texture, rest);
    g_host_textures[1].fetch_sub(t->bytes_, std::memory_order_relaxed);
    t->bytes_ = 0;
    return t;
  }
  static void set_filled(HostTexture& t, bool filled) { t.filled_ = filled; }
  static void set_casts(HostTexture& t, std::vector<u32> casts) { t.casts_ = std::move(casts); }
};
std::shared_ptr<HostTexture> texture_for_tests(ID3D12Resource* texture, u32 layout, std::optional<u32> rest) {
  return rest ? Maker::own(texture, *rest) : Maker::make(texture, layout);
}
void reset_allocator() noexcept {
  std::lock_guard lock(g_allocator_mu);
  g_alloc.store(nullptr, std::memory_order_release);
  g_free.store(nullptr, std::memory_order_release);
}
}  // namespace detail

namespace {

using detail::Maker;

// The host's description of the texture the title describes with `desc`,
// the clear value in the host's formats.
struct HostMade {
  Com<ID3D12Resource> texture;
  std::vector<u32> casts;
};

// A host texture like the title's: same description, in GPU memory, without
// the console's layout and flags. With the formats outside its family it is
// castable to (`title`: the title's own castable list, null for a texture
// that is never castable: one made for views placed in memory). A title
// texture's is made through ID3D12Device10 in host layout `state`, with
// that list where the host casts, and without it (and none) where it does
// not or refuses it; one made for views placed in memory is the layer's
// own, placed in a heap in legacy state `state`. `at`: the address of a
// title's object at an address (0: none): one in the alias pool is placed
// in the pool's heap where its host copies share memory, else and
// otherwise committed.
std::optional<HostMade> host_texture(const ResourceDesc& desc, u32 state, const void* clear,
                                     const std::vector<u32>* title, usize at) {
  if (desc.dimension == kBuffer) return std::nullopt;
  if (g_hooks.host_device == nullptr || g_hooks.host_device() == nullptr) return std::nullopt;
  const ResourceDesc d = host_desc(desc);
  if ((desc.flags & kDepth) != 0 && (desc.flags & kUnordered) != 0)
    g_depth_unordered[0].fetch_add(1, std::memory_order_relaxed);
  // The clear value names the format too: format, then color or depth and
  // stencil (5 words).
  std::optional<D3D12_CLEAR_VALUE> clear_value;
  if (clear != nullptr) {
    std::array<u32, 5> value;
    std::memcpy(value.data(), clear, sizeof value);
    value[0] = formats::pc_format(value[0]);
    if ((d.flags & (kTarget | kUnordered)) != 0) value[0] = formats::target_format(value[0]);
    std::memcpy(&clear_value.emplace(), value.data(), sizeof value);
  }
  const D3D12_CLEAR_VALUE* const clear_ptr = clear_value ? &*clear_value : nullptr;
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  // For host::note_texture: a title's texture object, or one made for a
  // texture the title placed in memory itself.
  const char* const what = title != nullptr ? "texture" : "placed texture";
  const auto name = [&](ID3D12Resource* t, bool castable) {
    host_name(t, [&] {
      return std::format("texture {}x{} f{} flags {:#x}{}", d.width, d.height, d.format, d.flags,
                         castable ? " castable" : "");
    });
  };
  // A texture the title placed (placed_host_texture): a piece of a heap
  // that stays (`texheap`), not a committed texture of its own, which the
  // title's streaming would make by the thousand a second.
  if (title == nullptr) {
    LARP_ZONE("host texture: placed in a heap");
    const u32 legal = host_states::legal_for(d.flags, host_states::texture_state(state));
    if (g_hooks.texheap_texture == nullptr) return std::nullopt;
    Com<ID3D12Resource> texture(g_hooks.texheap_texture(&d, legal));
    if (texture.p == nullptr) return std::nullopt;
    name(texture.p, false);
    note_texture(what, texture.p);
    return HostMade{std::move(texture), {}};
  }
  ID3D12Device10* const device = g_hooks.host_device10 != nullptr ? g_hooks.host_device10() : nullptr;
  if (device == nullptr) return std::nullopt;
  std::vector<u32> casts = casts_for(d.format, d.flags, d.sample_count, *title);
  if (!casts.empty() && !casting()) {
    cast_add(CastCount::NoCap, 1);
    casts.clear();
  }
  const D3D12_RESOURCE_DESC plain = plain_desc(d);
  D3D12_RESOURCE_DESC1 desc1{};
  desc1.Dimension = plain.Dimension;
  desc1.Alignment = plain.Alignment;
  desc1.Width = plain.Width;
  desc1.Height = plain.Height;
  desc1.DepthOrArraySize = plain.DepthOrArraySize;
  desc1.MipLevels = plain.MipLevels;
  desc1.Format = plain.Format;
  desc1.SampleDesc = plain.SampleDesc;
  desc1.Layout = plain.Layout;
  desc1.Flags = plain.Flags;
  bool pooled = false;
  Com<ID3D12Heap> pool_heap;
  u64 pool_offset = 0;
  const bool in_pool = at != 0 && g_hooks.poolheap_texture != nullptr &&
                       g_hooks.poolheap_texture(at, &d, &pool_heap.p, &pool_offset) && pool_heap.p != nullptr;
  HRESULT error = S_OK;
  const auto make = [&](const std::vector<u32>& with) -> Com<ID3D12Resource> {
    std::vector<DXGI_FORMAT> formats_;
    formats_.reserve(with.size());
    for (const u32 f : with) formats_.push_back(static_cast<DXGI_FORMAT>(f));
    const DXGI_FORMAT* const castable = formats_.empty() ? nullptr : formats_.data();
    const u32 count = static_cast<u32>(formats_.size());
    Com<ID3D12Resource> texture;
    if (in_pool) {
      LARP_ZONE("host texture: CreatePlacedResource2");
      // In a live heap at an offset of its layout's.
      const HRESULT made = device->CreatePlacedResource2(pool_heap.p, pool_offset, &desc1,
                                                         static_cast<D3D12_BARRIER_LAYOUT>(state), clear_ptr, count,
                                                         castable, __uuidof(ID3D12Resource),
                                                         reinterpret_cast<void**>(&texture.p));
      if (SUCCEEDED(made) && texture.p != nullptr && g_hooks.poolheap_hold != nullptr &&
          g_hooks.poolheap_hold(texture.p, pool_heap.p)) {
        pooled = true;
        error = S_OK;
        return texture;
      }
      texture.reset();
      if (g_hooks.poolheap_refused != nullptr) g_hooks.poolheap_refused();
      LARP_LOG_ONCE(Warn, "gpu",
                    "resource: a texture of the alias pool could not be placed in the pool's heap: committed "
                    "instead (said once; counted)",
                    log_arg("error", static_cast<u32>(made)), LARP_DESC_ARGS(d), log_arg("offset", pool_offset));
    }
    LARP_ZONE("host texture: CreateCommittedResource3");
    // A description of the host's layout, a clear value of the same (format,
    // then color or depth and stencil), the formats as many as given.
    error = device->CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &desc1,
                                             static_cast<D3D12_BARRIER_LAYOUT>(state), clear_ptr, nullptr, count,
                                             castable, __uuidof(ID3D12Resource),
                                             reinterpret_cast<void**>(&texture.p));
    if (FAILED(error)) texture.reset();
    return texture;
  };
  Com<ID3D12Resource> made = make(casts);
  if (!casts.empty() && made.p == nullptr) {
    cast_add(CastCount::Failed, 1);
    LARP_LOG_ONCE(Warn, "gpu",
                  "format views: the host refused a castable texture; made without the list, its views in another "
                  "format copied into (said once; counted)",
                  log_arg("error", static_cast<u32>(error)), LARP_DESC_ARGS(d));
    casts.clear();
    made = make(casts);
  }
  if (made.p == nullptr) {
    LARP_LOG(Warn, "gpu", "resource: no host texture", log_arg("error", static_cast<u32>(error)), LARP_DESC_ARGS(d),
             log_arg("layout", state));
    return std::nullopt;
  }
  // (One placed in the alias pool's heap is counted with the heap.)
  if (!pooled) {
    hostmem_committed(made.p);
    if (const auto priority = residency::for_texture_flags(d.flags))
      residency::set_resource(g_hooks.host_device(), made.p, *priority);
  }
  name(made.p, !casts.empty());
  note_texture(what, made.p);
  return HostMade{std::move(made), std::move(casts)};
}

// The colour twin for a texture described by `desc` whose host copy is
// `depth`, if the title asks for depth and unordered access both and the
// host can copy between the two: the same size, mips and slices in the
// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit), or
// R8 for the stencil plane of a format that has one, with unordered access
// only. A format with a stencil plane gets a twin for its depth plane too,
// R16 for the console's 16-bit depth-stencil formats and R32 otherwise.
// Without a twin such views stay null.
std::shared_ptr<Twin> twin_texture(const ResourceDesc& desc, ID3D12Resource* depth) {
  constexpr u32 kDepthAndUnordered = kDepth | kUnordered;
  constexpr u32 kUnorderedAccess = 0x8;
  // R32 and R16 typeless: the families of the depth formats of one plane.
  constexpr u32 kOnePlane[2] = {39, 53};
  if (desc.dimension == kBuffer || (desc.flags & kDepthAndUnordered) != kDepthAndUnordered) return nullptr;
  // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin is
  // R8 typeless.
  constexpr u32 kWithStencil[2] = {19, 44};
  constexpr u32 kR8Typeless = 60;
  const u32 typeless = formats::family(formats::pc_format(desc.format));
  const bool stencil = typeless == kWithStencil[0] || typeless == kWithStencil[1];
  if (!(stencil || typeless == kOnePlane[0] || typeless == kOnePlane[1]) || desc.sample_count > 1) {
    g_twins[1].fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  }
  ID3D12Device* const device = g_hooks.host_device != nullptr ? g_hooks.host_device() : nullptr;
  if (device == nullptr) return nullptr;
  ResourceDesc d = desc;
  d.layout = 0;
  d.alignment = 0;
  d.flags = kUnordered;
  d.format = stencil ? kR8Typeless : typeless;
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  const auto create = [&](const char* failed) {
    Com<ID3D12Resource> texture;
    const D3D12_RESOURCE_DESC plain = plain_desc(d);
    const HRESULT made = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &plain,
                                                         static_cast<D3D12_RESOURCE_STATES>(kUnorderedAccess),
                                                         nullptr, __uuidof(ID3D12Resource),
                                                         reinterpret_cast<void**>(&texture.p));
    if (FAILED(made)) {
      texture.reset();
      LARP_LOG(Warn, "gpu", "resource: no twin for a depth texture", log_arg("which", std::string_view(failed)),
               log_arg("error", static_cast<u32>(made)), LARP_DESC_ARGS(d));
    }
    return texture;
  };
  Com<ID3D12Resource> texture = create("the colour twin");
  if (texture.p == nullptr) {
    g_twins[1].fetch_add(1, std::memory_order_relaxed);
    return nullptr;
  }
  hostmem_committed(texture.p);
  residency::set_resource(device, texture.p, residency::Priority::Critical);
  host_name(texture.p, [&] { return std::format("depth twin {}x{} f{}", d.width, d.height, d.format); });
  note_texture("depth twin", texture.p);
  // The buffer a stencil plane and its twin are copied through: as big as
  // the plane's mips and slices laid out for a copy (they follow the depth
  // plane's in the texture's subresources).
  Com<ID3D12Resource> through;
  std::vector<PlacedFootprint> through_rows;
  if (stencil) {
    const D3D12_RESOURCE_DESC of = depth->GetDesc();
    const u32 planes = u32{of.MipLevels} * u32{of.DepthOrArraySize};
    through_rows.assign(planes, PlacedFootprint{});
    u64 bytes = 0;
    device->GetCopyableFootprints(&of, planes, planes, 0,
                                  reinterpret_cast<D3D12_PLACED_SUBRESOURCE_FOOTPRINT*>(through_rows.data()), nullptr,
                                  nullptr, &bytes);
    through.p = g_hooks.host_uav_buffer != nullptr ? g_hooks.host_uav_buffer(bytes) : nullptr;
    if (through.p == nullptr) {
      g_twins[1].fetch_add(1, std::memory_order_relaxed);
      return nullptr;
    }
  }
  // The twin of the depth plane of a format with a stencil plane: R16
  // typeless (53) for the console's 16-bit depth-stencil formats (118 to
  // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
  std::shared_ptr<HostTexture> plane;
  if (stencil) {
    d.format = (desc.format >= 118 && desc.format <= 120) ? 53 : 39;
    Com<ID3D12Resource> p = create("the depth plane's twin");
    if (p.p != nullptr) {
      hostmem_committed(p.p);
      residency::set_resource(device, p.p, residency::Priority::Critical);
      host_name(p.p, [&] { return std::format("depth plane twin {}x{} f{}", d.width, d.height, d.format); });
      plane = Maker::own(p.take(), kUnorderedAccess);
    }
  }
  g_twins[0].fetch_add(1, std::memory_order_relaxed);
  auto twin = std::make_shared<Twin>();
  twin->colour = Maker::own(texture.take(), kUnorderedAccess);
  twin->through = through.take();
  twin->through_rows = std::move(through_rows);
  twin->plane = std::move(plane);
  return twin;
}

// The host side of title texture `self`: made now if it is not there and
// `make` says so. Empty for buffers and for textures the host refuses.
Made hosted(This self, bool make) {
  Resource& r = res(self);
  if (r.desc.dimension == kBuffer) return {};
  std::lock_guard lock(r.host.mu);
  if (!r.host.made) {
    if (!make || r.host.refused.load(std::memory_order_relaxed)) return {};
    const void* const clear = r.host.clear ? r.host.clear->data() : nullptr;
    // In the layout the title created it with, as the host has that layout
    // (`barriers`): the title's barriers of it start there.
    const u32 layout = barriers::made_in(r.host.layout, (r.desc.flags & 6) == 6);
    // A title's object at an address may be a member of the alias pool,
    // placed in its heap (`poolheap`).
    const usize at = r.backing.kind == Backing::Kind::Address && !r.host.placed.load(std::memory_order_relaxed)
                         ? reinterpret_cast<usize>(r.backing.address)
                         : 0;
    auto made = host_texture(r.desc, layout, clear, &r.host.casts, at);
    if (!made) {
      r.host.refused.store(true, std::memory_order_relaxed);
      return {};
    }
    // Over the name host_texture gave it: the title's object, and the name
    // the title gave that, for a report of a fault on the card.
    host_name(made->texture.p, [&] {
      const auto named = object::title_name(self);
      return std::format("title texture {:#x} {}x{} f{} flags {:#x}{}", reinterpret_cast<uptr>(self), r.desc.width,
                         r.desc.height, r.desc.format, r.desc.flags, named ? " \"" + *named + "\"" : std::string());
    });
    std::shared_ptr<Twin> twin = twin_texture(r.desc, made->texture.p);
    // One line per depth texture with unordered access: its address is the
    // one target dumps and the captured frame's list of commands name.
    if ((r.desc.flags & 6) == 6)
      LARP_LOG(Debug, "gpu", "depth textures: one with unordered access made",
               log_arg("resource", static_cast<const void*>(self)), log_arg("width", r.desc.width),
               log_arg("height", r.desc.height), log_arg("format", r.desc.format), log_arg("twin", twin != nullptr));
    std::shared_ptr<HostTexture> host = Maker::make(made->texture.take(), layout);
    Maker::set_filled(*host, fills(r.desc));
    if (!made->casts.empty()) {
      cast_add(CastCount::Made, 1);
      cast_add(CastCount::Alive, 1);
      cast_add(CastCount::AliveBytes, host->bytes());
      Maker::set_casts(*host, std::move(made->casts));
    }
    g_copies_made.fetch_add(1, std::memory_order_relaxed);
    // A texture of the title's events: filled whole from title memory now
    // (what its last event left there), ahead of the next submission, and
    // fed from then on. Under the lock: a thread that asks for the host
    // copy finds it fed once its upload is queued. So is one the host
    // writes that the title wrote by a lock.
    if ((r.host.evented.load(std::memory_order_relaxed) || r.host.locked.load(std::memory_order_relaxed)) &&
        g_hooks.texevents_object_made != nullptr)
      g_hooks.texevents_object_made(self, host);
    r.host.made = Made{std::move(host), std::move(twin)};
    // Slots the title wrote with views of it while it had no host copy are
    // made before the next submission runs.
    if (g_hooks.descriptor_texture_made != nullptr) g_hooks.descriptor_texture_made(reinterpret_cast<usize>(self));
  }
  return r.host.made;
}

// ---- Creation ----

constexpr HeapProperties kDefaultHeap = {1, 0, 0, 1, 1};

u32 heap_release(This self) { return object::release_owned<Heap>(self); }
u32 resource_release(This self) { return object::release_owned<Resource>(self); }

// A resource of the layer's, not yet in any table and not handed out.
Resource* new_resource(const ResourceDesc& desc, const HeapProperties& heap, u32 heap_flags, Backing&& backing,
                       u32 layout, const void* clear, std::span<const u32> casts) {
  auto* r = new Resource(desc, heap, heap_flags, std::move(backing));
  r->host.layout = layout;
  // The title passes a whole clear value (the format, then color or depth
  // and stencil: 5 words) or null.
  if (clear != nullptr) std::memcpy(r->host.clear.emplace().data(), clear, 5 * sizeof(u32));
  r->host.casts.assign(casts.begin(), casts.end());
  return r;
}

// The creation methods' own arguments, passed on.
Hresult hand_out_resource(const ResourceDesc& desc, const HeapProperties& heap, u32 heap_flags, Backing&& backing,
                          u32 state, const void* clear, std::span<const u32> casts, const Iid* iid, This* out) {
  Resource* const resource = new_resource(desc, heap, heap_flags, std::move(backing), state, clear, casts);
  const usize at = key(*resource);
  const u64 data = reinterpret_cast<u64>(resource->data());
  // The host copy waits for the texture's first use (Hosted).
  if (desc.dimension != kBuffer) {
    Tables& t = tables();
    {
      std::lock_guard lock(t.textures_mu);
      t.textures.try_emplace(at, 0u);
    }
    if (!fills(desc)) {
      {
        std::lock_guard lock(t.targets_mu);
        t.targets_at[data] = at;
      }
      object_changed(data);
    }
  }
  // A buffer at a piece's address (`pieces`) is no title buffer: binds
  // there are the piece's buffer's.
  if (desc.dimension == kBuffer && !(g_hooks.pieces_holds != nullptr && g_hooks.pieces_holds(data, desc.width)) &&
      g_hooks.shadow_register != nullptr)
    g_hooks.shadow_register(at, data, desc.width);
  return object::hand_out(object::kResource, resource, iid, kResourceIids, out);
}

// A texture object the title fills was created (`kind`): its contents come
// from the title's texture events from now on. The textures texture_at made
// for placed views at the memory of the title's own object take theirs from
// the same events: the creation is the first, so those with a host copy are
// filled now.
void evented_from_creation(This self, Creation kind) {
  if (self == nullptr) return;
  Resource& r = res(self);
  if (r.desc.dimension == kBuffer) return;
  if (g_hooks.texevents_object_created != nullptr) g_hooks.texevents_object_created(self, kind);
  if (!fills(r.desc)) return;
  r.host.evented.store(true, std::memory_order_relaxed);
  if (kind != Creation::Address) return;
  const u64 address = reinterpret_cast<u64>(r.data());
  const auto f = footprint(r.desc);
  const u64 size = f ? f->size : 0;
  for (const usize p : placed_at(address)) {
    const This placed = as_this(p);
    if (!within(placed, size)) continue;
    res(placed).host.evented.store(true, std::memory_order_relaxed);
    if (const auto host = host_copy_made(placed); host && g_hooks.texevents_object_made != nullptr)
      g_hooks.texevents_object_made(placed, host);
  }
}

// create_committed with the title's castable formats (`casts`), a texture
// in `layout` (a D3D12_BARRIER_LAYOUT).
Hresult committed(const HeapProperties* heap, u32 heap_flags, const ResourceDesc* pdesc, u32 layout,
                  const void* clear, std::span<const u32> casts, const Iid* iid, This* out) {
  if (heap == nullptr || pdesc == nullptr) return object::kInvalidArg;
  const HeapProperties properties = *heap;
  const ResourceDesc desc = *pdesc;
  const auto info = footprint(desc);
  if (!info) {
    LARP_LOG(Warn, "gpu", "resource: no size for this resource", LARP_DESC_ARGS(desc));
    return object::kInvalidArg;
  }
  LARP_LOG(Trace, "gpu", "resource: committed resource", log_arg("dimension", desc.dimension),
           log_arg("size", info->size), log_arg("heap", properties.kind));
  auto memory = Memory::for_resource(*info, properties.kind);
  if (!memory) return memory.error();
  const Hresult made = hand_out_resource(desc, properties, heap_flags, Backing::committed(std::move(*memory)), layout,
                                         clear, casts, iid, out);
  // On success the title's out pointer holds the resource.
  if (made == object::kOk) evented_from_creation(*out, Creation::Committed);
  return made;
}

// create_at_address at a handle (`mips`).
//
// A mip handle: the title asks for an object at the texture's memory for a
// class that is always in place. Such a texture has no resource object,
// like every other mip texture: the title's paths to one test for it.
// Success, with none.
//
// A loaded handle: a resource object whose host copy is the handle's own
// texture, so the title's lists use it (copies, barriers, the states its
// uses need) as any object's. It has no memory: nothing reads or uploads
// one for it (texture_memory has none; it counts as written by the host, so
// no sweep takes it), and its GPU address is the handle. The handle's
// texture is the layer's own (HostTexture::rest): the title's barriers of
// the object are not passed to it.
Hresult at_handle(u64 handle, const ResourceDesc& desc, const Words& words, u32 layout, const void* clear,
                  const Iid* iid, This* out) {
  const AtHandle asked =
      g_hooks.mips_object_asked != nullptr ? g_hooks.mips_object_asked(handle, words, layout) : AtHandle{};
  if (asked.kind == AtHandle::Refused) return object::kOutOfMemory;
  if (asked.kind == AtHandle::Mip || asked.texture == nullptr) {
    if (out != nullptr) *out = nullptr;
    return object::kOk;
  }
  constexpr u32 kCommon = 0;
  Resource* const resource = new_resource(desc, kDefaultHeap, 0, Backing::at_handle(handle), kCommon, clear, {});
  resource->host.made = Made{Maker::at_handle(asked.texture, asked.rest), nullptr};
  resource->host.host_written.store(true, std::memory_order_relaxed);
  // (Refused, the object is dropped here, and names the handle no more.)
  return object::hand_out(object::kResource, resource, iid, kResourceIids, out);
}

// ---- Object methods ----

Hresult heap_query(This self, const Iid* iid, This* out) {
  return object::answer(object::kHeap, iid, object::is(iid, kHeapIids) ? self : nullptr, out);
}
void heap_desc(This self, HeapDesc* out) {
  if (out != nullptr) *out = reinterpret_cast<const Heap*>(self)->desc;
}

Hresult resource_query(This self, const Iid* iid, This* out) {
  return object::answer(object::kResource, iid, object::is(iid, kResourceIids) ? self : nullptr, out);
}

// Memory is always mapped (subresources are not told apart yet); a null
// `out` only asks for residency.
Hresult map(This self, u32, const void* read, u8** out) {
  Resource& r = res(self);
  // An object at a loaded handle has no memory: the title's use of the
  // pointer faults at the instruction that names the reader (said by
  // `mips` first, counted).
  if (r.backing.kind == Backing::Kind::Handle) {
    if (g_hooks.mips_object_mapped != nullptr) g_hooks.mips_object_mapped(r.backing.handle);
    if (out != nullptr) *out = reinterpret_cast<u8*>(r.backing.handle);
    return object::kOk;
  }
  if (out != nullptr) {
    // A buffer at a piece's address (`pieces`): its system copy.
    u8* data = r.data();
    const u64 at = reinterpret_cast<u64>(data);
    if (r.desc.dimension == kBuffer && g_hooks.pieces_holds != nullptr && g_hooks.pieces_holds(at, 1) &&
        g_hooks.pieces_readable_map != nullptr)
      data = reinterpret_cast<u8*>(g_hooks.pieces_readable_map(at, r.desc.width));
    *out = data;
    if (r.desc.dimension != kBuffer) {
      // A texture's map opens (its Unmap is the event, `texevents`).
      if (g_hooks.texevents_object_mapped != nullptr) g_hooks.texevents_object_mapped(self);
      // A read lock of a texture the GPU writes: answered with its
      // readback buffer (`copyback::mapped`).
      if (g_hooks.copyback_mapped != nullptr)
        if (u8* const buffer = g_hooks.copyback_mapped(self, read, out)) *out = buffer;
    }
  }
  return object::kOk;
}

// A texture's Unmap after a lock that may have written it is the title's
// statement that its memory holds new contents (`texevents`); the written
// range is not used (the title passes none for textures).
void unmap(This self, u32, const void*) {
  const Resource& r = res(self);
  if (r.desc.dimension != kBuffer && r.backing.kind != Backing::Kind::Handle &&
      g_hooks.texevents_object_unmapped != nullptr)
    g_hooks.texevents_object_unmapped(self);
}

void resource_desc(This self, ResourceDesc* out) {
  if (out != nullptr) *out = res(self).desc;
}

// (An object at a loaded handle answers with the handle: no title code left
// standing asks a loaded texture's object for it, and one not found faults
// on the value.)
u64 gpu_address(This self) { return reinterpret_cast<u64>(res(self).data()); }

Hresult heap_properties(This self, HeapProperties* properties, u32* flags) {
  const Resource& r = res(self);
  if (properties != nullptr) *properties = r.heap;
  if (flags != nullptr) *flags = r.heap_flags;
  return object::kOk;
}

template <class F>
object::Fn fn(F f) {
  return reinterpret_cast<object::Fn>(f);
}

// IUnknown 3, object 4, device child 1, heap 1.
const auto kHeapFunctions = [] {
  auto f = object::d3d12_object(object::missing_table<object::kHeap, 24>());
  f[0] = fn(&heap_query);
  f[2] = fn(&heap_release);
  f[7] = fn(&object::parent_device);  // 0x38
  f[8] = fn(&heap_desc);              // 0x40
  return f;
}();

// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
// console ones).
const auto kResourceFunctions = [] {
  auto f = object::d3d12_object(object::missing_table<object::kResource, 32>());
  f[0] = fn(&resource_query);
  f[2] = fn(&resource_release);
  f[7] = fn(&object::parent_device);  // 0x38
  f[8] = fn(&map);                    // 0x40
  f[9] = fn(&unmap);                  // 0x48
  f[10] = fn(&resource_desc);         // 0x50
  f[11] = fn(&gpu_address);           // 0x58
  f[14] = fn(&heap_properties);       // 0x70
  return f;
}();

Resource::Resource(const ResourceDesc& d, const HeapProperties& h, u32 flags, Backing&& b)
    : header(kResourceFunctions.data()), desc(d), heap(h), heap_flags(flags), backing(std::move(b)) {}

Resource::~Resource() {
  const usize self = key(*this);
  // Out of the table of textures first: whoever looks at the ones in it
  // does so under its lock.
  if (desc.dimension != kBuffer) {
    Tables& t = tables();
    {
      std::lock_guard lock(t.textures_mu);
      t.textures.erase(self);
    }
    if (g_hooks.texevents_object_released != nullptr) g_hooks.texevents_object_released(&header);
    if (!fills(desc)) {
      std::lock_guard lock(t.targets_mu);
      const u64 at = reinterpret_cast<u64>(data());
      if (const auto it = t.targets_at.find(at); it != t.targets_at.end() && it->second == self) {
        t.targets_at.erase(it);
        object_changed(at);
      }
    }
    // One the title created at an address (those texture_at makes are
    // marked placed).
    if (backing.kind == Backing::Kind::Address && !host.placed.load(std::memory_order_relaxed)) {
      const u64 at = reinterpret_cast<u64>(backing.address);
      std::lock_guard lock(t.addressed_mu);
      if (const auto it = t.addressed.find(at); it != t.addressed.end()) {
        std::erase(it->second, self);
        if (it->second.empty()) {
          t.addressed.erase(it);
          object_changed(at);
        }
      }
    }
  }
  // A running submission may still read the host copy (and a depth
  // texture's colour twin).
  Made made = std::move(host.made);
  host.made = {};
  if (made.host != nullptr) {
    if (g_hooks.host_retire != nullptr) {
      g_hooks.host_retire(std::move(made.host));
      if (made.twin != nullptr) g_hooks.host_retire(std::move(made.twin));
    }
    made = {};
  }
  if (backing.kind == Backing::Kind::Address && g_hooks.poolheap_gone != nullptr)
    g_hooks.poolheap_gone(self, reinterpret_cast<usize>(backing.address));
  if (g_hooks.texture_forget != nullptr) g_hooks.texture_forget(self);
  if (g_hooks.descriptor_forget != nullptr) g_hooks.descriptor_forget(self);
  if (g_hooks.copyback_buffers_forget != nullptr) g_hooks.copyback_buffers_forget(self);
  if (desc.dimension == kBuffer && g_hooks.shadow_unregister != nullptr)
    g_hooks.shadow_unregister(self, reinterpret_cast<u64>(data()));
  // The title's last Release of an object at a loaded handle: the object
  // names the handle no longer (its host copy, the handle's texture, was
  // retired above with the lists that hold it).
  if (backing.kind == Backing::Kind::Handle && g_hooks.mips_object_gone != nullptr)
    g_hooks.mips_object_gone(backing.handle);
  // A placed resource lets go of its heap.
  if (backing.kind == Backing::Kind::Placed) heap_release(backing.heap);
}

}  // namespace

// ---- Hooks ----

void set_resource_hooks(const ResourceHooks& hooks) noexcept { g_hooks = hooks; }
const ResourceHooks& resource_hooks() noexcept { return g_hooks; }

// ---- Footprints ----

std::optional<u64> PlacedFootprint::bytes() const noexcept {
  const auto el = formats::element(format);
  if (!el) return std::nullopt;
  const auto [element, block] = *el;
  const u64 lines = div_ceil(height, block) * u64{depth};
  const u64 last = div_ceil(width, block) * element;
  return u64{row_pitch} * (lines == 0 ? 0 : lines - 1) + last;
}

std::optional<PlacedFootprint::HostRows> PlacedFootprint::host_rows() const noexcept {
  const auto el = formats::element(format);
  if (!el) return std::nullopt;
  const auto [element, block] = *el;
  const u64 lines = std::max<u64>(div_ceil(height, block) * u64{depth}, 1);
  const u64 row = div_ceil(width, block) * element;
  const u64 pitch = next_multiple(std::max<u64>(row, 1), 256);
  const auto pitch32 = to_u32(pitch);
  if (!pitch32) return std::nullopt;
  PlacedFootprint host = *this;
  host.offset = 0;
  host.row_pitch = *pitch32;
  return HostRows{host, {pitch * lines, row, lines, u64{row_pitch}}};
}

std::optional<tex::Texture> texture_layout(const ResourceDesc& desc) {
  tex::Dimension dimension;
  switch (desc.dimension) {
    case kTexture1d: dimension = tex::Dimension::Tex1d; break;
    case kTexture2d: dimension = tex::Dimension::Tex2d; break;
    case kTexture3d: dimension = tex::Dimension::Tex3d; break;
    default: return std::nullopt;
  }
  tex::Swizzle swizzle;
  if (desc.layout == 0) {
    if (dimension == tex::Dimension::Tex1d)
      swizzle = tex::Swizzle::kLinear;
    else if ((desc.flags & kDepth) != 0)
      swizzle = tex::Swizzle::k64kbZX;
    else if ((desc.flags & kTarget) != 0)
      swizzle = tex::Swizzle::k64kbRX;
    else
      swizzle = tex::Swizzle::k4kbS;
  } else if (desc.layout == 1) {
    swizzle = tex::Swizzle::kLinear;
  } else if ((desc.layout & ~u32{0xff}) == 0x100) {
    swizzle = tex::Swizzle{desc.layout & 0xff};
  } else {
    return std::nullopt;
  }
  const auto width = to_u32(desc.width);
  if (!width) return std::nullopt;
  auto made = tex::Texture::make(tex::TextureDesc{
      .dimension = dimension,
      .width = *width,
      .height = desc.height,
      .depth_or_array = desc.depth_or_array_size,
      .mips = desc.mip_levels,
      .format = desc.format,
      .samples = std::max<u32>(desc.sample_count, 1),
      .swizzle = swizzle,
  });
  if (!made) return std::nullopt;
  return std::move(*made);
}

std::optional<AllocationInfo> footprint(const ResourceDesc& desc) {
  if (desc.dimension != kBuffer) {
    if (const auto t = texture_layout(desc)) {
      // As the console: the layout's own alignment unless more is asked
      // (4 KiB for 4 KiB modes, where PC says 64 KiB). The title keeps
      // these sizes in its texture tables, and its streaming asserts when
      // they disagree with the streamed layout.
      const u64 alignment = std::max(desc.alignment, t->alignment);
      if (!std::has_single_bit(alignment)) return std::nullopt;
      const auto size = checked_next_multiple(t->size, alignment);
      if (!size) return std::nullopt;
      return AllocationInfo{*size, alignment};
    }
  }
  u64 bytes;
  if (desc.dimension == kBuffer) {
    bytes = desc.width;
  } else {
    const auto el = formats::element(desc.format);
    if (!el) return std::nullopt;
    const auto [element, block] = *el;
    const bool volume = desc.dimension == kTexture3d;
    const u64 depth = volume ? u64{desc.depth_or_array_size} : 1;
    const u64 slices = volume ? 1 : u64{desc.depth_or_array_size};
    const u64 height = desc.height;
    const u32 mips = formats::mip_count(desc);
    u64 chain = 0;
    for (u32 mip = 0; mip < std::min<u32>(mips, 64); ++mip) {
      const u64 w = div_ceil(std::max<u64>(desc.width >> mip, 1), block);
      const u64 h = div_ceil(std::max<u64>(height >> mip, 1), block);
      const u64 d = std::max<u64>(depth >> mip, 1);
      const auto wh = checked_mul(w, h);
      const auto whd = wh ? checked_mul(*wh, d) : std::nullopt;
      const auto all = whd ? checked_mul(*whd, element) : std::nullopt;
      const auto sum = all ? checked_add(chain, *all) : std::nullopt;
      if (!sum) return std::nullopt;
      chain = *sum;
    }
    const auto sliced = checked_mul(chain, slices);
    const auto sampled = sliced ? checked_mul(*sliced, std::max<u32>(desc.sample_count, 1)) : std::nullopt;
    if (!sampled) return std::nullopt;
    bytes = *sampled;
  }
  if (bytes == 0) return std::nullopt;
  const u64 minimum = desc.sample_count > 1 ? kMib4 : kKib64;
  const u64 alignment = std::max(desc.alignment, minimum);
  if (!std::has_single_bit(alignment)) return std::nullopt;
  const auto size = checked_next_multiple(bytes, kKib64);
  if (!size) return std::nullopt;
  return AllocationInfo{*size, alignment};
}

void copyable_footprints(This, const ResourceDesc* desc, u32 first, u32 count, u64 base, PlacedFootprint* layouts,
                         u32* rows, u64* row_sizes, u64* total) {
  constexpr u64 kPlacement = 512;
  u64 end = base;
  bool known = desc != nullptr;
  for (u32 i = 0; i < count; ++i) {
    const auto one = desc != nullptr ? subresource(*desc, first + i) : std::nullopt;
    PlacedFootprint layout = kNoFootprint;
    u32 row_count = std::numeric_limits<u32>::max();
    u64 row_size = kMax;
    if (one) {
      layout = one->footprint;
      row_count = one->rows;
      row_size = one->row_size;
      layout.offset = next_multiple(end, kPlacement);
      const u64 pitch = layout.row_pitch;
      const u64 lines = u64{row_count} * u64{layout.depth};
      end = layout.offset + pitch * (lines == 0 ? 0 : lines - 1) + row_size;
    } else {
      known = false;
    }
    // Each output is null or holds `count` entries.
    if (layouts != nullptr) layouts[i] = layout;
    if (rows != nullptr) rows[i] = row_count;
    if (row_sizes != nullptr) row_sizes[i] = row_size;
  }
  if (!known) {
    if (desc != nullptr)
      LARP_LOG(Warn, "gpu", "resource: no footprint for this resource", LARP_DESC_ARGS(*desc));
    else
      LARP_LOG(Warn, "gpu", "resource: no footprint for this resource (no description)");
  }
  if (total != nullptr) *total = known ? end - base : kMax;
}

AllocationInfo* allocation_info(AllocationInfo* out, This, u32, u32 count, const ResourceDesc* descs) {
  // The title passes `count` descriptions; the caller passes room for the value.
  *out = place(
      descs == nullptr ? 0 : count, [&](u32 i) -> std::optional<ResourceDesc> { return descs[i]; },
      [](u32, const AllocationInfo1&) {});
  return out;
}

AllocationInfo* allocation_info2(AllocationInfo* out, This, u32, u32 count, const ResourceDesc1* descs,
                                 AllocationInfo1* each) {
  *out = place(
      descs == nullptr ? 0 : count,
      [&](u32 i) -> std::optional<ResourceDesc> {
        // The title passes `count` descriptions of 64 bytes, one after another.
        const ResourceDesc1 desc1 = read_desc1(descs + i);
        if (desc1.is_sampler_feedback()) {
          warn_sampler_feedback(desc1);
          return std::nullopt;
        }
        return desc1.as_desc();
      },
      [&](u32 i, const AllocationInfo1& info) {
        // The title passes room for `count` entries.
        if (each != nullptr) each[i] = info;
      });
  return out;
}

// Memory is unified and cache-coherent (as the architecture query says), so
// every type is in pool L0, default heaps are not CPU-visible and the
// others are write-back.
HeapProperties* custom_heap_properties(HeapProperties* out, This, u32 nodes, u32 kind) {
  constexpr u32 kCustom = 4;
  constexpr u32 kNotAvailable = 1;
  constexpr u32 kWriteBack = 3;
  constexpr u32 kL0 = 1;
  nodes = std::max<u32>(nodes, 1);
  const u32 cpu_pages = kind == 1 ? kNotAvailable : (kind == 2 || kind == 3) ? kWriteBack : 0;
  // The title passes room for the result (null is tolerated).
  if (out != nullptr) *out = HeapProperties{kCustom, cpu_pages, cpu_pages == 0 ? 0 : kL0, nodes, nodes};
  return out;
}

// ---- Memory ----

void use_allocator(AllocRoutine alloc, FreeRoutine free) {
  std::lock_guard lock(g_allocator_mu);
  if (g_alloc.load(std::memory_order_acquire) != nullptr) return;
  g_free.store(free, std::memory_order_release);
  g_alloc.store(alloc, std::memory_order_release);
}

namespace {
std::expected<u8*, Hresult> own_memory(AllocationInfo info) {
  if (info.size == 0 || !layout_ok(info.size, info.alignment)) return std::unexpected(object::kInvalidArg);
  u8* const ptr = heap_zeroed(static_cast<usize>(info.size), static_cast<usize>(info.alignment));
  if (ptr == nullptr) return std::unexpected(object::kOutOfMemory);
  // The big ones are named in the log: the memory line counts our own
  // allocations by size, and these are the title's memory given out of
  // ours (a heap it made through the device, a descriptor heap).
  if (info.size >= (u64{32} << 20))
    LARP_LOG(Debug, "gpu", "resource: memory for the title from our allocator (a heap or a descriptor heap)",
             log_arg("mb", info.size >> 20), log_arg("at", static_cast<const void*>(ptr)));
  return ptr;
}
}  // namespace

std::expected<Memory, Hresult> Memory::zeroed(u64 size, u64 alignment) {
  const auto ptr = own_memory({size, alignment});
  if (!ptr) return std::unexpected(ptr.error());
  return Memory(*ptr, std::nullopt);
}

std::expected<Memory, Hresult> Memory::for_resource(AllocationInfo info, u32 heap_kind) {
  const AllocRoutine alloc = g_alloc.load(std::memory_order_acquire);
  if (alloc == nullptr) return zeroed(info.size, info.alignment);
  if (!layout_ok(info.size, info.alignment)) return std::unexpected(object::kInvalidArg);
  const u64 attributes = resource_attributes(info, heap_kind);
  auto* const ptr = static_cast<u8*>(alloc(static_cast<usize>(info.size), attributes));
  if (ptr == nullptr) return std::unexpected(object::kOutOfMemory);
  // The allocator handed out `size` bytes.
  std::memset(ptr, 0, static_cast<usize>(info.size));
  return Memory(ptr, attributes);
}

Memory::Memory(Memory&& other) noexcept
    : ptr_(std::exchange(other.ptr_, nullptr)), attributes_(std::exchange(other.attributes_, std::nullopt)) {}

Memory& Memory::operator=(Memory&& other) noexcept {
  if (this != &other) {
    free();
    ptr_ = std::exchange(other.ptr_, nullptr);
    attributes_ = std::exchange(other.attributes_, std::nullopt);
  }
  return *this;
}

Memory::~Memory() { free(); }

void Memory::free() noexcept {
  if (ptr_ == nullptr) return;
  const FreeRoutine routine = g_alloc.load(std::memory_order_acquire) != nullptr
                                  ? g_free.load(std::memory_order_acquire)
                                  : nullptr;
  if (attributes_ && routine != nullptr)
    routine(ptr_, *attributes_);
  else
    heap_free(ptr_);
  ptr_ = nullptr;
}

// ---- Host textures ----

HostTexture::HostTexture(ID3D12Resource* t, u32 layout) : texture(t), layouts_{layout, {}} {
  const D3D12_RESOURCE_DESC desc = t->GetDesc();
  bytes_ = host_bytes(desc);
  g_host_textures[0].fetch_add(1, std::memory_order_relaxed);
  g_host_textures[1].fetch_add(bytes_, std::memory_order_relaxed);
  shape_ = shape_of(t, desc);
  flags_ = static_cast<u32>(desc.Flags);
  skin_candidate_ = skinstat::identify(desc, log_cap() >= Level::Debug);
}

HostTexture::~HostTexture() {
  if (skin_candidate_) skinstat::forget(skin_candidate_);
  g_host_textures[0].fetch_sub(1, std::memory_order_relaxed);
  g_host_textures[1].fetch_sub(bytes_, std::memory_order_relaxed);
  if (!casts_.empty()) {
    cast_sub(CastCount::Alive, 1);
    cast_sub(CastCount::AliveBytes, bytes_);
    if (cast_viewed_.load(std::memory_order_relaxed)) cast_sub(CastCount::AliveViewed, 1);
  }
  texture->Release();
}

std::vector<std::pair<std::array<u32, 6>, u32>> SubresourceLayouts::ranges() const {
  std::vector<std::pair<std::array<u32, 6>, u32>> out;
  if (each.empty()) {
    out.emplace_back(barriers::kWhole, all);
  } else {
    out.reserve(each.size());
    for (usize i = 0; i < each.size(); ++i)
      out.emplace_back(std::array<u32, 6>{static_cast<u32>(i), 0, 0, 0, 0, 0}, each[i]);
  }
  return out;
}

void SubresourceLayouts::stated(const std::array<u32, 3>& shape, const std::array<u32, 6>& sub, u32 layout) {
  const auto [mips, slices, planes] = shape;
  const usize ms = usize{mips} * slices;
  if (!ms || !planes || ms > D3D12_REQ_SUBRESOURCES / planes) return;
  const usize total = ms * planes;
  if (sub[1] == 0 && sub[0] == barriers::kAllSubresources) {
    all = layout;
    each.clear();
    return;
  }
  if (!each.empty() && each.size() != total) return;
  // Each is filled from the one for all the first time a part differs.
  const auto split = [&] {
    if (!each.empty()) return true;
    if (all == layout) return false;
    each.assign(total, all);
    return true;
  };
  if (sub[1] == 0) {
    if (sub[0] >= total) return;
    if (!split()) return;
    each[sub[0]] = layout;
  } else {
    // Bound the count before adding it to the start of the range.
    const auto end = [](u32 first, u32 count, u32 bound) {
      return first >= bound ? bound : first + std::min(count, bound - first);
    };
    const u32 p_end = end(sub[4], sub[5], planes);
    const u32 s_end = end(sub[2], sub[3], slices);
    const u32 m_end = end(sub[0], sub[1], mips);
    if (sub[4] >= p_end || sub[2] >= s_end || sub[0] >= m_end) return;
    if (sub[4] == 0 && p_end == planes && sub[2] == 0 && s_end == slices && sub[0] == 0 && m_end == mips) {
      all = layout;
      each.clear();
      return;
    }
    if (!split()) return;
    for (u32 plane = sub[4]; plane < p_end; ++plane)
      for (u32 slice = sub[2]; slice < s_end; ++slice)
        for (u32 mip = sub[0]; mip < m_end; ++mip) each[usize{mip} + usize{slice} * mips + usize{plane} * ms] = layout;
  }
  if (std::ranges::all_of(each, [&](u32 l) { return l == layout; })) {
    all = layout;
    each.clear();
  }
}

std::vector<std::pair<std::array<u32, 6>, u32>> HostTexture::layouts() const {
  std::lock_guard lock(mu_);
  return layouts_.ranges();
}

void HostTexture::stated(const std::array<u32, 6>& sub, u32 layout) {
  std::lock_guard lock(mu_);
  layouts_.stated(shape_, sub, layout);
}

void HostTexture::note_cast_view() noexcept {
  if (!cast_viewed_.exchange(true, std::memory_order_relaxed)) cast_add(CastCount::AliveViewed, 1);
}

Twin::~Twin() {
  g_twins[0].fetch_sub(1, std::memory_order_relaxed);
  if (through != nullptr) through->Release();
}

// ---- Device methods: creation ----

Hresult create_heap(This, const HeapDesc* pdesc, const Iid* iid, This* out) {
  if (pdesc == nullptr) return object::kInvalidArg;
  const HeapDesc desc = *pdesc;
  LARP_LOG(Debug, "gpu", "heaps: the title makes one", log_arg("size", desc.size),
           log_arg("kind", desc.properties.kind), log_arg("flags", desc.flags));
  if (desc.alignment != 0 && !std::has_single_bit(desc.alignment)) return object::kInvalidArg;
  auto memory = Memory::zeroed(desc.size, std::max(desc.alignment, kKib64));
  if (!memory) return memory.error();
  auto* heap = new Heap{Object(kHeapFunctions.data()), desc, std::move(*memory)};
  return object::hand_out(object::kHeap, heap, iid, kHeapIids, out);
}

Hresult create_committed(This, const HeapProperties* heap, u32 heap_flags, const ResourceDesc* desc, u32 state,
                         const void* clear, const Iid* iid, This* out) {
  return committed(heap, heap_flags, desc, barriers::state_layout(state), clear, {}, iid, out);
}

// Inferred from the title's calls (its back buffers, heap flag "allow
// display"). The castable formats are kept for the host copy
// (`formatviews`; the title's calls read pass none: counted, the first said).
Hresult create_committed3(This, const HeapProperties* heap, u32 heap_flags, const ResourceDesc1* pdesc, u32 layout,
                          const void* clear, This, u32 castable_count, const u32* castable, const Iid* iid,
                          This* out) {
  std::optional<ResourceDesc> plain;
  if (pdesc != nullptr) {
    // The title passes 64 readable bytes, a D3D12_RESOURCE_DESC1.
    const ResourceDesc1 desc1 = read_desc1(pdesc);
    if (desc1.is_sampler_feedback()) {
      warn_sampler_feedback(desc1);
      if (out != nullptr) *out = nullptr;
      return object::kNotImpl;
    }
    plain = desc1.as_desc();
  }
  const ResourceDesc* const desc = plain ? &*plain : nullptr;
  const std::span<const u32> casts =
      (castable_count == 0 || castable == nullptr) ? std::span<const u32>() : std::span(castable, castable_count);
  if (!casts.empty()) {
    cast_add(CastCount::TitleLists, 1);
    if (desc != nullptr)
      LARP_LOG_ONCE(Debug, "gpu",
                    "format views: the title made a committed resource with a castable list (said once; counted)",
                    LARP_DESC_ARGS(*desc), log_arg("casts", casts.size()));
  }
  return committed(heap, heap_flags, desc, layout, clear, casts, iid, out);
}

Hresult create_at_address(This device, u64 address, const ResourceDesc1* pdesc, u32 layout, const void* clear,
                          const Iid* iid, This* out) {
  if (pdesc == nullptr) return object::kInvalidArg;
  // The title passes 64 readable bytes, a D3D12_RESOURCE_DESC1.
  const ResourceDesc1 desc1 = read_desc1(pdesc);
  if (desc1.is_sampler_feedback()) {
    warn_sampler_feedback(desc1);
    if (out != nullptr) *out = nullptr;
    return object::kNotImpl;
  }
  // The words are read from the caller's bytes, its padding left out.
  const Words words = detail::desc1_words(pdesc);
  const ResourceDesc desc = desc1.as_desc();
  if (address == 0) return object::kInvalidArg;
  if ((address & kHandleBit) != 0) return at_handle(address, desc, words, layout, clear, iid, out);
  // A texture object of the title's in the streaming arena: in a resource's
  // chunk, where a loaded texture's object is at its handle, it is counted
  // (`mips::arena_texture`).
  if (device != nullptr && desc.dimension != kBuffer && g_hooks.pager_in_arena != nullptr &&
      g_hooks.pager_in_arena(static_cast<usize>(address), 1) && g_hooks.mips_arena_texture != nullptr)
    g_hooks.mips_arena_texture(address, false, words);
  LARP_LOG(Trace, "gpu", "resource: resource at an address", log_arg("address", address),
           log_arg("dimension", desc.dimension), log_arg("width", desc.width), log_arg("layout", layout));
  const Hresult made = hand_out_resource(desc, kDefaultHeap, 0, Backing::at_address(reinterpret_cast<u8*>(address)),
                                         layout, clear, {}, iid, out);
  // A member of the alias pool, if it lies there (`poolheap`): with its
  // host copy's description, a buffer's as `shadow` makes the copy of
  // memory the GPU owns.
  if (made == object::kOk && device != nullptr && out != nullptr && g_hooks.poolheap_member != nullptr) {
    const usize object = reinterpret_cast<usize>(*out);
    if (desc.dimension == kBuffer) {
      const u64 size = next_multiple(desc.width, u64{1} << 16);
      g_hooks.poolheap_member(object, static_cast<usize>(address), static_cast<usize>(address + desc.width), nullptr,
                              size, {});
    } else if (const auto title = footprint(desc)) {
      const ResourceDesc d = host_desc(desc);
      // (The title gives an object at an address no castable list.)
      const std::vector<u32> casts = casting() ? casts_for(d.format, d.flags, d.sample_count, {}) : std::vector<u32>();
      g_hooks.poolheap_member(object, static_cast<usize>(address), static_cast<usize>(address + title->size), &d, 0,
                              casts);
    }
  }
  // The title's own texture objects at addresses (not those texture_at
  // makes, which pass no device): placed views of their memory are theirs
  // (object_at).
  if (made == object::kOk && device != nullptr && desc.dimension != kBuffer) {
    const This object = *out;
    {
      Tables& t = tables();
      std::lock_guard lock(t.addressed_mu);
      t.addressed[address].push_back(reinterpret_cast<usize>(object));
    }
    object_changed(address);
    evented_from_creation(object, Creation::Address);
  }
  return made;
}

Hresult create_placed(This, This heap, u64 offset, const ResourceDesc* pdesc, u32 state, const void* clear,
                      const Iid* iid, This* out) {
  if (pdesc == nullptr) return object::kInvalidArg;
  const ResourceDesc desc = *pdesc;
  if (heap == nullptr) return object::kInvalidArg;
  // The title passes one of our heaps.
  const Heap& h = *reinterpret_cast<const Heap*>(heap);
  const auto info = footprint(desc);
  const auto end = info ? checked_add(offset, info->size) : std::nullopt;
  if (!(info && offset % info->alignment == 0 && end && *end <= h.desc.size)) {
    LARP_LOG(Warn, "gpu", "resource: placed resource does not fit", LARP_DESC_ARGS(desc), log_arg("offset", offset));
    return object::kInvalidArg;
  }
  object::add_ref(heap);
  const Hresult made = hand_out_resource(desc, h.desc.properties, h.desc.flags, Backing::placed(heap, offset),
                                         barriers::state_layout(state), clear, {}, iid, out);
  // On success the title's out pointer holds the resource.
  if (made == object::kOk) evented_from_creation(*out, Creation::Heap);
  return made;
}

// ---- Resources, by object ----

bool is_resource(This self) noexcept { return self != nullptr && self->table() == kResourceFunctions.data(); }

TextureHold::TextureHold(usize candidate) {
  Tables& t = tables();
  std::lock_guard lock(t.textures_mu);
  // Release removes the texture under this lock before freeing its header.
  // An unknown title value must never be dereferenced, even to read a table.
  const auto entry = t.textures.find(candidate);
  if (entry == t.textures.end()) return;
  const This self = as_this(candidate);
  if (!is_resource(self)) return;
  // Require an owner beyond our own holds, including on concurrent requests.
  // This also excludes objects before handout and after their final Release.
  auto& refs = const_cast<object::Object*>(self)->refs;
  u32 n = refs.load(std::memory_order_acquire);
  while (n > entry->second && n != std::numeric_limits<u32>::max()) {
    if (refs.compare_exchange_weak(n, n + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
      ++entry->second;
      self_ = self;
      return;
    }
  }
}

TextureHold::~TextureHold() { (void)release(); }

bool TextureHold::release() {
  const This self = std::exchange(self_, nullptr);
  if (self == nullptr) return false;
  Tables& t = tables();
  std::unique_lock lock(t.textures_mu);
  // Keep both counts in step with every other hold. On final release the
  // zero reference count already prevents acquisition, and the destructor
  // needs this mutex to remove the entry before running release hooks.
  const u32 others = --t.textures.at(reinterpret_cast<usize>(self));
  const u32 left = object::release_held<Resource>(self, [&lock] {
    lock.unlock();
    return 0;
  });
  return left > others;
}

Creation creation(This self) {
  const Resource& r = res(self);
  switch (r.backing.kind) {
    case Backing::Kind::Committed: return Creation::Committed;
    case Backing::Kind::Placed: return Creation::Heap;
    case Backing::Kind::Address:
      return r.host.placed.load(std::memory_order_relaxed) ? Creation::PlacedView : Creation::Address;
    // (An object at a loaded handle is the title's object at its texture's
    // place; it has no memory and no events.)
    default: return Creation::Address;
  }
}

bool evented(This self) { return self != nullptr && res(self).host.evented.load(std::memory_order_relaxed); }

bool addressed(This self) {
  return self != nullptr && res(self).backing.kind == Backing::Kind::Address && creation(self) == Creation::Address;
}

bool made_for_views(This self) { return self != nullptr && res(self).host.placed.load(std::memory_order_relaxed); }

bool title_fills(This self) { return self != nullptr && fills(res(self).desc); }

bool depth_and_unordered(This self) { return self != nullptr && (res(self).desc.flags & 6) == 6; }

bool follow_locks(This self) {
  return self != nullptr && !res(self).host.locked.exchange(true, std::memory_order_relaxed);
}

// A depth texture (the host copies whole subresources of depth only, and one
// shaders also write has a colour twin the copy would miss; the title locks
// none for writing) or one of several samples (no copy from a buffer reaches it).
std::optional<std::string_view> lock_excluded(This self) {
  const ResourceDesc& d = res(self).desc;
  if ((d.flags & kDepth) != 0) return "depth";
  if (d.sample_count > 1) return "multisampled";
  return std::nullopt;
}

std::string shape(This self) {
  const ResourceDesc& d = res(self).desc;
  const char* const dimension = d.dimension == 2 ? "1D" : d.dimension == 3 ? "2D" : d.dimension == kTexture3d ? "3D" : "?";
  return std::format("{} {}x{}x{} levels {} format {} flags {:#x} samples {}", dimension, d.width, d.height,
                     d.depth_or_array_size, d.mip_levels, d.format, d.flags, d.sample_count);
}

bool host_wrote(This self) { return self != nullptr && res(self).host.host_written.load(std::memory_order_relaxed); }

bool note_host_written(This self) {
  return self != nullptr && !res(self).host.host_written.exchange(true, std::memory_order_relaxed);
}

std::optional<std::pair<const u8*, ResourceDesc>> texture_memory(This self) {
  if (self == nullptr) return std::nullopt;
  const Resource& r = res(self);
  if (r.desc.dimension == kBuffer || r.backing.kind == Backing::Kind::Handle) return std::nullopt;
  return std::pair<const u8*, ResourceDesc>(r.data(), r.desc);
}

std::optional<std::pair<u8*, u64>> buffer_bytes(This self) {
  if (self == nullptr) return std::nullopt;
  const Resource& r = res(self);
  if (r.desc.dimension != kBuffer) return std::nullopt;
  return std::pair<u8*, u64>(r.data(), r.desc.width);
}

bool host_waits(This self) {
  if (self == nullptr) return false;
  Resource& r = res(self);
  if (r.desc.dimension == kBuffer || r.host.refused.load(std::memory_order_relaxed)) return false;
  std::lock_guard lock(r.host.mu);
  return !r.host.made;
}

ID3D12Resource* host_resource(This self) {
  if (self == nullptr) return nullptr;
  const Made made = hosted(self, true);
  // The resource holds the host copy until the title releases it (lists
  // and slots that name the texture hold it past that).
  return made ? made.host->texture : nullptr;
}

std::shared_ptr<HostTexture> host_copy(This self) {
  if (self == nullptr) return nullptr;
  return hosted(self, true).host;
}

Made host_side(This self) {
  if (self == nullptr) return {};
  return hosted(self, true);
}

std::shared_ptr<HostTexture> host_copy_made(This self) {
  if (self == nullptr) return nullptr;
  return hosted(self, false).host;
}

bool host_copy_stated(This self) {
  Tables& t = tables();
  std::lock_guard lock(t.textures_mu);
  const usize at = reinterpret_cast<usize>(self);
  return t.textures.contains(at) && g_hooks.descriptor_waits != nullptr && g_hooks.descriptor_waits(at) &&
         host_waits(self) && static_cast<bool>(hosted(self, true));
}

ID3D12Resource* twin_resource(This self) {
  if (self == nullptr) return nullptr;
  const Made made = hosted(self, true);
  // As in host_resource: the twin lives as long as the host copy, which a
  // depth texture keeps until the title releases it.
  return made && made.twin != nullptr ? made.twin->colour->texture : nullptr;
}

ID3D12Resource* twin_plane_resource(This self) {
  if (self == nullptr) return nullptr;
  const Made made = hosted(self, true);
  return made && made.twin != nullptr && made.twin->plane != nullptr ? made.twin->plane->texture : nullptr;
}

bool stands_in(This self) {
  if (self == nullptr) return false;
  const u32 own = formats::pc_format(res(self).desc.format);
  if (formats::target_format(own) == own) return false;
  ID3D12Resource* const host = host_resource(self);
  return host != nullptr && static_cast<u32>(host->GetDesc().Format) == formats::target_format(own);
}

std::optional<u32> view_format(This self) {
  // First: a view of no resource (a typed null view) has none.
  ID3D12Resource* const host = host_resource(self);
  if (host == nullptr) return std::nullopt;
  const u32 own = formats::pc_format(res(self).desc.format);
  const u32 format = static_cast<u32>(host->GetDesc().Format);
  // A stand-in target is typed.
  if (format != own && format != formats::target_format(own)) return own;
  return std::nullopt;
}

// ---- Textures by address ----

This alias_of(This self) {
  if (self == nullptr) return nullptr;
  const Resource& r = res(self);
  if (!r.host.placed.load(std::memory_order_relaxed) || !fills(r.desc) || !one_texture(r.desc)) return nullptr;
  // Under the table's lock: a texture leaves it before it is freed.
  Tables& t = tables();
  std::lock_guard lock(t.targets_mu);
  const auto it = t.targets_at.find(reinterpret_cast<u64>(r.data()));
  if (it == t.targets_at.end()) return nullptr;
  const This other = as_this(it->second);
  return same_shape(res(other).desc, r.desc) ? other : nullptr;
}

std::optional<std::expected<Cast, Left>> cast_at(u64 address, const Words& desc, u32 format) {
  const ResourceDesc read = from_words(desc);
  This written = nullptr;
  {
    // Under the table's lock: a texture leaves it before it is freed.
    Tables& t = tables();
    std::lock_guard lock(t.targets_mu);
    const auto it = t.targets_at.find(address);
    if (it == t.targets_at.end()) return std::nullopt;
    written = as_this(it->second);
    const ResourceDesc& w = res(written).desc;
    if (g_hooks.formatviews_pair == nullptr || !g_hooks.formatviews_pair(w.format, format)) return std::nullopt;
    if (!fills(read) || !one_texture(read) || !same_shape(w, read)) return std::unexpected(Left::Shape);
  }
  // shortcut: as for alias_of's answer, the texture is used after the
  // table's lock is let go: the title releases a texture only after the
  // lists that name it ran, and rewrites the views placed at it.
  Made made = hosted(written, true);
  if (made && std::ranges::find(made.host->casts(), format) != made.host->casts().end())
    return Cast{written, std::move(made.host)};
  return std::unexpected(Left::NotCastable);
}

std::vector<AtAddress> textures_at(u64 address) {
  const auto at = [](usize r, bool placed) {
    Resource& one = res(as_this(r));
    std::shared_ptr<HostTexture> host;
    {
      std::lock_guard lock(one.host.mu);
      host = one.host.made.host;
    }
    return AtAddress{as_this(r), placed, one.desc, std::move(host)};
  };
  // Kept for the run.
  std::vector<AtAddress> found;
  for (const usize r : placed_at(address)) found.push_back(at(r, true));
  {
    // Under the table's lock: a texture leaves it before it is freed.
    Tables& t = tables();
    std::lock_guard lock(t.addressed_mu);
    if (const auto it = t.addressed.find(address); it != t.addressed.end())
      for (const usize r : it->second) found.push_back(at(r, false));
  }
  std::erase_if(found, [](const AtAddress& a) { return !fills(a.desc); });
  return found;
}

std::optional<ObjectAt> object_at(u64 address) {
  Tables& t = tables();
  {
    std::lock_guard lock(t.targets_mu);
    if (t.targets_at.contains(address)) return ObjectAt::HostWritten;
  }
  std::lock_guard lock(t.addressed_mu);
  if (t.addressed.contains(address)) return ObjectAt::Created;
  return std::nullopt;
}

namespace {
// texture_at from the table every thread shares (`desc` is a key:
// placed_desc_key's).
This texture_at_table(u64 address, const Words& desc) {
  Tables& t = tables();
  std::lock_guard lock(t.placed_mu);
  if (const auto it = t.placed.find({address, desc}); it != t.placed.end()) return as_this(it->second);
  const ResourceDesc d = from_words(desc);
  if (d.dimension == kBuffer) return nullptr;
  const ResourceDesc1 d1 = ResourceDesc1::from_desc(d);
  This out = nullptr;
  if (create_at_address(nullptr, address, &d1, 0, nullptr, &kResourceIids[0], &out) != object::kOk) return nullptr;
  t.placed.emplace(std::pair(address, desc), reinterpret_cast<usize>(out));
  if (g_hooks.texture_placed_in_host_written != nullptr) g_hooks.texture_placed_in_host_written(address, desc);
  res(out).host.placed.store(true, std::memory_order_relaxed);
  // Views placed at the memory of the title's own object there show what
  // that object's events put there: so does this texture's host copy.
  if (fills(d)) {
    bool covered = false;
    {
      std::lock_guard addressed_lock(t.addressed_mu);
      if (const auto it = t.addressed.find(address); it != t.addressed.end())
        covered = std::ranges::any_of(it->second, [&](usize o) {
          if (!evented(as_this(o))) return false;
          const auto f = footprint(res(as_this(o)).desc);
          return f && within(out, f->size);
        });
    }
    if (covered) {
      res(out).host.evented.store(true, std::memory_order_relaxed);
      if (g_hooks.texevents_object_created != nullptr) g_hooks.texevents_object_created(out, Creation::PlacedView);
    }
  }
  return out;
}

// The per-thread cache of texture_at, where the user asks for it
// (LARP_TEXTURE_AT_CACHE; off by default).
bool texture_at_cache_on() {
  static const bool on = [] {
    char value[16];
    const DWORD n = GetEnvironmentVariableA("LARP_TEXTURE_AT_CACHE", value, sizeof value);
    const bool is_on = n != 0 && n < sizeof value && detail::parse_texture_at_cache(std::string_view(value, n));
    if (is_on) LARP_LOG(Info, "gpu", "resource: LARP_TEXTURE_AT_CACHE=1, per-thread texture_at cache enabled");
    return is_on;
  }();
  return on;
}
}  // namespace

This texture_at(u64 address, const Words& raw) {
  const Words key = placed_desc_key(raw);
  if (!texture_at_cache_on()) return texture_at_table(address, key);
  thread_local detail::TextureAtCache seen(detail::kTextureAtTlsMax);
  return seen.get_or_insert_with(address, key, &texture_at_table);
}

namespace detail {

bool parse_texture_at_cache(std::optional<std::string_view> raw) noexcept {
  if (!raw) return false;
  std::string_view v = *raw;
  const auto blank = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
  while (!v.empty() && blank(v.front())) v.remove_prefix(1);
  while (!v.empty() && blank(v.back())) v.remove_suffix(1);
  const auto is = [&](std::string_view word) {
    return v.size() == word.size() && std::ranges::equal(v, word, [](char a, char b) {
      return (a >= 'A' && a <= 'Z' ? static_cast<char>(a - 'A' + 'a') : a) == b;
    });
  };
  return is("1") || is("on") || is("true") || is("yes");
}

Words desc1_words(const ResourceDesc1* desc) noexcept {
  std::array<u32, 16> raw;
  std::memcpy(raw.data(), desc, sizeof raw);
  Words words{};
  words[0] = raw[0];
  for (usize i = 2; i < 13; ++i) words[i] = raw[i];
  return words;
}

}  // namespace detail

u64 placed_textures() {
  Tables& t = tables();
  std::lock_guard lock(t.placed_mu);
  return t.placed.size();
}

// ---- Placed descriptions ----

Words placed_desc_from(const Words& desc, u32 first, u32 mips) noexcept {
  ResourceDesc d = from_words(desc);
  d.width = std::max<u64>(d.width >> std::min<u32>(first, 63), 1);
  d.height = std::max<u32>(d.height >> std::min<u32>(first, 31), 1);
  if (d.dimension == kTexture3d) {
    const u32 depth = u32{d.depth_or_array_size} >> std::min<u32>(first, 31);
    d.depth_or_array_size = static_cast<u16>(std::max<u32>(depth, 1));
  }
  d.mip_levels = static_cast<u16>(std::clamp<u32>(mips > first ? mips - first : 0, 1, 0xffff));
  Words out{};
  std::memcpy(out.data(), &d, sizeof d);
  return out;
}

std::optional<tex::Layout> placed_layout(const Words& desc) {
  const ResourceDesc d = from_words(desc);
  if (d.dimension == kBuffer) return std::nullopt;
  auto t = texture_layout(d);
  if (!t || t->planes.empty()) return std::nullopt;
  return std::move(t->planes.front().layout);
}

ResourceDesc host_desc(const ResourceDesc& desc) noexcept {
  constexpr u32 kPcFlags = 0xf;  // render target, depth, UAV, no shader access
  ResourceDesc d = desc;
  d.layout = 0;
  d.alignment = 0;
  d.flags &= kPcFlags;
  // PC refuses depth targets that are also unordered-access (the console
  // allows both; the title's shadow maps ask for it). The host copy loses
  // the unordered access: shaders write a colour twin instead (Twin).
  if ((d.flags & kDepth) != 0) d.flags &= ~kUnordered;
  d.format = formats::pc_format(d.format);
  if ((d.flags & (kTarget | kUnordered)) != 0) d.format = formats::target_format(d.format);
  if ((d.flags & kDenyShaderResource) == 0)
    for (const auto& [format, typeless] : formats::kDepthFormats)
      if (format == d.format) {
        d.format = typeless;
        break;
      }
  // The host has no sRGB unordered access: such textures are typeless,
  // their unordered access views plain UNORM.
  if ((d.flags & kUnordered) != 0 &&
      std::ranges::any_of(formats::kSrgb, [&](const auto& p) { return p.first == d.format; }))
    d.format = formats::family(d.format);
  return d;
}

std::optional<ResourceDesc> placed_host_desc(const Words& desc) noexcept {
  const ResourceDesc d = from_words(desc);
  if (d.dimension == kBuffer) return std::nullopt;
  return host_desc(d);
}

ID3D12Resource* placed_host_texture(const Words& desc) {
  constexpr u32 kCopyDest = 0x400;
  auto made = host_texture(from_words(desc), kCopyDest, nullptr, nullptr, 0);
  return made ? made->texture.take() : nullptr;
}

std::optional<u64> placed_bytes(const Words& desc) {
  const ResourceDesc d = from_words(desc);
  if (d.dimension == kBuffer) return std::nullopt;
  const auto f = footprint(d);
  if (!f) return std::nullopt;
  return f->size;
}

Words placed_desc_key(const Words& desc) noexcept {
  Words k = desc;
  k[1] = 0;
  k[13] = 0;
  return k;
}

// A title that streams textures describes every mip of them and has memory
// for the ones it streamed in, which a view of it shows: the title puts the
// next texture right behind a 1024x1024 one of which 128x128 is there.
std::optional<u64> placed_bytes_from(const Words& desc, u32 first) {
  const ResourceDesc d = from_words(desc);
  if (first == 0 || d.dimension == kBuffer) return placed_bytes(desc);
  const auto whole = placed_bytes(desc);
  if (!whole) return std::nullopt;
  const auto t = texture_layout(d);
  if (!t || t->planes.size() != 1) return whole;
  const u64 bytes = t->planes[0].layout.bytes_from(first);
  return std::min(next_multiple(bytes, std::max<u64>(t->alignment, 1)), *whole);
}

// Every view kind with levels has it in the same word (2D, 2D array, 3D,
// cube, cube array), and the title's rewrite after a mip swap writes it
// into each: a 2D array view also for a texture of one slice.
u32 first_mip(std::span<const u32> view) noexcept {
  constexpr u32 kView2d = 4, kView2dArray = 5, kView3d = 8, kViewCube = 9, kViewCubeArray = 10;
  if (view.size() < 5) return 0;
  const u32 kind = view[1];
  if (kind == kView2d || kind == kView2dArray || kind == kView3d || kind == kViewCube || kind == kViewCubeArray)
    return std::min<u32>(view[4], 15);
  return 0;
}

}  // namespace larp::gpu::resource
