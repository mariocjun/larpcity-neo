// Heaps and resources through the device's table: sizes, memory, the tables
// by address, and (where the host has a D3D12 device) host copies and twins
// made by the host's System32 d3d12.dll.
#include <algorithm>
#include <windows.h>
#include <d3d12.h>

#include <malloc.h>

#include <array>
#include <bit>
#include <cstring>
#include <vector>

#include "check.h"
#include "larp/gpu/device.h"
#include "larp/gpu/layouts.h"
#include "larp/gpu/resource.h"

using namespace larp;
namespace ob = larp::gpu::object;
namespace rs = larp::gpu::resource;
namespace fm = larp::gpu::formats;
namespace br = larp::gpu::barriers;

namespace {
template <class F>
F at(ob::This o, usize slot) {
  return std::bit_cast<F>(o->table()[slot]);
}
using Query = ob::Hresult (*)(ob::This, const ob::Iid*, ob::This*);
using Release = u32 (*)(ob::This);
using AllocationInfoFn = rs::AllocationInfo* (*)(rs::AllocationInfo*, ob::This, u32, u32, const rs::ResourceDesc*);
using AllocationInfo2Fn = rs::AllocationInfo* (*)(rs::AllocationInfo*, ob::This, u32, u32, const rs::ResourceDesc1*,
                                                   rs::AllocationInfo1*);
using CustomHeapFn = rs::HeapProperties* (*)(rs::HeapProperties*, ob::This, u32, u32);
using CreateHeap = ob::Hresult (*)(ob::This, const rs::HeapDesc*, const ob::Iid*, ob::This*);
using CreateCommitted = ob::Hresult (*)(ob::This, const rs::HeapProperties*, u32, const rs::ResourceDesc*, u32,
                                        const void*, const ob::Iid*, ob::This*);
using CreateCommitted3 = ob::Hresult (*)(ob::This, const rs::HeapProperties*, u32, const rs::ResourceDesc1*, u32,
                                         const void*, ob::This, u32, const u32*, const ob::Iid*, ob::This*);
using CreatePlaced = ob::Hresult (*)(ob::This, ob::This, u64, const rs::ResourceDesc*, u32, const void*,
                                     const ob::Iid*, ob::This*);
using CreateAtAddress = ob::Hresult (*)(ob::This, u64, const rs::ResourceDesc1*, u32, const void*, const ob::Iid*,
                                        ob::This*);
// The newer description (D3D12_RESOURCE_DESC1) of a plain one, for the call
// it is written in.
struct D1 {
  rs::ResourceDesc1 d;
  explicit D1(const rs::ResourceDesc& plain) : d(rs::ResourceDesc1::from_desc(plain)) {}
  operator const rs::ResourceDesc1*() const { return &d; }  // NOLINT(google-explicit-constructor)
};
using Footprints = void (*)(ob::This, const rs::ResourceDesc*, u32, u32, u64, rs::PlacedFootprint*, u32*, u64*, u64*);
using Map = ob::Hresult (*)(ob::This, u32, const void*, u8**);
using Unmap = void (*)(ob::This, u32, const void*);
using GetDesc = void (*)(ob::This, rs::ResourceDesc*);
using GetHeapDesc = void (*)(ob::This, rs::HeapDesc*);
using GpuAddress = u64 (*)(ob::This);
using HeapPropertiesFn = ob::Hresult (*)(ob::This, rs::HeapProperties*, u32*);

constexpr rs::HeapProperties kDefault = {1, 0, 0, 1, 1};
constexpr rs::HeapProperties kUpload = {2, 0, 0, 1, 1};

rs::ResourceDesc buffer(u64 width) {
  rs::ResourceDesc d{};
  d.dimension = fm::kBuffer;
  d.width = width;
  d.height = 1;
  d.depth_or_array_size = 1;
  d.mip_levels = 1;
  d.sample_count = 1;
  d.layout = 1;
  return d;
}
rs::ResourceDesc tex2d(u64 width, u32 height, u32 format, u16 mips, u32 flags = 0, u16 slices = 1) {
  rs::ResourceDesc d{};
  d.dimension = fm::kTexture2d;
  d.width = width;
  d.height = height;
  d.depth_or_array_size = slices;
  d.mip_levels = mips;
  d.format = format;
  d.sample_count = 1;
  d.flags = flags;
  return d;
}
rs::Words words(const rs::ResourceDesc& d) {
  rs::Words w;
  std::memcpy(w.data(), &d, sizeof d);
  return w;
}
u32 drop(ob::This o) { return at<Release>(o, 2)(o); }
u64 address_of(ob::This o) { return at<GpuAddress>(o, 11)(o); }

// What the hooks saw.
struct Seen {
  std::vector<std::pair<usize, u64>> registered, unregistered;
  std::vector<std::pair<ob::This, rs::Creation>> created;
  std::vector<ob::This> released, mapped, unmapped;
  std::vector<u64> changed;
  u64 title_lists = 0;
  u64 allocs = 0, frees = 0, attributes = 0;
  u32 retired = 0;
  std::vector<u64> gone;
};
Seen g_seen;

rs::ResourceHooks seeing() {
  g_seen = {};
  rs::ResourceHooks h;
  h.shadow_register = [](usize r, u64 start, u64 len) {
    g_seen.registered.emplace_back(r, start);
    (void)len;
  };
  h.shadow_unregister = [](usize r, u64 start) { g_seen.unregistered.emplace_back(r, start); };
  h.texevents_object_created = [](ob::This r, rs::Creation kind) { g_seen.created.emplace_back(r, kind); };
  h.texevents_object_released = [](ob::This r) { g_seen.released.push_back(r); };
  h.texevents_object_mapped = [](ob::This r) { g_seen.mapped.push_back(r); };
  h.texevents_object_unmapped = [](ob::This r) { g_seen.unmapped.push_back(r); };
  h.descriptor_stage_changed = [](u64 start, u64) { g_seen.changed.push_back(start); };
  h.formatviews_add = [](rs::CastCount n, u64 by) {
    if (n == rs::CastCount::TitleLists) g_seen.title_lists += by;
  };
  return h;
}

// Memory the "title" mapped itself: four 64 KiB blocks, kept for the run (placed textures stay).
u8* title_memory(usize block) {
  static u8* const base =
      static_cast<u8*>(VirtualAlloc(nullptr, 4 * 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
  return base + block * 65536;
}
}  // namespace

TEST(gpu_resource_sizes_and_footprints) {
  const ob::This dev = gpu::device::device();
  // A buffer: its width, 64 KiB aligned.
  CHECK(rs::footprint(buffer(100)) == rs::AllocationInfo(65536, 65536));
  CHECK(rs::footprint(buffer(65537)) == rs::AllocationInfo(131072, 65536));
  CHECK(!rs::footprint(buffer(0)));
  auto odd = buffer(100);
  odd.alignment = 3 << 16;
  CHECK(!rs::footprint(odd));
  odd.alignment = 1 << 20;
  CHECK(rs::footprint(odd) == rs::AllocationInfo(65536, 1 << 20));
  // A texture: the console layout's size and alignment (4 KiB modes align to 4 KiB).
  const auto t = tex2d(256, 256, 28, 0);
  const auto layout = rs::texture_layout(t);
  REQUIRE(layout.has_value());
  const auto f = rs::footprint(t);
  REQUIRE(f.has_value());
  CHECK(f->alignment == layout->alignment && f->alignment == 4096);
  CHECK(f->size >= layout->size && f->size % 4096 == 0 && f->size - layout->size < 4096);
  CHECK(f->size >= 256 * 256 * 4 * 4 / 3);
  // A target picks a 64 KiB mode; the layout field names a mode or linear; others are refused.
  CHECK(rs::footprint(tex2d(256, 256, 28, 1, 1))->alignment == 65536);
  auto linear = tex2d(64, 64, 28, 1);
  linear.layout = 1;
  CHECK(rs::texture_layout(linear)->planes[0].layout.desc.swizzle == tex::Swizzle::kLinear);
  linear.layout = 0x100 | 9;
  CHECK(rs::texture_layout(linear)->planes[0].layout.desc.swizzle == tex::Swizzle::k64kbS);
  linear.layout = 0x209;
  CHECK(!rs::texture_layout(linear));
  CHECK(!rs::texture_layout(buffer(16)));
  auto wide = tex2d(u64{1} << 33, 4, 28, 1);
  CHECK(!rs::texture_layout(wide));
  // A format the layout library does not know (96-bit): every mip packed, 64 KiB aligned; 4 MiB for multisampled.
  auto packed = tex2d(16, 16, 6, 1);
  CHECK(!rs::texture_layout(packed));
  CHECK(rs::footprint(packed) == rs::AllocationInfo(65536, 65536));
  packed.mip_levels = 0;  // 16, 8, 4, 2, 1: 341 texels of 12 bytes
  packed.width = 256;
  packed.height = 256;
  packed.depth_or_array_size = 2;
  CHECK(rs::footprint(packed)->size == ((u64{87381} * 12 * 2 + 65535) & ~u64{65535}));
  packed.sample_count = 4;
  CHECK(rs::footprint(packed)->alignment == (4 << 20));
  CHECK(!rs::footprint(tex2d(16, 16, 66, 1)));  // 1-bit: no size

  // Placed one after another, through the device (the value returns through a hidden first argument).
  const rs::ResourceDesc two[2] = {buffer(100), tex2d(256, 256, 28, 1, 1)};
  rs::AllocationInfo info{};
  CHECK(at<AllocationInfoFn>(dev, 25)(&info, dev, 0, 2, two) == &info);
  const u64 target = rs::footprint(two[1])->size;
  CHECK(info == rs::AllocationInfo(65536 + target, 65536));
  rs::ResourceDesc1 newer[3] = {rs::ResourceDesc1::from_desc(two[1]), rs::ResourceDesc1::from_desc(two[0]),
                                rs::ResourceDesc1::from_desc(tex2d(16, 16, 66, 1))};
  // The mip region is not part of the size.
  newer[0].mip_region[0] = 4;
  newer[0].mip_region[1] = 4;
  newer[0].mip_region[2] = 1;
  rs::AllocationInfo1 each[3] = {};
  at<AllocationInfo2Fn>(dev, 108)(&info, dev, 0, 2, newer, each);
  CHECK(info == rs::AllocationInfo(target + 65536, 65536));
  CHECK(each[0] == rs::AllocationInfo1(0, 65536, target) && each[1] == rs::AllocationInfo1(target, 65536, 65536));
  at<AllocationInfo2Fn>(dev, 108)(&info, dev, 0, 3, newer, each);
  CHECK(info == rs::AllocationInfo(~u64{0}, 0) && each[2] == rs::AllocationInfo1(~u64{0}, 0, ~u64{0}));
  at<AllocationInfoFn>(dev, 25)(&info, dev, 0, 5, nullptr);
  CHECK(info == rs::AllocationInfo(0, 65536));

  // Copyable footprints: rows 256-byte, subresources 512-byte aligned.
  const auto bc = tex2d(256, 256, 71, 3);
  rs::PlacedFootprint fp[4];
  u32 rows[4];
  u64 row_sizes[4];
  u64 total = 0;
  at<Footprints>(dev, 38)(dev, &bc, 0, 3, 0, fp, rows, row_sizes, &total);
  CHECK(fp[0] == rs::PlacedFootprint(0, 71, 256, 256, 1, 512) && rows[0] == 64 && row_sizes[0] == 512);
  CHECK(fp[1] == rs::PlacedFootprint(32768, 71, 128, 128, 1, 256) && rows[1] == 32 && row_sizes[1] == 256);
  CHECK(fp[2] == rs::PlacedFootprint(40960, 71, 64, 64, 1, 256) && rows[2] == 16 && row_sizes[2] == 128);
  CHECK(total == 44928);
  // Past the last subresource, an unknown format, no description: all ones.
  at<Footprints>(dev, 38)(dev, &bc, 2, 2, 100, fp, rows, row_sizes, &total);
  CHECK(fp[0].offset == 512 && fp[1].offset == ~u64{0} && rows[1] == ~u32{0} && row_sizes[1] == ~u64{0});
  CHECK(total == ~u64{0});
  at<Footprints>(dev, 38)(dev, nullptr, 0, 1, 0, nullptr, nullptr, nullptr, &total);
  CHECK(total == ~u64{0});
  const auto b = buffer(1000);
  at<Footprints>(dev, 38)(dev, &b, 0, 1, 7, fp, rows, row_sizes, &total);
  CHECK(fp[0] == rs::PlacedFootprint(512, 0, 1000, 1, 1, 1024) && rows[0] == 1 && row_sizes[0] == 1000);
  CHECK(total == 505 + 1000);
  // A footprint's bytes in a buffer and its rows as the host wants them.
  const rs::PlacedFootprint rowed{64, 28, 10, 4, 2, 48};
  CHECK(rowed.bytes() == u64{48 * 7 + 40});
  const auto host_rows = rowed.host_rows();
  REQUIRE(host_rows.has_value());
  CHECK(host_rows->host == rs::PlacedFootprint(0, 28, 10, 4, 2, 256));
  CHECK((host_rows->sizes == std::array<u64, 4>{256 * 8, 40, 8, 48}));
  CHECK(!rs::PlacedFootprint(0, 66, 1, 1, 1, 1).bytes());

  // What a standard heap type is as a custom heap.
  rs::HeapProperties p{};
  CHECK(at<CustomHeapFn>(dev, 26)(&p, dev, 0, 1) == &p && p == rs::HeapProperties(4, 1, 1, 1, 1));
  at<CustomHeapFn>(dev, 26)(&p, dev, 3, 2);
  CHECK(p == rs::HeapProperties(4, 3, 1, 3, 3));
  at<CustomHeapFn>(dev, 26)(&p, dev, 1, 9);
  CHECK(p == rs::HeapProperties(4, 0, 0, 1, 1));
  CHECK(at<CustomHeapFn>(dev, 26)(nullptr, dev, 1, 1) == nullptr);

  // The host's description: no console layout or flags, depth loses unordered access and is typeless where
  // shaders may read it, the console's 16-bit depth-stencil becomes the 24-bit one, sRGB with unordered
  // access is typeless.
  auto d = tex2d(64, 64, 40, 1, 2 | 4 | 0x100);
  d.layout = 0x109;
  d.alignment = 65536;
  auto h = rs::host_desc(d);
  CHECK(h.layout == 0 && h.alignment == 0 && h.flags == 2 && h.format == 39);
  d.flags = 2 | 8;
  CHECK(rs::host_desc(d).format == 40);
  d.format = 118;
  d.flags = 2;
  CHECK(rs::host_desc(d).format == 44);
  d.format = 29;
  d.flags = 4;
  CHECK(rs::host_desc(d).format == 27);
  d.flags = 0;
  CHECK(rs::host_desc(d).format == 29);
  CHECK(!rs::placed_host_desc(words(buffer(64))) && rs::placed_host_desc(words(d))->format == 29);

  // Placed descriptions as words.
  rs::Words w = words(tex2d(1024, 512, 28, 11));
  w[1] = 0xdead;
  w[13] = 0xbeef;
  const rs::Words keyed = rs::placed_desc_key(w);
  CHECK(keyed[1] == 0 && keyed[13] == 0 && keyed == words(tex2d(1024, 512, 28, 11)));
  rs::ResourceDesc from;
  std::memcpy(&from, rs::placed_desc_from(keyed, 3, 11).data(), sizeof from);
  CHECK(from.width == 128 && from.height == 64 && from.mip_levels == 8);
  std::memcpy(&from, rs::placed_desc_from(keyed, 40, 11).data(), sizeof from);
  CHECK(from.width == 1 && from.height == 1 && from.mip_levels == 1);
  const auto whole = rs::placed_bytes(keyed);
  REQUIRE(whole.has_value());
  CHECK(whole == rs::footprint(tex2d(1024, 512, 28, 11))->size);
  CHECK(rs::placed_bytes_from(keyed, 0) == whole);
  const auto tail = rs::placed_bytes_from(keyed, 4);
  CHECK(tail.has_value() && *tail < *whole && *tail > 0 && *tail % 4096 == 0);
  CHECK(!rs::placed_bytes(words(buffer(64))) && !rs::placed_layout(words(buffer(64))));
  CHECK(rs::placed_layout(keyed)->mips.size() == 11);
  const u32 view2d[6] = {28, 4, 0x1688, 0, 3, 8};
  const u32 view_buffer[6] = {0, 1, 0x1688, 0, 3, 8};
  const u32 deep[6] = {28, 9, 0x1688, 0, 40, 1};
  CHECK(rs::first_mip(view2d) == 3 && rs::first_mip(view_buffer) == 0 && rs::first_mip(deep) == 15);
  CHECK(rs::first_mip(std::span(view2d, 4)) == 0);

  // The layouts of creation states.
  CHECK(br::state_layout(0) == br::kLayoutCommon && br::state_layout(0x4) == br::kLayoutRenderTarget);
  CHECK(br::state_layout(0x10) == br::kLayoutDepthStencilWrite && br::state_layout(0xc0) == br::kLayoutShaderResource);
  CHECK(br::state_layout(0xac3) == br::kLayoutGenericRead && br::state_layout(0xe0) == br::kLayoutDirectGenericRead);
  CHECK(br::state_layout(0x0200'0400) == br::kLayoutCopyDest);
  CHECK(br::made_in(br::kLayoutShaderResource, false) == br::kLayoutGenericRead);
  CHECK(br::made_in(br::kLayoutUnorderedAccess, true) == br::kLayoutCommon);
  CHECK(br::made_in(br::kLayoutUnorderedAccess, false) == br::kLayoutUnorderedAccess);
  CHECK(br::made_in(br::kLayoutUndefined, false) == br::kLayoutCommon && br::made_in(31, false) == br::kLayoutCommon);
  CHECK(gpu::host_states::legal_for(2, 0x4 | 0x8 | 0x10 | 0x40) == (0x10 | 0x40));
  CHECK(gpu::host_states::legal_for(1 | 4 | 8, 0x4 | 0x8 | 0x10 | 0x40) == (0x4 | 0x8));
}

TEST(gpu_resource_heaps_and_placed_resources) {
  const ob::This dev = gpu::device::device();
  rs::set_resource_hooks(seeing());
  rs::HeapDesc hd{u64{1} << 20, kUpload, 0, 0x44};
  ob::This heap = nullptr;
  CHECK(at<CreateHeap>(dev, 28)(dev, &hd, &rs::kHeapIids[0], &heap) == ob::kOk);
  REQUIRE(heap != nullptr);
  ob::This same = nullptr;
  CHECK(at<Query>(heap, 0)(heap, &gpu::kPageableIids[1], &same) == ob::kOk && same == heap);
  CHECK(at<Query>(heap, 0)(heap, &rs::kResourceIids[0], &same) == ob::kNoInterface);
  CHECK(drop(heap) == 1);
  rs::HeapDesc got{};
  at<GetHeapDesc>(heap, 8)(heap, &got);
  CHECK(got.size == hd.size && got.properties == kUpload && got.flags == 0x44);
  // Bad descriptions.
  CHECK(at<CreateHeap>(dev, 28)(dev, nullptr, &rs::kHeapIids[0], &same) == ob::kInvalidArg);
  hd.alignment = 3 << 16;
  CHECK(at<CreateHeap>(dev, 28)(dev, &hd, &rs::kHeapIids[0], &same) == ob::kInvalidArg);
  hd.alignment = 0;
  hd.size = 0;
  CHECK(at<CreateHeap>(dev, 28)(dev, &hd, &rs::kHeapIids[0], &same) == ob::kInvalidArg);
  hd.size = 65536;
  CHECK(at<CreateHeap>(dev, 28)(dev, &hd, &rs::kHeapIids[0], nullptr) == ob::kFalse);
  CHECK(at<CreateHeap>(dev, 28)(dev, &hd, &rs::kResourceIids[0], &same) == ob::kNoInterface);

  // Two buffers in it: their addresses are the heap's memory, 64 KiB apart, zeroed and the title's to write.
  const auto b = buffer(1000);
  ob::This first = nullptr, second = nullptr;
  CHECK(at<CreatePlaced>(dev, 29)(dev, heap, 0, &b, 0, nullptr, &rs::kResourceIids[0], &first) == ob::kOk);
  CHECK(at<CreatePlaced>(dev, 29)(dev, heap, 0x30000, &b, 0, nullptr, &rs::kResourceIids[3], &second) == ob::kOk);
  REQUIRE(first != nullptr && second != nullptr);
  CHECK(rs::is_resource(first) && !rs::is_resource(heap) && !rs::is_resource(nullptr));
  CHECK(address_of(second) == address_of(first) + 0x30000 && address_of(first) % 65536 == 0);
  u8* mapped = nullptr;
  CHECK(at<Map>(second, 8)(second, 0, nullptr, &mapped) == ob::kOk);
  CHECK(reinterpret_cast<u64>(mapped) == address_of(second) && mapped[0] == 0 && mapped[999] == 0);
  mapped[999] = 7;
  CHECK(at<Map>(second, 8)(second, 0, nullptr, nullptr) == ob::kOk);
  at<Unmap>(second, 9)(second, 0, nullptr);
  CHECK(g_seen.mapped.empty() && g_seen.unmapped.empty());  // buffers have no texture events
  CHECK(rs::buffer_bytes(second) == std::pair(mapped, u64{1000}) && !rs::texture_memory(second));
  CHECK(rs::creation(second) == rs::Creation::Heap && !rs::host_waits(second) && rs::host_resource(second) == nullptr);
  // A buffer is the shadow's from its creation to its end.
  REQUIRE(g_seen.registered.size() == 2);
  CHECK(g_seen.registered[1] == std::pair(reinterpret_cast<usize>(second), address_of(second)));
  // The resource has its heap's properties and flags, and its own description.
  rs::HeapProperties p{};
  u32 flags = 0;
  CHECK(at<HeapPropertiesFn>(second, 14)(second, &p, &flags) == ob::kOk && p == kUpload && flags == 0x44);
  CHECK(at<HeapPropertiesFn>(second, 14)(second, nullptr, nullptr) == ob::kOk);
  rs::ResourceDesc rd{};
  at<GetDesc>(second, 10)(second, &rd);
  CHECK(rd.width == 1000 && rd.dimension == fm::kBuffer);
  CHECK(at<Query>(second, 0)(second, &rs::kResourceIids[0], &same) == ob::kOk && same == second);
  CHECK(drop(second) == 1);
  CHECK(at<Query>(second, 0)(second, &rs::kHeapIids[0], &same) == ob::kNoInterface);
  // What does not fit: an offset off its alignment, a range past the end, no size, no heap.
  CHECK(at<CreatePlaced>(dev, 29)(dev, heap, 0x1000, &b, 0, nullptr, &rs::kResourceIids[0], &same) == ob::kInvalidArg);
  CHECK(at<CreatePlaced>(dev, 29)(dev, heap, 0x100000, &b, 0, nullptr, &rs::kResourceIids[0], &same) ==
        ob::kInvalidArg);
  const auto none = buffer(0);
  CHECK(at<CreatePlaced>(dev, 29)(dev, heap, 0, &none, 0, nullptr, &rs::kResourceIids[0], &same) == ob::kInvalidArg);
  CHECK(at<CreatePlaced>(dev, 29)(dev, nullptr, 0, &b, 0, nullptr, &rs::kResourceIids[0], &same) == ob::kInvalidArg);
  CHECK(at<CreatePlaced>(dev, 29)(dev, heap, 0, nullptr, 0, nullptr, &rs::kResourceIids[0], &same) == ob::kInvalidArg);
  // An unknown interface: the resource is dropped again, and lets go of the heap and the shadow.
  const usize before = g_seen.unregistered.size();
  CHECK(at<CreatePlaced>(dev, 29)(dev, heap, 0, &b, 0, nullptr, &rs::kHeapIids[0], &same) == ob::kNoInterface);
  CHECK(g_seen.unregistered.size() == before + 1);
  // Each placed resource holds the heap: it outlives the title's release, and goes with the last of them.
  CHECK(drop(heap) == 2);
  CHECK(mapped[999] == 7);
  CHECK(drop(first) == 0);
  const usize second_key = reinterpret_cast<usize>(second);
  const u64 second_at = address_of(second);
  CHECK(drop(second) == 0);
  CHECK(g_seen.unregistered.back() == std::pair(second_key, second_at));
  rs::set_resource_hooks({});
}

TEST(gpu_resource_committed_and_the_title_allocator) {
  const ob::This dev = gpu::device::device();
  rs::set_resource_hooks(seeing());
  // A texture the title fills: memory of ours, zeroed; its contents come from the title's events.
  const auto t = tex2d(64, 64, 28, 1);
  const u32 clear[5] = {28, 0, 0, 0, 0};
  ob::This tex = nullptr;
  CHECK(at<CreateCommitted>(dev, 27)(dev, &kDefault, 0x10, &t, 0, clear, &rs::kResourceIids[0], &tex) == ob::kOk);
  REQUIRE(tex != nullptr);
  CHECK(rs::creation(tex) == rs::Creation::Committed && rs::title_fills(tex) && rs::evented(tex));
  CHECK(!rs::addressed(tex) && !rs::made_for_views(tex) && !rs::depth_and_unordered(tex) && !rs::lock_excluded(tex));
  CHECK(g_seen.created.size() == 1 && g_seen.created[0] == std::pair(tex, rs::Creation::Committed));
  CHECK(g_seen.registered.empty() && g_seen.changed.empty());
  CHECK(rs::shape(tex) == "2D 64x64x1 levels 1 format 28 flags 0x0 samples 1");
  const auto memory = rs::texture_memory(tex);
  REQUIRE(memory.has_value());
  CHECK(reinterpret_cast<u64>(memory->first) == address_of(tex) && memory->second.width == 64);
  CHECK(!rs::buffer_bytes(tex) && address_of(tex) % 4096 == 0);
  CHECK(memory->first[0] == 0 && memory->first[64 * 64 * 4 - 1] == 0);
  rs::HeapProperties p{};
  u32 flags = 0;
  at<HeapPropertiesFn>(tex, 14)(tex, &p, &flags);
  CHECK(p == kDefault && flags == 0x10);
  // Its map opens and its unmap is the title's statement.
  u8* mapped = nullptr;
  CHECK(at<Map>(tex, 8)(tex, 0, nullptr, &mapped) == ob::kOk && mapped == memory->first);
  at<Unmap>(tex, 9)(tex, 0, nullptr);
  CHECK(g_seen.mapped == std::vector{tex} && g_seen.unmapped == std::vector{tex});
  // No host: its copy waits until asked for, is refused, and is not asked for again.
  CHECK(rs::host_waits(tex) && !rs::host_copy_made(tex) && !rs::host_copy_stated(tex));
  CHECK(rs::host_resource(tex) == nullptr && !rs::host_side(tex) && !rs::host_copy(tex));
  CHECK(!rs::host_waits(tex) && !rs::view_format(tex) && !rs::stands_in(tex));
  CHECK(rs::twin_resource(tex) == nullptr && rs::twin_plane_resource(tex) == nullptr);
  CHECK(!rs::host_wrote(tex) && rs::note_host_written(tex) && !rs::note_host_written(tex) && rs::host_wrote(tex));
  CHECK(rs::follow_locks(tex) && !rs::follow_locks(tex));
  CHECK(drop(tex) == 0);
  CHECK(g_seen.released == std::vector{tex} && !rs::host_copy_stated(tex));

  // A depth texture shaders also write: the host writes it, so it is found by the address of its memory.
  auto depth = tex2d(64, 64, 40, 1, 2 | 4);
  ob::This d = nullptr;
  CHECK(at<CreateCommitted>(dev, 76)(dev, &kDefault, 0, &depth, 0x10, nullptr, &rs::kResourceIids[1], &d) == ob::kOk);
  REQUIRE(d != nullptr);
  CHECK(rs::depth_and_unordered(d) && !rs::title_fills(d) && !rs::evented(d) && rs::lock_excluded(d) == "depth");
  CHECK(rs::object_at(address_of(d)) == rs::ObjectAt::HostWritten && !rs::object_at(address_of(d) + 1));
  CHECK(g_seen.changed == std::vector{address_of(d)});
  const u64 depth_at = address_of(d);
  CHECK(drop(d) == 0);
  CHECK(!rs::object_at(depth_at) && g_seen.changed.size() == 2);
  depth.flags = 0;
  depth.sample_count = 4;
  depth.format = 28;
  CHECK(at<CreateCommitted>(dev, 27)(dev, &kDefault, 0, &depth, 0, nullptr, &rs::kResourceIids[0], &d) == ob::kOk);
  CHECK(rs::lock_excluded(d) == "multisampled");
  CHECK(drop(d) == 0);

  // Bad arguments; the castable list of the newer creation is counted.
  CHECK(at<CreateCommitted>(dev, 27)(dev, nullptr, 0, &t, 0, nullptr, &rs::kResourceIids[0], &d) == ob::kInvalidArg);
  CHECK(at<CreateCommitted>(dev, 27)(dev, &kDefault, 0, nullptr, 0, nullptr, &rs::kResourceIids[0], &d) ==
        ob::kInvalidArg);
  const auto unsized = tex2d(16, 16, 66, 1);
  CHECK(at<CreateCommitted>(dev, 27)(dev, &kDefault, 0, &unsized, 0, nullptr, &rs::kResourceIids[0], &d) ==
        ob::kInvalidArg);
  CHECK(at<CreateCommitted>(dev, 27)(dev, &kDefault, 0, &t, 0, nullptr, &rs::kResourceIids[0], nullptr) == ob::kFalse);
  const u32 casts[2] = {29, 91};
  CHECK(at<CreateCommitted3>(dev, 127)(dev, &kDefault, 0, D1(t), br::kLayoutShaderResource, nullptr, nullptr, 2, casts,
                                       &rs::kResourceIids[0], &d) == ob::kOk);
  CHECK(g_seen.title_lists == 1 && rs::creation(d) == rs::Creation::Committed);
  CHECK(drop(d) == 0);
  CHECK(at<CreateCommitted3>(dev, 127)(dev, &kDefault, 0, D1(t), 0, nullptr, nullptr, 0, casts, &rs::kResourceIids[0],
                                       &d) == ob::kOk);
  CHECK(g_seen.title_lists == 1);
  CHECK(drop(d) == 0);

  // With the title's allocator named, committed memory comes from it (zeroed here) and goes back there,
  // with the attributes: the graphics allocator, 2 MiB pages from 2 MiB up, the alignment, the memory type.
  static u8* handed = nullptr;
  rs::use_allocator(
      [](usize size, u64 attributes) -> void* {
        ++g_seen.allocs;
        g_seen.attributes = attributes;
        handed = static_cast<u8*>(_aligned_malloc(size, 65536));
        if (handed != nullptr) std::memset(handed, 0xcc, size);
        return handed;
      },
      [](void* at_, u64 attributes) {
        ++g_seen.frees;
        if (attributes == g_seen.attributes && at_ == handed) _aligned_free(at_);
      });
  rs::use_allocator(nullptr, nullptr);  // the first naming stays
  ob::This big = nullptr;
  const auto three_mib = buffer(3 << 20);
  CHECK(at<CreateCommitted>(dev, 27)(dev, &kDefault, 0, &three_mib, 0, nullptr, &rs::kResourceIids[0], &big) ==
        ob::kOk);
  REQUIRE(big != nullptr);
  CHECK(g_seen.allocs == 1 && address_of(big) == reinterpret_cast<u64>(handed));
  CHECK(g_seen.attributes == ((u64{128} << 16) | (2 << 14) | (16 << 24) | (u64{1} << 29)));
  CHECK(handed[0] == 0 && handed[(3 << 20) - 1] == 0);
  CHECK(drop(big) == 0 && g_seen.frees == 1);
  const auto tiny = buffer(100);
  CHECK(at<CreateCommitted>(dev, 27)(dev, &kUpload, 0, &tiny, 0, nullptr, &rs::kResourceIids[0], &big) == ob::kOk);
  CHECK(g_seen.attributes == ((u64{128} << 16) | (1 << 14) | (16 << 24) | (u64{3} << 29)));
  CHECK(drop(big) == 0 && g_seen.frees == 2);
  // A heap the title makes is memory of ours all the same.
  rs::HeapDesc hd{65536, kUpload, 0, 0};
  ob::This heap = nullptr;
  CHECK(at<CreateHeap>(dev, 28)(dev, &hd, &rs::kHeapIids[0], &heap) == ob::kOk && g_seen.allocs == 2);
  CHECK(drop(heap) == 0 && g_seen.frees == 2);
  rs::detail::reset_allocator();

  // Zeroed memory for other parts (descriptor heaps): any power of two.
  auto m = rs::Memory::zeroed(100, 4096);
  REQUIRE(m.has_value());
  CHECK(m->address() % 4096 == 0 && m->data()[0] == 0 && m->data()[99] == 0 && !m->attributes());
  rs::Memory moved = std::move(*m);
  CHECK(moved.address() % 4096 == 0 && m->data() == nullptr);
  CHECK(rs::Memory::zeroed(0, 4096).error() == ob::kInvalidArg);
  CHECK(rs::Memory::zeroed(100, 24).error() == ob::kInvalidArg);
  CHECK(rs::Memory::zeroed(~u64{0} >> 1, 4096).error() == ob::kInvalidArg);
  rs::set_resource_hooks({});
}

TEST(gpu_resource_water_target_hold_checks_identity_and_lifetime) {
  struct Restore {
    rs::ResourceHooks saved = rs::resource_hooks();
    ~Restore() { rs::set_resource_hooks(saved); }
  } restore;
  static usize forgotten;
  forgotten = 0;
  rs::ResourceHooks hooks{};
  hooks.copyback_buffers_forget = [](usize id) {
    forgotten = id;
    CHECK(!rs::TextureHold(id));
  };
  rs::set_resource_hooks(hooks);

  const usize memory = reinterpret_cast<usize>(title_memory(3));
  const D1 desc(tex2d(64, 64, 28, 1, 4));
  ob::This texture = nullptr;
  const auto made = rs::create_at_address(nullptr, memory, desc, 0, nullptr, &rs::kResourceIids[0], &texture);
  REQUIRE(made == ob::kOk && texture != nullptr);
  const usize id = reinterpret_cast<usize>(texture);
  ob::Object foreign(texture->table());
  foreign.refs.store(1);
  CHECK(rs::is_resource(&foreign));
  CHECK(!rs::TextureHold(reinterpret_cast<usize>(&foreign)));
  CHECK(!rs::TextureHold(0));
  CHECK(!rs::TextureHold(1));
  CHECK(!rs::TextureHold(memory));
  CHECK(texture->refs.load() == 1);
  {
    rs::TextureHold hold(id);
    CHECK(hold && texture->refs.load() == 2);
    CHECK(hold.release());
    CHECK(!hold);
  }
  CHECK(texture->refs.load() == 1);
  {
    rs::TextureHold automatic(id);
    CHECK(automatic && texture->refs.load() == 2);
  }
  CHECK(texture->refs.load() == 1);
  // Both overlapping requests can publish a result while the title owns it.
  {
    rs::TextureHold first(id), second(id);
    REQUIRE(first && second && texture->refs.load() == 3);
    CHECK(first.release());
    CHECK(!first.release());
    CHECK(second.release());
    CHECK(texture->refs.load() == 1 && forgotten == 0);
  }
  // After the last external release, neither request may publish a pointer
  // and a third request may not borrow the remaining temporary references.
  rs::TextureHold during_setup(id), overlapping(id);
  REQUIRE(during_setup && overlapping);
  CHECK(drop(texture) == 2);
  CHECK(!rs::TextureHold(id));
  CHECK(!overlapping.release());
  CHECK(!rs::TextureHold(id));
  CHECK(forgotten == 0);
  CHECK(!during_setup.release());
  CHECK(forgotten == id);
  CHECK(!rs::TextureHold(id));
}

TEST(gpu_resource_at_addresses_and_placed_views) {
  const ob::This dev = gpu::device::device();
  auto hooks = seeing();
  static bool pair_on = false;
  hooks.formatviews_pair = [](u32 written, u32 read) { return pair_on && written == 41 && read == 67; };
  rs::set_resource_hooks(hooks);
  const u64 here = reinterpret_cast<u64>(title_memory(0));
  // The title's object at an address of its own: a view of that memory.
  const auto t = tex2d(64, 64, 28, 1);
  ob::This object = nullptr;
  CHECK(at<CreateAtAddress>(dev, 133)(dev, here, D1(t), 0, nullptr, &rs::kResourceIids[0], &object) == ob::kOk);
  REQUIRE(object != nullptr);
  CHECK(address_of(object) == here && rs::creation(object) == rs::Creation::Address && rs::addressed(object));
  CHECK(rs::evented(object) && rs::object_at(here) == rs::ObjectAt::Created);
  CHECK(g_seen.created.back() == std::pair(object, rs::Creation::Address) && g_seen.changed == std::vector{here});
  rs::HeapProperties p{};
  u32 flags = 9;
  at<HeapPropertiesFn>(object, 14)(object, &p, &flags);
  CHECK(p == kDefault && flags == 0);
  CHECK(at<CreateAtAddress>(dev, 133)(dev, 0, D1(t), 0, nullptr, &rs::kResourceIids[0], &object) == ob::kInvalidArg);
  CHECK(at<CreateAtAddress>(dev, 133)(dev, here, nullptr, 0, nullptr, &rs::kResourceIids[0], &object) ==
        ob::kInvalidArg);

  // A view placed in that memory has a texture of ours, one per description whatever the filler words,
  // kept for the run; it lies within the object, so it takes its contents from the object's events.
  const u64 placed_before = rs::placed_textures();
  rs::Words w = words(tex2d(32, 32, 28, 1));
  const ob::This view = rs::texture_at(here, w);
  REQUIRE(view != nullptr);
  CHECK(view != object && rs::made_for_views(view) && rs::creation(view) == rs::Creation::PlacedView);
  CHECK(!rs::addressed(view) && rs::evented(view) && address_of(view) == here);
  CHECK(g_seen.created.back() == std::pair(view, rs::Creation::PlacedView));
  w[1] = 0x1111;
  CHECK(rs::texture_at(here, w) == view);
  w[13] = 0x2222;
  CHECK(rs::texture_at(here, w) == view);
  CHECK(rs::placed_textures() == placed_before + 1);
  CHECK(rs::texture_at(here, words(buffer(64))) == nullptr);
  // One larger than the object is not covered by its events.
  const ob::This larger = rs::texture_at(here, words(tex2d(128, 128, 28, 1)));
  REQUIRE(larger != nullptr);
  CHECK(!rs::evented(larger));
  // The textures the title fills at that address: those for placed views, then its own.
  const auto found = rs::textures_at(here);
  REQUIRE(found.size() == 3);
  CHECK(found[0].placed && found[1].placed && !found[2].placed && found[2].resource == object);
  CHECK(found[2].desc.width == 64 && found[2].host == nullptr);
  CHECK(rs::textures_at(here + 4096).empty());
  CHECK(rs::alias_of(view) == nullptr && rs::alias_of(object) == nullptr && rs::alias_of(nullptr) == nullptr);
  CHECK(drop(object) == 0);
  CHECK(!rs::object_at(here) && rs::textures_at(here).size() == 2 && g_seen.changed.size() == 2);

  // A texture the host writes at an address, and a view placed there in another format of the same
  // texel width: the view shows the written texture.
  const u64 there = reinterpret_cast<u64>(title_memory(2));
  const auto written = tex2d(32, 32, 41, 1, 4);  // R32_FLOAT, unordered access
  ob::This target = nullptr;
  CHECK(at<CreateAtAddress>(dev, 133)(dev, there, D1(written), 0, nullptr, &rs::kResourceIids[0], &target) == ob::kOk);
  REQUIRE(target != nullptr);
  CHECK(rs::object_at(there) == rs::ObjectAt::HostWritten && !rs::evented(target) && rs::textures_at(there).empty());
  const rs::Words read = words(tex2d(32, 32, 67, 1));  // R9G9B9E5
  const ob::This alias = rs::texture_at(there, read);
  REQUIRE(alias != nullptr);
  CHECK(rs::alias_of(alias) == target);
  const ob::This other_size = rs::texture_at(there, words(tex2d(16, 16, 67, 1)));
  const ob::This other_width = rs::texture_at(there, words(tex2d(32, 32, 49, 1)));  // 16 bits a texel
  CHECK(rs::alias_of(other_size) == nullptr && rs::alias_of(other_width) == nullptr);
  // With the pair table casting one format to the other: the written texture itself, if its host copy is
  // castable (none here: no host); other shapes are left to the copy; other pairs are not asked.
  CHECK(!rs::cast_at(there, read, 67));
  pair_on = true;
  const auto cast = rs::cast_at(there, read, 67);
  REQUIRE(cast.has_value());
  CHECK(!cast->has_value() && cast->error() == rs::Left::NotCastable);
  const auto shape = rs::cast_at(there, words(tex2d(16, 16, 67, 1)), 67);
  CHECK(shape.has_value() && !shape->has_value() && shape->error() == rs::Left::Shape);
  CHECK(!rs::cast_at(there, read, 28) && !rs::cast_at(there + 8, read, 67));
  pair_on = false;
  CHECK(drop(target) == 0);
  CHECK(!rs::object_at(there) && rs::alias_of(alias) == nullptr);

  // A buffer at an address is the shadow's like any other.
  const auto b = buffer(256);
  ob::This buf = nullptr;
  CHECK(at<CreateAtAddress>(dev, 133)(dev, there, D1(b), 0, nullptr, &rs::kResourceIids[0], &buf) == ob::kOk);
  CHECK(g_seen.registered.back() == std::pair(reinterpret_cast<usize>(buf), there) && !rs::object_at(there));
  CHECK(rs::buffer_bytes(buf) == std::pair(reinterpret_cast<u8*>(there), u64{256}));
  CHECK(drop(buf) == 0);

  // At a handle (`mips`): a mip handle is success with no object; a refusal is out of memory.
  const u64 handle = rs::kHandleBit | 0x1234;
  ob::This none = dev;
  CHECK(at<CreateAtAddress>(dev, 133)(dev, handle, D1(t), 0, nullptr, &rs::kResourceIids[0], &none) == ob::kOk);
  CHECK(none == nullptr);
  hooks.mips_object_asked = [](u64, const rs::Words&, u32) { return rs::AtHandle{rs::AtHandle::Refused}; };
  rs::set_resource_hooks(hooks);
  CHECK(at<CreateAtAddress>(dev, 133)(dev, handle, D1(t), 0, nullptr, &rs::kResourceIids[0], &none) ==
        ob::kOutOfMemory);
  rs::set_resource_hooks({});
}

// ---- Through the host's d3d12.dll ----

namespace {
ID3D12Device* g_device = nullptr;
ID3D12Device10* g_device10 = nullptr;

// The host's device, if this machine has one with enhanced barriers.
bool host_device() {
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  if (FAILED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device))))
    return false;
  D3D12_FEATURE_DATA_D3D12_OPTIONS12 options{};
  if (FAILED(g_device->QueryInterface(__uuidof(ID3D12Device10), reinterpret_cast<void**>(&g_device10))) ||
      FAILED(g_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, &options, sizeof options)) ||
      !options.EnhancedBarriersSupported) {
    if (g_device10 != nullptr) g_device10->Release();
    g_device->Release();
    g_device = nullptr;
    g_device10 = nullptr;
    return false;
  }
  return true;
}

ID3D12Resource* uav_buffer(u64 bytes) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC desc{};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = bytes == 0 ? 1 : bytes;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  ID3D12Resource* buffer = nullptr;
  g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                    __uuidof(ID3D12Resource), reinterpret_cast<void**>(&buffer));
  return buffer;
}

static_assert(sizeof(D3D12_PLACED_SUBRESOURCE_FOOTPRINT) == sizeof(rs::PlacedFootprint));

// Whether the device method lays `desc` out in an upload buffer as the host's device does.
bool footprints_as_host(const rs::ResourceDesc& desc, u32 count, u64 base) {
  const ob::This dev = gpu::device::device();
  std::vector<rs::PlacedFootprint> ours(count);
  std::vector<u32> rows(count);
  std::vector<u64> row_sizes(count);
  u64 total = 0;
  at<Footprints>(dev, 38)(dev, &desc, 0, count, base, ours.data(), rows.data(), row_sizes.data(), &total);
  D3D12_RESOURCE_DESC host;
  std::memcpy(&host, &desc, sizeof host);
  host.Layout = desc.dimension == fm::kBuffer ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR : D3D12_TEXTURE_LAYOUT_UNKNOWN;
  std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> theirs(count);
  std::vector<UINT> their_rows(count);
  std::vector<UINT64> their_sizes(count);
  UINT64 their_total = 0;
  g_device->GetCopyableFootprints(&host, 0, count, base, theirs.data(), their_rows.data(), their_sizes.data(),
                                  &their_total);
  bool same = total == their_total;
  for (u32 i = 0; i < count; ++i) {
    const auto& f = theirs[i];
    same = same && ours[i] == rs::PlacedFootprint(f.Offset, static_cast<u32>(f.Footprint.Format), f.Footprint.Width,
                                                   f.Footprint.Height, f.Footprint.Depth, f.Footprint.RowPitch);
    same = same && rows[i] == their_rows[i] && row_sizes[i] == their_sizes[i];
  }
  if (!same)
    std::printf("  footprints differ from the host's: format %u, %u subresources, base %llu: first offset %llu "
                "(host %llu), total %llu (host %llu)\n",
                desc.format, count, base, ours[0].offset, theirs[0].Offset, total, their_total);
  return same;
}

using Shape = std::array<u32, 3>;
u32 g_made_events = 0, g_slots_made = 0, g_gone = 0;
ID3D12Resource* g_handle_texture = nullptr;
}  // namespace

TEST(gpu_resource_host_copies_through_host_d3d12) {
  if (!host_device()) {
    std::printf("  (no host D3D12 device with enhanced barriers: host copies not tested)\n");
    return;
  }
  // The host hands one device per adapter to the whole process: what other tests hold of the host's
  // (their own devices, heaps, lists) counts on this one too. Its count now, with this test's two
  // references, is what the end is measured against.
  g_device->AddRef();
  const ULONG held_at_start = g_device->Release();
  const ob::This dev = gpu::device::device();
  auto hooks = seeing();
  hooks.host_device = [] { return g_device; };
  hooks.host_device10 = [] { return g_device10; };
  hooks.host_uav_buffer = &uav_buffer;
  hooks.host_retire = [](std::shared_ptr<void> object) {
    ++g_seen.retired;
    object.reset();
  };
  hooks.texevents_object_made = [](ob::This, const std::shared_ptr<rs::HostTexture>& host) {
    ++g_made_events;
    host->feed();
  };
  hooks.descriptor_texture_made = [](usize) { ++g_slots_made; };
  hooks.descriptor_waits = [](usize) { return true; };
  rs::set_resource_hooks(hooks);
  g_made_events = g_slots_made = g_gone = 0;

  // Upload layouts are the host device's own, for PC formats.
  CHECK(footprints_as_host(tex2d(256, 256, 28, 9), 9, 0));
  CHECK(footprints_as_host(tex2d(256, 128, 71, 8), 8, 1024));
  CHECK(footprints_as_host(tex2d(16, 16, 10, 2, 0, 3), 6, 4096));
  CHECK(footprints_as_host(tex2d(1, 1, 61, 1), 1, 512));
  auto volume = tex2d(32, 32, 28, 3);
  volume.dimension = fm::kTexture3d;
  volume.depth_or_array_size = 8;
  CHECK(footprints_as_host(volume, 3, 0));
  CHECK(footprints_as_host(buffer(1000), 1, 0));
  // (From a base that is no multiple of 512 the two differ: the host places relative to the base, the
  // layer, as the Rust, aligns the offset itself; gpu_resource_sizes_and_footprints pins the layer's.)

  const u64 copies = rs::g_copies_made.load();
  const u64 alive = rs::g_host_textures[0].load();
  const u64 alive_bytes = rs::g_host_textures[1].load();
  // A texture the title fills: no host copy until its first use; then one like it, in the layout of its
  // creation state, filled from title memory (it is the title's events').
  const auto t = tex2d(64, 64, 28, 3);
  ob::This tex = nullptr;
  CHECK(at<CreateCommitted>(dev, 27)(dev, &kDefault, 0, &t, 0x400, nullptr, &rs::kResourceIids[0], &tex) == ob::kOk);
  REQUIRE(tex != nullptr);
  CHECK(rs::host_waits(tex) && !rs::host_copy_made(tex) && rs::g_copies_made.load() == copies);
  CHECK(rs::host_copy_stated(tex));  // slots wait for it: made now
  auto host = rs::host_copy_made(tex);
  REQUIRE(host != nullptr);
  CHECK(!rs::host_waits(tex) && !rs::host_copy_stated(tex) && rs::g_copies_made.load() == copies + 1);
  CHECK(rs::g_host_textures[0].load() == alive + 1 && rs::g_host_textures[1].load() == alive_bytes + host->bytes());
  CHECK(g_made_events == 1 && g_slots_made == 1 && host->fed() && host->filled());
  CHECK(rs::host_resource(tex) == host->texture && rs::host_copy(tex) == host && rs::host_side(tex).twin == nullptr);
  const D3D12_RESOURCE_DESC made = host->texture->GetDesc();
  CHECK(made.Width == 64 && made.Height == 64 && made.MipLevels == 3 && made.Format == DXGI_FORMAT_R8G8B8A8_UNORM);
  CHECK(made.Flags == D3D12_RESOURCE_FLAG_NONE && host->flags() == 0 && host->bytes() >= 64 * 64 * 4);
  CHECK((host->shape() == Shape{3, 1, 1}) && !host->rest() && host->casts().empty());
  CHECK(!rs::view_format(tex) && !rs::stands_in(tex));
  // Its layouts: one for all until a barrier names a subresource apart, and one again once they agree.
  using Range = std::pair<std::array<u32, 6>, u32>;
  using Ranges = std::vector<Range>;
  CHECK((host->layouts() == Ranges{{br::kWhole, br::kLayoutCopyDest}}));
  host->stated({1, 0, 0, 0, 0, 0}, br::kLayoutCopyDest);
  CHECK(host->layouts().size() == 1);
  host->stated({1, 0, 0, 0, 0, 0}, br::kLayoutGenericRead);
  CHECK((host->layouts() == Ranges{{{0, 0, 0, 0, 0, 0}, br::kLayoutCopyDest},
                                              {{1, 0, 0, 0, 0, 0}, br::kLayoutGenericRead},
                                              {{2, 0, 0, 0, 0, 0}, br::kLayoutCopyDest}}));
  host->stated({9, 0, 0, 0, 0, 0}, br::kLayoutCommon);  // past the end: nothing
  host->stated({0, 1, 0, 1, 0, 1}, br::kLayoutGenericRead);
  host->stated({2, 7, 0, 9, 0, 9}, br::kLayoutGenericRead);  // clipped to the texture
  CHECK((host->layouts() == Ranges{{br::kWhole, br::kLayoutGenericRead}}));
  host->stated({0, 2, 0, 1, 0, 1}, br::kLayoutCommon);
  CHECK(host->layouts().size() == 3);
  host->stated(br::kWhole, br::kLayoutCommon);
  CHECK((host->layouts() == Ranges{{br::kWhole, br::kLayoutCommon}}));
  // Released by the title while a list still holds the host copy: retired, alive until the list lets go.
  CHECK(drop(tex) == 0);
  CHECK(g_seen.retired == 1 && rs::g_host_textures[0].load() == alive + 1);
  host.reset();
  CHECK(rs::g_host_textures[0].load() == alive && rs::g_host_textures[1].load() == alive_bytes);

  // A depth texture shaders read: typeless on the host, in the layout of its creation state, with the
  // title's clear value; its views name the title's format.
  const auto depth = tex2d(128, 64, 40, 1, 2);
  const u32 clear[5] = {40, 0x3f800000, 0, 0, 0};
  ob::This d = nullptr;
  CHECK(at<CreateCommitted>(dev, 27)(dev, &kDefault, 0, &depth, 0x10, clear, &rs::kResourceIids[0], &d) == ob::kOk);
  ID3D12Resource* const depth_host = rs::host_resource(d);
  REQUIRE(depth_host != nullptr);
  CHECK(depth_host->GetDesc().Format == DXGI_FORMAT_R32_TYPELESS);
  CHECK(depth_host->GetDesc().Flags == D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
  CHECK(rs::view_format(d) == 40u && rs::twin_resource(d) == nullptr && !rs::host_copy(d)->filled());
  CHECK((rs::host_copy(d)->layouts() == Ranges{{br::kWhole, br::kLayoutDepthStencilWrite}}));
  CHECK(g_made_events == 1);  // not the title's events'
  CHECK(drop(d) == 0);

  // A depth texture shaders also write: the host copy loses the unordered access, a colour twin of the
  // depth format's family takes it, resting in the unordered access state.
  const u64 twins = rs::g_twins[0].load();
  const u64 both = rs::g_depth_unordered[0].load();
  const auto written = tex2d(128, 64, 40, 2, 2 | 4);
  CHECK(at<CreateCommitted3>(dev, 127)(dev, &kDefault, 0, D1(written), br::kLayoutUnorderedAccess, nullptr, nullptr, 0,
                                       nullptr, &rs::kResourceIids[0], &d) == ob::kOk);
  rs::Made side = rs::host_side(d);
  REQUIRE(side && side.twin != nullptr);
  CHECK(rs::g_twins[0].load() == twins + 1 && rs::g_depth_unordered[0].load() == both + 1);
  CHECK(side.host->texture->GetDesc().Flags == D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
  CHECK((side.host->layouts() == Ranges{{br::kWhole, br::kLayoutCommon}}));
  const D3D12_RESOURCE_DESC colour = side.twin->colour->texture->GetDesc();
  CHECK(colour.Format == DXGI_FORMAT_R32_TYPELESS && colour.Flags == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  CHECK(colour.Width == 128 && colour.Height == 64 && colour.MipLevels == 2);
  CHECK(side.twin->colour->rest() == 8u && side.twin->through == nullptr && side.twin->plane == nullptr);
  CHECK(rs::twin_resource(d) == side.twin->colour->texture && rs::twin_plane_resource(d) == nullptr);
  const u32 retired = g_seen.retired;
  CHECK(drop(d) == 0);
  CHECK(g_seen.retired == retired + 2 && rs::g_twins[0].load() == twins + 1);  // the test still holds them
  side = {};
  CHECK(rs::g_twins[0].load() == twins);

  // The console's 16-bit depth with stencil: the 24-bit one on the host; a twin for each plane (R8 for
  // the stencil plane, copied through a buffer; R16 for the depth plane).
  const auto stencil = tex2d(64, 64, 118, 1, 2 | 4);
  CHECK(at<CreateCommitted>(dev, 27)(dev, &kDefault, 0, &stencil, 0x10, nullptr, &rs::kResourceIids[0], &d) == ob::kOk);
  {
    const rs::Made planes = rs::host_side(d);
    REQUIRE(planes && planes.twin != nullptr);
    CHECK(planes.host->texture->GetDesc().Format == DXGI_FORMAT_R24G8_TYPELESS);
    CHECK((planes.host->shape() == Shape{1, 1, 2}) && rs::view_format(d) == 45u);
    CHECK(planes.twin->colour->texture->GetDesc().Format == DXGI_FORMAT_R8_TYPELESS);
    CHECK(planes.twin->through != nullptr && planes.twin->through->GetDesc().Width >= 64 * 64);
    REQUIRE(planes.twin->plane != nullptr);
    CHECK(planes.twin->plane->texture->GetDesc().Format == DXGI_FORMAT_R16_TYPELESS);
    CHECK(rs::twin_plane_resource(d) == planes.twin->plane->texture && planes.twin->plane->rest() == 8u);
  }
  CHECK(drop(d) == 0);
  CHECK(rs::g_twins[0].load() == twins);
  // A multisampled one gets no twin.
  auto samples = tex2d(64, 64, 40, 1, 2 | 4);
  samples.sample_count = 4;
  const u64 without = rs::g_twins[1].load();
  CHECK(at<CreateCommitted>(dev, 27)(dev, &kDefault, 0, &samples, 0x10, nullptr, &rs::kResourceIids[0], &d) == ob::kOk);
  CHECK(rs::host_resource(d) != nullptr && rs::twin_resource(d) == nullptr && rs::g_twins[1].load() == without + 1);
  CHECK(rs::host_resource(d)->GetDesc().SampleDesc.Count == 4);
  CHECK(drop(d) == 0);

  // An sRGB texture with unordered access is typeless on the host; a description the host refuses is
  // refused once, and not asked for again.
  const auto srgb = tex2d(32, 32, 29, 1, 4);
  CHECK(at<CreateCommitted>(dev, 27)(dev, &kDefault, 0, &srgb, 0, nullptr, &rs::kResourceIids[0], &d) == ob::kOk);
  CHECK(rs::host_resource(d) != nullptr && rs::host_resource(d)->GetDesc().Format == DXGI_FORMAT_R8G8B8A8_TYPELESS);
  CHECK(rs::view_format(d) == 29u);
  CHECK(drop(d) == 0);
  const auto refused = tex2d(64, 64, 71, 1, 1);  // a block-compressed render target
  CHECK(at<CreateCommitted>(dev, 27)(dev, &kDefault, 0, &refused, 0, nullptr, &rs::kResourceIids[0], &d) == ob::kOk);
  CHECK(rs::host_waits(d) && rs::host_resource(d) == nullptr && !rs::host_waits(d) && !rs::host_copy(d));
  CHECK(drop(d) == 0);

  // An object at a loaded handle (`mips`): its host copy is the handle's own texture, resting in the
  // handle's state; it has no memory, and its GPU address is the handle.
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC loaded{};
  loaded.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  loaded.Width = 16;
  loaded.Height = 16;
  loaded.DepthOrArraySize = 1;
  loaded.MipLevels = 1;
  loaded.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  loaded.SampleDesc.Count = 1;
  REQUIRE(SUCCEEDED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &loaded,
                                                      D3D12_RESOURCE_STATE_COMMON, nullptr, __uuidof(ID3D12Resource),
                                                      reinterpret_cast<void**>(&g_handle_texture))));
  hooks.mips_object_asked = [](u64, const rs::Words&, u32) {
    g_handle_texture->AddRef();
    return rs::AtHandle{rs::AtHandle::Loaded, g_handle_texture, 0x80};
  };
  hooks.mips_object_gone = [](u64) { ++g_gone; };
  hooks.mips_object_mapped = [](u64) { ++g_gone; };
  rs::set_resource_hooks(hooks);
  const u64 handle = rs::kHandleBit | 0x77;
  const u64 bytes_before = rs::g_host_textures[1].load();
  CHECK(at<CreateAtAddress>(dev, 133)(dev, handle, D1(t), 0, nullptr, &rs::kResourceIids[0], &d) == ob::kOk);
  REQUIRE(d != nullptr);
  CHECK(rs::host_resource(d) == g_handle_texture && rs::host_copy(d)->rest() == 0x80u && rs::host_copy(d)->bytes() == 0);
  CHECK(rs::g_host_textures[1].load() == bytes_before && rs::host_wrote(d) && !rs::texture_memory(d));
  CHECK(address_of(d) == handle && rs::creation(d) == rs::Creation::Address && !rs::addressed(d));
  u8* mapped = nullptr;
  CHECK(at<Map>(d, 8)(d, 0, nullptr, &mapped) == ob::kOk && reinterpret_cast<u64>(mapped) == handle && g_gone == 1);
  const usize unmapped = g_seen.unmapped.size();
  at<Unmap>(d, 9)(d, 0, nullptr);
  CHECK(g_seen.unmapped.size() == unmapped);
  CHECK(drop(d) == 0);
  CHECK(g_gone == 2);
  CHECK(g_handle_texture->Release() == 0);  // the object's reference went with it

  rs::set_resource_hooks({});
  g_device10->Release();
  CHECK(g_device->Release() == held_at_start - 2);  // nothing this test made of the host's is left alive
  g_device = nullptr;
  g_device10 = nullptr;
}

// resource.rs's texture_at_cache_tests.
TEST(gpu_resource_texture_at_cache_switch_and_bounds) {
  using rs::detail::parse_texture_at_cache;
  CHECK(!parse_texture_at_cache(std::nullopt));
  for (const char* off : {"", "0", "off", "FALSE", " no ", "invalid"}) CHECK(!parse_texture_at_cache(off));
  for (const char* on : {"1", "on", "TRUE", " yes "}) CHECK(parse_texture_at_cache(on));

  // Entries are by key (the filler words left out); what is not found is
  // not kept; a full cache starts over.
  rs::detail::TextureAtCache cache(2);
  static ob::Object a_object(nullptr), b_object(nullptr), c_object(nullptr), bad_object(nullptr);
  rs::Words raw_a{};
  raw_a[0] = 3;
  raw_a[1] = 0xDEAD'BEEF;
  raw_a[13] = 0xCAFE'BABE;
  rs::Words raw_a_other_filler = raw_a;
  raw_a_other_filler[1] = 0x1111'2222;
  raw_a_other_filler[13] = 0x3333'4444;
  const rs::Words key_a = rs::placed_desc_key(raw_a);
  CHECK(key_a == rs::placed_desc_key(raw_a_other_filler));
  rs::Words key_b = key_a, key_c = key_a;
  key_b[2] = 1024;
  key_c[2] = 2048;
  u32 misses = 0;
  const auto finds = [&](ob::This found) {
    return [&misses, found](u64, const rs::Words&) {
      ++misses;
      return found;
    };
  };
  CHECK(cache.get_or_insert_with(0x1000, key_a, finds(&a_object)) == &a_object && misses == 1);
  CHECK(cache.get_or_insert_with(0x1000, rs::placed_desc_key(raw_a_other_filler), finds(&bad_object)) == &a_object);
  CHECK(misses == 1);
  CHECK(cache.get_or_insert_with(0x2000, key_a, finds(nullptr)) == nullptr);
  CHECK(cache.get_or_insert_with(0x2000, key_a, finds(nullptr)) == nullptr);
  CHECK(misses == 3);
  CHECK(cache.get_or_insert_with(0x1000, key_b, finds(&b_object)) == &b_object && cache.size() == 2);
  CHECK(cache.get_or_insert_with(0x1000, key_c, finds(&c_object)) == &c_object && cache.size() == 1);
  CHECK(misses == 5);
}

// resource.rs's resource_desc1_tests: the newer description is the host's 64
// bytes, read wherever the title has it, its padding never part of a key.
TEST(gpu_resource_desc1_layout_strides_and_unaligned_reads) {
  rs::set_resource_hooks({});
  static_assert(sizeof(rs::ResourceDesc) == 56 && sizeof(rs::ResourceDesc1) == 64);
  rs::ResourceDesc1 descs[3] = {rs::ResourceDesc1::from_desc(buffer(256)),
                                rs::ResourceDesc1::from_desc(tex2d(512, 256, 28, 1)),
                                rs::ResourceDesc1::from_desc(buffer(192 * 1024))};
  const u32 regions[3][3] = {{1, 2, 3}, {4, 4, 1}, {8, 8, 1}};
  for (usize i = 0; i < 3; ++i) std::memcpy(descs[i].mip_region, regions[i], sizeof regions[i]);
  const rs::ResourceDesc plain[3] = {descs[0].as_desc(), descs[1].as_desc(), descs[2].as_desc()};
  rs::AllocationInfo expected{};
  rs::allocation_info(&expected, nullptr, 0, 3, plain);
  rs::AllocationInfo total{};
  rs::AllocationInfo1 each[3] = {};
  rs::allocation_info2(&total, nullptr, 0, 3, descs, each);
  constexpr u64 kKib64 = 65536;
  CHECK(each[0] == rs::AllocationInfo1(0, kKib64, kKib64));
  CHECK(each[1].size >= 512 * 256 * 4 && each[1].offset == kKib64);
  CHECK(each[2].offset == (each[1].offset + each[1].size + kKib64 - 1) / kKib64 * kKib64);
  CHECK(each[2].size == 192 * 1024 && each[2].alignment == kKib64);
  CHECK(total == expected && total.size == each[2].offset + each[2].size);

  // The same descriptions 4 bytes off an 8-byte boundary.
  alignas(8) u8 unaligned[4 + 3 * 64] = {};
  std::memcpy(unaligned + 4, descs, sizeof descs);
  const auto* const off = reinterpret_cast<const rs::ResourceDesc1*>(unaligned + 4);
  rs::AllocationInfo off_total{};
  rs::AllocationInfo1 off_each[3] = {};
  rs::allocation_info2(&off_total, nullptr, 0, 3, off, off_each);
  CHECK(off_total == total);
  for (usize i = 0; i < 3; ++i) CHECK(off_each[i] == each[i]);

  // The words of a description: its padding and its mip region left out.
  u32 raw[16];
  std::memset(raw, 0xa5, sizeof raw);  // what the title's stack held
  raw[0] = 3;                          // a 2D texture
  raw[2] = 0x1'0000;
  raw[3] = 0;
  raw[4] = 512;
  raw[5] = 0;
  raw[6] = 256;
  raw[7] = 1 | (4 << 16);  // one slice, 4 mips
  raw[8] = 28;
  raw[9] = 1;
  raw[10] = 0;
  raw[11] = 0;
  raw[12] = 0x4;  // unordered access
  raw[13] = 0xCAFE'BABE;
  raw[14] = 0xBAAD'F00D;
  raw[15] = 0x1234'5678;
  const rs::Words w = rs::detail::desc1_words(reinterpret_cast<const rs::ResourceDesc1*>(raw));
  CHECK(w[0] == 3 && w[1] == 0 && w[2] == 0x1'0000 && w[4] == 512 && w[6] == 256 && w[7] == (1 | (4 << 16)));
  CHECK(w[8] == 28 && w[9] == 1 && w[12] == 0x4 && w[13] == 0);
  CHECK(rs::placed_desc_key(w) == w);

  // The creations read one that is not aligned.
  rs::ResourceDesc1 one = rs::ResourceDesc1::from_desc(buffer(4096));
  one.mip_region[0] = 4;
  one.mip_region[1] = 8;
  one.mip_region[2] = 1;
  alignas(8) u8 one_bytes[4 + 64] = {};
  std::memcpy(one_bytes + 4, &one, sizeof one);
  const auto* const one_off = reinterpret_cast<const rs::ResourceDesc1*>(one_bytes + 4);
  const u32 casts[2] = {28, 29};
  ob::This out = nullptr;
  CHECK(rs::create_committed3(nullptr, &kDefault, 0, nullptr, 0, nullptr, nullptr, 0, nullptr, &rs::kResourceIids[0],
                              &out) == ob::kInvalidArg);
  CHECK(rs::create_committed3(nullptr, &kDefault, 0, one_off, 0, nullptr, nullptr, 2, casts, &rs::kResourceIids[0],
                              &out) == ob::kOk);
  REQUIRE(out != nullptr);
  rs::ResourceDesc got{};
  at<GetDesc>(out, 10)(out, &got);
  CHECK(got.dimension == fm::kBuffer && got.width == 4096);
  CHECK(drop(out) == 0);

  u8* const here = title_memory(3);
  ob::This placed = nullptr;
  CHECK(rs::create_at_address(nullptr, reinterpret_cast<u64>(here), nullptr, 0, nullptr, &rs::kResourceIids[0],
                              &placed) == ob::kInvalidArg);
  CHECK(rs::create_at_address(nullptr, 0, one_off, 0, nullptr, &rs::kResourceIids[0], &placed) == ob::kInvalidArg);
  CHECK(rs::create_at_address(nullptr, reinterpret_cast<u64>(here), one_off, 0, nullptr, &rs::kResourceIids[0],
                              &placed) == ob::kOk);
  REQUIRE(placed != nullptr);
  at<GetDesc>(placed, 10)(placed, &got);
  CHECK(got.dimension == fm::kBuffer && got.width == 4096 && address_of(placed) == reinterpret_cast<u64>(here));
  CHECK(drop(placed) == 0);
}

// resource.rs's desc1_entry_points_reject_sampler_feedback_formats.
TEST(gpu_resource_desc1_sampler_feedback_is_refused) {
  rs::set_resource_hooks({});
  constexpr u64 kKib64 = 65536, kMax = ~u64{0};
  u8* const here = title_memory(3);
  static ob::Object sentinel(nullptr);
  for (const u32 format : {189u, 190u}) {  // DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE, _MIP_REGION_USED_OPAQUE
    rs::ResourceDesc1 feedback = rs::ResourceDesc1::from_desc(tex2d(512, 256, format, 4, 0x4));
    feedback.mip_region[0] = 4;
    feedback.mip_region[1] = 4;
    feedback.mip_region[2] = 1;
    const rs::ResourceDesc1 descs[3] = {rs::ResourceDesc1::from_desc(buffer(256)), feedback,
                                        rs::ResourceDesc1::from_desc(tex2d(512, 256, 28, 1))};
    alignas(8) u8 unaligned[4 + 3 * 64] = {};
    std::memcpy(unaligned + 4, descs, sizeof descs);
    const auto* const all = reinterpret_cast<const rs::ResourceDesc1*>(unaligned + 4);
    const rs::ResourceDesc1* const one = all + 1;
    CHECK(!descs[0].is_sampler_feedback() && descs[1].is_sampler_feedback());

    rs::AllocationInfo total{123, 456};
    rs::AllocationInfo1 single{1, 2, 3};
    rs::allocation_info2(&total, nullptr, 0, 1, one, &single);
    CHECK(total == rs::AllocationInfo(kMax, 0) && single == rs::AllocationInfo1(kMax, 0, kMax));
    total = {123, 456};
    rs::AllocationInfo1 each[3] = {{11, 22, 33}, {11, 22, 33}, {11, 22, 33}};
    rs::allocation_info2(&total, nullptr, 0, 3, all, each);
    CHECK(total == rs::AllocationInfo(kMax, 0));
    CHECK(each[0] == rs::AllocationInfo1(0, kKib64, kKib64) && each[1] == rs::AllocationInfo1(kMax, 0, kMax));
    CHECK(each[2] == rs::AllocationInfo1(11, 22, 33));  // nothing after the one refused is placed

    const u32 casts[1] = {28};
    ob::This out = &sentinel;
    CHECK(rs::create_committed3(nullptr, &kDefault, 0, one, 0, nullptr, nullptr, 1, casts, &rs::kResourceIids[0],
                                &out) == ob::kNotImpl);
    CHECK(out == nullptr);
    CHECK(rs::create_committed3(nullptr, &kDefault, 0, one, 0, nullptr, nullptr, 0, nullptr, &rs::kResourceIids[0],
                                nullptr) == ob::kNotImpl);
    out = &sentinel;
    CHECK(rs::create_at_address(nullptr, reinterpret_cast<u64>(here), one, 0, nullptr, &rs::kResourceIids[0], &out) ==
          ob::kNotImpl);
    CHECK(out == nullptr);
    // Refused before the address is looked at.
    out = &sentinel;
    CHECK(rs::create_at_address(nullptr, 0, one, 0, nullptr, &rs::kResourceIids[0], &out) == ob::kNotImpl);
    CHECK(out == nullptr);
  }
}

// ---- Upstream #5557: a texture's layouts, its barriers' ranges saturated and bounded ----

namespace {
constexpr u32 kMaxU32 = 0xFFFF'FFFFu;
using LayoutRanges = std::vector<std::pair<std::array<u32, 6>, u32>>;
}  // namespace

TEST(gpu_resource_layouts_stated_saturates_overflowing_subresource_ranges) {
  const std::array<u32, 3> shape{4, 3, 2};
  rs::SubresourceLayouts layouts{10, {}};
  // A first mip, slice or plane past 0 with a count of u32 max saturates instead of wrapping.
  layouts.stated(shape, {1, kMaxU32, 0, 1, 0, 1}, 20);
  LayoutRanges r = layouts.ranges();
  REQUIRE(r.size() == 24);
  CHECK(r[0].second == 10);
  CHECK((r[1].second == 20 && r[2].second == 20 && r[3].second == 20));
  CHECK(std::all_of(r.begin() + 4, r.end(), [](const auto& e) { return e.second == 10; }));
  layouts.stated(shape, {0, 1, 1, kMaxU32, 0, 1}, 30);
  r = layouts.ranges();
  CHECK((r[0].second == 10 && r[4].second == 30 && r[8].second == 30 && r[12].second == 10));
  layouts.stated(shape, {0, 1, 0, 1, 1, kMaxU32}, 40);
  r = layouts.ranges();
  CHECK((r[12].second == 40 && r[16].second == 10));
}

TEST(gpu_resource_layouts_stated_collapses_full_ranges_and_whole_barrier) {
  const std::array<u32, 3> shape{3, 2, 2};
  rs::SubresourceLayouts layouts{1, {}};
  const LayoutRanges whole7{{br::kWhole, 7}}, whole5{{br::kWhole, 5}}, whole9{{br::kWhole, 9}};
  layouts.stated(shape, {0, 3, 0, 2, 0, 2}, 7);
  CHECK(layouts.ranges() == whole7);
  layouts.stated(shape, {2, 0, 0, 0, 0, 0}, 8);
  CHECK(layouts.ranges().size() == 12);
  layouts.stated(shape, {0, kMaxU32, 0, kMaxU32, 0, kMaxU32}, 5);
  CHECK(layouts.ranges() == whole5);
  layouts.stated(shape, {1, 0, 0, 0, 0, 0}, 6);
  CHECK(layouts.ranges().size() == 12);
  layouts.stated(shape, br::kWhole, 9);
  CHECK(layouts.ranges() == whole9);
}

TEST(gpu_resource_layouts_stated_ignores_empty_out_of_range_and_overflowing_shapes) {
  const std::array<u32, 3> shape{4, 2, 1};
  rs::SubresourceLayouts layouts{1, {}};
  layouts.stated(shape, {99, 0, 0, 0, 0, 0}, 2);
  layouts.stated(shape, {4, 1, 0, 1, 0, 1}, 2);
  layouts.stated(shape, {0, 1, 2, 1, 0, 1}, 2);
  layouts.stated(shape, {0, 1, 0, 1, 1, 1}, 2);
  CHECK(layouts.ranges() == (LayoutRanges{{br::kWhole, 1}}));
  rs::SubresourceLayouts degenerate{3, {}};
  degenerate.stated({0, 1, 1}, {0, 1, 0, 1, 0, 1}, 4);
  degenerate.stated({kMaxU32, 1, 1}, {0, 1, 0, 1, 0, 1}, 4);
  degenerate.stated({1, 0, 1}, br::kWhole, 5);
  CHECK(degenerate.ranges() == (LayoutRanges{{br::kWhole, 3}}));
  degenerate.stated({kMaxU32, kMaxU32, kMaxU32}, {0, 1, 0, 1, 0, 1}, 4);
  degenerate.stated({kMaxU32, 1, 1}, {0, 1, 0, 1, 0, 1}, 4);
  degenerate.stated({1, 0, 1}, br::kWhole, 5);
  CHECK(degenerate.ranges() == (LayoutRanges{{br::kWhole, 3}}));
}
