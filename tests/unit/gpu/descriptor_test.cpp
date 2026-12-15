// Descriptor heaps, views and copies through the device's table.
#include <windows.h>
#include <d3d12.h>

#include <atomic>
#include <barrier>
#include <cstring>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "check.h"
// (Conditions with commas of their own.)
#define CK(...) CHECK((__VA_ARGS__))
#define RQ(...) REQUIRE((__VA_ARGS__))
#include "larp/gpu/descriptor.h"
#include "larp/gpu/device.h"
#include "larp/gpu/list.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/resource.h"

using namespace larp;
namespace ob = larp::gpu::object;
namespace ds = larp::gpu::descriptor;

TEST(gpu_descriptor_slot_capture_alignment_and_writer) {
  alignas(32) std::array<u32, 24> data{};
  for (u32 k = 0; k < data.size(); ++k) data[k] = 0x12345600u + k;
  for (usize offset = 0; offset != 8; ++offset) {
    const auto got = ds::record_words(ds::capture_slot(reinterpret_cast<u64>(data.data() + offset)));
    for (usize k = 0; k < got.size(); ++k) CK(got[k] == data[k + offset]);
  }

  const u64 slot = reinterpret_cast<u64>(data.data());
  std::optional<ds::Writing> writing(std::in_place, slot);
  std::atomic<bool> entering{false}, finished{false};
  std::array<u32, 8> observed{};
  std::thread reader([&] {
    entering.store(true, std::memory_order_release);
    observed = ds::record_words(ds::capture_slot(slot));
    finished.store(true, std::memory_order_release);
  });
  while (!entering.load(std::memory_order_acquire)) std::this_thread::yield();
  Sleep(10);
  CK(!finished.load(std::memory_order_acquire));
  for (u32 i = 0; i < 8; ++i) data[i] = 0x45678900u + i;
  writing.reset();
  reader.join();
  for (usize i = 0; i < observed.size(); ++i) CK(observed[i] == data[i]);
}

namespace {
template <class F>
F at(ob::This o, usize slot) {
  return reinterpret_cast<F>(o->table()[slot]);
}

// A heap description with the placement newer titles pass after it.
struct Described {
  ds::HeapDesc desc;
  ds::Placement placement;
};
using Create = ob::Hresult (*)(ob::This, const ds::HeapDesc*, const ob::Iid*, ob::This*);
ob::This make_heap(u32 kind, u32 count, u32 flags, ds::Placement placement = {}) {
  const ob::This dev = gpu::device::device();
  const Described d{{kind, count, flags, 0}, placement};
  ob::This heap = nullptr;
  if (at<Create>(dev, 14)(dev, &d.desc, &ds::kHeapIids[0], &heap) != ob::kOk) return nullptr;
  return heap;
}
u32 drop_ref(ob::This o) { return at<u32 (*)(ob::This)>(o, 2)(o); }

// A stand-in host side: what was asked of it, in order.
struct Call {
  enum What { Make, Drop, Mirror, Remake, Unmake, Keeps, Release, Freed, Apart } what;
  u32 a = 0;
  u64 b = 0;
  ds::host::By by = ds::host::By::Write;
  friend bool operator==(const Call&, const Call&) = default;
};
std::vector<Call> g_calls;
bool g_make_none = false, g_keeps = false;
ds::host::HostHeap* fake_host() { return reinterpret_cast<ds::host::HostHeap*>(usize{0x1000}); }
ds::HostSide stand_in() {
  ds::HostSide s;
  s.make = [](bool sampler, u32 count) -> ds::host::HostHeap* {
    g_calls.push_back({Call::Make, count, sampler ? u64{1} : u64{0}});
    return g_make_none ? nullptr : fake_host();
  };
  s.drop = [](ds::host::HostHeap*) { g_calls.push_back({Call::Drop}); };
  s.mirror_by = [](const ds::host::HostHeap*, u32 index, u64 handle, ds::host::By by) {
    g_calls.push_back({Call::Mirror, index, handle, by});
  };
  s.remake = [](const ds::host::HostHeap*, u32 index, u64 handle, ds::host::By by) {
    g_calls.push_back({Call::Remake, index, handle, by});
  };
  s.unmake_shown = [](const ds::host::HostHeap*, u32 index, u64 handle, ID3D12Resource*) {
    g_calls.push_back({Call::Unmake, index, handle});
    return true;
  };
  s.keeps = [](const ds::host::HostHeap*, u32 index) {
    g_calls.push_back({Call::Keeps, index});
    return g_keeps;
  };
  s.release = [](const ds::host::HostHeap*, u32 first, u32 n) { g_calls.push_back({Call::Release, first, n}); };
  s.buffer_slot_freed = [](const ds::host::HostHeap*, u32 index) { g_calls.push_back({Call::Freed, index}); };
  s.apart = [](const ds::host::HostHeap*, u32 index, void (*f)(void*), void* context) {
    g_calls.push_back({Call::Apart, index});
    f(context);
  };
  return s;
}
u64 g_freeing = 0;
}  // namespace

TEST(gpu_descriptor_concurrent_view_reuse) {
  const auto hooks = ds::descriptor_hooks();
  ds::set_descriptor_hooks({});
  ds::detail::reset();
  const ds::View stable = ds::Shader{0x1000, std::nullopt};
  const ds::View old = ds::Shader{0x2000, std::nullopt};
  const auto keep = ds::detail::entry_kept(stable, 0);
  const auto stale = ds::detail::entry_kept(old, 0);
  std::barrier start(3);
  std::atomic<bool> bad{false};
  auto read = [&] {
    start.arrive_and_wait();
    for (int i = 0; i < 512; ++i) {
      const auto maybe = ds::view_at(stale[0], stale[1]);
      if ((maybe && *maybe != old) || ds::view_at(keep[0], keep[1]) != stable) bad.store(true);
    }
  };
  std::thread a(read), b(read);
  start.arrive_and_wait();
  ds::forget(0x2000);
  for (usize i = 0; i < 128; ++i) {
    const usize key = 0x3000 + i * 16;
    (void)ds::detail::entry_kept(ds::Shader{key, std::nullopt}, 0);
    ds::forget(key);
  }
  a.join();
  b.join();
  CK(!bad.load() && !ds::view_at(stale[0], stale[1]));
  ds::detail::reset();
  ds::set_descriptor_hooks(hooks);
}

TEST(gpu_descriptor_heaps) {
  gpu::device::install();  // a heap's parent is the device
  const ob::This dev = gpu::device::device();
  const auto create = at<Create>(dev, 14);
  const Described plain{{ds::kViews, 8, 0, 0}, {}};
  ob::This out = dev;
  // Bad arguments.
  CK(create(dev, nullptr, &ds::kHeapIids[0], &out) == ob::kInvalidArg);
  const Described bad{{4, 8, 0, 0}, {}};
  CK(create(dev, &bad.desc, &ds::kHeapIids[0], &out) == ob::kInvalidArg);
  CK(create(dev, &plain.desc, &gpu::device::kIid, &out) == ob::kNoInterface && out == nullptr);
  CK(create(dev, &plain.desc, &ds::kHeapIids[0], nullptr) == ob::kFalse);
  // Bytes per descriptor.
  const auto step = at<u32 (*)(ob::This, u32)>(dev, 15);
  CK(step(dev, 0) == 32 && step(dev, 1) == 16 && step(dev, 2) == 128 && step(dev, 3) == 128 && step(dev, 4) == 0);

  // A plain heap: zeroed memory of ours, the same start for the CPU and the GPU.
  const ob::This h = make_heap(ds::kViews, 8, 0);
  RQ(h != nullptr);
  ds::HeapDesc got{};
  at<void (*)(ob::This, ds::HeapDesc*)>(h, 8)(h, &got);
  at<void (*)(ob::This, ds::HeapDesc*)>(h, 8)(h, nullptr);
  CK(got.kind == ds::kViews && got.count == 8 && got.flags == 0 && got.nodes == 0);
  const u64 start = at<u64 (*)(ob::This)>(h, 9)(h);
  CK(start != 0 && start % 64 == 0 && at<u64 (*)(ob::This)>(h, 10)(h) == start);
  bool zero = true;
  for (usize i = 0; i < 8 * 32; ++i) zero = zero && reinterpret_cast<const u8*>(start)[i] == 0;
  CK(zero);
  const ds::Heap& heap = ds::heap_of(h);
  CK(ds::start_of(heap) == start && !ds::samplers(heap) && ds::end_of(heap) == start + 8 * 32);
  CK(ds::handle_of(heap, 0) == start && ds::handle_of(heap, 7) == start + 7 * 32 && !ds::handle_of(heap, 8));
  CK(ds::index_of(heap, start) == 0u && ds::index_of(heap, start + 7 * 32 + 31) == 7u);
  CK(!ds::index_of(heap, start + 8 * 32) && !ds::index_of(heap, start - 1));
  // Every interface of a heap, the device it came from, its count.
  for (const auto& iid : ds::kHeapIids) {
    using Query = ob::Hresult (*)(ob::This, const ob::Iid*, ob::This*);
    CK(at<Query>(h, 0)(h, &iid, &out) == ob::kOk && out == h);
    CK(drop_ref(h) == 1);
  }
  using Parent = ob::Hresult (*)(ob::This, const ob::Iid*, ob::This*);
  CK(at<Parent>(h, 7)(h, &gpu::device::kIid, &out) == ob::kOk && out == dev);
  // Not shader-visible: in no list, and no host heap is looked for.
  g_calls.clear();
  ds::set_host_side(stand_in());
  CK(!ds::detail::shader_slot(start) && ds::host_heap(heap) == nullptr && g_calls.empty());
  CK(drop_ref(h) == 0);

  // No descriptors: room for one, and no handle.
  const ob::This empty = make_heap(ds::kSamplers, 0, 0);
  RQ(empty != nullptr);
  CK(ds::samplers(ds::heap_of(empty)) && !ds::handle_of(ds::heap_of(empty), 0));
  CK(ds::end_of(ds::heap_of(empty)) == ds::start_of(ds::heap_of(empty)));
  CK(drop_ref(empty) == 0);

  // The title's own memory, told by a size that matches the count.
  alignas(64) static u8 own[4 * 16];
  const u64 own_at = reinterpret_cast<u64>(&own[0]);
  const ob::This placed = make_heap(ds::kSamplers, 4, 0, {own_at, sizeof own});
  RQ(placed != nullptr);
  CK(ds::start_of(ds::heap_of(placed)) == own_at && ds::handle_of(ds::heap_of(placed), 3) == own_at + 48);
  CK(drop_ref(placed) == 0);
  const ob::This not_placed = make_heap(ds::kSamplers, 4, 0, {own_at, sizeof own + 16});
  RQ(not_placed != nullptr);
  CK(ds::start_of(ds::heap_of(not_placed)) != own_at);
  CK(drop_ref(not_placed) == 0);

  // Target heaps are never shader-visible, whatever their flags.
  const ob::This targets = make_heap(ds::kTargets, 2, ds::kShaderVisible);
  RQ(targets != nullptr);
  CK(!ds::detail::shader_slot(ds::start_of(ds::heap_of(targets))) && ds::host_heap(ds::heap_of(targets)) == nullptr);
  CK(g_calls.empty() && drop_ref(targets) == 0);
  ds::set_host_side({});
}

TEST(gpu_descriptor_late_dynamic_release_ignores_reused_storage) {
  g_calls.clear();
  g_make_none = g_keeps = false;
  ds::set_host_side(stand_in());
  alignas(64) static u8 storage[16 * 32];
  const auto address = reinterpret_cast<u64>(storage);
  const auto create = [=] { return make_heap(ds::kViews, 16, ds::kShaderVisible, {address, sizeof storage}); };
  const ob::This old = create();
  RQ(old != nullptr);
  const usize prior = ds::heap_key(ds::heap_of(old));
  CK(prior != 0 && ds::host_heap(ds::heap_of(old)) == fake_host());
  CK(drop_ref(old) == 0);

  // Both the placed descriptor memory and the mock host address are reused.
  const ob::This fresh = create();
  RQ(fresh != nullptr);
  const usize current = ds::heap_key(ds::heap_of(fresh));
  CK(current != 0 && current != prior);
  CK(ds::start_of(ds::heap_of(fresh)) == address);
  CK(ds::host_heap(ds::heap_of(fresh)) == fake_host());
  g_calls.clear();
  ds::release_dynamic(prior, 20, 2);
  CK(g_calls.empty());
  ds::release_dynamic(current, 20, 2);
  const std::vector<Call> expected = {{Call::Release, 20, 2}};
  CK(g_calls == expected);
  CK(drop_ref(fresh) == 0);
  ds::set_host_side({});
  g_calls.clear();
}

TEST(gpu_descriptor_shader_heaps_and_their_host_heaps) {
  g_calls.clear();
  g_make_none = g_keeps = false;
  ds::set_host_side(stand_in());
  const ob::This h = make_heap(ds::kViews, 16, ds::kShaderVisible);
  const ob::This s = make_heap(ds::kSamplers, 4, ds::kShaderVisible);
  RQ(h != nullptr && s != nullptr);
  const ds::Heap& heap = ds::heap_of(h);
  const usize key = ds::heap_key(heap);
  const u64 start = ds::start_of(heap), sampler_start = ds::start_of(ds::heap_of(s));
  // Slots by address, in whichever heap holds them.
  const auto slot = ds::detail::shader_slot(start + 3 * 32 + 5);
  RQ(slot.has_value());
  CK(slot->heap == &heap && slot->index == 3);
  CK(!ds::detail::shader_slot(start + 16 * 32) && !ds::detail::shader_slot(0));
  const auto sampler_slot = ds::detail::shader_slot(sampler_start + 3 * 16);
  CK(sampler_slot && sampler_slot->heap == &ds::heap_of(s) && sampler_slot->index == 3);

  // Before the host heap is made, writes wait; nothing else reaches a host heap.
  ds::mirror_now(start + 2 * 32);
  ds::mirror_now(start + 9 * 32);
  ds::mirror_now(start + 99 * 32);  // outside
  ds::view_slot_freed(start);
  ds::view_slot_returning(start);
  ds::remake(start, ds::host::By::Draw);
  CK(!ds::unmake_shown(start, nullptr));
  ds::release_dynamic(key, 20, 2);
  CK(g_calls.empty());
  // Made on first use, from what was written so distant, in order; once.
  CK(ds::host_heap(heap) == fake_host() && ds::host_heap(heap) == fake_host());
  const std::vector<Call> made = {{Call::Make, 16, 0},
                                  {Call::Mirror, 2, start + 2 * 32, ds::host::By::Write},
                                  {Call::Mirror, 9, start + 9 * 32, ds::host::By::Write}};
  CK(g_calls == made);
  g_calls.clear();
  // From there on each reaches the host heap at once.
  ds::mirror_now(start + 5 * 32);
  ds::view_slot_freed(start + 6 * 32);
  ds::view_slot_returning(start + 7 * 32);  // keeps nothing: left
  g_keeps = true;
  ds::view_slot_returning(start + 7 * 32);
  ds::remake(start + 8 * 32, ds::host::By::Draw);
  CK(ds::unmake_shown(start + 4 * 32, nullptr));
  ds::release_dynamic(key, 20, 2);
  ds::release_dynamic(0, 20, 2);  // no heap of ours
  const std::vector<Call> after = {{Call::Mirror, 5, start + 5 * 32, ds::host::By::Drain},
                                   {Call::Freed, 6},
                                   {Call::Keeps, 7},
                                   {Call::Keeps, 7},
                                   {Call::Mirror, 7, start + 7 * 32, ds::host::By::Drain},
                                   {Call::Remake, 8, start + 8 * 32, ds::host::By::Draw},
                                   {Call::Unmake, 4, start + 4 * 32},
                                   {Call::Release, 20, 2}};
  CK(g_calls == after);
  g_calls.clear();
  // A heap the host makes none for: asked once, and its writes go nowhere.
  g_make_none = true;
  ds::mirror_now(sampler_start + 16);
  CK(ds::host_heap(ds::heap_of(s)) == nullptr && ds::host_heap(ds::heap_of(s)) == nullptr);
  ds::mirror_now(sampler_start + 16);
  ds::release_dynamic(ds::heap_key(ds::heap_of(s)), 0, 1);
  const std::vector<Call> none = {{Call::Make, 4, 1}};
  CK(g_calls == none);
  g_calls.clear();
  // The host heap goes with its heap, and the heap leaves the list.
  CK(drop_ref(s) == 0 && g_calls.empty());
  CK(drop_ref(h) == 0);
  const std::vector<Call> dropped = {{Call::Drop}};
  CK(g_calls == dropped && !ds::detail::shader_slot(start + 32));
  ds::release_dynamic(key, 20, 2);
  CK(g_calls == dropped);
  ds::set_host_side({});

  // The pool's free is told to the texture registry.
  ds::view_slot_freeing(7);  // no hook: nothing
  ds::DescriptorHooks hooks;
  hooks.texevents_slot_freed = [](u64 handle) { g_freeing = handle; };
  ds::set_descriptor_hooks(hooks);
  ds::view_slot_freeing(0x40);
  CK(g_freeing == 0x40);
  ds::set_descriptor_hooks({});

  // The translator's clamps for a host whose view heap ends in a given null slot.
  CK(ds::title_end(1'000'000) == 1'000'000 - (2 + (1u << 17) + (1u << 18)) && ds::title_end(100) == 0);
  ds::translate_as_host(999'999);
  CK(ds::view_heap_limit() == 999'999 && ds::view_title_limit() == 606'782);
  ds::translate_as_host(0);
  CK(ds::view_heap_limit() == 0 && ds::view_title_limit() == 0);
}

TEST(gpu_descriptor_target_and_depth_records) {
  const ob::This dev = gpu::device::device();
  const ob::This targets = make_heap(ds::kTargets, 2, 0);
  const ob::This depth = make_heap(ds::kDepth, 1, 0);
  RQ(targets != nullptr && depth != nullptr);
  const u64 t0 = *ds::handle_of(ds::heap_of(targets), 0), t1 = *ds::handle_of(ds::heap_of(targets), 1);
  const u64 d0 = *ds::handle_of(ds::heap_of(depth), 0);
  CK(t1 - t0 == 128);
  using CreateView = void (*)(ob::This, ob::This, const std::array<u32, 6>*, u64);
  const auto rtv = at<CreateView>(dev, 20), dsv = at<CreateView>(dev, 21);
  // Nothing recorded yet, and no slot at all.
  CK(!ds::rtv_record(t0) && !ds::dsv_record(t0) && !ds::rtv_record(0));
  const ob::This named = reinterpret_cast<ob::This>(usize{0x7000});
  // With a description: its words, the format as the host has it.
  const std::array<u32, 6> described = {28, 4, 3, 0, 0, 0};
  rtv(dev, named, &described, t0);
  rtv(dev, nullptr, nullptr, t1);
  rtv(dev, named, &described, 0);
  dsv(dev, named, &described, 0);
  const auto r0 = ds::rtv_record(t0), r1 = ds::rtv_record(t1);
  RQ(r0 && r1);
  CK(r0->resource == named && r0->described == 1 && r0->desc == described && !ds::dsv_record(t0));
  CK(r0->target_words() == described);
  // No description and no host copy: the host's own view.
  CK(r1->resource == nullptr && r1->described == 0 && !r1->target_words() && !r1->depth_words());
  // A depth view is recorded the same, under its own tag. The console's
  // 16-bit depth with stencil (118) is the host's 24-bit one (45).
  const std::array<u32, 6> depth_desc = {118, 3, 1, 2, 0, 0};
  dsv(dev, named, &depth_desc, d0);
  const auto z = ds::dsv_record(d0);
  RQ(z.has_value());
  CK(z->resource == named && z->described == 1 && !ds::rtv_record(d0));
  const std::array<u32, 6> host_depth = {45, 3, 1, 2, 0, 0};
  CK(z->depth_words() == host_depth);

  // What a command list asks through its hooks.
  const gpu::list::ListHooks before = gpu::list::list_hooks();
  ds::install();
  const gpu::list::ListHooks hooks = gpu::list::list_hooks();
  RQ(hooks.descriptor_rtv_record != nullptr && hooks.descriptor_dsv_record != nullptr);
  ob::This resource = nullptr;
  bool has = false;
  alignas(8) u32 words[6] = {};
  auto* const target_desc = reinterpret_cast<D3D12_RENDER_TARGET_VIEW_DESC*>(&words[0]);
  auto* const z_desc = reinterpret_cast<D3D12_DEPTH_STENCIL_VIEW_DESC*>(&words[0]);
  CK(hooks.descriptor_rtv_record(t0, &resource, target_desc, &has) && resource == named && has);
  CK(words[0] == 28 && words[1] == 4 && words[2] == 3);
  CK(hooks.descriptor_rtv_record(t1, &resource, target_desc, &has) && resource == nullptr && !has);
  CK(!hooks.descriptor_rtv_record(d0, &resource, target_desc, &has));
  CK(!hooks.descriptor_dsv_record(t0, &resource, z_desc, &has));
  CK(hooks.descriptor_dsv_record(d0, &resource, z_desc, &has) && resource == named && has);
  CK(words[0] == 45 && words[1] == 3 && words[2] == 1 && words[3] == 2);
  gpu::list::set_list_hooks(before);
  CK(drop_ref(targets) == 0 && drop_ref(depth) == 0);
}

namespace {
namespace rs = larp::gpu::resource;

ob::This committed(const rs::ResourceDesc& d) {
  const ob::This dev = gpu::device::device();
  using CreateCommitted = ob::Hresult (*)(ob::This, const rs::HeapProperties*, u32, const rs::ResourceDesc*, u32,
                                          const void*, const ob::Iid*, ob::This*);
  const rs::HeapProperties heap = {1, 0, 0, 1, 1};
  ob::This made = nullptr;
  if (at<CreateCommitted>(dev, 27)(dev, &heap, 0, &d, 0, nullptr, &rs::kResourceIids[0], &made) != ob::kOk)
    return nullptr;
  return made;
}
ob::This a_buffer(u64 width) {
  rs::ResourceDesc d{};
  d.dimension = gpu::formats::kBuffer;
  d.width = width;
  d.height = d.depth_or_array_size = d.mip_levels = 1;
  d.sample_count = d.layout = 1;
  return committed(d);
}
ob::This a_texture() {
  rs::ResourceDesc d{};
  d.dimension = gpu::formats::kTexture2d;
  d.width = d.height = 16;
  d.depth_or_array_size = d.mip_levels = 1;
  d.format = 28;
  d.sample_count = 1;
  return committed(d);
}
std::array<u32, 8> slot_words(u64 handle) {
  std::array<u32, 8> w{};
  ds::read_record(handle, w);
  return w;
}
// A placed view's descriptions: a resource of `dimension` and a view at `address`.
std::array<u32, 14> placed_resource(u32 dimension, u32 width) {
  std::array<u32, 14> r{};
  r[0] = dimension;
  r[4] = width;
  r[6] = 1;
  r[8] = 28;
  return r;
}
std::array<u32, 16> placed_view(u64 address, u32 dimension) {
  std::array<u32, 16> d{};
  d[1] = dimension;
  d[6] = 4;
  d[10] = static_cast<u32>(address);
  d[11] = static_cast<u32>(address >> 32);
  return d;
}

std::vector<std::pair<u32, u32>> g_forgot;
struct Event {
  enum What { Takes, PlacedEvent, Left, Writing, Written, MipView, TableFill } what;
  u64 a = 0;
  u64 b = 0;
  friend bool operator==(const Event&, const Event&) = default;
};
std::vector<Event> g_events;
bool g_takes = false;
std::array<u32, 8> g_seen_while_writing{};
std::atomic<bool> g_reader_done{false};
}  // namespace

TEST(gpu_descriptor_views_and_their_records) {
  ds::detail::reset();
  g_calls.clear();
  g_make_none = g_keeps = false;
  ds::set_host_side(stand_in());
  const ob::This dev = gpu::device::device();
  const ob::This h = make_heap(ds::kViews, 16, ds::kShaderVisible);
  const ob::This s = make_heap(ds::kSamplers, 4, ds::kShaderVisible);
  const ob::This quiet = make_heap(ds::kViews, 4, 0);
  RQ(h != nullptr && s != nullptr && quiet != nullptr);
  const u64 start = ds::start_of(ds::heap_of(h)), sampler_start = ds::start_of(ds::heap_of(s));
  const auto slot = [&](u32 i) { return start + u64{i} * 32; };
  CK(ds::host_heap(ds::heap_of(h)) == fake_host() && ds::host_heap(ds::heap_of(s)) == fake_host());
  g_calls.clear();
  const auto cbv = at<void (*)(ob::This, const std::array<u32, 4>*, u64)>(dev, 17);
  const auto srv = at<void (*)(ob::This, ob::This, const std::array<u32, 10>*, u64)>(dev, 18);
  const auto uav = at<void (*)(ob::This, ob::This, ob::This, const std::array<u32, 10>*, u64)>(dev, 19);
  const auto sampler = at<void (*)(ob::This, const std::array<u32, 13>*, u64)>(dev, 22);
  const auto sampler_x = at<void (*)(ob::This, const std::array<u32, 27>*, u64)>(dev, 61);

  // Nothing written: no view, no entry, no staged record.
  CK(!ds::view(slot(0)) && !ds::view(0) && !ds::entry_at(slot(0)) && !ds::entry_at(0) && !ds::staged_record(slot(0)));
  const auto empty_record = slot_words(slot(0));
  CK(!ds::view_from(empty_record) && !ds::staged_record_from(empty_record));

  // A constant buffer view is named whole in its record, and its host slot is asked for.
  const std::array<u32, 4> constants = {0x1234'5600, 0x7f, 0x300, 0};
  cbv(dev, &constants, slot(0));
  cbv(dev, nullptr, slot(1));
  cbv(dev, &constants, 0);
  const ds::View constant = ds::Constant{0x7f'1234'5600, 0x300};
  CK(ds::view(slot(0)) == constant && !ds::view(slot(1)));
  auto w = slot_words(slot(0));
  CK(w[0] == ds::kViewTag && ds::kind_of(w[2]) == ds::kConstant && w[3] == 0 && w[7] == 0);
  CK(!ds::entry_at(slot(0)) && !ds::staged_record(slot(0)) && ds::is_buffer(constant));
  CK(ds::view_from(w) == constant && !ds::staged_record_from(w));
  const std::vector<Call> wrote = {{Call::Mirror, 0, slot(0), ds::host::By::Write}};
  CK(g_calls == wrote);
  // One whose size has no code is a table entry.
  const std::array<u32, 4> odd = {0x1000, 0, (1u << 14) + 1, 0};
  cbv(dev, &odd, slot(1));
  CK(ds::view(slot(1)) == ds::View(ds::Constant{0x1000, (1u << 14) + 1}) && ds::entry_at(slot(1)) == 0u);
  CK(slot_words(slot(1))[2] == 1);

  // Views of resource objects are table entries: one per distinct view.
  const usize ra = 0x10000, rb = 0x20000, counter = 0x30000;
  const std::array<u32, 10> desc = {28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0};
  srv(dev, reinterpret_cast<ob::This>(ra), nullptr, slot(2));
  srv(dev, reinterpret_cast<ob::This>(ra), &desc, slot(3));
  srv(dev, reinterpret_cast<ob::This>(ra), nullptr, slot(4));
  uav(dev, reinterpret_cast<ob::This>(rb), reinterpret_cast<ob::This>(counter), &desc, slot(5));
  const auto e2 = ds::entry_at(slot(2)), e3 = ds::entry_at(slot(3)), e5 = ds::entry_at(slot(5));
  RQ(e2 && e3 && e5);
  CK(e2 == ds::entry_at(slot(4)) && e2 != e3 && e3 != e5 && e2 != e5);
  CK(ds::view(slot(2)) == ds::View(ds::Shader{ra, std::nullopt}) && ds::view(slot(3)) == ds::View(ds::Shader{ra, desc}));
  CK(ds::view(slot(5)) == ds::View(ds::Unordered{rb, counter, desc}));
  CK(ds::resources(*ds::view(slot(5))) == (std::array<usize, 2>{rb, counter}));
  CK(ds::resources(constant) == (std::array<usize, 2>{0, 0}));
  const auto staged = ds::staged_record(slot(3));
  RQ(staged.has_value());
  CK(staged->i == *e3 && staged->generation == 1 && staged->carried == (std::array<u32, 5>{}));
  const auto saved2 = slot_words(slot(2)), saved3 = slot_words(slot(3));
  CK(ds::view_from(saved2) == ds::view(slot(2)) && ds::view_from(saved3) == ds::view(slot(3)));
  auto carried_words = saved3;
  for (u32 i = 3; i < 8; ++i) carried_words[i] = i + 20;
  const auto decoded = ds::staged_record_from(carried_words);
  RQ(decoded.has_value());
  CK(decoded->i == staged->i && decoded->generation == staged->generation &&
     decoded->carried == (std::array<u32, 5>{23, 24, 25, 26, 27}));
  carried_words[0] = 0;
  CK(!ds::view_from(carried_words) && !ds::staged_record_from(carried_words));
  // A structure view names its top level; only a slot of a shader-visible heap answers.
  std::array<u32, 10> structure = {0, 11, 0x1688, 0, 0x9abc'def0, 0x12, 0, 0, 0, 0};
  srv(dev, nullptr, &structure, slot(6));
  srv(dev, nullptr, &structure, ds::start_of(ds::heap_of(quiet)));
  CK(ds::structure_view_at(slot(6)) == 0x12'9abc'def0u && !ds::structure_view_at(slot(3)));
  CK(!ds::structure_view_at(ds::start_of(ds::heap_of(quiet))) && !ds::structure_view_at(slot(15)));
  CK(ds::view(ds::start_of(ds::heap_of(quiet))) == ds::View(ds::Shader{0, structure}));

  // The title releases a resource: its views end, their entries are free under a new generation.
  ds::DescriptorHooks hooks;
  hooks.stage_forgot = [](u32 i, u32 generation) { g_forgot.emplace_back(i, generation); };
  ds::set_descriptor_hooks(hooks);
  g_forgot.clear();
  CK(ds::ended_count() == 0 && ds::ended_in(0, 0) == std::vector<u32>{});
  ds::forget(ra);
  CK(!ds::view(slot(2)) && !ds::view(slot(3)) && !ds::view(slot(4)) && ds::view(slot(5)).has_value());
  CK(ds::entry_at(slot(2)) == e2);  // the record still names the entry, which answers no more
  CK(ds::ended_count() == 2 && g_forgot.size() == 2 && g_forgot[0].second == 1);
  const auto ended = ds::ended_in(0, 2);
  RQ(ended.has_value());
  CK(ended->size() == 2 && (*ended)[0] == g_forgot[1].first && (*ended)[1] == g_forgot[0].first);
  CK(ds::ended_in(1, 2) == std::vector<u32>{g_forgot[1].first} && ds::ended_in(2, 2) == std::vector<u32>{});
  CK(ds::ended_in(0, 1) == std::vector<u32>{g_forgot[0].first});
  ds::forget(ra);  // nothing left to end
  CK(ds::ended_count() == 2);
  // A freed entry is taken again, under generation 2; the old records stay stale.
  srv(dev, reinterpret_cast<ob::This>(rb), nullptr, slot(7));
  const auto e7 = ds::entry_at(slot(7));
  CK((e7 == e2 || e7 == e3) && slot_words(slot(7))[2] == 2 && !ds::view(slot(2)) && !ds::view(slot(3)));
  CK(ds::view(slot(7)) == ds::View(ds::Shader{rb, std::nullopt}));
  // A captured index still needs its generation after the table slot is reused.
  CK(!ds::view_from(saved2) && !ds::view_from(saved3));
  CK(ds::view_from(slot_words(slot(7))) == ds::view(slot(7)));
  // A view goes with its counter too; its other resource's release then finds nothing of it.
  ds::forget(counter);
  CK(!ds::view(slot(5)) && ds::ended_count() == 3);
  ds::forget(rb);
  CK(!ds::view(slot(7)) && ds::ended_count() == 4);
  ds::set_descriptor_hooks({});

  // Samplers: 16-byte slots, whose last word is not the record's.
  std::memset(reinterpret_cast<void*>(sampler_start), 0xff, 64);
  std::array<u32, 13> plain{};
  plain[0] = 0x15;
  std::array<u32, 27> console{};
  console[1] = 2;
  g_calls.clear();
  sampler(dev, &plain, sampler_start);
  sampler_x(dev, &console, sampler_start + 16);
  sampler(dev, nullptr, sampler_start + 32);
  CK(ds::view(sampler_start) == ds::View(ds::Sampler{plain}));
  CK(ds::view(sampler_start + 16) == ds::View(ds::ConsoleSampler{console}) && !ds::view(sampler_start + 32));
  CK(reinterpret_cast<const u32*>(sampler_start)[3] == 0xffff'ffff && !ds::is_buffer(*ds::view(sampler_start)));
  const std::vector<Call> samplers = {{Call::Mirror, 0, sampler_start, ds::host::By::Write},
                                      {Call::Mirror, 1, sampler_start + 16, ds::host::By::Write}};
  CK(g_calls == samplers);

  // What a view reads: buffers by their object, textures not.
  const ob::This buffer = a_buffer(256), texture = a_texture();
  RQ(buffer != nullptr && texture != nullptr);
  CK(ds::is_buffer(ds::Shader{reinterpret_cast<usize>(buffer), desc}));
  CK(!ds::is_buffer(ds::Shader{reinterpret_cast<usize>(texture), desc}) && !ds::is_buffer(ds::Shader{0, desc}));
  CK(ds::is_buffer(ds::Unordered{reinterpret_cast<usize>(buffer), 0, desc}));
  CK(drop_ref(buffer) == 0 && drop_ref(texture) == 0);

  // A record is never read in parts: a reader waits out a write under way.
  {
    std::optional<ds::Writing> writing(std::in_place, slot(0));
    const HANDLE reader = CreateThread(
        nullptr, 0,
        [](void* at) -> DWORD {
          ds::read_record(reinterpret_cast<u64>(at), g_seen_while_writing);
          g_reader_done.store(true);
          return 0;
        },
        reinterpret_cast<void*>(slot(0)), 0, nullptr);
    RQ(reader != nullptr);
    Sleep(30);
    CK(!g_reader_done.load());
    writing.reset();
    CK(WaitForSingleObject(reader, 5000) == WAIT_OBJECT_0 && g_reader_done.load());
    CK(g_seen_while_writing[0] == ds::kViewTag);
    CloseHandle(reader);
  }
  ds::set_host_side({});
  // Heaps are released with their stand-in host heaps (no drop hook now).
  CK(drop_ref(h) == 0 && drop_ref(s) == 0 && drop_ref(quiet) == 0);
}

TEST(gpu_descriptor_placed_views_and_texture_events) {
  ds::detail::reset();
  g_calls.clear();
  g_events.clear();
  g_make_none = g_keeps = false;
  ds::set_host_side(stand_in());
  const ob::This dev = gpu::device::device();
  const ob::This h = make_heap(ds::kViews, 16, ds::kShaderVisible);
  RQ(h != nullptr);
  const u64 start = ds::start_of(ds::heap_of(h));
  const auto slot = [&](u32 i) { return start + u64{i} * 32; };
  CK(ds::host_heap(ds::heap_of(h)) == fake_host());
  g_calls.clear();
  using PlacedFn = void (*)(ob::This, const std::array<u32, 14>*, const std::array<u32, 16>*, u64);
  const auto placed_srv = at<PlacedFn>(dev, 70), placed_uav = at<PlacedFn>(dev, 71);
  ds::DescriptorHooks hooks;
  hooks.texevents_takes = [](const ds::View&) {
    g_events.push_back({Event::Takes});
    return g_takes;
  };
  hooks.texevents_placed = [](const ds::View&) { g_events.push_back({Event::PlacedEvent}); };
  hooks.texevents_left = [](const ds::View&) { g_events.push_back({Event::Left}); };
  hooks.texevents_slot_writing = [](u64 handle, u64 key) { g_events.push_back({Event::Writing, handle, key}); };
  hooks.texevents_slot_written = [](u64 handle) { g_events.push_back({Event::Written, handle}); };
  hooks.mips_view_of = [](const std::array<u32, 14>& resource, const std::array<u32, 16>& desc, u64 at_slot, bool via) {
    g_events.push_back({Event::MipView, at_slot, u64{resource[0]} << 32 | desc[10] | (via ? u64{1} << 40 : 0)});
  };
  hooks.stage_carry = [](const ds::View&, u32 i, u32 generation) {
    return std::array<u32, 5>{i, generation, 3, 4, 5};
  };
  hooks.tablefill_written = [](u64 dst, u64 len) { g_events.push_back({Event::TableFill, dst, len}); };
  ds::set_descriptor_hooks(hooks);

  // A buffer the title placed: its record names it whole, and carries what the staging gives.
  const auto buffer_of = placed_resource(1, 0x4000);
  const auto buffer_view = placed_view(0x12'3456'7000, 1);
  placed_srv(dev, &buffer_of, &buffer_view, slot(0));
  placed_srv(dev, nullptr, &buffer_view, slot(1));
  placed_srv(dev, &buffer_of, nullptr, slot(1));
  placed_srv(dev, &buffer_of, &buffer_view, 0);
  const ds::View placed = ds::Placed{false, buffer_of, buffer_view};
  CK(ds::view(slot(0)) == placed && !ds::view(slot(1)) && ds::is_buffer(placed));
  auto w = slot_words(slot(0));
  CK(ds::kind_of(w[2]) == ds::kPlaced && ds::placed_address(w[1], w[2]) == 0x12'3456'7000u);
  CK(w[3] == w[1] && w[4] == w[2] && w[5] == 3 && w[6] == 4 && w[7] == 5 && !ds::entry_at(slot(0)));
  const auto staged = ds::staged_record(slot(0));
  RQ(staged.has_value());
  CK(staged->i == w[1] && staged->generation == w[2] && staged->carried[2] == 3);
  // The same shape at another address is the same shape number; unordered access is another.
  auto elsewhere = buffer_view;
  elsewhere[10] = 0x8000;
  elsewhere[11] = 0;
  placed_srv(dev, &buffer_of, &elsewhere, slot(1));
  placed_uav(dev, &buffer_of, &buffer_view, slot(2));
  const auto w1 = slot_words(slot(1)), w2 = slot_words(slot(2));
  CK(ds::placed_bits(w1[1], w1[2]).shape == ds::placed_bits(w[1], w[2]).shape);
  CK(ds::placed_bits(w2[1], w2[2]).shape != ds::placed_bits(w[1], w[2]).shape);
  CK(ds::placed_address(w1[1], w1[2]) == 0x8000u && !ds::placed_address(1, 1));
  CK(ds::view(slot(2)) == ds::View(ds::Placed{true, buffer_of, buffer_view}));
  // Past 40 bits of address the view is a table entry.
  const auto distant = placed_view(u64{1} << 41, 1);
  placed_uav(dev, &buffer_of, &distant, slot(3));
  CK(ds::entry_at(slot(3)).has_value() && ds::view(slot(3)) == ds::View(ds::Placed{true, buffer_of, distant}));
  // The title's create always makes the slot of a heap whose host heap is
  // there: with the padding normalized a view placed where one of the same
  // shape was has the record that one had.
  const std::vector<Call> mirrored = {{Call::Remake, 0, slot(0), ds::host::By::Write},
                                      {Call::Remake, 1, slot(1), ds::host::By::Write},
                                      {Call::Remake, 2, slot(2), ds::host::By::Write},
                                      {Call::Remake, 3, slot(3), ds::host::By::Write}};
  CK(g_calls == mirrored);
  // What the title leaves as its stack held it names no other view: the
  // resource description's words 1 and 13, the view's padding and console words.
  {
    auto filler_of = buffer_of;
    filler_of[1] = 0xDEAD'BEEF;
    filler_of[13] = 0xBAAD'F00D;
    auto dirty = buffer_view;
    dirty[3] = 0xCAFE'BABE;
    dirty[9] = 0x1234'5678;
    dirty[12] = dirty[15] = 0xAAAA'BBBB;
    placed_srv(dev, &filler_of, &dirty, slot(6));
    const auto w6 = slot_words(slot(6));
    CK(w6[1] == w[1] && w6[2] == w[2] && ds::view(slot(6)) == ds::view(slot(0)));
    g_calls.pop_back();
    g_events.resize(g_events.size() - 2);
  }
  // (Only shader views are asked of the texture registry.)
  const std::vector<Event> left = {{Event::Takes}, {Event::Left}, {Event::Takes},
                                   {Event::Left},  {Event::Takes}, {Event::Left}};
  CK(g_events == left);

  // A texture the registry takes: its record is written apart from makings and its slot made later.
  g_calls.clear();
  g_events.clear();
  g_takes = true;
  const auto texture_of = placed_resource(3, 64);
  const auto texture_view = placed_view(0x5000'0000, 4);
  placed_srv(dev, &texture_of, &texture_view, slot(4));
  placed_srv(dev, &texture_of, &texture_view, 0);
  const auto w4 = slot_words(slot(4));
  const u64 key = u64{w4[2]} << 32 | w4[1];
  const std::vector<Event> taken = {{Event::Takes},        {Event::PlacedEvent},      {Event::Writing, slot(4), key},
                                    {Event::Written, slot(4)}, {Event::Takes}, {Event::PlacedEvent}};
  CK(g_events == taken && ds::view(slot(4)) == ds::View(ds::Placed{false, texture_of, texture_view}));
  CK(!ds::is_buffer(*ds::view(slot(4))) && ds::is_buffer(ds::Placed{true, texture_of, texture_view}));
  const std::vector<Call> apart = {{Call::Apart, 4}};
  CK(g_calls == apart);
  g_takes = false;

  // A mip handle where the address was: the view is the mip module's to write.
  g_calls.clear();
  g_events.clear();
  const u64 mip = ds::kMipHandle | 0x12'0000'0034;
  const auto mip_view = placed_view(mip, 4);
  placed_srv(dev, &texture_of, &mip_view, slot(5));
  const std::vector<Event> to_mips = {{Event::MipView, slot(5), u64{3} << 32 | 0x34 | u64{1} << 40}};
  CK(g_events == to_mips && !ds::view(slot(5)) && g_calls.empty());
  // Which it does as a texture event, the handle's bits where the address is.
  g_events.clear();
  ds::write_mip_view(slot(5), ds::Placed{false, texture_of, mip_view});
  const auto w5 = slot_words(slot(5));
  CK(ds::kind_of(w5[2]) == ds::kMip && !ds::placed_address(w5[1], w5[2]));
  CK(ds::view(slot(5)) == ds::View(ds::Placed{false, texture_of, mip_view}));
  CK(g_events.size() == 2 && g_events[0].what == Event::Writing && g_events[1] == (Event{Event::Written, slot(5)}));
  CK(ds::mip_to_record(mip) == 0x12'0000'0034u && ds::mip_from_record(0x12'0000'0034) == mip);
  CK(ds::mip_to_record(0x7700'0000'0012'3456) == 0x12'3456u && !ds::mip_is_handle(0x1000));

  // Copies move whole slots, in the order that keeps overlapping ranges, and their host slots follow.
  g_calls.clear();
  g_events.clear();
  const auto copy_simple = at<void (*)(ob::This, u32, u64, u64, u32)>(dev, 24);
  copy_simple(dev, 3, slot(8), slot(0), ds::kViews);
  CK(std::memcmp(reinterpret_cast<const void*>(slot(8)), reinterpret_cast<const void*>(slot(0)), 96) == 0);
  CK(ds::view(slot(8)) == placed && ds::staged_record(slot(9))->carried[4] == 5);
  std::vector<Call> copied = {{Call::Mirror, 8, slot(8), ds::host::By::Write},
                              {Call::Mirror, 9, slot(9), ds::host::By::Write},
                              {Call::Mirror, 10, slot(10), ds::host::By::Write}};
  const std::vector<Event> filled = {{Event::TableFill, slot(8), 96}};
  CK(g_calls == copied && g_events == filled);
  // Forward over itself: from the last slot back.
  u8 before[96];
  std::memcpy(before, reinterpret_cast<const void*>(slot(8)), 96);
  copy_simple(dev, 3, slot(9), slot(8), ds::kViews);
  CK(std::memcmp(reinterpret_cast<const void*>(slot(9)), before, 96) == 0);
  // Backward over itself: from the first on.
  std::memcpy(before, reinterpret_cast<const void*>(slot(9)), 96);
  copy_simple(dev, 3, slot(8), slot(9), ds::kViews);
  CK(std::memcmp(reinterpret_cast<const void*>(slot(8)), before, 96) == 0);
  // Null ends and unknown kinds copy nothing.
  g_calls.clear();
  g_events.clear();
  copy_simple(dev, 3, 0, slot(0), ds::kViews);
  copy_simple(dev, 3, slot(12), 0, ds::kViews);
  CK(g_calls.empty() && g_events.empty() && !ds::view(slot(12)));

  // Ranges gathered from the sources and scattered to the destinations, in order.
  using CopyFn = void (*)(ob::This, u32, const u64*, const u32*, u32, const u64*, const u32*, u32);
  const auto copy = at<CopyFn>(dev, 23);
  const u64 dst[2] = {slot(12), slot(14)}, src[3] = {slot(0), slot(2), slot(4)};
  const u32 dst_sizes[2] = {2, 2}, src_sizes[3] = {1, 2, 1};
  copy(dev, 2, dst, dst_sizes, 3, src, src_sizes, ds::kViews);
  CK(ds::view(slot(12)) == ds::view(slot(0)) && ds::view(slot(13)) == ds::view(slot(2)));
  CK(ds::view(slot(14)) == ds::view(slot(3)) && ds::view(slot(15)) == ds::view(slot(4)));
  const std::vector<Event> fills = {
      {Event::TableFill, slot(12), 32}, {Event::TableFill, slot(13), 32}, {Event::TableFill, slot(14), 32},
      {Event::TableFill, slot(15), 32}};
  CK(g_events == fills && g_calls.size() == 4);
  // Null sizes: one descriptor a range; the copy ends where the destinations do.
  std::memset(reinterpret_cast<void*>(slot(12)), 0, 128);
  const u64 one_dst[1] = {slot(12)};
  copy(dev, 1, one_dst, nullptr, 3, src, nullptr, ds::kViews);
  CK(ds::view(slot(12)) == ds::view(slot(0)) && !ds::view(slot(13)));
  // Null starts and unknown kinds: nothing.
  g_calls.clear();
  copy(dev, 2, nullptr, dst_sizes, 3, src, src_sizes, ds::kViews);
  copy(dev, 2, dst, dst_sizes, 3, nullptr, src_sizes, ds::kViews);
  copy(dev, 2, dst, dst_sizes, 3, src, src_sizes, 9);
  CK(g_calls.empty() && !ds::view(slot(13)));
  // Sampler copies move 16-byte slots and are no table fill.
  const ob::This s = make_heap(ds::kSamplers, 4, ds::kShaderVisible);
  RQ(s != nullptr);
  const u64 sampler_start = ds::start_of(ds::heap_of(s));
  std::array<u32, 13> plain{};
  plain[0] = 0x55;
  at<void (*)(ob::This, const std::array<u32, 13>*, u64)>(dev, 22)(dev, &plain, sampler_start);
  g_events.clear();
  copy_simple(dev, 1, sampler_start + 48, sampler_start, ds::kSamplers);
  CK(ds::view(sampler_start + 48) == ds::View(ds::Sampler{plain}) && g_events.empty());

  ds::set_descriptor_hooks({});
  ds::set_host_side({});
  CK(drop_ref(h) == 0 && drop_ref(s) == 0);
}

TEST(gpu_descriptor_slots_waiting_for_a_texture) {
  ds::detail::reset();
  g_calls.clear();
  g_make_none = g_keeps = false;
  ds::set_host_side(stand_in());
  const ob::This dev = gpu::device::device();
  const rs::ResourceHooks resource_before = rs::resource_hooks();
  const gpu::list::ListHooks list_before = gpu::list::list_hooks();
  ds::install();
  const ob::This h = make_heap(ds::kViews, 128, ds::kShaderVisible);
  const ob::This texture = a_texture(), other = a_texture();
  RQ(h != nullptr && texture != nullptr && other != nullptr);
  const usize t = reinterpret_cast<usize>(texture), o = reinterpret_cast<usize>(other);
  const u64 start = ds::start_of(ds::heap_of(h));
  const auto slot = [&](u32 i) { return start + u64{i} * 32; };
  CK(ds::host_heap(ds::heap_of(h)) == fake_host());
  g_calls.clear();
  const auto srv = at<void (*)(ob::This, ob::This, const std::array<u32, 10>*, u64)>(dev, 18);
  srv(dev, texture, nullptr, slot(0));
  srv(dev, texture, nullptr, slot(1));
  srv(dev, other, nullptr, slot(2));
  g_calls.clear();
  // A texture with no host copy: its view names it as waited for.
  CK(ds::waiting_texture(*ds::view(slot(0))) == t && !ds::waiting_texture(ds::Constant{1, 2}));
  CK(!ds::waiting_texture(ds::Shader{0, std::nullopt}));
  CK(!ds::waits(t));
  ds::wait_for(t, slot(0));
  ds::wait_for(t, slot(0));
  ds::wait_for(t, slot(1));
  ds::wait_for(t, slot(2));  // holds a view of another texture by the time the copy is made
  ds::wait_for(t, slot(999));  // no slot of a heap
  ds::wait_for(o, slot(2));
  CK(ds::waits(t) && ds::waits(o) && !ds::waits(0x1234));
  // Nothing made yet: nothing to do.
  ds::make_waiting();
  CK(g_calls.empty() && ds::waits(t));
  // The texture got its copy: its slots that still show it are made, as for a draw.
  ds::texture_made(t);
  ds::make_waiting();
  const std::vector<Call> made = {{Call::Mirror, 0, slot(0), ds::host::By::Draw},
                                  {Call::Mirror, 1, slot(1), ds::host::By::Draw}};
  CK(g_calls == made && !ds::waits(t) && ds::waits(o));
  g_calls.clear();
  ds::make_waiting();
  CK(g_calls.empty());
  // A copy left to the next submission is asked for there (no host: none is made).
  ds::stated_late(o);
  ds::make_waiting();
  CK(g_calls.empty() && ds::waits(o));
  // More slots than a texture's views plausibly have: its copy is asked for at once.
  for (u32 i = 3; i < 3 + 70; ++i) ds::wait_for(o, slot(i));
  CK(ds::waits(o));
  // The title releases a texture: nothing waits for it, and its views end (through the resource's hooks).
  CK(ds::view(slot(2)).has_value());
  CK(drop_ref(other) == 0);
  CK(!ds::waits(o) && !ds::view(slot(2)) && ds::view(slot(0)).has_value());
  CK(drop_ref(texture) == 0);
  CK(!ds::view(slot(0)));
  rs::set_resource_hooks(resource_before);
  gpu::list::set_list_hooks(list_before);
  ds::set_host_side({});
  CK(drop_ref(h) == 0);
}

// Views without a resource that are table entries (a placed view past 40
// bits of address, or with the shapes full) are kept only up to a cap, the
// oldest freed first; and a title heap's drop tells the caches keyed by its
// host heap.
TEST(gpu_descriptor_ownerless_entries_are_capped_and_a_dropped_heap_forgotten) {
  ds::detail::reset();
  const auto distant = [](u32 n) {
    return ds::View(ds::Placed{true, placed_resource(1, 0x4000), placed_view((u64{1} << 41) + n * 0x100, 1)});
  };
  // Three kept at most: the fourth frees the first, whose record then names no view.
  std::array<ds::Words, 5> words;
  for (u32 n = 0; n < 3; ++n) words[n] = ds::detail::entry_kept(distant(n), 3);
  CK(ds::view_at(words[0][0], words[0][1]) == distant(0) && ds::view_at(words[2][0], words[2][1]) == distant(2));
  // The same view again is the same entry, and no new one.
  CK(ds::detail::entry_kept(distant(1), 3) == words[1]);
  CK(ds::view_at(words[0][0], words[0][1]) == distant(0));
  words[3] = ds::detail::entry_kept(distant(3), 3);
  CK(!ds::view_at(words[0][0], words[0][1]) && ds::view_at(words[1][0], words[1][1]) == distant(1));
  CK(ds::view_at(words[3][0], words[3][1]) == distant(3));
  // The freed entry is used again, under another generation.
  words[4] = ds::detail::entry_kept(distant(4), 3);
  CK(words[4][0] == words[0][0] && words[4][1] != words[0][1]);
  CK(!ds::view_at(words[1][0], words[1][1]) && ds::view_at(words[4][0], words[4][1]) == distant(4));
  // No cap (0): all are kept. A view of a resource object is never one of them.
  for (u32 n = 10; n < 20; ++n) (void)ds::detail::entry_kept(distant(n), 0);
  CK(ds::view_at(words[2][0], words[2][1]) == distant(2));
  const ds::View owned = ds::Shader{0x1000, std::nullopt};
  const ds::Words kept = ds::detail::entry_kept(owned, 1);
  CK(ds::view_at(kept[0], kept[1]) == owned);
  (void)ds::detail::entry_kept(distant(30), 1);
  CK(ds::view_at(kept[0], kept[1]) == owned && !ds::view_at(words[2][0], words[2][1]));
  ds::forget(0x1000);
  ds::detail::reset();

  // The drop of a heap with a host heap tells draw's and memory's caches, before the host heap goes.
  g_calls.clear();
  g_make_none = g_keeps = false;
  ds::set_host_side(stand_in());
  static std::vector<int> forgot;
  forgot.clear();
  ds::DescriptorHooks hooks;
  hooks.draw_forget_heap = [](const ds::host::HostHeap* heap) {
    forgot.push_back(heap == fake_host() && g_calls.size() == 1 ? 1 : -1);
  };
  hooks.memory_forget_heap = [](const ds::host::HostHeap* heap) {
    forgot.push_back(heap == fake_host() && g_calls.size() == 1 ? 2 : -2);
  };
  ds::set_descriptor_hooks(hooks);
  const ob::This with_host = make_heap(ds::kViews, 4, ds::kShaderVisible);
  const ob::This without = make_heap(ds::kViews, 4, ds::kShaderVisible);
  RQ(with_host != nullptr && without != nullptr);
  CK(ds::host_heap(ds::heap_of(with_host)) == fake_host());
  CK(drop_ref(without) == 0 && forgot.empty());
  CK(drop_ref(with_host) == 0);
  CK(forgot == std::vector<int>{1, 2});
  const std::vector<Call> calls = {{Call::Make, 4, 0}, {Call::Drop}};
  CK(g_calls == calls);
  ds::set_descriptor_hooks({});
  ds::set_host_side({});
}

TEST(gpu_descriptor_fast_heap_pass_enlarges_ended_log) {
  ds::detail::reset();
  const auto saved = larp::gpu::neo::neo_calls();
  struct Restore {
    larp::gpu::neo::NeoCalls calls;
    ~Restore() {
      larp::gpu::neo::set_neo_calls(calls);
      larp::gpu::neo::detail::reset_fast_heap_pass();
      ds::detail::reset();
    }
  } restore{saved};
  constexpr usize kCount = (usize{1} << 14) + 64;
  // Default (off): the ended log overflows past kEndedLog (16384).
  larp::gpu::neo::set_neo_calls(larp::gpu::neo::NeoCalls{
      [](std::string_view) -> std::optional<std::string> { return std::nullopt; },
      [](Level, std::string_view, std::string_view) {}});
  larp::gpu::neo::detail::reset_fast_heap_pass();
  for (usize i = 0; i < kCount; ++i) {
    const usize res = 0x100000 + i;
    (void)ds::detail::entry_kept(ds::Shader{res, std::nullopt}, 0);
    ds::forget(res);
  }
  CK(ds::ended_count() == kCount);
  CK(!ds::ended_in(0, kCount).has_value());

  // Opt-in (on): all kCount ended entries remain queryable without overflow.
  ds::detail::reset();
  larp::gpu::neo::set_neo_calls(larp::gpu::neo::NeoCalls{
      [](std::string_view name) -> std::optional<std::string> {
        if (name == "LARP_NEO_FAST_HEAP_PASS") return std::string("1");
        return std::nullopt;
      },
      [](Level, std::string_view, std::string_view) {}});
  larp::gpu::neo::detail::reset_fast_heap_pass();
  for (usize i = 0; i < kCount; ++i) {
    const usize res = 0x200000 + i;
    (void)ds::detail::entry_kept(ds::Shader{res, std::nullopt}, 0);
    ds::forget(res);
  }
  const auto kept = ds::ended_in(0, kCount);
  RQ(kept.has_value());
  CK(kept->size() == kCount);
}
