// The host side of descriptor heaps: what the host is asked for a view, and
// host heaps through the host's own d3d12.dll.
#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <bit>
#include <cstdio>
#include <cstring>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "check.h"
// (Conditions with commas of their own.)
#define CK(...) CHECK((__VA_ARGS__))
#define RQ(...) REQUIRE((__VA_ARGS__))
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/device.h"
#include "larp/gpu/host.h"
#include "larp/shader/emit/dense.h"
#include "larp/shader/emit/emit.h"

using namespace larp;
namespace ob = larp::gpu::object;
namespace ds = larp::gpu::descriptor;
namespace dh = larp::gpu::descriptor::host;

namespace {
template <class F>
F at(ob::This o, usize slot) {
  return std::bit_cast<F>(o->table()[slot]);
}
ID3D12Device* g_host = nullptr;
u32 g_retired = 0;

// The host's device, if this machine has one.
bool host_device() {
  if (g_host != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  return SUCCEEDED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_host))) &&
         g_host != nullptr;
}
dh::HostHooks with_device() {
  dh::HostHooks h;
  h.device = [] { return g_host; };
  h.retire = [](ID3D12Resource* object) {
    ++g_retired;
    object->Release();
  };
  return h;
}
ob::This title_heap(u32 kind, u32 count) {
  const ob::This dev = gpu::device::device();
  const ds::HeapDesc d{kind, count, 0, 0};
  ob::This heap = nullptr;
  using Create = ob::Hresult (*)(ob::This, const ds::HeapDesc*, const ob::Iid*, ob::This*);
  if (at<Create>(dev, 14)(dev, &d, &ds::kHeapIids[0], &heap) != ob::kOk) return nullptr;
  return heap;
}
u32 drop_ref(ob::This o) { return at<u32 (*)(ob::This)>(o, 2)(o); }
std::vector<u32> sorted(std::vector<u32> v) {
  std::ranges::sort(v);
  return v;
}
u32 references(IUnknown* o) {
  o->AddRef();
  return o->Release();
}
}  // namespace

TEST(gpu_descriptor_host_what_the_host_takes_for_a_buffer_view) {
  // A raw window: from the 16 bytes at or below the view's first byte, in dwords.
  const auto whole = dh::raw_window(20, 1, 4, 12);
  RQ(whole.has_value());
  CK(whole->first == 8 && whole->dwords == 12 && whole->shift == 0);
  const auto early = dh::raw_window(4, 0, 3, 4);
  RQ(early.has_value());
  CK(early->first == 0 && early->dwords == 4 && early->shift == 4);
  const auto empty = dh::raw_window(8, 0, 0, 4);
  RQ(empty.has_value());
  CK(empty->first == 0 && empty->dwords == 0 && empty->shift == 8);
  CK(!dh::raw_window(0, 0, 4, 0) && !dh::raw_window(2, 0, 4, 4) && !dh::raw_window(0, 1, 1, 6));
  CK(!dh::raw_window(0, ~u64{0}, 1, 4) && !dh::raw_window(~u64{0} - 3, 1, 1, 4));
  CK(!dh::raw_window(0, 0, ~u32{0}, 8));

  // Raw: R32 typeless, in dwords, from 16 bytes on.
  CK(dh::buffer_view_ok(39, 0, 4, 0, true, 16) && !dh::buffer_view_ok(39, 0, 4, 0, true, 15));
  CK(!dh::buffer_view_ok(39, 2, 4, 0, true, 64) && !dh::buffer_view_ok(41, 0, 4, 0, true, 64));
  CK(!dh::buffer_view_ok(39, 0, 4, 4, true, 64));
  // Structured: no format, a stride of dwords up to 2048.
  CK(dh::buffer_view_ok(0, 1, 2, 12, false, 36) && !dh::buffer_view_ok(0, 1, 2, 12, false, 35));
  CK(!dh::buffer_view_ok(0, 0, 1, 6, false, 64) && !dh::buffer_view_ok(0, 0, 1, 4096, false, 1 << 20));
  CK(!dh::buffer_view_ok(28, 0, 1, 12, false, 64));
  // Typed: a format with a size that is not typeless.
  CK(dh::buffer_view_ok(28, 0, 4, 0, false, 16) && !dh::buffer_view_ok(27, 0, 4, 0, false, 16));
  CK(!dh::buffer_view_ok(0, 0, 4, 0, false, 16) && !dh::buffer_view_ok(28, 0, 0, 0, false, 16));
  CK(!dh::buffer_view_ok(28, ~u64{0}, 4, 0, false, 16) && !dh::buffer_view_ok(28, ~u64{0} / 2, 4, 0, false, 16));

  CK(dh::elements_inside(0, 10, 4, 16) == 4 && dh::elements_inside(0, 2, 4, 16) == 2);
  CK(dh::elements_inside(4, 10, 4, 16) == 10 && dh::elements_inside(1, 10, 0, 16) == 10);
  CK(dh::constant_bytes(0) == 0 && dh::constant_bytes(1) == 256 && dh::constant_bytes(256) == 256);
  CK(dh::constant_bytes(257) == 512 && dh::constant_bytes(1 << 20) == 64 << 10);
  CK(dh::typeless_as_float(1) == 2u && dh::typeless_as_float(5) == 6u && dh::typeless_as_float(15) == 16u);
  CK(dh::typeless_as_float(39) == 41u && !dh::typeless_as_float(27) && !dh::typeless_as_float(41));
}

TEST(gpu_descriptor_host_typed_buffer_support) {
  constexpr u32 buffer = D3D12_FORMAT_SUPPORT1_BUFFER;
  constexpr u32 typed = D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
  for (const bool wine : {false, true}) {
    CK(!dh::buffer_support_ok(0, false, wine) && !dh::buffer_support_ok(typed, true, wine));
    CK(dh::buffer_support_ok(buffer, false, wine));
    CK(dh::buffer_support_ok(buffer, true, wine) == wine);
    CK(dh::buffer_support_ok(buffer | typed, true, wine));
  }
  // Element size alone is insufficient for a depth or sRGB buffer view.
  for (const auto f : {DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB}) {
    CK(dh::buffer_view_ok(f, 0, 16, 0, false, 4096));
    CK(!dh::buffer_support_ok(D3D12_FORMAT_SUPPORT1_TEXTURE2D, false, false));
  }
}

TEST(gpu_descriptor_host_format_support_is_device_local) {
  gpu::host::Host::Answers first, second;
  constexpr u32 f = DXGI_FORMAT_R32_FLOAT;
  constexpr u32 flags = u32{D3D12_FORMAT_SUPPORT1_BUFFER} | u32{D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW};
  unsigned calls = 0;
  const auto ask = [&](std::optional<u32> reply) {
    ++calls;
    return reply;
  };
  CK(first.format_support(f, [&] { return ask(std::nullopt); }) == 0 && calls == 1);
  CK(first.format_support(f, [&] { return ask(flags); }) == flags && calls == 2);
  CK(first.format_support(f, [&] { return ask(0); }) == flags && calls == 2);
  CK(second.format_support(f, [&] { return ask(0); }) == 0 && calls == 3);
  CK(second.format_support(f, [&] { return ask(flags); }) == 0 && calls == 3);
  CK(first.format_support(f + 1, [&] { return ask(0); }) == 0 && calls == 4);
  CK(first.format_support(256, [&] { return ask(flags); }) == flags && calls == 5);
  CK(first.format_support(~u32{0}, [&] { return ask(std::nullopt); }) == 0 && calls == 6);
}

TEST(gpu_descriptor_host_the_memory_a_buffer_view_reads) {
  dh::set_host_hooks({});
  // A structured view of a buffer the title placed: 4 elements of 16 bytes from the third.
  std::array<u32, 14> buffer{};
  buffer[0] = 1;
  buffer[4] = 0x1000;
  std::array<u32, 16> view{};
  view[1] = 1;
  view[4] = 2;
  view[6] = 4;
  view[7] = 16;
  view[10] = 0x10000;
  const ds::View placed = ds::Placed{false, buffer, view};
  CK(dh::buffer_range(placed) == std::pair<u64, u64>(0x10020, 64));
  CK(dh::buffer_extent(placed) == std::pair<u64, u64>(0x10000, 0x1000));
  // (An unordered view's words: the first element, then the count and the stride.)
  std::array<u32, 16> unordered{};
  unordered[1] = 1;
  unordered[2] = 2;
  unordered[4] = 4;
  unordered[5] = 16;
  unordered[10] = 0x10000;
  CK(dh::buffer_range(ds::Placed{true, buffer, unordered}) == std::pair<u64, u64>(0x10020, 64));
  // Raw: dwords. Typed: the format's elements.
  auto raw = view;
  raw[0] = 39;
  raw[7] = 0;
  raw[8] = 1;
  CK(dh::buffer_range(ds::Placed{false, buffer, raw}) == std::pair<u64, u64>(0x10008, 16));
  auto typed = view;
  typed[0] = 2;
  typed[7] = 0;
  CK(dh::buffer_range(ds::Placed{false, buffer, typed}) == std::pair<u64, u64>(0x10020, 64));
  // Multiplication wraps for a 16-byte stride and a first element of 2^60. Never watch the base instead.
  auto wrapped = view;
  wrapped[4] = 0;
  wrapped[5] = 1u << 28;
  const ds::Placed bad_srv{false, buffer, wrapped};
  CK(!dh::buffer_range(bad_srv) && !dh::buffer_copy_watched(bad_srv));
  CK(dh::fed_bytes(buffer, wrapped) == std::unexpected(dh::NotFed::Outside));
  // The start of this UAV fits, but the exclusive end overflows. A neighboring span is still valid.
  auto late = unordered;
  late[10] = 0xffff'ffb0;
  late[11] = ~u32{0};
  CK(!dh::buffer_range(ds::Placed{true, buffer, late}));
  late[10] = 0xffff'ff90;
  CK(dh::buffer_range(ds::Placed{true, buffer, late}) == std::pair<u64, u64>(~u64{0} - 79, 64));
  late[10] = 0xffff'fff0;
  CK(!dh::buffer_range(ds::Placed{true, buffer, late}));
  // Not buffers, and views of nothing.
  auto texture = buffer;
  texture[0] = 3;
  CK(!dh::buffer_range(ds::Placed{false, texture, view}) && !dh::buffer_extent(ds::Placed{false, texture, view}));
  CK(!dh::buffer_range(ds::Constant{0x1000, 256}) && !dh::buffer_range(ds::Shader{0, std::nullopt}));
  CK(!dh::buffer_extent(ds::Shader{0, std::nullopt}) && !dh::buffer_extent(ds::Sampler{}));
  // What a list would watch: the view's bytes and its buffer's; with no host copy, no copy.
  const auto watched = dh::buffer_copy_watched(placed);
  RQ(watched.has_value());
  CK(watched->watch == std::pair<u64, u64>(0x10000, 0x11000) && !watched->copy && !dh::buffer_copy_by(placed));
  CK(!dh::buffer_copy_watched(ds::Constant{0x1000, 256}));
  // The fed heap holds nothing without its module; a typed view is never read from it.
  CK(dh::fed_bytes(buffer, view) == std::unexpected(dh::NotFed::Outside));
  CK(dh::fed_bytes(buffer, typed) == std::unexpected(dh::NotFed::Typed));
  dh::HostHooks fed;
  fed.heapfeed_copy_holding = [](u64 base, u64 width) { return base == 0x10000 && width == 0x1000; };
  fed.heapfeed_holds = [](u64 at_address, u64 len) { return at_address == 0x10020 && len == 64; };
  dh::set_host_hooks(fed);
  CK(dh::fed_bytes(buffer, view) == std::pair<u64, u32>(0x10020, 64));
  CK(dh::fed_bytes(buffer, raw) == std::unexpected(dh::NotFed::Outside));
  dh::set_host_hooks({});
  // Which views are of textures the title may fill.
  CK(dh::is_texture_view(ds::Placed{false, texture, view}) && !dh::is_texture_view(placed));
  CK(!dh::is_texture_view(ds::Placed{true, texture, view}) && !dh::is_texture_view(ds::Constant{1, 2}));
  // No host: nothing is made.
  CK(dh::HostHeap::make(true, 4) == nullptr && !dh::make(ds::Constant{0x1000, 256}, 0) && !dh::device_removed());
}

TEST(gpu_descriptor_host_sampler_heap_on_the_host) {
  if (!host_device()) {
    std::printf("  (no host D3D12 device: host sampler heaps not tested)\n");
    return;
  }
  ds::detail::reset();
  dh::detail::reset();
  ds::set_host_side({});
  ds::set_descriptor_hooks({});
  dh::set_host_hooks(with_device());
  CK(!dh::device_removed());
  const auto heap = dh::HostHeap::make(true, 8);
  RQ(heap != nullptr);
  // The most a host takes, whatever the title asked for; no dynamic slots.
  const D3D12_DESCRIPTOR_HEAP_DESC desc = heap->heap()->GetDesc();
  CK(desc.NumDescriptors == dh::kSamplers && desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
  CK((desc.Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) != 0 && heap->count() == 8);
  CK(!heap->dynamic(1) && !heap->strides_gpu() && !heap->shifts_gpu() && !heap->heap_view(0x1000, 16));
  CK(heap->cpu(0) == heap->heap()->GetCPUDescriptorHandleForHeapStart().ptr && heap->cpu(1) > heap->cpu(0));
  CK(heap->gpu_handle(0) == heap->heap()->GetGPUDescriptorHandleForHeapStart().ptr);
  const std::string nearby = dh::near_heaps(heap->gpu_handle(3));
  CK(nearby.find("sampler heap") != std::string::npos && nearby.find("inside, slot 3") != std::string::npos);
  CK(dh::near_heaps(heap->gpu_handle(dh::kSamplers) + 1).find("past its end") != std::string::npos);

  // The title's samplers, made from their records.
  const ob::This title = title_heap(ds::kSamplers, 8);
  RQ(title != nullptr);
  const u64 start = ds::start_of(ds::heap_of(title));
  const ob::This dev = gpu::device::device();
  std::array<u32, 13> plain{};
  plain[0] = 0x15;  // linear
  plain[1] = plain[2] = plain[3] = 3;
  plain[5] = 1;
  plain[6] = 8;
  at<void (*)(ob::This, const std::array<u32, 13>*, u64)>(dev, 22)(dev, &plain, start);
  std::array<u32, 27> console{};
  console[1] = console[2] = 1;
  console[6] = console[7] = console[8] = 1;
  at<void (*)(ob::This, const std::array<u32, 27>*, u64)>(dev, 61)(dev, &console, start + 16);
  CK(heap->mirror_by(0, start, dh::By::Write) == ds::View(ds::Sampler{plain}));
  CK(heap->mirror(0, start, true) == ds::View(ds::Sampler{plain}));
  CK(heap->mirror_by(1, start + 16, dh::By::Write) == ds::View(ds::ConsoleSampler{console}));
  // Mirror through the actual device's Options19 path. Sanitizing the host
  // sampler must leave the guest record intact for a later remake.
  auto aniso = console;
  aniso[1] = aniso[2] = 3;
  aniso[3] = 1;
  aniso[6] = 0;
  aniso[9] = std::bit_cast<u32>(2.75f);
  aniso[10] = std::bit_cast<u32>(8.0f);
  aniso[13] = 8;
  at<void (*)(ob::This, const std::array<u32, 27>*, u64)>(dev, 61)(dev, &aniso, start + 48);
  CK(heap->mirror_by(3, start + 48, dh::By::Write) == ds::View(ds::ConsoleSampler{aniso}));
  heap->remake(3, start + 48, dh::By::Draw);
  CK(ds::view(start + 48) == ds::View(ds::ConsoleSampler{aniso}) && !dh::device_removed());
  // A slot never written reads nothing; one past the heap is not made.
  CK(!heap->mirror_by(2, start + 32, dh::By::Write) && !heap->mirror_by(8, start, dh::By::Write));
  // The record goes: the slot is a plain sampler again.
  std::memset(reinterpret_cast<void*>(start), 0, 12);
  CK(!heap->mirror_by(0, start, dh::By::Write) && !heap->keeps(0) && !heap->keeps(99));
  heap->remake(1, start + 16, dh::By::Draw);
  heap->make_null(1);
  CK(!dh::device_removed());
  // The host side as the heaps of descriptor.h reach it.
  const ds::HostSide side = dh::side();
  RQ(side.make != nullptr && side.drop != nullptr && side.mirror_by != nullptr);
  dh::HostHeap* const made = side.make(true, 4);
  RQ(made != nullptr);
  side.mirror_by(made, 1, start + 16, dh::By::Write);
  CK(!side.keeps(made, 1));
  side.drop(made);
  CK(drop_ref(title) == 0);
  dh::set_host_hooks({});
}

TEST(gpu_descriptor_host_view_heap_on_the_host) {
  if (!host_device()) {
    std::printf("  (no host D3D12 device: host view heaps not tested)\n");
    return;
  }
  // A host view heap is of a million views or two: not on a machine short of memory.
  MEMORYSTATUSEX memory{};
  memory.dwLength = sizeof memory;
  if (!GlobalMemoryStatusEx(&memory) || memory.ullAvailPhys < (u64{3} << 30)) {
    std::printf("  (under 3 GiB of free memory: host view heaps not tested)\n");
    return;
  }
  ds::detail::reset();
  dh::detail::reset();
  ds::set_host_side({});
  ds::set_descriptor_hooks({});
  dh::set_host_hooks(with_device());
  const u32 limit_before = ds::view_heap_limit(), title_before = ds::view_title_limit();
  auto heap = dh::HostHeap::make(false, 64);
  RQ(heap != nullptr);
  // The heap ends at the null slot shaders clamp to; the title's slots end at theirs.
  const u32 views = heap->heap()->GetDesc().NumDescriptors;
  CK((views == dh::kUncappedViews || views == dh::kPortableViews) && ds::view_heap_limit() == views - 1);
  CK(heap->count() == 64 && heap->title_null() == ds::title_end(views) && ds::view_title_limit() == heap->title_null());
  CK(ds::title_end(views) + 1 + dh::kSingles + dh::kStaged <= views);
  // No tables of strides and shifts without the host's buffers.
  CK(!heap->strides_gpu() && !heap->shifts_gpu() && heap->strides_buffer() == nullptr);
  heap->set_shift(3, 4);
  const bool packed = (shader::emit::shader_opt() & (shader::emit::kOptSelectiveBias | shader::emit::kOptPackedBias)) != 0;
  CK(heap->held_shift(3) == (packed ? 4u : 0u));
  heap->set_shift(3, 12);
  CK(heap->held_shift(3) == (packed ? 12u : 0u));
  heap->set_shift(3, 0);
  CK(heap->held_shift(3) == 0 && !heap->shifts_gpu() && !heap->shifts_buffer());

  // Dynamic slots: runs after the heap view's own slot, given back and taken again.
  const u32 base = heap->title_null() + 1;
  CK(heap->dynamic(3) == base + 1 && heap->dynamic(2) == base + 4 && !heap->dynamic(0));
  CK(!heap->dynamic(dh::kSingles + 1) && !heap->dynamic(dh::kSingles));
  heap->release(base + 1, 3);
  CK(heap->dynamic(1) == base + 6);
  heap->release(base + 4, 3);
  heap->release(5, 1);  // no dynamic slot
  // (No heap view while nothing feeds the title's heap.)
  CK(!heap->heap_view(0x1000, 16));

  // A raw view of a host buffer in a dynamic slot holds the buffer until the slot is given back.
  const D3D12_HEAP_PROPERTIES props{D3D12_HEAP_TYPE_DEFAULT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN, 1, 1};
  D3D12_RESOURCE_DESC rd{};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  rd.Width = 4096;
  rd.Height = rd.DepthOrArraySize = rd.MipLevels = 1;
  rd.SampleDesc.Count = 1;
  rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  ID3D12Resource* buffer = nullptr;
  RQ(SUCCEEDED(g_host->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON,
                                                    nullptr, __uuidof(ID3D12Resource),
                                                    reinterpret_cast<void**>(&buffer))));
  const u32 before = references(buffer);
  const auto run = heap->dynamic(2);
  RQ(run.has_value());
  heap->raw_at(*run, buffer, 16, 256);
  heap->raw_at(*run, buffer, 32, 256);  // the same buffer: held once
  heap->raw_uav_at(*run + 1, buffer, 0, 4096);
  CK(references(buffer) == before + 2 && heap->keeps(*run) && heap->keeps(*run + 1));
  heap->null_raw_uav_at(*run + 1);
  CK(references(buffer) == before + 1 && !heap->keeps(*run + 1));
  // A failed TryCreate does not replace an old descriptor. The caller must invalidate it and release its hold.
  auto rejecting = with_device();
  rejecting.byteviews_srv = [](ID3D12Device*, ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, u64, usize) {
    return false;
  };
  static ID3D12Resource* card;
  card = buffer;
  rejecting.heapfeed_card_buffer = [](ID3D12Resource** out, u64* from, u64* len) {
    card->AddRef();
    *out = card;
    *from = 0x10000;
    *len = 4096;
    return true;
  };
  dh::set_host_hooks(rejecting);
  CK(!heap->raw_at(*run, buffer, 48, 256));
  CK(!heap->keeps(*run) && references(buffer) == before);
  CK(!heap->heap_view(0x10000, 16) && !heap->heap_view(0x10010, 16));
  CK(!heap->keeps(base) && references(buffer) == before);
  dh::set_host_hooks(with_device());
  card = nullptr;
  CK(heap->raw_at(*run, buffer, 32, 256));
  heap->raw_uav_at(*run + 1, buffer, 0, 4096);
  g_retired = 0;
  heap->release(*run, 2);
  CK(references(buffer) == before && g_retired == 2 && !heap->keeps(*run) && !heap->keeps(*run + 1));
  heap->release(*run, 2);
  CK(references(buffer) == before && g_retired == 2);

  // Title slots from their records: a constant view with no host copy reads a null view, and
  // waits for a draw as buffer views do.
  const ob::This title = title_heap(ds::kViews, 64);
  RQ(title != nullptr);
  const u64 start = ds::start_of(ds::heap_of(title));
  const ob::This dev = gpu::device::device();
  const std::array<u32, 4> constants = {0x4000, 0, 256, 0};
  at<void (*)(ob::This, const std::array<u32, 4>*, u64)>(dev, 17)(dev, &constants, start);
  const ds::View constant = ds::Constant{0x4000, 256};
  CK(heap->mirror_by(0, start, dh::By::Write) == constant && heap->mirror_by(0, start, dh::By::Draw) == constant);
  CK(heap->buffer_slots().empty() && heap->buffer_changes().empty() && !heap->keeps(0));
  // A structured view of a buffer the title placed is a buffer slot; without a host copy it reads null.
  std::array<u32, 14> placed_buffer{};
  placed_buffer[0] = 1;
  placed_buffer[4] = 0x1000;
  std::array<u32, 16> placed_view{};
  placed_view[1] = 1;
  placed_view[2] = 0x1688;
  placed_view[6] = 4;
  placed_view[7] = 16;
  placed_view[10] = 0x10000;
  using PlacedFn = void (*)(ob::This, const std::array<u32, 14>*, const std::array<u32, 16>*, u64);
  at<PlacedFn>(dev, 70)(dev, &placed_buffer, &placed_view, start + 32);
  std::array<u32, 16> unordered_view{};
  unordered_view[1] = 1;
  unordered_view[4] = 4;
  unordered_view[5] = 16;
  unordered_view[10] = 0x10000;
  at<PlacedFn>(dev, 71)(dev, &placed_buffer, &unordered_view, start + 64);
  CK(heap->mirror_by(1, start + 32, dh::By::Write).has_value() && heap->mirror(2, start + 64, true).has_value());
  CK(heap->buffer_slots() == (std::vector<u32>{1, 2}) && sorted(heap->buffer_changes()) == (std::vector<u32>{1, 2}));
  CK(heap->buffer_changes().empty());
  heap->buffer_slot_freed(1);
  heap->buffer_slot_freed(5);
  CK(heap->buffer_changes() == std::vector<u32>{1});
  // (A texture view the title placed is made of the resource module's texture there: its tests'.)
  auto placed_texture = placed_buffer;
  placed_texture[0] = 3;
  auto texture_view = placed_view;
  texture_view[0] = 28;
  texture_view[1] = 9;  // a cube
  texture_view[7] = 0;
  // The record goes: the slot is null and no buffer slot.
  std::memset(reinterpret_cast<void*>(start + 64), 0, 32);
  CK(!heap->mirror(2, start + 64, true) && heap->buffer_slots() == std::vector<u32>{1});
  CK(!heap->mirror_by(64, start, dh::By::Write));
  // Nothing shown: nothing to unmake.
  CK(!heap->unmake_shown(0, start, buffer) && !heap->unmake_shown(1 << 30, start, buffer));
  // Null views of every kind, and single slots as lists make them.
  const auto single = heap->dynamic(1);
  RQ(single.has_value());
  for (const ds::View& v : {constant, ds::View(ds::Placed{false, placed_buffer, placed_view}),
                            ds::View(ds::Placed{true, placed_buffer, unordered_view}),
                            ds::View(ds::Placed{true, placed_texture, texture_view}),
                            ds::View(ds::Placed{false, placed_texture, texture_view}),
                            ds::View(ds::Shader{0, std::nullopt}), ds::View(ds::Unordered{0, 0, std::nullopt})}) {
    heap->make_null_for(*single, v);
    if (!dh::is_texture_view(v)) CK(!heap->make_held(*single, v));
  }
  heap->make_null(*single);
  int ran = 0;
  heap->apart(0, [](void* context) { ++*static_cast<int*>(context); }, &ran);
  CK(ran == 1 && !dh::device_removed());
  CK(drop_ref(title) == 0);
  heap.reset();
  CK(buffer->Release() == 0);
  ds::set_view_heap_limit(limit_before);
  ds::set_view_title_limit(title_before);
  dh::detail::reset();
  dh::set_host_hooks({});
}

// ---- The release's own tests of descriptor/host.rs (at 06c7b857) ----

namespace {
// An unordered buffer view of the title's: format, dimension (buffer), first
// element, count, stride, counter, flags.
ds::View buffer_uav(u32 format, u32 stride, u32 flags) {
  return ds::Unordered{0, 0, std::array<u32, 10>{format, 1, 0, 0, 64, stride, 0, 0, flags, 0}};
}
// An unordered view of the title's: format, dimension, then zeros (a typed
// buffer view, or a texture view of mip 0).
ds::View unordered(u32 format, u32 dimension) {
  return ds::Unordered{0, 0, std::array<u32, 10>{format, dimension, 0, 0, 0, 0, 0, 0, 0, 0}};
}
ds::View placed_uav(u32 resource_dimension, u32 resource_format, u32 format, u32 dimension) {
  ds::Placed p;
  p.unordered = true;
  p.resource[0] = resource_dimension;
  p.resource[8] = resource_format;
  p.desc[0] = format;
  p.desc[1] = dimension;
  return p;
}
// The null unordered view standing for `view`, as null_for makes it: its
// description as dwords, without the last, which no member of its union reaches.
std::array<u32, 9> null_unordered(const ds::View& view) {
  bool buffer = false;
  std::optional<u32> dimension;
  if (const auto* const u = std::get_if<ds::Unordered>(&view)) {
    buffer = u->desc && (*u->desc)[1] == 1;
    if (u->desc) dimension = (*u->desc)[1];
  } else {
    const auto& p = std::get<ds::Placed>(view);
    buffer = p.resource[0] == 1;
    dimension = p.desc[1];
  }
  const std::array<u32, 10> words =
      buffer ? dh::null_uav_buffer_words(view) : dh::null_uav_words(dimension, dh::unordered_format(view));
  std::array<u32, 9> nine;
  std::copy_n(words.begin(), 9, nine.begin());
  return nine;
}
// The raw null unordered buffer view: R32_TYPELESS, a buffer, one element, raw.
constexpr std::array<u32, 9> kRawNull = {39, 1, 0, 0, 1, 0, 0, 0, 1};
constexpr u32 kR32Float = 41, kR32Uint = 42, kR32Typeless = 39;
}  // namespace

TEST(gpu_descriptor_host_only_a_view_the_title_made_empty_has_no_elements) {
  // The world-entry view: raw, 0 elements, well inside its 182452224-byte host copy.
  const u64 first = 10891968;
  CK(dh::raw_window(0, first, 0, 4) == dh::RawWindow{first, 0, 0});
  CK(dh::elements_inside(first, 0, 4, 182452224) == 0);
  // Clipping to the copy never makes a view empty: one past the end keeps the
  // title's count (and is refused as past the end).
  CK(dh::elements_inside(182452224 / 4, 16, 4, 182452224) == 16);
  CK(dh::elements_inside(182452224 / 4 - 1, 16, 4, 182452224) == 1);
}

TEST(gpu_descriptor_host_integer_typed_buffer_views_marked_in_the_strides) {
  const auto srv = [](u32 format) {
    return ds::View(ds::Shader{0, std::array<u32, 10>{format, 1, 0x1688, 0, 0, 0, 64, 0, 0, 0}});
  };
  CK(dh::view_kind(buffer_uav(12, 0, 0)) == dh::kViewInteger);                    // R16G16B16A16_UINT
  CK(dh::view_kind(buffer_uav(57, 0, 0)) == dh::kViewInteger);                    // R16_UINT
  CK(dh::view_kind(buffer_uav(59, 0, 0)) == (dh::kViewInteger | dh::kViewSigned));  // R16_SINT
  CK(dh::view_kind(buffer_uav(10, 0, 0)) == 0);                                   // R16G16B16A16_FLOAT
  CK(dh::view_kind(buffer_uav(58, 0, 0)) == 0);                                   // R16_SNORM
  CK(dh::view_kind(buffer_uav(39, 0, 1)) == 0);                                   // raw
  CK(dh::view_kind(buffer_uav(0, 16, 0)) == 0);                                   // structured
  CK(dh::view_kind(ds::Constant{0, 256}) == 0);
  CK(dh::view_stride(buffer_uav(12, 0, 0)) == 8u);
  CK(dh::view_kind(srv(12)) == dh::kViewInteger && dh::view_stride(srv(12)) == 8u);
  // What a shader reads of the stride.
  const u32 word = dh::view_stride(buffer_uav(59, 0, 0)).value_or(0) | dh::view_kind(buffer_uav(59, 0, 0));
  CK((word & dh::kViewStrideBits) == 2);
  static_assert((dh::kViewStrideBits & (dh::kViewInteger | dh::kViewSigned)) == 0);
  static_assert(dh::kShiftStructure == 0x80);
}

TEST(gpu_descriptor_host_a_null_unordered_buffer_view_is_raw_where_its_view_is) {
  const auto placed = [](u32 format, u32 stride, u32 flags) {
    ds::Placed p;
    p.unordered = true;
    p.resource[0] = 1;
    const std::array<u32, 10> d{format, 1, 0, 0, 64, stride, 0, 0, flags, 0};
    std::copy_n(d.begin(), 10, p.desc.begin());
    return ds::View(p);
  };
  bool shaped = true;
  const auto is_raw = [&](const ds::View& v) {
    const std::array<u32, 10> d = dh::null_uav_buffer_words(v);
    shaped = shaped && d[1] == 1;  // a buffer view
    const bool raw = (d[8] & 1) != 0;
    // A raw view is R32_TYPELESS and has elements; a typed view has a format.
    shaped = shaped && (raw ? d[0] == kR32Typeless && d[4] > 0 : d[0] != 0);
    return raw;
  };
  CK(is_raw(buffer_uav(39, 0, 1)) && is_raw(buffer_uav(0, 16, 0)));
  CK(is_raw(placed(39, 0, 1)) && is_raw(placed(0, 8, 0)));
  CK(!is_raw(buffer_uav(42, 0, 0)) && !is_raw(buffer_uav(2, 0, 0)));
  // The slot's null kind tells raw and typed apart, so a slot holding one is
  // made again when the title writes the other there.
  CK(dh::null_kind_for(buffer_uav(39, 0, 1)) != dh::null_kind_for(buffer_uav(42, 0, 0)));
  CK(dh::null_kind_for(buffer_uav(0, 16, 0)) == dh::null_kind_for(buffer_uav(39, 0, 1)));
  CK(dh::null_kind_for(buffer_uav(12, 0, 0)) == dh::null_kind_for(buffer_uav(42, 0, 0)));
  // A view with no description is taken as raw, its null and its slot's null kind both.
  const ds::View bare = ds::Unordered{0, 0, std::nullopt};
  CK(is_raw(bare) && shaped);
  CK(dh::null_kind_buf_uav(bare) == dh::kNullKindBufUavRaw);
  CK(dh::null_kind_buf_uav(buffer_uav(39, 0, 1)) == dh::kNullKindBufUavRaw);
  CK(dh::null_kind_buf_uav(buffer_uav(42, 0, 0)) == dh::kNullKindBufUav);
}

TEST(gpu_descriptor_host_a_view_format_has_the_channel_class_shaders_take_it_in) {
  using enum dh::Channels;
  const auto all = [](std::initializer_list<u32> formats, std::optional<dh::Channels> c) {
    for (const u32 f : formats)
      if (dh::channels(f) != c) {
        std::printf("  format %u\n", f);
        return false;
      }
    return true;
  };
  // FLOAT, UNORM, SNORM, then sRGB.
  CK(all({2, 6, 10, 16, 26, 34, 41, 54, 67, 116, 117}, Float));
  CK(all({11, 24, 28, 35, 49, 56, 61, 65, 85, 86, 87, 88, 115}, Float));
  CK(all({13, 31, 37, 51, 58, 63}, Float) && all({29, 91, 93}, Float));
  // UINT, then SINT.
  CK(all({3, 7, 12, 17, 25, 30, 36, 42, 50, 57, 62}, Unsigned));
  CK(all({4, 8, 14, 18, 32, 38, 43, 52, 59, 64}, Signed));
  // Depth, as the colour a shader reads it as; the stencil planes.
  CK(all({20, 21, 40, 45, 46, 55, 118, 119}, Float) && all({22, 47, 120}, Unsigned));
  // Typeless: read as floats.
  CK(all({1, 5, 9, 15, 19, 23, 27, 33, 39, 44, 48, 53, 60, 90, 92}, Float));
  // None, R1, the packed 4:2:2 pair, block-compressed, video, and numbers past the formats.
  CK(all({0, 66, 68, 69}, std::nullopt));
  bool none = true;
  for (u32 f = 70; f <= 300; ++f)
    if ((f <= 84 || (f >= 94 && f <= 114) || f >= 121) && dh::channels(f)) none = false;
  CK(none);
  // The integer formats are those the table of strides marks, but for the
  // stencil planes, which no buffer view has.
  bool marked = true;
  for (u32 f = 0; f <= 255; ++f) {
    if (f == 22 || f == 47 || f == 120) continue;
    const auto c = dh::channels(f);
    const u32 marks = c == Unsigned ? dh::kViewInteger : c == Signed ? dh::kViewInteger | dh::kViewSigned : 0;
    if (dh::view_kind(unordered(f, 1)) != marks) {
      std::printf("  format %u\n", f);
      marked = false;
    }
  }
  CK(marked);
}

TEST(gpu_descriptor_host_a_null_unordered_view_has_its_views_dimension_and_class) {
  // The description's words past the format, by dimension: a typed buffer of
  // no elements; one slice of an array; every slice of a 3D texture.
  const auto rest = [](u32 dimension) -> std::array<u32, 8> {
    if (dimension == 3 || dimension == 5) return {dimension, 0, 0, 1, 0, 0, 0, 0};
    if (dimension == 8) return {dimension, 0, 0, ~u32{0}, 0, 0, 0, 0};
    return {dimension, 0, 0, 0, 0, 0, 0, 0};
  };
  bool ok = true;
  for (const u32 dimension : {1u, 2u, 3u, 4u, 5u, 8u}) {
    const auto expect = [&](std::initializer_list<u32> formats, u32 null) {
      for (const u32 format : formats) {
        const std::array<u32, 9> desc = null_unordered(unordered(format, dimension));
        const std::array<u32, 8> want = rest(dimension);
        if (desc[0] != null || !std::equal(want.begin(), want.end(), desc.begin() + 1)) {
          std::printf("  format %u, dimension %u\n", format, dimension);
          ok = false;
        }
      }
    };
    // Float, normalized, depth and typeless (not raw): R32_FLOAT. Integers,
    // a stencil plane, and the signed ones (no handle is signed): R32_UINT.
    expect({10, 26, 28, 29, 58, 86, 40, 39, 27}, kR32Float);
    expect({42, 12, 62, 47, 43, 14}, kR32Uint);
  }
  CK(ok);
  // A view the title placed: its description's format, or the resource
  // description's where it names none. (Resource dimensions: 1 a buffer, 3 a
  // 2D texture, 4 a 3D one.)
  CK(null_unordered(placed_uav(3, 10, 0, 4))[0] == kR32Float);
  CK(null_unordered(placed_uav(3, 10, 42, 4))[0] == kR32Uint);
  CK(null_unordered(placed_uav(4, 42, 10, 8))[0] == kR32Float && null_unordered(placed_uav(4, 42, 10, 8))[1] == 8);
  CK(null_unordered(placed_uav(1, 0, 2, 1))[0] == kR32Float && null_unordered(placed_uav(1, 0, 2, 1))[1] == 1);
}

TEST(gpu_descriptor_host_dynamic_uav_release_keeps_dimension_and_channel_class) {
  // Compare the defined fields only. The final word is union padding.
  const auto same = [](const auto& restored, const auto& expected) {
    return restored && std::equal(expected.begin(), expected.begin() + 9, restored->begin());
  };
  for (const u32 dim : {2u, 3u, 4u, 5u, 8u}) {
    for (const u32 format : {28u, 30u, 41u, 42u, 43u}) {
      CK(same(dh::detail::released_uav_words({format, dim}), dh::null_uav_words(dim, format)));
    }
  }
  for (const u32 format : {28u, 30u, 41u, 42u, 43u}) {
    CK(same(dh::detail::released_uav_words({format, 1}), dh::null_uav_buffer_words(buffer_uav(format, 0, 0))));
  }
  CK(same(dh::detail::released_uav_words({39, 1, 0, 0, 1, 0, 0, 0, 1}), kRawNull));
  CK(!dh::detail::released_uav_words({0, 4}));
  CK(!dh::detail::released_uav_words({28, 6}));
}

TEST(gpu_descriptor_host_a_null_unordered_view_of_no_known_class_is_unsigned) {
  using Nine = std::array<u32, 9>;
  const auto nine = [](const std::array<u32, 10>& w) {
    Nine n;
    std::copy_n(w.begin(), 9, n.begin());
    return n;
  };
  // No description: of a texture, of a buffer.
  CK(!dh::unordered_format(ds::Unordered{0, 0, std::nullopt}));
  CK(nine(dh::null_uav_words(std::nullopt, std::nullopt)) == Nine{kR32Uint, 4, 0, 0, 0, 0, 0, 0, 0});
  CK(nine(dh::null_uav_buffer_words(ds::Unordered{0, 0, std::nullopt})) == kRawNull);
  // A description that names no format, in every dimension.
  CK(null_unordered(unordered(0, 2)) == Nine{kR32Uint, 2, 0, 0, 0, 0, 0, 0, 0});
  CK(null_unordered(unordered(0, 3)) == Nine{kR32Uint, 3, 0, 0, 1, 0, 0, 0, 0});
  CK(null_unordered(unordered(0, 4)) == Nine{kR32Uint, 4, 0, 0, 0, 0, 0, 0, 0});
  CK(null_unordered(unordered(0, 5)) == Nine{kR32Uint, 5, 0, 0, 1, 0, 0, 0, 0});
  CK(null_unordered(unordered(0, 8)) == Nine{kR32Uint, 8, 0, 0, ~u32{0}, 0, 0, 0, 0});
  // A dimension that is none of a texture's: 2D.
  CK(null_unordered(unordered(0, 0)) == Nine{kR32Uint, 4, 0, 0, 0, 0, 0, 0, 0});
  // Block-compressed, video and numbers that are no format: no class, the unsigned null.
  bool ok = true;
  for (const u32 format : {71u, 77u, 95u, 98u, 103u, 200u, ~u32{0}}) {
    for (const u32 dimension : {1u, 2u, 3u, 4u, 5u, 8u})
      ok = ok && null_unordered(unordered(format, dimension))[0] == kR32Uint;
    ok = ok && dh::null_kind_buf_uav(unordered(format, 1)) == dh::kNullKindBufUav;
  }
  CK(ok);
  // Raw and structured buffer views: raw, whatever is looked at.
  CK(null_unordered(buffer_uav(39, 0, 1)) == kRawNull && null_unordered(buffer_uav(0, 16, 0)) == kRawNull);
}

TEST(gpu_descriptor_host_a_null_unordered_view_is_in_no_format_the_host_refuses) {
  bool ok = true;
  const auto one = [&](u32 format) {
    for (u32 dimension = 0; dimension <= 12; ++dimension) {
      const std::array<u32, 9> desc = null_unordered(unordered(format, dimension));
      // (A buffer view that names no format is no typed one.)
      const bool raw = dimension == 1 && desc == kRawNull;
      ok = ok && (raw || desc[0] == kR32Float || desc[0] == kR32Uint);
    }
    for (const auto& [stride, flags] : std::array<std::pair<u32, u32>, 3>{{{0, 1}, {16, 0}, {16, 1}}})
      ok = ok && null_unordered(buffer_uav(format, stride, flags)) == kRawNull;
  };
  for (u32 format = 0; format <= 300; ++format) one(format);
  one(~u32{0});
  CK(ok);
}

TEST(gpu_descriptor_host_null_kinds_are_distinct_and_tell_float_from_unsigned) {
  const std::set<u8> kinds = {dh::kNullKindOther,      dh::kNullKindCbv,       dh::kNullKindBufSrv, dh::kNullKindBufUav,
                              dh::kNullKindDefaultSrv, dh::kNullKindBufUavRaw, dh::kNullKindBufUavFloat};
  CK(kinds.size() == 7);
  CK(dh::null_kind_for(unordered(10, 1)) == dh::kNullKindBufUavFloat);
  CK(dh::null_kind_for(unordered(28, 1)) == dh::kNullKindBufUavFloat);
  CK(dh::null_kind_for(unordered(12, 1)) == dh::kNullKindBufUav);
  CK(dh::null_kind_for(unordered(43, 1)) == dh::kNullKindBufUav);
  CK(dh::null_kind_for(buffer_uav(39, 0, 1)) == dh::kNullKindBufUavRaw);
  // A placed view's likewise.
  CK(dh::null_kind_for(placed_uav(1, 0, 10, 1)) == dh::kNullKindBufUavFloat);
  CK(dh::null_kind_for(placed_uav(1, 0, 12, 1)) == dh::kNullKindBufUav);
  // The other kinds.
  CK(dh::null_kind_for(ds::Constant{0, 256}) == dh::kNullKindCbv);
  CK(dh::null_kind_for(ds::Shader{0, std::array<u32, 10>{28, 1}}) == dh::kNullKindBufSrv);
  CK(dh::null_kind_for(ds::Shader{0, std::array<u32, 10>{28, 4}}) == dh::kNullKindOther);
  CK(dh::null_kind_for(ds::Sampler{}) == dh::kNullKindOther);
  // Every buffer view's kind names the null made for it.
  bool ok = true;
  for (u32 format = 0; format <= 300; ++format)
    for (const auto& [stride, flags] : std::array<std::pair<u32, u32>, 3>{{{0, 0}, {0, 1}, {16, 0}}}) {
      const ds::View view = buffer_uav(format, stride, flags);
      const u32 null = dh::null_uav_buffer_words(view)[0];
      const u8 kind = null == kR32Typeless ? dh::kNullKindBufUavRaw
                      : null == kR32Float  ? dh::kNullKindBufUavFloat
                                           : dh::kNullKindBufUav;
      ok = ok && dh::null_kind_for(view) == kind;
    }
  CK(ok);
  // A texture view's null is made at every making: no kind is kept.
  CK(dh::null_kind_for(unordered(10, 4)) == dh::kNullKindOther);
}

// The three GPU-based validation reports the nulls' channel classes answer.
TEST(gpu_descriptor_host_null_views_have_the_channel_class_their_handles_expect) {
  const auto cls = [](const ds::View& view) { return dh::channels(null_unordered(view)[0]); };
  bool ok = true;
  // "Expected: FLOAT/UNORM/SNORM, In Descriptor: UINT": typed buffer views of
  // floats, 2D targets a dispatch writes, their arrays, a 3D one, and a depth
  // texture's (its colour twin's).
  for (const u32 format : {2u, 10u, 41u}) ok = ok && cls(unordered(format, 1)) == dh::Channels::Float;
  for (const u32 format : {10u, 26u, 28u, 86u})
    for (const u32 dimension : {4u, 5u, 8u}) ok = ok && cls(unordered(format, dimension)) == dh::Channels::Float;
  ok = ok && cls(unordered(40, 4)) == dh::Channels::Float;
  CK(ok);
  // "Expected: UINT, In Descriptor: SINT" is not made in its place: the null
  // of an integer view, signed or not, stays unsigned.
  for (const u32 format : {42u, 17u, 12u, 57u, 43u, 14u})
    for (const u32 dimension : {1u, 2u, 3u, 4u, 5u, 8u})
      ok = ok && cls(unordered(format, dimension)) == dh::Channels::Unsigned;
  CK(ok);
  // No null shader view has integer channels: a texture view of normalized
  // channels in the title's dimension, or a raw buffer view.
  CK(dh::channels(dh::null_view_words()[0]) == dh::Channels::Float);
  for (const u32 format : {28u, 42u, 14u, 62u, 0u, 98u}) {
    for (u32 dimension = 2; dimension <= 10; ++dimension) {
      const auto desc = dh::null_like_words({format, dimension, 0, 0, 0, 0, 0, 0, 0, 0});
      ok = ok && desc && dh::channels((*desc)[0]) == dh::Channels::Float && (*desc)[1] == dimension;
    }
    // No dimension, a buffer, a structure: the 2D null of null_view.
    for (const u32 dimension : {0u, 1u, 11u})
      ok = ok && !dh::null_like_words({format, dimension, 0, 0, 0, 0, 0, 0, 0, 0});
  }
  CK(ok);
  const std::array<u32, 10> buffer = dh::null_buffer_view_words();
  CK(buffer[0] == kR32Typeless && (buffer[8] & 1) != 0);
}

TEST(gpu_descriptor_host_copy_memo_defaults_off_and_honors_enable_values) {
  CK(!dh::parse_copy_memo(std::nullopt) && !dh::parse_copy_memo("") && !dh::parse_copy_memo("0"));
  CK(!dh::parse_copy_memo("off") && !dh::parse_copy_memo("FALSE") && !dh::parse_copy_memo(" no "));
  CK(!dh::parse_copy_memo("invalid"));
  CK(dh::parse_copy_memo("1") && dh::parse_copy_memo("on") && dh::parse_copy_memo("TRUE"));
  CK(dh::parse_copy_memo(" yes "));
}

TEST(gpu_descriptor_host_copy_memo_weak_does_not_pin_and_falls_back_after_eviction) {
  dh::CopyMemo<u64> memo;
  auto owner = std::make_shared<u64>(42);
  u32 misses = 0, hits = 0;
  const auto one = [] { return u64{1}; };
  const auto ten = [] { return u64{10}; };
  const auto hit = [&](const std::shared_ptr<u64>&) { ++hits; };
  // The first lookup keeps a weak pointer; once the caller drops its own, the count is 1.
  {
    const auto v1 = memo.get_or_insert_with(0x1000, 1, 10, 0xA000, 64, one, ten, hit, [&](u64, u64) {
      ++misses;
      return owner;
    });
    RQ(v1 != nullptr);
    CK(*v1 == 42 && owner.use_count() == 2);
  }
  CK(owner.use_count() == 1 && misses == 1 && hits == 0);
  // A hit takes the weak pointer, runs on_hit, and again leaves the count at 1.
  {
    const auto v2 = memo.get_or_insert_with(0x1000, 1, 10, 0xA000, 64, one, ten, hit, [&](u64, u64) {
      ++misses;
      return std::make_shared<u64>(999);
    });
    CK(v2 == owner);
  }
  CK(owner.use_count() == 1 && misses == 1 && hits == 1);
  // The copy goes (an idle window reclaimed on another thread): the lookup
  // sees a dead entry, clears it and looks up afresh.
  owner.reset();
  auto replacement = std::make_shared<u64>(99);
  {
    const auto v3 = memo.get_or_insert_with(0x1000, 1, 10, 0xA000, 64, one, ten, hit, [&](u64, u64) {
      ++misses;
      return replacement;
    });
    CK(v3 == replacement);
  }
  CK(replacement.use_count() == 1 && misses == 2 && hits == 1 && memo.filled() == 1);
  // If the replacement goes and the lookup finds nothing, the dead slot stays cleared.
  replacement.reset();
  const auto gone = memo.get_or_insert_with(0x1000, 1, 10, 0xA000, 64, one, ten, hit, [&](u64, u64) {
    ++misses;
    return std::shared_ptr<u64>();
  });
  CK(gone == nullptr && memo.filled() == 0 && misses == 3 && hits == 1);
}

TEST(gpu_descriptor_host_copy_memo_invalidates_on_list_seq_frame_clear_and_scope) {
  dh::CopyMemo<u64> memo;
  const auto a = std::make_shared<u64>(10), b = std::make_shared<u64>(20), c = std::make_shared<u64>(30),
             d = std::make_shared<u64>(40);
  u32 misses = 0, hits = 0;
  const auto hit = [&](const std::shared_ptr<u64>&) { ++hits; };
  const auto look = [&](usize list, u64 seq, u64 frame, u64 address, std::shared_ptr<u64> found) {
    return memo.get_or_insert_with(
        list, seq, frame, address, 64, [=] { return seq; }, [=] { return frame; }, hit, [&](u64, u64) {
          ++misses;
          return found;
        });
  };
  CK(look(0x1000, 1, 10, 0xA000, a) == a);
  // Nothing found is never kept.
  CK(look(0x1000, 1, 10, 0xB000, nullptr) == nullptr);
  // A change of the stage sequence, of the frame and of the list each empty the memo.
  CK(look(0x1000, 2, 10, 0xA000, b) == b);
  CK(look(0x1000, 2, 11, 0xA000, c) == c);
  CK(look(0x2000, 2, 11, 0xA000, d) == d);
  CK(misses == 5 && hits == 0);
  // clear_for leaves other lists' entries and clears the named list's.
  memo.clear_for(0x1000);
  CK(memo.filled() == 1);
  memo.clear_for(0x2000);
  CK(memo.filled() == 0);
  // A scope that is off does not touch the thread's list.
  CK(dh::memo_list() == 0);
  {
    const dh::MemoScope off = dh::memo_scope_with(0x9999, false);
    CK(dh::memo_list() == 0);
  }
  CK(dh::memo_list() == 0);
  // Nested scopes that are on give back the list before them.
  {
    const dh::MemoScope outer = dh::memo_scope_with(0x1111, true);
    CK(dh::memo_list() == 0x1111);
    {
      const dh::MemoScope inner = dh::memo_scope_with(0x2222, true);
      CK(dh::memo_list() == 0x2222);
    }
    CK(dh::memo_list() == 0x1111);
  }
  CK(dh::memo_list() == 0);
}

TEST(gpu_descriptor_host_copy_memo_rejects_a_stale_hit_after_a_stage_change) {
  std::atomic<u64> seq{1};
  const auto old_copy = std::make_shared<u64>(100), new_copy = std::make_shared<u64>(200);
  std::mutex mapping_mu;
  std::shared_ptr<u64> mapping = old_copy;
  dh::CopyMemo<u64> memo;
  u32 hits = 0, misses = 0;
  const auto read_seq = [&] { return seq.load(); };
  const auto ten = [] { return u64{10}; };
  const auto hit = [&](const std::shared_ptr<u64>&) { ++hits; };
  const auto lookup = [&](u64, u64) {
    ++misses;
    std::lock_guard lock(mapping_mu);
    return mapping;
  };
  // Prime the memo at sequence 1.
  CK(memo.get_or_insert_with(0x1000, seq.load(), 10, 0xA000, 64, read_seq, ten, hit, lookup) == old_copy);
  CK(misses == 1 && hits == 0 && memo.filled() == 1);
  // The reader samples the sequence, then a writer remaps and advances it.
  const u64 seq_before = seq.load();
  std::thread([&] {
    std::lock_guard lock(mapping_mu);
    mapping = new_copy;
    seq.fetch_add(1);
  }).join();
  // The old copy is still alive (held here), yet the check after the hit
  // finds sequence 2: the stale copy is dropped, the memo cleared, and a
  // fresh lookup gives the new one.
  const auto got = memo.get_or_insert_with(0x1000, seq_before, 10, 0xA000, 64, read_seq, ten, hit, lookup);
  CK(got == new_copy && hits == 0 && misses == 2 && memo.filled() == 0);
  CK(old_copy.use_count() == 1);
  // Lookups at the new sequence fill the memo and hit.
  CK(memo.get_or_insert_with(0x1000, 2, 10, 0xA000, 64, read_seq, ten, hit, lookup) == new_copy);
  const auto cached = memo.get_or_insert_with(0x1000, 2, 10, 0xA000, 64, read_seq, ten, hit, [&](u64, u64) {
    ++misses;
    return std::shared_ptr<u64>();
  });
  CK(cached == new_copy && misses == 3 && hits == 1 && memo.filled() == 1);
}

TEST(gpu_descriptor_host_copy_memo_does_not_keep_a_miss_a_stage_change_overtook) {
  std::atomic<u64> seq{1};
  const auto old_copy = std::make_shared<u64>(10), new_copy = std::make_shared<u64>(20);
  std::shared_ptr<u64> mapping = old_copy;
  dh::CopyMemo<u64> memo;
  u32 hits = 0, misses = 0;
  const auto read_seq = [&] { return seq.load(); };
  const auto ten = [] { return u64{10}; };
  const auto hit = [&](const std::shared_ptr<u64>&) { ++hits; };
  // The reader misses at sequence 1; the sequence moves to 2 while its lookup runs.
  const auto got = memo.get_or_insert_with(0x1000, 1, 10, 0xA000, 64, read_seq, ten, hit, [&](u64, u64) {
    ++misses;
    const std::shared_ptr<u64> snapshot = mapping;
    std::thread([&] {
      mapping = new_copy;
      seq.fetch_add(1);
    }).join();
    return snapshot;
  });
  CK(got == old_copy && memo.filled() == 0);
  // The next lookup at sequence 2 misses and gives the new copy.
  const auto next = memo.get_or_insert_with(0x1000, 2, 10, 0xA000, 64, read_seq, ten, hit, [&](u64, u64) {
    ++misses;
    return mapping;
  });
  CK(next == new_copy && misses == 2 && hits == 0 && memo.filled() == 1);
}

// A slot given back and taken again at once keeps what its new taker put
// there: the release takes the old resource before the slot reads free, never
// the new one after (one slot, two threads, many rounds).
TEST(gpu_descriptor_host_a_released_slot_taken_again_keeps_the_new_takers_resource) {
  constexpr usize kRounds = 20'000;
  std::mutex next_mu;
  std::vector<bool> taken = {true};
  std::mutex kept_mu;
  usize kept = 0;  // 0: nothing; else a resource's number + 1
  std::barrier barrier(2);
  std::vector<usize> retired;
  bool counted = true;
  std::thread releaser([&] {
    for (usize round = 0; round < kRounds; ++round) {
      // The slot is taken and keeps this round's old resource.
      {
        std::lock_guard lock(kept_mu);
        kept = 2 * round + 1;
      }
      {
        std::lock_guard lock(next_mu);
        taken[0] = true;
      }
      barrier.arrive_and_wait();
      u32 count = 0;
      const std::vector<usize> old = dh::give_back<usize>(
          next_mu, taken, 1, 0, 1, 0, 1,
          [&](usize) {
            std::lock_guard lock(kept_mu);
            return std::exchange(kept, usize{0});
          },
          [&](u32 given) { count = given; });
      retired.insert(retired.end(), old.begin(), old.end());
      counted = counted && count == 1;
      barrier.arrive_and_wait();
      // The taker looks at the slot before the next round.
      barrier.arrive_and_wait();
    }
  });
  usize lost = 0;
  bool fresh = true;
  for (usize round = 0; round < kRounds; ++round) {
    barrier.arrive_and_wait();
    // Take the slot as soon as it reads free, and keep a new resource.
    for (;;) {
      std::lock_guard lock(next_mu);
      if (!taken[0]) {
        taken[0] = true;
        break;
      }
    }
    const usize mine = 2 * round + 2;
    {
      std::lock_guard lock(kept_mu);
      fresh = fresh && kept != mine;
      kept = mine;
    }
    barrier.arrive_and_wait();
    {
      std::lock_guard lock(kept_mu);
      if (kept != mine) ++lost;
    }
    barrier.arrive_and_wait();
  }
  releaser.join();
  CK(counted && fresh);
  CK(lost == 0);  // else the new taker's resource was taken from it
  CK(std::ranges::all_of(retired, [](usize r) { return r % 2 == 1; }));  // only old resources were retired
  CK(retired.size() <= kRounds);
}

// Only slots that were taken are emptied and counted, and a range past the
// dynamic slots or one that overflows is cut where they end.
TEST(gpu_descriptor_host_give_back_counts_and_empties_only_taken_slots) {
  std::mutex next_mu;
  std::vector<bool> taken = {true, false, true, true};
  std::vector<u32> kept = {1, 2, 3, 4, 5, 6};  // slot i keeps i + 1 (0: nothing)
  const auto take = [&](usize index) { return std::exchange(kept[index], u32{0}); };
  u32 count = 0;
  auto old = dh::give_back<u32>(next_mu, taken, kept.size(), 2, 4, 0, 3, take, [&](u32 given) { count = given; });
  CK(count == 2 && old == std::vector<u32>{3, 5});
  CK(kept[3] == 4);  // a free slot keeps what it had
  CK(taken == std::vector<bool>{false, false, false, true});
  old = dh::give_back<u32>(next_mu, taken, kept.size(), 2, 4, 3, ~u32{0}, take, [&](u32 given) { count = given; });
  CK(count == 1 && old == std::vector<u32>{6});
  bool told = false;
  old = dh::give_back<u32>(next_mu, taken, kept.size(), 2, 4, 9, 1, take, [&](u32) { told = true; });
  CK(old.empty() && !told);
}

TEST(gpu_descriptor_host_only_sampler_records_are_samplers_in_a_heap_of_views) {
  CK(dh::sampler_in_views(ds::Sampler{}, "test") && dh::sampler_in_views(ds::ConsoleSampler{}, "test"));
  CK(!dh::sampler_in_views(ds::Constant{0, 256}, "test"));
  CK(!dh::sampler_in_views(ds::Shader{0, std::nullopt}, "test"));
  CK(!dh::sampler_in_views(ds::Unordered{0, 0, std::nullopt}, "test"));
}

// descriptor/host/stripes.rs's tests.
TEST(gpu_descriptor_host_stripes_are_bounded_and_spread_regular_strides) {
  bool ok = true;
  for (const usize size : {usize{0}, usize{1}, usize{63}, usize{128}, usize{4096}, usize{1000000}, usize{~u32{0}}})
    for (const u8 mode : {u8{0}, u8{1}, u8{2}}) {
      const dh::Stripes map(size, mode);
      ok = ok && map.len() >= 64 && map.len() <= 16384;
      for (u32 i = 0; i < 10000; ++i) ok = ok && map.at(i) < map.len();
      if (mode == 0) ok = ok && map.at(128) == 0;
    }
  CK(ok);
  const dh::Stripes m(usize{1} << 20, 2);
  std::set<usize> spread;
  for (u32 i = 0; i < 256; ++i) spread.insert(m.at(i * 64));
  CK(spread.size() > 200);
}

TEST(gpu_descriptor_host_default_and_unknown_stripe_modes_keep_the_original_mapping) {
  bool ok = true;
  for (const u8 mode : {u8{0}, u8{3}, u8{255}}) {
    const dh::Stripes m(1'000'000, mode);
    ok = ok && m.len() == 64;
    for (const u32 i : {0u, 1u, 63u, 64u, 999'999u, ~u32{0}}) ok = ok && m.at(i) == (usize{i} & 63);
  }
  CK(ok);
  CK(dh::Stripes(1'000'000, 1).len() == 1024 && dh::Stripes(1'000'000, 2).len() == 16384);
}

// The stage region can outlive the heap that created its shifts mapping.
// A separate witness keeps this test safe even when the region loses its reference.
TEST(gpu_descriptor_host_shift_mapping_survives_the_host_heap) {
  MEMORYSTATUSEX memory{};
  memory.dwLength = sizeof memory;
  if (!host_device() || !GlobalMemoryStatusEx(&memory) || memory.ullAvailPhys < (u64{3} << 30)) {
    std::printf("  (shift mapping lifetime needs a host device and 3 GiB of free memory)\n");
    return;
  }
  static std::shared_ptr<dh::Shifts> staged;
  staged.reset();
  ds::detail::reset();
  dh::detail::reset();
  ds::set_host_side({});
  ds::set_descriptor_hooks({});
  const u32 limit = ds::view_heap_limit(), end = ds::view_title_limit();
  auto h = with_device();
  h.upload_buffer = [](u64 bytes, ID3D12Resource** buffer, u8** data) {
    D3D12_HEAP_PROPERTIES props{};
    props.Type = D3D12_HEAP_TYPE_UPLOAD;
    props.CreationNodeMask = props.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes;
    rd.Height = rd.DepthOrArraySize = rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ID3D12Resource* resource = nullptr;
    if (FAILED(g_host->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                               nullptr, IID_PPV_ARGS(&resource))))
      return false;
    D3D12_RANGE no_read{};
    void* ptr = nullptr;
    if (FAILED(resource->Map(0, &no_read, &ptr))) {
      resource->Release();
      return false;
    }
    *buffer = resource;
    *data = static_cast<u8*>(ptr);
    return true;
  };
  h.stage_use_region = [](ID3D12DescriptorHeap*, usize, u32, u32, u32, const std::shared_ptr<dh::Shifts>& table) {
    staged = table;
  };
  dh::set_host_hooks(h);
  auto heap = dh::HostHeap::make(false, 64);
  CK(heap && staged && heap->shifts_buffer());
  if (heap && staged && heap->shifts_buffer()) {
    ID3D12Resource* const buffer = heap->shifts_buffer();
    const dh::Kept witness(buffer);
    heap->set_shift(7, 8);
    CK(heap->held_shift(7) == 8);
    const auto run = heap->dynamic(2);
    CK(run.has_value());
    if (run) {
      // A slot can show a raw view until its owning list finishes. An
      // adjacent slot must keep its shift and reference until its own release.
      CK(heap->raw_at(*run, buffer, 0, 256) && heap->raw_at(*run + 1, buffer, 0, 256));
      heap->set_shift(*run, 4);
      heap->set_shift(*run + 1, 8);
      heap->release(*run, 1);
      CK(heap->held_shift(*run) == 0 && !heap->keeps(*run));
      CK(heap->held_shift(*run + 1) == 8 && heap->keeps(*run + 1));
      heap->release(*run + 1, 1);
      CK(heap->held_shift(*run + 1) == 0 && !heap->keeps(*run + 1));
    }
    // A placed texture is held by the recording list, not by kept_[index].
    // The lookup's actual descriptor is the one to clear when the list ends.
    static ID3D12Resource* texture = nullptr;
    D3D12_HEAP_PROPERTIES props{};
    props.Type = D3D12_HEAP_TYPE_DEFAULT;
    props.CreationNodeMask = props.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC image{};
    image.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    image.Width = image.Height = 4;
    image.DepthOrArraySize = 2;
    image.MipLevels = 1;
    image.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    image.SampleDesc.Count = 1;
    const auto single = heap->dynamic(1);
    CK(single.has_value());
    if (single && SUCCEEDED(g_host->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &image,
                                                           D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                           IID_PPV_ARGS(&texture)))) {
      auto registry = ds::descriptor_hooks();
      registry.texevents_takes = [](const ds::View&) { return true; };
      ds::set_descriptor_hooks(registry);
      auto lookup = h;
      lookup.texevents_lookup = [](const ds::View&) {
        dh::EventFound found;
        found.found = true;
        found.texture = texture;
        found.words = {28, 8, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 0, 0, 1};
        return found;
      };
      dh::set_host_hooks(lookup);
      {
        const auto held = heap->make_held(*single, ds::Placed{false, {}, {}});
        CK(held.get() == texture && !heap->keeps(*single));
        heap->set_shift(*single, 8);
        heap->release(*single, 1);
        CK(heap->held_shift(*single) == 0 && held.get() == texture && !dh::device_removed());
      }
      ds::set_descriptor_hooks({});
      dh::set_host_hooks(h);
      CK(texture->Release() == 0);
      texture = nullptr;
    } else {
      CK(false);
    }
    heap.reset();
    const u32 before = references(buffer);
    dh::write_shift(staged.get(), 7, 8);
    dh::write_shift(staged.get(), 7, 4);
    dh::write_shift(staged.get(), dh::kSlotStridesCount, 4);
    staged.reset();
    CK(before == references(buffer) + 1);
  }
  heap.reset();
  staged.reset();
  ds::set_view_heap_limit(limit);
  ds::set_view_title_limit(end);
  dh::detail::reset();
  dh::set_host_hooks({});
}

// A staged view can be reissued without a store to write-combined memory.
TEST(gpu_descriptor_host_shifts_write_only_a_changed_slot) {
  std::vector<u32> slots(dh::kSlotStridesCount + 1, 0);
  dh::Shifts table(slots.data(), dh::Kept{});
  dh::write_shift(&table, 7, 8);
  CK(slots[7] == 8);
  slots[7] = 0xDEADBEEF;
  dh::write_shift(&table, 7, 8);
  CK(slots[7] == 0xDEADBEEF);
  dh::write_shift(&table, 7, 4);
  CK(slots[7] == 4);
  dh::write_shift(&table, dh::kSlotStridesCount, 4);
  CK(slots.back() == 0);
}

TEST(gpu_descriptor_host_by_heap_pass_does_not_requeue_buffer_changes) {
  if (!host_device()) return;
  const u32 limit_before = ds::view_heap_limit();
  const u32 title_before = ds::view_title_limit();
  ds::set_view_heap_limit(0);
  ds::set_view_title_limit(0);
  dh::detail::reset();
  dh::set_host_hooks(with_device());
  auto heap = dh::HostHeap::make(false, 64);
  RQ(heap != nullptr);
  const ob::This title = title_heap(ds::kViews, 64);
  RQ(title != nullptr);
  const u64 start = ds::start_of(ds::heap_of(title));
  const ob::This dev = gpu::device::device();
  std::array<u32, 14> placed_buffer{};
  placed_buffer[0] = 1;
  placed_buffer[4] = 0x1000;
  std::array<u32, 16> placed_view{};
  placed_view[1] = 1;
  placed_view[2] = 0x1688;
  placed_view[6] = 4;
  placed_view[7] = 16;
  placed_view[10] = 0x10000;
  using PlacedFn = void (*)(ob::This, const std::array<u32, 14>*, const std::array<u32, 16>*, u64);
  at<PlacedFn>(dev, 70)(dev, &placed_buffer, &placed_view, start + 32);
  at<PlacedFn>(dev, 70)(dev, &placed_buffer, &placed_view, start + 64);
  // Title write queues slot 1; draining clears changed_.
  CK(heap->mirror_by(1, start + 32, dh::By::Write).has_value());
  CK(heap->buffer_slots() == std::vector<u32>{1});
  CK(heap->buffer_changes() == std::vector<u32>{1});
  CK(heap->buffer_changes().empty());
  // Mirroring from the heap pass makes the view without re-queueing slot 1.
  CK(heap->mirror_by(1, start + 32, dh::By::HeapPass).has_value());
  CK(heap->buffer_slots() == std::vector<u32>{1});
  CK(heap->buffer_changes().empty());
  // Negative control: By::Draw still records slot 2 in buffer_changes().
  CK(heap->mirror_by(2, start + 64, dh::By::Draw).has_value());
  CK(heap->buffer_changes() == std::vector<u32>{2});
  // Clearing the slot's record and mirroring via By::HeapPass drops it from
  // buffer_slots() without re-queueing it into buffer_changes().
  std::memset(reinterpret_cast<void*>(start + 32), 0, 32);
  CK(!heap->mirror_by(1, start + 32, dh::By::HeapPass).has_value());
  CK(heap->buffer_slots() == std::vector<u32>{2});
  CK(heap->buffer_changes().empty());
  CK(drop_ref(title) == 0);
  heap.reset();
  ds::set_view_heap_limit(limit_before);
  ds::set_view_title_limit(title_before);
  dh::detail::reset();
  dh::set_host_hooks({});
}
