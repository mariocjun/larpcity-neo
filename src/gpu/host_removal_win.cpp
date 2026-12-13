// host_removal.h's real calls (D3D12 and the functions of other files on master) and fill_removal_hooks().
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_removal.h"

#include <mutex>
#include <windows.h>

#include "larp/core/log.h"
#include "larp/gpu/async_lane.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/host_relayland.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/present_hooks.h"

namespace larp::gpu::host {

namespace {
// shadow::near: <windows.h> defines `near` (to nothing).
#pragma push_macro("near")
#undef near
std::string shadow_near(u64 va) { return shadow::near(va); }
#pragma pop_macro("near")
}  // namespace

RemovalCalls real_removal_calls() noexcept {
  RemovalCalls r;
  r.has_dred = [](ID3D12Device* device) {
    ID3D12DeviceRemovedExtendedData1* dred = nullptr;
    if (device == nullptr || FAILED(device->QueryInterface(IID_PPV_ARGS(&dred)))) return false;
    dred->Release();
    return true;
  };
  r.page_fault = [](ID3D12Device* device) -> std::optional<D3D12_DRED_PAGE_FAULT_OUTPUT1> {
    ID3D12DeviceRemovedExtendedData1* dred = nullptr;
    if (FAILED(device->QueryInterface(IID_PPV_ARGS(&dred)))) return std::nullopt;
    D3D12_DRED_PAGE_FAULT_OUTPUT1 out{};
    const HRESULT hr = dred->GetPageFaultAllocationOutput1(&out);
    dred->Release();
    if (FAILED(hr)) return std::nullopt;
    return out;
  };
  r.breadcrumbs = [](ID3D12Device* device) -> std::expected<D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT, WinError> {
    ID3D12DeviceRemovedExtendedData1* dred = nullptr;
    if (const HRESULT hr = device->QueryInterface(IID_PPV_ARGS(&dred)); FAILED(hr)) {
      return std::unexpected(error_from_thread(static_cast<i32>(hr)));
    }
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT out{};
    const HRESULT hr = dred->GetAutoBreadcrumbsOutput(&out);
    dred->Release();
    if (FAILED(hr)) return std::unexpected(error_from_thread(static_cast<i32>(hr)));
    return out;
  };
  r.dred_on = [] { return create_calls().dred_on != nullptr && create_calls().dred_on(); };
  r.numeric_dred = [] {
    wchar_t value[2]{};
    return GetEnvironmentVariableW(L"LARP_D3D12_DRED_NUMERIC", value, 2) == 1 && value[0] == L'1';
  };
  r.shadow_near = &shadow_near;
  r.near_heaps = [](u64 va) { return descriptor::host::near_heaps(va); };
  r.lists_of = [](const list::HostList& l) {
    // Read only the lists this run already holds. Never create a side list or query a DRED object.
    auto* mirror = l.recording ? async_lane::alternate(*l.recording, l.list) : nullptr;
    return DredLists{l.list, l.prelude_list, l.behind_list, mirror};
  };
  r.notes_of = [](const list::HostList& l) {
    const std::lock_guard lock(l.notes_mu);
    return l.notes;
  };
  r.pipelines_of = [](const list::HostList& l) {
    const std::lock_guard lock(l.pipelines_mu);
    return l.pipelines;
  };
  r.stored = [](void* queue) { return static_cast<ID3D12InfoQueue*>(queue)->GetNumStoredMessages(); };
  r.get_message = [](void* queue, u64 i, D3D12_MESSAGE* message, usize* size) -> i32 {
    SIZE_T s = *size;
    const HRESULT hr = static_cast<ID3D12InfoQueue*>(queue)->GetMessage(i, message, &s);
    *size = s;
    return static_cast<i32>(hr);
  };
  r.clear_messages = [](void* queue) { static_cast<ID3D12InfoQueue*>(queue)->ClearStoredMessages(); };
  r.warn = [](std::string_view text) { log_text(Level::Warn, "larp_gpu::host", text); };
  r.create_heap = [](ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type,
                     u32 count) -> std::expected<void*, WinError> {
    D3D12_DESCRIPTOR_HEAP_DESC desc{};
    desc.Type = type;
    desc.NumDescriptors = count;
    ID3D12DescriptorHeap* heap = nullptr;
    if (const HRESULT hr = device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&heap)); FAILED(hr)) {
      return std::unexpected(error_from_thread(static_cast<i32>(hr)));
    }
    return heap;
  };
  r.heap_start = [](void* heap) -> usize {
    return static_cast<ID3D12DescriptorHeap*>(heap)->GetCPUDescriptorHandleForHeapStart().ptr;
  };
  r.release_heap = [](void* heap) {
    if (heap != nullptr) static_cast<ID3D12DescriptorHeap*>(heap)->Release();
  };
  r.create_rtv = [](ID3D12Device* device, ID3D12Resource* resource, const D3D12_RENDER_TARGET_VIEW_DESC* desc,
                    usize handle) { device->CreateRenderTargetView(resource, desc, {handle}); };
  r.create_dsv = [](ID3D12Device* device, ID3D12Resource* resource, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc,
                    usize handle) { device->CreateDepthStencilView(resource, desc, {handle}); };
  r.in_texture = [](ID3D12Resource* texture, const std::array<u32, 10>& words, usize at, bool unordered) {
    return descriptor::host::in_texture(texture, words, at, unordered);
  };
  r.fail = [](std::string what) { fail(std::move(what)); };
  return r;
}

void fill_removal_hooks() noexcept {
  RelayLandCalls land = relay_land_calls();
  land.removal_data = [](Host& host, std::span<const list::HostList* const> runs) { return removal_data(host, runs); };
  land.log_messages = [](Host& host) { (void)log_messages(host); };
  set_relay_land_calls(land);

  ReportHooks& report = report_hooks();
  report.removal_data = []() -> std::string {
    const Host* h = host_if_initialized();
    return h != nullptr ? early_removal_data(*h) : std::string();
  };
  report.log_messages = []() -> std::optional<std::string> {
    const Host* h = host_if_initialized();
    return h != nullptr ? log_messages(*h) : std::nullopt;
  };

  pipeline::PipelineHooks ph = pipeline::pipeline_hooks();
  ph.host_log_messages = [] {
    if (const Host* h = host_if_initialized()) (void)log_messages(*h);
  };
  pipeline::set_pipeline_hooks(ph);

  list::ListHooks lh = list::list_hooks();
  lh.host_rtv = [](u32 slot, ID3D12Resource* texture, const D3D12_RENDER_TARGET_VIEW_DESC* desc) -> usize {
    const Host* h = host_if_initialized();
    return h != nullptr ? rtv(*h, slot, texture, desc) : 0;
  };
  lh.host_dsv = [](ID3D12Resource* texture, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc) -> usize {
    const Host* h = host_if_initialized();
    return h != nullptr ? dsv(*h, texture, desc) : 0;
  };
  list::set_list_hooks(lh);

  present::PresentHooks pr = present::present_hooks();
  pr.host_rtv = [](u32 slot, ID3D12Resource* resource) -> usize {
    const Host* h = host_if_initialized();
    return h != nullptr ? rtv(*h, slot, resource, nullptr) : 0;
  };
  present::set_present_hooks(pr);
}

}  // namespace larp::gpu::host
