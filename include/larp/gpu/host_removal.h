// host.rs's device-removed report, the debug layer's messages and the thread's own target views (larp-gpu at 06c7b857
// with patch upstream/0104, gpu-host-18a; host.rs 11579-11821 of the 0104-patched file, the same lines as the base's
// 11576-11818): Host::removal_data, log_messages, target_views, rtv and dsv.
//
// Differences from the Rust: free functions taking the Host (host.h stays as it is). Every D3D12 call (the
// ID3D12DeviceRemovedExtendedData1 outputs, the ID3D12InfoQueue's messages, the descriptor heaps and views) and every
// function of another file (dred_on, shadow::near, descriptor::host::near_heaps and in_texture, fail, the log) is a
// RemovalCalls entry whose real one is the call itself. A host list's command list, notes and pipelines are read
// through entries too (the refdiff's lists are numbers). tracing::warn!'s fields id and severity follow the text.
// HostList::stamps and slowest (11824-11921) are the diagnostics build's only (#[cfg(feature = "diagnostics")]):
// not ported, as the rest of that build.
//
// Include it after shadow_copy.h and shadow_lookup.h: the <windows.h> it brings defines `small`.
#pragma once

#include <array>
#include <expected>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <d3d12.h>

#include "larp/core/base.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_list.h"

namespace larp::gpu::host {

// D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT: the render target slots of a thread's own view heap (TARGET_SLOTS).
inline constexpr u32 kTargetSlots = 8;

// Borrowed command-list identities held by a run. Only the primary list owns its notes.
struct DredLists {
  ID3D12CommandList* primary = nullptr;
  ID3D12CommandList* prelude = nullptr;
  ID3D12CommandList* copyback = nullptr;
  ID3D12CommandList* compute_mirror = nullptr;
};

// What the functions here call outside host_removal.cpp. Unset: the real ones (host_removal_win.cpp).
struct RemovalCalls {
  // ---- device-removed data (ID3D12DeviceRemovedExtendedData1, the device's cast to it) ----
  // Whether the device casts to it.
  bool (*has_dred)(ID3D12Device* device) = nullptr;
  // GetPageFaultAllocationOutput1 (none: it failed).
  std::optional<D3D12_DRED_PAGE_FAULT_OUTPUT1> (*page_fault)(ID3D12Device* device) = nullptr;
  // GetAutoBreadcrumbsOutput.
  std::expected<D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT, WinError> (*breadcrumbs)(ID3D12Device* device) = nullptr;
  // host.rs's dred_on (CreateCalls::dred_on).
  bool (*dred_on)() = nullptr;
  // shadow::near and descriptor::host::near_heaps.
  std::string (*shadow_near)(u64 va) = nullptr;
  std::string (*near_heaps)(u64 va) = nullptr;
  // ---- a host list's ----
  // The command lists held by this run, its notes (under notes_mu) and its pipelines (under pipelines_mu).
  DredLists (*lists_of)(const list::HostList& list) = nullptr;
  std::vector<list::Note> (*notes_of)(const list::HostList& list) = nullptr;
  std::set<std::string, std::less<>> (*pipelines_of)(const list::HostList& list) = nullptr;
  // ---- the debug layer's queue (ID3D12InfoQueue, Host::messages) ----
  // GetNumStoredMessages; GetMessage(i, message or null, size) (its HRESULT); ClearStoredMessages.
  u64 (*stored)(void* queue) = nullptr;
  i32 (*get_message)(void* queue, u64 i, D3D12_MESSAGE* message, usize* size) = nullptr;
  void (*clear_messages)(void* queue) = nullptr;
  // tracing::warn! (the text, then id= and severity=).
  void (*warn)(std::string_view text) = nullptr;
  // ---- the thread's own view heaps ----
  // device.CreateDescriptorHeap(type, count, no flags): a reference this thread holds until it ends.
  std::expected<void*, WinError> (*create_heap)(ID3D12Device* device, D3D12_DESCRIPTOR_HEAP_TYPE type,
                                                u32 count) = nullptr;
  // heap.GetCPUDescriptorHandleForHeapStart().ptr; the heap's reference let go (the thread's end).
  usize (*heap_start)(void* heap) = nullptr;
  void (*release_heap)(void* heap) = nullptr;
  // device.CreateRenderTargetView / CreateDepthStencilView at `handle`.
  void (*create_rtv)(ID3D12Device* device, ID3D12Resource* resource, const D3D12_RENDER_TARGET_VIEW_DESC* desc,
                     usize handle) = nullptr;
  void (*create_dsv)(ID3D12Device* device, ID3D12Resource* resource, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc,
                     usize handle) = nullptr;
  // descriptor::host::in_texture(texture, words, at, unordered).
  bool (*in_texture)(ID3D12Resource* texture, const std::array<u32, 10>& words, usize at, bool unordered) = nullptr;
  // host::fail (host_report's). It does not return (a stand-in that returns: the caller goes on as if it did not
  // fail; target_views with a heap it could not make answers the handles of a null heap).
  void (*fail)(std::string what) = nullptr;
  // LARP_D3D12_DRED_NUMERIC=1 limits this DRED block to codes and numeric context.
  // It does not enable DRED, the debug layer or filtering of any other log output.
  bool (*numeric_dred)() = nullptr;
};

[[nodiscard]] const RemovalCalls& removal_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_removal_calls(const RemovalCalls& calls) noexcept;
[[nodiscard]] RemovalCalls real_removal_calls() noexcept;

// Host::removal_data: with device-removed data, the faulting address and the allocations it lies in or the title
// memory copy below it; per list that did not finish, the command it stopped at and the commands in flight there
// (or, for a list that never started, its pipelines). Empty without that data (or a note that the D3D12 has none).
[[nodiscard]] std::string removal_data(const Host& host, std::span<const list::HostList* const> runs);
// Copy, upload and view errors can arrive while managing the very ranges a normal report would look up.
// This path asks DRED directly, without consulting the renderer's allocation and command-list tables.
[[nodiscard]] std::string early_removal_data(const Host& host);
// Host::log_messages: the debug layer's messages into our log (the queue emptied); the first error among them.
std::optional<std::string> log_messages(const Host& host);
// Host::target_views: this thread's own heaps' starts, (render target, depth), made at its first call.
[[nodiscard]] std::pair<usize, usize> target_views(const Host& host);
// Host::rtv: a render target view of `resource` (or a typed null view) in this thread's slot `slot` (taken modulo
// kTargetSlots); a description naming a mip or slice the texture does not have makes a typed null view.
usize rtv(const Host& host, u32 slot, ID3D12Resource* resource, const D3D12_RENDER_TARGET_VIEW_DESC* desc);
// Host::dsv: a depth view of `resource` in this thread's depth slot.
usize dsv(const Host& host, ID3D12Resource* resource, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc);

// Points RelayLandCalls removal_data/log_messages, ReportHooks removal_data/log_messages, PipelineHooks
// host_log_messages, ListHooks host_rtv/host_dsv and PresentHooks host_rtv at these (on host(): nothing before the
// host is made). draw's DrawHooks host_rtv/host_dsv (their descriptions as 6 words) stay host-21's. Only host-21
// calls it.
void fill_removal_hooks() noexcept;

namespace detail {
// Debug for str ("" with \0 \t \r \n \" \\
// escaped and other ASCII controls as \u{..}; other characters as they are).
[[nodiscard]] std::string debug_str(std::string_view text);
// Tests, refdiff: this thread's target view heaps let go (as at its end).
void reset_target_views_for_tests() noexcept;
}  // namespace detail

}  // namespace larp::gpu::host
