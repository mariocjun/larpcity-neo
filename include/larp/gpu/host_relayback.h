// host.rs's fetches of what shaders wrote to copies in the card's memory, on the thread that lands flights, and the
// mips' read back of texture levels (larp-gpu at 06c7b857, gpu-host-16b1; host.rs 9465-9903): Host::make_relay_fetch
// (the relay's own list, fence and event), read_now (subresources of a texture copied into a read-back buffer on the
// graphics queue and waited for, with a list, fence and event of its own), relay_card_back (the pieces the compares of
// landed flights flagged, fetched with a list and a wait of the relay's own, merged into title memory) and
// relay_card_inflight (the same pieces taken from the slots the flights' own compare lists copied them to).
//
// Differences from the Rust: free functions taking the Host (host.h stays as it is), as host_relay.h's. Every call
// outside this file goes through a table: host_relay.h's RelayCalls for what 16a calls too (own_pair, card_sent, order,
// shared_buffer, the allocator's and list's Reset/Close/cast, CopyBufferRegion, ExecuteCommandLists, fail, warn), and
// `RelayBackCalls` for the rest (CreateFence, CreateEventW, Signal, SetEventOnCompletion, wait_card,
// Host::read_back_buffer, CopyTextureRegion, Map/Unmap, AddRef of the fence the fetch mark holds, the clock,
// Shadow::opening/card_merge_relay and shadow::relay_fetched). read_now's list, fence and event live in a static
// never let go, as the Rust's static. A fail entry that returns (tests) makes the function return at once.
// CardInflight::brought's `len` holds the piece's END here (the Rust's tuple holds (copy, lo, hi, sent)).
//
// Include it after shadow_copy.h and shadow_lookup.h: the <windows.h> it brings defines `small`.
#pragma once

#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_land.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_relay.h"
#include "larp/gpu/shadow_copy.h"

namespace larp::gpu::host {

// What 16b's functions call outside host_relayback.cpp besides RelayCalls. Unset: the real ones
// (host_relayback_win.cpp).
struct RelayBackCalls {
  // device.CreateFence(0, D3D12_FENCE_FLAG_NONE) (the caller's reference).
  std::expected<ID3D12Fence*, WinError> (*create_fence)(ID3D12Device* device) = nullptr;
  // CreateEventW(None, false, false, None).
  std::expected<void*, WinError> (*create_event)() = nullptr;
  // The queue's (Host::queues') Signal(fence, value).
  std::expected<void, WinError> (*signal)(void* queue, ID3D12Fence* fence, u64 value) = nullptr;
  // fence.SetEventOnCompletion(value, event).
  std::expected<void, WinError> (*set_event_on_completion)(ID3D12Fence* fence, u64 value, void* event) = nullptr;
  // host::wait_card (host_memory.h's).
  u32 (*wait_card)(void* event, const char* what) = nullptr;
  // Mandatory fetches must prove completion before opening or merging a mapped range.
  [[nodiscard]] std::expected<void, WinError> check_fetch_wait(u32 status, ID3D12Fence* fence, u64 target) const;
  // The optional mip reader owns one auto-reset event. Arm it and wait for at most timeout_ms.
  std::expected<void, WinError> (*wait_readback)(ID3D12Fence* fence, u64 value, void* event, u32 timeout_ms) = nullptr;
  u64 (*completed)(ID3D12Fence* fence) = nullptr;
  // Host::read_back_buffer(pool, size) (the caller's reference; null: none).
  ID3D12Resource* (*read_back_buffer)(Host& host, hostmem::Pool pool, u64 size) = nullptr;
  // list.CopyTextureRegion(to: `buffer` at `footprint`, 0, 0, 0, from: subresource `sub` of `texture`, no box).
  void (*copy_texture_region)(ID3D12GraphicsCommandList* list, ID3D12Resource* buffer,
                              const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& footprint, ID3D12Resource* texture,
                              u32 sub) = nullptr;
  // buffer.Map(0, read 0..total) and Unmap(0, nothing written).
  std::expected<const u8*, WinError> (*map)(ID3D12Resource* buffer, u64 total) = nullptr;
  void (*unmap)(ID3D12Resource* buffer) = nullptr;
  // AddRef (the Rust's clone of a COM object).
  void (*add_ref)(void* object) = nullptr;
  // std::time::Instant: microseconds of a steady clock.
  u64 (*now_us)() = nullptr;
  // Shadow::opening, Shadow::card_merge_relay and shadow::relay_fetched.
  void (*opening)(shadow::Shadow& copy, std::span<const shadow::Range> pieces) = nullptr;
  usize (*card_merge_relay)(shadow::Shadow& copy, usize at, std::span<const u8> gpu, u64 fetched_after,
                            std::vector<u8>& title) = nullptr;
  void (*relay_fetched)(u64 number) = nullptr;
};
[[nodiscard]] const RelayBackCalls& relay_back_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_relay_back_calls(const RelayBackCalls& calls) noexcept;
[[nodiscard]] RelayBackCalls real_relay_back_calls() noexcept;

// Host::make_relay_fetch: the relay's own list (own_pair), fence and event; none if any cannot be made.
[[nodiscard]] std::optional<RelayFetchList> make_relay_fetch(Host& host);

// Host::read_now: subresources `parts` (subresource, footprint in the buffer) of `texture` (in a state a copy reads)
// copied into a read-back buffer of `total` bytes on the graphics queue behind everything sent to it so far, with a
// list, a fence and an event of read_now's own (one such read at a time), and waited for: the buffer's bytes. None:
// nothing to copy with, a failed call, or the previous read has no confirmed completion yet.
// An uncertain submission keeps its source, destination and allocator until its private fence catches up.
[[nodiscard]] std::optional<std::vector<u8>> read_now(
    Host& host, ID3D12Resource* texture, std::span<const std::pair<u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT>> parts,
    u64 total);

// Host::relay_card_back: with late, on the thread that lands flights, for the plans of the flights being landed: the
// pieces their compares flagged are fetched, once each, with `fetch` (made the first time), and what shaders wrote in
// them goes into title memory. With inflight_fetch they are first taken from the flights' slots
// (relay_card_inflight).
void relay_card_back(Host& host, std::span<const CardPlan* const> plans, std::optional<RelayFetchList>& fetch);

// Host::relay_card_inflight: with inflight_fetch, the pieces these plans' compares flagged taken from their slots and
// merged; false (nothing merged) if any plan cannot land so.
[[nodiscard]] bool relay_card_inflight(Host& host, std::span<const CardPlan* const> plans);

namespace detail {
// Tests: read_now's list, fence and event dropped (released through PlanCalls::release).
void reset_read_now_for_tests() noexcept;
}  // namespace detail

}  // namespace larp::gpu::host
