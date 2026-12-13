// The real SendCalls (gpu-host-15b1; host_sends.h): pieces', host copies' and the heap feed's sends, sparse's
// mappings, the D3D12 list and queue calls, retire and retire_release, cardzones' waits, the clock and fail.
// graphics_send and copies_behind_tiles (host-17's) do nothing until host-21 sets them.
#include <tuple>
#include <utility>

#include "larp/gpu/cardzones.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_sends.h"
#include "larp/gpu/perf_flags.h"
#include "larp/gpu/poolheap.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/sparse.h"

#include "larp/gpu/host.h"

#ifdef _WIN32
#include <d3d12.h>
#include <windows.h>

#include "larp/gpu/host_order.h"
#endif

namespace larp::gpu::host {

namespace {

std::expected<void, WinError> checked(HRESULT hr) {
  if (FAILED(hr)) return std::unexpected(error_from_hresult(static_cast<i32>(hr)));
  return {};
}

}  // namespace

SendCalls real_send_calls() noexcept {
  SendCalls c;
  c.pieces_take = [] { return pieces::take(); };
  c.pieces_sent = [](std::span<const pieces::CopyUp> copies) { pieces::sent(copies); };
  c.owned_sends_waiting = [] { return shadow::owned_sends_waiting(); };
  c.owned_sends = [](u64 number) { return shadow::owned_sends(number); };
  c.copy_readback = [](const SendRef& copy) { return copy->readback; };
  c.copy_uploaded = [](const SendRef& copy) { return copy->is_uploaded(); };
  c.copy_buffer = [](const SendRef& copy) { return static_cast<ID3D12Resource*>(copy->buffer.get()); };
  c.heap_queued = [] { return heapfeed::queued(); };
  c.heap_take = [](u64 number) { return heapfeed::take_for_send(number); };
  c.sparse_send = [] {
    sparse::send();
    if (poolheap::has_pending_tile_mappings()) {
      if (Host* h = host()) {
        tiles_send(*h, false, [](void* q) { poolheap::flush_tile_mappings(static_cast<ID3D12CommandQueue*>(q)); });
        geometry_tiles_sent(*h);
      }
    }
  };
  c.copies_behind_tiles = [](Host&) {};
  c.graphics_send = [](Host&, usize, const std::function<bool(const Touch&)>&) {};
  c.opt_copy_batch = [] { return perf_flags::opt_copy_batch(); };
  c.opt_early_copy_signal = &perf_flags::opt_early_copy_signal;
  c.retire_kept = [](SendKept object) { retire(std::move(object)); };
  c.retire_copy = [](SendRef copy) { retire(std::move(copy)); };
  c.retire_ref = [](pieces::HostRef object) { retire(std::move(object)); };
  c.retire_pieces = [](std::vector<pieces::CopyUp> copies) { retire(std::move(copies)); };
  c.release_ups = [](usize bytes, std::vector<SendKept> ups) { retire_release(bytes, std::move(ups)); };
  c.release_sent = [](usize bytes, std::vector<pieces::CopyUp> p, std::vector<SendKept> ups,
                      std::vector<SendRef> copies) {
    retire_release(bytes, std::tuple{std::move(p), std::move(ups), std::move(copies)});
  };
  c.uav_barrier = [](ID3D12GraphicsCommandList* list) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    list->ResourceBarrier(1, &barrier);
  };
  c.copy_region = [](ID3D12GraphicsCommandList* list, ID3D12Resource* to, u64 at, ID3D12Resource* from, u64 offset,
                     u64 len) { list->CopyBufferRegion(to, at, from, offset, len); };
  c.copy_barrier = [](ID3D12GraphicsCommandList7* list) {
    D3D12_GLOBAL_BARRIER global{};
    global.SyncBefore = D3D12_BARRIER_SYNC_COPY;
    global.SyncAfter = D3D12_BARRIER_SYNC_COPY;
    global.AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST;
    global.AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST;
    D3D12_BARRIER_GROUP group{};
    group.Type = D3D12_BARRIER_TYPE_GLOBAL;
    group.NumBarriers = 1;
    group.pGlobalBarriers = &global;
    list->Barrier(1, &group);
  };
  c.execute = [](void* queue, ID3D12CommandList* list) {
    ID3D12CommandList* const lists[] = {list};
    const auto guard = lock_if_graphics(queue);
    static_cast<ID3D12CommandQueue*>(queue)->ExecuteCommandLists(1, lists);
  };
  c.signal = [](void* queue, void* fence, u64 value) {
    auto* const q = static_cast<ID3D12CommandQueue*>(queue);
    auto* const f = static_cast<ID3D12Fence*>(fence);
    return checked_queue_call(queue, [&] { return q->Signal(f, value); }, checked);
  };
  c.wait = [](void* queue, void* fence, u64 value) {
    auto* const q = static_cast<ID3D12CommandQueue*>(queue);
    auto* const f = static_cast<ID3D12Fence*>(fence);
    return checked_queue_call(queue, [&] { return q->Wait(f, value); }, checked);
  };
  c.completed = [](void* fence) -> u64 { return static_cast<ID3D12Fence*>(fence)->GetCompletedValue(); };
  c.behind = [](usize queue, u8 what) { cardzones::behind(queue, what); };
  c.now = [] { return now_us(); };
  c.fail = [](std::string what) { fail(std::move(what)); };
  c.heap_take_most = [](u64 number, usize most) { return heapfeed::take_for_send(number, most); };
  c.started = [] { return started(); };
  c.release_at = [](u64 number, usize bytes, std::vector<SendKept> ups) {
    std::vector<ReleaseEntry> entries;
    entries.push_back({number, bytes, Retired(std::move(ups))});
    retirement().stamp_ready_retirements(number, {}, std::move(entries));
  };
  return c;
}

}  // namespace larp::gpu::host
