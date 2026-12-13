// The host's part of shadow's hook tables (gpu-host-6d): what shadow.rs asks of host.rs for the buffers of title
// memory's copies, filled from the Host (host_shared.cpp, host_card.cpp) and host_buffers.h's name. LookupHooks:
// shared_buffer (shadow.rs 4111, 4685, 4899), uav_buffer (315, 2208), uav_buffer_in_heap (2093), owned_title_buffer
// (2024-2043), card_mapped_buffer (415), name, gpu_address; CopyHooks: shape (1939), buffer_from (2157-2160). Each
// starts as the Rust's `host()?`: no host, no buffer. The buffers are held as HostRefs that give their reference back
// through DeviceCalls::release.
#include <format>
#include <optional>
#include <string>
#include <utility>

#include "larp/gpu/host.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/poolheap.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#ifdef _WIN32
#include <d3d12.h>
#endif

namespace larp::gpu::host {

namespace {

using shadow::HostRef;

// The caller's reference to a host object as a HostRef (null: none).
HostRef held(void* object) {
  if (object == nullptr) return nullptr;
  return HostRef(object, [](void* p) { device_calls().release(p); });
}

ID3D12Resource* resource_of(const HostRef& buffer) { return static_cast<ID3D12Resource*>(buffer.get()); }

shadow::Made made_of(const std::optional<MappedBuffer>& made) {
  if (!made) return {};
  return shadow::Made{held(made->buffer), made->data};
}

void name_buffer(const HostRef& buffer, const std::string& text) {
  name(buffer.get(), [&text] { return text; });
}

}  // namespace

void fill_buffer_hooks() {
  // Each set_*_hooks takes a whole table: the entries others filled are kept.
  shadow::LookupHooks lookup = shadow::lookup_hooks();
  lookup.shared_buffer = [](u64 size) -> shadow::Made {
    Host* h = host();
    if (h == nullptr) return {};
    return made_of(h->shared_buffer(hostmem::Pool::Copies, size));
  };
  lookup.uav_buffer = [](u64 size) -> HostRef {
    Host* h = host();
    if (h == nullptr) return nullptr;
    return held(h->uav_buffer(hostmem::Pool::Copies, size));
  };
  lookup.uav_buffer_in_heap = [](u64 size, u64 lead, HostRef* heap) -> HostRef {
    Host* h = host();
    if (h == nullptr) return nullptr;
    const std::optional<HeapBuffer> made = h->uav_buffer_in_heap(hostmem::Pool::FedHeap, size, lead);
    if (!made) return nullptr;
    HostRef buffer = held(made->buffer);
    HostRef its_heap = held(made->heap);
    if (heap != nullptr) *heap = std::move(its_heap);
    return buffer;
  };
  lookup.owned_title_buffer = [](u64 size, void* heap, u64 offset) -> HostRef {
    Host* h = host();
    if (h == nullptr) return nullptr;
    auto* d3d_heap = static_cast<ID3D12Heap*>(heap);
    if (d3d_heap != nullptr && poolheap::has_pending_tiled_buffer(d3d_heap, offset, size)) {
      return held(poolheap::create_pending_tiled_buffer(h->device, d3d_heap, size));
    }
    return held(h->owned_title_buffer(size, d3d_heap, offset));
  };
  lookup.card_mapped_buffer = [](u64 size) -> shadow::Made {
    Host* h = host();
    if (h == nullptr) return {};
    return made_of(h->card_mapped_buffer_as(hostmem::Pool::Copies, size, true));
  };
  lookup.host_present = [] { return host() != nullptr; };
  lookup.name = name_buffer;
  lookup.gpu_address = [](const HostRef& buffer) { return buffer_calls().gpu_address(resource_of(buffer)); };
  shadow::set_lookup_hooks(lookup);
  shadow::CopyHooks copy = shadow::copy_hooks();
  copy.shape = [](const HostRef& buffer) {
    D3D12_RESOURCE_DESC d{};
    buffer_calls().texture_desc(resource_of(buffer), &d);
    return std::pair<u64, u32>{d.Width, static_cast<u32>(d.Flags)};
  };
  copy.buffer_from = [](const HostRef& heap, u64 from, u64 bytes, u64) -> HostRef {
    Host* h = host();
    if (h == nullptr) return nullptr;
    HostRef buffer = held(h->uav_buffer_from(static_cast<ID3D12Heap*>(heap.get()), from, bytes));
    if (!buffer) return nullptr;
    name_buffer(buffer, std::format("the title's graphics heap fed in the card's memory from {:#x}, for typed views "
                                    "on an element",
                                    from));
    return buffer;
  };
  shadow::set_copy_hooks(copy);
}

}  // namespace larp::gpu::host
