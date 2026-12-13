// draw.rs's root views made at a bind and its host command signatures
// (gpu-draw-8a) with the layer's modules. See draw_roots.h.
#include "larp/gpu/draw_roots.h"

#include <format>
#include <memory>

#include "larp/core/log.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_table.h"

// After shadow_copy.h: d3d12.h's rpcndr.h defines `small`.
#include <d3d12.h>

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";
// An Ask (askwhy.rs): zero-sized outside diagnostics builds.
constexpr u32 kAsk = 0;

void* as_list(const HostList* list) noexcept { return const_cast<void*>(static_cast<const void*>(list)); }

ID3D12Resource* resource_of(const ShadowRef& s) noexcept { return static_cast<ID3D12Resource*>(s->buffer.get()); }

// The Rust's `once!`: said the first time only, per call site.
void warn_once(std::once_flag& flag, const std::string& text) {
  std::call_once(flag, [&] { log_text(Level::Warn, kModule, text); });
}

// The asks of root_uav and root_srv, of the layer's modules, for `list`.
struct RootsReal {
  using Copy = ShadowRef;
  using Host = descriptor::host::HostHeap;
  const HostList* list = nullptr;

  static ShadowRef find_in_list(u64 address) {
    return std::static_pointer_cast<shadow::Shadow>(
        std::const_pointer_cast<void>(descriptor::host::find_in_list(address, 1)));
  }
  static u32 host_flags(const ShadowRef& s) { return s->host_shape().second; }
  static void warn_unwritable() {
    static std::once_flag flag;
    warn_once(flag, "root UAV: of a buffer whose host copy shaders cannot write");
  }
  static void warn_no_heap() {
    static std::once_flag flag;
    warn_once(flag, "draw: dropped, a root UAV without a bound view heap");
  }
  static void warn_not_16(u64 address) {
    static std::once_flag flag;
    warn_once(flag, std::format("root SRV: not on 16 bytes, it reads zeros address={:#x}", address));
  }
  static const descriptor::Heap* heap(usize h) { return &descriptor::heap_of(reinterpret_cast<object::This>(h)); }
  static const Host* host(const descriptor::Heap* h) { return descriptor::host_heap(*h); }
  static usize heap_key(const descriptor::Heap* h) { return descriptor::heap_key(*h); }
  static std::optional<u32> dynamic(const Host& h, u32 n) { return h.dynamic(n); }
  static u64 left(const ShadowRef& s, u64 address) { return s->left(address); }
  static u64 gpu(const ShadowRef& s, u64 address) { return s->gpu(address); }
  static u64 buffer_gpu(const ShadowRef& s) { return resource_of(s)->GetGPUVirtualAddress(); }
  static void raw_uav_at(const Host& h, u32 index, const ShadowRef& s, u64 offset, u64 len) {
    h.raw_uav_at(index, resource_of(s), offset, len);
  }
  static void null_raw_uav_at(const Host& h, u32 index) { h.null_raw_uav_at(index); }
  void refresh(const ShadowRef& s, u64 address, u64 len) const {
    shadow::Shadow::refresh(s, as_list(list), address, len, kAsk);
  }
  void gpu_writes(const ShadowRef& s, u64 address, u64 len) const {
    shadow::Shadow::gpu_writes(s, as_list(list), address, len);
  }
  static u64 gpu_handle(const Host& h, u32 index) { return h.gpu_handle(index); }
  static bool in_null_page(u64 address) { return shadow::in_null_page(address); }
  void refresh_root_srv(const ShadowRef& s, u64 address, u64 size, u64 len) const {
    draw::refresh_root_srv(list, s, address, size, len);
  }
};

HostRef signature_ref(ID3D12CommandSignature* signature) {
  return HostRef(signature, [](void* p) {
    if (p != nullptr) static_cast<ID3D12CommandSignature*>(p)->Release();
  });
}

// The asks of host_signature: the host device (host::host()) and its
// CreateCommandSignature.
struct SignaturesReal {
  ID3D12Device* device = nullptr;

  bool host_present() {
    const auto f = descriptor::host::host_hooks().device;
    device = f != nullptr ? f() : nullptr;
    return device != nullptr;
  }
  SignatureMade<HostRef> create_signature(u32 kind, u32 stride) const {
    D3D12_INDIRECT_ARGUMENT_DESC argument{};
    argument.Type = static_cast<D3D12_INDIRECT_ARGUMENT_TYPE>(kind);
    D3D12_COMMAND_SIGNATURE_DESC desc{};
    desc.ByteStride = stride;
    desc.NumArgumentDescs = 1;
    desc.pArgumentDescs = &argument;
    desc.NodeMask = 0;
    ID3D12CommandSignature* signature = nullptr;
    // A description of one argument; no root arguments.
    const HRESULT hr = device->CreateCommandSignature(&desc, nullptr, __uuidof(ID3D12CommandSignature),
                                                      reinterpret_cast<void**>(&signature));
    SignatureMade<HostRef> out;
    if (FAILED(hr)) {
      out.error = host::error_text(host::error_from_thread(static_cast<i32>(hr)));
      return out;
    }
    if (signature != nullptr) out.sig = signature_ref(signature);
    return out;
  }
  static void warn_refused(const std::string& error, u32 kind, u32 stride) {
    static std::once_flag flag;
    warn_once(flag, std::format("host command signature: refused error={} kind={} stride={}", error, kind, stride));
  }
};

SignaturesMade<HostRef>& signatures_made() noexcept {
  static SignaturesMade<HostRef> made;
  return made;
}

}  // namespace

bool root_uav(State& state, const HostList* list, std::optional<u64> address, u32 param, bool compute, bool writes) {
  RootsReal a{list};
  return root_uav_by(a, state, address, param, compute, writes);
}

std::optional<u64> root_srv(State& state, const HostList* list, u64 address, u64 size, bool biased) {
  RootsReal a{list};
  return root_srv_by(a, state, address, size, biased);
}

HostRef host_signature(u32 kind, u32 stride) {
  thread_local SignatureList<HostRef> mine;
  SignaturesReal a;
  std::optional<HostRef> s = host_signature_by(a, kind, stride, mine, signatures_made());
  return s ? std::move(*s) : HostRef{};
}

}  // namespace larp::gpu::draw
