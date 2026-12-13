// Port of larp-gpu pipeline/samplers.rs: static samplers given to NVIDIA's
// Windows driver in one order in every run.
//
// The driver gives each distinct static sampler a place in a table of the
// device's when a root signature with it is made, first come first served,
// and a compiled pipeline holds its samplers' places. So does its cached blob
// (`blobs`), and the driver takes the blob in a later run whatever the places
// are then: the pipeline samples through other samplers, with no error. The
// pipeline workers' order differs from run to run, so a first start was right
// and the next ones showed blocky shadows and dark skin.
//
// Measured on an RTX 5080, driver 617.42: a compute pipeline loaded from its
// blob read 0.800 for 0.500 with one to thirty other samplers made before its
// own, and 0.500 with its samplers made first in a fixed order.
//
// So the title's samplers (kTitle) are made right after the device, in the
// table's order, and kept (`prime`). The places are part of a blob's name
// (`places`): blobs written before this are not read.
//
// So is a generation (detail::kGeneration, Neo's upstream/0102): blobs with static samplers written before it
// (larp 1.2.2 to 1.2.6-rc.1, whose names had none) are not read either, and their pipelines are compiled again,
// once, in the same order and places. Only larp's own blob names change: the serialized root signatures stay
// byte for byte the same, so the driver's own shader cache still serves what it holds, and pipelines without
// static samplers, AMD, Intel and Wine are as before.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>

#include "larp/core/log.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/root.h"

namespace larp::gpu::pipeline::samplers {
namespace {

// The samplers made, by place, and their root signatures: kept, so that the
// driver keeps the places.
struct Made {
  std::mutex mu;
  // Set only after a full prime, before publishing Made. A later lookup can
  // append words in title order even when the device assigned other places.
  std::span<const Words> pinned{};
  std::vector<Words> samplers;
  std::vector<ID3D12RootSignature*> roots;
};
// Set by `prime` where the order matters (NVIDIA, native Windows).
std::atomic<Made*> g_made{nullptr};

// A name `places` made on this thread since `take_run_own` holds this run's
// own number.
thread_local bool t_run_own = false;

// A number of this run's own (16 bytes, little-endian: the low and the high half).
std::array<u64, 2> run() {
  static const std::array<u64, 2> number = [] {
    const auto since = std::chrono::system_clock::now().time_since_epoch();
    const auto nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(since).count();
    // nanoseconds ^ (process id << 96)
    return std::array<u64, 2>{static_cast<u64>(nanos), u64{GetCurrentProcessId()} << 32};
  }();
  return number;
}

bool nvidia(ID3D12Device* device) {
  using CreateFactory = HRESULT(WINAPI*)(UINT, REFIID, void**);
  const HMODULE dxgi = LoadLibraryW(L"dxgi.dll");
  if (dxgi == nullptr) return false;
  const auto create = reinterpret_cast<CreateFactory>(
      reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory2")));
  if (create == nullptr) return false;
  IDXGIFactory4* factory = nullptr;
  if (FAILED(create(0, __uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory))) || factory == nullptr)
    return false;
  bool is = false;
  IDXGIAdapter1* adapter = nullptr;
  if (SUCCEEDED(factory->EnumAdapterByLuid(device->GetAdapterLuid(), __uuidof(IDXGIAdapter1),
                                           reinterpret_cast<void**>(&adapter))) &&
      adapter != nullptr) {
    DXGI_ADAPTER_DESC1 desc{};
    is = SUCCEEDED(adapter->GetDesc1(&desc)) && desc.VendorId == 0x10de;
    adapter->Release();
  }
  factory->Release();
  return is;
}

f32 from_bits(u32 bits) {
  f32 v;
  std::memcpy(&v, &bits, sizeof v);
  return v;
}
u32 to_bits(f32 v) {
  u32 bits;
  std::memcpy(&bits, &v, sizeof bits);
  return bits;
}

// A root signature with the one static sampler `w`.
Hresult root_with(ID3D12Device* device, const Words& w, ID3D12RootSignature** out) {
  D3D12_STATIC_SAMPLER_DESC sampler{};
  sampler.Filter = static_cast<D3D12_FILTER>(static_cast<i32>(w[0]));
  sampler.AddressU = static_cast<D3D12_TEXTURE_ADDRESS_MODE>(static_cast<i32>(w[1]));
  sampler.AddressV = static_cast<D3D12_TEXTURE_ADDRESS_MODE>(static_cast<i32>(w[2]));
  sampler.AddressW = static_cast<D3D12_TEXTURE_ADDRESS_MODE>(static_cast<i32>(w[3]));
  sampler.MipLODBias = from_bits(w[4]);
  sampler.MaxAnisotropy = w[5];
  sampler.ComparisonFunc = static_cast<D3D12_COMPARISON_FUNC>(static_cast<i32>(w[6]));
  sampler.BorderColor = static_cast<D3D12_STATIC_BORDER_COLOR>(static_cast<i32>(w[7]));
  sampler.MinLOD = from_bits(w[8]);
  sampler.MaxLOD = from_bits(w[9]);
  sampler.ShaderRegister = 0;
  sampler.RegisterSpace = 0;
  sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_ROOT_SIGNATURE_DESC desc{};
  desc.NumStaticSamplers = 1;
  desc.pStaticSamplers = &sampler;
  static_assert(sizeof(D3D12_ROOT_SIGNATURE_DESC) == sizeof(root::Desc));
  // The description points at `sampler`, which lives through the call; the
  // blob is read before it is released.
  void* blob_out = nullptr;
  void* error_out = nullptr;
  const Hresult serialized = root::serialize(reinterpret_cast<const root::Desc*>(&desc), 1, &blob_out, &error_out);
  ID3DBlob* const blob = static_cast<ID3DBlob*>(blob_out);
  if (error_out != nullptr) static_cast<ID3DBlob*>(error_out)->Release();
  if (serialized < 0 || blob == nullptr) {
    if (blob != nullptr) blob->Release();
    return serialized < 0 ? serialized : object::kPointer;
  }
  const Hresult made = device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                                   __uuidof(ID3D12RootSignature), reinterpret_cast<void**>(out));
  blob->Release();
  return made;
}

std::string hresult_text(Hresult hr) {
  char text[16];
  std::snprintf(text, sizeof text, "0x%08X", static_cast<u32>(hr));
  return text;
}

std::string words_text(const Words& w) {
  std::string out = "[";
  for (usize i = 0; i < w.size(); ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(w[i]);
  }
  return out + "]";
}

void append(std::vector<u8>& out, const void* p, usize n) {
  const u8* const bytes = static_cast<const u8*>(p);
  out.insert(out.end(), bytes, bytes + n);
}

}  // namespace

void prime(ID3D12Device* device) {
  if (thread::under_wine() || !nvidia(device)) return;
  detail::prime_ordered(device);
}

void detail::prime_ordered(ID3D12Device* device) {
  if (g_made.load(std::memory_order_acquire) != nullptr) return;
  auto* const made = new Made;
  made->roots.reserve(kTitle.size());
  bool whole = true;
  for (const Words& w : kTitle) {
    ID3D12RootSignature* root = nullptr;
    const Hresult hr = root_with(device, w, &root);
    if (hr < 0 || root == nullptr) {
      // The places after it would be off: `places` then names every blob for
      // this run alone.
      LARP_LOG(Warn, "gpu", "static samplers: one was refused, pipelines with any are not kept",
               log_arg("error", hresult_text(hr)), log_arg("sampler", words_text(w)));
      whole = false;
      break;
    }
    made->roots.push_back(root);
  }
  if (whole) {
    LARP_LOG(Info, "gpu", "static samplers: made first, in a fixed order (NVIDIA)",
             log_arg("samplers", made->roots.size()));
    made->samplers.assign(kTitle.begin(), kTitle.end());
    made->pinned = kTitle;
  }
  Made* none = nullptr;
  if (!g_made.compare_exchange_strong(none, made, std::memory_order_acq_rel)) {
    for (ID3D12RootSignature* const root : made->roots) root->Release();
    delete made;
  }
}

std::vector<u8> places(ID3D12Device* device, std::span<const shader::emit::StaticSampler> samplers) {
  Made* const made = g_made.load(std::memory_order_acquire);
  if (made == nullptr || samplers.empty()) return {};
  std::lock_guard lock(made->mu);
  std::vector<Words> asked;
  asked.reserve(samplers.size());
  for (const auto& s : samplers) asked.push_back(detail::words(s));
  return detail::places_in(
      made->samplers, asked,
      [] {
        t_run_own = true;
        return run();
      },
      [&](const Words& w) {
        ID3D12RootSignature* root = nullptr;
        const Hresult hr = root_with(device, w, &root);
        if (hr >= 0 && root != nullptr)
          made->roots.push_back(root);
        else
          LARP_LOG(Warn, "gpu", "static samplers: refused", log_arg("error", hresult_text(hr)));
      },
      made->pinned);
}

std::vector<u8> detail::places_in(std::vector<Words>& made, std::span<const Words> samplers,
                                  const std::function<RunNumber()>& run,
                                  const std::function<void(const Words&)>& unlisted,
                                  std::span<const Words> pinned) {
  std::vector<Place> places;
  places.reserve(samplers.size());
  for (const Words& w : samplers) {
    auto at = std::ranges::find(made, w);
    usize place = static_cast<usize>(at - made.begin());
    if (at == made.end()) {
      LARP_LOG(Warn, "gpu", "static samplers: one not in the list, its pipelines are compiled at every start",
               log_arg("sampler", words_text(w)));
      unlisted(w);
      made.push_back(w);
      place = made.size() - 1;
    }
    Place p{static_cast<u32>(place), std::nullopt};
    if (place >= pinned.size() || pinned[place] != w) p.run = run();
    places.push_back(p);
  }
  return encode(places);
}

std::vector<u8> detail::encode(std::span<const Place> places) {
  if (places.empty()) return {};
  static constexpr std::string_view kHead = "sampler places";
  std::vector<u8> name(kHead.begin(), kHead.end());
  append(name, &kGeneration, 4);
  for (const Place& p : places) {
    append(name, &p.place, 4);
    if (p.run) append(name, p.run->data(), 16);
  }
  return name;
}

bool take_run_own() noexcept { return std::exchange(t_run_own, false); }

std::string_view identity() {
  Made* const made = g_made.load(std::memory_order_acquire);
  if (made == nullptr) return "unordered";
  return made->pinned.empty() ? "this run's places" : "title places";
}

Words detail::words(const shader::emit::StaticSampler& s) noexcept {
  return {s.filter,        s.address[0], s.address[1], s.address[2],        to_bits(s.mip_lod_bias),
          s.max_anisotropy, s.comparison, s.border,     to_bits(s.min_lod), to_bits(s.max_lod)};
}

}  // namespace larp::gpu::pipeline::samplers
