#include "larp/gpu/descriptor_host.h"
#include "larp/shader/emit/dense.h"
#include "larp/shader/emit/emit.h"

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <format>
#include <limits>

#include "larp/core/log.h"
#include "larp/gpu/formats.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/perf_flags.h"
#include "larp/gpu/sampler.h"

namespace larp::gpu::descriptor::host {
namespace {

// D3D12_FEATURE_D3D12_OPTIONS19 and its data, which the MinGW headers lack.
constexpr D3D12_FEATURE kFeatureOptions19 = static_cast<D3D12_FEATURE>(48);
struct Options19 {
  BOOL mismatching_output_dimensions;
  UINT sample_counts_with_no_outputs;
  BOOL point_sampling_never_rounds_up;
  BOOL rasterizer_desc2;
  BOOL narrow_quadrilateral_lines;
  BOOL aniso_filter_with_point_mip;
  UINT max_sampler_heap_size;
  UINT max_sampler_heap_size_with_static_samplers;
  UINT max_view_heap_size;
  BOOL compute_only_custom_heap;
};
static_assert(sizeof(Options19) == 40 && offsetof(Options19, aniso_filter_with_point_mip) == 20);

// Cache only a query on the owning device. Hooks and standalone heaps can
// supply other devices, including before the process Host exists.
bool aniso_point_mip(ID3D12Device* dev) {
  const auto ask = [dev](bool report) {
    Options19 o{};
    const HRESULT hr = dev->CheckFeatureSupport(kFeatureOptions19, &o, sizeof o);
    const bool supported = SUCCEEDED(hr) && o.aniso_filter_with_point_mip != FALSE;
    if (report) {
      LARP_LOG(Info, "gpu", "host sampler anisotropic point mip support",
               log_arg("options19_hr", static_cast<i32>(hr)), log_arg("supported", supported));
    }
    return supported;
  };
  auto* const owner = ::larp::gpu::host::host_if_initialized();
  if (owner && owner->device == dev) return owner->answers.aniso_point_mip([&] { return ask(true); });
  return ask(false);
}

static_assert(sizeof(D3D12_SHADER_RESOURCE_VIEW_DESC) == 40 && sizeof(D3D12_UNORDERED_ACCESS_VIEW_DESC) == 40);
static_assert(sizeof(D3D12_SAMPLER_DESC) == sizeof(std::array<u32, 13>));
static_assert(sizeof(D3D12_SAMPLER_DESC) == sizeof(sampler::HostDesc));

constexpr u32 kBuffer = 1;

// The table in use. A replaced one is kept: a call under way may read it.
std::atomic<const HostHooks*> g_hooks{nullptr};
const HostHooks& hooks() noexcept {
  static const HostHooks none{};
  const HostHooks* const h = g_hooks.load(std::memory_order_acquire);
  return h != nullptr ? *h : none;
}

ID3D12Device* device() {
  const auto f = hooks().device;
  return f != nullptr ? f() : nullptr;
}

// Drops `object` once every submission running now has finished.
void retire(ID3D12Resource* object) {
  if (object == nullptr) return;
  if (const auto f = hooks().retire)
    f(object);
  else
    object->Release();
}

bool takes(const View& v) {
  const auto f = descriptor_hooks().texevents_takes;
  return f != nullptr && f(v);
}

This object_of(usize resource) noexcept { return reinterpret_cast<This>(resource); }

D3D12_CPU_DESCRIPTOR_HANDLE cpu_handle(usize at) noexcept { return D3D12_CPU_DESCRIPTOR_HANDLE{at}; }

u64 address_of(const std::array<u32, 16>& desc) noexcept { return u64{desc[10]} | u64{desc[11]} << 32; }

std::array<u32, 10> first_ten(const std::array<u32, 16>& desc) noexcept {
  std::array<u32, 10> words;
  std::copy_n(desc.begin(), 10, words.begin());
  return words;
}

// A view description from its words, with the format as the host has it.
D3D12_SHADER_RESOURCE_VIEW_DESC srv_desc(std::array<u32, 10> words) noexcept {
  words[0] = formats::pc_format(words[0]);
  D3D12_SHADER_RESOURCE_VIEW_DESC desc;
  std::memcpy(&desc, words.data(), sizeof desc);
  return desc;
}
D3D12_UNORDERED_ACCESS_VIEW_DESC uav_desc(std::array<u32, 10> words) noexcept {
  words[0] = formats::pc_format(words[0]);
  D3D12_UNORDERED_ACCESS_VIEW_DESC desc;
  std::memcpy(&desc, words.data(), sizeof desc);
  return desc;
}

u64 element_bytes(u32 format) noexcept {
  const auto e = formats::element(format);
  return e ? e->first : 0;
}

// Bytes per element of a buffer view.
u64 element_size(const D3D12_SHADER_RESOURCE_VIEW_DESC& desc) noexcept {
  const D3D12_BUFFER_SRV& buffer = desc.Buffer;
  if (buffer.StructureByteStride > 0) return buffer.StructureByteStride;
  if ((buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) != 0) return 4;
  return element_bytes(static_cast<u32>(desc.Format));
}

// A buffer view's structure stride, whether it is raw, and its format; none
// if `view` is not a buffer view.
struct Elements {
  u32 stride;
  bool raw;
  u32 format;
};
std::optional<Elements> view_elements(const View& v) {
  std::array<u32, 10> words;
  bool unordered;
  if (const auto* const s = std::get_if<Shader>(&v); s != nullptr && s->desc && (*s->desc)[1] == kBuffer) {
    words = *s->desc;
    unordered = false;
  } else if (const auto* const u = std::get_if<Unordered>(&v); u != nullptr && u->desc && (*u->desc)[1] == kBuffer) {
    words = *u->desc;
    unordered = true;
  } else if (const auto* const p = std::get_if<Placed>(&v); p != nullptr && p->resource[0] == kBuffer) {
    words = first_ten(p->desc);
    unordered = p->unordered;
  } else {
    return std::nullopt;
  }
  if (unordered) {
    const D3D12_UNORDERED_ACCESS_VIEW_DESC d = uav_desc(words);
    return Elements{d.Buffer.StructureByteStride, (d.Buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW) != 0,
                    static_cast<u32>(d.Format)};
  }
  const D3D12_SHADER_RESOURCE_VIEW_DESC d = srv_desc(words);
  return Elements{d.Buffer.StructureByteStride, (d.Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) != 0,
                  static_cast<u32>(d.Format)};
}

using perf_flags::opt_view_mirror;

// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
// device-removed reports: a shader indexing a heap past its end faults.
struct GpuRange {
  u64 start;
  u64 bytes;
  u64 step;
  bool sampler;
};
std::mutex g_ranges_mu;
std::vector<GpuRange> g_ranges;

std::mutex g_probe_mu;
bool g_probed = false;

// A plain point sampler at `at`.
void null_sampler(usize at) {
  ID3D12Device* const dev = device();
  if (dev == nullptr) return;
  D3D12_SAMPLER_DESC desc{};
  desc.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
  desc.AddressU = desc.AddressV = desc.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  desc.MaxAnisotropy = 1;
  desc.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
  // A slot of a sampler heap of ours.
  dev->CreateSampler(&desc, cpu_handle(at));
}

// null_buffer_view's description.
D3D12_SHADER_RESOURCE_VIEW_DESC null_buffer_view_desc() noexcept {
  D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
  desc.Format = DXGI_FORMAT_R32_TYPELESS;
  desc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
  desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  desc.Buffer.NumElements = 1;
  desc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
  return desc;
}

// A buffer view that reads zeros (raw, as translated shaders mostly read buffers).
void null_buffer_view(usize at) {
  ID3D12Device* const dev = device();
  if (dev == nullptr) return;
  const D3D12_SHADER_RESOURCE_VIEW_DESC desc = null_buffer_view_desc();
  // A slot of our heap; a null resource is allowed with a desc.
  dev->CreateShaderResourceView(nullptr, &desc, cpu_handle(at));
}

// null_like's description; none if `words` names no texture dimension. Its
// channels are normalized whatever the title's format: translated shaders
// read every texture through a float handle.
std::optional<D3D12_SHADER_RESOURCE_VIEW_DESC> null_like_desc(const std::array<u32, 10>& words) noexcept {
  if (words[1] < 2 || words[1] > 10) return std::nullopt;
  // One mip, one slice or cube, plane 0: fields a null view still checks.
  std::array<u32, 10> w{};
  w[1] = words[1];
  switch (words[1]) {
    case 6: break;
    case 7: w[5] = 1; break;
    case 3:
    case 5:
    case 10:
      w[5] = 1;
      w[7] = 1;
      break;
    default: w[5] = 1; break;
  }
  D3D12_SHADER_RESOURCE_VIEW_DESC desc = srv_desc(w);
  desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  return desc;
}

// A texture view that reads zeros with the dimension (and mip and array
// counts) of the title's description `words`; 2D if it names none.
void null_like(const std::array<u32, 10>& words, usize at) {
  const auto desc = null_like_desc(words);
  if (!desc) return null_view(at);
  ID3D12Device* const dev = device();
  if (dev == nullptr) return;
  // A slot of our heap; a null resource is allowed with a desc.
  dev->CreateShaderResourceView(nullptr, &*desc, cpu_handle(at));
}

// The format of the null typed unordered view (of a buffer or a texture)
// standing for a view in the title's `format`: of float channels where that
// format's are float or normalized, R32_UINT for every other and for none. A
// shader's handle names its channels' class and the view under it must be of
// that class, a null one too: GPU-based validation reports an R32_UINT null
// under a float handle ("UAV resource format channel class differs ...
// Component Type Expected: FLOAT/UNORM/SNORM, Component Type In Descriptor:
// UINT"). Translated shaders read and write float and normalized views
// through float handles; their integer handles (atomics, halves) are
// unsigned, so a signed view's null stays unsigned. Never the title's own
// format: the host refuses a null view in most of them (typeless, depth,
// sRGB, formats it cannot store) and removes the device.
DXGI_FORMAT null_uav_format(std::optional<u32> format) noexcept {
  return format && channels(*format) == Channels::Float ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R32_UINT;
}

// Whether the null unordered buffer view standing for `view` is raw: it is
// unless `view` is typed (a format, no stride, not raw). Raw and structured
// views are made raw on the host (buffer_uav) and translated shaders read
// untyped buffers through raw handles. A view with no description is taken
// as raw, as most buffer reads are.
bool null_uav_buffer_raw(const View& v) {
  const auto e = view_elements(v);
  return !(e && e->stride == 0 && !e->raw && e->format != 0);
}

// The null unordered buffer view standing for `view`, of the kind its own
// view would be (null_uav_buffer_raw): GPU-based validation reports a typed
// null under a raw handle ("UAV Dimension Expected: RawBuffer, UAV Dimension
// In Descriptor: TypedBuffer"). A typed one has the channel class of the
// view's format (null_uav_format).
D3D12_UNORDERED_ACCESS_VIEW_DESC null_uav_buffer_desc(u8 kind) {
  D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
  desc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
  if (kind == kNullKindBufUavRaw) {
    desc.Format = DXGI_FORMAT_R32_TYPELESS;
    desc.Buffer.NumElements = 1;
    desc.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
  } else {
    desc.Format = kind == kNullKindBufUavFloat ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R32_UINT;
  }
  return desc;
}

D3D12_UNORDERED_ACCESS_VIEW_DESC null_uav_buffer_desc(const View& v) {
  return null_uav_buffer_desc(null_kind_buf_uav(v));
}

// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
// texture is a mismatch GPU-based validation reports. Its channels are of
// the class of the title's view `format` (null_uav_format), unsigned if it
// names none.
D3D12_UNORDERED_ACCESS_VIEW_DESC null_uav_desc(std::optional<u32> dimension, std::optional<u32> format) noexcept {
  D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
  desc.Format = null_uav_format(format);
  desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
  if (!dimension) return desc;
  switch (static_cast<D3D12_UAV_DIMENSION>(*dimension)) {
    case D3D12_UAV_DIMENSION_TEXTURE1D: desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D; break;
    case D3D12_UAV_DIMENSION_TEXTURE1DARRAY:
      desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
      desc.Texture1DArray = {};
      desc.Texture1DArray.ArraySize = 1;
      break;
    case D3D12_UAV_DIMENSION_TEXTURE2DARRAY:
      desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
      desc.Texture2DArray = {};
      desc.Texture2DArray.ArraySize = 1;
      break;
    case D3D12_UAV_DIMENSION_TEXTURE3D:
      desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
      desc.Texture3D = {};
      desc.Texture3D.WSize = ~u32{0};
      break;
    default: break;
  }
  return desc;
}

// Keep a byte per dynamic slot. The high nibble of a texture tag selects
// its null descriptor, the low nibble preserves the actual view dimension.
constexpr u8 kSrvTexture = 0x10, kUavUint = 0x20, kUavFloat = 0x30;
constexpr u8 srv_kind(u32 dim) noexcept {
  return dim >= 2 && dim <= 10 ? static_cast<u8>(kSrvTexture | dim) : kNullKindOther;
}
static_assert(srv_kind(1) == kNullKindOther && srv_kind(11) == kNullKindOther);
static_assert((srv_kind(D3D12_SRV_DIMENSION_TEXTURECUBEARRAY) & 15) == D3D12_SRV_DIMENSION_TEXTURECUBEARRAY);

u8 uav_kind(const D3D12_UNORDERED_ACCESS_VIEW_DESC& d) {
  const u32 dim = d.ViewDimension;
  if (dim == D3D12_UAV_DIMENSION_BUFFER && (d.Buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW) != 0)
    return kNullKindBufUavRaw;
  const auto channel = channels(d.Format);
  if (!channel) return kNullKindOther;
  const bool floating = *channel == Channels::Float;
  if (dim == D3D12_UAV_DIMENSION_BUFFER) return floating ? kNullKindBufUavFloat : kNullKindBufUav;
  if ((dim < 2 || dim > 5) && dim != D3D12_UAV_DIMENSION_TEXTURE3D) return kNullKindOther;
  return static_cast<u8>((floating ? kUavFloat : kUavUint) | dim);
}

std::optional<D3D12_UNORDERED_ACCESS_VIEW_DESC> released_uav(u8 kind) {
  const u8 type = static_cast<u8>(kind & 0xF0);
  if (type == kUavFloat || type == kUavUint)
    return null_uav_desc(kind & 15, type == kUavFloat ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R32_UINT);
  if (kind == kNullKindBufUavRaw || kind == kNullKindBufUav || kind == kNullKindBufUavFloat)
    return null_uav_buffer_desc(kind);
  return std::nullopt;
}

void clear_dynamic(u8 kind, usize at) {
  if ((kind & 0xF0) == kSrvTexture) return null_like({0, u32{kind} & 15}, at);
  if (kind == kNullKindBufSrv) return null_buffer_view(at);
  ID3D12Device* const dev = device();
  if (dev == nullptr) return;
  if (kind == kNullKindCbv) {
    const D3D12_CONSTANT_BUFFER_VIEW_DESC desc{};
    dev->CreateConstantBufferView(&desc, cpu_handle(at));
    return;
  }
  if (const auto desc = released_uav(kind))
    dev->CreateUnorderedAccessView(nullptr, nullptr, &*desc, cpu_handle(at));
}

// null_view's description.
D3D12_SHADER_RESOURCE_VIEW_DESC null_view_desc() noexcept {
  D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
  desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  desc.Texture2D.MipLevels = 1;
  return desc;
}

// Both the start and exclusive end of a watched range must be representable. An overflowing
// FirstElement must not alias unrelated memory at the bottom of the address space.
std::optional<std::pair<u64, u64>> view_bytes(u64 base, u64 first, u32 count, u64 element) noexcept {
  // The common case has two 32-bit factors in each product and needs no division.
  if (element && (first > ~u32{0} || element > ~u32{0})) {
    const u64 room = (~u64{0} - base) / element;
    if (first > room || count > room - first) return std::nullopt;
  }
  const u64 at = base + first * element;
  const u64 bytes = u64{count} * element;
  if (at < base || bytes > ~u64{0} - at) return std::nullopt;
  return std::pair<u64, u64>{at, bytes};
}

// buffer_range of an unordered access view of memory at `base`.
std::optional<std::pair<u64, u64>> unordered_range(u64 base, const std::array<u32, 10>& words) {
  const D3D12_UNORDERED_ACCESS_VIEW_DESC desc = uav_desc(words);
  const D3D12_BUFFER_UAV& buffer = desc.Buffer;
  u64 element;
  if (buffer.StructureByteStride > 0) {
    element = buffer.StructureByteStride;
  } else if ((buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW) != 0) {
    element = 4;
  } else {
    const auto e = formats::element(static_cast<u32>(desc.Format));
    if (!e) return std::nullopt;
    element = e->first;
  }
  return view_bytes(base, buffer.FirstElement, buffer.NumElements, element);
}

Shadow shadow_found(u64 address, u64 len) {
  const auto f = hooks().shadow_found;
  return f != nullptr ? f(address, len) : nullptr;
}
Shadow shadow_find(u64 address, u64 len) {
  const auto f = hooks().shadow_find;
  return f != nullptr ? f(address, len) : nullptr;
}
// The copy a buffer view is made on: through the list's memo where that is on.
Shadow shadow_for_view(u64 address, u64 len) {
  return copy_memo() ? find_in_list(address, len) : shadow_found(address, len);
}
u64 shadow_offset(const Shadow& shadow, u64 address) {
  const auto f = hooks().shadow_offset;
  return f != nullptr ? f(shadow.get(), address) : 0;
}
ID3D12Resource* shadow_buffer(const Shadow& shadow) {
  const auto f = hooks().shadow_buffer;
  return f != nullptr ? f(shadow.get()) : nullptr;
}
// The copy's host buffer: its bytes and its resource flags.
std::pair<u64, u32> shadow_host_shape(const Shadow& shadow) {
  u64 width = 0;
  u32 flags = 0;
  if (const auto f = hooks().shadow_host_shape) f(shadow.get(), &width, &flags);
  return {width, flags};
}

bool typeless(u32 f) noexcept { return formats::family(f) == f && formats::family(f + 1) == f; }

// Typed buffer checks adapted from jfm1894's #320 (upstream #4179). Never share answers across devices.
u32 format_support(ID3D12Device* dev, u32 format) {
  if (dev == nullptr) return 0;
  const auto ask = [dev, format]() -> std::optional<u32> {
    D3D12_FEATURE_DATA_FORMAT_SUPPORT asked{};
    asked.Format = static_cast<DXGI_FORMAT>(format);
    if (FAILED(dev->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &asked, sizeof asked))) return std::nullopt;
    return static_cast<u32>(asked.Support1);
  };
  auto* const owner = ::larp::gpu::host::host_if_initialized();
  if (owner != nullptr && owner->device == dev) return owner->answers.format_support(format, ask);
  return ask().value_or(0);
}

// Texture UAVs always require the typed UAV bit, including on Wine.
bool typed_store(u32 format) {
  return (format_support(device(), format) & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW) != 0;
}

// Whether an unordered view in `format` can be made (any other view can): a
// host without typed stores to that format removes the device for one
// (NVIDIA and B5G5R5A1_UNORM: DXGI_ERROR_INVALID_CALL). Such a view is null
// instead: its writes are dropped.
bool stores(u32 format, bool unordered) {
  if (!unordered || typed_store(format)) return true;
  LARP_LOG_ONCE(Warn, "gpu", "unordered texture view: in a format the host cannot store, its writes are dropped",
                log_arg("format", format));
  return false;
}

// Whether the host can make a shader (or unordered access) view of `texture`
// in `format` (null: the texture's own). The console allows any view; the
// host refuses (and removes the device for) views without the resource's
// permission, of typed depth, and in another format than a typed resource's.
// A view in a format the texture was made castable to (`casts`) keeps it. A
// view of a typed texture in another format of its family takes the
// texture's format.
// shortcut: such a view (sRGB of UNORM, say) reads without its conversion;
// cast with castable formats if colors come out wrong.
bool fits(ID3D12Resource* texture, DXGI_FORMAT* format, bool unordered, std::span<const u32> casts) {
  const D3D12_RESOURCE_DESC d = texture->GetDesc();
  const bool allowed = unordered ? (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0
                                 : (d.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0;
  const u32 own = static_cast<u32>(d.Format);
  const bool depth = std::ranges::any_of(formats::kDepthFormats, [&](const auto& p) { return p.first == own; });
  if (!allowed || depth) {
    if (unordered) resource::g_depth_unordered[3].fetch_add(1, std::memory_order_relaxed);
    LARP_LOG_ONCE(Warn, "gpu", "texture view: the host does not allow it for its texture, not made",
                  log_arg("unordered", unordered), log_arg("format", own),
                  log_arg("flags", static_cast<u32>(d.Flags)));
    return false;
  }
  // Every family has more than one format, its typeless one first.
  const bool own_typeless = typeless(own);
  if (format != nullptr && unordered)
    for (const auto& [srgb, linear] : formats::kSrgb)
      if (srgb == static_cast<u32>(*format)) {
        *format = static_cast<DXGI_FORMAT>(linear);
        break;
      }
  const u32 view = format != nullptr ? static_cast<u32>(*format) : 0;
  if (view == 0) return !own_typeless && stores(own, unordered);
  if (view != own && std::ranges::find(casts, view) != casts.end()) return stores(view, unordered);
  // A view of a target whose format the host refuses, in the title's format:
  // in the stand-in the host copy has.
  if (view != own && formats::target_format(view) == own) {
    *format = d.Format;
    return stores(own, unordered);
  }
  if (formats::family(view) != formats::family(own)) {
    if (const auto f = hooks().formatviews_add) f(FormatCount::OtherFamily, 1);
    LARP_LOG_ONCE(Warn, "gpu", "texture view: its format is of another family than its texture's, not made",
                  log_arg("view", view), log_arg("own", own));
    return false;
  }
  if (!own_typeless) {
    *format = d.Format;
    return stores(own, unordered);
  }
  return stores(view, unordered);
}

// The title's unordered access view of a depth texture, as a view of the
// texture's colour twin `twin`: the same mip and slices, in the colour
// format of the twin's family for a depth or typeless format (R16_UNORM for
// 16-bit depth, R32_FLOAT for 32-bit; the bits are the same). Without a
// description: mip 0 of every slice. The twin of a stencil plane (R8) stands
// for the views of that plane only, which become R8_UINT views of its one
// plane; none for a view of the depth plane, which the twin does not stand
// for. The depth plane has a twin of its own, viewed as a depth texture's
// without stencil: a view in the format of the depth plane of a
// depth-stencil format (21, 46) takes the twin's colour format too.
std::optional<D3D12_UNORDERED_ACCESS_VIEW_DESC> twin_uav(ID3D12Resource* twin,
                                                         const D3D12_UNORDERED_ACCESS_VIEW_DESC* title) {
  const D3D12_RESOURCE_DESC d = twin->GetDesc();
  D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
  if (title != nullptr) {
    desc = *title;
  } else {
    desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    if (d.DepthOrArraySize > 1) {
      desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
      desc.Texture2DArray = {};
      desc.Texture2DArray.ArraySize = d.DepthOrArraySize;
    }
  }
  const u32 view = static_cast<u32>(desc.Format);
  // A stencil plane's twin (R8 typeless, 60): the title's view is of the
  // stencil plane if it names plane 1 or a stencil view format (22, 47).
  if (static_cast<u32>(d.Format) == 60) {
    u32 plane = 0;
    if (desc.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D)
      plane = std::exchange(desc.Texture2D.PlaneSlice, 0u);
    else if (desc.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY)
      plane = std::exchange(desc.Texture2DArray.PlaneSlice, 0u);
    if (plane != 1 && view != 22 && view != 47) return std::nullopt;
    desc.Format = static_cast<DXGI_FORMAT>(62);
    return desc;
  }
  // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40), and
  // those of a depth-stencil format's depth plane (19 to 21, 44 to 46), for
  // the twin of such a plane.
  const bool plane_format = (view >= 19 && view <= 21) || (view >= 44 && view <= 46);
  const u32 own = static_cast<u32>(d.Format);
  if (own == 53 && (view == 0 || view == 53 || view == 55 || plane_format))
    desc.Format = static_cast<DXGI_FORMAT>(56);
  else if (own == 39 && (view == 0 || view == 39 || view == 40 || plane_format))
    desc.Format = static_cast<DXGI_FORMAT>(41);
  return desc;
}

// buffer_srv on `shadow`, the copy of the title buffer [address, address +
// len): the buffer of the host's on the element grid it was made on instead
// of the copy's own (a typed view off the copy's elements,
// Shadow::on_element), and the bytes its raw view begins early by.
std::optional<MadeView> buffer_srv_on(const Shadow& shadow, u64 address, D3D12_SHADER_RESOURCE_VIEW_DESC desc,
                                      usize at) {
  const HostHooks& h = hooks();
  const u64 offset = shadow_offset(shadow, address);
  // A structured view, or the title's raw view, as a raw view from the 16
  // bytes at or below its bytes (see raw_window).
  const D3D12_BUFFER_SRV structured = desc.Buffer;
  const bool title_raw =
      desc.Format == DXGI_FORMAT_R32_TYPELESS && (structured.Flags & D3D12_BUFFER_SRV_FLAG_RAW) != 0;
  const u32 untyped = title_raw ? 4 : desc.Format == DXGI_FORMAT_UNKNOWN ? structured.StructureByteStride : 0;
  const auto window = raw_window(offset, structured.FirstElement, structured.NumElements, untyped);
  if (window) {
    desc.Format = DXGI_FORMAT_R32_TYPELESS;
    desc.Buffer = D3D12_BUFFER_SRV{window->first, window->dwords, 0, D3D12_BUFFER_SRV_FLAG_RAW};
  }
  const u32 shift = window ? window->shift : 0;
  // A typed view of a typeless format: in its float format, if it has one
  // for shaders (typeless_as_float).
  const bool typed =
      !window && desc.Buffer.StructureByteStride == 0 && (desc.Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) == 0;
  if (typed)
    if (const auto as_float = typeless_as_float(static_cast<u32>(desc.Format)))
      desc.Format = static_cast<DXGI_FORMAT>(*as_float);
  const u64 element = element_size(desc);
  D3D12_BUFFER_SRV& buffer = desc.Buffer;
  // The host buffer the view is made on: the copy, or for a typed view not
  // on an element of it, a buffer of the same bytes on the element's grid
  // where the copy has one (Shadow::on_element: title memory in place, the
  // fed heap), with its bytes.
  Kept on_grid;
  u64 grid_bytes = 0;
  if (!window) {
    u64 start = offset;
    if (element == 0 || offset % element != 0) {
      ID3D12Resource* grid = nullptr;
      u64 grid_at = 0;
      const bool has = element > 0 && h.shadow_on_element != nullptr &&
                       h.shadow_on_element(shadow.get(), address, element, &grid, &grid_at, &grid_bytes);
      if (!has) {
        LARP_LOG_ONCE(Warn, "gpu", "buffer view: not on an element of its host copy, left null",
                      log_arg("offset", offset), log_arg("element", element));
        return std::nullopt;
      }
      start = grid_at;
      on_grid = Kept::adopt(grid);
    }
    const u64 bias = start / element;
    if (buffer.FirstElement > ~u64{0} - bias) return std::nullopt;
    buffer.FirstElement += bias;
  }
  const u64 width = on_grid ? grid_bytes : shadow_host_shape(shadow).first;
  const u64 unit = window ? 4 : element;
  buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
  const u64 first = buffer.FirstElement;
  const u32 count = buffer.NumElements, stride = buffer.StructureByteStride;
  const bool raw = (buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) != 0;
  if (count == 0) {
    // The title's view has no elements: it reads zeros and drops writes, as
    // the host's null view does. Not a refusal.
    LARP_LOG_ONCE(Debug, "gpu", "buffer view: the title's view has no elements, left null",
                  log_arg("format", static_cast<u32>(desc.Format)), log_arg("first", first), log_arg("raw", raw),
                  log_arg("width", width));
    return std::nullopt;
  }
  ID3D12Device* const dev = device();
  if (dev == nullptr) return std::nullopt;
  const u32 host_format = static_cast<u32>(desc.Format);
  if (!buffer_view_ok(host_format, first, count, stride, raw, width) ||
      (!raw && stride == 0 && !buffer_support_ok(format_support(dev, host_format), false, false))) {
    g_refused_views.fetch_add(1, std::memory_order_relaxed);
    LARP_LOG_ONCE(Warn, "gpu", "buffer view: the host would refuse it, left null",
                  log_arg("format", static_cast<u32>(desc.Format)), log_arg("first", first), log_arg("count", count),
                  log_arg("stride", stride), log_arg("raw", raw), log_arg("width", width));
    return std::nullopt;
  }
  // The console has no component mapping; one the host does not know is the default's.
  if (desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING)
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  // The bytes of an element, as buffer_view_ok took them.
  const u64 bytes = raw ? 4 : stride > 0 ? u64{stride} : element_bytes(static_cast<u32>(desc.Format));
  ID3D12Resource* const on = on_grid ? on_grid.get() : shadow_buffer(shadow);
  if (h.byteviews_srv != nullptr) {
    if (!h.byteviews_srv(dev, on, &desc, bytes, at)) return std::nullopt;
  } else {
    dev->CreateShaderResourceView(on, &desc, cpu_handle(at));
  }
  return MadeView{std::move(on_grid), shift, kNullKindBufSrv};
}

// Capture the copy used by this descriptor with the original title byte
// range, before raw alignment or element bias changes the host fields.
// As in buffer_copy_watched, leave out-of-extent lookups to the draw.
void capture_buffer(BufferCopy& owner, Shadow&& shadow, u64 base, u64 len, u64 first, u32 count, u64 element) {
  const auto read = view_bytes(base, first, count, element);
  if (!read || read->second == 0 || read->first < base || read->first - base >= std::max<u64>(len, 1)) return;
  owner = BufferCopy{std::move(shadow), read->first, read->second, {base, len}};
}

std::optional<MadeView> buffer_srv(u64 address, u64 len, const D3D12_SHADER_RESOURCE_VIEW_DESC& desc, usize at,
                                   BufferCopy* owner) {
  Shadow shadow = shadow_for_view(address, len);
  if (shadow == nullptr) return std::nullopt;
  auto made = buffer_srv_on(shadow, address, desc, at);
  if (!made) return std::nullopt;
  if (!made->kept) made->kept = Kept(shadow_buffer(shadow));
  if (owner)
    capture_buffer(*owner, std::move(shadow), address, len, desc.Buffer.FirstElement, desc.Buffer.NumElements,
                   element_size(desc));
  return made;
}

// An unordered access view of title buffer memory at `address` (`len` bytes)
// on its host copy, as buffer_srv; none if the copy cannot be written by
// shaders (upload memory).
// shortcut: what shaders write stays in the host copy; title memory (and so
// the CPU, and copies run on the CPU) does not see it.
std::optional<MadeView> buffer_uav(u64 address, u64 len, const D3D12_UNORDERED_ACCESS_VIEW_DESC& title, usize at,
                                   BufferCopy* owner) {
  D3D12_UNORDERED_ACCESS_VIEW_DESC desc = title;
  Shadow shadow = shadow_for_view(address, len);
  if (shadow == nullptr) return std::nullopt;
  const auto [width, flags] = shadow_host_shape(shadow);
  if ((flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) == 0) {
    LARP_LOG_ONCE(Warn, "gpu", "unordered buffer view: shaders cannot write its host copy, left null");
    return std::nullopt;
  }
  const DXGI_FORMAT format = desc.Format;
  D3D12_BUFFER_UAV& buffer = desc.Buffer;
  const bool title_raw = format == DXGI_FORMAT_R32_TYPELESS && (buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW) != 0;
  const u64 element = buffer.StructureByteStride > 0                   ? u64{buffer.StructureByteStride}
                      : (buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW) != 0 ? 4
                                                                       : element_bytes(static_cast<u32>(desc.Format));
  const u64 offset = shadow_offset(shadow, address);
  // A structured view, or the title's raw view, as a raw view from the 16
  // bytes at or below its bytes (see raw_window).
  const u32 untyped = title_raw ? 4 : format == DXGI_FORMAT_UNKNOWN ? buffer.StructureByteStride : 0;
  const auto window = raw_window(offset, buffer.FirstElement, buffer.NumElements, untyped);
  const u32 shift = window ? window->shift : 0;
  if (window) {
    buffer.FirstElement = window->first;
    buffer.NumElements = window->dwords;
    buffer.StructureByteStride = 0;
    buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
  } else {
    if (element == 0 || offset % element != 0) {
      LARP_LOG_ONCE(Warn, "gpu", "unordered buffer view: not on an element of its host copy, left null",
                    log_arg("offset", offset), log_arg("element", element));
      return std::nullopt;
    }
    const u64 bias = offset / element;
    if (buffer.FirstElement > ~u64{0} - bias) return std::nullopt;
    buffer.FirstElement += bias;
  }
  buffer.CounterOffsetInBytes = 0;
  const u64 unit = window ? 4 : element;
  buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
  const u64 first = buffer.FirstElement;
  const u32 count = buffer.NumElements, stride = buffer.StructureByteStride;
  const bool raw = (buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW) != 0;
  // (Left out at first: every structured unordered access view was then
  // refused by buffer_view_ok and left null.)
  if (window) desc.Format = DXGI_FORMAT_R32_TYPELESS;
  if (count == 0) {
    // The title's view has no elements: it reads zeros and drops writes, as
    // the host's null view does. Not a refusal.
    LARP_LOG_ONCE(Debug, "gpu", "unordered buffer view: the title's view has no elements, left null",
                  log_arg("format", static_cast<u32>(desc.Format)), log_arg("first", first), log_arg("raw", raw),
                  log_arg("width", width));
    return std::nullopt;
  }
  ID3D12Device* const dev = device();
  if (dev == nullptr) return std::nullopt;
  const u32 host_format = static_cast<u32>(desc.Format);
  if (!buffer_view_ok(host_format, first, count, stride, raw, width) ||
      (!raw && stride == 0 &&
       !buffer_support_ok(format_support(dev, host_format), true, ::larp::gpu::host::on_wine()))) {
    g_refused_views.fetch_add(1, std::memory_order_relaxed);
    LARP_LOG_ONCE(Warn, "gpu", "unordered buffer view: the host would refuse it, left null",
                  log_arg("format", static_cast<u32>(desc.Format)), log_arg("first", first), log_arg("count", count),
                  log_arg("stride", stride), log_arg("raw", raw), log_arg("width", width));
    return std::nullopt;
  }
  ID3D12Resource* const on = shadow_buffer(shadow);
  // A live buffer and a slot of our heap.
  dev->CreateUnorderedAccessView(on, nullptr, &desc, cpu_handle(at));
  if (owner)
    capture_buffer(*owner, std::move(shadow), address, len, title.Buffer.FirstElement, title.Buffer.NumElements, element);
  return MadeView{Kept(on), shift, uav_kind(desc)};
}

// make_event of what the registry had for the view when it was read: the
// host view of a placed texture of texevents, of its entry's texture, with
// the view's levels moved to those it holds. None (a null view): no entry of
// the view's description at its address, or a view the host refuses.
std::optional<std::pair<Kept, std::shared_ptr<void>>> make_event_found(usize at, const EventFound& found) {
  ID3D12Device* const dev = device();
  if (dev == nullptr || !found.found) return std::nullopt;
  // (Made here if neither the texture thread nor a drain needed it yet;
  // none: the host had no memory for it.)
  ID3D12Resource* const texture = found.texture;
  if (texture == nullptr) return std::nullopt;
  D3D12_SHADER_RESOURCE_VIEW_DESC desc = srv_desc(found.words);
  if (!fits(texture, &desc.Format, false, {}) || !in_texture(texture, view_words(desc), 4, false))
    return std::nullopt;
  // A live texture and a slot of our heap.
  dev->CreateShaderResourceView(texture, &desc, cpu_handle(at));
  return std::pair<Kept, std::shared_ptr<void>>(Kept(texture), found.hosted);
}

// placed_texture; `making`: for the making of a slot, counted.
std::optional<View> placed_texture_with(const View& v, bool making) {
  const auto* const p = std::get_if<Placed>(&v);
  if (p == nullptr || p->unordered) return std::nullopt;
  // The registry's views lie where no texture the host writes does
  // (texevents::takes): none of them is a cast view.
  if (p->resource[0] == kBuffer || takes(v)) return std::nullopt;
  const u64 address = address_of(p->desc);
  const std::array<u32, 10> words = first_ten(p->desc);
  // The view's format, or the description's if it names none.
  const u32 format = p->desc[0] != 0 ? p->desc[0] : p->resource[8];
  const auto add = hooks().formatviews_add;
  if (auto cast = resource::cast_at(address, p->resource, format)) {
    if (cast->has_value()) {
      if (making) {
        if (add != nullptr) add(FormatCount::Views, 1);
        (*cast)->copy->note_cast_view();
      }
      return View(Shader{reinterpret_cast<usize>((*cast)->written), words});
    }
    if (making && add != nullptr)
      add(cast->error() == resource::Left::Shape ? FormatCount::LeftShape : FormatCount::LeftNotCastable, 1);
  }
  const This texture = resource::texture_at(address, p->resource);
  if (texture == nullptr) return std::nullopt;
  return View(Shader{reinterpret_cast<usize>(texture), words});
}

std::string hresult_text(HRESULT hr) {
  wchar_t wide[256];
  const DWORD n = FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr,
                                 static_cast<DWORD>(hr), 0, wide, 256, nullptr);
  std::string message;
  for (DWORD i = 0; i < n; ++i) message.push_back(wide[i] < 0x80 ? static_cast<char>(wide[i]) : '?');
  while (!message.empty() && (message.back() == '\r' || message.back() == '\n' || message.back() == ' '))
    message.pop_back();
  const std::string code = std::format("0x{:08X}", static_cast<u32>(hr));
  return message.empty() ? code : std::format("{} ({})", message, code);
}

}  // namespace

// ---- Hooks and small parts ----

void set_host_hooks(const HostHooks& h) noexcept { g_hooks.store(new HostHooks(h), std::memory_order_release); }
const HostHooks& host_hooks() noexcept { return hooks(); }

Kept::Kept(ID3D12Resource* resource) noexcept : resource_(resource) {
  if (resource_ != nullptr) resource_->AddRef();
}
Kept::~Kept() {
  if (resource_ != nullptr) resource_->Release();
}

Shifts::Shifts(u32* card, Kept buffer)
    : buffer_(std::move(buffer)), card_(card), held_(new std::atomic<u8>[kSlotStridesCount]()) {}

void write_shift(const Shifts* shifts, u32 index, u32 shift) noexcept {
  if (shifts == nullptr || index >= kSlotStridesCount) return;
  std::atomic<u8>& held = shifts->held_[index];
  // (A shift past a byte never equals what is held, and is stored.)
  if (u32{held.load(std::memory_order_relaxed)} == shift) return;
  held.store(static_cast<u8>(shift), std::memory_order_relaxed);
  if (!shifts->card_) return;
  // Inside the mapping; shaders read it while we write (a dword, written
  // with the slot's descriptor, which they read at the same time likewise).
  *static_cast<volatile u32*>(shifts->card_ + index) = shift;
}

std::optional<u32> view_stride(const View& v) {
  const auto e = view_elements(v);
  if (!e) return std::nullopt;
  if (e->stride > 0) return e->stride;
  if (e->raw) return 1;
  return static_cast<u32>(element_bytes(e->format));
}

u32 view_kind(const View& v) {
  const auto e = view_elements(v);
  if (!e || e->stride != 0 || e->raw) return 0;
  switch (e->format) {
    // R32G32B32A32, R32G32B32, R16G16B16A16, R32G32, R10G10B10A2, R8G8B8A8,
    // R16G16, R32, R8G8, R16, R8: UINT, then SINT.
    case 3: case 7: case 12: case 17: case 25: case 30: case 36: case 42: case 50: case 57: case 62:
      return kViewInteger;
    case 4: case 8: case 14: case 18: case 32: case 38: case 43: case 52: case 59: case 64:
      return kViewInteger | kViewSigned;
    default: return 0;
  }
}

std::optional<Channels> channels(u32 format) noexcept {
  const u32 f = formats::pc_format(format);
  switch (f) {
    // UINT, then SINT (as view_kind), with the stencil planes.
    case 3: case 7: case 12: case 17: case 22: case 25: case 30: case 36: case 42: case 47: case 50: case 57:
    case 62:
      return Channels::Unsigned;
    case 4: case 8: case 14: case 18: case 32: case 38: case 43: case 52: case 59: case 64:
      return Channels::Signed;
    default: break;
  }
  // The rest of R32G32B32A32 to A8, R9G9B9E5, B5G6R5 to B8G8R8X8, B4G4R4A4
  // and the console's 10-bit float colours.
  if ((f >= 1 && f <= 65) || f == 67 || (f >= 85 && f <= 93) || (f >= 115 && f <= 117)) return Channels::Float;
  return std::nullopt;
}

std::optional<u32> unordered_format(const View& v) {
  u32 format = 0;
  if (const auto* const u = std::get_if<Unordered>(&v)) {
    if (u->desc) format = (*u->desc)[0];
  } else if (const auto* const p = std::get_if<Placed>(&v); p != nullptr && p->unordered) {
    format = p->desc[0] == 0 ? p->resource[8] : p->desc[0];
  }
  return format != 0 ? std::optional<u32>(format) : std::nullopt;
}

u8 null_kind_buf_uav(const View& v) {
  if (null_uav_buffer_raw(v)) return kNullKindBufUavRaw;
  if (null_uav_format(unordered_format(v)) == DXGI_FORMAT_R32_FLOAT) return kNullKindBufUavFloat;
  return kNullKindBufUav;
}

u8 null_kind_for(const View& v) {
  const auto buffer_object = [](usize r) { return resource::buffer_bytes(object_of(r)).has_value(); };
  if (std::holds_alternative<Constant>(v)) return kNullKindCbv;
  if (const auto* const p = std::get_if<Placed>(&v)) {
    if (p->resource[0] != 1) return kNullKindOther;
    return p->unordered ? null_kind_buf_uav(v) : kNullKindBufSrv;
  }
  if (const auto* const s = std::get_if<Shader>(&v))
    return buffer_object(s->resource) || (s->desc && (*s->desc)[1] == 1) ? kNullKindBufSrv : kNullKindOther;
  if (const auto* const u = std::get_if<Unordered>(&v))
    return buffer_object(u->resource) || (u->desc && (*u->desc)[1] == 1) ? null_kind_buf_uav(v) : kNullKindOther;
  return kNullKindOther;
}

std::array<u32, 10> null_uav_buffer_words(const View& v) { return view_words(null_uav_buffer_desc(v)); }
std::array<u32, 10> null_uav_words(std::optional<u32> dimension, std::optional<u32> format) noexcept {
  return view_words(null_uav_desc(dimension, format));
}
std::array<u32, 10> null_view_words() noexcept { return view_words(null_view_desc()); }
std::array<u32, 10> null_buffer_view_words() noexcept { return view_words(null_buffer_view_desc()); }
std::optional<std::array<u32, 10>> null_like_words(const std::array<u32, 10>& words) noexcept {
  const auto desc = null_like_desc(words);
  return desc ? std::optional(view_words(*desc)) : std::nullopt;
}

bool sampler_in_views(const View& v, const char* place) {
  if (!std::holds_alternative<Sampler>(v) && !std::holds_alternative<ConsoleSampler>(v)) return false;
  static std::atomic<u64> seen_count{0};
  const u64 seen = seen_count.fetch_add(1, std::memory_order_relaxed) + 1;
  if (seen <= 16 || std::has_single_bit(seen))
    LARP_LOG(Warn, "gpu", "a sampler's record in a heap of views: a null view there instead", log_arg("seen", seen),
             log_arg("place", place));
  return true;
}

// ---- The per-list memo of host copies ----

bool parse_copy_memo(std::optional<std::string_view> raw) noexcept {
  if (!raw) return false;
  std::string_view text = *raw;
  constexpr std::string_view kSpace = " \t\r\n\v\f";
  const usize first = text.find_first_not_of(kSpace);
  if (first == std::string_view::npos) return false;
  text = text.substr(first, text.find_last_not_of(kSpace) - first + 1);
  for (const std::string_view on : {"1", "on", "true", "yes"})
    if (text.size() == on.size() && _strnicmp(text.data(), on.data(), on.size()) == 0) return true;
  return false;
}

bool copy_memo() {
  static const bool on = [] {
    char value[32];
    const DWORD n = GetEnvironmentVariableA("LARP_COPY_MEMO", value, sizeof value);
    const bool flag =
        n != 0 && n < sizeof value && parse_copy_memo(std::string_view(value, n));
    if (flag) LARP_LOG(Info, "gpu", "descriptor: LARP_COPY_MEMO=1, per-list weak shadow copy memo enabled");
    return flag;
  }();
  return on;
}

namespace {
// The address of the host list whose draw or dispatch this thread is binding
// (draw::State::bind), or 0 outside a bind scope.
thread_local usize t_memo_list = 0;
// This thread's weak memo of shadow::find lookups, scoped to a single list,
// stage sequence and frame.
thread_local CopyMemo<const void> t_copy_memo;
}  // namespace

MemoScope::~MemoScope() {
  if (previous_) t_memo_list = *previous_;
}

MemoScope memo_scope_with(usize list, bool enabled) {
  if (!enabled) return MemoScope(std::nullopt);
  const usize previous = t_memo_list;
  t_memo_list = list;
  return MemoScope(previous);
}

MemoScope memo_scope(usize list) { return memo_scope_with(list, copy_memo()); }

usize memo_list() noexcept { return t_memo_list; }

void clear_list_memo(usize list) {
  if (!copy_memo()) return;
  t_copy_memo.clear_for(list);
}

Shadow find_in_list(u64 address, u64 len) {
  if (!copy_memo()) return shadow_find(address, len);
  const usize list = t_memo_list;
  if (list == 0) return shadow_find(address, len);
  const HostHooks& h = hooks();
  if (h.heapfeed_copy != nullptr)
    if (Shadow fed = h.heapfeed_copy(address, len)) return fed;
  const auto seq = [&] { return h.stage_seq != nullptr ? h.stage_seq() : u64{0}; };
  const auto frame_now = [] { return frame::current(); };
  const u64 seq_before = seq();
  const u64 frame_before = frame_now();
  return t_copy_memo.get_or_insert_with(
      list, seq_before, frame_before, address, len, seq, frame_now,
      [&](const Shadow& shadow) {
        if (h.shadow_used_again != nullptr) h.shadow_used_again(shadow.get());
      },
      [](u64 a, u64 l) { return shadow_find(a, l); });
}

bool is_texture_view(const View& v) {
  if (const auto* const p = std::get_if<Placed>(&v)) return !p->unordered && p->resource[0] != kBuffer;
  if (const auto* const s = std::get_if<Shader>(&v)) return !resource::buffer_bytes(object_of(s->resource));
  return false;
}

std::optional<std::string> device_removed() {
  ID3D12Device* const dev = device();
  if (dev == nullptr) return std::nullopt;
  // A plain query.
  const HRESULT reason = dev->GetDeviceRemovedReason();
  if (SUCCEEDED(reason)) return std::nullopt;
  return hresult_text(reason);
}

std::string near_heaps(u64 va) {
  std::lock_guard lock(g_ranges_mu);
  std::string text;
  for (const GpuRange& r : g_ranges) {
    const char* const kind = r.sampler ? "sampler" : "view";
    std::string place;
    if (va < r.start)
      place = std::format("{:#x} below", r.start - va);
    else if (va < r.start + r.bytes)
      place = std::format("inside, slot {}", (va - r.start) / r.step);
    else
      place = std::format("{:#x} past its end (slot {})", va - r.start - r.bytes, (va - r.start) / r.step);
    text += std::format("; {} heap {:#x}+{:#x}: {}", kind, r.start, r.bytes, place);
  }
  return text;
}

void probe_view_limit() {
  std::lock_guard lock(g_probe_mu);
  if (g_probed) return;
  g_probed = true;
  ID3D12Device* const dev = device();
  if (dev == nullptr) return;
  const auto fits_heap = [&](u32 count) {
    // Plain heap creation; the heap is released at once.
    const D3D12_DESCRIPTOR_HEAP_DESC desc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, count,
                                          D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    ID3D12DescriptorHeap* heap = nullptr;
    const bool made = SUCCEEDED(dev->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&heap)));
    if (heap != nullptr) heap->Release();
    return made;
  };
  const auto missing = hooks().shader_replace_missing_wide_variants;
  const usize missing_wide_variants = missing != nullptr ? missing() : 0;
  const u32 views = missing_wide_variants == 0 && fits_heap(kUncappedViews) ? kUncappedViews : kPortableViews;
  LARP_LOG(Info, "gpu",
           "host view heaps: hold this many views, view indices are clamped to the null slot at the end from the "
           "first shader on",
           log_arg("views", views), log_arg("missing_wide_variants", missing_wide_variants));
  set_view_heap_limit(views - 1);
  const u32 title_slots = title_end(views);
  LARP_LOG(Debug, "gpu",
           "descriptor tables as lists of view slots: the title's slots end at a null slot; the single slots and the "
           "staged views follow",
           log_arg("title_slots", title_slots), log_arg("singles", kSingles), log_arg("staged", kStaged));
  set_view_title_limit(title_slots);
}

// ---- Pure parts ----

std::optional<RawWindow> raw_window(u64 offset, u64 first, u32 count, u32 element) noexcept {
  if (element == 0) return std::nullopt;
  const u64 most = std::numeric_limits<u64>::max();
  if (first > most / element) return std::nullopt;
  const u64 scaled = first * element;
  if (scaled > most - offset) return std::nullopt;
  const u64 start = scaled + offset;
  const u64 bytes = u64{count} * u64{element};
  if (start % 4 != 0 || bytes % 4 != 0) return std::nullopt;
  const u64 shift = start % 16;
  u32 dwords = 0;
  if (bytes != 0) {
    const u64 n = (shift + bytes) / 4;
    if (n > std::numeric_limits<u32>::max()) return std::nullopt;
    dwords = static_cast<u32>(n);
  }
  return RawWindow{(start - shift) / 4, dwords, static_cast<u32>(shift)};
}

bool buffer_view_ok(u32 format, u64 first, u32 count, u32 stride, bool raw, u64 width) noexcept {
  u64 element;
  if (raw) {
    // raw: R32 typeless, counted in dwords, starting on 16 bytes
    if (format != static_cast<u32>(DXGI_FORMAT_R32_TYPELESS) || stride != 0 || first % 4 != 0) return false;
    element = 4;
  } else if (stride > 0) {
    // structured: no format, a stride the host takes
    if (format != 0 || stride > 2048 || stride % 4 != 0) return false;
    element = stride;
  } else {
    // typed: a format with a size that is not typeless
    const auto e = formats::element(format);
    if (!e || e->second != 1 || format == 0 || typeless(format) || e->first == 0) return false;
    element = e->first;
  }
  if (count == 0) return false;
  const u64 most = std::numeric_limits<u64>::max();
  if (first > most - count) return false;
  const u64 last = first + count;
  if (last > most / element) return false;
  return last * element <= width;
}

bool buffer_support_ok(u32 support, bool uav, bool wine) noexcept {
  u32 needed = D3D12_FORMAT_SUPPORT1_BUFFER;
  if (uav && !wine) needed |= D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
  return (support & needed) == needed;
}

u32 elements_inside(u64 first, u32 count, u64 element, u64 width) noexcept {
  const u64 fit = width / std::max<u64>(element, 1);
  const u64 room = fit > first ? fit - first : 0;
  if (room == 0 || room > std::numeric_limits<u32>::max()) return count;
  return std::min(count, static_cast<u32>(room));
}

u32 constant_bytes(u32 size) noexcept {
  constexpr u32 kLargest = 64 << 10;
  return (std::min(size, kLargest) + 255) / 256 * 256;
}

std::optional<u32> typeless_as_float(u32 format) noexcept {
  switch (static_cast<DXGI_FORMAT>(format)) {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: return static_cast<u32>(DXGI_FORMAT_R32G32B32A32_FLOAT);
    case DXGI_FORMAT_R32G32B32_TYPELESS: return static_cast<u32>(DXGI_FORMAT_R32G32B32_FLOAT);
    case DXGI_FORMAT_R32G32_TYPELESS: return static_cast<u32>(DXGI_FORMAT_R32G32_FLOAT);
    case DXGI_FORMAT_R32_TYPELESS: return static_cast<u32>(DXGI_FORMAT_R32_FLOAT);
    default: return std::nullopt;
  }
}

std::optional<std::pair<u64, u64>> buffer_range(const View& v) {
  u64 base;
  std::array<u32, 10> words;
  if (const auto* const s = std::get_if<Shader>(&v)) {
    if (!s->desc) return std::nullopt;
    const auto bytes = resource::buffer_bytes(object_of(s->resource));
    if (!bytes) return std::nullopt;
    base = reinterpret_cast<u64>(bytes->first);
    words = *s->desc;
  } else if (const auto* const u = std::get_if<Unordered>(&v)) {
    if (!u->desc) return std::nullopt;
    const auto bytes = resource::buffer_bytes(object_of(u->resource));
    if (!bytes) return std::nullopt;
    return unordered_range(reinterpret_cast<u64>(bytes->first), *u->desc);
  } else if (const auto* const p = std::get_if<Placed>(&v)) {
    if (p->resource[0] != kBuffer) return std::nullopt;
    if (p->unordered) return unordered_range(address_of(p->desc), first_ten(p->desc));
    base = address_of(p->desc);
    words = first_ten(p->desc);
  } else {
    return std::nullopt;
  }
  const D3D12_SHADER_RESOURCE_VIEW_DESC desc = srv_desc(words);
  const u64 element = element_size(desc);
  return view_bytes(base, desc.Buffer.FirstElement, desc.Buffer.NumElements, element);
}

static std::optional<std::pair<u64, u64>> buffer_extent_with(
    const View& v, const std::optional<std::pair<u64, u64>>& precomputed_range) {
  const auto saturating_add = [](u64 a, u64 b) { return a > std::numeric_limits<u64>::max() - b ? ~u64{0} : a + b; };
  if (const auto* const p = std::get_if<Placed>(&v)) {
    if (p->resource[0] != kBuffer) return std::nullopt;
    // The resource description's width, cut to the buffer it pads (shadow::view_extent).
    const u64 base = address_of(p->desc);
    const u64 width = u64{p->resource[4]} | u64{p->resource[5]} << 32;
    const auto read = precomputed_range ? precomputed_range : buffer_range(v);
    const u64 read_end = read ? saturating_add(read->first, read->second) : saturating_add(base, width);
    const auto f = hooks().shadow_view_extent;
    return std::pair<u64, u64>(base, f != nullptr ? f(base, width, read_end) : width);
  }
  usize named;
  if (const auto* const s = std::get_if<Shader>(&v); s != nullptr && s->desc)
    named = s->resource;
  else if (const auto* const u = std::get_if<Unordered>(&v); u != nullptr && u->desc)
    named = u->resource;
  else
    return std::nullopt;
  const auto bytes = resource::buffer_bytes(object_of(named));
  if (!bytes) return std::nullopt;
  return std::pair<u64, u64>(reinterpret_cast<u64>(bytes->first), bytes->second);
}

std::optional<std::pair<u64, u64>> buffer_extent(const View& v) { return buffer_extent_with(v, std::nullopt); }

std::optional<Watched> buffer_copy_watched(const View& v) {
  const auto saturating_add = [](u64 a, u64 b) { return a > std::numeric_limits<u64>::max() - b ? ~u64{0} : a + b; };
  const auto range = buffer_range(v);
  if (!range || range->second == 0) return std::nullopt;
  const auto [address, len] = *range;
  const auto extent = buffer_extent_with(v, range);
  const u64 range_end = saturating_add(address, len);
  Watched w;
  w.watch = extent ? std::pair<u64, u64>(std::min(extent->first, address),
                                         std::max(saturating_add(extent->first, std::max<u64>(extent->second, 1)),
                                                  range_end))
                   : std::pair<u64, u64>(address, range_end);
  // (The console is lax: a view may begin past its buffer's end.)
  if (extent && address >= extent->first && address - extent->first < std::max<u64>(extent->second, 1))
    if (Shadow shadow = shadow_found(extent->first, extent->second)) {
      w.copy = BufferCopy{std::move(shadow), address, len, *extent};
      return w;
    }
  if (Shadow shadow = shadow_found(address, len)) w.copy = BufferCopy{std::move(shadow), address, len, {address, len}};
  return w;
}

std::optional<BufferCopy> buffer_copy_by(const View& v) {
  auto watched = buffer_copy_watched(v);
  if (!watched) return std::nullopt;
  return std::move(watched->copy);
}

bool in_texture(ID3D12Resource* texture, const std::array<u32, 10>& words, usize at, bool unordered) {
  const D3D12_RESOURCE_DESC d = texture->GetDesc();
  const u32 mips = std::max<u32>(d.MipLevels, 1);
  const u32 depth = std::max<u32>(d.DepthOrArraySize, 1);
  const auto within = [](u32 first, u32 count, u32 of) {
    return first < of && (count == ~u32{0} || (count > 0 && count <= of - first));
  };
  const u32 dimension = words[1];
  bool ok = true;
  if (unordered) {
    const u32 mip = words[at];
    switch (dimension) {
      // Texture1D, Texture2D.
      case 2:
      case 4: ok = mip < mips; break;
      // Their arrays.
      case 3:
      case 5: ok = mip < mips && within(words[at + 1], words[at + 2], depth); break;
      // Texture3D: slices of the mip.
      case 8:
        ok = mip < mips && within(words[at + 1], words[at + 2], std::max<u32>(depth >> std::min<u32>(mip, 31), 1));
        break;
      default: break;
    }
  } else {
    switch (dimension) {
      // Texture1D, Texture2D, Texture3D, a cube.
      case 2:
      case 4:
      case 8:
      case 9: ok = within(words[at], words[at + 1], mips); break;
      // Texture1D and Texture2D arrays.
      case 3:
      case 5: ok = within(words[at], words[at + 1], mips) && within(words[at + 2], words[at + 3], depth); break;
      default: break;
    }
  }
  if (!ok) {
    static std::atomic<u32> logged{0};
    const u32 sample = logged.fetch_add(1, std::memory_order_relaxed);
    if (sample < 64) {
      LARP_LOG_RATE(Warn, 64, 0xFFFF, "gpu", "texture view: of a mip or slice its host texture does not have, left null",
                    log_arg("sample", sample), log_arg("unordered", unordered), log_arg("w4", words[4]),
                    log_arg("w5", words[5]), log_arg("w6", words[6]), log_arg("w7", words[7]));
      LARP_LOG_RATE(Warn, 64, 0xFFFF, "gpu", "texture view: rejected view and host layout", log_arg("sample", sample),
                    log_arg("dimension", dimension), log_arg("size", std::format("{}x{}", d.Width, d.Height)),
                    log_arg("depth_or_array", d.DepthOrArraySize), log_arg("mips", d.MipLevels),
                    log_arg("format", static_cast<u32>(d.Format)));
    }
  }
  return ok;
}

std::expected<std::pair<u64, u32>, NotFed> fed_bytes(const std::array<u32, 14>& resource,
                                                     const std::array<u32, 16>& desc) {
  const D3D12_SHADER_RESOURCE_VIEW_DESC host = srv_desc(first_ten(desc));
  const D3D12_BUFFER_SRV& b = host.Buffer;
  // As buffer_srv_on tells the untyped views it makes raw (raw_window).
  const bool raw = host.Format == DXGI_FORMAT_R32_TYPELESS && (b.Flags & D3D12_BUFFER_SRV_FLAG_RAW) != 0;
  const bool structured = host.Format == DXGI_FORMAT_UNKNOWN && b.StructureByteStride > 0;
  if (!raw && !structured) return std::unexpected(NotFed::Typed);
  const u64 base = address_of(desc);
  const u64 width = u64{resource[4]} | u64{resource[5]} << 32;
  const auto range = view_bytes(base, b.FirstElement, b.NumElements, element_size(host));
  if (!range) return std::unexpected(NotFed::Outside);
  const auto [read, bytes] = *range;
  const HostHooks& h = hooks();
  if (bytes == 0 || bytes > std::numeric_limits<u32>::max() || h.heapfeed_copy_holding == nullptr ||
      !h.heapfeed_copy_holding(base, std::max<u64>(width, 1)) || h.heapfeed_holds == nullptr ||
      !h.heapfeed_holds(read, bytes))
    return std::unexpected(NotFed::Outside);
  return std::pair<u64, u32>(read, static_cast<u32>(bytes));
}

// ---- Making a view ----

std::optional<MadeView> make(const View& v, usize at, BufferCopy* owner) {
  if (owner) *owner = {};
  ID3D12Device* const dev = device();
  if (dev == nullptr) return std::nullopt;
  const HostHooks& h = hooks();
  if (const auto* const c = std::get_if<Constant>(&v)) {
    const Shadow shadow = find_in_list(c->address, u64{c->size});
    if (shadow == nullptr) return std::nullopt;
    const u64 gpu = h.shadow_gpu != nullptr ? h.shadow_gpu(shadow.get(), c->address) : 0;
    if (gpu % 256 != 0) {
      LARP_LOG_ONCE(Warn, "gpu", "constant view: not on 256 bytes on the host, not made",
                    log_arg("address", c->address));
      return std::nullopt;
    }
    const D3D12_CONSTANT_BUFFER_VIEW_DESC desc{gpu, constant_bytes(c->size)};
    // A slot of our heap; the range lies in the host copy.
    dev->CreateConstantBufferView(&desc, cpu_handle(at));
    return MadeView{Kept(shadow_buffer(shadow)), 0, kNullKindCbv};
  }
  if (const auto* const s = std::get_if<Shader>(&v)) {
    const This named = object_of(s->resource);
    if (const std::shared_ptr<resource::HostTexture> copy = resource::host_copy(named)) {
      ID3D12Resource* const texture = copy->texture;
      std::optional<D3D12_SHADER_RESOURCE_VIEW_DESC> desc;
      if (s->desc) desc = srv_desc(*s->desc);
      if (!fits(texture, desc ? &desc->Format : nullptr, false, copy->casts())) return std::nullopt;
      if (desc && !in_texture(texture, view_words(*desc), 4, false)) return std::nullopt;
      // A live texture and a slot of our heap.
      dev->CreateShaderResourceView(texture, desc ? &*desc : nullptr, cpu_handle(at));
      return MadeView{Kept(texture), 0, desc ? srv_kind(desc->ViewDimension) : kNullKindOther};
    }
    const auto bytes = resource::buffer_bytes(named);
    if (bytes && s->desc)
      return buffer_srv(reinterpret_cast<u64>(bytes->first), bytes->second, srv_desc(*s->desc), at, owner);
    return std::nullopt;
  }
  if (const auto* const u = std::get_if<Unordered>(&v)) {
    const This named = object_of(u->resource);
    ID3D12Resource* texture = resource::host_resource(named);
    if (texture == nullptr) {
      const auto bytes = resource::buffer_bytes(named);
      if (bytes && u->desc)
        return buffer_uav(reinterpret_cast<u64>(bytes->first), bytes->second, uav_desc(*u->desc), at, owner);
      return std::nullopt;
    }
    // The first such views of depth textures are logged as the title
    // describes them (format, dimension, then mip, slices and plane): they
    // say which planes shaders write, and as what.
    if (resource::depth_and_unordered(named)) {
      static std::atomic<u32> logged{0};
      if (logged.fetch_add(1, std::memory_order_relaxed) < 512) {
        const std::array<u32, 10> w = u->desc.value_or(std::array<u32, 10>{});
        LARP_LOG_RATE(Debug, 255, 0xFFFF, "gpu", "unordered texture view: of a depth texture",
                      log_arg("resource", u->resource), log_arg("described", u->desc.has_value()),
                      log_arg("format", w[0]), log_arg("dimension", w[1]));
        LARP_LOG_RATE(Debug, 255, 0xFFFF, "gpu", "unordered texture view: depth view words",
                      log_arg("resource", u->resource), log_arg("w2", w[2]), log_arg("w3", w[3]), log_arg("w4", w[4]));
      }
    }
    std::optional<D3D12_UNORDERED_ACCESS_VIEW_DESC> desc;
    if (u->desc) desc = uav_desc(*u->desc);
    // A depth texture's unordered access is its colour twin's: the host
    // gives a depth texture none.
    ID3D12Resource* twin = resource::twin_resource(named);
    std::optional<D3D12_UNORDERED_ACCESS_VIEW_DESC> twin_view;
    if (twin != nullptr) twin_view = twin_uav(twin, desc ? &*desc : nullptr);
    if (!twin_view) {
      // A view of the depth plane of a texture with a stencil plane: of
      // that plane's own twin.
      twin = resource::twin_plane_resource(named);
      if (twin != nullptr) twin_view = twin_uav(twin, desc ? &*desc : nullptr);
    }
    if (twin_view) {
      desc = twin_view;
      texture = twin;
    }
    if (!fits(texture, desc ? &desc->Format : nullptr, true, {})) return std::nullopt;
    if (desc && !in_texture(texture, view_words(*desc), 2, true)) return std::nullopt;
    // A live texture and a slot of our heap.
    dev->CreateUnorderedAccessView(texture, nullptr, desc ? &*desc : nullptr, cpu_handle(at));
    return MadeView{Kept(texture), 0, desc ? uav_kind(*desc) : kNullKindOther};
  }
  if (const auto* const s = std::get_if<Sampler>(&v)) {
    // 13 words in the host's layout.
    D3D12_SAMPLER_DESC desc;
    std::memcpy(&desc, s->desc.data(), sizeof desc);
    // A slot of our sampler heap.
    dev->CreateSampler(&desc, cpu_handle(at));
    return MadeView{};
  }
  if (const auto* const s = std::get_if<ConsoleSampler>(&v)) {
    const sampler::HostDesc console = sampler::for_host(s->desc, aniso_point_mip(dev));
    D3D12_SAMPLER_DESC desc;
    std::memcpy(&desc, &console, sizeof desc);
    // A slot of our sampler heap.
    dev->CreateSampler(&desc, cpu_handle(at));
    return MadeView{};
  }
  const Placed& p = std::get<Placed>(v);
  if (takes(v)) {
    const auto f = hooks().texevents_lookup;
    const EventFound found = f != nullptr ? f(v) : EventFound{};
    auto event = make_event_found(at, found);
    if (!event) return std::nullopt;
    return MadeView{std::move(event->first), 0, srv_kind(found.words[1])};
  }
  if (const auto shown = placed_texture_with(v, true)) return make(*shown, at, owner);
  if (p.resource[0] != kBuffer) {
    // shortcut: unordered access to a texture the title placed itself is
    // not mirrored; give it a resource as shader views of such textures get
    // when a dispatch writes one.
    LARP_LOG_ONCE(Warn, "gpu", "unordered texture view: of a texture the title placed, not mirrored, not made",
                  log_arg("dimension", p.resource[0]));
    return std::nullopt;
  }
  // The resource description's width, after the alignment, cut to the
  // buffer it pads (buffer_extent).
  const auto extent = buffer_extent(v);
  if (!extent) return std::nullopt;
  const std::array<u32, 10> words = first_ten(p.desc);
  return p.unordered ? buffer_uav(extent->first, extent->second, uav_desc(words), at, owner)
                     : buffer_srv(extent->first, extent->second, srv_desc(words), at, owner);
}

std::optional<View> placed_texture(const View& v) { return placed_texture_with(v, false); }

TextureSide TextureSide::of(const View& v, bool placed) {
  TextureSide side;
  if (const auto* const s = std::get_if<Shader>(&v)) {
    const This named = object_of(s->resource);
    side.cast = placed && !resource::made_for_views(named);
    side.copy = resource::host_side(named).host;
    if (const This source = resource::alias_of(named)) side.alias = reinterpret_cast<usize>(source);
  } else if (const auto* const u = std::get_if<Unordered>(&v)) {
    resource::Made made = resource::host_side(object_of(u->resource));
    if (made) {
      side.copy = std::move(made.host);
      side.twin = std::move(made.twin);
    }
  }
  return side;
}

std::optional<TextureUse> texture_use(const View& v) {
  std::optional<View> placed = placed_texture(v);
  const View& shown = placed ? *placed : v;
  bool texture = false;
  if (std::holds_alternative<Shader>(shown) || std::holds_alternative<Unordered>(shown)) {
    const usize named = resources(shown)[0];
    texture = named != 0 && !resource::buffer_bytes(object_of(named));
  } else if (const auto* const p = std::get_if<Placed>(&shown)) {
    texture = !p->unordered && p->resource[0] != kBuffer;
  }
  if (!texture) return std::nullopt;
  TextureSide side = TextureSide::of(shown, placed.has_value());
  return TextureUse{std::move(placed), std::move(side)};
}

namespace {

// The live and retired paths classify buffer views from different owners.
template <class F>
void write_null(const View& v, usize at, F&& buffer_object) {
  ID3D12Device* const dev = device();
  if (dev == nullptr) return;
  // Unordered views: whether a buffer, and the title's view dimension.
  bool buffer;
  std::optional<u32> dimension;
  if (const auto* const u = std::get_if<Unordered>(&v)) {
    buffer = buffer_object(u->resource) || (u->desc && (*u->desc)[1] == 1);
    if (u->desc) dimension = (*u->desc)[1];
  } else if (const auto* const p = std::get_if<Placed>(&v)) {
    if (!p->unordered) {
      if (p->resource[0] == 1) return null_buffer_view(at);
      return null_like(first_ten(p->desc), at);
    }
    buffer = p->resource[0] == 1;
    dimension = p->desc[1];
  } else if (const auto* const s = std::get_if<Shader>(&v)) {
    // Shader views of buffers read nothing through a null buffer view: a
    // null 2D view where the shader expects a buffer is a mismatch the
    // hardware does not survive in general (GPU-based validation reports it).
    if (buffer_object(s->resource) || (s->desc && (*s->desc)[1] == 1)) return null_buffer_view(at);
    // Textures: a null view of the title's dimension (1D, arrays, 3D,
    // cubes), not always 2D.
    if (s->desc) return null_like(*s->desc, at);
    return null_view(at);
  } else if (std::holds_alternative<Constant>(v)) {
    const D3D12_CONSTANT_BUFFER_VIEW_DESC desc{};
    // A slot of our heap; a zero location makes a null view.
    dev->CreateConstantBufferView(&desc, cpu_handle(at));
    return;
  } else {
    return null_view(at);
  }
  const D3D12_UNORDERED_ACCESS_VIEW_DESC desc =
      buffer ? null_uav_buffer_desc(v) : null_uav_desc(dimension, unordered_format(v));
  // A slot of our heap; a null resource is allowed with a desc.
  dev->CreateUnorderedAccessView(nullptr, nullptr, &desc, cpu_handle(at));
}

}  // namespace

void null_for(const View& v, usize at) {
  write_null(v, at, [](usize r) { return resource::buffer_bytes(object_of(r)).has_value(); });
}

void null_for_retired(const View& v, usize at, ID3D12Resource* resource) {
  write_null(v, at, [resource](usize) { return resource->GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_BUFFER; });
}

// shortcut: slots with no view at all (kind unknown) get this null 2D view;
// null buffer views there did not stop the world's low-address page faults,
// so they are not the cause.
void null_view(usize at) {
  ID3D12Device* const dev = device();
  if (dev == nullptr) return;
  const D3D12_SHADER_RESOURCE_VIEW_DESC desc = null_view_desc();
  // A slot of our heap; a null resource is allowed with a desc.
  dev->CreateShaderResourceView(nullptr, &desc, cpu_handle(at));
}

// ---- The host heap ----

// What a slot shows, under its own lock (zeroed: unlocked, nothing).
struct HostHeap::Slot {
  SRWLOCK lock;
  ID3D12Resource* resource;
};

// One of a heap's locks over its made slots, a line of memory of its own.
struct alignas(64) HostHeap::MadeStripe {
  std::mutex mu;
};

std::mutex& HostHeap::made_lock(u32 index) const noexcept { return made_locks_[stripes_.at(index)].mu; }

namespace {

// The key in `made` of a slot that shows a view made from its record while
// that record names another texture now (make_from): a key no record has
// (generation 0, which no record of a table entry carries and no record of
// another kind can: their generations carry the kind's bits), and not 0,
// which is a slot that shows nothing.
constexpr u64 kRemadeAway = ~u32{0};

struct SlotLock {
  explicit SlotLock(SRWLOCK& l) noexcept : lock(l) { AcquireSRWLockExclusive(&lock); }
  ~SlotLock() { ReleaseSRWLockExclusive(&lock); }
  SlotLock(const SlotLock&) = delete;
  SlotLock& operator=(const SlotLock&) = delete;
  SRWLOCK& lock;
};

}  // namespace

std::unique_ptr<HostHeap> HostHeap::make(bool sampler, u32 count) {
  ID3D12Device* const dev = device();
  if (dev == nullptr) return nullptr;
  const HostHooks& h = hooks();
  const D3D12_DESCRIPTOR_HEAP_TYPE kind =
      sampler ? D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER : D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  HRESULT error = S_OK;
  const auto make_heap = [&](u32 n) -> ID3D12DescriptorHeap* {
    // (A view heap's memory is in no pool of the account: the system's
    // figures around its making say what it takes.)
    if (!sampler && h.log_video_memory != nullptr)
      h.log_video_memory(std::format("right before a view heap of {} is made", n).c_str());
    // Plain heap creation.
    const D3D12_DESCRIPTOR_HEAP_DESC desc{kind, n, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
    ID3D12DescriptorHeap* made = nullptr;
    error = dev->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&made));
    if (!sampler && h.log_video_memory != nullptr) h.log_video_memory("right after that view heap is made");
    return SUCCEEDED(error) ? made : nullptr;
  };
  // A view heap: a null slot, the single slots and the staged views past the title's.
  const u32 extra = sampler ? 0 : 1 + kSingles + kStaged;
  // A view heap ends at the null slot shaders clamp view indices to
  // (probe_view_limit), whatever the title's own count: the title's slots,
  // then the lists' ones, then null up to and with that slot.
  if (!sampler) probe_view_limit();
  const u32 null = sampler ? 0 : view_heap_limit();
  ID3D12DescriptorHeap* heap = nullptr;
  u32 fitted = count, size;
  if (sampler) {
    // A sampler heap of the most a host takes, whatever the title's count:
    // shaders that pick a sampler by an index they compute clamp it to
    // 2,047, and an index past a smaller heap read what the host had after
    // it. The slots past the title's hold a plain sampler.
    size = std::max(count, kSamplers);
    heap = make_heap(size);
    if (heap != nullptr) {
      // A live heap; slots inside it.
      const usize first = heap->GetCPUDescriptorHandleForHeapStart().ptr;
      const usize step = dev->GetDescriptorHandleIncrementSize(kind);
      D3D12_SAMPLER_DESC plain{};
      plain.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
      plain.AddressU = plain.AddressV = plain.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
      plain.MaxLOD = std::numeric_limits<f32>::max();
      plain.MaxAnisotropy = 1;
      for (u32 i = count; i < size; ++i) dev->CreateSampler(&plain, cpu_handle(first + usize{i} * step));
    }
  } else if (null == 0) {
    size = count + extra;
    heap = make_heap(size);
  } else {
    size = null + 1;
    // The title's slots end where the translator was told.
    const u32 title_slots = title_end(size);
    if (count > title_slots)
      LARP_LOG(Warn, "gpu", "host view heap: title slots past its title slots' end read a null slot",
               log_arg("count", count), log_arg("end", title_slots));
    fitted = std::min(count, title_slots);
    heap = make_heap(size);
  }
  if (heap == nullptr) {
    LARP_LOG(Warn, "gpu", "host descriptor heap: not made", log_arg("error", hresult_text(error)),
             log_arg("count", count), log_arg("size", size), log_arg("sampler", sampler));
    return nullptr;
  }
  std::unique_ptr<HostHeap> made(new HostHeap());
  HostHeap& hh = *made;
  hh.heap_ = heap;
  // A live heap.
  hh.cpu_ = heap->GetCPUDescriptorHandleForHeapStart().ptr;
  hh.step_ = dev->GetDescriptorHandleIncrementSize(kind);
  LARP_LOG(Debug, "gpu", "host descriptor heap: made", log_arg("count", fitted), log_arg("sampler", sampler));
  // A live shader-visible heap.
  hh.gpu_ = heap->GetGPUDescriptorHandleForHeapStart().ptr;
  {
    std::lock_guard lock(g_ranges_mu);
    g_ranges.push_back({hh.gpu_, u64{size} * u64{hh.step_}, u64{hh.step_}, sampler});
  }
  const auto table = [&](const char* what, Kept& buffer, u64& gpu, u8*& data) {
    if (sampler) return false;
    const u64 bytes = u64{kSlotStridesCount} * 4;
    // Read by shaders, only written by the CPU: in the card's memory, as
    // the lists' scratch memory.
    ID3D12Resource* got = nullptr;
    const bool there = (h.card_mapped_buffer != nullptr && h.card_mapped_buffer(bytes, &got, &data)) ||
                       (h.upload_buffer != nullptr && h.upload_buffer(bytes, &got, &data));
    if (!there) return false;
    buffer = Kept::adopt(got);
    // The buffer's whole mapping; a live buffer.
    std::memset(data, 0, static_cast<usize>(bytes));
    gpu = got->GetGPUVirtualAddress();
    if (h.name != nullptr) h.name(got, what);
    return true;
  };
  u8* strides_data = nullptr;
  if (table("element strides by view heap slot", hh.strides_, hh.strides_gpu_, strides_data))
    hh.strides_data_ = reinterpret_cast<u32*>(strides_data);
  Kept shifts_buffer;
  u8* shifts_data = nullptr;
  if (table("raw view shifts by view heap slot", shifts_buffer, hh.shifts_gpu_, shifts_data))
    hh.shifts_ = std::make_shared<Shifts>(reinterpret_cast<u32*>(shifts_data), std::move(shifts_buffer));
  else if (!sampler && (shader::emit::shader_opt() & (shader::emit::kOptSelectiveBias | shader::emit::kOptPackedBias)))
    // A fully packed program still reads the CPU mirror when neither GPU allocation succeeded.
    hh.shifts_ = std::make_shared<Shifts>(nullptr, Kept{});
  // A view heap: [0, count) the title's, `title_null` null, the single
  // slots, the staged views, null to the end.
  hh.count_ = fitted;
  hh.sampler_ = sampler;
  if (sampler) {
    hh.dynamic_ = 0;
    hh.dynamic_base_ = fitted;
  } else {
    hh.dynamic_ = kSingles;
    hh.dynamic_base_ = (null == 0 ? fitted : title_end(size)) + 1;
  }
  const u32 slots_end = sampler ? fitted : hh.dynamic_base_ + kSingles + kStaged;
  // The dynamic slots that are never handed out. (A view heap's first
  // dynamic slot is the heap view's for good: heap_view.)
  namespace pages = shader::emit::constant_pages;
  static_assert(pages::kFirst + pages::kCount < kSingles);
  const u32 kFixed = !sampler && (shader::emit::shader_opt() & shader::emit::kOptPages)
                         ? pages::kFirst + pages::kCount : 1u;
  if (kFixed > 1) hh.next_ = kFixed;
  u8 mode = 0;
  {
    char value[8];
    const DWORD n = GetEnvironmentVariableA("LARP_DESCRIPTOR_STRIPES", value, sizeof value);
    u8 parsed = 0;
    if (n != 0 && n < sizeof value) {
      const char* const first = value[0] == '+' ? value + 1 : value;
      const auto [end, bad] = std::from_chars(first, value + n, parsed);
      if (bad == std::errc{} && end == value + n && first != end) mode = parsed;
    }
  }
  hh.stripes_ = Stripes(fitted, mode);
  hh.made_locks_.reset(new MadeStripe[hh.stripes_.len()]);
  hh.made_.reset(new std::atomic<u64>[fitted]());
  hh.null_kind_.reset(new std::atomic<u8>[usize{fitted} + hh.dynamic_]());
  for (u32 i = 0; i < fitted; ++i)
    hh.null_kind_[i].store(sampler ? kNullKindOther : kNullKindDefaultSrv, std::memory_order_relaxed);
  if (hh.strides_data_ != nullptr && opt_view_mirror()) {
    hh.strides_held_count_ = std::min(fitted, kSlotStridesCount);
    hh.strides_held_.reset(new std::atomic<u32>[hh.strides_held_count_]());
  }
  hh.is_buffer_.reset(new std::atomic<u64>[(usize{fitted} + 63) / 64]());
  // (Zeroed: every slot unlocked and showing nothing; pages are the
  // system's until a slot is used.)
  hh.kept_ = static_cast<Slot*>(std::calloc(std::max<usize>(slots_end, 1), sizeof(Slot)));
  if (hh.kept_ == nullptr) std::abort();
  hh.kept_count_ = slots_end;
  hh.taken_.assign(hh.dynamic_, false);
  for (u32 i = 0; i < std::min(kFixed, hh.dynamic_); ++i) hh.taken_[i] = true;
  hh.free_.store(hh.dynamic_ > kFixed ? hh.dynamic_ - kFixed : 0, std::memory_order_relaxed);
  // A slot never written is undefined: shaders reading one (a slot the
  // title wrote in a way we do not know, or a table entry no used-resource
  // entry names) read a wild address. Every slot starts null instead.
  const auto started = std::chrono::steady_clock::now();
  hh.fill_null(static_cast<i32>(kind), size);
  LARP_LOG(Debug, "gpu", "host descriptor heap: its slots made null",
           log_arg("ms", std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - started)
                             .count()));
  if (!sampler && h.stage_use_region != nullptr)
    h.stage_use_region(hh.heap_, hh.cpu_, hh.step_, hh.dynamic_base_ + kSingles, kStaged, hh.shifts_);
  return made;
}

HostHeap::~HostHeap() {
  if (kept_ != nullptr) {
    for (u32 i = 0; i < kept_count_; ++i)
      if (kept_[i].resource != nullptr) kept_[i].resource->Release();
    std::free(kept_);
  }
  if (heap_ != nullptr) heap_->Release();
}

// Makes the first `total` slots null: one null slot in a CPU-side heap,
// doubled by copies to a block, the block copied over the heap.
void HostHeap::fill_null(i32 kind_number, u32 total) const {
  constexpr u32 kBlock = u32{1} << 16;
  ID3D12Device* const dev = device();
  if (dev == nullptr) return;
  const auto kind = static_cast<D3D12_DESCRIPTOR_HEAP_TYPE>(kind_number);
  // Plain heap creation and copies inside live heaps.
  const D3D12_DESCRIPTOR_HEAP_DESC desc{kind, kBlock, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
  ID3D12DescriptorHeap* block = nullptr;
  if (const HRESULT hr = dev->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&block)); FAILED(hr) || block == nullptr) {
    LARP_LOG(Warn, "gpu", "host descriptor heap: its slots not made null", log_arg("error", hresult_text(hr)));
    return;
  }
  const D3D12_CPU_DESCRIPTOR_HANDLE first = block->GetCPUDescriptorHandleForHeapStart();
  const auto at = [&](u32 i) { return cpu_handle(first.ptr + usize{i} * usize{step_}); };
  if (sampler_)
    null_sampler(first.ptr);
  else
    null_view(first.ptr);
  for (u32 filled = 1; filled < kBlock;) {
    const u32 n = std::min(filled, kBlock - filled);
    dev->CopyDescriptorsSimple(n, at(filled), first, kind);
    filled += n;
  }
  for (u32 done = 0; done < total;) {
    const u32 n = std::min(kBlock, total - done);
    dev->CopyDescriptorsSimple(n, cpu_handle(cpu(done)), first, kind);
    done += n;
  }
  block->Release();
}

std::optional<u32> HostHeap::dynamic(u32 n) const {
  if (sampler_ || n == 0 || n > dynamic_) return std::nullopt;
  std::lock_guard lock(next_mu_);
  const bool enough =
      free_.load(std::memory_order_relaxed) >= n && n < too_long_.load(std::memory_order_relaxed);
  // Search from `next` on, then from the start.
  u32 run = 0;
  std::optional<u32> found;
  if (enough) {
    u32 last = ~u32{0};
    for (u32 k = 0; k < dynamic_; ++k) {
      const u32 at = next_ + k < dynamic_ ? next_ + k : next_ + k - dynamic_;
      // A run cannot wrap past the end.
      if (at != last + 1) run = 0;
      last = at;
      run = taken_[at] ? 0 : run + 1;
      if (run == n) {
        found = at + 1 - n;
        break;
      }
    }
  }
  if (!found) {
    if (enough && n < too_long_.load(std::memory_order_relaxed)) too_long_.store(n, std::memory_order_relaxed);
    LARP_LOG_ONCE(Warn, "gpu", "dynamic descriptor slots: no free run, what asked for it is not made",
                  log_arg("n", n));
    return std::nullopt;
  }
  for (u32 i = *found; i < *found + n; ++i) taken_[i] = true;
  free_.fetch_sub(n, std::memory_order_relaxed);
  next_ = (*found + n) % dynamic_;
  return dynamic_base_ + *found;
}

// The heap view is a raw view of the title's graphics heap fed in the card's
// memory (heapfeed: its card buffer, from the heap's title buffer's start),
// at the first dynamic slot of a view heap (the same number in every
// translated shader). It is made once, at the first ask after the card
// buffer is made, and never made again or let go: an offset a list names
// stands for the run. Memory outside it has no offset (none), nor has any
// memory before the card buffer is made, when the heap is not fed, or when
// the slot is not the one shaders know.
std::optional<u32> HostHeap::heap_view(u64 address, u32 size, bool constants) const {
  namespace pages = shader::emit::constant_pages;
  const auto within = [&](u64 first, u64 last) -> std::optional<u32> {
    if (address >= first && address <= last && size <= last - address && (address - first) % 16 == 0) {
      const u32 units = static_cast<u32>((address - first) / 16);
      return constants ? pages::mark(units, heap_page_count_) : units;
    }
    return std::nullopt;
  };
  // (The end is stored last: with it, the start is there.)
  const u64 last = heap_view_[1].load(std::memory_order_acquire);
  const u64 first = heap_view_[0].load(std::memory_order_acquire);
  if (last != 0) return within(first, last);
  // (Tried and not made.)
  if (first == ~u64{0}) return std::nullopt;
  if (sampler_ || dynamic_ == 0) return std::nullopt;
  // larp_shader::emit::heap_view_slot: the slot after the title's null slot.
  const u32 heap_view_slot = view_title_limit() + 1;
  if (dynamic_base_ != heap_view_slot) {
    LARP_LOG_ONCE(Warn, "gpu",
                  "heap view: none in a view heap whose first dynamic slot is not the slot shaders read it at, its "
                  "tables' constants are read through views made at each bind",
                  log_arg("first_dynamic", dynamic_base_), log_arg("slot", heap_view_slot));
    return std::nullopt;
  }
  std::lock_guard lock(heap_view_mu_);
  if (heap_view_tried_) {
    const u64 e = heap_view_[1].load(std::memory_order_acquire);
    const u64 s = heap_view_[0].load(std::memory_order_acquire);
    return e != 0 ? within(s, e) : std::nullopt;
  }
  // The heap fed in the card's memory (heapfeed): a raw view of its card
  // buffer, from the heap's title buffer's start. Its callers ask only for
  // bytes of a fed copy, so the card buffer is made; none if it is not (a
  // later ask makes the view).
  ID3D12Resource* card = nullptr;
  u64 from = 0, len = 0;
  const auto f = hooks().heapfeed_card_buffer;
  if (f == nullptr || !f(&card, &from, &len)) return std::nullopt;
  const Kept buffer = Kept::adopt(card);
  heap_view_tried_ = true;
  len = std::min(len, kConstantsReach);
  // A refused view cannot serve as the shared constants slot. Use per-bind views instead.
  if (!raw_at(dynamic_base_, buffer.get(), 0, len)) {
    heap_view_[0].store(~u64{0}, std::memory_order_release);
    return std::nullopt;
  }
  if ((shader::emit::shader_opt() & shader::emit::kOptPages) && card != nullptr) {
    ID3D12Device* const dev = device();
    const u64 gpu = card->GetGPUVirtualAddress();
    if (dev && gpu && gpu % D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT == 0) {
      heap_page_count_ = pages::count(std::min<u64>(len, card->GetDesc().Width));
      for (u32 i = 0; i < heap_page_count_; ++i) {
        const D3D12_CONSTANT_BUFFER_VIEW_DESC desc{gpu + u64{i} * pages::kStep, pages::kWidth};
        dev->CreateConstantBufferView(&desc, cpu_handle(cpu(dynamic_base_ + pages::kFirst + i)));
      }
    }
  }
  LARP_LOG(Debug, "gpu",
           "heap view: a raw view of the title's graphics heap fed in the card's memory at a view heap slot; tables' "
           "constants there are read through it by offset",
           log_arg("from", from), log_arg("len", len), log_arg("slot", dynamic_base_));
  heap_view_[0].store(from, std::memory_order_release);
  heap_view_[1].store(from + len, std::memory_order_release);
  return within(from, from + len);
}

std::optional<u64> HostHeap::strides_gpu() const noexcept {
  return strides_ ? std::optional<u64>(strides_gpu_) : std::nullopt;
}
std::optional<u64> HostHeap::shifts_gpu() const noexcept {
  return shifts_ && shifts_->card_ ? std::optional<u64>(shifts_gpu_) : std::nullopt;
}

void HostHeap::set_shift(u32 index, u32 shift) const noexcept { write_shift(shifts_.get(), index, shift); }

// The linger's end is decided without this lock (texevents::lingered), and a
// making on a recording thread may come between that and this: one that
// begins a hold of the slot on the released texture it shows, or makes the
// slot again of that texture. Made null after it, the slot would read null
// to every bind until the hold ends. Every making holds this lock from its
// read of the record to the end of its judgement, so the registry is asked
// again under it whether the linger is still over (texevents::linger_over),
// and the slot is made null only then: the decision and the null are one
// step to every making.
bool HostHeap::unmake_shown(u32 index, u64 handle, ID3D12Resource* texture) const {
  std::lock_guard lock(made_lock(index));
  bool shows = false;
  if (index < kept_count_) {
    const SlotLock slot(kept_[index].lock);
    shows = kept_[index].resource != nullptr && kept_[index].resource == texture;
  }
  if (!shows) return false;
  if (const auto f = hooks().texevents_linger_over; f != nullptr && !f(handle)) return false;
  unmake(index);
  return true;
}

bool HostHeap::keeps(u32 index) const {
  if (index >= kept_count_) return false;
  const SlotLock slot(kept_[index].lock);
  return kept_[index].resource != nullptr;
}

void HostHeap::apart(u32 index, void (*f)(void* context), void* context) const {
  std::lock_guard lock(made_lock(index));
  f(context);
}

// Makes host slot `index` null again, as it is before its view is made: a
// null view of the kind it held.
void HostHeap::unmake(u32 index) const {
  if (index >= count_) return;
  const u64 key = made_[index].exchange(0, std::memory_order_relaxed);
  if (key == 0) return;
  if (const auto v = view_at(static_cast<u32>(key), static_cast<u32>(key >> 32))) {
    null_for(*v, cpu(index));
    null_kind_[index].store(null_kind_for(*v), std::memory_order_relaxed);
  } else {
    null_view(cpu(index));
    null_kind_[index].store(kNullKindDefaultSrv, std::memory_order_relaxed);
  }
  keep(index, Kept{});
}

std::vector<u32> HostHeap::buffer_slots() const {
  std::lock_guard lock(buffers_mu_);
  return {buffers_.begin(), buffers_.end()};
}

std::vector<u32> HostHeap::buffer_changes() const {
  std::lock_guard lock(changed_mu_);
  std::vector<u32> taken(changed_.begin(), changed_.end());
  changed_.clear();
  return taken;
}

void HostHeap::buffer_slot_freed(u32 index) const {
  g_freed_slots[0].fetch_add(1, std::memory_order_relaxed);
  bool holds;
  {
    std::lock_guard lock(buffers_mu_);
    holds = buffers_.contains(index);
  }
  if (holds) {
    g_freed_slots[1].fetch_add(1, std::memory_order_relaxed);
    std::lock_guard lock(changed_mu_);
    changed_.insert(index);
  }
}

// Records what title slot `index` now holds for shaders that pick buffers
// from the heap: its element stride in the table, and whether it is a
// buffer view at all.
void HostHeap::note_buffer(u32 index, const View* v, bool mark_changed) const {
  if (sampler_) return;
  // Counted: slots written with a placed texture view, and with a view of a
  // texture object.
  if (v != nullptr) {
    if (const auto* const p = std::get_if<Placed>(v); p != nullptr && !p->unordered && p->resource[0] != kBuffer)
      g_placed_texture_slots.fetch_add(1, std::memory_order_relaxed);
    else if (const auto* const s = std::get_if<Shader>(v);
             s != nullptr && !resource::buffer_bytes(object_of(s->resource)))
      g_object_texture_slots.fetch_add(1, std::memory_order_relaxed);
  }
  const bool opt = opt_view_mirror();
  const std::optional<u32> stride = v != nullptr ? view_stride(*v) : std::nullopt;
  // The stride, and in the bits above kViewStrideBits whether the view is a
  // typed one of an integer format (its d16 accesses move bits); readers of
  // the stride mask them off.
  const u32 kind = v != nullptr ? view_kind(*v) : 0;
  const u32 stride_val = stride.value_or(0) | kind;
  if (strides_data_ != nullptr && index < kSlotStridesCount) {
    const bool write_wc = opt && index < strides_held_count_
                              ? strides_held_[index].exchange(stride_val, std::memory_order_relaxed) != stride_val
                              : true;
    // Inside the mapping; shaders read it while we write (a dword, either
    // value is one the slot had).
    if (write_wc) *static_cast<volatile u32*>(strides_data_ + index) = stride_val;
  }
  std::atomic<u64>* const word = index < count_ ? &is_buffer_[index >> 6] : nullptr;
  const u64 bit = u64{1} << (index & 63);
  if (opt && !stride && word != nullptr && (word->load(std::memory_order_relaxed) & bit) == 0) return;
  std::lock_guard lock(buffers_mu_);
  bool was;
  if (stride) {
    // The bit and `buffers_` change together, under buffers_mu_ only: a bit
    // already set means the slot is in `buffers_` (no tree insert to find so).
    const bool had = word != nullptr && (word->fetch_or(bit, std::memory_order_relaxed) & bit) != 0;
    if (!had) buffers_.insert(index);
    was = true;
  } else {
    if (word != nullptr) word->fetch_and(~bit, std::memory_order_relaxed);
    was = buffers_.erase(index) != 0;
  }
  if (was && mark_changed) {
    std::lock_guard changed_lock(changed_mu_);
    changed_.insert(index);
  }
}

void HostHeap::remember_dynamic(u32 index, u8 kind) const noexcept {
  const u32 offset = index - dynamic_base_;
  if (offset < dynamic_) null_kind_[count_ + offset].store(kind, std::memory_order_relaxed);
}

void HostHeap::release(u32 first, u32 n) const {
  if (first < dynamic_base_) return;
  const u32 at = first - dynamic_base_;
  const std::vector<ID3D12Resource*> old = give_back<ID3D12Resource*>(
      next_mu_, taken_, kept_count_, dynamic_base_, dynamic_, at, n,
      [&](usize index) {
        // The list has finished. Clear before reuse, while the slot or list
        // still owns the resource. Skip untouched slots in a batched run and
        // implicit views whose descriptor kind is unknown.
        const u32 i = static_cast<u32>(index);
        auto& marker = null_kind_[count_ + (i - dynamic_base_)];
        if (const u8 kind = marker.load(std::memory_order_relaxed); kind != kNullKindOther) {
          clear_dynamic(kind, cpu(i));
          set_shift(i, 0);
          marker.store(kNullKindOther, std::memory_order_relaxed);
        }
        const SlotLock slot(kept_[index].lock);
        return std::exchange(kept_[index].resource, nullptr);
      },
      [&](u32 given) {
        free_.fetch_add(given, std::memory_order_relaxed);
        too_long_.store(~u32{0}, std::memory_order_relaxed);
      });
  for (ID3D12Resource* const resource : old) retire(resource);
}

void HostHeap::make_null(u32 index) const {
  if (sampler_)
    null_sampler(cpu(index));
  else
    null_view(cpu(index));
  set_shift(index, 0);
  remember_dynamic(index, kNullKindOther);
  if (!held_by_lists(index)) keep(index, Kept{});
}

Kept HostHeap::make_held(u32 index, const View& v) const {
  // A sampler's record in a view heap is never made (sampler_in_views): the
  // null-view path below covers it.
  auto made = !sampler_ && sampler_in_views(v, "a slot made for a list") ? std::nullopt : host::make(v, cpu(index));
  if (!made) null_for(v, cpu(index));
  set_shift(index, made ? made->shift : 0);
  remember_dynamic(index, made ? made->release_kind : kNullKindOther);
  return made ? std::move(made->kept) : Kept{};
}

void HostHeap::make_null_for(u32 index, const View& v) const {
  null_for(v, cpu(index));
  set_shift(index, 0);
  remember_dynamic(index, kNullKindOther);
}

// Slot `index` now views `resource` (or nothing of the host's).
void HostHeap::keep(u32 index, Kept resource) const {
  if (index >= kept_count_) return;
  ID3D12Resource* old;
  {
    const SlotLock slot(kept_[index].lock);
    old = std::exchange(kept_[index].resource, resource.release());
  }
  // A running submission may still read the old resource through this slot.
  retire(old);
}

// Slot `index` now views `resource`. A slot that held it already is left as
// it is: the views made at a bind are nearly all of one buffer (the fed
// heap's), and a reference taken and the old one retired for each is a count
// all recording threads write, and with a submission running a lock they
// share and an allocation.
void HostHeap::keep_shown(u32 index, ID3D12Resource* resource) const {
  if (index >= kept_count_) return;
  ID3D12Resource* old;
  {
    const SlotLock slot(kept_[index].lock);
    if (kept_[index].resource != nullptr && kept_[index].resource == resource) return;
    if (resource != nullptr) resource->AddRef();
    old = std::exchange(kept_[index].resource, resource);
  }
  // As in `keep`.
  retire(old);
}

bool HostHeap::raw_at(u32 index, ID3D12Resource* buffer, u64 offset, u64 len) const {
  ID3D12Device* const dev = device();
  if (dev == nullptr) return false;
  D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
  desc.Format = DXGI_FORMAT_R32_TYPELESS;
  desc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
  desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  desc.Buffer.FirstElement = offset / 4;
  desc.Buffer.NumElements = static_cast<u32>(std::clamp<u64>(len / 4, 1, ~u32{0}));
  desc.Buffer.StructureByteStride = 0;
  desc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
  if (const auto f = hooks().byteviews_srv) {
    if (!f(dev, buffer, &desc, 4, cpu(index))) {
      // A rejected creation may leave the previous descriptor intact. Overwrite it before retiring its resource.
      null_raw_at(index);
      return false;
    }
  } else {
    dev->CreateShaderResourceView(buffer, &desc, cpu_handle(cpu(index)));
  }
  set_shift(index, 0);
  remember_dynamic(index, kNullKindBufSrv);
  keep_shown(index, buffer);
  return true;
}

void HostHeap::null_raw_at(u32 index) const {
  null_buffer_view(cpu(index));
  set_shift(index, 0);
  remember_dynamic(index, kNullKindOther);
  keep(index, Kept{});
}

void HostHeap::raw_uav_at(u32 index, ID3D12Resource* buffer, u64 offset, u64 len) const {
  ID3D12Device* const dev = device();
  if (dev == nullptr) return;
  D3D12_UNORDERED_ACCESS_VIEW_DESC desc{};
  desc.Format = DXGI_FORMAT_R32_TYPELESS;
  desc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
  desc.Buffer.FirstElement = offset / 4;
  desc.Buffer.NumElements = static_cast<u32>(std::clamp<u64>(len / 4, 1, ~u32{0}));
  desc.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
  // A slot of our heap and a live buffer covering the range.
  dev->CreateUnorderedAccessView(buffer, nullptr, &desc, cpu_handle(cpu(index)));
  set_shift(index, 0);
  remember_dynamic(index, kNullKindBufUavRaw);
  keep_shown(index, buffer);
}

void HostHeap::null_raw_uav_at(u32 index) const {
  ID3D12Device* const dev = device();
  if (dev == nullptr) return;
  const auto desc = null_uav_buffer_desc(kNullKindBufUavRaw);
  dev->CreateUnorderedAccessView(nullptr, nullptr, &desc, cpu_handle(cpu(index)));
  set_shift(index, 0);
  remember_dynamic(index, kNullKindOther);
  keep(index, Kept{});
}

void HostHeap::remake(u32 index, u64 handle, By by) const { (void)make_from(index, handle, by, true); }

std::optional<View> HostHeap::mirror_by(u32 index, u64 handle, By by) const {
  return make_from(index, handle, by, false);
}

// mirror_by; `again`: the record is taken for changed whether it is or not
// (remake).
//
// The record is read under the slot's lock over `made` and judged under it to
// the end: a making that read it before the lock could make the slot from a
// record older than the one a making on another thread made it from
// meanwhile, and the layer's writes of a record the slot's own
// (event_record) are made under it.
//
// `made` keeps the key of the record each slot was last made from: 0 for a
// slot null or left for later, kRemadeAway for one that shows a view made
// from its record although that record names another texture now (kept on it
// by a hold, texevents::hold): any making of the record makes the slot, and
// a record of no view makes it null.
std::optional<View> HostHeap::make_from(u32 index, u64 handle, By by, bool again) const {
  const bool for_draw = by == By::Draw || by == By::HeapPass;
  const bool mark_changed = by != By::HeapPass;
  const HostHooks& h = hooks();
  if (index >= count_) {
    // Diagnostic (NVIDIA heap cap): the highest title slot past the host
    // heap seen so far.
    static std::atomic<u32> highest{0};
    u32 seen = highest.load(std::memory_order_relaxed);
    while (seen < index && !highest.compare_exchange_weak(seen, index, std::memory_order_relaxed)) {
    }
    if (seen < index)
      LARP_LOG(Warn, "gpu", "host view heap: a title slot past its end, not made", log_arg("index", index),
               log_arg("count", count_), log_arg("for_draw", for_draw));
    return std::nullopt;
  }
  std::lock_guard lock(made_lock(index));
  std::atomic<u64>& made = made_[index];
  std::atomic<u8>& null_kind = null_kind_[index];
  const u64 prev_made = made.load(std::memory_order_relaxed);
  u32 words[3];
  read_record(handle, words);
  const u32 i = words[1], generation = words[2];
  // Generations start at 1, so a made slot's key is never 0.
  const u64 key = u64{generation} << 32 | u64{i};
  std::optional<View> v = words[0] == kViewTag ? view_at(i, generation) : std::nullopt;
  const auto not_shown = [&] {
    if (h.texevents_not_shown != nullptr) h.texevents_not_shown(handle);
  };
  const auto not_held = [&] {
    if (h.texevents_not_held != nullptr) h.texevents_not_held(handle);
  };
  // A slot the title freed while it showed a texture of texevents' registry
  // keeps showing it until the title's pool has it back, for the lists that
  // may pick it by an index from before the free (texevents::freed_held;
  // made null then by slotfree). Asked only of a making that would change
  // the slot.
  const u64 current = v ? key : 0;
  if ((again || prev_made != current) && h.texevents_freed_held != nullptr &&
      h.texevents_freed_held(handle, v ? &*v : nullptr, for_draw))
    return v;
  if (!v) {
    // Not a view of ours (never written, or of a resource the title
    // released): nothing to read.
    if (prev_made != 0) {
      made.store(0, std::memory_order_relaxed);
      null_kind.store(sampler_ ? kNullKindOther : kNullKindDefaultSrv, std::memory_order_relaxed);
      make_null(index);
      note_buffer(index, nullptr, mark_changed);
      not_shown();
    } else if (for_draw) {
      // Left for later and stale since: out of the sets and the stride table.
      note_buffer(index, nullptr, mark_changed);
    } else {
      // (A slot made null meanwhile whose record names no view now: a hold
      // of it is over; the title's write ends it, not a bind.)
      not_held();
    }
    return std::nullopt;
  }
  if (!again && prev_made == key) {
    // The title wrote back the view the slot shows: a hold of the slot for
    // another record is over.
    if (!for_draw && h.texevents_record_as_made != nullptr) h.texevents_record_as_made(handle);
    return v;
  }
  // A record of texevents whose texture's copy may not have run before a
  // list that reads this slot: the slot keeps showing the same texture at
  // its old levels until it has (texevents::hold; made then by the drain).
  const bool event = takes(*v);
  std::shared_ptr<void> making;
  // (What the registry had for the record when that was decided: the slot
  // is made of it.)
  std::shared_ptr<void> judged;
  if (event) {
    Hold hold = h.texevents_hold != nullptr ? h.texevents_hold(handle, key, *v, for_draw) : Hold{};
    if (hold.keep) {
      // Made again and kept: the slot shows what it was made of from this
      // record, which names another texture now; the making that ends the
      // hold makes it (kRemadeAway).
      if (again && prev_made == key) made.store(kRemadeAway, std::memory_order_relaxed);
      return v;
    }
    making = std::move(hold.making);
    judged = std::move(hold.found);
  } else {
    // A record that is not the registry's (a buffer view, a structure view,
    // another texture's): the slot shows no texture of the registry from
    // here on, and a hold of it is over. (A buffer view in a slot made from
    // nothing, as buffer views written are, showed no texture: the registry
    // is not asked.)
    if (is_buffer(*v) && prev_made == 0)
      not_held();
    else
      not_shown();
  }
  note_buffer(index, &*v, mark_changed);
  // A view of a texture object that has no host copy yet waits for it, as
  // buffer views wait for a draw: the slot is made when the texture gets its
  // copy (make_waiting), or here when a draw reads the slot through a table.
  // One the title fills and has stated written does not wait: the copy is
  // made here, and its making queues its fill from the statement ahead of
  // the next submission's lists (texevents' object_made); until then the
  // copy holds the zeros a null slot reads. Not inside a submission's drain,
  // whose lists that fill would be sent behind: there the slot waits and the
  // next submission makes copy and slot (stated_late).
  const auto stated = [&](usize texture) {
    const This object = object_of(texture);
    return resource::title_fills(object) && h.texevents_object_told != nullptr && h.texevents_object_told(object);
  };
  std::optional<usize> waiting = for_draw ? std::nullopt : waiting_texture(*v);
  if (waiting && stated(*waiting)) {
    if (by == By::Drain)
      stated_late(*waiting);
    else
      waiting.reset();
  }
  if (waiting) {
    wait_for(*waiting, handle);
    // A statement recorded between the question above and the slot's
    // waiting found no slot to make the copy for (texevents' feed): asked
    // again now that the slot waits, and the next submission makes the copy.
    if (by != By::Drain && stated(*waiting)) stated_late(*waiting);
  }
  const bool later = !for_draw && (is_buffer(*v) || waiting.has_value());
  made.store(later ? 0 : key, std::memory_order_relaxed);
  // With the bytes a raw buffer view begins early by.
  std::optional<MadeView> kept;
  if (later) {
  } else if (const auto title = structure_address(*v)) {
    // A structure view: the host top level at its address (rt.rs, programs
    // that pick it from the heap), its shift the mark those programs trace
    // only a slot with.
    ID3D12Resource* const top = h.rt_show != nullptr ? h.rt_show(handle, *title, cpu(index)) : nullptr;
    if (top != nullptr) kept = MadeView{Kept::adopt(top), kShiftStructure};
  } else if (event) {
    // A placed texture of the registry (every such record was judged
    // above): the texture texevents::hold found for it, under which it
    // noted the slot in the same step, so a mip handle's exchange or a
    // release after the judgement finds the slot and acts on it once this
    // making lets the lock go.
    const EventFound found = h.texevents_found_take != nullptr ? h.texevents_found_take(judged) : EventFound{};
    auto shown = make_event_found(cpu(index), found);
    if (!shown) {
      // No entry for it yet: the slot reads null and is not counted made,
      // so the record's event, which writes the same words, makes it. (Or
      // the texture could not be shown.) It shows nothing of the registry.
      made.store(0, std::memory_order_relaxed);
      if (h.texevents_unshown != nullptr) h.texevents_unshown(handle);
    } else {
      if (making != nullptr && h.texevents_slot_made != nullptr) h.texevents_slot_made(making);
      kept = MadeView{std::move(shown->first), 0};
    }
  } else if (!sampler_ && sampler_in_views(*v, "a title slot mirrored")) {
  } else {
    kept = host::make(*v, cpu(index));
  }
  bool skip_keep_none = false;
  if (!kept && !sampler_) {
    const u8 wanted = null_kind_for(*v);
    if (opt_view_mirror() && prev_made == 0 && wanted != kNullKindOther &&
        null_kind.load(std::memory_order_relaxed) == wanted) {
      skip_keep_none = true;
    } else {
      null_for(*v, cpu(index));
      null_kind.store(wanted, std::memory_order_relaxed);
    }
  } else if (kept) {
    null_kind.store(kNullKindOther, std::memory_order_relaxed);
  }
  set_shift(index, kept ? kept->shift : 0);
  if (!skip_keep_none) keep(index, kept ? std::move(kept->kept) : Kept{});
  return v;
}

// ---- The host side of descriptor.h's heaps ----

HostSide side() noexcept {
  HostSide s;
  s.make = [](bool sampler, u32 count) { return HostHeap::make(sampler, count).release(); };
  s.drop = [](HostHeap* heap) { delete heap; };
  s.mirror_by = [](const HostHeap* heap, u32 index, u64 handle, By by) { (void)heap->mirror_by(index, handle, by); };
  s.remake = [](const HostHeap* heap, u32 index, u64 handle, By by) { heap->remake(index, handle, by); };
  s.unmake_shown = [](const HostHeap* heap, u32 index, u64 handle, ID3D12Resource* texture) {
    return heap->unmake_shown(index, handle, texture);
  };
  s.keeps = [](const HostHeap* heap, u32 index) { return heap->keeps(index); };
  s.release = [](const HostHeap* heap, u32 first, u32 n) { heap->release(first, n); };
  s.buffer_slot_freed = [](const HostHeap* heap, u32 index) { heap->buffer_slot_freed(index); };
  s.apart = [](const HostHeap* heap, u32 index, void (*f)(void*), void* context) {
    heap->apart(index, f, context);
  };
  return s;
}

void install() noexcept { set_host_side(side()); }

namespace detail {
std::optional<std::array<u32, 10>> released_uav_words(const std::array<u32, 10>& desc) {
  const auto restored = released_uav(uav_kind(uav_desc(desc)));
  return restored ? std::optional(view_words(*restored)) : std::nullopt;
}

void reset() noexcept {
  {
    std::lock_guard lock(g_probe_mu);
    g_probed = false;
  }
  std::lock_guard lock(g_ranges_mu);
  g_ranges.clear();
}
}  // namespace detail

}  // namespace larp::gpu::descriptor::host
