// refdiff mode gpu-dlssfg-present: dlssfg.rs's present (larp-gpu 06c7b857, 2010-2355) against the Rust's own lines
// on stand-ins (gpu-mods-c rs/ crate, rd/mk_f3d2.py). Per case: whether there is a host, whether the card's time is
// summed, tearing, the generator asked for by name and the count, what each generator offers, NGX's layout, the
// generators' making, whether a model folder is named, LARP_FG_PACE_MADE and the window are drawn, and whether every
// generation fails; then 1..14 steps (a present, inputs forgotten, the pacer run until its budget of waits is spent),
// each with the calls that fail once, how the fence moves, the clock and the planes', overlay's and Present's answers
// drawn first, and the state said after it. A present draws its texture, the planes over it, plain, the window, the
// colour without the interface, the runtime's, NGX's evaluation's and creation's answers and the inputs submitted
// (none, or with a camera of the dispatch or not, the planes, field of view, jitter, the vectors' size and scale, the
// flags). Every call the module makes outside itself (DlssfgCalls) says itself where the Rust's stand-in does; fsrfg's
// and mvfg's real contexts run on fakes of the runtime (which say its descriptors) and of mvfg's D3D12 calls (silent
// but the host's device). Never two draws of the Mix in one expression.
// The fixture follows the Rust reference up to a two-second fence timeout. In the 28 affected cases,
// the C++ trace then retains the presenter and its submitted resources until confirmed completion or
// fixture teardown. See dlssfg_inflight_resize_and_switch_off_retain_resources_after_the_wait_limit.
#include <d3d12.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <new>
#include <numbers>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <expected>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/gpu/cardzones.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/host_present.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/ffx.h"
#include "larp/gpu/fsrfg.h"
#include "larp/gpu/mvfg.h"
#include "larp/gpu/resource.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;
namespace gpu = larp::gpu;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

constexpr u32 kFailFence = 1;
constexpr u32 kFailAlloc = 2;
constexpr u32 kFailList = 4;
constexpr u32 kFailClose = 8;
constexpr u32 kFailAreset = 16;
constexpr u32 kFailLreset = 32;
constexpr u32 kFailRun = 64;
constexpr u32 kFailBuffer = 128;

Mix g_mix{0};
std::string g_out;
bool g_host = false;
std::deque<u32> g_ccr;
u32 g_next_id = 1000;
std::map<u32, D3D12_RESOURCE_DESC> g_descs;  // by texture id: the title's (501..) and ours (1000..)
u32 g_next_obj = 1;
u32 g_fails = 0;
u64 g_done = 0;
u64 g_sig = 0;
u32 g_fmode = 0;
// Numbered as first used (= as made: a list's first use is in the run() that makes it), from a counter as the Rust's
// ZONE: the entries of lists let go are forgotten after each step (prune_zones), so that a list made later at the
// same address takes a number of its own.
std::map<const gpu::cardzones::OwnerLanded*, u32> g_zones;
u32 g_zone_next = 0;
bool g_times = false;
u32 g_back = 0;
i32 g_hr = 0;
bool g_expo = false;
bool g_aspect = false;
bool g_oshown = false;
bool g_orec = false;
u64 g_clock = 0;
u32 g_budget = 0;
bool g_stopped = false;
// f3d2's: NGX's core (layout, allocate/create/release/evaluate answers), the generators' making, the colour without
// the interface, the runtime's answer, the model folder, LARP_FG_PACE_MADE.
namespace dl = larp::gpu::dlss;
u32 g_ngx_k = 0;
u32 g_alloc_code = 1;
bool g_alloc_null = false;
u32 g_create_code = 1;
bool g_create_null = false;
usize g_create_handle = 0x5A0;
u32 g_rel = 1;
u32 g_eval = 1;
u32 g_fsrmk = 0;
u32 g_mvmk = 0;
u32 g_hud = 0;
D3D12_RESOURCE_DESC g_hud_desc{};
u32 g_ffx_at = 0;
u32 g_ffx_code = 0;
bool g_model = false;
std::optional<std::string> g_env;
usize g_mv_next = 0;     // stand-in D3D12 objects of mvfg, numbered by a counter
bool g_mv_mark = false;  // the next texture made is a context's first (its release: the context let go)
bool g_mv_quiet = false; // mvfg's host device asked while a context is made: not said (the Rust's make asks none)
// mvfg's host device asked (a host there): said only if no texture is made right after it. mvfg.cpp's make_resource
// asks the host again for each texture it makes (generate's copies of the depth and vectors before); the Rust's
// stand-in generate asks the host once and makes none. Said before anything else is (said()).
bool g_mv_host_pending = false;
std::vector<usize> g_mv_firsts;
std::array<u64, 4> g_features_base{};

u32 r(u32 n) { return g_mix.below(n); }

template <class... A>
void said(std::format_string<A...> f, A&&... a) {
  if (g_mv_host_pending) {
    g_mv_host_pending = false;
    g_out += " host1";
  }
  g_out += std::format(f, std::forward<A>(a)...);
}

u32 id_of(const void* p) { return static_cast<u32>(reinterpret_cast<uintptr_t>(p)); }
template <class T = void>
T* ptr(u32 id) {
  return reinterpret_cast<T*>(static_cast<uintptr_t>(id));
}
ID3D12Resource* res(u32 id) { return ptr<ID3D12Resource>(id); }

bool fails(u32 bit) {
  const bool f = (g_fails & bit) != 0;
  g_fails &= ~bit;
  return f;
}
std::string err(u32 bit) { return std::format("0x887A00{:02X} failed", bit); }
u32 obj() { return g_next_obj++; }
u32 zone(const gpu::cardzones::OwnerLanded& z) {
  auto it = g_zones.find(&z);
  if (it != g_zones.end()) return it->second;
  const u32 id = ++g_zone_next;
  g_zones[&z] = id;
  return id;
}

std::string desc_text(const D3D12_RESOURCE_DESC& d) {
  return std::format("{}:{}x{}x{}m{}f{}fl{:x}al{}", static_cast<i32>(d.Dimension), d.Width, d.Height,
                     d.DepthOrArraySize, d.MipLevels, static_cast<i32>(d.Format), static_cast<i32>(d.Flags),
                     d.Alignment);
}

std::expected<void, std::string> ok_or(u32 bit) {
  if (fails(bit)) {
    said("!");
    return std::unexpected(err(bit));
  }
  return {};
}


u64 memory_of(u32 k) {
  switch (k) {
    case 1: return 0;
    case 2: return (u64{37} << 20) + 5;
    default: return 123;
  }
}

usize addr(const void* p) { return reinterpret_cast<usize>(p); }

void su(dl::Params*, const char* name, u32 v) { said(" su[{}]={:x}", name, v); }
void sf(dl::Params*, const char* name, f32 v) { said(" sf[{}]={:x}", name, std::bit_cast<u32>(v)); }
void sr(dl::Params*, const char* name, void* v) { said(" sr[{}]={:x}", name, addr(v)); }
void sp(dl::Params*, const char* name, const void* v) {
  std::string s;
  const f32* f = static_cast<const f32*>(v);
  for (usize i = 0; i < 16; ++i) {
    if (i > 0) s += ',';
    s += std::format("{:x}", std::bit_cast<u32>(f[i]));
  }
  said(" sp[{}]={}", name, s);
}

std::array<std::array<usize, 17>, 2> g_vtables{};
std::array<dl::Params, 2> g_params{};
std::array<dl::Ngx, 2> g_ngx{};

u32 alloc(dl::Params** out) {
  said(" alloc");
  *out = g_alloc_null ? nullptr : &g_params[g_ngx_k - 1];
  return g_alloc_code;
}
u32 des(dl::Params*) {
  said(" destroy");
  return 1;
}
u32 create(void* list, i32 feature, dl::Params*, void** handle) {
  said(" create{:x},{}", addr(list), feature);
  *handle = g_create_null ? nullptr : reinterpret_cast<void*>(g_create_handle);
  return g_create_code;
}
u32 evaluate(void* list, const void* handle, const dl::Params*, const void* progress) {
  said(" evaluate{:x},{:x},{}", addr(list), addr(handle), progress == nullptr ? 1 : 0);
  return g_eval;
}
u32 release(void* handle) {
  said(" release{:x}", addr(handle));
  return g_rel;
}

void make_core() {
  for (usize k = 0; k < 2; ++k) {
    const dl::Layout& layout = dl::kLayouts[k];
    g_vtables[k][layout.set_u32] = reinterpret_cast<usize>(&su);
    g_vtables[k][layout.set_f32] = reinterpret_cast<usize>(&sf);
    g_vtables[k][layout.set_d3d12] = reinterpret_cast<usize>(&sr);
    g_vtables[k][layout.set_pointer] = reinterpret_cast<usize>(&sp);
    g_params[k].vtable = g_vtables[k].data();
    g_ngx[k].allocate = alloc;
    g_ngx[k].destroy = des;
    g_ngx[k].create = create;
    g_ngx[k].evaluate = evaluate;
    g_ngx[k].release = release;
    g_ngx[k].layout = layout;
  }
}

// ---- the runtime: made silently (its handle 0xF5C), its destruction says " fsrctx drop"; configure and dispatch say
// the descriptors fsrfg gives them (as the Rust stand-in's fake_configure/fake_dispatch) and answer as drawn.
namespace ffx = larp::gpu::ffx;
namespace fd = larp::gpu::fsrfg::detail;
std::string bits(std::span<const f32> v) {
  std::string s;
  for (usize i = 0; i < v.size(); ++i) s += std::format("{}{:x}", i > 0 ? "," : "", std::bit_cast<u32>(v[i]));
  return s;
}
u32 answer(u32 call) {
  const u32 r = g_ffx_at == call ? g_ffx_code : ffx::kOk;
  said("={:x}", r);
  return r;
}
u32 __cdecl ffx_create(ffx::Context* c, ffx::Header*, const void*) {
  *c = reinterpret_cast<ffx::Context>(usize{0xF5C});
  return ffx::kOk;
}
u32 __cdecl ffx_destroy(ffx::Context*, const void*) {
  said(" fsrctx drop");
  return ffx::kOk;
}
u32 __cdecl ffx_configure(ffx::Context* handle, const ffx::Header* d) {
  const fd::Configure& c = *reinterpret_cast<const fd::Configure*>(d);
  said(" fc{:x} k{:x} n{} sc{} cb{}{}{}{} e{}{}{} h{}:{} f{:x} r{},{},{},{}", addr(*handle), c.header.kind, c.frame,
       addr(c.swap_chain), c.present_callback == nullptr ? 1 : 0, c.present_callback_context == nullptr ? 1 : 0,
       c.generation_callback == nullptr ? 1 : 0, c.generation_callback_context == nullptr ? 1 : 0, c.enabled ? 1 : 0,
       c.allow_async ? 1 : 0, c.only_generated ? 1 : 0, addr(c.hudless.resource), c.hudless.state, c.flags, c.rect[0],
       c.rect[1], c.rect[2], c.rect[3]);
  return answer(1);
}
u32 __cdecl ffx_query(ffx::Context*, ffx::Header*) { return 1; }
u32 __cdecl ffx_dispatch(ffx::Context* handle, const ffx::Header* d) {
  const usize h = addr(*handle);
  if (d->kind == ffx::kDispatchFramegeneration) {
    const fd::Generate& g = *reinterpret_cast<const fd::Generate*>(d);
    std::string outs;
    for (usize i = 0; i < g.outputs.size(); ++i) {
      outs += std::format("{}{}:{}", i > 0 ? "," : "", addr(g.outputs[i].resource), g.outputs[i].state);
    }
    said(" fg{:x} n{} l{} p{}:{} o[{}] c{} rs{} t{} lu{} r{},{},{},{}", h, g.frame, addr(g.list),
         addr(g.picture.resource), g.picture.state, outs, g.count, g.reset ? 1 : 0, g.transfer, bits(g.luminance),
         g.rect[0], g.rect[1], g.rect[2], g.rect[3]);
    return answer(3);
  }
  const fd::Prepare& p = *reinterpret_cast<const fd::Prepare*>(d);
  std::vector<f32> axes;
  for (const std::array<f32, 3>* a : {&p.position, &p.up, &p.right, &p.forward}) axes.insert(axes.end(), a->begin(), a->end());
  const std::array<f32, 2> planes{p.near_plane, p.far_plane};
  said(" fp{:x} k{:x} n{} f{:x} l{} r{}x{} j{} s{} ms{} rs{} pl{} fov{} m{} d{}:{} v{}:{} ax{}", h, d->kind, p.frame,
       p.flags, addr(p.list), p.render[0], p.render[1], bits(p.jitter), bits(p.vectors_scale),
       bits(std::span<const f32>(&p.frame_ms, 1)), p.reset ? 1 : 0, bits(planes), bits(std::span<const f32>(&p.fov, 1)),
       bits(std::span<const f32>(&p.meters, 1)), addr(p.depth.resource), p.depth.state, addr(p.vectors.resource),
       p.vectors.state, bits(axes));
  return answer(2);
}
const ffx::Api g_ffx_api{ffx_create, ffx_destroy, ffx_configure, ffx_query, ffx_dispatch};

ID3D12Device* mv_device() { return reinterpret_cast<ID3D12Device*>(usize{0xDE0}); }

void set_generator_stand_ins() {
  larp::gpu::fsrfg::FsrfgCalls f;
  f.api = [](ffx::Library) -> const ffx::Api* { return &g_ffx_api; };
  f.backend = []() -> std::optional<ffx::BackendDx12> { return ffx::BackendDx12{}; };
  f.provider = [](ffx::Library, ffx::Context*) -> std::optional<std::string> { return std::nullopt; };
  f.resource = [](ID3D12Resource* t, u32 state) {
    ffx::Resource r;
    r.resource = t;
    r.state = state;
    return r;
  };
  f.log = [](int, const std::string&) {};
  larp::gpu::fsrfg::set_fsrfg_calls(f);
  using larp::gpu::host::WinError;
  larp::gpu::mvfg::MvfgCalls m;
  m.env = [](const char*) -> std::optional<std::string> { return std::nullopt; };
  m.log = [](int, const std::string&) {};
  m.clock_ms = []() -> u64 { return 0; };
  // The host's device: said as the Rust stand-in's host() (but while a context is made).
  m.host_device = []() -> ID3D12Device* {
    if (g_mv_quiet) return mv_device();
    if (!g_host) {
      said(" host0");
      return nullptr;
    }
    if (g_mv_host_pending) said("");  // the one asked before: no texture made after it
    g_mv_host_pending = true;
    return mv_device();
  };
  m.serialize_root_signature =
      [](const D3D12_ROOT_SIGNATURE_DESC*) -> std::expected<std::optional<std::vector<u8>>, WinError> {
    return std::optional<std::vector<u8>>(std::vector<u8>{1, 2, 3, 4});
  };
  m.create_root_signature = [](ID3D12Device*, u32, const u8*, usize) -> std::expected<ID3D12RootSignature*, WinError> {
    return reinterpret_cast<ID3D12RootSignature*>((++g_mv_next) << 24);
  };
  m.create_descriptor_heap = [](ID3D12Device*,
                                const D3D12_DESCRIPTOR_HEAP_DESC*) -> std::expected<ID3D12DescriptorHeap*, WinError> {
    return reinterpret_cast<ID3D12DescriptorHeap*>((++g_mv_next) << 24);
  };
  m.heap_cpu_start = [](ID3D12DescriptorHeap*) -> usize { return 0x1000; };
  m.heap_gpu_start = [](ID3D12DescriptorHeap*) -> u64 { return 0x2000; };
  m.increment_size = [](ID3D12Device*, u32) -> u32 { return 32; };
  m.compile = [](std::string_view, const char*, const char*) -> std::expected<std::vector<u8>, WinError> {
    return std::vector<u8>{1, 2, 3, 4};
  };
  m.create_compute_pipeline = [](ID3D12Device*,
                                 const D3D12_COMPUTE_PIPELINE_STATE_DESC*) -> std::expected<ID3D12PipelineState*, WinError> {
    return reinterpret_cast<ID3D12PipelineState*>((++g_mv_next) << 24);
  };
  m.create_committed_resource = [](ID3D12Device*, const D3D12_HEAP_PROPERTIES*, u32, const D3D12_RESOURCE_DESC*, u32,
                                   const D3D12_CLEAR_VALUE*, ID3D12Resource** made) -> std::expected<void, WinError> {
    const usize k = ++g_mv_next;
    g_mv_host_pending = false;  // the host asked for this texture (make_resource): not said
    if (g_mv_mark) g_mv_firsts.push_back(k);
    g_mv_mark = false;
    *made = reinterpret_cast<ID3D12Resource*>(k << 24);
    return {};
  };
  m.hostmem_committed = [](const D3D12_HEAP_PROPERTIES*, ID3D12Resource*) {};
  m.set_residency = [](ID3D12Device*, ID3D12Resource*) {};
  m.resource_desc = [](ID3D12Resource*, D3D12_RESOURCE_DESC* out) { *out = D3D12_RESOURCE_DESC{}; };
  m.create_srv = [](ID3D12Device*, ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, usize) {};
  m.create_uav = [](ID3D12Device*, ID3D12Resource*, ID3D12Resource*, const D3D12_UNORDERED_ACCESS_VIEW_DESC*, usize) {};
  m.set_descriptor_heaps = [](ID3D12GraphicsCommandList*, u32, ID3D12DescriptorHeap* const*) {};
  m.set_compute_root_signature = [](ID3D12GraphicsCommandList*, ID3D12RootSignature*) {};
  m.set_pipeline_state = [](ID3D12GraphicsCommandList*, ID3D12PipelineState*) {};
  m.set_compute_root_constants = [](ID3D12GraphicsCommandList*, u32, u32, const void*, u32) {};
  m.set_compute_root_table = [](ID3D12GraphicsCommandList*, u32, u64) {};
  m.dispatch = [](ID3D12GraphicsCommandList*, u32, u32, u32) {};
  m.resource_barrier = [](ID3D12GraphicsCommandList*, u32, const D3D12_RESOURCE_BARRIER*) {};
  m.copy_resource = [](ID3D12GraphicsCommandList*, ID3D12Resource*, ID3D12Resource*) {};
  m.release = [](void* object) {
    const auto at = std::find(g_mv_firsts.begin(), g_mv_firsts.end(), addr(object) >> 24);
    if (at == g_mv_firsts.end()) return;
    g_mv_firsts.erase(at);
    said(" mvctx drop");
  };
  larp::gpu::mvfg::set_mvfg_calls(m);
}

// A title texture's host copy standing for one: present and the bracket stand-in read only its `texture`.
// HostTexture's constructor asks D3D12 for the texture's description, so the stand-in is storage of its size with
// the texture written where the class keeps it (checked: its first member); made once, never destroyed (as the
// Rust's, forgotten).
const gpu::resource::HostTexture* host_texture(u32 id) {
  static auto* all = new std::map<u32, void*>();
  void*& at = (*all)[id];
  if (at == nullptr) {
    at = ::operator new(sizeof(gpu::resource::HostTexture), std::align_val_t{alignof(gpu::resource::HostTexture)});
    std::memset(at, 0, sizeof(gpu::resource::HostTexture));
    ID3D12Resource* const t = res(id);
    std::memcpy(at, &t, sizeof t);
    const auto* h = static_cast<const gpu::resource::HostTexture*>(at);
    if (static_cast<const void*>(&h->texture) != at || h->texture != t) std::abort();
  }
  return static_cast<const gpu::resource::HostTexture*>(at);
}

void set_calls() {
  fg::DlssfgCalls c;
  c.log = [](int level, const std::string& text) {
    const char* kind = level >= 3 ? "error" : level == 2 ? "warn" : level == 1 ? "info" : "debug";
    said(" {}<{}>", kind, text);
  };
  c.desc = [](ID3D12Resource* texture, D3D12_RESOURCE_DESC* out) {
    said(" gd{}", id_of(texture));
    *out = g_descs[id_of(texture)];
  };
  c.create_texture = [](const D3D12_RESOURCE_DESC* desc,
                        i32 state) -> std::optional<std::expected<ID3D12Resource*, std::string>> {
    said(" host{}", g_host ? 1 : 0);
    if (!g_host) return std::nullopt;
    u32 way = 0;
    if (!g_ccr.empty()) {
      way = g_ccr.front();
      g_ccr.pop_front();
    }
    said(" ccr[{} h1 n0 hf0 s{:x} cv0]{}", desc_text(*desc), state, way);
    if (way == 1) return std::unexpected(std::format("refused 0x8007000E #{}", desc->Width % 7));
    if (way == 2) return static_cast<ID3D12Resource*>(nullptr);
    const u32 id = g_next_id++;
    g_descs[id] = *desc;
    return res(id);
  };
  c.texture_made = [](ID3D12Resource* texture) { said(" hm{}h1 rs{}", id_of(texture), id_of(texture)); };
  c.release = [](ID3D12Resource* texture) { said(" rel{}", id_of(texture)); };
  // Objects of ours (numbered from 1; the swap chain 77) say " ro"; a texture's reference (hudless's, 1000 on, as
  // the Rust's ID3D12Resource) " rel".
  c.release_object = [](void* object) {
    const u32 id = id_of(object);
    if (id >= 1000) {
      said(" rel{}", id);
    } else {
      said(" ro{}", id);
    }
  };
  // Part 3c's.
  c.create_fence = []() -> void* {
    if (fails(kFailFence)) {
      said(" cf!");
      return nullptr;
    }
    const u32 id = obj();
    said(" cf{}", id);
    return ptr(id);
  };
  c.fence_completed = [](void*) -> u64 {
    if (g_fmode == 1) {
      g_done = std::min(g_done + 1, g_sig);
    } else if (g_fmode == 2) {
      g_done = g_sig;
    }
    said(" f{}", g_done);
    return g_done;
  };
  c.add_ref_object = [](void* object) { said(" ar{}", id_of(object)); };
  c.create_allocator = []() -> std::expected<ID3D12CommandAllocator*, std::string> {
    said(" ca0");
    if (std::expected<void, std::string> f = ok_or(kFailAlloc); !f) return std::unexpected(f.error());
    const u32 id = obj();
    said("={}", id);
    return ptr<ID3D12CommandAllocator>(id);
  };
  c.create_list = [](ID3D12CommandAllocator* a) -> std::expected<ID3D12GraphicsCommandList*, std::string> {
    said(" cl0:{}", id_of(a));
    if (std::expected<void, std::string> f = ok_or(kFailList); !f) return std::unexpected(f.error());
    const u32 id = obj();
    said("={}", id);
    return ptr<ID3D12GraphicsCommandList>(id);
  };
  c.close_list = [](ID3D12GraphicsCommandList* l) -> std::expected<void, std::string> {
    said(" lc{}", id_of(l));
    return ok_or(kFailClose);
  };
  c.reset_allocator = [](ID3D12CommandAllocator* a) -> std::expected<void, std::string> {
    said(" aR{}", id_of(a));
    return ok_or(kFailAreset);
  };
  c.reset_list = [](ID3D12GraphicsCommandList* l, ID3D12CommandAllocator* a) -> std::expected<void, std::string> {
    said(" lR{}:{}", id_of(l), id_of(a));
    return ok_or(kFailLreset);
  };
  c.run_own = [](ID3D12GraphicsCommandList* l, void* fence, u64 value) -> fg::RunResult {
    said(" run{}:{}={}", id_of(l), id_of(fence), value);
    if (auto f = ok_or(kFailRun); !f) return {fg::Submission::NotSubmitted, f.error()};
    g_sig = value;
    return {fg::Submission::Tracked, {}};
  };
  c.back_buffer = [](void*) -> std::expected<ID3D12Resource*, std::string> {
    const u32 k = g_back;
    said(" bi{}", k);
    said(" gb{}", k);
    if (std::expected<void, std::string> f = ok_or(kFailBuffer); !f) return std::unexpected(f.error());
    return res(900 + k);
  };
  c.barrier = [](ID3D12GraphicsCommandList* l, ID3D12Resource* rs, i32 before, i32 after) {
    said(" rb{}[{}:{:x}>{:x}]", id_of(l), id_of(rs), before, after);
  };
  c.copy_whole = [](ID3D12GraphicsCommandList* l, ID3D12Resource* to, ID3D12Resource* from) {
    said(" cp{}:{}<{}", id_of(l), id_of(to), id_of(from));
  };
  c.exposure_active = [] {
    const bool v = g_expo;
    said(" ex{}", v ? 1 : 0);
    return v;
  };
  c.aspect_viewport = [](std::array<u32, 2> size) {
    const bool v = g_aspect;
    said(" av{}x{}={}", size[0], size[1], v ? 1 : 0);
    return v;
  };
  c.planes_record = [](ID3D12GraphicsCommandList* l, ID3D12Resource* back, std::array<u32, 2> size, i32 format,
                       ID3D12Resource* plane, i32 viewed, bool blend) {
    said(" pr{}:{}<{} {}x{} f{} v{} b{}", id_of(l), id_of(back), id_of(plane), size[0], size[1], format, viewed,
         blend ? 1 : 0);
  };
  c.overlay_shown = [] {
    const bool v = g_oshown;
    said(" os{}", v ? 1 : 0);
    return v;
  };
  c.overlay_record = [](ID3D12GraphicsCommandList* l, ID3D12Resource* back, i32 format, u32 w,
                        u32 h) -> std::shared_ptr<void> {
    said(" or{}:{} f{} {}x{}", id_of(l), id_of(back), format, w, h);
    if (!g_orec) {
      said("=-");
      return nullptr;
    }
    const u32 id = obj();
    said("=p{}", id);
    return std::shared_ptr<void>(ptr(id), [](void* p) { said(" pan{}", id_of(p)); });
  };
  c.present = [](void* swap_chain, u32 flags) -> i32 {
    const i32 hr = g_hr;
    said(" P{}:0:{:x}={:x}", id_of(swap_chain), flags, static_cast<u32>(hr));
    g_back = (g_back + 1) % 3;
    return hr;
  };
  c.presented = [](i32 result) { said(" pd{:x}", static_cast<u32>(result)); };
  c.card_times = [] {
    const bool v = g_times;
    said(" tm{}", v ? 1 : 0);
    return v;
  };
  c.zones_begin = [](gpu::cardzones::OwnerLanded& z, ID3D12GraphicsCommandList* l, const char* name) {
    said(" zb{}:{}[{}]", zone(z), id_of(l), name);
  };
  c.zones_close = [](gpu::cardzones::OwnerLanded& z, ID3D12GraphicsCommandList* l) {
    said(" zc{}:{}", zone(z), id_of(l));
  };
  c.zones_not_sent = [](gpu::cardzones::OwnerLanded& z) { said(" zn{}", zone(z)); };
  c.zones_landed = [](gpu::cardzones::OwnerLanded& z) { said(" zl{}", zone(z)); };
  c.now = [] { return fg::Instant(fg::Nanos(static_cast<i64>(g_clock))); };
  c.sleep = [](std::chrono::nanoseconds d) {
    said(" zz{}", d.count() / 1000);
    g_clock += 10'000'000;
  };
  // Part 3d1's.
  c.start_pacer = [] { said(" spawn[larp-frame-pacer]"); };
  c.frame_thread = [] { said(" ft"); };
  c.has_host = [] {
    said(" host{}", g_host ? 1 : 0);
    return g_host;
  };
  // f1's (mfg, slfg, the upscaler, env, i18n): as the Rust's head_f1 stand-ins.
  c.effective_max_generated = [](u32 raw) {
    said(" emg{}={}", raw, raw);
    return raw;
  };
  c.mfg_status_note = []() -> std::optional<std::string> {
    said(" note0");
    return std::nullopt;
  };
  c.slfg_status = []() -> std::optional<std::string> {
    said(" slfg0");
    return std::nullopt;
  };
  c.upscaler_on = [] {
    said(" on0");
    return false;
  };
  c.env = [](const char* name) -> std::optional<std::string> {
    said(" env{}={}", name, g_env ? *g_env : std::string("-"));
    return g_env;
  };
  c.i18n_text = [](std::string_view key) { return std::format("<{}>", key); };
  c.i18n_format = [](std::string_view key, std::span<const std::string> args) {
    std::string s = std::format("<{}", key);
    for (const std::string& a : args) s += std::format("|{}", a);
    s += '>';
    return s;
  };
  c.dlssg_version = [] {
    said(" dv");
    return std::string("the nvngx_dlssg.dll loaded is version 3.10.0.0");
  };
  // Part 3b's (f3b's stand-ins: NGX's core, the host's video memory, the generators' making).
  c.ngx = []() -> const dl::Ngx* {
    const u32 k = g_ngx_k;
    said(" ngx{}", k);
    return k == 0 ? nullptr : &g_ngx[k - 1];
  };
  c.model_folder_named = [] {
    said(" mf{}", g_model ? 1 : 0);
    return g_model;
  };
  c.unlock_loaded_providers = [] { said(" unlock"); };
  c.log_video_memory = [](const char* when) {
    const bool h = g_host;
    said(" host{}", h ? 1 : 0);
    if (h) said(" vm[{}]", when);
  };
  c.fsrfg_make = [](ffx::Library library, std::array<u32, 2> size, i32 format, std::array<u32, 2> render,
                    u32 flags) -> std::expected<larp::gpu::fsrfg::Context, std::string> {
    const u32 k = g_fsrmk;
    const u32 lib = static_cast<u32>(library);
    said(" fsrmake{} {}x{} f{} r{}x{} fl{:x} ={}", lib, size[0], size[1], format, render[0], render[1], flags, k);
    if (k == 0) return std::unexpected(std::format("no context {}", lib));
    // A real context, made through the silent stand-in runtime.
    std::expected<larp::gpu::fsrfg::Context, std::string> made =
        larp::gpu::fsrfg::Context::make(library, size, format, render, flags);
    if (!made) return std::unexpected("stand-in runtime: " + made.error());
    larp::gpu::fsrfg::Context context = std::move(*made);
    context.provider = std::format("fsr 3.1.{}", k);
    context.memory = memory_of(k);
    return context;
  };
  c.mvfg_make = [](std::array<u32, 2> size, i32 format,
                   std::array<u32, 2> render) -> std::expected<larp::gpu::mvfg::Context, std::string> {
    const u32 k = g_mvmk;
    said(" mvmake {}x{} f{} r{}x{} ={}", size[0], size[1], format, render[0], render[1], k);
    if (k == 0) return std::unexpected(std::string("no shaders"));
    // A real context, made through the silent stand-in D3D12 calls (its first texture's release says " mvctx drop").
    g_mv_mark = true;
    g_mv_quiet = true;
    std::expected<larp::gpu::mvfg::Context, std::string> made = larp::gpu::mvfg::Context::make(size, format, render);
    g_mv_quiet = false;
    if (!made) return std::unexpected("stand-in D3D12: " + made.error());
    larp::gpu::mvfg::Context context = std::move(*made);
    context.memory = memory_of(k);
    return context;
  };
  // Part 3d2's.
  c.hudless_presented = [](ID3D12Resource* shown) -> ID3D12Resource* {
    said(" hp{}", id_of(shown));
    if (g_hud == 0) {
      said("=-");
      return nullptr;
    }
    const u32 id = g_next_id++;
    said("={}", id);
    g_descs[id] = g_hud_desc;
    return res(id);
  };
  c.bracket = [](const gpu::resource::HostTexture& t,
                 u32 access) -> std::pair<std::vector<gpu::barriers::Texture>, std::vector<gpu::barriers::Texture>> {
    said(" bk{}:{:x}", id_of(t.texture), access);
    gpu::barriers::Texture read{};
    read.resource = t.texture;
    read.access = {0, access};
    gpu::barriers::Texture unread{};
    unread.resource = t.texture;
    unread.access = {access, 0};
    return {{read}, {unread}};
  };
  c.record_textures = [](ID3D12GraphicsCommandList* l, std::span<const gpu::barriers::Texture> b) {
    said(" rt{}", id_of(l));
    for (const gpu::barriers::Texture& x : b) said("[{}:{:x}>{:x}]", id_of(x.resource), x.access[0], x.access[1]);
  };
  c.barriers = [](ID3D12GraphicsCommandList* l, std::span<const fg::Transition> b) {
    said(" rb{}", id_of(l));
    for (const fg::Transition& x : b) said("[{}:{:x}>{:x}]", id_of(x.resource), x.before, x.after);
  };
  c.zones_mark = [](gpu::cardzones::OwnerLanded& z, ID3D12GraphicsCommandList* l, const char* name) {
    said(" zm{}:{}[{}]", zone(z), id_of(l), name);
  };
  c.frames_generated = [] { said(" fgen"); };
  fg::set_dlssfg_calls(c);
}

template <class T>
T pick(u32 k, std::span<const T> of) {
  return of[k];
}

i64 nanos_of(fg::Instant t) { return std::max<i64>(0, t.time_since_epoch().count()); }

// Inputs of a dispatch, drawn (as the Rust driver's submitted()).
// `sure`: a camera of the dispatch.
fg::Inputs submitted(std::array<u32, 2> size, bool sure) {
  const u32 d = g_next_id++;
  const u32 v = g_next_id++;
  said(" mk{},{}", d, v);
  auto copies = std::make_shared<fg::InputCopies>();
  copies->depth = res(d);
  copies->vectors = res(v);
  g_descs[d] = D3D12_RESOURCE_DESC{};  // the Rust's: a default description
  g_descs[v] = D3D12_RESOURCE_DESC{};
  const u32 rk = r(3);
  const u32 mul = pick<u32>(rk, std::array<u32, 3>{1, 2, 2});
  const std::array<u32, 2> render{size[0] * mul / 3, size[1] * mul / 3};
  const u32 vb = r(5);
  const std::array<u32, 2> vectors_size = vb == 0 ? std::array<u32, 2>{render[0] + 16, render[1]} : render;
  // This fixture exercises presentation of valid frame inputs. Match the mock
  // copies to their active regions, including the extra motion-vector columns.
  copies->made_for = {fg::TextureKey{render[0], render[1], 10},
                      fg::TextureKey{vectors_size[0], vectors_size[1], 10}};
  using F2 = std::array<f32, 2>;
  const u32 vs = r(3);
  const F2 vectors_scale = pick<F2>(vs, std::array<F2, 3>{F2{0.0f, 0.0f}, F2{1.0f, 1.0f}, F2{-0.5f, 0.25f}});
  const u32 jk = r(3);
  const F2 jitter = pick<F2>(jk, std::array<F2, 3>{F2{0.0f, 0.0f}, F2{0.25f, -0.375f}, F2{-0.5f, 0.125f}});
  const u32 rs = r(4);
  const u32 pk = r(3);
  const F2 planes = pick<F2>(pk, std::array<F2, 3>{F2{0.1f, 1000.0f}, F2{1000.0f, 0.1f}, F2{0.5f, 250.0f}});
  const u32 fk = r(3);
  const f32 fov_degrees = pick<f32>(fk, std::array<f32, 3>{60.0f, 75.0f, 90.0f});
  const u32 fm0 = r(5);
  const u32 fm = sure ? fm0 | 1 : fm0;
  // The field of view the dispatch says (radians): the camera's (Rust's f64::to_radians), or another.
  const f32 fov = fm == 0 ? 1.25f : static_cast<f32>(static_cast<f64>(fov_degrees) * (std::numbers::pi / 180.0));
  const u32 di = r(2);
  const u32 vj = r(2);
  const u32 vo = r(2);
  const u32 ck0 = r(5);
  const u32 ck = sure ? std::max(ck0, 2u) : ck0;
  std::optional<fg::Camera> camera;
  if (ck != 0) {
    using CS = std::pair<f32, f32>;
    const u32 ak = r(4);
    const auto [c, s] = pick<CS>(ak, std::array<CS, 4>{CS{1.0f, 0.0f}, CS{0.0f, 1.0f}, CS{0.6f, 0.8f}, CS{-0.8f, 0.6f}});
    using F3 = std::array<f32, 3>;
    const u32 tk = r(3);
    const F3 at = pick<F3>(tk, std::array<F3, 3>{F3{0.0f, 0.0f, 0.0f}, F3{10.5f, -2.0f, 3.25f}, F3{100.0f, 5.0f, -7.5f}});
    // 1: axes not of length one.
    const f32 stretch = ck == 1 ? 2.0f : 1.0f;
    const u32 ck20 = r(6);
    const u32 ck2 = sure ? ck20 | 1 : ck20;
    const f32 near_plane = ck2 == 0 ? 0.2f : std::min(planes[0], planes[1]);
    const f32 far_plane = ck2 == 0 ? 1000.0f : std::max(planes[0], planes[1]);
    fg::Camera m;
    m.matrix = {{{c * stretch, 0.0f, -s, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {s, 0.0f, c, 0.0f}, {at[0], at[1], at[2], 1.0f}}};
    m.near_plane = near_plane;
    m.far_plane = far_plane;
    m.fov_degrees = fov_degrees;
    m.aspect = 1.7777778f;
    camera = m;
  }
  said(" in{}{}{}{}{}{}{}{}{}{}{}{}", rk, vb, vs, jk, rs, pk, fk, fm, di, vj, vo, ck);
  fg::Inputs i;
  i.copies = std::move(copies);
  i.render = render;
  i.vectors_size = vectors_size;
  i.vectors_scale = vectors_scale;
  i.jitter = jitter;
  i.reset = rs == 0;
  i.planes = planes;
  i.fov = fov;
  i.depth_inverted = di == 1;
  i.vectors_jittered = vj == 1;
  i.vectors_at_output = vo == 1;
  i.camera = camera;
  return i;
}

void state() {
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  {
    std::lock_guard held(s.lock);
    if (!s.presenting) {
      said(" | -");
    } else {
      const fg::Presenting& p = *s.presenting;
      std::string lists;
      for (usize i = 0; i < p.lists.size(); ++i) lists += std::format("{}{}", i > 0 ? "," : "", p.lists[i].sent);
      std::string retiring;
      for (usize i = 0; i < p.retiring.size(); ++i) {
        retiring += std::format("{}{}", i > 0 ? "," : "", p.retiring[i].first);
      }
      std::string pics = "-";
      if (p.pictures) {
        const fg::Pictures& x = *p.pictures;
        pics = std::format("{}x{}f{}n{}k{}", x.made_for.width, x.made_for.height, x.made_for.format, x.generated.size(),
                           id_of(x.kept));
      }
      std::string waits;
      for (usize i = 0; i < p.waiting.size(); ++i) {
        const i64 ns = nanos_of(p.waiting[i].first);
        const fg::Shown& w = p.waiting[i].second;
        waits += i > 0 ? "," : "";
        waits += w.kept ? std::format("k{}", ns) : std::format("g{}@{}", w.generated, ns);
      }
      const std::string anchor =
          p.anchor ? std::format("{}@{}", p.anchor->first, nanos_of(p.anchor->second)) : std::string("-");
      std::string feature = "-";
      if (p.feature) {
        const fg::Made& m = p.feature->made_for;
        feature = std::format("{}:{}x{}f{}r{}x{}fl{:x}", fg::index(m.generator), m.picture.width, m.picture.height,
                              m.picture.format, m.render[0], m.render[1], m.flags);
      }
      const std::string refused =
          p.refused ? std::format("{}:{}x{}", fg::index(p.refused->generator), p.refused->picture.width,
                                  p.refused->picture.height)
                    : std::string("-");
      said(" | s{} l[{}] r[{}] w[{}] a{} p{} n{}f{}e{} st{} iv{} ft{} rf{}", p.sent, lists, retiring, waits, anchor, pics,
           p.anew ? 1 : 0, p.failures, p.earlier ? 1 : 0, p.step.count(), p.interval.count(), feature, refused);
    }
  }
  fg::detail::InputState& in = fg::detail::inputs_state();
  std::string su = "-";
  {
    std::lock_guard held(in.submitted_lock);
    if (in.submitted) su = std::format("{}", id_of(in.submitted->copies->depth));
  }
  const fg::detail::State& st = fg::detail::state();
  std::string failed, generated, features, gave;
  for (usize g = 0; g < 4; ++g) {
    const char* comma = g > 0 ? "," : "";
    failed += std::format("{}{}", comma, s.failed[g].load());
    generated += std::format("{}{}", comma, s.generated[g].load());
    features += std::format("{}{}", comma, fg::features_made(fg::kAllGenerators[g]) - g_features_base[g]);
    gave += std::format("{}{}", comma, st.gave_up[g].get() != nullptr ? 1 : 0);
  }
  said(" ge{} ru{} su{} T{} NI{} NC{} SA{} RS{} P{} L{} D{} F[{}] G[{}] FT[{}] gu[{}]", st.generated_each.load(),
       st.running.load(), su, s.title_frames.load(), s.no_inputs.load(), s.no_camera.load(), s.stepped_aside.load(),
       s.resets.load(), s.presented.load(), s.late.load(), s.dropped.load(), failed, generated, features, gave);
}

// Forgets the numbers of lists no longer the presenting side's (let go with it).
void prune_zones() {
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  std::set<const gpu::cardzones::OwnerLanded*> live;
  if (s.presenting) {
    for (const fg::OwnList& l : s.presenting->lists) live.insert(l.zones.get());
  }
  std::erase_if(g_zones, [&](const auto& e) { return !live.contains(e.first); });
}

bool fake_wait(std::unique_lock<std::mutex>&, std::optional<fg::Nanos> at_most) {
  if (!at_most) {
    said(" W- stop");
    g_stopped = true;
    return false;
  }
  said(" W{}", std::chrono::duration_cast<std::chrono::microseconds>(*at_most).count());
  if (g_budget == 0) {
    said(" stop");
    g_stopped = true;
    return false;
  }
  --g_budget;
  const u32 how = r(3);
  const u64 d = static_cast<u64>(at_most->count());
  g_clock += how == 0 ? d : how == 1 ? d / 2 : 0;
  said("+{}", how);
  return true;
}

void one_case() {
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  fg::detail::InputState& in = fg::detail::inputs_state();
  fg::detail::State& st = fg::detail::state();
  const u32 h = r(8);
  g_host = h != 0;
  const u32 tm = r(2);
  g_times = tm == 1;
  const u32 te = r(2);
  gpu::host::g_tearing.store(te == 1);
  const u32 ag = r(5);
  st.asked_generator.store(ag);
  const u32 ak = r(5);
  st.asked.store(ak);
  std::string offered;
  for (usize g = 0; g < 4; ++g) {
    const u32 o = r(4);
    if (o == 1) {
      st.offered[g].set(std::unexpected(std::string("not there")));
    } else if (o >= 2) {
      st.offered[g].set(o - 1);
    }
    offered += std::format("{}", o);
  }
  const u32 nk = r(3);
  g_ngx_k = nk;
  const u32 fk = r(3);
  g_fsrmk = fk;
  const u32 mk = r(3);
  g_mvmk = mk;
  const u32 md = r(2);
  g_model = md == 1;
  const u32 pe = r(3);
  g_env = pe == 0 ? std::nullopt : pe == 1 ? std::optional<std::string>("0") : std::optional<std::string>(" 1");
  const u32 ws = r(3);
  const u32 wf = r(3);
  const std::array<u32, 2> size = {pick<u32>(ws, std::array<u32, 3>{1920, 1280, 64}),
                                   pick<u32>(ws, std::array<u32, 3>{1080, 720, 64})};
  const i32 format = static_cast<i32>(pick<u32>(wf, std::array<u32, 3>{28, 87, 10}));
  said(" h{} tm{} te{} ag{} ak{} of{} nk{} fk{} mk{} md{} pe{} ws{} wf{}", h, tm, te, ag, ak, offered, nk, fk, mk, md, pe,
       ws, wf);
  // The title's textures as the Rust's title_texture makes them: the shown ones (501..) of the window's size and
  // format, the planes over them (511..) of its size in format 28; nothing else of their descriptions set.
  for (u32 k = 0; k < 3; ++k) {
    D3D12_RESOURCE_DESC d{};
    d.Width = u64{size[0]};
    d.Height = size[1];
    d.Format = static_cast<DXGI_FORMAT>(format);
    g_descs[501 + k] = d;
  }
  for (u32 k = 0; k < 2; ++k) {
    D3D12_RESOURCE_DESC d{};
    d.Width = u64{size[0]};
    d.Height = size[1];
    d.Format = static_cast<DXGI_FORMAT>(28);
    g_descs[511 + k] = d;
  }
  void* const sc = ptr(77);
  // 0: every generation fails (NGX's evaluation, the runtime's call drawn), the inputs always there: a generator
  // given up after failures in a row.
  const u32 sk = r(4);
  const u32 ops = sk == 0 ? r(6) + 12 : r(10) + 1;
  said(" sk{}", sk);
  for (u32 op = 0; op < ops; ++op) {
    const u32 k0 = r(8);
    const u32 k = sk == 0 ? k0 % 6 : k0;
    const u32 fz = r(4);
    const u32 fb = r(8);
    const u32 fails_now = fz == 0 ? 1u << fb : 0u;
    g_fails = fails_now;
    const u32 fm = r(3);
    g_fmode = fm;
    const u32 adv = r(40);
    g_clock += u64{adv} * 1'000'000 + 333;
    const u32 ex = r(4);
    g_expo = ex == 0;
    const u32 av = r(4);
    g_aspect = av == 0;
    const u32 os = r(3);
    g_oshown = os == 0;
    const u32 orr = r(2);
    g_orec = orr == 1;
    const u32 hr = r(5);
    g_hr = hr == 0 ? static_cast<i32>(0x887A'0001u) : 0;
    said("\n o{} f{:x} m{} t{} x{}{}{}{}{}:", k, fails_now, fm, adv, ex, av, os, orr, hr);
    if (k <= 5) {
      const u32 si = r(3);
      const u32 nov = r(3);
      const u32 pl = r(8);
      const u32 wk = r(5);
      const std::array<u32, 2> window = wk == 0 ? std::array<u32, 2>{size[0] / 2, size[1] / 2} : size;
      const u32 hud = r(3);
      g_hud = hud;
      D3D12_RESOURCE_DESC hd{};
      hd.Width = hud == 1 ? u64{size[0]} : 64;
      hd.Height = size[1];
      hd.Format = static_cast<DXGI_FORMAT>(format);
      g_hud_desc = hd;
      const u32 fs = r(6);
      const u32 fc = r(3);
      g_ffx_at = sk == 0 ? fs % 3 + 1 : fs < 4 ? fs : 0;
      g_ffx_code = 0x8000'0001u + fc;
      const u32 ev = r(6);
      g_eval = ev == 0 || sk == 0 ? 0xBAD0'0005u : 1u;
      const u32 cr = r(8);
      g_create_code = cr == 0 ? 0xBAD0'0002u : 1u;
      g_create_null = false;
      g_create_handle = 0x5A0;
      const u32 su = r(5);
      said(" present{}{}{}{}{} ffx{}{} ev{} cr{} su{}", si, nov, pl, wk, hud, fs, fc, ev, cr, su);
      if (su != 0 || sk == 0) {
        fg::Inputs made = submitted(size, sk == 0);
        std::lock_guard held(in.submitted_lock);
        in.submitted = std::move(made);
      }
      std::vector<fg::Over> over;
      for (u32 i = 0; i < nov; ++i) over.emplace_back(host_texture(511 + i), 28);
      const bool shown = fg::present(sc, *host_texture(501 + si), over, size, window, format, pl == 0 && sk != 0);
      said(" ={}", shown ? 1 : 0);
    } else if (k == 6) {
      said(" forget");
      fg::forget_inputs();
    } else {
      const u32 b = r(6);
      g_budget = b;
      g_stopped = false;
      said(" pacer{}", b);
      fg::pacer(fake_wait);
      said(" pz{}", g_stopped ? 1 : 0);
    }
    g_ccr.clear();
    g_fails = 0;
    prune_zones();
    state();
  }
  said("\n drop");
  {
    std::lock_guard held(s.lock);
    s.presenting.reset();
  }
  said(" inputs");
  while (!in.pending.empty()) in.pending.erase(in.pending.begin());
  {
    std::lock_guard held(in.submitted_lock);
    in.submitted.reset();
  }
  in.copies.reset();
  said(" end");
}

void run(u32 n) {
  make_core();
  set_calls();
  set_generator_stand_ins();
  for (u32 c = 0; c < n; ++c) {
    g_mix.s = 0x5eed'f3d2ull ^ (u64{c} << 20);
    fg::detail::reset_for_tests();
    fg::detail::reset_presenting_for_tests();
    fg::detail::inputs_state().pending_any.store(false);
    fg::detail::inputs_state().texture_said.store(false);
    for (usize g = 0; g < 4; ++g) g_features_base[g] = fg::features_made(fg::kAllGenerators[g]);
    g_env.reset();
    g_next_id = 1000;
    g_descs.clear();
    g_mv_host_pending = false;
    g_ccr.clear();
    g_next_obj = 1;
    g_fails = 0;
    g_done = 0;
    g_sig = 0;
    g_fmode = 0;
    g_zones.clear();
    g_zone_next = 0;
    g_back = 0;
    g_clock = 0;
    g_budget = 0;
    g_stopped = false;
    g_hud = 0;
    g_ffx_at = 0;
    g_ffx_code = 0;
    g_eval = 1;
    g_create_code = 1;
    g_create_null = false;
    g_create_handle = 0x5A0;
    said("c{}:", c);
    one_case();
    g_out += '\n';
    std::fwrite(g_out.data(), 1, g_out.size(), stdout);
    g_out.clear();
  }
  std::fflush(stdout);
}

}  // namespace

int gpu_dlssfg_present_run(int argc, char** argv) {
  if (argc < 3 || std::string_view(argv[1]) != "gpu-dlssfg-present") return -1;
  run(static_cast<u32>(std::strtoul(argv[2], nullptr, 10)));
  return 0;
}
