#include "larp/gpu/texheap.h"

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>

#include <algorithm>
#include <atomic>
#include <format>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <vector>

#pragma warning(push, 0)
#include "D3D12MemAlloc.h"
#pragma warning(pop)

#include "larp/core/log.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::texheap {
bool packed() noexcept {
  static const bool enabled = [] {
    char value[2]{};
    return GetEnvironmentVariableA("LARP_TEXTURE_PACK", value, sizeof value) == 1 && value[0] == '1';
  }();
  return enabled;
}

namespace {

constexpr std::string_view kModule = "larp_gpu::texheap";

TexheapHooks g_hooks;
neo::Switch g_compact_switch{0};

// --- The layer's use of the allocator (the release's d3d12ma/shim.cpp) ---

// The key of a texture's piece in its private data: the piece goes back to
// the allocator when the host destroys the texture, whoever held it last.
constexpr GUID kPiece = {0x5c2e8e1b, 0x93f4, 0x4b0c, {0xa6, 0xd1, 0x3e, 0x7f, 0x0b, 0x2a, 0x9c, 0x44}};

// Use the same block size for pool creation and budget checks. Keeping
// 48 MiB in the main pools avoids a dedicated heap for every 36 MiB image.
enum class Layout { Default, Compact, Shared };

Layout layout() noexcept {
  static const Layout chosen = [] {
    char value[8]{};
    const DWORD count = GetEnvironmentVariableA("LARP_COMPACT_TEXHEAPS", value, sizeof value);
    if (count == 1 && value[0] == '1') return Layout::Compact;
    if (count == 6 && std::string_view(value, count) == "shared") return Layout::Shared;
    return Layout::Default;
  }();
  return chosen;
}

bool compact_heaps() noexcept { return layout() != Layout::Default; }

u64 pool_bytes(int pool, u64 normal) noexcept {
  return pool >= 2 && (compact_heaps() || packed()) ? kPackedBlock : normal;
}

constexpr bool share_targets(Layout requested, D3D12_RESOURCE_HEAP_TIER tier) {
  return requested == Layout::Shared && tier >= D3D12_RESOURCE_HEAP_TIER_2;
}

constexpr int select_pool(bool target, bool small_alignment, bool shared, bool pack, u64 size) {
  if (target) return shared ? 0 : 1;
  if (small_alignment) return 2;
  return pack && size <= kPackedBlock / 2 ? 3 : 0;
}

static_assert(!share_targets(Layout::Shared, D3D12_RESOURCE_HEAP_TIER_1));
static_assert(!share_targets(Layout::Compact, D3D12_RESOURCE_HEAP_TIER_2));
static_assert(!share_targets(Layout::Default, D3D12_RESOURCE_HEAP_TIER_2));
static_assert(share_targets(Layout::Shared, D3D12_RESOURCE_HEAP_TIER_2));
static_assert(select_pool(true, false, true, true, 65536) == 0);
static_assert(select_pool(true, false, false, true, 65536) == 1);
static_assert(select_pool(false, true, true, true, 4096) == 2);
static_assert(select_pool(false, false, true, true, kPackedBlock / 2) == 3);
static_assert(select_pool(false, false, true, true, kPackedBlock / 2 + 1) == 0);

struct Heaps {
  D3D12MA::Allocator* allocator = nullptr;
  // [0] textures that are no targets, [1] targets, [2] textures placed on
  // 4 KiB (no targets), [3] optional ordinary textures through 4 MiB.
  D3D12MA::Pool* pools[4] = {};
  u64 block = 0;
  bool shared = false;
  std::mutex lock;
  struct Held {
    u64 taken = 0;
    u64 block = 0;
    int pool = 0;
  };
  std::unordered_map<ID3D12Heap*, Held> taken;
};

u64 pool_block_bytes(const Heaps* heaps, int pool) noexcept {
  return pool_bytes(pool, heaps->block);
}

struct Piece final : IUnknown {
  std::atomic<ULONG> refs{1};
  Heaps* heaps = nullptr;
  D3D12MA::Allocation* allocation = nullptr;
  ID3D12Heap* heap = nullptr;
  u64 size = 0;
  int pool = -1;

  Piece(Heaps* h, D3D12MA::Allocation* a, int p) noexcept
      : heaps(h), allocation(a), heap(a->GetHeap()), size(a->GetSize()), pool(p) {
    if (pool >= 0 && heap != nullptr) {
      const std::lock_guard g(heaps->lock);
      Heaps::Held& held = heaps->taken[heap];
      held.taken += size;
      held.block = pool_block_bytes(heaps, pool);
      held.pool = pool;
    }
  }

  HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override {
    if (out == nullptr) return E_POINTER;
    if (IsEqualIID(riid, IID_IUnknown)) {
      *out = static_cast<IUnknown*>(this);
      AddRef();
      return S_OK;
    }
    *out = nullptr;
    return E_NOINTERFACE;
  }

  ULONG STDMETHODCALLTYPE AddRef() override { return refs.fetch_add(1, std::memory_order_relaxed) + 1; }

  ULONG STDMETHODCALLTYPE Release() override {
    const ULONG left = refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (left == 0) {
      if (pool >= 0 && heap != nullptr) {
        const std::lock_guard g(heaps->lock);
        const auto it = heaps->taken.find(heap);
        if (it != heaps->taken.end()) {
          it->second.taken -= std::min(it->second.taken, size);
          if (it->second.taken == 0) heaps->taken.erase(it);
        }
      }
      allocation->Release();
      delete this;
    }
    return left;
  }
};

Piece* piece_of(ID3D12Resource* texture) noexcept {
  if (texture == nullptr) return nullptr;
  IUnknown* held = nullptr;
  UINT size = sizeof(held);
  if (FAILED(texture->GetPrivateData(kPiece, &size, &held)) || size != sizeof(held) || held == nullptr) {
    return nullptr;
  }
  return static_cast<Piece*>(held);
}

constexpr D3D12_HEAP_FLAGS holds(bool target) noexcept {
  return target ? D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES : D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
}

constexpr D3D12_RESOURCE_FLAGS kTargetFlags =
    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

// The allocator and its pools of heaps of `block` bytes.
HRESULT create(ID3D12Device* device, IDXGIAdapter* adapter, u64 block, Heaps** heaps) {
  *heaps = nullptr;
  D3D12MA::ALLOCATOR_DESC desc = {};
  desc.pDevice = device;
  desc.pAdapter = adapter;
  // A heap is not zeroed at its making: a piece holds what the texture
  // before it held anyway.
  desc.Flags = D3D12MA::ALLOCATOR_FLAG_DEFAULT_POOLS_NOT_ZEROED;
  auto* made = new Heaps();
  made->block = block;
  HRESULT hr = D3D12MA::CreateAllocator(&desc, &made->allocator);
  if (FAILED(hr)) {
    delete made;
    return hr;
  }
  // Tier 1 forbids targets and ordinary textures in the same heap.
  made->shared = share_targets(layout(), made->allocator->GetD3D12Options().ResourceHeapTier);
  for (int i = 0; SUCCEEDED(hr) && i < (packed() ? 4 : 3); ++i) {
    if (made->shared && i == 1) continue;
    D3D12MA::POOL_DESC pool = {};
    pool.HeapProperties.Type = D3D12_HEAP_TYPE_DEFAULT;
    const auto flags = made->shared && i == 0 ? D3D12_HEAP_FLAG_ALLOW_ALL_BUFFERS_AND_TEXTURES : holds(i == 1);
    pool.HeapFlags = flags | D3D12MA_RECOMMENDED_HEAP_FLAGS;
    pool.BlockSize = pool_bytes(i, block);
    hr = made->allocator->CreatePool(&pool, &made->pools[i]);
  }
  if (FAILED(hr)) {
    for (D3D12MA::Pool* pool : made->pools)
      if (pool != nullptr) pool->Release();
    if (made->allocator != nullptr) made->allocator->Release();
    delete made;
    return hr;
  }
  *heaps = made;
  return S_OK;
}

// The most a texture takes at the default alignment for the small alignment
// to be asked for it. The host allows 4 KiB for a texture whose most
// detailed level is 64 KiB at most, and such a texture with all its levels
// takes under 128 KiB; the device says whether one asked is allowed.
constexpr u64 kSmallMost = u64{128} << 10;

// What `desc` takes placed on 4 KiB, where that is allowed and is less than
// `whole` (what it takes at the default alignment): `desc` then names that
// alignment, as the placed texture's description must. Not for a target nor
// a texture of several samples. A host that cannot place on 4 KiB answers
// with the default alignment, with a larger size, or with no size: each
// leaves `desc` as it was.
bool on_4k(ID3D12Device* device, D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_ALLOCATION_INFO* whole) {
  if (whole->SizeInBytes > kSmallMost || desc->Alignment != 0 || desc->SampleDesc.Count != 1 ||
      desc->Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
      (desc->Flags & kTargetFlags) != 0)
    return false;
  desc->Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
  const D3D12_RESOURCE_ALLOCATION_INFO on = device->GetResourceAllocationInfo(0, 1, desc);
  if (on.SizeInBytes != UINT64_MAX && on.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT &&
      on.SizeInBytes < whole->SizeInBytes) {
    *whole = on;
    return true;
  }
  desc->Alignment = 0;
  return false;
}

HRESULT made_at_piece(ID3D12Device* device, Piece* piece, const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                      ID3D12Resource** texture) {
  *texture = nullptr;
  HRESULT hr = device->CreatePlacedResource(piece->heap, piece->allocation->GetOffset(), desc, state, nullptr,
                                            __uuidof(ID3D12Resource), reinterpret_cast<void**>(texture));
  if (SUCCEEDED(hr)) hr = (*texture)->SetPrivateDataInterface(kPiece, piece);
  detail::finish_placement(*texture, piece, SUCCEEDED(hr));
  return hr;
}

// A texture of `desc` in `state`, placed in a piece of `info`'s size and
// alignment (what the device answered for `desc`) of a heap, of the pool of
// the textures on 4 KiB with `on_small`; `how` as place_texture's, without
// the 4.
HRESULT place(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* desc,
              const D3D12_RESOURCE_ALLOCATION_INFO* info, bool on_small, D3D12_RESOURCE_STATES state,
              ID3D12Resource** texture, u32* how) {
  *texture = nullptr;
  *how = 0;
  const bool target = (desc->Flags & kTargetFlags) != 0;
  D3D12MA::Allocation* allocation = nullptr;
  HRESULT hr;
  int pool = -1;
  if (info->SizeInBytes > heaps->block) {
    D3D12MA::ALLOCATION_DESC own = {};
    own.HeapType = D3D12_HEAP_TYPE_DEFAULT;
    own.ExtraHeapFlags = holds(target);
    own.Flags = D3D12MA::ALLOCATION_FLAG_COMMITTED;
    hr = heaps->allocator->AllocateMemory(&own, info, &allocation);
    *how = 2;
  } else {
    D3D12MA::ALLOCATION_DESC in = {};
    pool = select_pool(target, on_small, heaps->shared, packed(), info->SizeInBytes);
    in.CustomPool = heaps->pools[pool];
    const bool grow = cardmem::may_grow(pool_bytes(pool, heaps->block));
    const auto strategy = compact_heaps() && !heaps->shared
                              ? D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY
                              : D3D12MA::ALLOCATION_FLAG_NONE;
    in.Flags = grow ? strategy : static_cast<D3D12MA::ALLOCATION_FLAGS>(
                                    strategy | D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE);
    hr = heaps->allocator->AllocateMemory(&in, info, &allocation);
    if (FAILED(hr) && !grow) {
      in.Flags = strategy;
      hr = heaps->allocator->AllocateMemory(&in, info, &allocation);
      *how = 1;
    }
  }
  if (FAILED(hr)) return hr;
  return made_at_piece(device, new Piece(heaps, allocation, pool), desc, state, texture);
}

// A texture of `asked` in `state`, placed in a piece of a heap; `bytes` is
// the piece's size. With budget room its pool may make a heap for it; without, it
// is placed in the heaps there are, and only where none has room is a heap
// made all the same (`how` 1: the texture is needed). A texture larger than
// a heap gets a heap of its own (`how` 2). `how` has 4 added for a texture
// placed on 4 KiB, and `saved` is what that took less than the default
// alignment would have. A texture the device said it places on 4 KiB and
// then does not is placed at the default alignment.
HRESULT place_texture(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                      D3D12_RESOURCE_STATES state, ID3D12Resource** texture, u64* bytes, u32* how,
                      u64* saved) {
  *texture = nullptr;
  *how = 0;
  *saved = 0;
  D3D12_RESOURCE_DESC desc = *asked;
  const D3D12_RESOURCE_ALLOCATION_INFO whole = device->GetResourceAllocationInfo(0, 1, &desc);
  if (whole.SizeInBytes == UINT64_MAX) return E_INVALIDARG;
  D3D12_RESOURCE_ALLOCATION_INFO info = whole;
  if (on_4k(device, &desc, &info)) {
    *bytes = info.SizeInBytes;
    if (SUCCEEDED(place(heaps, device, &desc, &info, true, state, texture, how))) {
      *how += 4;
      *saved = whole.SizeInBytes - info.SizeInBytes;
      return S_OK;
    }
    desc.Alignment = 0;
  }
  *bytes = whole.SizeInBytes;
  return place(heaps, device, &desc, &whole, false, state, texture, how);
}

// The bytes of the allocator's heaps of the card's own memory, and those of
// them in pieces taken (the allocator's own counts; no pass over its heaps).
void heap_bytes(Heaps* heaps, u64* all, u64* taken) {
  D3D12MA::Budget own = {};
  heaps->allocator->GetBudget(&own, nullptr);
  *all = own.Stats.BlockBytes;
  *taken = own.Stats.AllocationBytes;
}

// The pools' heaps: their count and bytes (a pass over them).
void heap_blocks(Heaps* heaps, u64* count, u64* bytes) {
  *count = 0;
  *bytes = 0;
  for (D3D12MA::Pool* pool : heaps->pools) {
    if (pool == nullptr) continue;
    D3D12MA::Statistics s = {};
    pool->GetStatistics(&s);
    *count += s.BlockCount;
    *bytes += s.BlockBytes;
  }
}

// --- texheap.rs ---

// The allocator and its pools, kept for the run; null where none could be
// made, or before the first texture.
std::once_flag g_made;
std::atomic<Heaps*> g_allocator{nullptr};
std::atomic<u64> g_chosen_block{kBlock};

HRESULT make_allocator(ID3D12Device* device, Heaps** out) {
  const HMODULE dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (dxgi == nullptr) return HRESULT_FROM_WIN32(GetLastError());
  using Create = HRESULT(WINAPI*)(UINT, REFIID, void**);
  const auto create_factory =
      reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory2")));
  if (create_factory == nullptr) return HRESULT_FROM_WIN32(GetLastError());
  IDXGIFactory4* factory = nullptr;
  HRESULT hr = create_factory(0, __uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory));
  if (FAILED(hr)) return hr;
  IDXGIAdapter* adapter = nullptr;
  hr = factory->EnumAdapterByLuid(device->GetAdapterLuid(), __uuidof(IDXGIAdapter),
                                  reinterpret_cast<void**>(&adapter));
  factory->Release();
  if (FAILED(hr)) return hr;
  u64 chosen = compact_heaps() ? (u64{48} << 20) : kBlock;
  if (cardmem::stream_pressure_enabled()) {
    DXGI_ADAPTER_DESC adapter_desc{};
    const u64 dedicated = SUCCEEDED(adapter->GetDesc(&adapter_desc)) ? static_cast<u64>(adapter_desc.DedicatedVideoMemory) : 0;
    chosen = block_for(dedicated);
  }
  g_chosen_block.store(chosen, std::memory_order_relaxed);
  // The allocator holds the device and the adapter it is given.
  hr = create(device, adapter, chosen, out);
  adapter->Release();
  return hr;
}

Heaps* allocator(ID3D12Device* device) {
  std::call_once(g_made, [device] {
    Heaps* made = nullptr;
    const HRESULT hr = make_allocator(device, &made);
    if (SUCCEEDED(hr) && made != nullptr) {
      const u64 mb = g_chosen_block.load(std::memory_order_relaxed) >> 20;
      const std::string sizes = (compact_heaps() || packed()) ? std::format("8 or {}", mb) : std::format("{}", mb);
      log_text(Level::Info, kModule,
               std::format("placed textures: host textures cut from D3D12 Memory Allocator's heaps of {} MB in the "
                           "layer's pools, a heap made while the card's budget allows",
                           sizes));
      if (layout() == Layout::Shared)
        log_text(Level::Info, kModule, made->shared ? "placed textures: shared Tier 2 pool"
                                                  : "placed textures: separate pools required by device");
      g_allocator.store(made, std::memory_order_release);
    } else {
      log_text(Level::Error, kModule,
               std::format("placed textures: no allocator for their host textures: none is made error={:#010x}",
                           static_cast<u32>(hr)));
    }
  });
  return g_allocator.load(std::memory_order_acquire);
}

}  // namespace

u64 block() noexcept { return g_chosen_block.load(std::memory_order_relaxed); }

bool compact_enabled() {
  return neo::opt_in(g_compact_switch, "LARP_NEO_TEX_COMPACT",
                     "streamed D3D12MA texture heap compaction with CompactGuard (upstream 2527ad7f)");
}

u64 block_bytes() noexcept {
  const Heaps* const heaps = g_allocator.load(std::memory_order_acquire);
  return heaps != nullptr && heaps->block != 0 ? heaps->block : kBlock;
}

std::optional<u64> heap_of(ID3D12Resource* texture) {
  if (g_allocator.load(std::memory_order_acquire) == nullptr) return std::nullopt;
  Piece* const piece = piece_of(texture);
  if (piece == nullptr) return std::nullopt;
  const u64 id = (piece->pool >= 0 && piece->heap != nullptr) ? reinterpret_cast<u64>(piece->heap) : 0;
  piece->Release();
  return id != 0 ? std::optional<u64>(id) : std::nullopt;
}

std::optional<std::pair<std::vector<u64>, u64>> sparse(u64 most_milli, usize cap) {
  Heaps* const heaps = g_allocator.load(std::memory_order_acquire);
  if (heaps == nullptr) return std::nullopt;
  // Sort by occupancy ratio in thousandths so mixed 8 MiB and 32/64 MiB pools
  // rank sparsest-first fairly.
  std::vector<std::pair<u64, ID3D12Heap*>> found;
  u64 elsewhere = 0;
  {
    const std::lock_guard g(heaps->lock);
    for (const auto& [heap, held] : heaps->taken) {
      if (held.pool == 1) continue;
      const u64 pblock = held.block != 0 ? held.block : pool_block_bytes(heaps, held.pool);
      const u64 clamped_taken = std::min(held.taken, pblock);
      if (is_block_sparse(clamped_taken, pblock, most_milli)) {
        const u64 ratio_milli = pblock != 0 ? (clamped_taken * 1000) / pblock : 0;
        found.emplace_back(ratio_milli, heap);
      } else {
        elsewhere += pblock - clamped_taken;
      }
    }
  }
  std::ranges::sort(found, [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first < b.first : reinterpret_cast<u64>(a.second) < reinterpret_cast<u64>(b.second);
  });
  std::vector<u64> out;
  const usize n = std::min(cap, found.size());
  out.reserve(n);
  for (usize i = 0; i < n; ++i) out.push_back(reinterpret_cast<u64>(found[i].second));
  return std::pair{std::move(out), elsewhere};
}

std::optional<std::pair<ID3D12Resource*, u64>> relocate(ID3D12Device* device, ID3D12Resource* old,
                                                        const std::source_location& caller) {
  if (device == nullptr || old == nullptr) return std::nullopt;
  Heaps* const heaps = g_allocator.load(std::memory_order_acquire);
  if (heaps == nullptr) return std::nullopt;
  Piece* const from = piece_of(old);
  if (from == nullptr) return std::nullopt;
  const int pool = from->pool;
  ID3D12Heap* const old_heap = from->heap;
  from->Release();
  if (pool < 0 || pool == 1 || old_heap == nullptr) return std::nullopt;

  const D3D12_RESOURCE_DESC desc = old->GetDesc();
  if ((desc.Flags & kTargetFlags) != 0) return std::nullopt;
  const D3D12_RESOURCE_ALLOCATION_INFO info = device->GetResourceAllocationInfo(0, 1, &desc);
  if (info.SizeInBytes == UINT64_MAX || info.SizeInBytes == 0) return std::nullopt;

  D3D12MA::ALLOCATION_DESC in = {};
  in.CustomPool = heaps->pools[pool];
  in.Flags = D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE;
  D3D12MA::Allocation* allocation = nullptr;
  if (FAILED(heaps->allocator->AllocateMemory(&in, &info, &allocation)) || allocation == nullptr) return std::nullopt;

  bool denser = false;
  if (allocation->GetHeap() != old_heap) {
    const std::lock_guard g(heaps->lock);
    const auto at = heaps->taken.find(allocation->GetHeap());
    const auto was = heaps->taken.find(old_heap);
    const u64 there = at == heaps->taken.end() ? 0 : at->second.taken;
    const u64 here = was == heaps->taken.end() ? 0 : was->second.taken;
    denser = there >= here;
  }
  if (!denser) {
    allocation->Release();
    return std::nullopt;
  }
  const u64 size = allocation->GetSize();
  ID3D12Resource* made_tex = nullptr;
  if (FAILED(made_at_piece(device, new Piece(heaps, allocation, pool), &desc, D3D12_RESOURCE_STATE_COPY_DEST,
                           &made_tex)) ||
      made_tex == nullptr) {
    return std::nullopt;
  }
  if (g_hooks.made_at != nullptr) g_hooks.made_at("texture moved to a fuller heap", size, caller);
  return std::pair{made_tex, size};
}

namespace detail {
void reset_compact_switch() noexcept { g_compact_switch.store(0, std::memory_order_relaxed); }
}  // namespace detail

void set_texheap_hooks(const TexheapHooks& hooks) noexcept { g_hooks = hooks; }
const TexheapHooks& texheap_hooks() noexcept { return g_hooks; }

ID3D12Resource* texture(const D3D12_RESOURCE_DESC* desc, u32 state, const std::source_location& caller) {
  ID3D12Device* const device = g_hooks.host_device != nullptr ? g_hooks.host_device() : nullptr;
  if (device == nullptr) return nullptr;
  Heaps* const heaps = allocator(device);
  if (heaps == nullptr) return nullptr;
  ID3D12Resource* made = nullptr;
  u64 bytes = 0, saved = 0;
  u32 how = 0;
  const HRESULT hr = place_texture(heaps, device, desc, static_cast<D3D12_RESOURCE_STATES>(state), &made,
                                   &bytes, &how, &saved);
  if (FAILED(hr) || made == nullptr) {
    static std::once_flag said;
    std::call_once(said, [hr, bytes] {
      log_text(Level::Error, kModule,
               std::format("placed textures: a host texture could not be placed in a heap: none is made (said once) "
                           "error={:#010x} bytes={}",
                           static_cast<u32>(hr), bytes));
    });
    return nullptr;
  }
  switch (how & 3) {
    case 1: cardmem::add(cardmem::kPastTarget, 1); break;
    case 2: cardmem::add(cardmem::kOwnHeap, 1); break;
    default: break;
  }
  cardmem::add(cardmem::kPlaced, 1);
  if ((how & 4) != 0) {
    cardmem::add(cardmem::kPlacedSmall, 1);
    cardmem::add(cardmem::kPlacedSmallSaved, saved);
  }
  if (g_hooks.made_at != nullptr) g_hooks.made_at("texture placed in a heap", bytes, caller);
  return made;
}

std::optional<std::array<u64, 2>> bytes() {
  Heaps* const heaps = g_allocator.load(std::memory_order_acquire);
  if (heaps == nullptr) return std::nullopt;
  u64 all = 0, taken = 0;
  heap_bytes(heaps, &all, &taken);
  return std::array<u64, 2>{all, taken};
}

std::optional<std::array<u64, 3>> blocks() {
  Heaps* const heaps = g_allocator.load(std::memory_order_acquire);
  if (heaps == nullptr) return std::nullopt;
  u64 count = 0, pooled = 0, all = 0, taken = 0;
  heap_blocks(heaps, &count, &pooled);
  heap_bytes(heaps, &all, &taken);
  return std::array<u64, 3>{count, pooled, all};
}

void install() {
  resource::ResourceHooks r = resource::resource_hooks();
  r.texheap_texture = [](const resource::ResourceDesc* desc, u32 state) {
    return texture(reinterpret_cast<const D3D12_RESOURCE_DESC*>(desc), state);
  };
  resource::set_resource_hooks(r);

  mips::MipsHooks m = mips::mips_hooks();
  m.texheap_bytes = [](u64* heaps, u64* taken) {
    const auto b = bytes();
    if (!b) return false;
    *heaps = (*b)[0];
    *taken = (*b)[1];
    return true;
  };
  mips::set_mips_hooks(m);
}

}  // namespace larp::gpu::texheap
