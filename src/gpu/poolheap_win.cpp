#include <d3d12.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <format>
#include <map>
#include <mutex>
#include <string_view>
#include <tuple>
#include <unordered_map>

#include "env_win.h"
#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/poolheap.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::poolheap {
namespace {

using namespace detail;

constexpr std::string_view kModule = "larp_gpu::poolheap";

PoolheapHooks g_hooks;

// A title object at an address of the pool.
struct Member {
  // The object (several may be made at one address; the last is the member).
  usize object = 0;
  // The end of its title memory.
  usize end = 0;
  // Its host copy's description (a buffer's: its bytes on 64 KiB), and the
  // formats a texture's host copy is made castable to.
  D3D12_RESOURCE_DESC desc{};
  std::vector<u32> casts;
};

// Where a member's host copy lies.
struct Place {
  usize heap = 0;
  u64 offset = 0;
  D3D12_RESOURCE_DESC desc{};
  bool tiled = false;
  std::vector<TileRun> runs;
};

using Range = std::pair<usize, usize>;

// A reservation's layout.
struct Layout {
  Range range;
  // Which placement of the pool it is of.
  u64 placement = 0;
  std::vector<ID3D12Heap*> heaps;
  std::unordered_map<usize, Place> places;

  Layout() = default;
  Layout(Layout&& other) noexcept = default;
  Layout& operator=(Layout&& other) noexcept {
    if (this != &other) {
      release();
      range = other.range;
      placement = other.placement;
      heaps = std::move(other.heaps);
      places = std::move(other.places);
      other.heaps.clear();
    }
    return *this;
  }
  ~Layout() { release(); }
  void release() noexcept {
    for (ID3D12Heap* heap : heaps) heap->Release();
    heaps.clear();
  }
};

struct State {
  // By address.
  std::map<usize, Member> members;
  std::vector<Layout> layouts;
  // Reservations (with their placement) no heap could be made for: not
  // tried again.
  std::vector<std::tuple<usize, usize, u64>> refused;
};

// Taken under a texture's own lock; under it only the reservations' lock is
// taken, and the runtime's table of pages is asked without waiting for it.
std::mutex g_mu;
std::optional<State> g_state;

std::atomic<u64> g_count[kCounts];
std::atomic<u64> g_last[3];

neo::Switch g_tiled_switch{0};
std::mutex g_switch_mu;
std::atomic<bool> g_has_tier_override{false};
std::atomic<u32> g_tier_override{0};

std::atomic<u64> g_tiled_layouts{0};
std::atomic<u64> g_tiled_buffers{0};
std::atomic<u64> g_tiled_update_calls{0};
std::atomic<u64> g_tiled_coalesced_runs{0};
std::atomic<u64> g_tiled_mapped_tiles{0};

struct PendingTiledTicket {
  bool active = false;
  ID3D12Heap* heap = nullptr;
  u64 size = 0;
  std::vector<TileRun> runs;
};
thread_local PendingTiledTicket t_pending_tiled;

class PendingMapping {
 public:
  PendingMapping(ID3D12Resource* resource, ID3D12Heap* heap, std::vector<TileRun>&& runs) noexcept
      : resource_(resource), heap_(heap), runs_(std::move(runs)) {
    if (resource_ != nullptr) resource_->AddRef();
    if (heap_ != nullptr) heap_->AddRef();
  }
  PendingMapping(PendingMapping&& other) noexcept
      : resource_(std::exchange(other.resource_, nullptr)),
        heap_(std::exchange(other.heap_, nullptr)),
        runs_(std::move(other.runs_)) {}
  PendingMapping& operator=(PendingMapping&& other) noexcept {
    if (this != &other) {
      release();
      resource_ = std::exchange(other.resource_, nullptr);
      heap_ = std::exchange(other.heap_, nullptr);
      runs_ = std::move(other.runs_);
    }
    return *this;
  }
  PendingMapping(const PendingMapping&) = delete;
  PendingMapping& operator=(const PendingMapping&) = delete;
  ~PendingMapping() { release(); }

  [[nodiscard]] ID3D12Resource* resource() const noexcept { return resource_; }
  [[nodiscard]] ID3D12Heap* heap() const noexcept { return heap_; }
  [[nodiscard]] std::span<const TileRun> runs() const noexcept { return runs_; }

 private:
  void release() noexcept {
    if (resource_ != nullptr) {
      resource_->Release();
      resource_ = nullptr;
    }
    if (heap_ != nullptr) {
      heap_->Release();
      heap_ = nullptr;
    }
  }

  ID3D12Resource* resource_ = nullptr;
  ID3D12Heap* heap_ = nullptr;
  std::vector<TileRun> runs_;
};

std::mutex g_mappings_mu;
std::vector<PendingMapping> g_pending_mappings;
std::atomic<bool> g_mappings_due{false};

bool runs_fit_resource(ID3D12Device* device, ID3D12Resource* resource, std::span<const TileRun> runs) noexcept {
  if (device == nullptr || resource == nullptr || runs.empty()) return false;
  UINT total_tiles = 0;
  device->GetResourceTiling(resource, &total_tiles, nullptr, nullptr, nullptr, 0, nullptr);
  if (total_tiles == 0) return false;
  for (const TileRun& r : runs) {
    if (r.count == 0 || r.virtual_tile > total_tiles || r.count > total_tiles - r.virtual_tile) return false;
  }
  return true;
}

void apply_tile_runs(ID3D12CommandQueue* queue, ID3D12Resource* resource, ID3D12Heap* heap,
                     std::span<const TileRun> runs) {
  if (queue == nullptr || resource == nullptr || heap == nullptr || runs.empty()) return;
  const usize n = runs.size();
  u64 total_mapped = 0;
  constexpr usize kStackCap = 16;
  if (n <= kStackCap) {
    std::array<D3D12_TILED_RESOURCE_COORDINATE, kStackCap> coords{};
    std::array<D3D12_TILE_REGION_SIZE, kStackCap> regions{};
    std::array<D3D12_TILE_RANGE_FLAGS, kStackCap> flags{};
    std::array<UINT, kStackCap> offsets{};
    std::array<UINT, kStackCap> counts{};
    for (usize i = 0; i < n; ++i) {
      coords[i] = {runs[i].virtual_tile, 0, 0, 0};
      regions[i].NumTiles = runs[i].count;
      regions[i].UseBox = FALSE;
      flags[i] = D3D12_TILE_RANGE_FLAG_NONE;
      offsets[i] = runs[i].heap_tile;
      counts[i] = runs[i].count;
      total_mapped += runs[i].count;
    }
    queue->UpdateTileMappings(resource, static_cast<UINT>(n), coords.data(), regions.data(), heap, static_cast<UINT>(n),
                              flags.data(), offsets.data(), counts.data(), D3D12_TILE_MAPPING_FLAG_NONE);
  } else {
    std::vector<D3D12_TILED_RESOURCE_COORDINATE> coords(n);
    std::vector<D3D12_TILE_REGION_SIZE> regions(n);
    std::vector<D3D12_TILE_RANGE_FLAGS> flags(n);
    std::vector<UINT> offsets(n);
    std::vector<UINT> counts(n);
    for (usize i = 0; i < n; ++i) {
      coords[i] = {runs[i].virtual_tile, 0, 0, 0};
      regions[i] = {};
      regions[i].NumTiles = runs[i].count;
      regions[i].UseBox = FALSE;
      flags[i] = D3D12_TILE_RANGE_FLAG_NONE;
      offsets[i] = runs[i].heap_tile;
      counts[i] = runs[i].count;
      total_mapped += runs[i].count;
    }
    queue->UpdateTileMappings(resource, static_cast<UINT>(n), coords.data(), regions.data(), heap, static_cast<UINT>(n),
                              flags.data(), offsets.data(), counts.data(), D3D12_TILE_MAPPING_FLAG_NONE);
  }
  g_tiled_update_calls.fetch_add(1, std::memory_order_relaxed);
  g_tiled_coalesced_runs.fetch_add(n, std::memory_order_relaxed);
  g_tiled_mapped_tiles.fetch_add(total_mapped, std::memory_order_relaxed);
}

std::optional<Range> pool_range_of(usize address) {
  Range r;
  if (g_hooks.regions_pool_range_of == nullptr || !g_hooks.regions_pool_range_of(address, &r.first, &r.second))
    return std::nullopt;
  return r;
}

bool same(const D3D12_RESOURCE_DESC& a, const D3D12_RESOURCE_DESC& b) noexcept {
  return a.Dimension == b.Dimension && a.Width == b.Width && a.Height == b.Height &&
         a.DepthOrArraySize == b.DepthOrArraySize && a.MipLevels == b.MipLevels && a.Format == b.Format &&
         a.SampleDesc.Count == b.SampleDesc.Count && a.SampleDesc.Quality == b.SampleDesc.Quality && a.Flags == b.Flags;
}

enum class Why : u8 { Busy, NoHeap };

// Which heap a resource of `desc` goes in on a host whose heaps hold one
// kind: targets, other textures, buffers.
usize kind(const D3D12_RESOURCE_DESC& desc) noexcept {
  if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) return 2;
  if ((desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0) return 0;
  return 1;
}

constexpr u64 next_multiple_of(u64 v, u64 of) noexcept {
  return (of & (of - 1)) == 0 ? (v + of - 1) & ~(of - 1) : (v + of - 1) / of * of;
}

// The size and alignment of a texture of `desc` made castable to `casts`,
// where there are any and the host has the call that says.
std::optional<std::pair<u64, u64>> castable_info(ID3D12Device* host, const D3D12_RESOURCE_DESC& desc,
                                                 const std::vector<u32>& casts) {
#ifdef __ID3D12Device12_INTERFACE_DEFINED__
  if (casts.empty()) return std::nullopt;
  ID3D12Device12* device = nullptr;
  if (FAILED(host->QueryInterface(__uuidof(ID3D12Device12), reinterpret_cast<void**>(&device))) || device == nullptr)
    return std::nullopt;
  D3D12_RESOURCE_DESC1 desc1{};
  desc1.Dimension = desc.Dimension;
  desc1.Alignment = desc.Alignment;
  desc1.Width = desc.Width;
  desc1.Height = desc.Height;
  desc1.DepthOrArraySize = desc.DepthOrArraySize;
  desc1.MipLevels = desc.MipLevels;
  desc1.Format = desc.Format;
  desc1.SampleDesc = desc.SampleDesc;
  desc1.Layout = desc.Layout;
  desc1.Flags = desc.Flags;
  std::vector<DXGI_FORMAT> formats;
  formats.reserve(casts.size());
  for (const u32 f : casts) formats.push_back(static_cast<DXGI_FORMAT>(f));
  const UINT32 count = static_cast<UINT32>(formats.size());
  const DXGI_FORMAT* const list = formats.data();
  // One description, its one list of `count` formats.
  const D3D12_RESOURCE_ALLOCATION_INFO info = device->GetResourceAllocationInfo3(0, 1, &desc1, &count, &list, nullptr);
  device->Release();
  if (info.SizeInBytes == UINT64_MAX || info.Alignment == 0) return std::nullopt;
  return std::pair(info.SizeInBytes, info.Alignment);
#else
  (void)host;
  (void)desc;
  (void)casts;
  return std::nullopt;
#endif
}

// The layout of reservation `range`, the pool's `placement`th, for
// `members` (the header's comment).
std::optional<Why> lay_out(const std::map<usize, Member>& members, Range range, u64 placement, Layout* out) {
  ID3D12Device* const host = g_hooks.host_device != nullptr ? g_hooks.host_device() : nullptr;
  if (host == nullptr) return Why::NoHeap;
  std::vector<Page> pages;
  if (g_hooks.regions_pool_pages == nullptr || !g_hooks.regions_pool_pages(range.first, range.second, &pages))
    return Why::Busy;
  D3D12_FEATURE_DATA_D3D12_OPTIONS options{};
  const bool options_ok = SUCCEEDED(host->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof options));
  const bool one_heap = options_ok && options.ResourceHeapTier >= D3D12_RESOURCE_HEAP_TIER_2;
  u32 tiled_tier = options_ok ? static_cast<u32>(options.TiledResourcesTier) : 0;
  if (g_has_tier_override.load(std::memory_order_acquire)) {
    tiled_tier = g_tier_override.load(std::memory_order_acquire);
  }
  std::vector<Span> spans;
  std::vector<const Member*> of;
  bool any_buffer = false;
  const auto first = members.lower_bound(range.first), last = members.lower_bound(range.second);
  for (auto it = first; it != last; ++it) {
    spans.push_back(Span{it->first, it->second.end});
    of.push_back(&it->second);
    if (it->second.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) any_buffer = true;
  }
  const usize heaps_n = one_heap ? 1 : 3;
  // The reference order reproduces the original offsets. Searching for
  // tighter layouts can cost more than a frame on large pools.
  static const Placer placer = [] {
    const char* mode = std::getenv("LARP_POOLHEAP_FIT");
    return mode && std::string_view(mode) == "smallest" ? Placer::Smallest : Placer::Reference;
  }();
  const auto size_of_member = [&](usize index) -> std::optional<Size> {
    const Member& m = *of[index];
    const usize heap = one_heap ? 0 : kind(m.desc);
    if (m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
      return Size{next_multiple_of(m.desc.Width, kPage), kPage, heap};
    const D3D12_RESOURCE_ALLOCATION_INFO info = host->GetResourceAllocationInfo(0, 1, &m.desc);
    if (info.SizeInBytes == UINT64_MAX || info.Alignment == 0) return std::nullopt;
    // What it takes made castable, where the host says: no less than that.
    const auto castable = castable_info(host, m.desc, m.casts);
    return Size{std::max(info.SizeInBytes, castable ? castable->first : 0),
                std::max({info.Alignment, castable ? castable->second : 0, u64{kPage}}), heap};
  };
  const bool use_tiled_buffers =
      any_buffer && tiled_enabled() && tiled_tier >= static_cast<u32>(D3D12_TILED_RESOURCES_TIER_2);
  std::vector<std::pair<u64, u64>> heap_shapes;
  usize laid_members = 0;
  u64 own = 0;
  Layout layout;
  layout.range = range;
  layout.placement = placement;
  if (use_tiled_buffers) {
    TiledPacking tiled_packing = pack_tiled(
        spans, pages, heaps_n, size_of_member,
        [&](usize index) { return of[index]->desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER; }, placer);
    heap_shapes = std::move(tiled_packing.heaps);
    laid_members = tiled_packing.ones.size();
    for (TiledOne& o : tiled_packing.ones) {
      own += o.size;
      layout.places[spans[o.index].address] = Place{o.heap, o.offset, of[o.index]->desc, o.tiled, std::move(o.runs)};
    }
    g_tiled_layouts.fetch_add(1, std::memory_order_relaxed);
  } else {
    const Packing packing = pack(spans, pages, heaps_n, size_of_member, placer);
    heap_shapes = packing.heaps;
    laid_members = packing.ones.size();
    for (const One& o : packing.ones) {
      own += o.size;
      layout.places[spans[o.index].address] = Place{o.heap, o.offset, of[o.index]->desc, false, {}};
    }
  }
  static constexpr D3D12_HEAP_FLAGS kFlags[3] = {D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
                                                 D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
                                                 D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS};
  u64 held = 0;
  for (usize n = 0; n < heap_shapes.size(); ++n) {
    D3D12_HEAP_DESC desc{};
    desc.SizeInBytes = heap_shapes[n].first;
    desc.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    desc.Alignment = heap_shapes[n].second;
    desc.Flags = one_heap ? D3D12_HEAP_FLAG_NONE : kFlags[n];
    ID3D12Heap* heap = nullptr;
    const HRESULT made = host->CreateHeap(&desc, __uuidof(ID3D12Heap), reinterpret_cast<void**>(&heap));
    if (FAILED(made) || heap == nullptr) {
      if (heap != nullptr) heap->Release();
      log_text(Level::Warn, kModule,
               std::format("alias pool: no heap for its host copies: each gets memory of its own error={:#010x} "
                           "bytes={}",
                           static_cast<u32>(made), desc.SizeInBytes));
      return Why::NoHeap;
    }
    hostmem::heap(hostmem::Pool::AliasPool, heap);
    if (g_hooks.host_name != nullptr)
      g_hooks.host_name(heap,
                        std::format("the alias pool {:#x}+{:#x}, heap {}", range.first, range.second - range.first, n));
    held += desc.SizeInBytes;
    layout.heaps.push_back(heap);
  }
  g_count[kLaidOut].fetch_add(1, std::memory_order_relaxed);
  g_last[0].store(laid_members, std::memory_order_relaxed);
  g_last[1].store(own, std::memory_order_relaxed);
  g_last[2].store(held, std::memory_order_relaxed);
  if (log_cap() >= Level::Debug)
    log_text(Level::Debug, kModule,
             std::format("alias pool: {:#x}+{:#x} laid out on the host: {} members of {} with pages under them, {} MB "
                         "with memory of its own each, {} MB in {} heap(s), members overlapping only where the title "
                         "has them share a page",
                         range.first, range.second - range.first, laid_members, spans.size(), own >> 20, held >> 20,
                         layout.heaps.size()));
  *out = std::move(layout);
  return std::nullopt;
}

struct FoundPlace {
  ID3D12Heap* heap = nullptr;
  u64 offset = 0;
  bool tiled = false;
  std::vector<TileRun> runs;
};

std::optional<FoundPlace> find_place(usize address, const D3D12_RESOURCE_DESC& desc) {
  const std::optional<Range> range = pool_range_of(address);
  if (!range) return std::nullopt;
  if (!cardmem::share_pool()) return std::nullopt;
  const u64 placement = g_hooks.regions_pool_placements != nullptr ? g_hooks.regions_pool_placements() : 0;
  const std::lock_guard guard(g_mu);
  if (!g_state) return std::nullopt;
  State& s = *g_state;
  const auto is = [&](const Layout& l) { return l.range == *range && l.placement == placement; };
  if (std::none_of(s.layouts.begin(), s.layouts.end(), is)) {
    // The layouts of placements before this one go, and of reservations the
    // title freed: their heaps stay with what is still placed in them.
    const std::vector<Range> live =
        g_hooks.regions_pool_ranges != nullptr ? g_hooks.regions_pool_ranges() : std::vector<Range>{};
    const auto lives = [&](Range r) { return std::find(live.begin(), live.end(), r) != live.end(); };
    std::erase_if(s.layouts, [&](const Layout& l) { return !(l.placement == placement && lives(l.range)); });
    std::erase_if(s.refused, [&](const auto& r) {
      return !(std::get<2>(r) == placement && lives(Range{std::get<0>(r), std::get<1>(r)}));
    });
    const std::tuple<usize, usize, u64> key{range->first, range->second, placement};
    if (std::find(s.refused.begin(), s.refused.end(), key) != s.refused.end()) return std::nullopt;
    Layout layout;
    if (const std::optional<Why> why = lay_out(s.members, *range, placement, &layout)) {
      if (*why == Why::Busy) {
        g_count[kBusy].fetch_add(1, std::memory_order_relaxed);
      } else {
        g_count[kNoHeap].fetch_add(1, std::memory_order_relaxed);
        s.refused.push_back(key);
      }
      return std::nullopt;
    }
    s.layouts.push_back(std::move(layout));
  }
  const auto layout = std::find_if(s.layouts.begin(), s.layouts.end(), is);
  if (layout == s.layouts.end()) return std::nullopt;
  const auto found = layout->places.find(address);
  if (found == layout->places.end()) {
    g_count[kLate].fetch_add(1, std::memory_order_relaxed);
    return std::nullopt;
  }
  if (!same(found->second.desc, desc)) {
    g_count[kUnlike].fetch_add(1, std::memory_order_relaxed);
    return std::nullopt;
  }
  ID3D12Heap* const heap = layout->heaps[found->second.heap];
  heap->AddRef();
  return FoundPlace{heap, found->second.offset, found->second.tiled, found->second.runs};
}

std::optional<Placed> place(usize address, const D3D12_RESOURCE_DESC& desc) {
  const std::optional<FoundPlace> found = find_place(address, desc);
  if (!found) return std::nullopt;
  return Placed{found->heap, found->offset};
}

// The placer's arithmetic, on one heap's members: constexpr, so that the
// small layout below is worked out by the compiler.

// Where a member goes among the offsets it fits at: the lowest, or the one
// that leaves the least room under the next member it may not overlap.
enum class FitMode : u8 { FirstFit, BestFitGap };

struct Item {
  u64 size = 0;
  u64 alignment = 1;
};

// One heap's members and which of them may not overlap (`conflict.test(a,
// b)`, symmetric, never a with itself).
struct Heap {
  std::vector<Item> items;
  BitMatrix conflict;
};

struct Taken {
  u64 from = 0, to = 0;
  u32 item = 0;
};

struct Scratch {
  std::vector<Taken> placed, apart;
  std::vector<u64> ends;
};

// The heap's members placed in `order`, each at the lowest offset (0, or the
// end of one placed) on its alignment where nothing placed that it may not
// overlap is (FirstFit), or at the one of those offsets leaving the least
// room under the next such member (BestFitGap); offsets into `at` (by item).
// Returns the end of the highest. The ends and the members placed are kept
// in offset order, so each member's offsets are walked once with the members
// that start below the walk's far end: O(n) a member.
template <FitMode Mode>
constexpr u64 eval_order(const Heap& h, std::span<const u32> order, std::span<u64> at, Scratch& s) {
  s.placed.clear();
  s.placed.reserve(order.size());
  s.apart.resize(order.size());
  s.ends.assign(1, 0);
  s.ends.reserve(order.size() + 1);
  u64 top = 0;
  for (const u32 i : order) {
    const Item& it = h.items[i];
    const std::span<const u64> row = h.conflict.row(i);
    usize apart_n = 0;
    for (const Taken& t : s.placed) {
      s.apart[apart_n] = t;
      apart_n += static_cast<usize>((row[t.item >> 6] >> (t.item & 63)) & 1);
    }
    // s.apart[0, below) start below the candidate's end; `reach` is the
    // furthest any of them ends.
    const bool pow2 = (it.alignment & (it.alignment - 1)) == 0;
    const u64 mask = it.alignment - 1;
    usize below = 0;
    u64 reach = 0, best = 0, best_gap = 0;
    bool found = false;
    for (const u64 end : s.ends) {
      const u64 candidate = pow2 ? (end + mask) & ~mask : (end + mask) / it.alignment * it.alignment;
      while (below < apart_n && s.apart[below].from < candidate + it.size) reach = std::max(reach, s.apart[below++].to);
      if (reach > candidate) continue;
      if constexpr (Mode == FitMode::FirstFit) {
        best = candidate;
        found = true;
        break;
      } else {
        const u64 gap = below < apart_n ? s.apart[below].from - (candidate + it.size) : ~u64{0};
        if (!found || gap < best_gap) {
          best = candidate;
          best_gap = gap;
          found = true;
        }
      }
    }
    // (The last end is that of the highest placed: the member always fits
    // there.)
    at[i] = best;
    const Taken t{best, best + it.size, i};
    s.placed.insert(std::upper_bound(s.placed.begin(), s.placed.end(), t.from,
                                     [](u64 from, const Taken& x) { return from < x.from; }),
                    t);
    const auto spot = std::lower_bound(s.ends.begin(), s.ends.end(), t.to);
    if (spot == s.ends.end() || *spot != t.to) s.ends.insert(spot, t.to);
    top = std::max(top, t.to);
  }
  return top;
}

template <FitMode Mode>
constexpr u64 eval_order(const Heap& h, std::span<const u32> order, std::span<u64> at) {
  Scratch s;
  return eval_order<Mode>(h, order, at, s);
}

constexpr u64 eval_mode(FitMode mode, const Heap& h, std::span<const u32> order, std::span<u64> at, Scratch& s) {
  return mode == FitMode::FirstFit ? eval_order<FitMode::FirstFit>(h, order, at, s)
                                   : eval_order<FitMode::BestFitGap>(h, order, at, s);
}

// The items in the order of `key` (smallest first), ties by index.
template <class Key>
constexpr std::vector<u32> ordered(usize n, Key key) {
  std::vector<u32> order(n);
  for (usize i = 0; i < n; ++i) order[i] = static_cast<u32>(i);
  std::sort(order.begin(), order.end(), [&](u32 a, u32 b) {
    const auto ka = key(a), kb = key(b);
    return ka < kb || (!(kb < ka) && a < b);
  });
  return order;
}

// Each item's interference weight: the bytes of those it may not overlap.
constexpr std::vector<u64> weighted_degrees(const Heap& h) {
  std::vector<u64> w(h.items.size(), 0);
  for (usize i = 0; i < h.items.size(); ++i) {
    const std::span<const u64> row = h.conflict.row(i);
    for (usize k = 0; k < row.size(); ++k)
      for (u64 bits = row[k]; bits != 0; bits &= bits - 1)
        w[i] += h.items[k * 64 + static_cast<usize>(std::countr_zero(bits))].size;
  }
  return w;
}

inline constexpr usize kCliqueSeeds = 64;

struct Clique {
  u64 bytes = 0;
  std::vector<u32> items;
};

// A heavy set of items that pairwise may not overlap (each needs bytes of
// its own, so the heap takes at least their sum): from each of the largest
// `kCliqueSeeds`, the largest item that may overlap none of those taken is
// added while there is one. O(seeds * n^2 / 64).
constexpr Clique heavy_clique(const Heap& h, std::span<const u32> by_size) {
  const usize n = h.items.size(), words = h.conflict.words();
  Clique best;
  std::vector<u64> open(words);
  for (usize s = 0; s < std::min(n, kCliqueSeeds); ++s) {
    Clique c{h.items[by_size[s]].size, {by_size[s]}};
    std::copy_n(h.conflict.row(by_size[s]).begin(), words, open.begin());
    for (;;) {
      usize pick = n;
      for (usize k = 0; k < words; ++k)
        for (u64 bits = open[k]; bits != 0; bits &= bits - 1) {
          const usize j = k * 64 + static_cast<usize>(std::countr_zero(bits));
          if (pick == n || h.items[j].size > h.items[pick].size) pick = j;
        }
      if (pick == n) break;
      c.bytes += h.items[pick].size;
      c.items.push_back(static_cast<u32>(pick));
      const std::span<const u64> row = h.conflict.row(pick);
      for (usize k = 0; k < words; ++k) open[k] &= row[k];
    }
    if (c.bytes > best.bytes) best = std::move(c);
  }
  return best;
}

// Weighted DSATUR (Brelaz 1979, colours as bytes): next the item the most
// bytes already taken may not overlap, then the one with the most bytes left
// it may not overlap, then the largest.
constexpr std::vector<u32> dsatur_order(const Heap& h, std::vector<u64> left) {
  const usize n = h.items.size();
  std::vector<u64> saturation(n, 0);
  std::vector<u8> taken(n, 0);
  std::vector<u32> order;
  order.reserve(n);
  for (usize step = 0; step < n; ++step) {
    usize pick = n;
    for (usize j = 0; j < n; ++j) {
      if (taken[j] != 0) continue;
      if (pick == n || saturation[j] > saturation[pick] ||
          (saturation[j] == saturation[pick] &&
           (left[j] > left[pick] || (left[j] == left[pick] && h.items[j].size > h.items[pick].size))))
        pick = j;
    }
    taken[pick] = 1;
    order.push_back(static_cast<u32>(pick));
    const std::span<const u64> row = h.conflict.row(pick);
    for (usize k = 0; k < row.size(); ++k)
      for (u64 bits = row[k]; bits != 0; bits &= bits - 1) {
        const usize j = k * 64 + static_cast<usize>(std::countr_zero(bits));
        saturation[j] += h.items[pick].size;
        left[j] -= h.items[pick].size;
      }
  }
  return order;
}

// `order` with `first` (in their order) moved to its front.
constexpr std::vector<u32> promoted(std::span<const u32> order, std::span<const u32> first) {
  std::vector<u32> out(first.begin(), first.end());
  for (const u32 i : order)
    if (std::find(first.begin(), first.end(), i) == first.end()) out.push_back(i);
  return out;
}

struct HeapLayout {
  u64 top = 0;
  // The reference's (largest first, lowest offset).
  u64 reference = 0;
  // No layout ends lower than this.
  u64 bound = 0;
  std::vector<u64> at;
  std::vector<u64> reference_at;
};

inline constexpr usize kVertexRounds = 8, kChainRounds = 4;

// One heap laid out by the portfolio: the reference's order first and each
// other order after it (both fits each), a layout kept only if it ends
// strictly lower; the search stops once one reaches the bound. Then the
// member on top, and the chain of members under it each pushed up by the
// next, are moved first for a few rounds.
constexpr HeapLayout place_heap(const Heap& h) {
  const usize n = h.items.size();
  HeapLayout out;
  out.at.assign(n, 0);
  if (n == 0) return out;
  Scratch scratch;
  const auto size_of = [&](u32 i) { return h.items[i].size; };
  const std::vector<u32> by_size = ordered(n, [&](u32 i) { return ~size_of(i); });
  out.top = out.reference = eval_order<FitMode::FirstFit>(h, by_size, out.at, scratch);
  out.reference_at = out.at;
  const Clique clique = heavy_clique(h, by_size);
  out.bound = clique.bytes;
  if (out.top <= out.bound) return out;
  std::vector<u32> best_order = by_size;
  FitMode best_mode = FitMode::FirstFit;
  std::vector<u64> at(n, 0);
  const auto attempt = [&](const std::vector<u32>& order, FitMode mode) {
    const u64 top = eval_mode(mode, h, order, at, scratch);
    if (top >= out.top) return false;
    out.top = top;
    out.at = at;
    best_order = order;
    best_mode = mode;
    return true;
  };
  attempt(by_size, FitMode::BestFitGap);
  if (out.top <= out.bound) return out;
  const std::vector<u64> weight = weighted_degrees(h);
  std::vector<u32> clique_first = clique.items;
  std::sort(clique_first.begin(), clique_first.end(),
            [&](u32 a, u32 b) { return size_of(a) > size_of(b) || (size_of(a) == size_of(b) && a < b); });
  const std::vector<u32> orders[] = {
      ordered(n, [&](u32 i) { return std::pair(~h.items[i].alignment, ~size_of(i)); }),
      ordered(n, [&](u32 i) { return std::pair(~weight[i], ~size_of(i)); }),
      ordered(n, [&](u32 i) { return ~(size_of(i) + weight[i]); }),
      promoted(by_size, clique_first),
      dsatur_order(h, weight),
  };
  for (const std::vector<u32>& order : orders)
    for (const FitMode mode : {FitMode::FirstFit, FitMode::BestFitGap}) {
      if (out.top <= out.bound) return out;
      attempt(order, mode);
    }
  // The member that ends highest (the first such in the order).
  const auto critical = [&](std::span<const u32> order, std::span<const u64> where) {
    u32 c = order[0];
    for (const u32 i : order)
      if (where[i] + size_of(i) > where[c] + size_of(c)) c = i;
    return c;
  };
  // Promotions walk from the best layout; a round that is no better is still
  // walked from (`at` holds the layout tried last).
  std::vector<u32> walk = best_order;
  std::vector<u64> walk_at = out.at;
  for (usize round = 0; round < kVertexRounds && out.top > out.bound; ++round) {
    const u32 c = critical(walk, walk_at);
    if (walk[0] == c) break;
    walk = promoted(walk, std::span<const u32>(&c, 1));
    attempt(walk, best_mode);
    walk_at = at;
  }
  walk = best_order;
  walk_at = out.at;
  for (usize round = 0; round < kChainRounds && out.top > out.bound; ++round) {
    // From the top member down: each time the member it may not overlap
    // that ends highest at or below its offset.
    std::vector<u32> chain{critical(walk, walk_at)};
    for (;;) {
      const u32 c = chain.back();
      usize under = n;
      for (usize j = 0; j < n; ++j)
        if (h.conflict.test(c, j) && walk_at[j] + h.items[j].size <= walk_at[c] &&
            (under == n || walk_at[j] + h.items[j].size > walk_at[under] + h.items[under].size))
          under = j;
      if (under == n || std::find(chain.begin(), chain.end(), static_cast<u32>(under)) != chain.end()) break;
      chain.push_back(static_cast<u32>(under));
    }
    std::reverse(chain.begin(), chain.end());
    const std::vector<u32> next = promoted(walk, chain);
    if (next == walk) break;
    walk = next;
    attempt(walk, best_mode);
    walk_at = at;
  }
  return out;
}

// Five members of a heap, in MiB: A, B and C of 10 pairwise may not overlap,
// W of 16 and U of 14 may not overlap each other, and W may not overlap A.
// The reference places W at 0, U at 16, A at 16, B at 0 and C at 26: 36 MiB.
// Two sets of 30 MiB (A B C, and W U) bound every layout at 30, which the
// portfolio reaches.
consteval std::array<u64, 3> five_members() {
  Heap h;
  h.items = {{10, 1}, {10, 1}, {10, 1}, {16, 1}, {14, 1}};
  h.conflict = BitMatrix(5);
  constexpr std::pair<u32, u32> kApart[] = {{0, 1}, {0, 2}, {1, 2}, {3, 4}, {0, 3}};
  for (const auto& [a, b] : kApart) {
    h.conflict.set(a, b);
    h.conflict.set(b, a);
  }
  const HeapLayout l = place_heap(h);
  // Nothing that may not overlap does.
  for (u32 a = 0; a < 5; ++a)
    for (u32 b = 0; b < 5; ++b)
      if (h.conflict.test(a, b) && l.at[a] < l.at[b] + h.items[b].size && l.at[b] < l.at[a] + h.items[a].size)
        return {};
  return {l.reference, l.top, l.bound};
}
static_assert(five_members() == std::array<u64, 3>{36, 30, 30});

}  // namespace

namespace detail {

std::pair<usize, usize> under(std::span<const Page> pages, usize from, usize to) noexcept {
  const usize floor = from & ~(kPage - 1);
  const usize first = static_cast<usize>(
      std::partition_point(pages.begin(), pages.end(), [&](const Page& p) { return p.at < floor; }) - pages.begin());
  usize last = first;
  while (last < pages.size() && pages[last].at < to) ++last;
  return {first, last};
}

BitMatrix shares_of(const std::vector<std::vector<std::array<usize, 2>>>& pages_of) {
  const usize n = pages_of.size();
  // Every (page, member), sorted: the members on one page are a run.
  struct On {
    std::array<usize, 2> page;
    usize one;
  };
  std::vector<On> on;
  usize total = 0;
  for (const auto& mine : pages_of) total += mine.size();
  on.reserve(total);
  for (usize i = 0; i < n; ++i)
    for (const auto& page : pages_of[i]) on.push_back(On{page, i});
  std::sort(on.begin(), on.end(),
            [](const On& a, const On& b) { return a.page < b.page || (a.page == b.page && a.one < b.one); });
  BitMatrix shares(n);
  std::vector<u64> run(shares.words(), 0);
  for (usize from = 0; from < on.size();) {
    usize to = from + 1;
    while (to < on.size() && on[to].page == on[from].page) ++to;
    if (on[to - 1].one != on[from].one) {
      for (usize k = from; k < to; ++k) run[on[k].one / 64] |= u64{1} << (on[k].one % 64);
      for (usize k = from; k < to; ++k) {
        const std::span<u64> row = shares.row(on[k].one);
        for (usize w = 0; w < row.size(); ++w) row[w] |= run[w];
      }
      for (usize k = from; k < to; ++k) run[on[k].one / 64] = 0;
    }
    from = to;
  }
  for (usize i = 0; i < n; ++i) shares.reset(i, i);
  return shares;
}

namespace {

// place_all and place_min: each heap laid out on its own (members of two
// heaps never overlap), the reference's layout or the portfolio's where it
// takes fewer bytes.
Packing lay_heaps(Sharing sharing, usize heaps_n, Placer placer) {
  std::vector<One>& ones = sharing.ones;
  Packing out;
  for (usize heap = 0; heap < heaps_n; ++heap) {
    // Its members, in address order (the reference's ties stay so).
    std::vector<usize> of;
    for (usize i = 0; i < ones.size(); ++i)
      if (ones[i].heap == heap) of.push_back(i);
    const usize m = of.size();
    Heap h;
    h.items.resize(m);
    h.conflict = BitMatrix(m);
    u64 alignment = 0;
    for (usize a = 0; a < m; ++a) {
      h.items[a] = Item{ones[of[a]].size, ones[of[a]].alignment};
      alignment = std::max(alignment, ones[of[a]].alignment);
    }
    if (m == ones.size()) {
      const usize words = h.conflict.words();
      const u64 tail = m % 64 == 0 ? ~u64{0} : (u64{1} << (m % 64)) - 1;
      for (usize a = 0; a < m; ++a) {
        const std::span<const u64> src = sharing.shares.row(a);
        const std::span<u64> dst = h.conflict.row(a);
        for (usize w = 0; w < words; ++w) dst[w] = ~src[w];
        if (words != 0) dst[words - 1] &= tail;
        h.conflict.reset(a, a);
      }
    } else {
      for (usize a = 0; a < m; ++a)
        for (usize b = 0; b < m; ++b)
          if (a != b && !sharing.shares.test(of[a], of[b])) h.conflict.set(a, b);
    }
    // The heap's bytes for members that end at `top`.
    const auto bytes = [&](u64 top) {
      return next_multiple_of(next_multiple_of(std::max<u64>(top, kPage), kPage), m == 0 ? kPage : alignment);
    };
    std::vector<u64> at(m, 0);
    u64 top = 0;
    if (placer == Placer::Reference) {
      const std::vector<u32> by_size = ordered(m, [&](u32 i) { return ~h.items[i].size; });
      top = eval_order<FitMode::FirstFit>(h, by_size, at);
    } else {
      HeapLayout l = place_heap(h);
      // The reference's layout unless the heap is smaller.
      const bool smaller = bytes(l.top) < bytes(l.reference);
      top = smaller ? l.top : l.reference;
      at = smaller ? std::move(l.at) : std::move(l.reference_at);
      out.bounds.push_back(l.bound);
    }
    for (usize a = 0; a < m; ++a) ones[of[a]].offset = at[a];
    out.heaps.emplace_back(bytes(top), m == 0 ? kPage : alignment);
  }
  out.ones = std::move(ones);
  return out;
}

}  // namespace

Packing place_all(Sharing sharing, usize heaps_n) { return lay_heaps(std::move(sharing), heaps_n, Placer::Reference); }

Packing place_min(Sharing sharing, usize heaps_n) { return lay_heaps(std::move(sharing), heaps_n, Placer::Smallest); }

std::vector<TileRun> coalesce_tile_runs(std::span<const TileMapping> mappings) {
  std::vector<TileRun> out;
  if (mappings.empty()) return out;
  const bool sorted = std::is_sorted(mappings.begin(), mappings.end(), [](const TileMapping& a, const TileMapping& b) {
    return a.virtual_tile < b.virtual_tile;
  });
  bool unique_virtual = sorted;
  if (sorted) {
    for (usize i = 1; i < mappings.size(); ++i) {
      if (mappings[i - 1].virtual_tile == mappings[i].virtual_tile) {
        unique_virtual = false;
        break;
      }
    }
  }
  std::vector<TileMapping> scratch;
  std::span<const TileMapping> ordered = mappings;
  if (!unique_virtual) {
    scratch.assign(mappings.begin(), mappings.end());
    std::stable_sort(scratch.begin(), scratch.end(),
                     [](const TileMapping& a, const TileMapping& b) { return a.virtual_tile < b.virtual_tile; });
    usize write = 0;
    for (usize i = 0; i < scratch.size(); ++i) {
      if (write > 0 && scratch[write - 1].virtual_tile == scratch[i].virtual_tile) {
        scratch[write - 1].heap_tile = scratch[i].heap_tile;
      } else {
        scratch[write++] = scratch[i];
      }
    }
    scratch.resize(write);
    ordered = scratch;
  }
  out.reserve(ordered.size());
  for (const TileMapping& m : ordered) {
    if (!out.empty()) {
      TileRun& last = out.back();
      if (last.virtual_tile + last.count == m.virtual_tile && last.heap_tile + last.count == m.heap_tile) {
        ++last.count;
        continue;
      }
    }
    out.push_back(TileRun{m.virtual_tile, m.heap_tile, 1});
  }
  return out;
}

std::vector<TileRun> coalesce_tile_runs(std::span<const u32> heap_tiles) {
  std::vector<TileRun> out;
  if (heap_tiles.empty()) return out;
  out.reserve(heap_tiles.size());
  for (usize i = 0; i < heap_tiles.size(); ++i) {
    const u32 vt = static_cast<u32>(i);
    const u32 ht = heap_tiles[i];
    if (!out.empty()) {
      TileRun& last = out.back();
      if (last.virtual_tile + last.count == vt && last.heap_tile + last.count == ht) {
        ++last.count;
        continue;
      }
    }
    out.push_back(TileRun{vt, ht, 1});
  }
  return out;
}

TiledPacking place_all_tiled(TiledSharing sharing, usize heaps_n, Placer placer) {
  std::vector<TiledOne>& ones = sharing.ones;
  const usize n = ones.size();
  TiledPacking out;
  out.heaps.reserve(heaps_n);

  for (usize h = 0; h < heaps_n; ++h) {
    std::vector<usize> in_heap;
    bool has_tiled = false;
    for (usize i = 0; i < n; ++i) {
      if (ones[i].heap == h) {
        in_heap.push_back(i);
        if (ones[i].tiled) has_tiled = true;
      }
    }
    if (!has_tiled) {
      const usize m = in_heap.size();
      Heap sub;
      sub.items.resize(m);
      sub.conflict = BitMatrix(m);
      u64 alignment = 0;
      for (usize a = 0; a < m; ++a) {
        sub.items[a] = Item{ones[in_heap[a]].size, ones[in_heap[a]].alignment};
        alignment = std::max(alignment, ones[in_heap[a]].alignment);
        for (usize b = 0; b < m; ++b)
          if (a != b && !sharing.shares.test(in_heap[a], in_heap[b])) sub.conflict.set(a, b);
      }
      const auto bytes = [&](u64 top) {
        return next_multiple_of(next_multiple_of(std::max<u64>(top, kPage), kPage), m == 0 ? kPage : alignment);
      };
      std::vector<u64> at(m, 0);
      u64 top = 0;
      if (placer == Placer::Reference) {
        const std::vector<u32> by_size = ordered(m, [&](u32 i) { return ~sub.items[i].size; });
        top = eval_order<FitMode::FirstFit>(sub, by_size, at);
      } else {
        HeapLayout l = place_heap(sub);
        const bool smaller = bytes(l.top) < bytes(l.reference);
        top = smaller ? l.top : l.reference;
        at = smaller ? std::move(l.at) : std::move(l.reference_at);
      }
      for (usize a = 0; a < m; ++a) ones[in_heap[a]].offset = at[a];
      out.heaps.emplace_back(bytes(top), m == 0 ? kPage : alignment);
      continue;
    }

    std::map<std::array<usize, 2>, std::vector<usize>> over;
    std::vector<usize> wholes;
    for (const usize i : in_heap) {
      if (ones[i].tiled) {
        for (const auto& [vt, pg] : sharing.virtual_pages[i]) {
          (void)vt;
          std::vector<usize>& list = over[pg];
          if (std::find(list.begin(), list.end(), i) == list.end()) list.push_back(i);
        }
      } else {
        wholes.push_back(i);
      }
    }
    const std::vector<usize> wholes_addr = wholes;
    std::stable_sort(wholes.begin(), wholes.end(), [&](usize a, usize b) { return ones[a].size > ones[b].size; });

    std::vector<std::vector<usize>> on;
    std::map<std::array<usize, 2>, u32> page_to_tile;
    const auto contains = [](const std::vector<usize>& there, usize m) {
      return std::find(there.begin(), there.end(), m) != there.end();
    };
    const auto fits = [&](const std::vector<usize>& there, usize m) {
      return std::all_of(there.begin(), there.end(), [&](usize j) { return j == m || sharing.shares.test(m, j); });
    };

    for (const usize i : wholes) {
      const usize count = static_cast<usize>(std::max<u64>((ones[i].size + kPage - 1) / kPage, 1));
      const usize step = static_cast<usize>(std::max<u64>(ones[i].alignment / kPage, 1));
      usize at = 0;
      for (;; at += step) {
        bool ok = true;
        for (usize k = 0; k < count; ++k) {
          if (at + k < on.size() && !fits(on[at + k], i)) {
            ok = false;
            break;
          }
        }
        if (ok) break;
      }
      if (on.size() < at + count) on.resize(at + count);
      const auto& uniq = sharing.unique_pages[i];
      for (usize k = 0; k < count; ++k) {
        on[at + k].push_back(i);
        if (k < uniq.size() && !page_to_tile.contains(uniq[k])) {
          const auto it = over.find(uniq[k]);
          if (it == over.end()) {
            page_to_tile[uniq[k]] = static_cast<u32>(at + k);
          } else if (std::all_of(it->second.begin(), it->second.end(),
                                 [&](usize m) { return !contains(on[at + k], m) && fits(on[at + k], m); })) {
            page_to_tile[uniq[k]] = static_cast<u32>(at + k);
            for (const usize m : it->second) on[at + k].push_back(m);
          }
        }
      }
      ones[i].offset = static_cast<u64>(at) * kPage;
    }

    for (const auto& [pg, members_on_pg] : over) {
      if (page_to_tile.contains(pg)) continue;
      usize chosen = on.size();
      for (usize t = 0; t < on.size(); ++t) {
        if (std::all_of(members_on_pg.begin(), members_on_pg.end(),
                        [&](usize m) { return !contains(on[t], m) && fits(on[t], m); })) {
          chosen = t;
          break;
        }
      }
      if (chosen == on.size()) on.emplace_back();
      page_to_tile[pg] = static_cast<u32>(chosen);
      for (const usize m : members_on_pg) on[chosen].push_back(m);
    }

    u64 alignment = kPage;
    for (const usize i : wholes) alignment = std::max(alignment, ones[i].alignment);
    u64 heap_bytes = next_multiple_of(std::max<u64>(static_cast<u64>(on.size()) * kPage, kPage), alignment);

    if (placer == Placer::Smallest && wholes_addr.size() >= 2 &&
        std::all_of(wholes_addr.begin(), wholes_addr.end(),
                    [&](usize i) { return ones[i].alignment >= kPage && ones[i].alignment % kPage == 0; })) {
      const usize mw = wholes_addr.size();
      Heap wh;
      wh.items.resize(mw);
      wh.conflict = BitMatrix(mw);
      for (usize a = 0; a < mw; ++a) {
        const usize ia = wholes_addr[a];
        const u64 pages_n = std::max<u64>((ones[ia].size + kPage - 1) / kPage, 1);
        wh.items[a] = Item{pages_n * kPage, ones[ia].alignment};
        for (usize b = 0; b < mw; ++b)
          if (a != b && !sharing.shares.test(ia, wholes_addr[b])) wh.conflict.set(a, b);
      }
      const HeapLayout wl = place_heap(wh);
      if (wl.top < wl.reference) {
        std::vector<std::vector<usize>> cand_on;
        std::map<std::array<usize, 2>, u32> cand_page_to_tile;
        for (usize a = 0; a < mw; ++a) {
          const usize ia = wholes_addr[a];
          const usize at_tile = static_cast<usize>(wl.at[a] / kPage);
          const usize count = static_cast<usize>(wh.items[a].size / kPage);
          if (cand_on.size() < at_tile + count) cand_on.resize(at_tile + count);
          for (usize k = 0; k < count; ++k) cand_on[at_tile + k].push_back(ia);
        }
        for (const auto& [pg, members_on_pg] : over) {
          usize chosen = cand_on.size();
          for (usize t = 0; t < cand_on.size(); ++t) {
            if (std::all_of(members_on_pg.begin(), members_on_pg.end(),
                            [&](usize m) { return !contains(cand_on[t], m) && fits(cand_on[t], m); })) {
              chosen = t;
              break;
            }
          }
          if (chosen == cand_on.size()) cand_on.emplace_back();
          cand_page_to_tile[pg] = static_cast<u32>(chosen);
          for (const usize m : members_on_pg) cand_on[chosen].push_back(m);
        }
        const u64 cand_bytes =
            next_multiple_of(std::max<u64>(static_cast<u64>(cand_on.size()) * kPage, kPage), alignment);
        if (cand_bytes < heap_bytes) {
          for (usize a = 0; a < mw; ++a) ones[wholes_addr[a]].offset = wl.at[a];
          page_to_tile = std::move(cand_page_to_tile);
          heap_bytes = cand_bytes;
        }
      }
    }

    for (const usize i : in_heap) {
      if (!ones[i].tiled) continue;
      std::vector<TileMapping> mappings;
      mappings.reserve(sharing.virtual_pages[i].size());
      for (const auto& [vt, pg] : sharing.virtual_pages[i]) {
        mappings.push_back(TileMapping{vt, page_to_tile[pg]});
      }
      ones[i].runs = coalesce_tile_runs(mappings);
      ones[i].offset = 0;
    }

    out.heaps.emplace_back(heap_bytes, alignment);
  }

  out.ones = std::move(ones);
  return out;
}

TiledStats tiled_stats() noexcept {
  return TiledStats{
      g_tiled_layouts.load(std::memory_order_relaxed),      g_tiled_buffers.load(std::memory_order_relaxed),
      g_tiled_update_calls.load(std::memory_order_relaxed), g_tiled_coalesced_runs.load(std::memory_order_relaxed),
      g_tiled_mapped_tiles.load(std::memory_order_relaxed),
  };
}

void set_tiled_tier_override(std::optional<u32> tier) noexcept {
  if (tier) {
    g_tier_override.store(*tier, std::memory_order_release);
    g_has_tier_override.store(true, std::memory_order_release);
  } else {
    g_has_tier_override.store(false, std::memory_order_release);
    g_tier_override.store(0, std::memory_order_release);
  }
}

std::array<u64, kCounts> counts() noexcept {
  std::array<u64, kCounts> c{};
  for (usize i = 0; i < kCounts; ++i) c[i] = g_count[i].load(std::memory_order_relaxed);
  return c;
}

std::array<u64, 3> last() noexcept {
  return {g_last[0].load(std::memory_order_relaxed), g_last[1].load(std::memory_order_relaxed),
          g_last[2].load(std::memory_order_relaxed)};
}

void reset() {
  {
    const std::lock_guard guard(g_mu);
    g_state.reset();
    for (auto& c : g_count) c.store(0, std::memory_order_relaxed);
    for (auto& c : g_last) c.store(0, std::memory_order_relaxed);
  }
  {
    const std::lock_guard lock(g_switch_mu);
    g_tiled_switch.store(0, std::memory_order_release);
  }
  set_tiled_tier_override(std::nullopt);
  g_tiled_layouts.store(0, std::memory_order_relaxed);
  g_tiled_buffers.store(0, std::memory_order_relaxed);
  g_tiled_update_calls.store(0, std::memory_order_relaxed);
  g_tiled_coalesced_runs.store(0, std::memory_order_relaxed);
  g_tiled_mapped_tiles.store(0, std::memory_order_relaxed);
  t_pending_tiled = {};
  std::vector<PendingMapping> dropped;
  {
    const std::lock_guard lock(g_mappings_mu);
    g_mappings_due.store(false, std::memory_order_release);
    dropped.swap(g_pending_mappings);
  }
}

}  // namespace detail

void set_poolheap_hooks(const PoolheapHooks& hooks) noexcept { g_hooks = hooks; }
const PoolheapHooks& poolheap_hooks() noexcept { return g_hooks; }

void member(usize object, usize address, usize end, const D3D12_RESOURCE_DESC& desc, std::span<const u32> casts) {
  if (!pool_range_of(address)) return;
  const std::lock_guard guard(g_mu);
  if (!g_state) g_state.emplace();
  g_state->members.insert_or_assign(address, Member{object, end, desc, std::vector<u32>(casts.begin(), casts.end())});
}

void gone(usize object, usize address) {
  const std::lock_guard guard(g_mu);
  if (!g_state) return;
  const auto it = g_state->members.find(address);
  if (it != g_state->members.end() && it->second.object == object) g_state->members.erase(it);
}

std::optional<Placed> texture(usize address, const D3D12_RESOURCE_DESC& desc) {
  t_pending_tiled = {};
  const std::optional<Placed> found = place(address, desc);
  if (found) g_count[kPlacedTextures].fetch_add(1, std::memory_order_relaxed);
  return found;
}

std::optional<Placed> buffer(usize address, u64 size) {
  D3D12_RESOURCE_DESC desc;
  buffer_desc(size, &desc);
  std::optional<FoundPlace> found = find_place(address, desc);
  if (!found) {
    t_pending_tiled = {};
    return std::nullopt;
  }
  g_count[kPlacedBuffers].fetch_add(1, std::memory_order_relaxed);
  if (found->tiled) {
    t_pending_tiled = PendingTiledTicket{true, found->heap, size, std::move(found->runs)};
  } else {
    t_pending_tiled = {};
  }
  return Placed{found->heap, found->offset};
}

bool tiled_enabled() {
  if (const u8 v = g_tiled_switch.load(std::memory_order_acquire); v != 0) return v == 2;
  const std::lock_guard lock(g_switch_mu);
  if (const u8 v = g_tiled_switch.load(std::memory_order_acquire); v != 0) return v == 2;
  const std::optional<std::string> raw = neo::neo_calls().var != nullptr
                                             ? neo::neo_calls().var("LARP_NEO_TILED_POOLHEAP")
                                             : env::var(L"LARP_NEO_TILED_POOLHEAP");
  const bool on = neo::asked_on(raw ? std::optional<std::string_view>(*raw) : std::nullopt);
  neo::say(Level::Info, kModule,
           std::format("neo: 64 KiB tiled alias-pool buffers (LARP_NEO_TILED_POOLHEAP, off unless 1) on={}", on));
  g_tiled_switch.store(on ? 2 : 1, std::memory_order_release);
  return on;
}

ID3D12Resource* create_buffer(usize address, u64 size, ID3D12CommandQueue* queue) {
  D3D12_RESOURCE_DESC desc;
  buffer_desc(size, &desc);
  t_pending_tiled = {};
  std::optional<FoundPlace> found = find_place(address, desc);
  if (!found) return nullptr;
  ID3D12Heap* const heap = found->heap;
  ID3D12Device* const host = g_hooks.host_device != nullptr ? g_hooks.host_device() : nullptr;
  if (host == nullptr) {
    heap->Release();
    refused();
    return nullptr;
  }
  ID3D12Resource* res = nullptr;
  if (found->tiled) {
    if (queue == nullptr) {
      heap->Release();
      refused();
      return nullptr;
    }
    const HRESULT hr = host->CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                    __uuidof(ID3D12Resource), reinterpret_cast<void**>(&res));
    if (FAILED(hr) || res == nullptr || !runs_fit_resource(host, res, found->runs) || !hold(res, heap)) {
      if (res != nullptr) res->Release();
      heap->Release();
      refused();
      return nullptr;
    }
    apply_tile_runs(queue, res, heap, found->runs);
    g_count[kPlacedBuffers].fetch_add(1, std::memory_order_relaxed);
    g_tiled_buffers.fetch_add(1, std::memory_order_relaxed);
    heap->Release();
    return res;
  }
  const HRESULT hr = host->CreatePlacedResource(heap, found->offset, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                __uuidof(ID3D12Resource), reinterpret_cast<void**>(&res));
  if (FAILED(hr) || res == nullptr || !hold(res, heap)) {
    if (res != nullptr) res->Release();
    heap->Release();
    refused();
    return nullptr;
  }
  g_count[kPlacedBuffers].fetch_add(1, std::memory_order_relaxed);
  heap->Release();
  return res;
}

bool has_pending_tiled_buffer(ID3D12Heap* heap, u64 offset, u64 size) noexcept {
  return offset == 0 && t_pending_tiled.active && t_pending_tiled.heap == heap && t_pending_tiled.size == size;
}

ID3D12Resource* create_pending_tiled_buffer(ID3D12Device* device, ID3D12Heap* heap, u64 size) {
  const bool match = has_pending_tiled_buffer(heap, 0, size);
  std::vector<TileRun> runs = match ? std::move(t_pending_tiled.runs) : std::vector<TileRun>{};
  t_pending_tiled = {};
  if (!match || device == nullptr) return nullptr;

  D3D12_RESOURCE_DESC desc;
  buffer_desc(size, &desc);
  ID3D12Resource* res = nullptr;
  HRESULT hr = E_FAIL;
#ifdef __ID3D12Device10_INTERFACE_DEFINED__
  ID3D12Device10* d10 = nullptr;
  if (SUCCEEDED(device->QueryInterface(__uuidof(ID3D12Device10), reinterpret_cast<void**>(&d10))) && d10 != nullptr) {
    hr = d10->CreateReservedResource2(&desc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, nullptr, 0, nullptr,
                                      __uuidof(ID3D12Resource), reinterpret_cast<void**>(&res));
    d10->Release();
  } else
#endif
  {
    hr = device->CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, nullptr, __uuidof(ID3D12Resource),
                                        reinterpret_cast<void**>(&res));
  }
  if (FAILED(hr) || res == nullptr || !runs_fit_resource(device, res, runs) || !hold(res, heap)) {
    if (res != nullptr) res->Release();
    return nullptr;
  }
  {
    const std::lock_guard lock(g_mappings_mu);
    g_pending_mappings.emplace_back(res, heap, std::move(runs));
    g_mappings_due.store(true, std::memory_order_release);
  }
  g_tiled_buffers.fetch_add(1, std::memory_order_relaxed);
  return res;
}

bool has_pending_tile_mappings() noexcept { return g_mappings_due.load(std::memory_order_acquire); }

void flush_tile_mappings(ID3D12CommandQueue* queue) {
  if (queue == nullptr || !g_mappings_due.load(std::memory_order_acquire)) return;
  std::vector<PendingMapping> batch;
  {
    const std::lock_guard lock(g_mappings_mu);
    batch.swap(g_pending_mappings);
    g_mappings_due.store(false, std::memory_order_release);
  }
  for (const PendingMapping& m : batch) {
    apply_tile_runs(queue, m.resource(), m.heap(), m.runs());
  }
}

void refused() noexcept {
  t_pending_tiled = {};
  g_count[kRefused].fetch_add(1, std::memory_order_relaxed);
}

bool hold(ID3D12Resource* resource, ID3D12Heap* heap) {
  // {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9}
  static constexpr GUID kKey = {0x8e0b2f64, 0x6c1d, 0x4e57, {0x9a, 0x33, 0x51, 0xd0, 0xc7, 0xa4, 0xe2, 0xb9}};
  // The host takes a reference of its own to the heap and releases it when
  // it destroys the resource.
  const HRESULT hr = resource->SetPrivateDataInterface(kKey, heap);
  if (SUCCEEDED(hr)) return true;
  static std::once_flag said;
  std::call_once(said, [hr] {
    log_text(Level::Warn, kModule,
             std::format("alias pool: a resource placed in its heap could not be made to hold the heap: made on its "
                         "own (said once) error={:#010x}",
                         static_cast<u32>(hr)));
  });
  return false;
}

void buffer_desc(u64 size, D3D12_RESOURCE_DESC* out) noexcept {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = size > 1 ? size : 1;
  d.Height = 1;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  *out = d;
}

void install() {
  static_assert(sizeof(resource::ResourceDesc) == sizeof(D3D12_RESOURCE_DESC));
  resource::ResourceHooks r = resource::resource_hooks();
  r.poolheap_texture = [](usize address, const resource::ResourceDesc* desc, ID3D12Heap** heap, u64* offset) {
    const auto placed = texture(address, *reinterpret_cast<const D3D12_RESOURCE_DESC*>(desc));
    if (!placed) return false;
    *heap = placed->heap;
    *offset = placed->offset;
    return true;
  };
  r.poolheap_hold = [](ID3D12Resource* resource_, ID3D12Heap* heap) { return hold(resource_, heap); };
  r.poolheap_refused = [] { refused(); };
  r.poolheap_gone = [](usize object, usize address) { gone(object, address); };
  r.poolheap_member = [](usize object, usize address, usize end, const resource::ResourceDesc* desc, u64 buffer_size,
                         std::span<const u32> casts) {
    D3D12_RESOURCE_DESC d;
    if (desc != nullptr)
      d = *reinterpret_cast<const D3D12_RESOURCE_DESC*>(desc);
    else
      buffer_desc(buffer_size, &d);
    member(object, address, end, d, casts);
  };
  resource::set_resource_hooks(r);
}

}  // namespace larp::gpu::poolheap
