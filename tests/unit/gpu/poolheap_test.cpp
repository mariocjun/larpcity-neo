// allocators.rs (its own test, and command allocators shared by a thread's
// lists on the host's device) and poolheap.rs (the alias pool's layout, and
// its heaps on the host's device).
#include "larp/gpu/poolheap.h"

#include <d3d12.h>
#include <windows.h>
#ifdef small
#undef small
#endif
#ifdef near
#undef near
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/allocators.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_order.h"
#include "larp/gpu/host_sends.h"
#include "larp/gpu/resource.h"

using namespace larp;
namespace al = larp::gpu::allocators;
namespace ph = larp::gpu::poolheap;
namespace pd = larp::gpu::poolheap::detail;

namespace {

constexpr usize kPage = pd::kPage;
ID3D12Device* g_device = nullptr;

bool host_device() {
  if (g_device != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  return SUCCEEDED(
             create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device))) &&
         g_device != nullptr;
}

// The alias pool's reservation and the pages under it.
constexpr usize kPool = usize{0x7b10} << 32;
constexpr usize kPoolLen = 32 * kPage;
bool g_pool = false;
bool g_busy = false;
u64 g_placement = 1;
std::vector<ph::Page> g_pages;
int g_named = 0;

ph::PoolheapHooks pool_hooks() {
  ph::PoolheapHooks hooks;
  hooks.host_device = [] { return g_device; };
  hooks.host_name = [](ID3D12Object*, std::string_view what) {
    CHECK(what.starts_with("the alias pool 0x7b1000000000+0x200000, heap "));
    ++g_named;
  };
  hooks.regions_pool_range_of = [](usize address, usize* start, usize* end) {
    if (!g_pool || address < kPool || address >= kPool + kPoolLen) return false;
    *start = kPool;
    *end = kPool + kPoolLen;
    return true;
  };
  hooks.regions_pool_placements = [] { return g_placement; };
  hooks.regions_pool_ranges = [] {
    return g_pool ? std::vector<std::pair<usize, usize>>{{kPool, kPool + kPoolLen}}
                  : std::vector<std::pair<usize, usize>>{};
  };
  hooks.regions_pool_pages = [](usize from, usize to, std::vector<ph::Page>* out) {
    if (g_busy) return false;
    for (const ph::Page& p : g_pages)
      if (p.at >= from && p.at < to) out->push_back(p);
    return true;
  };
  return hooks;
}

D3D12_RESOURCE_DESC target_desc(u32 width, u32 height) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = width;
  d.Height = height;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  d.SampleDesc.Count = 1;
  d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  return d;
}

}  // namespace

TEST(gpu_allocators_draining_keeps_the_per_kind_vector_allocation) {
  std::vector<int> allocators;
  allocators.reserve(8);
  allocators.insert(allocators.end(), {1, 2, 3});
  const int* const allocation = allocators.data();
  const usize capacity = allocators.capacity();
  std::vector<int> released;
  al::detail::drain_preserving_capacity(allocators, [&](int allocator) { released.push_back(allocator); });
  CHECK((released == std::vector<int>{1, 2, 3}));
  CHECK(allocators.empty());
  CHECK(allocators.data() == allocation);
  CHECK(allocators.capacity() == capacity);
}

// On the host's device: a thread's lists of a frame record from one
// allocator one after another, two open at once from two; an allocator is
// reset once the thread has let it go and every lease is back.
TEST(gpu_allocators_are_shared_by_a_threads_lists_and_reset_when_every_lease_is_back) {
  const al::AllocatorsHooks before = al::allocators_hooks();
  al::set_allocators_hooks({});
  // With no host there is no allocator.
  if (al::detail::free_count() == 0) {
    std::thread t([] {
      const auto none = al::create(al::kDirect, nullptr);
      CHECK(!none.has_value() && none.error() == E_FAIL);
    });
    t.join();
  }
  if (!host_device()) {
    std::printf("  (no host D3D12 device: the command allocators not tested)\n");
    al::set_allocators_hooks(before);
    return;
  }
  static int made_told, failed;
  made_told = failed = 0;
  al::AllocatorsHooks hooks;
  hooks.host_device = [] { return g_device; };
  hooks.made_at = [](const char* what, u64 bytes, const std::source_location&) {
    CHECK(bytes == 0 &&
          (std::strcmp(what, "command allocator") == 0 || std::strcmp(what, "copy command allocator") == 0));
    ++made_told;
  };
  hooks.host_fail = [](std::string_view) { ++failed; };
  al::set_allocators_hooks(hooks);
  const auto start = al::detail::counts();
  const usize free_start = al::detail::free_count();
  al::Lease kept;
  std::vector<ID3D12GraphicsCommandList*> lists;
  std::thread t([&] {
    auto a = al::create(al::kDirect, g_device);
    if (!a) return;
    lists.push_back(a->second);
    CHECK(static_cast<bool>(a->first));
    // A second list while the first records: a second allocator.
    auto b = al::create(al::kDirect, g_device);
    if (!b) return;
    lists.push_back(b->second);
    CHECK(made_told == 2);
    // The first closed: a list opened now records from its allocator.
    CHECK(SUCCEEDED(a->second->Close()));
    a->first.closed();
    auto c = al::closed_list(al::kDirect, g_device);
    if (!c) return;
    lists.push_back(*c);
    auto opened = al::open(al::kDirect, *c);
    CHECK(opened.has_value() && made_told == 2);
    // The copy queue's lists have allocators of their own.
    auto d = al::create(al::kCopy, g_device);
    if (!d) return;
    lists.push_back(d->second);
    CHECK(made_told == 3);
    for (usize i = 1; i < lists.size(); ++i) CHECK(SUCCEEDED(lists[i]->Close()));
    // The first list's lease outlives the thread (the card may still run it).
    kept = std::move(a->first);
  });
  t.join();
  CHECK(lists.size() == 4 && static_cast<bool>(kept));
  // The thread let its allocators go: the two with no lease out are reset.
  auto now = al::detail::counts();
  CHECK(al::detail::free_count() == free_start + 2);
  CHECK(now[al::detail::kReset] == start[al::detail::kReset] + 2 &&
        now[al::detail::kLists] == start[al::detail::kLists] + 4);
  CHECK(now[al::detail::kAlive] == start[al::detail::kAlive] + 3);
  // The last lease back: the third is.
  kept = al::Lease();
  now = al::detail::counts();
  CHECK(al::detail::free_count() == free_start + 3 && now[al::detail::kReset] == start[al::detail::kReset] + 3);
  CHECK(failed == 0);
  // The next thread takes the kept ones: none is made.
  std::thread again([&] {
    auto a = al::create(al::kDirect, g_device);
    if (!a) return;
    CHECK(made_told == 3 && al::detail::free_count() == free_start + 2);
    CHECK(SUCCEEDED(a->second->Close()));
    a->second->Release();
  });
  again.join();
  CHECK(al::detail::free_count() == free_start + 3);
  for (ID3D12GraphicsCommandList* list : lists) list->Release();
  al::skipped();
  al::log(1.0);
  al::set_allocators_hooks(before);
}

TEST(gpu_poolheap_members_overlap_only_where_they_share_a_page) {
  // A and B share physical page 1; C shares none.
  const pd::Span members[] = {{0, 2 * kPage}, {2 * kPage, 4 * kPage}, {4 * kPage, 6 * kPage}, {8 * kPage, 9 * kPage}};
  const ph::Page pages[] = {{0, {1, 0}},         {kPage, {2, 0}},     {2 * kPage, {1, 0}},
                            {3 * kPage, {3, 0}}, {4 * kPage, {4, 0}}, {5 * kPage, {5, 0}}};
  const auto all = [](usize) { return std::optional(pd::Size{2 * kPage, kPage, 0}); };
  pd::Packing p = pd::pack(members, pages, 1, all);
  // The member with no page under it is left out.
  REQUIRE(p.ones.size() == 3 && p.heaps.size() == 1);
  CHECK(p.ones[0].index == 0 && p.ones[0].offset == 0);
  CHECK(p.ones[1].index == 1 && p.ones[1].offset == 0);
  CHECK(p.ones[2].index == 2 && p.ones[2].offset == 2 * kPage);
  CHECK((p.heaps[0] == std::pair<u64, u64>{4 * kPage, kPage}));
  // Largest first, on its alignment; one the device has no size for is left
  // out; a heap of each kind, the empty one of a page.
  p = pd::pack(members, pages, 3, [](usize index) -> std::optional<pd::Size> {
    if (index == 1) return std::nullopt;
    return pd::Size{index == 0 ? kPage + 1 : 3 * kPage, index == 0 ? kPage : 2 * kPage,
                    index == 0 ? usize{2} : usize{0}};
  });
  REQUIRE(p.ones.size() == 2 && p.heaps.size() == 3);
  CHECK(p.ones[0].index == 0 && p.ones[0].heap == 2 && p.ones[0].offset == 0);
  CHECK(p.ones[1].index == 2 && p.ones[1].heap == 0 && p.ones[1].offset == 0);
  CHECK((p.heaps[0] == std::pair<u64, u64>{4 * kPage, 2 * kPage}));
  CHECK((p.heaps[1] == std::pair<u64, u64>{kPage, kPage}));
  CHECK((p.heaps[2] == std::pair<u64, u64>{2 * kPage, kPage}));
  // Three that share pairwise only through one: A-B and B-C share, A-C do not.
  const ph::Page chained[] = {{0, {1, 0}}, {kPage, {1, 0}}, {2 * kPage, {2, 0}}, {3 * kPage, {2, 0}}};
  const pd::Span joined[] = {{0, kPage}, {kPage, 3 * kPage}, {3 * kPage, 4 * kPage}};
  p = pd::pack(joined, chained, 1,
               [](usize index) { return std::optional(pd::Size{(index == 1 ? 2 : 1) * kPage, kPage, 0}); });
  REQUIRE(p.ones.size() == 3);
  // B (the largest) at 0, A over it, C not over A.
  CHECK(p.ones[1].offset == 0 && p.ones[0].offset == 0 && p.ones[2].offset == kPage);
  CHECK((pd::under(pages, kPage + 5, 3 * kPage) == std::pair<usize, usize>{1, 3}));
  CHECK((pd::under(pages, 6 * kPage, 9 * kPage) == std::pair<usize, usize>{6, 6}));
}

namespace {

constexpr u64 next_multiple_of(u64 v, u64 of) { return (v + of - 1) / of * of; }

using PagesOf = std::vector<std::vector<std::array<usize, 2>>>;

// H_0: shares_of and place_all as they were at 80fb34e (a tree of pages, and
// for each member each end against everything placed: O(n^3)), kept here as
// the oracle the reference placer is held to.
std::vector<bool> oracle_shares(const PagesOf& pages_of) {
  const usize n = pages_of.size();
  std::map<std::array<usize, 2>, std::vector<usize>> by_page;
  for (usize i = 0; i < n; ++i)
    for (const auto& page : pages_of[i]) by_page[page].push_back(i);
  std::vector<bool> shares(n * n, false);
  for (const auto& [page, there] : by_page)
    for (const usize i : there)
      for (const usize j : there) shares[i * n + j] = i != j;
  return shares;
}

pd::Packing oracle_place(std::vector<pd::One> ones, const std::vector<bool>& shares, usize heaps_n) {
  const usize n = ones.size();
  std::vector<usize> order(n);
  for (usize i = 0; i < n; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](usize a, usize b) { return ones[a].size > ones[b].size; });
  struct Taken {
    u64 from, to;
    usize one;
  };
  std::vector<std::vector<Taken>> placed(heaps_n);
  std::vector<std::vector<u64>> ends(heaps_n, std::vector<u64>{0});
  for (const usize i : order) {
    pd::One& one = ones[i];
    std::vector<Taken>& there = placed[one.heap];
    u64 at = 0;
    for (const u64 end : ends[one.heap]) {
      const u64 candidate = next_multiple_of(end, one.alignment);
      if (std::all_of(there.begin(), there.end(), [&](const Taken& t) {
            return t.to <= candidate || t.from >= candidate + one.size || shares[i * n + t.one];
          })) {
        at = candidate;
        break;
      }
    }
    one.offset = at;
    there.push_back(Taken{at, at + one.size, i});
    const u64 end = at + one.size;
    std::vector<u64>& sorted = ends[one.heap];
    const auto spot = std::lower_bound(sorted.begin(), sorted.end(), end);
    if (spot == sorted.end() || *spot != end) sorted.insert(spot, end);
  }
  pd::Packing out;
  for (const std::vector<Taken>& there : placed) {
    u64 top = 0, alignment = 0;
    for (const Taken& t : there) {
      top = std::max(top, t.to);
      alignment = std::max(alignment, ones[t.one].alignment);
    }
    if (there.empty()) alignment = kPage;
    top = next_multiple_of(std::max<u64>(top, kPage), kPage);
    out.heaps.emplace_back(next_multiple_of(top, alignment), alignment);
  }
  out.ones = std::move(ones);
  return out;
}

struct SplitMix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    return z ^ (z >> 31);
  }
  u64 below(u64 n) { return next() % n; }
};

struct Instance {
  std::vector<pd::One> ones;
  PagesOf pages_of;
  usize heaps_n = 1;
};

// As refdiff's gpu-poolheap cases: a few members on few physical pages, odd
// sizes and alignments, one heap or three.
Instance small_case(u64 seed) {
  SplitMix m{seed};
  Instance c;
  c.heaps_n = m.below(2) == 0 ? 1 : 3;
  const usize n = 1 + m.below(14);
  const usize physical = 3 + m.below(24);
  for (usize i = 0; i < n; ++i) {
    u64 size = 0;
    switch (m.below(3)) {
      case 0:
        size = (1 + m.below(8)) * kPage;
        break;
      case 1:
        size = (1 + m.below(40)) * 4096;
        break;
      default:
        size = 1 + m.below(2'000'000);
        break;
    }
    c.ones.push_back(pd::One{i, size, u64{kPage} << m.below(3), c.heaps_n == 1 ? 0 : m.below(3), 0});
    auto& mine = c.pages_of.emplace_back();
    for (usize p = 0, k = 1 + m.below(6); p < k; ++p) mine.push_back({m.below(physical), 0x77});
  }
  return c;
}

// A frame's render graph as the title lays it out: `n` resources living over
// spans of `passes` passes, given physical pages by the title so that two
// whose passes overlap share none (pages free at a resource's first pass go
// to it, lowest first, the rest are new). The host copies' sizes differ from
// the title's (other tiling), and about one in ten (MSAA) is on 4 MiB.
Instance render_graph(u64 seed, usize n, usize passes) {
  SplitMix m{seed};
  struct Life {
    usize first, last, pages;
  };
  static constexpr usize kPages[] = {1, 2, 4, 8, 16, 16, 32, 32, 64, 128, 130, 256};
  std::vector<Life> lives(n);
  for (Life& l : lives) {
    l.first = m.below(passes);
    const usize span = 1 + (m.below(4) == 0 ? m.below(passes / 2) : m.below(passes / 8 + 1));
    l.last = std::min(passes - 1, l.first + span);
    l.pages = kPages[m.below(std::size(kPages))];
  }
  std::vector<usize> by_first(n);
  for (usize i = 0; i < n; ++i) by_first[i] = i;
  std::stable_sort(by_first.begin(), by_first.end(), [&](usize a, usize b) { return lives[a].first < lives[b].first; });
  // Each physical page: the pass after which it is free again.
  std::vector<usize> free_after;
  Instance c;
  c.pages_of.resize(n);
  for (const usize i : by_first) {
    const Life& l = lives[i];
    for (usize p = 0; p < free_after.size() && c.pages_of[i].size() < l.pages; ++p)
      if (free_after[p] < l.first) {
        free_after[p] = l.last;
        c.pages_of[i].push_back({p, 0x77});
      }
    while (c.pages_of[i].size() < l.pages) {
      c.pages_of[i].push_back({free_after.size(), 0x77});
      free_after.push_back(l.last);
    }
  }
  static constexpr u64 kScale[] = {3, 4, 4, 4, 5};  // quarters
  for (usize i = 0; i < n; ++i) {
    const u64 size = next_multiple_of(lives[i].pages * kPage * kScale[m.below(std::size(kScale))] / 4, kPage);
    const u64 alignment = m.below(10) == 0 ? u64{4} << 20 : kPage;
    c.ones.push_back(pd::One{i, size, alignment, 0, 0});
  }
  return c;
}

// A densely overlapping frame trace: most resources span half to nearly the
// whole frame (long-lived G-buffer, shadow and history targets with shorter
// transient passes weaving around them), so ~75-85% of resource pairs conflict
// simultaneously while preserving real aliasing structure.
Instance dense_render_graph(u64 seed, usize n, usize passes) {
  SplitMix m{seed};
  struct Life {
    usize first, last, pages;
  };
  static constexpr usize kPages[] = {1, 2, 4, 8, 16, 16, 32, 32, 64, 128, 130, 256};
  std::vector<Life> lives(n);
  for (Life& l : lives) {
    const u64 bucket = m.below(20);
    usize span = 1;
    if (bucket < 11) {
      // 55% long-lived: 50%..95% of the frame.
      const usize lo = std::max<usize>(1, passes / 2);
      const usize hi = std::max<usize>(lo + 1, passes - passes / 20);
      span = lo + m.below(hi - lo);
    } else if (bucket < 17) {
      // 30% medium-lived: 25%..55% of the frame.
      const usize lo = std::max<usize>(1, passes / 4);
      const usize hi = std::max<usize>(lo + 1, passes / 2 + passes / 20);
      span = lo + m.below(hi - lo);
    } else {
      // 15% short-lived: 1..25% of the frame.
      span = 1 + m.below(std::max<usize>(1, passes / 4));
    }
    if (span >= passes) span = passes - 1;
    l.first = m.below(passes - span);
    l.last = l.first + span;
    l.pages = kPages[m.below(std::size(kPages))];
  }
  std::vector<usize> by_first(n);
  for (usize i = 0; i < n; ++i) by_first[i] = i;
  std::stable_sort(by_first.begin(), by_first.end(), [&](usize a, usize b) { return lives[a].first < lives[b].first; });
  std::vector<usize> free_after;
  Instance c;
  c.pages_of.resize(n);
  for (const usize i : by_first) {
    const Life& l = lives[i];
    for (usize p = 0; p < free_after.size() && c.pages_of[i].size() < l.pages; ++p)
      if (free_after[p] < l.first) {
        free_after[p] = l.last;
        c.pages_of[i].push_back({p, 0x77});
      }
    while (c.pages_of[i].size() < l.pages) {
      c.pages_of[i].push_back({free_after.size(), 0x77});
      free_after.push_back(l.last);
    }
  }
  static constexpr u64 kScale[] = {3, 4, 4, 4, 5};  // quarters
  for (usize i = 0; i < n; ++i) {
    const u64 size = next_multiple_of(lives[i].pages * kPage * kScale[m.below(std::size(kScale))] / 4, kPage);
    const u64 alignment = m.below(10) == 0 ? u64{4} << 20 : kPage;
    c.ones.push_back(pd::One{i, size, alignment, 0, 0});
  }
  return c;
}

// A densely overlapping multi-wave render-target trace: large targets (1-16 MiB,
// 10% 4 MiB MSAA alignment) spanning 25%-65% of a compact 24-pass frame, creating
// both high simultaneous lifetime overlap AND heavy physical-page reuse across waves.
Instance dense_wave_graph(u64 seed, usize n, usize passes) {
  SplitMix m{seed};
  struct Life {
    usize first, last, pages;
  };
  static constexpr usize kPages[] = {16, 32, 32, 64, 64, 128, 128, 256};
  std::vector<Life> lives(n);
  for (Life& l : lives) {
    const usize lo = std::max<usize>(1, passes / 4);
    const usize hi = std::max<usize>(lo + 1, passes * 2 / 3);
    usize span = lo + m.below(hi - lo);
    if (span >= passes) span = passes - 1;
    l.first = m.below(passes - span);
    l.last = l.first + span;
    l.pages = kPages[m.below(std::size(kPages))];
  }
  std::vector<usize> by_first(n);
  for (usize i = 0; i < n; ++i) by_first[i] = i;
  std::stable_sort(by_first.begin(), by_first.end(), [&](usize a, usize b) { return lives[a].first < lives[b].first; });
  std::vector<usize> free_after;
  Instance c;
  c.pages_of.resize(n);
  for (const usize i : by_first) {
    const Life& l = lives[i];
    for (usize p = 0; p < free_after.size() && c.pages_of[i].size() < l.pages; ++p)
      if (free_after[p] < l.first) {
        free_after[p] = l.last;
        c.pages_of[i].push_back({p, 0x77});
      }
    while (c.pages_of[i].size() < l.pages) {
      c.pages_of[i].push_back({free_after.size(), 0x77});
      free_after.push_back(l.last);
    }
  }
  static constexpr u64 kScale[] = {3, 4, 4, 4, 5};  // quarters
  for (usize i = 0; i < n; ++i) {
    const u64 size = next_multiple_of(lives[i].pages * kPage * kScale[m.below(std::size(kScale))] / 4, kPage);
    const u64 alignment = m.below(10) == 0 ? u64{4} << 20 : kPage;
    c.ones.push_back(pd::One{i, size, alignment, 0, 0});
  }
  return c;
}

double conflict_pct(const pd::BitMatrix& shares) {
  const usize n = shares.size();
  if (n < 2) return 0.0;
  u64 conflicts = 0;
  for (usize a = 0; a < n; ++a)
    for (usize b = a + 1; b < n; ++b)
      if (!shares.test(a, b)) ++conflicts;
  const u64 pairs = static_cast<u64>(n) * static_cast<u64>(n - 1) / 2;
  return 100.0 * static_cast<double>(conflicts) / static_cast<double>(pairs);
}

// Every member on its alignment and inside its heap, and none overlapping one
// it shares no page with.
bool sound(const pd::Packing& p, const pd::BitMatrix& shares) {
  for (usize a = 0; a < p.ones.size(); ++a) {
    const pd::One& x = p.ones[a];
    if (x.offset % x.alignment != 0 || x.offset + x.size > p.heaps[x.heap].first) return false;
    if (p.heaps[x.heap].first % p.heaps[x.heap].second != 0) return false;
    for (usize b = a + 1; b < p.ones.size(); ++b) {
      const pd::One& y = p.ones[b];
      if (x.heap == y.heap && !shares.test(a, b) && x.offset < y.offset + y.size && y.offset < x.offset + x.size)
        return false;
    }
  }
  return true;
}

bool same_packing(const pd::Packing& a, const pd::Packing& b) {
  if (a.heaps != b.heaps || a.ones.size() != b.ones.size()) return false;
  for (usize i = 0; i < a.ones.size(); ++i) {
    const pd::One &x = a.ones[i], &y = b.ones[i];
    if (x.index != y.index || x.size != y.size || x.alignment != y.alignment || x.heap != y.heap ||
        x.offset != y.offset)
      return false;
  }
  return true;
}

bool same_bits(const pd::BitMatrix& m, const std::vector<bool>& v) {
  const usize n = m.size();
  if (v.size() != n * n) return false;
  for (usize i = 0; i < n; ++i)
    for (usize j = 0; j < n; ++j)
      if (m.test(i, j) != v[i * n + j]) return false;
  return true;
}

u64 total(const pd::Packing& p) {
  u64 t = 0;
  for (const auto& h : p.heaps) t += h.first;
  return t;
}

// One instance through H_0, the reference placer and the portfolio: what each
// packs, and whether it holds.
struct Outcome {
  bool shares_same = false, reference_same = false, min_sound = false, min_not_more = false;
  u64 base = 0, opt = 0, bound = 0;
};
Outcome run(const Instance& c) {
  Outcome o;
  const std::vector<bool> old_shares = oracle_shares(c.pages_of);
  const pd::BitMatrix shares = pd::shares_of(c.pages_of);
  o.shares_same = same_bits(shares, old_shares);
  const pd::Packing h0 = oracle_place(c.ones, old_shares, c.heaps_n);
  const pd::Packing ref = pd::place_all(pd::Sharing{c.ones, shares}, c.heaps_n);
  const pd::Packing min = pd::place_min(pd::Sharing{c.ones, shares}, c.heaps_n);
  o.reference_same = same_packing(h0, ref);
  o.min_sound = sound(min, shares) && min.ones.size() == h0.ones.size();
  o.min_not_more = min.heaps.size() == h0.heaps.size();
  for (usize h = 0; h < h0.heaps.size() && o.min_not_more; ++h)
    o.min_not_more = min.heaps[h].first <= h0.heaps[h].first && min.heaps[h].second == h0.heaps[h].second;
  o.base = total(h0);
  o.opt = total(min);
  for (const u64 b : min.bounds) o.bound += b;
  return o;
}

}  // namespace

// The reference placer (O(n^2)) and shares_of (sorted runs into rows of bits)
// give H_0's layout to the byte; the portfolio's layouts hold (aligned, inside
// the heap, nothing overlapping what it shares no page with) and never take
// more bytes a heap.
TEST(gpu_poolheap_reference_matches_the_old_placer_and_the_portfolio_never_packs_more) {
  usize better = 0;
  for (u64 seed = 1; seed <= 400; ++seed) {
    const Outcome o = run(small_case(seed));
    CHECK(o.shares_same && o.reference_same && o.min_sound && o.min_not_more);
    better += o.opt < o.base ? 1 : 0;
  }
  for (u64 seed = 1; seed <= 20; ++seed) {
    const Outcome o = run(render_graph(seed * 7919, 40 + seed * 8, 60 + seed * 4));
    CHECK(o.shares_same && o.reference_same && o.min_sound && o.min_not_more);
    CHECK(o.opt >= o.bound);
    better += o.opt < o.base ? 1 : 0;
  }
  const Outcome big = run(render_graph(641, 641, 220));
  CHECK(big.shares_same && big.reference_same && big.min_sound && big.min_not_more && big.opt >= big.bound);
  better += big.opt < big.base ? 1 : 0;
  for (u64 seed = 1; seed <= 4; ++seed) {
    const Instance dense = dense_render_graph(0xde15e000 + seed, seed <= 2 ? 256 : 641, 100);
    const Outcome o = run(dense);
    CHECK(o.shares_same && o.reference_same && o.min_sound && o.min_not_more && o.opt >= o.bound);
    better += o.opt < o.base ? 1 : 0;
  }
  for (u64 seed = 1; seed <= 2; ++seed) {
    const Instance wave = dense_wave_graph(0x7a7e0000 + seed, seed == 1 ? 256 : 641, 24);
    const Outcome o = run(wave);
    CHECK(o.shares_same && o.reference_same && o.min_sound && o.min_not_more && o.opt >= o.bound);
    better += o.opt < o.base ? 1 : 0;
  }
  std::printf("  (portfolio smaller than the reference in %zu of 427 cases)\n", better);
}

// The five members of poolheap_win.cpp's compile-time proof, through
// place_min: the reference's 36 MiB, the portfolio's 30, the bound's 30.
TEST(gpu_poolheap_portfolio_reaches_the_bound_the_reference_misses) {
  constexpr u64 kMiB = u64{1} << 20;
  pd::Sharing s;
  const u64 sizes[] = {10, 10, 10, 16, 14};
  for (usize i = 0; i < 5; ++i) s.ones.push_back(pd::One{i, sizes[i] * kMiB, kPage, 0, 0});
  s.shares = pd::BitMatrix(5);
  const std::pair<usize, usize> apart[] = {{0, 1}, {0, 2}, {1, 2}, {3, 4}, {0, 3}};
  for (usize a = 0; a < 5; ++a)
    for (usize b = 0; b < 5; ++b)
      if (a != b &&
          std::find(std::begin(apart), std::end(apart), std::pair(std::min(a, b), std::max(a, b))) == std::end(apart))
        s.shares.set(a, b);
  const pd::Packing ref = pd::place_all(s, 1);
  const pd::Packing min = pd::place_min(s, 1);
  CHECK(ref.heaps[0].first == 36 * kMiB);
  CHECK(min.heaps[0].first == 30 * kMiB && min.bounds.size() == 1 && min.bounds[0] == 30 * kMiB);
  CHECK(sound(min, s.shares) && sound(ref, s.shares));
  // The reference's own layout (H_0's offsets) for it.
  std::vector<bool> shares(25, false);
  for (usize a = 0; a < 5; ++a)
    for (usize b = 0; b < 5; ++b) shares[a * 5 + b] = s.shares.test(a, b);
  CHECK(same_packing(oracle_place(s.ones, shares, 1), ref));
}

// LARP_POOLHEAP_BENCH=1: H_0, the reference placer and the portfolio timed on
// 20 render graphs, 10 pools of 641 members, 10 densely overlapping traces
// (5 mid-size + 5 641-member), and 5 dense multi-wave aliasing traces (each
// instance counterbalanced A B C C B A, plus placement-only ref vs smallest).
TEST(gpu_poolheap_bench) {
  const char* const on = std::getenv("LARP_POOLHEAP_BENCH");
  if (on == nullptr || std::strcmp(on, "1") != 0) return;
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
  std::printf(
      "  case n conflict_pct base_bytes opt_bytes clique_LB_bytes base_ms ref_ms opt_ms ref_place_ms opt_place_ms ok\n");
  for (usize k = 0; k < 45; ++k) {
    const char* tag = "rg";
    Instance c;
    if (k < 20) {
      tag = "rg";
      c = render_graph(0xbeef0000 + k, 40 + k * 10, 60 + k * 5);
    } else if (k < 30) {
      tag = "pool";
      c = render_graph(0x5eed0000 + k, 641, 220);
    } else if (k < 35) {
      tag = "dense";
      c = dense_render_graph(0xde150000 + k, 160 + (k - 30) * 40, 80);
    } else if (k < 40) {
      tag = "densepool";
      c = dense_render_graph(0xde150000 + k, 641, 120);
    } else {
      static constexpr usize kWaveN[] = {256, 384, 512, 641, 641};
      tag = "densewave";
      c = dense_wave_graph(0x7a7e0000 + k, kWaveN[k - 40], 24);
    }
    const pd::BitMatrix shares = pd::shares_of(c.pages_of);
    const double density = conflict_pct(shares);
    const Outcome o = run(c);
    std::array<double, 5> samples[3]{};
    for (usize r = 0; r < 5; ++r) {
      double pair[3] = {0, 0, 0};
      for (const int which : {0, 1, 2, 2, 1, 0}) {
        const Clock::time_point start = Clock::now();
        u64 sink = 0;
        if (which == 0) sink = total(oracle_place(c.ones, oracle_shares(c.pages_of), c.heaps_n));
        if (which == 1) sink = total(pd::place_all(pd::Sharing{c.ones, pd::shares_of(c.pages_of)}, c.heaps_n));
        if (which == 2) sink = total(pd::place_min(pd::Sharing{c.ones, pd::shares_of(c.pages_of)}, c.heaps_n));
        pair[which] += ms(Clock::now() - start) / 2;
        CHECK(sink != 0);
      }
      for (int w = 0; w < 3; ++w) samples[w][r] = pair[w];
    }
    // Placement-only timing (precomputed Sharing, counterbalanced ABBA).
    std::array<double, 5> place_samples[2]{};
    for (usize r = 0; r < 5; ++r) {
      double pair[2] = {0, 0};
      for (const int which : {0, 1, 1, 0}) {
        pd::Sharing s{c.ones, shares};
        const Clock::time_point start = Clock::now();
        const u64 sink = which == 0 ? total(pd::place_all(std::move(s), c.heaps_n))
                                    : total(pd::place_min(std::move(s), c.heaps_n));
        pair[which] += ms(Clock::now() - start) / 2;
        CHECK(sink != 0);
      }
      for (int w = 0; w < 2; ++w) place_samples[w][r] = pair[w];
    }
    for (int w = 0; w < 3; ++w) std::sort(samples[w].begin(), samples[w].end());
    for (int w = 0; w < 2; ++w) std::sort(place_samples[w].begin(), place_samples[w].end());
    std::printf("  %s%02zu %zu %.1f %llu %llu %llu %.3f %.3f %.3f %.3f %.3f %d\n", tag, k, c.ones.size(), density,
                static_cast<unsigned long long>(o.base), static_cast<unsigned long long>(o.opt),
                static_cast<unsigned long long>(o.bound), samples[0][2], samples[1][2], samples[2][2],
                place_samples[0][2], place_samples[1][2],
                o.shares_same && o.reference_same && o.min_sound && o.min_not_more ? 1 : 0);
    CHECK(o.shares_same && o.reference_same && o.min_sound && o.min_not_more);
  }
}

// On the host's device: the pool's members placed in heaps of the layout's.
TEST(gpu_poolheap_places_the_pools_host_copies_in_its_heaps) {
  const ph::PoolheapHooks before = ph::poolheap_hooks();
  pd::reset();
  g_pool = false;
  ph::set_poolheap_hooks(pool_hooks());
  const D3D12_RESOURCE_DESC target = target_desc(256, 256);
  // Outside the pool: no member, no place.
  ph::member(1, kPool, kPool + 4 * kPage, target, {});
  CHECK(!ph::texture(kPool, target).has_value());
  if (!host_device()) {
    std::printf("  (no host D3D12 device: the alias pool's heaps not tested)\n");
    ph::set_poolheap_hooks(before);
    return;
  }
  // A card with no room for a host copy each.
  const gpu::cardmem::CardmemHooks card_before = gpu::cardmem::cardmem_hooks();
  gpu::cardmem::CardmemHooks card;
  card.host_initialized = [] { return true; };
  card.host_video_memory = [](std::array<u64, 4>* out) {
    *out = {u64{4} << 30, 0, 0, 0};
    return true;
  };
  gpu::cardmem::set_cardmem_hooks(card);
  gpu::cardmem::detail::reset();
  if (!gpu::cardmem::share_pool()) {
    std::printf("  (LARP_ALIAS_SHARE says no sharing: the alias pool's heaps not tested)\n");
  } else {
    g_pool = true;
    g_busy = false;
    g_placement = 1;
    g_named = 0;
    g_pages.clear();
    // Two targets on the same four physical pages, a third on its own, and a
    // buffer.
    for (usize i = 0; i < 4; ++i) g_pages.push_back({kPool + i * kPage, {i + 1, 0}});
    for (usize i = 0; i < 4; ++i) g_pages.push_back({kPool + (4 + i) * kPage, {i + 1, 0}});
    for (usize i = 0; i < 4; ++i) g_pages.push_back({kPool + (8 + i) * kPage, {i + 9, 0}});
    for (usize i = 0; i < 2; ++i) g_pages.push_back({kPool + (16 + i) * kPage, {i + 20, 0}});
    const u32 casts[] = {static_cast<u32>(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)};
    ph::member(1, kPool, kPool + 4 * kPage, target, casts);
    ph::member(2, kPool + 4 * kPage, kPool + 8 * kPage, target, {});
    ph::member(3, kPool + 8 * kPage, kPool + 12 * kPage, target, {});
    D3D12_RESOURCE_DESC buffer;
    ph::buffer_desc(2 * kPage, &buffer);
    CHECK(buffer.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && buffer.Width == 2 * kPage &&
          buffer.Flags == D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    ph::member(4, kPool + 16 * kPage, kPool + 18 * kPage, buffer, {});
    // One with no pages under it.
    ph::member(5, kPool + 24 * kPage, kPool + 25 * kPage, target, {});
    const auto a = ph::texture(kPool, target);
    const auto b = ph::texture(kPool + 4 * kPage, target);
    const auto c = ph::texture(kPool + 8 * kPage, target);
    const auto d = ph::buffer(kPool + 16 * kPage, 2 * kPage);
    REQUIRE(a.has_value() && b.has_value() && c.has_value() && d.has_value());
    CHECK(a->heap == b->heap && a->heap == c->heap && a->offset == b->offset && c->offset != a->offset);
    const u64 takes = g_device->GetResourceAllocationInfo(0, 1, &target).SizeInBytes;
    CHECK(c->offset >= a->offset + takes || c->offset + takes <= a->offset);
    auto counts = pd::counts();
    CHECK(counts[pd::kLaidOut] == 1 && counts[pd::kPlacedTextures] == 3 && counts[pd::kPlacedBuffers] == 1);
    const auto last = pd::last();
    CHECK(last[0] == 4 && last[1] >= 3 * takes + 2 * kPage && last[2] < last[1] && last[2] >= 2 * takes + 2 * kPage);
    CHECK(g_named >= 1);
    // The member with no pages, one made after the layout, and a description
    // that is not the one laid out: memory of their own.
    CHECK(!ph::texture(kPool + 24 * kPage, target).has_value());
    ph::member(6, kPool + 12 * kPage, kPool + 16 * kPage, target, {});
    CHECK(!ph::texture(kPool + 12 * kPage, target).has_value());
    CHECK(!ph::texture(kPool, target_desc(128, 128)).has_value());
    CHECK(!ph::buffer(kPool + 16 * kPage, kPage).has_value());
    counts = pd::counts();
    CHECK(counts[pd::kLate] == 2 && counts[pd::kUnlike] == 2 && counts[pd::kLaidOut] == 1);
    // A texture placed there holds its heap.
    ID3D12Resource* placed = nullptr;
    CHECK(SUCCEEDED(g_device->CreatePlacedResource(a->heap, a->offset, &target, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                                   nullptr, __uuidof(ID3D12Resource),
                                                   reinterpret_cast<void**>(&placed))));
    if (placed != nullptr) {
      CHECK(ph::hold(placed, a->heap));
      placed->Release();
    }
    ph::refused();
    CHECK(pd::counts()[pd::kRefused] == 1);
    // The title places the pool again: a new layout, once the pages can be asked.
    g_placement = 2;
    g_busy = true;
    CHECK(!ph::texture(kPool, target).has_value());
    CHECK(pd::counts()[pd::kBusy] == 1);
    g_busy = false;
    // An object gone is no member: the layout has the other one made at its address.
    ph::gone(99, kPool);
    ph::gone(6, kPool + 12 * kPage);
    const auto again = ph::texture(kPool, target);
    CHECK(again.has_value() && pd::counts()[pd::kLaidOut] == 2 && pd::last()[0] == 4);
    if (again) again->heap->Release();
    for (const auto& held : {a, b, c, d}) held->heap->Release();

    // install() puts the pool behind the resources' table.
    const gpu::resource::ResourceHooks resource_before = gpu::resource::resource_hooks();
    ph::install();
    const gpu::resource::ResourceHooks r = gpu::resource::resource_hooks();
    gpu::resource::ResourceDesc rd{};
    std::memcpy(&rd, &target, sizeof rd);
    ID3D12Heap* heap = nullptr;
    u64 offset = ~u64{0};
    CHECK(r.poolheap_texture(kPool + 4 * kPage, &rd, &heap, &offset) && heap != nullptr && offset != ~u64{0});
    if (heap != nullptr) heap->Release();
    r.poolheap_gone(4, kPool + 16 * kPage);
    r.poolheap_member(7, kPool + 16 * kPage, kPool + 18 * kPage, nullptr, 2 * kPage, {});
    g_placement = 3;
    const auto e = ph::buffer(kPool + 16 * kPage, 2 * kPage);
    CHECK(e.has_value());
    if (e) e->heap->Release();
    r.poolheap_refused();
    CHECK(pd::counts()[pd::kRefused] == 2);
    gpu::resource::set_resource_hooks(resource_before);
  }
  g_pool = false;
  pd::reset();
  gpu::cardmem::set_cardmem_hooks(card_before);
  gpu::cardmem::detail::reset();
  ph::set_poolheap_hooks(before);
}

TEST(gpu_poolheap_coalesce_tile_runs_merges_only_contiguous_virtual_and_physical_stretches) {
  CHECK(pd::coalesce_tile_runs(std::span<const pd::TileMapping>{}).empty());
  CHECK(pd::coalesce_tile_runs(std::span<const u32>{}).empty());

  const u32 dense[] = {4, 5, 6, 0, 1, 9};
  const std::vector<pd::TileRun> dense_runs = pd::coalesce_tile_runs(std::span<const u32>(dense));
  const std::vector<pd::TileRun> expected_dense = {{0, 4, 3}, {3, 0, 2}, {5, 9, 1}};
  CHECK(dense_runs == expected_dense);

  // Repeated physical heap tile across consecutive virtual tiles must stay split.
  const u32 repeated[] = {7, 7, 8};
  const std::vector<pd::TileRun> rep_runs = pd::coalesce_tile_runs(std::span<const u32>(repeated));
  const std::vector<pd::TileRun> expected_rep = {{0, 7, 1}, {1, 7, 2}};
  CHECK(rep_runs == expected_rep);

  // Unmapped virtual gap (virtual tile 2 missing) must NOT coalesce across virtual tile 2,
  // even when physical heap tiles 5 and 6 are adjacent.
  const pd::TileMapping gapped[] = {{0, 4}, {1, 5}, {3, 6}, {4, 7}};
  const std::vector<pd::TileRun> gapped_runs = pd::coalesce_tile_runs(std::span<const pd::TileMapping>(gapped));
  const std::vector<pd::TileRun> expected_gapped = {{0, 4, 2}, {3, 6, 2}};
  CHECK(gapped_runs == expected_gapped);

  // Unsorted / duplicate virtual tile entries normalize deterministically before coalescing.
  const pd::TileMapping unsorted[] = {{2, 12}, {0, 10}, {1, 99}, {1, 11}};
  const std::vector<pd::TileRun> norm_runs = pd::coalesce_tile_runs(std::span<const pd::TileMapping>(unsorted));
  const std::vector<pd::TileRun> expected_norm = {{0, 10, 3}};
  CHECK(norm_runs == expected_norm);
}

TEST(gpu_poolheap_tiled_packing_shrinks_footprint_and_preserves_page_sharing_invariant) {
  // 1. 5-cycle (C_5) of 5 buffers of 2 pages each over 5 physical pages {0..4}:
  //    Contiguous interval packing provably requires >= 6 pages (384 KiB),
  //    while 64 KiB page-by-page tiled placement uses the exact 5 pages (320 KiB).
  std::vector<pd::Span> c5_spans;
  std::vector<ph::Page> c5_pages;
  for (usize i = 0; i < 5; ++i) {
    const usize base = i * 2 * kPage;
    c5_spans.push_back({base, base + 2 * kPage});
    c5_pages.push_back({base, {i, 1}});
    c5_pages.push_back({base + kPage, {(i + 1) % 5, 1}});
  }
  const pd::Packing placed_c5 =
      pd::pack(c5_spans, c5_pages, 1, [](usize) { return std::optional(pd::Size{2 * kPage, kPage, 0}); });
  const pd::TiledPacking tiled_c5 = pd::pack_tiled(
      c5_spans, c5_pages, 1, [](usize) { return std::optional(pd::Size{2 * kPage, kPage, 0}); },
      [](usize) { return true; });
  REQUIRE(placed_c5.heaps.size() == 1 && tiled_c5.heaps.size() == 1);
  CHECK(placed_c5.heaps[0].first == 6 * kPage);
  CHECK(tiled_c5.heaps[0].first == 5 * kPage);
  CHECK(tiled_c5.heaps[0].first < placed_c5.heaps[0].first);
  REQUIRE(tiled_c5.ones.size() == 5);
  for (usize i = 0; i < 4; ++i) CHECK(tiled_c5.ones[i].runs.size() == 1 && tiled_c5.ones[i].runs[0].count == 2);
  CHECK(tiled_c5.ones[4].runs.size() == 2);

  // 2. Sparse virtual gaps + scattered physical pages: 4 buffers of 8 virtual pages (512 KiB each = 2 MiB virtual)
  //    with only 10 distinct physical pages mapped at the ends of each buffer.
  std::vector<pd::Span> gap_spans;
  std::vector<ph::Page> gap_pages;
  for (usize i = 0; i < 4; ++i) {
    const usize base = i * 8 * kPage;
    gap_spans.push_back({base, base + 8 * kPage});
    gap_pages.push_back({base, {2 * i, 2}});
    gap_pages.push_back({base + kPage, {2 * i + 1, 2}});
    gap_pages.push_back({base + 7 * kPage, {8 + (i % 2), 2}});
  }
  const pd::Packing placed_gap =
      pd::pack(gap_spans, gap_pages, 1, [](usize) { return std::optional(pd::Size{8 * kPage, kPage, 0}); });
  const pd::TiledPacking tiled_gap = pd::pack_tiled(
      gap_spans, gap_pages, 1, [](usize) { return std::optional(pd::Size{8 * kPage, kPage, 0}); },
      [](usize) { return true; });
  CHECK(placed_gap.heaps[0].first >= 16 * kPage);
  CHECK(tiled_gap.heaps[0].first == 6 * kPage);

  // 2b. Buffer-only / page-sharing regression: two pass-disjoint 16-page buffers (1.00 MiB each) sharing 1 physical
  //     page {P0} (A = {P0, P1..P15}, B = {P0, Q1..Q15}, whole_tiles == 0) must reuse each other's tiles and take
  //     16 * kPage (1.00 MiB <= placed), never 31 * kPage (tested with both lowest and highest shared page IDs).
  for (const usize shared_id : {usize{0}, usize{999}}) {
    const pd::Span share16_spans[] = {{0, 16 * kPage}, {16 * kPage, 32 * kPage}};
    std::vector<ph::Page> share16_pages;
    share16_pages.push_back({0, {shared_id, 3}});
    for (usize p = 1; p < 16; ++p) share16_pages.push_back({p * kPage, {10 + p, 3}});
    share16_pages.push_back({16 * kPage, {shared_id, 3}});
    for (usize p = 1; p < 16; ++p) share16_pages.push_back({(16 + p) * kPage, {110 + p, 3}});
    const auto sz16 = [](usize) { return std::optional(pd::Size{16 * kPage, kPage, 0}); };
    const pd::Packing placed16 = pd::pack(share16_spans, share16_pages, 1, sz16);
    const pd::TiledPacking tiled16 = pd::pack_tiled(share16_spans, share16_pages, 1, sz16, [](usize) { return true; });
    REQUIRE(placed16.heaps.size() == 1 && tiled16.heaps.size() == 1 && tiled16.ones.size() == 2);
    CHECK(placed16.heaps[0].first == 16 * kPage);
    CHECK(tiled16.heaps[0].first == 16 * kPage);
    CHECK(tiled16.heaps[0].first <= placed16.heaps[0].first);
    for (const pd::TiledOne& o : tiled16.ones) {
      std::vector<bool> seen(16, false);
      usize count = 0;
      for (const pd::TileRun& r : o.runs) {
        for (u32 c = 0; c < r.count; ++c) {
          REQUIRE(r.heap_tile + c < 16 && !seen[r.heap_tile + c]);
          seen[r.heap_tile + c] = true;
          ++count;
        }
      }
      CHECK(count == 16);
    }
  }

  // 3. 200 randomized mixed pools (whole aligned textures + 64 KiB tiled buffers):
  //    verify zero non-sharing overlap on any 64 KiB heap tile, alignment preservation,
  //    and distinct heap tiles per distinct physical page within each buffer.
  u64 seed = 0x2545'f491'4f6c'dd1dull;
  const auto rnd = [&](u64 mod) {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return seed % mod;
  };
  for (usize trial = 0; trial < 200; ++trial) {
    const usize n = 2 + static_cast<usize>(rnd(28));
    const usize phys_pool = 4 + static_cast<usize>(rnd(48));
    std::vector<pd::Span> spans;
    std::vector<ph::Page> pages;
    std::vector<bool> is_buf(n, false);
    std::vector<u64> sizes(n, 0);
    std::vector<u64> aligns(n, kPage);
    usize cursor = 0;
    for (usize i = 0; i < n; ++i) {
      const usize vpages = 1 + static_cast<usize>(rnd(8));
      is_buf[i] = rnd(4) != 0;
      aligns[i] = is_buf[i] ? kPage : (kPage << rnd(3));
      sizes[i] = is_buf[i] ? (vpages * kPage) : ((vpages + static_cast<usize>(rnd(3))) * kPage);
      const usize start = cursor;
      const usize end = start + vpages * kPage;
      spans.push_back({start, end});
      for (usize v = 0; v < vpages; ++v) {
        if (v == 0 || rnd(4) != 0) {
          pages.push_back({start + v * kPage, {static_cast<usize>(rnd(phys_pool)), 9}});
        }
      }
      cursor = end + kPage;
    }
    const pd::TiledPacking tp = pd::pack_tiled(
        spans, pages, 1, [&](usize idx) { return std::optional(pd::Size{sizes[idx], aligns[idx], 0}); },
        [&](usize idx) { return is_buf[idx]; });
    const pd::TiledPacking tp_min = pd::pack_tiled(
        spans, pages, 1, [&](usize idx) { return std::optional(pd::Size{sizes[idx], aligns[idx], 0}); },
        [&](usize idx) { return is_buf[idx]; }, pd::Placer::Smallest);
    REQUIRE(tp.heaps.size() == 1 && tp_min.heaps.size() == 1);
    CHECK(tp_min.heaps[0].first <= tp.heaps[0].first);
    for (const pd::TiledPacking* candidate : {&tp, &tp_min}) {
      const usize heap_tiles = static_cast<usize>(candidate->heaps[0].first / kPage);
      std::vector<std::vector<std::array<usize, 2>>> member_pages(candidate->ones.size());
      for (usize k = 0; k < candidate->ones.size(); ++k) {
        const auto [f, l] =
            pd::under(pages, spans[candidate->ones[k].index].address, spans[candidate->ones[k].index].end);
        for (usize p = f; p < l; ++p) member_pages[k].push_back(pages[p].page);
      }
      const pd::BitMatrix shares = pd::shares_of(member_pages);
      std::vector<std::vector<usize>> on_tile(heap_tiles);
      for (usize k = 0; k < candidate->ones.size(); ++k) {
        const pd::TiledOne& o = candidate->ones[k];
        if (!o.tiled) {
          CHECK(o.offset % o.alignment == 0);
          const usize t0 = static_cast<usize>(o.offset / kPage);
          const usize t1 = static_cast<usize>((o.offset + o.size + kPage - 1) / kPage);
          REQUIRE(t1 <= heap_tiles);
          for (usize t = t0; t < t1; ++t) on_tile[t].push_back(k);
        } else {
          CHECK(!o.runs.empty());
          for (const pd::TileRun& r : o.runs) {
            REQUIRE(r.count > 0 && usize{r.heap_tile} + r.count <= heap_tiles);
            REQUIRE(u64{r.virtual_tile + r.count} * kPage <= o.size);
            for (u32 c = 0; c < r.count; ++c) on_tile[r.heap_tile + c].push_back(k);
          }
        }
      }
      for (const auto& occupants : on_tile) {
        for (const usize a : occupants) {
          for (const usize b : occupants) {
            CHECK(a == b || shares.test(a, b));
          }
        }
      }
    }
  }
}

TEST(gpu_poolheap_runtime_switch_tier_fallback_and_batched_d3d12_tile_mappings) {
  struct EnvRestore {
    ~EnvRestore() {
      SetEnvironmentVariableW(L"LARP_NEO_TILED_POOLHEAP", nullptr);
      pd::reset();
    }
  } env_restore;

  const ph::PoolheapHooks before = ph::poolheap_hooks();
  const gpu::cardmem::CardmemHooks card_before = gpu::cardmem::cardmem_hooks();

  // 1. Runtime env-var adherence (including ASCII whitespace trimming & case insensitivity).
  SetEnvironmentVariableW(L"LARP_NEO_TILED_POOLHEAP", nullptr);
  pd::reset();
  CHECK(!ph::tiled_enabled());

  SetEnvironmentVariableW(L"LARP_NEO_TILED_POOLHEAP", L" 0 ");
  pd::reset();
  CHECK(!ph::tiled_enabled());

  SetEnvironmentVariableW(L"LARP_NEO_TILED_POOLHEAP", L" off ");
  pd::reset();
  CHECK(!ph::tiled_enabled());

  SetEnvironmentVariableW(L"LARP_NEO_TILED_POOLHEAP", L" 1 ");
  pd::reset();
  CHECK(ph::tiled_enabled());

  SetEnvironmentVariableW(L"LARP_NEO_TILED_POOLHEAP", L"\tON\r\n");
  pd::reset();
  CHECK(ph::tiled_enabled());

  if (!host_device()) {
    std::printf("  (no host D3D12 device: D3D12 tiled poolheap test skipped)\n");
    ph::set_poolheap_hooks(before);
    return;
  }

  gpu::cardmem::CardmemHooks card;
  card.host_initialized = [] { return true; };
  card.host_video_memory = [](std::array<u64, 4>* out) {
    *out = {u64{4} << 30, 0, 0, 0};
    return true;
  };
  gpu::cardmem::set_cardmem_hooks(card);
  gpu::cardmem::detail::reset();
  if (!gpu::cardmem::share_pool()) {
    std::printf("  (LARP_ALIAS_SHARE says no sharing: D3D12 tiled poolheap test skipped)\n");
    gpu::cardmem::set_cardmem_hooks(card_before);
    gpu::cardmem::detail::reset();
    ph::set_poolheap_hooks(before);
    return;
  }

  D3D12_COMMAND_QUEUE_DESC qdesc{};
  qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  ID3D12CommandQueue* queue = nullptr;
  REQUIRE(
      SUCCEEDED(g_device->CreateCommandQueue(&qdesc, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(&queue))) &&
      queue != nullptr);

  // Build a 5-buffer C_5 pool (each buffer 4 pages = 256 KiB over 10 physical pages = 640 KiB;
  // placed intervals require 12 pages = 768 KiB).
  const auto setup_c5_pool = [](u64 placement_id) {
    g_pool = true;
    g_busy = false;
    g_placement = placement_id;
    g_pages.clear();
    for (usize i = 0; i < 5; ++i) {
      const usize addr = kPool + i * 4 * kPage;
      g_pages.push_back({addr + 0 * kPage, {2 * i + 0, 5}});
      g_pages.push_back({addr + 1 * kPage, {2 * i + 1, 5}});
      const usize next = (i + 1) % 5;
      g_pages.push_back({addr + 2 * kPage, {2 * next + 0, 5}});
      g_pages.push_back({addr + 3 * kPage, {2 * next + 1, 5}});
      D3D12_RESOURCE_DESC bdesc;
      ph::buffer_desc(4 * kPage, &bdesc);
      ph::member(100 + i, addr, addr + 4 * kPage, bdesc, {});
    }
  };

  ph::PoolheapHooks hooks = pool_hooks();
  hooks.host_name = [](ID3D12Object*, std::string_view) {};
  ph::set_poolheap_hooks(hooks);

  // 2. Default =0 fallback: placed resources untouched (12 pages = 768 KiB, 0 UpdateTileMappings calls).
  SetEnvironmentVariableW(L"LARP_NEO_TILED_POOLHEAP", L"0");
  pd::reset();
  setup_c5_pool(10);
  for (usize i = 0; i < 5; ++i) {
    ID3D12Resource* res = ph::create_buffer(kPool + i * 4 * kPage, 4 * kPage, queue);
    REQUIRE(res != nullptr);
    res->Release();
  }
  CHECK(pd::tiled_stats().tiled_layouts == 0 && pd::tiled_stats().update_calls == 0);
  CHECK(pd::last()[2] == 12 * kPage);

  // 3. LARP_NEO_TILED_POOLHEAP=1 but Tier < 2: cleanly falls back to placed resources.
  SetEnvironmentVariableW(L"LARP_NEO_TILED_POOLHEAP", L" 1 ");
  pd::reset();
  pd::set_tiled_tier_override(static_cast<u32>(D3D12_TILED_RESOURCES_TIER_1));
  setup_c5_pool(11);
  for (usize i = 0; i < 5; ++i) {
    ID3D12Resource* res = ph::create_buffer(kPool + i * 4 * kPage, 4 * kPage, queue);
    REQUIRE(res != nullptr);
    res->Release();
  }
  CHECK(ph::tiled_enabled());
  CHECK(pd::tiled_stats().tiled_layouts == 0 && pd::tiled_stats().tiled_buffers == 0);
  CHECK(pd::last()[2] == 12 * kPage);

  // 4. LARP_NEO_TILED_POOLHEAP=" 1 " on Tier >= 2 host device: CreateReservedResource + coalesced single
  //    batched UpdateTileMappings per buffer, 10-page (640 KiB) physical heap, and GPU aliasing verification.
  D3D12_FEATURE_DATA_D3D12_OPTIONS opts{};
  const bool tier2_host = SUCCEEDED(g_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts, sizeof opts)) &&
                          opts.TiledResourcesTier >= D3D12_TILED_RESOURCES_TIER_2;
  if (tier2_host) {
    pd::reset();
    setup_c5_pool(12);
    std::vector<ID3D12Resource*> buffers;
    for (usize i = 0; i < 5; ++i) {
      ID3D12Resource* res = ph::create_buffer(kPool + i * 4 * kPage, 4 * kPage, queue);
      REQUIRE(res != nullptr);
      buffers.push_back(res);
    }
    const pd::TiledStats stats = pd::tiled_stats();
    CHECK(stats.tiled_layouts == 1);
    CHECK(stats.tiled_buffers == 5);
    // Single batched UpdateTileMappings call per resource (5 calls for 5 buffers, NOT 20 per-tile calls).
    CHECK(stats.update_calls == 5);
    // Buffers 0..3 coalesce 4 contiguous tiles into 1 run each (4 runs); Buffer 4 wraps {8,9, 0,1} into 2 runs = 6
    // total.
    CHECK(stats.coalesced_runs == 6);
    CHECK(stats.mapped_tiles == 20);
    CHECK(pd::last()[2] == 10 * kPage);

    // Execute real GPU copies proving Buffer 0 [0..128K) and Buffer 4 [128K..256K) share physical pages {0, 1},
    // while Buffer 4 [0..128K) on physical pages {8, 9} stays isolated.
    D3D12_HEAP_PROPERTIES upload_props{};
    upload_props.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_HEAP_PROPERTIES readback_props{};
    readback_props.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC staging_desc{};
    ph::buffer_desc(4 * kPage, &staging_desc);
    staging_desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource* upload = nullptr;
    ID3D12Resource* readback = nullptr;
    ID3D12CommandAllocator* cmd_alloc = nullptr;
    ID3D12GraphicsCommandList* cmd_list = nullptr;
    ID3D12Fence* fence = nullptr;
    if (SUCCEEDED(g_device->CreateCommittedResource(&upload_props, D3D12_HEAP_FLAG_NONE, &staging_desc,
                                                    D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                    __uuidof(ID3D12Resource), reinterpret_cast<void**>(&upload))) &&
        SUCCEEDED(g_device->CreateCommittedResource(&readback_props, D3D12_HEAP_FLAG_NONE, &staging_desc,
                                                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr, __uuidof(ID3D12Resource),
                                                    reinterpret_cast<void**>(&readback))) &&
        SUCCEEDED(g_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, __uuidof(ID3D12CommandAllocator),
                                                   reinterpret_cast<void**>(&cmd_alloc))) &&
        SUCCEEDED(g_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, cmd_alloc, nullptr,
                                              __uuidof(ID3D12GraphicsCommandList),
                                              reinterpret_cast<void**>(&cmd_list))) &&
        SUCCEEDED(
            g_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence), reinterpret_cast<void**>(&fence)))) {
      u8* mapped_up = nullptr;
      REQUIRE(SUCCEEDED(upload->Map(0, nullptr, reinterpret_cast<void**>(&mapped_up))) && mapped_up != nullptr);
      // [0..128K): 0x3C (written to Buffer 0's shared tiles {0,1});
      // [128K..256K): 0xA5 (written first to Buffer 4's private tiles {8,9}).
      std::memset(mapped_up, 0x3C, 2 * kPage);
      std::memset(mapped_up + 2 * kPage, 0xA5, 2 * kPage);
      upload->Unmap(0, nullptr);

      // Fill Buffer 4 [0..128K) with 0xA5 and [128K..256K) with 0xA5 first.
      cmd_list->CopyBufferRegion(buffers[4], 0, upload, 2 * kPage, 2 * kPage);
      cmd_list->CopyBufferRegion(buffers[4], 2 * kPage, upload, 2 * kPage, 2 * kPage);
      D3D12_RESOURCE_BARRIER alias_to_b0{};
      alias_to_b0.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
      alias_to_b0.Aliasing.pResourceBefore = buffers[4];
      alias_to_b0.Aliasing.pResourceAfter = buffers[0];
      cmd_list->ResourceBarrier(1, &alias_to_b0);

      // Write 0x3C into Buffer 0 [0..128K) (shared physical pages {0,1}) and 0xA5 into Buffer 0 [128K..256K) ({2,3}).
      cmd_list->CopyBufferRegion(buffers[0], 0, upload, 0, 2 * kPage);
      D3D12_RESOURCE_BARRIER alias_to_b4{};
      alias_to_b4.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
      alias_to_b4.Aliasing.pResourceBefore = buffers[0];
      alias_to_b4.Aliasing.pResourceAfter = buffers[4];
      D3D12_RESOURCE_BARRIER to_src{};
      to_src.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
      to_src.Transition.pResource = buffers[4];
      to_src.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
      to_src.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
      to_src.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
      const D3D12_RESOURCE_BARRIER post_barriers[2] = {alias_to_b4, to_src};
      cmd_list->ResourceBarrier(2, post_barriers);

      cmd_list->CopyBufferRegion(readback, 0, buffers[4], 0, 4 * kPage);
      CHECK(SUCCEEDED(cmd_list->Close()));
      ID3D12CommandList* const exec_lists[] = {cmd_list};
      queue->ExecuteCommandLists(1, exec_lists);
      HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
      REQUIRE(ev != nullptr);
      CHECK(SUCCEEDED(queue->Signal(fence, 1)));
      if (fence->GetCompletedValue() < 1) {
        CHECK(SUCCEEDED(fence->SetEventOnCompletion(1, ev)));
        WaitForSingleObject(ev, 5000);
      }
      CloseHandle(ev);

      const u8* mapped_rb = nullptr;
      REQUIRE(SUCCEEDED(readback->Map(0, nullptr, reinterpret_cast<void**>(const_cast<u8**>(&mapped_rb)))) &&
              mapped_rb != nullptr);
      // Buffer 4 [0..128K) (private pages {8,9}) kept 0xA5; [128K..256K) (shared pages {0,1}) reflects Buffer 0's 0x3C.
      CHECK(mapped_rb[0] == 0xA5 && mapped_rb[2 * kPage - 1] == 0xA5);
      CHECK(mapped_rb[2 * kPage] == 0x3C && mapped_rb[4 * kPage - 1] == 0x3C);
      readback->Unmap(0, nullptr);
    }
    if (fence != nullptr) fence->Release();
    if (cmd_list != nullptr) cmd_list->Release();
    if (cmd_alloc != nullptr) cmd_alloc->Release();
    if (readback != nullptr) readback->Release();
    if (upload != nullptr) upload->Release();

    // Deferred submission ticket hygiene + path (buffer -> has_pending_tiled_buffer(heap, offset, size) ->
    // create_pending_tiled_buffer -> flush_tile_mappings).
    const auto ticket_early = ph::buffer(kPool, 4 * kPage);
    REQUIRE(ticket_early.has_value() && ticket_early->offset == 0);
    CHECK(ph::has_pending_tiled_buffer(ticket_early->heap, 0, 4 * kPage));
    // Non-zero offset (e.g. ownedslab sub-allocation) must never match a tiled buffer ticket.
    CHECK(!ph::has_pending_tiled_buffer(ticket_early->heap, kPage, 4 * kPage));
    // Early-return failure in create_pending_tiled_buffer (null device) must unconditionally clear t_pending_tiled.
    CHECK(ph::create_pending_tiled_buffer(nullptr, ticket_early->heap, 4 * kPage) == nullptr);
    CHECK(!ph::has_pending_tiled_buffer(ticket_early->heap, 0, 4 * kPage));
    ticket_early->heap->Release();

    // Calling texture(...) must clear any stale pending tiled buffer ticket on the current thread.
    const auto ticket_tex = ph::buffer(kPool, 4 * kPage);
    REQUIRE(ticket_tex.has_value());
    CHECK(ph::has_pending_tiled_buffer(ticket_tex->heap, 0, 4 * kPage));
    (void)ph::texture(kPool, target_desc(128, 128));
    CHECK(!ph::has_pending_tiled_buffer(ticket_tex->heap, 0, 4 * kPage));
    ticket_tex->heap->Release();

    const auto placed_ticket = ph::buffer(kPool, 4 * kPage);
    REQUIRE(placed_ticket.has_value());
    CHECK(ph::has_pending_tiled_buffer(placed_ticket->heap, 0, 4 * kPage));
    ID3D12Resource* deferred = ph::create_pending_tiled_buffer(g_device, placed_ticket->heap, 4 * kPage);
    REQUIRE(deferred != nullptr);
    CHECK(!ph::has_pending_tiled_buffer(placed_ticket->heap, 0, 4 * kPage));
    CHECK(ph::hold(deferred, placed_ticket->heap));
    CHECK(ph::has_pending_tile_mappings());
    ph::flush_tile_mappings(queue);
    CHECK(!ph::has_pending_tile_mappings());
    CHECK(pd::tiled_stats().update_calls == 6);
    deferred->Release();
    placed_ticket->heap->Release();

    for (ID3D12Resource* r : buffers) r->Release();
  }

  queue->Release();
  g_pool = false;
  pd::reset();
  gpu::cardmem::set_cardmem_hooks(card_before);
  gpu::cardmem::detail::reset();
  ph::set_poolheap_hooks(before);
}

TEST(gpu_poolheap_7x_abba_tiled_layout_and_coalescing_benchmark) {
  // Realistic pass-lifetime alias-pool buffer workload: 96 buffers across 96 MiB of virtual spans
  // sharing 320 physical 64 KiB pages (20.00 MiB physical) in non-chordal pass groups with sparse gaps.
  constexpr usize kNumBuffers = 96;
  constexpr usize kPhysPages = 320;
  std::vector<pd::Span> spans;
  std::vector<ph::Page> pages;
  spans.reserve(kNumBuffers);
  usize at = 0;
  u64 rng = 0x9e37'79b9'7f4a'7c15ull;
  const auto next_rng = [&] {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };
  for (usize i = 0; i < kNumBuffers; ++i) {
    const usize vlen = 8 + static_cast<usize>(next_rng() % 17);  // 8..24 virtual pages
    const usize start = at;
    const usize end = start + vlen * kPage;
    spans.push_back({start, end});
    // Two contiguous physical stretches per buffer (simulating scattered OS/console page blocks) + 2-page gap.
    const usize p_base0 = ((i * 11) % (kPhysPages - 16));
    const usize p_base1 = ((i * 23 + 97) % (kPhysPages - 16));
    const usize first_run = vlen / 2;
    for (usize v = 0; v < first_run; ++v) pages.push_back({start + v * kPage, {p_base0 + v, 1}});
    for (usize v = first_run + 2; v < vlen; ++v) {
      pages.push_back({start + v * kPage, {p_base1 + (v - (first_run + 2)), 1}});
    }
    at = end;
  }

  const auto size_fn = [&](usize idx) {
    return std::optional(pd::Size{static_cast<u64>(spans[idx].end - spans[idx].address), kPage, 0});
  };
  const pd::Packing base_pack = pd::pack(spans, pages, 1, size_fn);
  const pd::TiledPacking tiled_pack = pd::pack_tiled(spans, pages, 1, size_fn, [](usize) { return true; });
  REQUIRE(base_pack.heaps.size() == 1 && tiled_pack.heaps.size() == 1);
  CHECK(tiled_pack.heaps[0].first < base_pack.heaps[0].first);

  usize total_individual_tiles = 0;
  usize total_coalesced_runs = 0;
  for (const pd::TiledOne& o : tiled_pack.ones) {
    total_coalesced_runs += o.runs.size();
    for (const pd::TileRun& r : o.runs) total_individual_tiles += r.count;
  }
  CHECK(total_coalesced_runs < total_individual_tiles);

  // 7x ABBA on D3D12 UpdateTileMappings: A = uncoalesced per-page UpdateTileMappings vs
  // B = detail::coalesce_tile_runs single batched UpdateTileMappings per resource.
  D3D12_FEATURE_DATA_D3D12_OPTIONS opts{};
  if (!host_device() || FAILED(g_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts, sizeof opts)) ||
      opts.TiledResourcesTier < D3D12_TILED_RESOURCES_TIER_2) {
    std::printf(
        "  [poolheap-64k] footprint: placed=%.2f MiB -> tiled=%.2f MiB (tiles=%zu -> coalesced_runs=%zu; no Tier-2 "
        "host for D3D12 ABBA)\n",
        static_cast<double>(base_pack.heaps[0].first) / (1024.0 * 1024.0),
        static_cast<double>(tiled_pack.heaps[0].first) / (1024.0 * 1024.0), total_individual_tiles,
        total_coalesced_runs);
    return;
  }

  D3D12_COMMAND_QUEUE_DESC qdesc{};
  qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  ID3D12CommandQueue* queue = nullptr;
  REQUIRE(
      SUCCEEDED(g_device->CreateCommandQueue(&qdesc, __uuidof(ID3D12CommandQueue), reinterpret_cast<void**>(&queue))) &&
      queue != nullptr);
  D3D12_HEAP_DESC hdesc{};
  hdesc.SizeInBytes = tiled_pack.heaps[0].first;
  hdesc.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
  hdesc.Alignment = kPage;
  hdesc.Flags =
      opts.ResourceHeapTier >= D3D12_RESOURCE_HEAP_TIER_2 ? D3D12_HEAP_FLAG_NONE : D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
  ID3D12Heap* heap = nullptr;
  REQUIRE(SUCCEEDED(g_device->CreateHeap(&hdesc, __uuidof(ID3D12Heap), reinterpret_cast<void**>(&heap))) &&
          heap != nullptr);

  // Size the live D3D12 UpdateTileMappings 7x ABBA benchmark to the first 4 buffers (~56 tiles -> 8 runs
  // in 4 batched calls vs ~56 unbatched WDDM UpdateGpuVirtualAddress calls) so 7x ABBA completes in ~1-3 s.
  const usize bench_bufs = std::min<usize>(4, tiled_pack.ones.size());
  usize bench_tiles = 0;
  usize bench_runs = 0;
  std::vector<ID3D12Resource*> reserved;
  reserved.reserve(bench_bufs);
  for (usize i = 0; i < bench_bufs; ++i) {
    const pd::TiledOne& o = tiled_pack.ones[i];
    bench_runs += o.runs.size();
    for (const pd::TileRun& r : o.runs) bench_tiles += r.count;
    D3D12_RESOURCE_DESC rdesc;
    ph::buffer_desc(o.size, &rdesc);
    ID3D12Resource* r = nullptr;
    REQUIRE(SUCCEEDED(g_device->CreateReservedResource(&rdesc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                       __uuidof(ID3D12Resource), reinterpret_cast<void**>(&r))) &&
            r != nullptr);
    reserved.push_back(r);
  }

  const auto run_uncoalesced_a = [&]() -> double {
    const auto t0 = std::chrono::steady_clock::now();
    for (usize i = 0; i < bench_bufs; ++i) {
      for (const pd::TileRun& run : tiled_pack.ones[i].runs) {
        for (u32 c = 0; c < run.count; ++c) {
          const D3D12_TILED_RESOURCE_COORDINATE coord{run.virtual_tile + c, 0, 0, 0};
          D3D12_TILE_REGION_SIZE reg{};
          reg.NumTiles = 1;
          reg.UseBox = FALSE;
          const D3D12_TILE_RANGE_FLAGS flag = D3D12_TILE_RANGE_FLAG_NONE;
          const UINT hoff = run.heap_tile + c;
          const UINT cnt = 1;
          queue->UpdateTileMappings(reserved[i], 1, &coord, &reg, heap, 1, &flag, &hoff, &cnt,
                                    D3D12_TILE_MAPPING_FLAG_NONE);
        }
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
  };

  const auto run_coalesced_b = [&]() -> double {
    const auto t0 = std::chrono::steady_clock::now();
    for (usize i = 0; i < bench_bufs; ++i) {
      const auto& runs = tiled_pack.ones[i].runs;
      const usize n = runs.size();
      std::array<D3D12_TILED_RESOURCE_COORDINATE, 16> coords{};
      std::array<D3D12_TILE_REGION_SIZE, 16> regs{};
      std::array<D3D12_TILE_RANGE_FLAGS, 16> flags{};
      std::array<UINT, 16> hoffs{};
      std::array<UINT, 16> cnts{};
      for (usize k = 0; k < n; ++k) {
        coords[k] = {runs[k].virtual_tile, 0, 0, 0};
        regs[k].NumTiles = runs[k].count;
        regs[k].UseBox = FALSE;
        flags[k] = D3D12_TILE_RANGE_FLAG_NONE;
        hoffs[k] = runs[k].heap_tile;
        cnts[k] = runs[k].count;
      }
      queue->UpdateTileMappings(reserved[i], static_cast<UINT>(n), coords.data(), regs.data(), heap,
                                static_cast<UINT>(n), flags.data(), hoffs.data(), cnts.data(),
                                D3D12_TILE_MAPPING_FLAG_NONE);
    }
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
  };

  // Warm-up pair before 7x ABBA rounds.
  (void)run_uncoalesced_a();
  (void)run_coalesced_b();

  std::vector<double> samples_a;
  std::vector<double> samples_b;
  samples_a.reserve(14);
  samples_b.reserve(14);
  for (int round = 0; round < 7; ++round) {
    samples_a.push_back(run_uncoalesced_a());
    samples_b.push_back(run_coalesced_b());
    samples_b.push_back(run_coalesced_b());
    samples_a.push_back(run_uncoalesced_a());
  }
  std::sort(samples_a.begin(), samples_a.end());
  std::sort(samples_b.begin(), samples_b.end());
  const auto median_of = [](const std::vector<double>& s) { return 0.5 * (s[s.size() / 2 - 1] + s[s.size() / 2]); };
  const auto iqr_of = [](const std::vector<double>& s) { return s[(3 * s.size()) / 4] - s[s.size() / 4]; };
  const double med_a = median_of(samples_a);
  const double med_b = median_of(samples_b);
  std::printf(
      "  [poolheap-64k 7x ABBA] 96-buf heap: placed=%.2f MiB -> tiled=%.2f MiB (-%.2f MiB, %zu tiles -> %zu runs); "
      "UpdateTileMappings (%zu bufs, %zu tiles -> %zu runs): uncoalesced=%.1f us (IQR %.1f) vs batched=%.1f us (IQR "
      "%.1f), speedup=%.2fx\n",
      static_cast<double>(base_pack.heaps[0].first) / (1024.0 * 1024.0),
      static_cast<double>(tiled_pack.heaps[0].first) / (1024.0 * 1024.0),
      static_cast<double>(base_pack.heaps[0].first - tiled_pack.heaps[0].first) / (1024.0 * 1024.0),
      total_individual_tiles, total_coalesced_runs, reserved.size(), bench_tiles, bench_runs, med_a, iqr_of(samples_a),
      med_b, iqr_of(samples_b), med_b > 0.0 ? med_a / med_b : 0.0);

  for (ID3D12Resource* r : reserved) r->Release();
  heap->Release();
  queue->Release();
}

TEST(gpu_poolheap_pending_tile_mappings_order_copy_and_readback_sends) {
  namespace ho = larp::gpu::host;
  namespace ls = larp::gpu::list;

  struct EnvRestore {
    ~EnvRestore() {
      SetEnvironmentVariableW(L"LARP_NEO_TILED_POOLHEAP", nullptr);
      pd::reset();
    }
  } env_restore;

  if (!host_device()) return;
  D3D12_FEATURE_DATA_D3D12_OPTIONS opts{};
  if (FAILED(g_device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts, sizeof opts)) ||
      opts.TiledResourcesTier < D3D12_TILED_RESOURCES_TIER_2) {
    return;
  }

  const ph::PoolheapHooks ph_before = ph::poolheap_hooks();
  const gpu::cardmem::CardmemHooks card_before = gpu::cardmem::cardmem_hooks();
  const ho::ListsCalls lists_before = ho::lists_calls();
  const ho::SendCalls sends_before = ho::send_calls();
  const ho::OrderCalls order_before = ho::order_calls();

  gpu::cardmem::CardmemHooks card;
  card.host_initialized = [] { return true; };
  card.host_video_memory = [](std::array<u64, 4>* out) {
    *out = {u64{4} << 30, 0, 0, 0};
    return true;
  };
  gpu::cardmem::set_cardmem_hooks(card);
  gpu::cardmem::detail::reset();
  if (!gpu::cardmem::share_pool()) {
    gpu::cardmem::set_cardmem_hooks(card_before);
    gpu::cardmem::detail::reset();
    return;
  }

  D3D12_COMMAND_QUEUE_DESC qdesc{};
  qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  ID3D12CommandQueue* d3d_queue = nullptr;
  REQUIRE(SUCCEEDED(g_device->CreateCommandQueue(&qdesc, __uuidof(ID3D12CommandQueue),
                                                 reinterpret_cast<void**>(&d3d_queue))) &&
          d3d_queue != nullptr);

  SetEnvironmentVariableW(L"LARP_NEO_TILED_POOLHEAP", L"1");
  pd::reset();
  ph::PoolheapHooks ph_hooks = pool_hooks();
  ph_hooks.host_name = [](ID3D12Object*, std::string_view) {};
  ph::set_poolheap_hooks(ph_hooks);

  g_pool = true;
  g_busy = false;
  g_placement = 77;
  g_pages.clear();
  g_pages.push_back({kPool, {1, 7}});
  g_pages.push_back({kPool + kPage, {2, 7}});
  D3D12_RESOURCE_DESC bdesc;
  ph::buffer_desc(2 * kPage, &bdesc);
  ph::member(701, kPool, kPool + 2 * kPage, bdesc, {});

  const auto queue_one_pending_tiled_buffer = [&]() -> ID3D12Resource* {
    const auto placed = ph::buffer(kPool, 2 * kPage);
    if (!placed) return nullptr;
    ID3D12Resource* r = ph::create_pending_tiled_buffer(g_device, placed->heap, 2 * kPage);
    placed->heap->Release();
    return r;
  };

  struct FakeLease final : ls::HeldLease {
    void closed() noexcept override {}
  };
  static std::vector<std::string> s_trace;
  static bool s_readback = false;
  static ID3D12CommandQueue* s_d3d_queue = nullptr;
  static std::string s_list_tag = "L";
  static std::string s_res_tag = "R";
  static std::string s_copy_q = "COPY_Q";
  static std::string s_gfx_q = "GFX_Q";
  static std::string s_tiles_f = "TILES_F";
  s_d3d_queue = d3d_queue;

  ho::ListsCalls lc;
  lc.closed_list = [](usize, ID3D12Device*) -> std::expected<ID3D12GraphicsCommandList*, ho::WinError> {
    return reinterpret_cast<ID3D12GraphicsCommandList*>(&s_list_tag);
  };
  lc.open = [](usize, ID3D12GraphicsCommandList*) -> std::expected<std::unique_ptr<ls::HeldLease>, ho::WinError> {
    return std::make_unique<FakeLease>();
  };
  lc.cast7 = [](ID3D12GraphicsCommandList* l) -> std::expected<ID3D12GraphicsCommandList7*, ho::WinError> {
    return reinterpret_cast<ID3D12GraphicsCommandList7*>(l);
  };
  lc.cast_command_list = [](ID3D12GraphicsCommandList* l) -> std::expected<ID3D12CommandList*, ho::WinError> {
    return reinterpret_cast<ID3D12CommandList*>(l);
  };
  lc.close = [](ID3D12GraphicsCommandList*) -> std::expected<void, ho::WinError> { return {}; };
  lc.made_at = [](const char*, u64) {};
  lc.create_fence = [](ID3D12Device*) -> ID3D12Fence* { return nullptr; };
  lc.spawn = [](std::string, std::function<void()>) -> std::optional<std::string> { return std::nullopt; };
  lc.release = [](void*) {};
  lc.add_ref = [](void*) {};
  lc.layer = [](ID3D12GraphicsCommandList*, bool, const char*) {};
  lc.layer_close = [](ID3D12GraphicsCommandList*) {};
  lc.log = [](Level, std::string_view) {};
  ho::detail::reset_card_clock();
  ho::set_lists_calls(lc);

  ho::OrderCalls oc;
  oc.completed = [](void*) -> u64 { return 0; };
  oc.signal = [](void*, void*, u64 v) -> std::expected<void, ho::WinError> {
    s_trace.push_back("signal_tiles_" + std::to_string(v));
    return {};
  };
  oc.wait = [](void*, void*, u64 v) -> std::expected<void, ho::WinError> {
    s_trace.push_back("wait_tiles_" + std::to_string(v));
    return {};
  };
  oc.submit_zone = [](const std::function<void()>& f) { f(); };
  oc.fail = [](std::string) {};
  ho::set_order_calls(oc);

  static ho::Host* s_active_host = nullptr;
  ho::SendCalls sc;
  sc.pieces_take = [] { return std::vector<gpu::pieces::CopyUp>{}; };
  sc.owned_sends_waiting = [] { return true; };
  sc.owned_sends = [](u64) {
    std::vector<gpu::shadow::OwnedSend> v;
    v.push_back(gpu::shadow::OwnedSend{{}, {}, 0, 64, usize{0}});
    return v;
  };
  sc.copy_readback = [](const ho::SendRef&) { return s_readback; };
  sc.copy_uploaded = [](const ho::SendRef&) { return false; };
  sc.copy_buffer = [](const ho::SendRef&) { return reinterpret_cast<ID3D12Resource*>(&s_res_tag); };
  sc.heap_queued = [] { return false; };
  sc.sparse_send = [] {
    if (ph::has_pending_tile_mappings() && s_active_host != nullptr) {
      ho::tiles_send(*s_active_host, false, [](void*) {
        s_trace.push_back("flush_tiles");
        ph::flush_tile_mappings(s_d3d_queue);
      });
      ho::geometry_tiles_sent(*s_active_host);
    }
  };
  sc.copies_behind_tiles = [](ho::Host& h) { ho::copies_behind_tiles(h); };
  sc.graphics_send = [](ho::Host&, usize, const std::function<bool(const ho::Touch&)>&) {};
  sc.opt_copy_batch = [] { return true; };
  sc.opt_early_copy_signal = [] { return false; };
  sc.retire_kept = [](ho::SendKept) {};
  sc.retire_copy = [](ho::SendRef) {};
  sc.release_ups = [](usize, std::vector<ho::SendKept>) {};
  sc.release_sent = [](usize, std::vector<gpu::pieces::CopyUp>, std::vector<ho::SendKept>, std::vector<ho::SendRef>) {};
  sc.uav_barrier = [](ID3D12GraphicsCommandList*) { s_trace.push_back("uav_barrier"); };
  sc.copy_region = [](ID3D12GraphicsCommandList*, ID3D12Resource*, u64, ID3D12Resource*, u64, u64) {
    s_trace.push_back("copy_region");
  };
  sc.copy_barrier = [](ID3D12GraphicsCommandList7*) {};
  sc.execute = [](void* q, ID3D12CommandList*) { s_trace.push_back(q == &s_copy_q ? "exec_copy" : "exec_gfx"); };
  sc.signal = [](void*, void*, u64) -> std::expected<void, ho::WinError> { return {}; };
  sc.wait = [](void*, void*, u64) -> std::expected<void, ho::WinError> { return {}; };
  sc.completed = [](void*) -> u64 { return 0; };
  sc.behind = [](usize, u8) {};
  sc.fail = [](std::string) {};
  ho::set_send_calls(sc);

  const auto clear_pools = [] {
    ho::ListPools& p = ho::list_pools();
    std::vector<ho::CopyList> cl = std::move(p.copy_lists);
    std::vector<ho::SmallList> sl = std::move(p.small_lists);
    p.copy_lists.clear();
    p.small_lists.clear();
    p.copies_unsignalled.store(false);
  };

  ho::Host host;
  host.copy_queue = &s_copy_q;
  host.queues[0] = &s_gfx_q;
  host.tiles_fence = &s_tiles_f;
  s_active_host = &host;

  // 1. small_and_heap_send with pieces.empty() and copy-queue `up` upload:
  //    flushes pending tile mappings on kGraphics, signals tiles_fence (1), waits on copy_queue (1), THEN copies.
  ID3D12Resource* r1 = queue_one_pending_tiled_buffer();
  REQUIRE(r1 != nullptr && ph::has_pending_tile_mappings());
  s_trace.clear();
  s_readback = false;
  ho::small_and_heap_send(host, 1);
  CHECK(!ph::has_pending_tile_mappings());
  CHECK((s_trace ==
         std::vector<std::string>{"flush_tiles", "signal_tiles_1", "wait_tiles_1", "copy_region", "exec_copy"}));
  clear_pools();
  r1->Release();

  // 2. small_and_heap_send with graphics-queue `owned` (readback) upload:
  //    flushes pending tile mappings on kGraphics BEFORE readback_up executes on kGraphics.
  ID3D12Resource* r2 = queue_one_pending_tiled_buffer();
  REQUIRE(r2 != nullptr && ph::has_pending_tile_mappings());
  s_trace.clear();
  s_readback = true;
  ho::small_and_heap_send(host, 2);
  CHECK(!ph::has_pending_tile_mappings());
  CHECK(
      (s_trace == std::vector<std::string>{"flush_tiles", "signal_tiles_2", "uav_barrier", "copy_region", "exec_gfx"}));
  clear_pools();
  r2->Release();

  // 3. small_send (!opt_copy_batch) with `up` and with `owned`, plus no-pending-tiles baseline (=0 path untouched).
  ID3D12Resource* r3 = queue_one_pending_tiled_buffer();
  REQUIRE(r3 != nullptr && ph::has_pending_tile_mappings());
  s_trace.clear();
  s_readback = false;
  ho::small_send(host, 3);
  CHECK(!ph::has_pending_tile_mappings());
  CHECK((s_trace ==
         std::vector<std::string>{"flush_tiles", "signal_tiles_3", "wait_tiles_3", "copy_region", "exec_copy"}));
  clear_pools();
  r3->Release();

  ID3D12Resource* r4 = queue_one_pending_tiled_buffer();
  REQUIRE(r4 != nullptr && ph::has_pending_tile_mappings());
  s_trace.clear();
  s_readback = true;
  ho::small_send(host, 4);
  CHECK(!ph::has_pending_tile_mappings());
  CHECK(
      (s_trace == std::vector<std::string>{"flush_tiles", "signal_tiles_4", "uav_barrier", "copy_region", "exec_gfx"}));
  clear_pools();
  r4->Release();

  // Baseline with zero pending tile mappings: zero tile flushes, zero fence signals/waits.
  s_trace.clear();
  s_readback = false;
  ho::small_and_heap_send(host, 5);
  CHECK((s_trace == std::vector<std::string>{"copy_region", "exec_copy"}));
  clear_pools();

  s_active_host = nullptr;
  host.copy_queue = nullptr;
  host.queues = {nullptr, nullptr};
  host.tiles_fence = nullptr;
  d3d_queue->Release();
  g_pool = false;
  ho::set_order_calls(order_before);
  ho::set_send_calls(sends_before);
  ho::set_lists_calls(lists_before);
  ho::detail::reset_card_clock();
  gpu::cardmem::set_cardmem_hooks(card_before);
  gpu::cardmem::detail::reset();
  ph::set_poolheap_hooks(ph_before);
}
