// The card's memory: the account by pool (hostmem.rs), the budget and what
// is done with it (cardmem.rs), and the streamed textures' heaps
// (texheap.rs) through the host d3d12.dll.
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <source_location>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/heaps.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/ownedslab.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/texheap.h"

using namespace larp;
namespace cm = larp::gpu::cardmem;
namespace hm = larp::gpu::hostmem;
namespace th = larp::gpu::texheap;
using hm::Place;
using hm::Pool;

namespace {

ID3D12Device* g_device = nullptr;
std::array<u64, 4> g_video{};
bool g_video_given = false;
int g_made_told = 0;

bool host_device() {
  if (g_device != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  return SUCCEEDED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device))) &&
         g_device != nullptr;
}

// A card whose system budget is `budget` with `used` in use.
void card(u64 budget, u64 used) {
  g_video = {budget, used, 0, 0};
  g_video_given = true;
  cm::CardmemHooks hooks;
  hooks.host_initialized = [] { return true; };
  hooks.host_video_memory = [](std::array<u64, 4>* out) {
    *out = g_video;
    return g_video_given;
  };
  cm::set_cardmem_hooks(hooks);
  cm::detail::reset();
}

D3D12_RESOURCE_DESC texture_desc(u32 width, u32 height, u16 levels) {
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  d.Width = width;
  d.Height = height;
  d.DepthOrArraySize = 1;
  d.MipLevels = levels;
  d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  d.SampleDesc.Count = 1;
  return d;
}

constexpr u64 kGib = u64{1} << 30;
constexpr u64 kMib = u64{1} << 20;

}  // namespace

TEST(gpu_cardmem_target_and_reserve_follow_the_budget) {
  // A sixteenth of the budget, at least 256 MiB, is the margin.
  CHECK((cm::Figures{8 * kGib, 8 * kGib, 0}.target() == 8 * kGib - 512 * kMib));
  CHECK((cm::Figures{2 * kGib, 2 * kGib, 0}.target() == 2 * kGib - 256 * kMib));
  CHECK((cm::Figures{100 * kMib, 100 * kMib, 0}.target() == 0));
  CHECK((cm::Figures{0, 0, 0}.target() == 0));
  // The reserve is a sixteenth between 256 MiB and 1 GiB.
  CHECK((cm::Figures{2 * kGib, 0, 0}.reserve() == 256 * kMib));
  CHECK((cm::Figures{8 * kGib, 0, 0}.reserve() == 512 * kMib));
  CHECK((cm::Figures{24 * kGib, 0, 0}.reserve() == kGib));
  // The launch's budget holds where it is lower than the system's.
  CHECK(cm::detail::figures_of(8 * kGib, 1, 0).budget == 8 * kGib);
  CHECK(cm::detail::figures_of(8 * kGib, 1, 6 * kGib).budget == 6 * kGib);
  CHECK(cm::detail::figures_of(8 * kGib, 1, 12 * kGib).budget == 8 * kGib);
  CHECK(cm::detail::figures_of(8 * kGib, 1, 6 * kGib).system == 8 * kGib);
}

TEST(gpu_cardmem_growth_and_placement_never_wrap_the_budget) {
  const cm::Figures f{8 * kGib, 8 * kGib, 5 * kGib};
  const u64 pending = kGib;
  const u64 growth = f.target() - f.used - pending;
  const u64 placement = f.budget / 10 * 8 - f.used - pending;
  CHECK(cm::detail::may_grow_by(f, pending, growth));
  CHECK(!cm::detail::may_grow_by(f, pending, growth + 1));
  CHECK(cm::detail::may_place_by(f, pending, placement));
  CHECK(!cm::detail::may_place_by(f, pending, placement + 1));
  for (const u64 large : {~u64{0}, ~u64{0} - f.used + 1}) {
    CHECK(!cm::detail::may_grow_by(f, large, 1));
    CHECK(!cm::detail::may_grow_by(f, pending, large));
    CHECK(!cm::detail::may_place_by(f, large, 1));
    CHECK(!cm::detail::may_place_by(f, pending, large));
    const cm::Figures over{f.budget, f.system, large};
    CHECK(!cm::detail::may_grow_by(over, f.used, 1));
    CHECK(!cm::detail::may_place_by(over, f.used, 1));
  }
}

TEST(gpu_cardmem_streamed_growth_and_copies_share_the_same_headroom) {
  constexpr u64 budget = 8 * kGib;
  constexpr u64 limit = budget / 10 * 8;
  constexpr u64 block = 64 * kMib;
  constexpr u64 copy = 16 * kMib;
  const cm::Figures f{budget, budget, limit - block - copy};
  const auto grown = cm::detail::with_heap_growth(f, kGib, kGib + block);
  CHECK(cm::detail::may_place_by(grown, 0, copy));
  CHECK(!cm::detail::may_place_by(grown, 0, copy + 1));
  CHECK(!cm::detail::may_place_by(grown, copy, 1));
  CHECK(cm::detail::with_heap_growth(f, kGib, kGib - block).used == f.used);
  CHECK(cm::detail::with_heap_growth(f, kGib, kGib + block, grown.used).used == grown.used);
  CHECK(cm::detail::with_heap_growth(f, kGib, kGib + block, limit).used == limit);
  CHECK(cm::detail::with_heap_growth(f, 0, ~u64{0}).used == ~u64{0});

  const auto before = cm::cardmem_hooks();
  const auto video = g_video;
  const bool given = g_video_given;
  cm::ask(std::nullopt);
  card(budget, f.used);
  CHECK(cm::may_place(copy));
  // If a slow run crosses the sample interval, the driver now sees the copy.
  g_video[1] += copy;
  const auto room = f.target() - f.used - copy;
  CHECK(cm::may_grow(room));
  CHECK(!cm::may_grow(room + 1));
  cm::set_cardmem_hooks(before);
  cm::detail::reset();
  g_video = video;
  g_video_given = given;
}

TEST(gpu_cardmem_every_pool_has_a_class) {
  CHECK(cm::class_of(Pool::Streamed) == cm::Class::TitleDemand);
  CHECK(cm::class_of(Pool::Geometry) == cm::Class::TitleDemand);
  CHECK(cm::class_of(Pool::Copies) == cm::Class::Placeable);
  CHECK(cm::class_of(Pool::Bind) == cm::Class::Placeable);
  for (const Pool p : {Pool::Textures, Pool::FedHeap, Pool::RayTracing, Pool::FrameGen, Pool::Sharpen, Pool::Upload,
                       Pool::ReadBack, Pool::Diagnostics, Pool::AliasPool})
    CHECK(cm::class_of(p) == cm::Class::Required);
}

TEST(gpu_cardmem_figures_are_the_hosts_and_bound_what_may_be_made) {
  const cm::CardmemHooks before = cm::cardmem_hooks();
  // No host yet: no figures, and everything may.
  cm::set_cardmem_hooks({});
  cm::detail::reset();
  CHECK(!cm::figures());
  CHECK(cm::may_grow(th::kBlock) && cm::may_place(kGib));
  CHECK(!cm::share_pool());
  CHECK(cm::line(hm::Account{}, 0) == "; the card's budget: the system reports no figures, so nothing is bounded");

  // 8 GiB with 7 GiB in use: the target is 7.5 GiB.
  card(8 * kGib, 7 * kGib);
  const auto f = cm::figures();
  REQUIRE(f.has_value());
  CHECK(f->budget == 8 * kGib && f->system == 8 * kGib && f->used == 7 * kGib);
  CHECK(cm::may_grow(th::kBlock));
  CHECK(cm::may_grow(512 * kMib) && !cm::may_grow(512 * kMib + 1));
  // Copies: under four fifths of the budget, what was allowed counted.
  CHECK(!cm::may_place(1));
  card(8 * kGib, 6 * kGib);
  const u64 room = 8 * kGib / 10 * 8 - 6 * kGib;
  CHECK(!cm::may_place(room + 1));
  CHECK(cm::may_place(room));
  // What was allowed since the look is counted with the use.
  const cm::Figures six = cm::detail::figures_of(8 * kGib, 6 * kGib, 0);
  CHECK(cm::detail::may_place_by(six, room - 100, 100) && !cm::detail::may_place_by(six, room - 100, 101));
  CHECK(cm::detail::may_grow_by(six, kGib, 512 * kMib) && !cm::detail::may_grow_by(six, kGib, 512 * kMib + 1));
  // Under 10 GiB the alias pool's copies share memory, by the first figures
  // there are and then for the run.
  if (!GetEnvironmentVariableW(L"LARP_ALIAS_SHARE", nullptr, 0)) {
    CHECK(cm::share_pool());
    g_video = {16 * kGib, kGib, 0, 0};
    CHECK(cm::share_pool());
    card(16 * kGib, kGib);
    CHECK(!cm::share_pool());
  }
  // The launch's budget.
  cm::ask(6 * kGib);
  card(8 * kGib, kGib);
  CHECK(cm::figures()->budget == 6 * kGib && cm::figures()->system == 8 * kGib);
  cm::ask(std::nullopt);
  cm::set_cardmem_hooks(before);
  cm::detail::reset();
}

TEST(gpu_cardmem_concurrent_copies_cannot_both_spend_the_last_room) {
  constexpr u64 kBudget = 8 * kGib;
  constexpr u64 kLimit = kBudget / 10 * 8;
  constexpr u64 kCopy = 16 * kMib;
  constexpr usize kReaders = 8;
  const auto before = cm::cardmem_hooks();
  cm::CardmemHooks hooks;
  hooks.host_initialized = [] { return true; };
  static std::atomic<bool> sampled;
  hooks.host_video_memory = [](std::array<u64, 4>* out) {
    // A later sample already includes the one allowed copy. This also
    // covers a slow test run that crosses the 50 ms sampling interval.
    *out = {kBudget, sampled.exchange(true) ? kLimit : kLimit - kCopy, 0, 0};
    return true;
  };
  cm::set_cardmem_hooks(hooks);
  cm::ask(std::nullopt);
  cm::detail::reset();
  sampled.store(false);
  std::array<std::thread, kReaders> workers;
  std::barrier start(static_cast<std::ptrdiff_t>(kReaders));
  std::atomic<usize> admitted{0};
  for (auto& worker : workers) {
    worker = std::thread([&] {
      start.arrive_and_wait();
      if (cm::may_place(kCopy)) ++admitted;
    });
  }
  for (auto& worker : workers) worker.join();
  CHECK(admitted.load() == 1);
  CHECK(!cm::may_place(1));
  // A new sample with room can admit a copy again.
  cm::detail::reset();
  sampled.store(false);
  CHECK(cm::may_place(kCopy));
  cm::set_cardmem_hooks(before);
  cm::detail::reset();
}

TEST(gpu_cardmem_whole_geometry_needs_both_capacity_and_room) {
  constexpr u64 kBuffer = 256 * kMib;
  constexpr u64 kCard = 16 * kGib;
  constexpr u64 kLimit = kCard / 10 * 8;
  const auto before = cm::cardmem_hooks();
  const auto video = g_video;
  const bool given = g_video_given;
  cm::ask(std::nullopt);
  cm::set_cardmem_hooks({});
  cm::detail::reset();
  CHECK(!cm::reserve_geometry(kCard, kBuffer));
  card(kCard, 4 * kGib);
  CHECK(!cm::reserve_geometry(0, kBuffer));
  CHECK(!cm::reserve_geometry(12 * kGib, kBuffer));
  CHECK(!cm::reserve_geometry(14 * kGib - 1, kBuffer));
  CHECK(cm::reserve_geometry(14 * kGib, kBuffer));
  CHECK(!cm::reserve_geometry(kCard, 0));
  CHECK(!cm::reserve_geometry(kCard, ~u64{0}));
  card(kCard, kLimit - kBuffer);
  CHECK(cm::reserve_geometry(kCard, kBuffer));
  card(kCard, kLimit - kBuffer + 1);
  CHECK(!cm::reserve_geometry(kCard, kBuffer));
  card(kCard, 12 * kGib);
  CHECK(!cm::reserve_geometry(14 * kGib, kBuffer));
  cm::ask(8 * kGib);
  card(kCard, 7 * kGib);
  CHECK(!cm::reserve_geometry(kCard, kBuffer));
  cm::ask(std::nullopt);

  // Do not rely on a previous frame sample when the driver has newer figures.
  card(kCard, 4 * kGib);
  CHECK(cm::figures().has_value());
  g_video[1] = 14 * kGib;
  CHECK(!cm::reserve_geometry(kCard, kBuffer));
  g_video = {0, 0, 0, 0};
  CHECK(!cm::reserve_geometry(kCard, kBuffer));
  g_video = {kCard, 0, 0, 0};
  g_video_given = false;
  CHECK(!cm::reserve_geometry(kCard, kBuffer));
  g_video = video;
  g_video_given = given;
  cm::set_cardmem_hooks(before);
  cm::detail::reset();
}

TEST(gpu_cardmem_texture_detail) {
  cm::ask_texture_drop(1);
  CHECK(cm::texture_drop() == 1);
  cm::ask_texture_drop(7);
  CHECK(cm::texture_drop() == 2);
  cm::ask_texture_drop(0);
  CHECK(cm::texture_drop() == 0);
}

TEST(gpu_cardmem_line_says_the_classes_and_what_was_given_up) {
  hm::Account a;
  a.pools[static_cast<usize>(Pool::Streamed)][0] = 3000 * kMib;
  a.pools[static_cast<usize>(Pool::Copies)][0] = 500 * kMib;
  a.pools[static_cast<usize>(Pool::Textures)][0] = 1000 * kMib;
  a.pools[static_cast<usize>(Pool::Upload)][1] = 77 * kMib;
  a.free = {200 * kMib, 9 * kMib};
  a.streamed_free = 150 * kMib;
  const cm::Figures f = cm::detail::figures_of(8 * kGib, 7800 * kMib, 0);
  const std::array<u64, cm::kCounts> c = {10, 3, 5, 40 * kMib, 2, 1, 900, 700, 30 * kMib};
  const std::string line =
      cm::detail::line_text(f, a, 400 * kMib, std::array<u64, 3>{50, 50 * th::kBlock, 50 * th::kBlock + 85 * kMib}, c);
  CHECK(line ==
        "; the card's budget: target 7680 of a budget of 8192, the use over it by 120; by class: cache 600, placeable "
        "500, the title's streaming 2600, required 4100 (what no pool names is with the required); the streamed "
        "textures' heaps: 50 of 64 MB, 85 MB in heaps of one texture; since the last line: 3 of 10 looks over the "
        "target, 5 kept textures dropped for it (40 MB), 2 textures placed in a heap made past it, 1 given a heap of "
        "their own; of 900 streamed textures placed 700 on 4 KiB, 30 MB less than at 64 KiB");
  // A launch budget under the system's is said; no heaps yet, no heaps' part.
  const std::string asked =
      cm::detail::line_text(cm::detail::figures_of(8 * kGib, kGib, 6 * kGib), hm::Account{}, 0, std::nullopt, {});
  CHECK(asked.starts_with("; the card's budget: target 5760 of a budget of 6144 (--card-budget), the use under it by 4736; "
                          "by class: cache 0, placeable 0, the title's streaming 0, required 1024 (what"));
  CHECK(asked.find("heaps:") == std::string::npos);
}

TEST(gpu_hostmem_places_and_names) {
  // DEFAULT and GPU_UPLOAD are the card's; a custom heap in pool L1 too.
  CHECK(hm::place_of(1, 0) == Place::Card && hm::place_of(5, 0) == Place::Card);
  CHECK(hm::place_of(2, 0) == Place::Pc && hm::place_of(3, 0) == Place::Pc);
  CHECK(hm::place_of(4, 2) == Place::Card && hm::place_of(4, 1) == Place::Pc && hm::place_of(4, 0) == Place::Pc);
  D3D12_HEAP_PROPERTIES custom{};
  custom.Type = D3D12_HEAP_TYPE_CUSTOM;
  custom.MemoryPoolPreference = D3D12_MEMORY_POOL_L1;
  CHECK(hm::place_of(custom) == Place::Card);
  const hm::HostmemHooks before = hm::hostmem_hooks();
  hm::set_hostmem_hooks({});
  CHECK(hm::name(Pool::Streamed) == "streamed textures" && hm::name(Pool::AliasPool) == "alias pool, shared");
  for (const Pool p : hm::kAll) CHECK(!hm::name(p).empty() && hm::name(p).size() <= 20);
  hm::HostmemHooks hooks;
  hooks.i18n_lookup = [](std::string_view key) { return key == "pool.bind" ? std::string_view("tables") : std::string_view(); };
  hm::set_hostmem_hooks(hooks);
  CHECK(hm::name(Pool::Bind) == "tables" && hm::name(Pool::Upload) == "upload, staging");
  hm::set_hostmem_hooks(before);
}

TEST(gpu_hostmem_pieces_and_heaps_are_counted_until_given_back) {
  const hm::Account before = hm::now();
  hm::heap_of_pieces(Place::Card, 128 * kMib);
  hm::piece(Pool::Bind, Place::Card, 3 * kMib);
  hm::piece(Pool::Upload, Place::Pc, 5 * kMib);
  hm::heap_of_pieces(Place::Pc, 128 * kMib);
  {
    const hm::Account a = hm::now();
    CHECK(a.pools[static_cast<usize>(Pool::Bind)][0] == before.pools[static_cast<usize>(Pool::Bind)][0] + 3 * kMib);
    CHECK(a.pools[static_cast<usize>(Pool::Upload)][1] == before.pools[static_cast<usize>(Pool::Upload)][1] + 5 * kMib);
    CHECK(a.free[0] == before.free[0] + 125 * kMib && a.free[1] == before.free[1] + 123 * kMib);
    CHECK(a.total(Place::Card) == before.total(Place::Card) + 128 * kMib);
    CHECK(a.total(Place::Pc) == before.total(Place::Pc) + 128 * kMib);
  }
  hm::piece_back(Pool::Bind, Place::Card, 3 * kMib);
  hm::piece_back(Pool::Upload, Place::Pc, 5 * kMib);
  hm::heap_of_pieces_gone(Place::Card, 128 * kMib);
  hm::heap_of_pieces_gone(Place::Pc, 128 * kMib);
  const hm::Account after = hm::now();
  CHECK(after.pools == before.pools && after.free == before.free);

  // The pools of a place, largest first; equal ones in the pools' order.
  hm::Account a;
  a.pools[static_cast<usize>(Pool::Copies)][0] = 7;
  a.pools[static_cast<usize>(Pool::Streamed)][0] = 7;
  a.pools[static_cast<usize>(Pool::Bind)][0] = 9;
  a.pools[static_cast<usize>(Pool::Upload)][1] = 1;
  const auto card = a.largest(Place::Card);
  REQUIRE(card.size() == 3);
  CHECK(card[0].first == Pool::Bind && card[1].first == Pool::Streamed && card[2].first == Pool::Copies);
  CHECK(a.largest(Place::Pc).size() == 1);
}

TEST(gpu_hostmem_pressure_requires_a_real_local_budget_and_an_elapsed_interval) {
  hm::Groups groups = {{{0, kGib, 0, 0}, {kGib, 2 * kGib, 0, 0}}};
  CHECK(!hm::detail::pressure_due(groups, 0, 0));
  groups[0][0] = kGib;
  CHECK(!hm::detail::pressure_due(groups, 0, 0));  // shared alone is over
  groups[0][1] += 1;
  CHECK(hm::detail::pressure_due(groups, 0, 0));
  CHECK(!hm::detail::pressure_due(groups, 59'999, 60'000));
  CHECK(hm::detail::pressure_due(groups, 60'000, 60'000));
  const auto before = cm::cardmem_hooks();
  cm::detail::reset();
  cm::CardmemHooks hooks;
  hooks.host_initialized = [] { return true; };
  hooks.host_video_memory = [](std::array<u64, 4>*) {
    CHECK(false);  // A diagnostic must never initiate a new look.
    return false;
  };
  cm::set_cardmem_hooks(hooks);
  CHECK(!cm::sampled_streamed_bytes());
  cm::set_cardmem_hooks(before);
}

TEST(gpu_hostmem_line) {
  const hm::HostmemHooks before = hm::hostmem_hooks();
  hm::set_hostmem_hooks({});
  hm::Account a;
  a.pools[static_cast<usize>(Pool::Streamed)][0] = 3000 * kMib;
  a.pools[static_cast<usize>(Pool::Textures)][0] = 1000 * kMib;
  a.pools[static_cast<usize>(Pool::Upload)][1] = 77 * kMib;
  a.pools[static_cast<usize>(Pool::ReadBack)][1] = 78 * kMib;
  a.free = {200 * kMib, 9 * kMib};
  a.streamed_free = 150 * kMib;
  const hm::Groups groups = {{{8192 * kMib, 4000 * kMib, 0, 0}, {16000 * kMib, 300 * kMib, 0, 0}}};
  hm::WcDemand demand;
  demand.counts = {512 * kMib, 600 * kMib, 3, 0};
  demand.a_frame = {1.25, 0.0125, 0.75, 0.5};
  const std::string line = hm::detail::line_text(a, 400 * kMib, groups, true,
                                                 std::array<u64, 3>{700 * kMib, 1024 * kMib, 64 * kMib}, demand, 2, "; X");
  CHECK(line ==
        "the layer's memory on the host device, MB, as the card's use passes its budget: on the card 4200: streamed "
        "textures 3000 (kept mip textures 400), texture objects 1000; free in the layer's heaps there 200 (of it in "
        "the streamed textures' heaps 150); in the PC's memory 164: read-backs 78, upload, staging 77; free in the "
        "layer's heaps there 9; the system's count: the card's own memory in use 4000 of a budget of 8192, the PC's "
        "shared with the card in use 300 of 16000; on the card and in no pool (the runtime's and the driver's, "
        "DLSS's, the swap chain, pipelines, descriptor heaps): -200; the title's write-combined heap: 700 of 1024 "
        "handed out, its largest allocation 64, committed for it 512 (at most 600), 3 pages committed for an access "
        "outside an allocation, 0 commits refused, 1.2 commits (0.013 ms) and 0.8 decommits (0.500 ms) a frame; 2 "
        "objects not counted (they took no private data); X");
  const auto pressure = hm::detail::line_text(a, std::nullopt, groups, false, std::nullopt, std::nullopt, 0, {});
  CHECK(pressure.find("streamed textures 3000, texture objects 1000") != std::string::npos);
  CHECK(pressure.find("kept mip textures") == std::string::npos);
  CHECK(pressure.find("in no pool") == std::string::npos);
  CHECK(pressure.ends_with("streamed heap counts sampled within the last second"));
  CHECK(pressure.find("in use 4000 of a budget of 8192") != std::string::npos);
  const std::string bare =
      hm::detail::line_text(hm::Account{}, 0, std::nullopt, false, std::array<u64, 3>{1, 0, 1}, std::nullopt, 0, "");
  CHECK(bare ==
        "the layer's memory on the host device, MB: on the card 0: ; free in the layer's heaps there 0 (of it in the "
        "streamed textures' heaps 0); in the PC's memory 0: ; free in the layer's heaps there 0; the system reports "
        "no figures");
  const std::string whole =
      hm::detail::line_text(hm::Account{}, 0, std::nullopt, false, std::array<u64, 3>{kMib, 2 * kMib, kMib}, std::nullopt, 0, "");
  CHECK(whole.ends_with("the title's write-combined heap: 1 of 2 handed out, its largest allocation 1, committed whole"));
  hm::set_hostmem_hooks(before);
}

// On the host's device: a committed buffer and a heap are counted until the
// host destroys them; a texture by what the device says it takes.
TEST(gpu_hostmem_counts_host_objects_until_the_host_destroys_them) {
  if (!host_device()) {
    std::printf("  (no host D3D12 device: the account of host objects not tested)\n");
    return;
  }
  const hm::HostmemHooks before_hooks = hm::hostmem_hooks();
  hm::HostmemHooks hooks;
  hooks.host_device = [] { return g_device; };
  hm::set_hostmem_hooks(hooks);
  const auto at = [](Pool pool, Place place) { return hm::now().pools[static_cast<usize>(pool)][static_cast<usize>(place)]; };

  D3D12_HEAP_PROPERTIES upload{};
  upload.Type = D3D12_HEAP_TYPE_UPLOAD;
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = 100'000;
  d.Height = 1;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ID3D12Resource* buffer = nullptr;
  REQUIRE(SUCCEEDED(g_device->CreateCommittedResource(&upload, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ,
                                                      nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&buffer))));
  const u64 uploads = at(Pool::Upload, Place::Pc);
  hm::committed(Pool::Upload, upload, buffer);
  // A buffer's width on 64 KiB.
  CHECK(at(Pool::Upload, Place::Pc) == uploads + 2 * 65536);
  buffer->Release();
  CHECK(at(Pool::Upload, Place::Pc) == uploads);

  D3D12_HEAP_PROPERTIES card{};
  card.Type = D3D12_HEAP_TYPE_DEFAULT;
  const D3D12_RESOURCE_DESC t = texture_desc(256, 256, 1);
  ID3D12Resource* texture = nullptr;
  REQUIRE(SUCCEEDED(g_device->CreateCommittedResource(&card, D3D12_HEAP_FLAG_NONE, &t, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                      __uuidof(ID3D12Resource), reinterpret_cast<void**>(&texture))));
  const u64 textures = at(Pool::Textures, Place::Card);
  hm::committed(Pool::Textures, card, texture);
  CHECK(at(Pool::Textures, Place::Card) == textures + g_device->GetResourceAllocationInfo(0, 1, &t).SizeInBytes);
  texture->Release();
  CHECK(at(Pool::Textures, Place::Card) == textures);

  D3D12_HEAP_DESC h{};
  h.SizeInBytes = 4 * kMib;
  h.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
  h.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS;
  ID3D12Heap* heap = nullptr;
  REQUIRE(SUCCEEDED(g_device->CreateHeap(&h, __uuidof(ID3D12Heap), reinterpret_cast<void**>(&heap))));
  const u64 pool = at(Pool::AliasPool, Place::Card);
  hm::heap(Pool::AliasPool, heap);
  CHECK(at(Pool::AliasPool, Place::Card) == pool + 4 * kMib);
  heap->Release();
  CHECK(at(Pool::AliasPool, Place::Card) == pool);
  CHECK(hm::detail::untagged() == 0);

  // install() puts the account behind the heaps', the resources' and the
  // owned copies' tables; what else those tables hold stays.
  const gpu::heaps::HeapsHooks heaps_before = gpu::heaps::heaps_hooks();
  const gpu::resource::ResourceHooks resource_before = gpu::resource::resource_hooks();
  const gpu::ownedslab::OwnedslabHooks owned_before = gpu::ownedslab::ownedslab_hooks();
  hm::install();
  CHECK(gpu::heaps::heaps_hooks().made_at == heaps_before.made_at);
  const u64 bind = at(Pool::Bind, Place::Card);
  gpu::heaps::heaps_hooks().piece(static_cast<usize>(Pool::Bind), Place::Card, 65536);
  CHECK(at(Pool::Bind, Place::Card) == bind + 65536);
  gpu::heaps::heaps_hooks().piece_back(static_cast<usize>(Pool::Bind), Place::Card, 65536);
  CHECK(at(Pool::Bind, Place::Card) == bind);
  REQUIRE(SUCCEEDED(g_device->CreateHeap(&h, __uuidof(ID3D12Heap), reinterpret_cast<void**>(&heap))));
  const u64 copies = at(Pool::Copies, Place::Card);
  gpu::ownedslab::ownedslab_hooks().hostmem_heap(heap);
  CHECK(at(Pool::Copies, Place::Card) == copies + 4 * kMib);
  heap->Release();
  CHECK(at(Pool::Copies, Place::Card) == copies);
  gpu::heaps::set_heaps_hooks(heaps_before);
  gpu::resource::set_resource_hooks(resource_before);
  gpu::ownedslab::set_ownedslab_hooks(owned_before);
  hm::set_hostmem_hooks(before_hooks);
}

TEST(gpu_texheap_failed_attachment_destroys_texture_before_returning_memory) {
  struct Reference {
    unsigned& calls;
    unsigned& order;
    void Release() { order = ++calls; }
  };
  unsigned calls = 0, texture_order = 0, allocation_order = 0;
  Reference resource{calls, texture_order}, piece{calls, allocation_order};
  Reference* texture = &resource;

  // CreatePlacedResource succeeded but SetPrivateDataInterface failed.
  th::detail::finish_placement(texture, &piece, false);
  CHECK(texture == nullptr && calls == 2 && texture_order == 1 && allocation_order == 2);

  // Creation itself failed. Only the allocation needs releasing.
  calls = texture_order = allocation_order = 0;
  th::detail::finish_placement(texture, &piece, false);
  CHECK(texture == nullptr && calls == 1 && texture_order == 0 && allocation_order == 1);

  // The texture holds its own allocation reference and stays with the caller.
  calls = texture_order = allocation_order = 0;
  texture = &resource;
  th::detail::finish_placement(texture, &piece, true);
  CHECK(texture == &resource && calls == 1 && texture_order == 0 && allocation_order == 1);
}

// Textures placed in the allocator's heaps on the host's device: tiny ones
// on 4 KiB, larger ones in the pools' heaps, one larger than a heap in a
// heap of its own; a piece goes back when the host destroys its texture.
TEST(gpu_texheap_places_textures_in_heaps_that_stay) {
  const th::TexheapHooks before = th::texheap_hooks();
  th::set_texheap_hooks({});
  const D3D12_RESOURCE_DESC tiny = texture_desc(64, 64, 1);
  // With no host there is no texture.
  CHECK(th::texture(&tiny, D3D12_RESOURCE_STATE_COMMON) == nullptr);
  if (!host_device()) {
    std::printf("  (no host D3D12 device: the streamed textures' heaps not tested)\n");
    th::set_texheap_hooks(before);
    return;
  }
  const cm::CardmemHooks card_before = cm::cardmem_hooks();
  card(64 * kGib, kGib);
  th::TexheapHooks hooks;
  hooks.host_device = [] { return g_device; };
  hooks.made_at = [](const char* what, u64 bytes, const std::source_location&) {
    CHECK(std::string_view(what) == "texture placed in a heap" && bytes != 0);
    ++g_made_told;
  };
  th::set_texheap_hooks(hooks);
  (void)cm::line(hm::Account{}, 0);  // the counts from here

  ID3D12Resource* a = th::texture(&tiny, D3D12_RESOURCE_STATE_COMMON);
  REQUIRE(a != nullptr);
  const auto bytes_a = th::bytes();
  REQUIRE(bytes_a.has_value());
  const u64 first_block = th::packed() ? th::kPackedBlock : th::kBlock;
  CHECK((*bytes_a)[0] >= first_block && (*bytes_a)[1] != 0 && (*bytes_a)[1] <= 65536);
  const D3D12_RESOURCE_DESC got = a->GetDesc();
  CHECK(got.Width == 64 && got.Height == 64 && got.Format == DXGI_FORMAT_R8G8B8A8_UNORM);
  // 1024x1024 with its levels: in a pool's heap, on 64 KiB.
  const D3D12_RESOURCE_DESC large = texture_desc(1024, 1024, 0);
  ID3D12Resource* b = th::texture(&large, D3D12_RESOURCE_STATE_COMMON);
  REQUIRE(b != nullptr);
  const auto bytes_b = th::bytes();
  CHECK((*bytes_b)[1] >= (*bytes_a)[1] + 4 * kMib);
  // The account reads the allocator's counts: the pieces are the streamed
  // pool's, the rest of the heaps free space.
  const hm::Account account = hm::now();
  CHECK(account.streamed_free == (*bytes_b)[0] - (*bytes_b)[1]);
  CHECK(account.pools[static_cast<usize>(Pool::Streamed)][0] >= (*bytes_b)[1]);
  // 4096x4096 with its levels is over a heap's 64 MiB: a heap of its own.
  const D3D12_RESOURCE_DESC huge = texture_desc(4096, 4096, 0);
  ID3D12Resource* c = th::texture(&huge, D3D12_RESOURCE_STATE_COMMON);
  REQUIRE(c != nullptr);
  const auto blocks = th::blocks();
  REQUIRE(blocks.has_value());
  CHECK((*blocks)[0] >= 1 && (*blocks)[2] >= (*blocks)[1] + 64 * kMib);
  if (th::packed()) {
    CHECK((*blocks)[1] == (*blocks)[0] * th::kBlock - (th::kBlock - th::kPackedBlock));
  } else {
    CHECK((*blocks)[1] == (*blocks)[0] * th::kBlock);
  }
  CHECK(g_made_told == 3);
  const std::string line = cm::line(hm::now(), 0);
  CHECK(line.find("0 textures placed in a heap made past it, 1 given a heap of their own; of 3 streamed textures placed") !=
        std::string::npos);
  CHECK(line.find("; the streamed textures' heaps: ") != std::string::npos);
  // With no room under the target a texture still finds the heaps' free space.
  card(kGib, kGib);
  ID3D12Resource* d = th::texture(&large, D3D12_RESOURCE_STATE_COMMON);
  REQUIRE(d != nullptr);
  CHECK(cm::line(hm::now(), 0).find("0 textures placed in a heap made past it, 0 given a heap of their own; of 1 streamed") !=
        std::string::npos);
  if (th::packed()) {
    CHECK(line.find(" totaling ") != std::string::npos);
    const auto medium = texture_desc(512, 512, 1);
    ID3D12Resource* m = th::texture(&medium, D3D12_RESOURCE_STATE_COMMON);
    REQUIRE(m != nullptr);
    CHECK((*th::blocks())[1] == (*blocks)[1] + th::kPackedBlock);
    m->Release();
  }
  // The pieces go back with the textures.
  const u64 taken = (*th::bytes())[1];
  d->Release();
  c->Release();
  b->Release();
  a->Release();
  const u64 left = (*th::bytes())[1];
  CHECK(left + 64 * kMib + 8 * kMib <= taken);

  // install() puts texture() and bytes() behind the resources' and the mips' tables.
  const gpu::resource::ResourceHooks resource_before = gpu::resource::resource_hooks();
  const gpu::mips::MipsHooks mips_before = gpu::mips::mips_hooks();
  th::install();
  cm::install();
  u64 heaps = 0, in_pieces = 0;
  CHECK(gpu::mips::mips_hooks().texheap_bytes(&heaps, &in_pieces) && heaps == (*th::bytes())[0] && in_pieces == left);
  gpu::mips::CardFigures figures;
  CHECK(gpu::mips::mips_hooks().cardmem_figures(&figures) && figures.used == kGib && figures.target == kGib - 256 * kMib &&
        figures.reserve == 256 * kMib);
  gpu::mips::mips_hooks().cardmem_kept_dropped(5 * kMib);
  CHECK(cm::line(hm::now(), 0).find("1 kept textures dropped for it (5 MB)") != std::string::npos);
  gpu::resource::ResourceDesc rd{};
  static_assert(sizeof(gpu::resource::ResourceDesc) == sizeof(D3D12_RESOURCE_DESC));
  std::memcpy(&rd, &tiny, sizeof rd);
  ID3D12Resource* e = gpu::resource::resource_hooks().texheap_texture(&rd, D3D12_RESOURCE_STATE_COMMON);
  CHECK(e != nullptr);
  if (e != nullptr) e->Release();
  gpu::resource::set_resource_hooks(resource_before);
  gpu::mips::set_mips_hooks(mips_before);
  cm::set_cardmem_hooks(card_before);
  cm::detail::reset();
  th::set_texheap_hooks(before);
}

TEST(gpu_cardmem_streaming_pressure_thins_far_bands_first_and_small_cards_get_32mb_heaps_and_2400mb_floor) {
  namespace cd = larp::gpu::cardmem::detail;
  namespace pd = larp::gpu::pager::detail;
  // 1. 32 MiB D3D12MA heaps under 10 GiB, 64 MiB at or above.
  CHECK(th::block_for(6 * kGib) == th::kSmallCardBlock);
  CHECK(th::block_for(8 * kGib) == th::kSmallCardBlock);
  CHECK(th::block_for(12 * kGib) == th::kBlock);
  CHECK(th::block_for(0) == th::kBlock);
  // 2. 2400 MiB auto_stream_budget floor on 6 GB laptop (5226 MiB budget).
  CHECK(pd::auto_stream_budget(0, 5226 * kMib, 6 * kGib, true) == pd::kAutoFloor);
  CHECK(pd::auto_stream_budget(0, 5226 * kMib, 6 * kGib, false) == ((5226 * kMib / 3) & ~u64{0xFFFF}));
  CHECK(pd::auto_stream_budget(1500 * kMib, 5226 * kMib, 6 * kGib, true) == 1500 * kMib);
  // 3. 1/32 target margin (at least 160 MiB): 5226 MiB -> 5062 MiB target.
  CHECK((cm::Figures{5226 * kMib, 5226 * kMib, 0}.target_small_margin() >> 20) == 5226 - 5226 / 32 - 1);
  CHECK((cm::Figures{4096 * kMib, 4096 * kMib, 0}.target_small_margin() == (4096 - 160) * kMib));
  // 4. Pressure state machine: refusals raise to 4, card-over caps at 2, calm lowers with bounce backoff.
  // Even at level 4, band 3 (nearest NPCs/characters) caps adaptive drop at 1 level so close-up assets
  // do not collapse into mip-tail clay blobs while band <= 2 drops 2 levels.
  CHECK(cd::adaptive_drop(4, 0) == 2 && cd::adaptive_drop(4, 2) == 2 && cd::adaptive_drop(4, 3) == 1);
  cd::Pressure p{};
  const cd::Sample pressed{1000, 1000, false};
  const cd::Sample calm{0, 700, false};
  std::vector<u32> steps;
  for (u32 i = 0; i < cd::kRaiseFrames * cd::kMostPressure; ++i) {
    if (const auto lvl = p.step(pressed)) steps.push_back(*lvl);
  }
  CHECK((steps == std::vector<u32>{1, 2, 3, 4}));
  for (u32 i = 0; i < cd::kLowerFrames - 1; ++i) CHECK(!p.step(calm).has_value());
  CHECK(p.step(calm) == std::optional<u32>(3));
  // Immediate re-press within kBounceFrames doubles next calm requirement.
  for (u32 i = 0; i < cd::kRaiseFrames - 1; ++i) CHECK(!p.step(pressed).has_value());
  CHECK(p.step(pressed) == std::optional<u32>(4));
  CHECK(p.bounces == 1);
  for (u32 i = 0; i < (cd::kLowerFrames << 1) - 1; ++i) CHECK(!p.step(calm).has_value());
  CHECK(p.step(calm) == std::optional<u32>(3));

  // 5. Runtime integration & line_text purity under LARP_NEO_STREAM_PRESSURE=1 via neo::set_neo_calls.
  const auto neo_saved = larp::gpu::neo::neo_calls();
  larp::gpu::neo::set_neo_calls(larp::gpu::neo::NeoCalls{
      [](std::string_view name) -> std::optional<std::string> {
        return name == "LARP_NEO_STREAM_PRESSURE" ? std::optional<std::string>("1") : std::nullopt;
      },
      [](larp::Level, std::string_view, std::string_view) {}});
  cd::reset();
  CHECK(cm::stream_pressure_enabled());
  const cm::Figures fig6g{5226 * kMib, 5226 * kMib, 4800 * kMib};
  CHECK(cm::effective_target(fig6g) == fig6g.target_small_margin());
  // Default detail::line_text stays pure (1/8 margin, 64 MiB blocks) regardless of active switch.
  const std::string pure_line = cd::line_text(fig6g, hm::Account{}, 0, std::array<u64, 3>{2, 128 * kMib, 128 * kMib}, {});
  CHECK(pure_line.find("2 of 64 MB") != std::string::npos);
  const std::string pressure_line =
      cd::line_text(fig6g, hm::Account{}, 0, std::array<u64, 3>{2, 64 * kMib, 64 * kMib}, {}, th::kSmallCardBlock, true);
  CHECK(pressure_line.find("2 of 32 MB") != std::string::npos);
  larp::gpu::neo::set_neo_calls(neo_saved);
  cd::reset();
  CHECK(!cm::stream_pressure_enabled());
  CHECK(cm::effective_target(fig6g) == fig6g.target());

  // 6. Z3-discovered edge-case witnesses:
  // (a) u64 wraparound witness (ask_bytes = 18446744072565427709 must be rejected, never wrapped below target).
  CHECK(!cd::may_grow_to_target(2173590171ull, 11177197ull, 18446744072565427709ull, 6442450944ull));
  CHECK(!cd::may_place_by(cm::Figures{6442450944ull, 6442450944ull, 2173590171ull}, 11177197ull,
                          18446744072565427709ull));
  // (b) 2400 MiB floor never exceeds min(process_budget, physical) on <=4 GB or budget-starved cards.
  CHECK(pd::auto_stream_budget(0, 2000 * kMib, 4096 * kMib, true) == 2000 * kMib);
  // (c) Corrupted/oversized bounces count (>=32) never triggers u32 shift UB in Pressure::step.
  cd::Pressure p_ub{.level = 2, .hot = 0, .calm = (cd::kLowerFrames << cd::kMostBounces) - 1, .bounces = 99};
  CHECK(p_ub.step(calm) == std::optional<u32>(1));
}
