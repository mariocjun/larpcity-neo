// pager.rs: its own tests (the automatic budget, resting blocks, the
// refusals' line), and the allocator on an arena reserved here, with a
// stand-in for the title's lock and counters.
#include <windows.h>

// Compiler intrinsics and standard headers.
#include <intrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/resource.h"

using namespace larp;
namespace pg = larp::gpu::pager;
namespace pd = larp::gpu::pager::detail;
using pd::Refused;

namespace {

constexpr u64 kMib = u64{1} << 20;
constexpr u64 kPage = pg::kPage;

// What the title keeps for its pager.
struct FakeTitle {
  int lock = 0;
  int locks = 0;
  u64 used = 0;
  u64 budget = 0;
  u64 peak = 0;
  u8 starved = 0;
  u64 categories[10] = {};
};
FakeTitle g_title;

void __stdcall take_lock(usize lock) {
  ++*reinterpret_cast<int*>(lock);
  ++g_title.locks;
}
void __stdcall give_lock(usize lock) { --*reinterpret_cast<int*>(lock); }

pg::Title where() {
  pg::Title t;
  t.lock = reinterpret_cast<usize>(&g_title.lock);
  t.lock_fn = reinterpret_cast<usize>(&take_lock);
  t.unlock_fn = reinterpret_cast<usize>(&give_lock);
  t.used = reinterpret_cast<usize>(&g_title.used);
  t.budget = reinterpret_cast<usize>(&g_title.budget);
  t.starved = reinterpret_cast<usize>(&g_title.starved);
  t.peak = reinterpret_cast<usize>(&g_title.peak);
  t.categories = reinterpret_cast<usize>(&g_title.categories[0]);
  return t;
}

// The range a storage read still writes.
usize g_busy[2] = {0, 0};
bool in_flight(usize at, usize len) { return at < g_busy[1] && g_busy[0] < at + len; }

std::vector<std::pair<usize, usize>> g_released;

// A resource map: `virtuals` then `physicals` chunks of `sizes`.
struct Map {
  u8 bytes[16 + 24 * 6] = {};
  Map(u8 virtuals, u8 physicals, std::initializer_list<u64> sizes) {
    bytes[0] = virtuals;
    bytes[1] = physicals;
    usize i = 0;
    for (const u64 s : sizes) std::memcpy(bytes + 16 + 24 * i++ + 16, &s, 8);
  }
  [[nodiscard]] usize at(usize i) const {
    u64 v;
    std::memcpy(&v, bytes + 16 + 24 * i + 8, 8);
    return static_cast<usize>(v);
  }
  [[nodiscard]] usize base() const {
    u64 v;
    std::memcpy(&v, bytes + 8, 8);
    return static_cast<usize>(v);
  }
  void keep(u16 slots) { std::memcpy(bytes + 2, &slots, 2); }
};

bool committed(usize at) {
  MEMORY_BASIC_INFORMATION info{};
  return VirtualQuery(reinterpret_cast<void*>(at), &info, sizeof info) != 0 && info.State == MEM_COMMIT;
}

// An arena of `pages` pages (and half a page more, which is not the
// allocator's), the title's budget `budget`.
struct Arena {
  usize base = 0;
  usize len = 0;
  gpu::pager::PagerHooks before;
  Arena(u32 pages, u64 budget, std::optional<u64> asked = std::nullopt) {
    before = pg::pager_hooks();
    pd::reset();
    g_title = {};
    g_title.budget = budget;
    g_busy[0] = g_busy[1] = 0;
    g_released.clear();
    len = pages * kPage + 0x8000;
    base = reinterpret_cast<usize>(VirtualAlloc(nullptr, len, MEM_RESERVE, PAGE_NOACCESS));
    pg::PagerHooks hooks;
    hooks.pieces_released = [](usize address, usize bytes) { g_released.emplace_back(address, bytes); };
    pg::set_pager_hooks(hooks);
    pg::install(where(), in_flight, asked);
    if (base != 0) pg::open(base, len);
  }
  ~Arena() {
    if (base != 0) VirtualFree(reinterpret_cast<void*>(base), 0, MEM_RELEASE);
    pd::reset();
    pg::set_pager_hooks(before);
  }
};

}  // namespace

TEST(gpu_pager_auto_stream_budget_only_lowers_small_cards_without_an_asked_budget) {
  constexpr u64 kGib = u64{1} << 30;
  // An asked-for budget always stands, whatever the card.
  CHECK(pd::auto_stream_budget(2000 * kMib, 8 * kGib, 8 * kGib) == 2000 * kMib);
  CHECK(pd::auto_stream_budget(2000 * kMib, 16 * kGib, 16 * kGib) == 2000 * kMib);
  // No ask: a third of the smaller of the process's budget and the adapter's
  // memory, where that memory is under 10 GiB.
  CHECK(pd::auto_stream_budget(0, 8 * kGib, 8 * kGib) == ((8 * kGib / 3) & ~u64{0xFFFF}));
  CHECK(pd::auto_stream_budget(0, 6 * kGib, 8 * kGib) == 2 * kGib);
  // A larger adapter whose process budget is under the gate is no small card.
  CHECK(pd::auto_stream_budget(0, 8 * kGib, 16 * kGib) == 0);
  CHECK(pd::auto_stream_budget(0, 4 * kGib, 16 * kGib) == 0);
  CHECK(pd::auto_stream_budget(0, 10 * kGib, 10 * kGib) == 0);
  CHECK(pd::auto_stream_budget(0, 16 * kGib, 16 * kGib) == 0);
  CHECK(pd::auto_stream_budget(0, 0, 0) == 0);
  CHECK(pd::auto_stream_budget(0, 8 * kGib, 0) == 0);
}

TEST(gpu_pager_settling_resting_entries_reuses_capacity_while_reads_remain_in_flight) {
  std::vector<pd::Resting> resting;
  resting.reserve(8);
  for (const u32 page : {1u, 2u, 3u, 4u}) resting.emplace_back(page, usize{0}, 1u);
  const usize capacity = resting.capacity();
  std::vector<u32> released;
  pd::settle_resting(
      resting, [](u32 page, usize) { return page % 2 == 0; }, [&](u32 page, usize, u32) { released.push_back(page); });
  std::sort(released.begin(), released.end());
  CHECK((released == std::vector<u32>{1, 3}));
  CHECK(resting.size() == 2);
  for (const auto& r : resting) CHECK(std::get<0>(r) % 2 == 0);
  CHECK(resting.capacity() == capacity);
  int gone = 0;
  for (int i = 0; i < 32; ++i) {
    pd::settle_resting(
        resting, [](u32, usize) { return true; }, [&](u32, usize, u32) { ++gone; });
    CHECK(resting.capacity() == capacity);
  }
  CHECK(gone == 0);
}

TEST(gpu_pager_refusals_are_said_at_once_then_at_most_once_a_period) {
  using std::chrono::milliseconds;
  using std::chrono::seconds;
  const auto t0 = pd::Refusals::Clock::now();
  const auto every = pd::kRefusalsEvery;
  {
    // Quiet until a hand-out is refused.
    pd::Refusals r;
    CHECK(!r.note(t0, Refused{}));
    CHECK(!r.note(t0 + seconds(600), Refused{}));
  }
  {
    pd::Refusals r;
    const auto first = r.note(t0, Refused{3, 3 << 20, 1, 64 << 10});
    REQUIRE(first.has_value());
    CHECK((first->first == Refused{3, 3 << 20, 1, 64 << 10}) && !first->second);
    // Within the period: counted and summed, not said.
    CHECK(!r.note(t0 + seconds(1), Refused{5, 5 << 20, 0, 0}));
    CHECK(!r.note(t0 + every - milliseconds(1), Refused{2, 8 << 10, 4, 4 << 20}));
    // At the period: the sums since the last line, and the time since it.
    const auto second = r.note(t0 + every, Refused{});
    REQUIRE(second.has_value());
    CHECK((second->first == Refused{7, (5 << 20) + (8 << 10), 4, 4 << 20}) && second->second == every);
    // Counts and bytes start again from zero.
    CHECK(!r.note(t0 + 3 * every, Refused{}));
    const auto third = r.note(t0 + 3 * every, Refused{0, 0, 2, 128 << 10});
    REQUIRE(third.has_value());
    CHECK((third->first == Refused{0, 0, 2, 128 << 10}) && third->second == 2 * every);
  }
  {
    // The lock is taken only with refusals new or held.
    CHECK(!pd::must_note(Refused{}, false));
    CHECK(pd::must_note(Refused{}, true));
    CHECK(pd::must_note(Refused{0, 0, 1, 0}, false));
    CHECK(pd::must_note(Refused{0, 64 << 10, 0, 0}, false));
    pd::Refusals r;
    CHECK(!r.held());
    CHECK(r.note(t0, Refused{1, 1, 0, 0}).has_value());
    CHECK(!r.held());
    CHECK(!r.note(t0, Refused{0, 0, 1, 1}));
    CHECK(r.held());
    CHECK(r.note(t0 + every, Refused{}).has_value());
    CHECK(!r.held());
  }
  {
    // The sums saturate.
    pd::Refusals r;
    CHECK(r.note(t0, Refused{1, 1, 0, 0}).has_value());
    CHECK(!r.note(t0, Refused{1, ~u64{0}, 0, 0}));
    const auto said = r.note(t0 + every, Refused{});
    REQUIRE(said.has_value());
    CHECK((said->first == Refused{1, ~u64{0}, 0, 0}) && said->second == every);
  }
}

TEST(gpu_pager_refusals_line_says_the_bytes_refused_per_reason) {
  const std::string line = pd::refusals_line(Refused{12, 48 << 20, 3, 1'258'291}, pd::kRefusalsEvery, u64{1998} << 20,
                                             u64{2000} << 20, pd::budget_from(pd::kBudgetAuto));
  CHECK(line ==
        "streamed memory: 12 refusals of 48.0 MB in all for the title's budget and 3 of 1.2 MB for room in the arena in "
        "the last 60 s (in use 1998.0 MB of a 2000.0 MB budget, automatic for this card's memory); while refused, the "
        "title may show lower-detail or missing streamed models and textures");
  const std::string first =
      pd::refusals_line(Refused{1, 64 << 10, 0, 0}, std::nullopt, 0, 0, pd::budget_from(pd::kBudgetTitles));
  CHECK(first.find("1 refusal of 0.1 MB in all for the title's budget and 0 of 0.0 MB for room in the arena since the "
                   "start (in use 0.0 MB of a 0.0 MB budget, the title's own)") != std::string::npos);
  CHECK(pd::budget_from(pd::kBudgetAsked) == "asked for at launch");
}

TEST(gpu_pager_shapes) {
  CHECK((pd::longest_free(0) == std::pair<u32, u32>{0, 16}));
  CHECK((pd::longest_free(0xFFFF) == std::pair<u32, u32>{0, 0}));
  CHECK((pd::longest_free(0b0000'1111'0000'0011) == std::pair<u32, u32>{2, 6}));
  CHECK((pd::longest_free(0b0000'0000'1000'0000) == std::pair<u32, u32>{8, 8}));
  CHECK(pd::first_fit(0, 16) == 0u && !pd::first_fit(1, 16));
  CHECK(pd::first_fit(0b0000'1111'0000'0011, 4) == 2u && pd::first_fit(0b0000'1111'0000'0011, 7) == std::nullopt);
  CHECK(pd::first_fit(0x7FFF, 1) == 15u);
  CHECK(pd::order_for(0) == 0 && pd::order_for(1) == 0 && pd::order_for(kPage) == 0 && pd::order_for(kPage + 1) == 1);
  CHECK(pd::order_for(3 * kPage) == 2 && pd::order_for(4 * kPage) == 2 && pd::order_for(5 * kPage) == 3);
  CHECK(pd::round64k(0) == 0 && pd::round64k(1) == kPage && pd::round64k(kPage) == kPage && pd::round64k(~u64{0}) == 0);
  CHECK(pd::slots_for(0) == 1 && pd::slots_for(1) == 1 && pd::slots_for(4096) == 1 && pd::slots_for(4097) == 2);
  CHECK(pd::slots_for(61441) == 16 && pd::slots_for(1 << 20) == 16);
  // The buddy allocator: the lowest free block that fits, joined again when given back.
  pd::Buddy b(11);
  CHECK(b.take(3) == 0u && b.take(0) == 8u && b.take(1) == std::nullopt && b.take(0) == 9u && b.take(0) == 10u);
  CHECK(b.take(0) == std::nullopt);
  b.give(8, 0);
  b.give(9, 0);
  CHECK(b.take(1) == 8u);
  b.give(0, 3);
  CHECK(b.take(0) == 0u && b.take(0) == 1u && b.take(1) == 2u && b.take(2) == 4u);
  b.give(1, 0);
  b.give(4, 2);
  b.give(0, 0);
  b.give(2, 1);
  CHECK(b.take(3) == 0u);
}

TEST(gpu_pager_hands_out_blocks_and_slots_of_its_arena) {
  CHECK(!pg::in_arena(0x10000, 1) && !pg::meets_window(0x10000, 1));
  Arena a(64, 32 * kPage);
  REQUIRE(a.base != 0);
  CHECK(pg::in_arena(a.base, 64 * kPage) && !pg::in_arena(a.base, 64 * kPage + 1) && !pg::in_arena(a.base - 1, 2));
  CHECK(!pg::in_arena(a.base + 1, ~usize{0}));
  // The windows are the reservation's whole length.
  CHECK(pg::meets_window(a.base + 64 * kPage, 0) && !pg::meets_window(a.base + a.len, 1) && pg::meets_window(a.base - 1, 2));
  CHECK(!pg::meets_window(a.base - 1, 1));

  // Two CPU chunks (a block of 3 pages in one of 4, 5 slots) and two GPU
  // chunks (a page, a slot): the CPU's and the GPU's slots in pages apart.
  Map m(2, 2, {3 * kPage, 5 * 4096 - 1, 61442, 100});
  CHECK(pg::alloc_map(m.bytes));
  CHECK(g_title.lock == 0 && g_title.locks == 1);
  CHECK(m.at(0) == a.base && m.base() == a.base);
  CHECK(m.at(1) == a.base + 4 * kPage && m.at(2) == a.base + 5 * kPage && m.at(3) == a.base + 6 * kPage);
  // Committed: the chunk's pages, not the rest of its block.
  CHECK(committed(a.base) && committed(a.base + 3 * kPage - 1) && !committed(a.base + 3 * kPage));
  CHECK(committed(m.at(1)) && committed(m.at(2)) && committed(m.at(3)) && !committed(a.base + 7 * kPage));
  CHECK(pd::committed_bytes() == 6 * kPage);
  // The title's count: the blocks' 64 KiB and a page for each small page.
  CHECK(g_title.used == 3 * kPage + kPage + kPage + kPage && g_title.peak == g_title.used && g_title.starved == 0);
  CHECK(pd::counted_resting().first == 6 * kPage);
  // More slots of each class come from the pages there are, first fit.
  Map n(1, 1, {4096, 16 * 4096 - 4095});
  CHECK(pg::alloc_map(n.bytes));
  CHECK(n.at(0) == a.base + 4 * kPage + 5 * 4096);
  // 16 slots take a page of their own.
  CHECK(n.at(1) == a.base + 7 * kPage);
  CHECK(g_title.used == 7 * kPage);
  // An empty map: its base is whatever its first chunk's place holds.
  Map none(0, 0, {});
  const u64 mark = 0x1234;
  std::memcpy(none.bytes + 24, &mark, 8);
  CHECK(pg::alloc_map(none.bytes) && none.base() == 0x1234);

  // Given back: the pieces of the buffers there are released, the pages decommitted.
  g_released.clear();
  pg::free_map(m.bytes);
  CHECK((g_released == std::vector<std::pair<usize, usize>>{
                           {a.base, 4 * kPage}, {a.base + 4 * kPage, 5 * 4096}, {a.base + 5 * kPage, kPage}, {a.base + 6 * kPage, 4096}}));
  CHECK(!committed(a.base) && committed(a.base + 4 * kPage) && !committed(a.base + 5 * kPage) && !committed(a.base + 6 * kPage));
  CHECK(g_title.used == 2 * kPage);
  pg::free_map(n.bytes);
  CHECK(g_title.used == 0 && pd::committed_bytes() == 0 && pd::counted_resting().first == 0);
  CHECK(g_title.peak == 7 * kPage);
  CHECK(pd::breaches() == 0);
  const auto c = pd::take_counts();
  CHECK(c[pd::kBlocksCpu] == 1 && c[pd::kBlocksGpu] == 1 && c[pd::kSlotsCpu] == 2 && c[pd::kSlotsGpu] == 2);
  CHECK(c[pd::kFreedCpu] == 1 && c[pd::kFreedGpu] == 1 && c[pd::kFreedSlotsCpu] == 2 && c[pd::kFreedSlotsGpu] == 2);
  CHECK(c[pd::kSmallPages] == 3 && c[pd::kSmallEmptied] == 3 && c[pd::kCommits] == 5 && c[pd::kDecommits] == 5);
  // The whole arena is free again: a block of all of it fits.
  Map all(1, 0, {64 * kPage});
  g_title.budget = 64 * kPage;
  CHECK(pg::alloc_map(all.bytes) && all.at(0) == a.base);
  pg::free_map(all.bytes);
}

TEST(gpu_pager_refuses_past_the_budget_and_undoes_a_map_with_no_room) {
  Arena a(8, 6 * kPage);
  REQUIRE(a.base != 0);
  // The estimate does not fit: refused, the title starved.
  Map big(1, 0, {7 * kPage});
  CHECK(!pg::alloc_map(big.bytes));
  CHECK(g_title.starved == 1 && g_title.used == 0);
  auto c = pd::take_counts();
  CHECK(c[pd::kRefusedBudget] == 1 && c[pd::kRefusedBudgetBytes] == 7 * kPage);
  // It fits the budget but not the arena: 4 pages, then 4 more that are not
  // free in one block after a small page took one. All goes back.
  Map m(2, 1, {100, 4 * kPage, 2 * kPage});
  g_title.budget = 16 * kPage;
  Map hold(1, 0, {4 * kPage});
  CHECK(pg::alloc_map(hold.bytes) && hold.at(0) == a.base);
  CHECK(!pg::alloc_map(m.bytes));
  c = pd::take_counts();
  CHECK(c[pd::kRefusedRoom] == 1 && c[pd::kRefusedRoomBytes] == 4 * kPage && c[pd::kRefusedMaps] == 1);
  CHECK(g_title.used == 4 * kPage && pd::counted_resting().first == 4 * kPage && pd::committed_bytes() == 4 * kPage);
  // A new small page is refused where the use stands at the budget.
  g_title.budget = g_title.used;
  Map slot(1, 0, {0});
  CHECK(!pg::alloc_map(slot.bytes));
  c = pd::take_counts();
  CHECK(c[pd::kRefusedBudget] == 1 && c[pd::kRefusedBudgetBytes] == 4096);
  // The refusals are said by the frame's line (its counts were taken above:
  // nothing to say, nothing held).
  pg::line(1.0);
  CHECK(pd::breaches() == 0);
  pg::free_map(hold.bytes);
}

TEST(gpu_pager_trims_a_chunk_to_its_first_slots_and_says_what_does_not_match) {
  Arena a(16, 16 * kPage);
  REQUIRE(a.base != 0);
  // A one-page block trimmed to 5 slots: a small page with those handed out.
  Map m(1, 0, {kPage});
  CHECK(pg::alloc_map(m.bytes) && m.at(0) == a.base);
  m.keep(5);
  g_released.clear();
  pg::free_map(m.bytes);
  CHECK((g_released == std::vector<std::pair<usize, usize>>{{a.base + 5 * 4096, 11 * 4096}}));
  CHECK(g_title.used == kPage && committed(a.base) && pd::breaches() == 0);
  auto c = pd::take_counts();
  CHECK(c[pd::kTrims] == 1 && c[pd::kMadeSmall] == 1 && c[pd::kFreedCpu] == 0);
  // The page's other slots are handed out again, to the CPU's chunks only.
  Map cpu(1, 1, {11 * 4096, 4096});
  CHECK(pg::alloc_map(cpu.bytes));
  CHECK(cpu.at(0) == a.base + 5 * 4096 && cpu.at(1) == a.base + kPage);
  // The kept slots go back as a small chunk's.
  Map kept(1, 0, {5 * 4096});
  u64 at = a.base;
  std::memcpy(kept.bytes + 16 + 8, &at, 8);
  pg::free_map(kept.bytes);
  pg::free_map(cpu.bytes);
  CHECK(g_title.used == 0 && pd::committed_bytes() == 0 && pd::breaches() == 0);

  // What does not match is refused and counted: a release of what is not
  // handed out, of the other processor's block, of slots twice, a trim of a
  // block of several pages.
  pg::free_map(kept.bytes);
  CHECK(pd::breaches() == 1);
  Map block(0, 1, {2 * kPage});
  CHECK(pg::alloc_map(block.bytes));
  Map wrong(1, 0, {2 * kPage});
  at = block.at(0);
  std::memcpy(wrong.bytes + 16 + 8, &at, 8);
  pg::free_map(wrong.bytes);
  CHECK(pd::breaches() == 2 && g_title.used == 2 * kPage);
  wrong.keep(3);
  pg::free_map(wrong.bytes);
  CHECK(pd::breaches() == 3);
  at = block.at(0) + 4096;
  Map inside(0, 1, {2 * kPage});
  std::memcpy(inside.bytes + 16 + 8, &at, 8);
  pg::free_map(inside.bytes);
  CHECK(pd::breaches() == 4);
  Map outside(1, 0, {100});
  at = a.base + 64 * kPage;
  std::memcpy(outside.bytes + 16 + 8, &at, 8);
  pg::free_map(outside.bytes);
  CHECK(pd::breaches() == 5);
  pg::free_map(block.bytes);
  CHECK(pd::breaches() == 5 && g_title.used == 0);
}

TEST(gpu_pager_a_block_a_read_still_writes_rests) {
  Arena a(8, 8 * kPage);
  REQUIRE(a.base != 0);
  Map m(1, 0, {2 * kPage});
  CHECK(pg::alloc_map(m.bytes) && m.at(0) == a.base);
  g_busy[0] = a.base + kPage;
  g_busy[1] = a.base + kPage + 1;
  pg::free_map(m.bytes);
  // The title's count leaves at the release; the pages stay committed and
  // are not handed out.
  CHECK((g_title.used == 0 && pd::counted_resting() == std::pair<u64, usize>(0, 1) && committed(a.base)));
  Map n(1, 0, {2 * kPage});
  CHECK(pg::alloc_map(n.bytes) && n.at(0) == a.base + 2 * kPage);
  // The read done: the block is free again before the next is taken.
  g_busy[0] = g_busy[1] = 0;
  Map o(1, 0, {2 * kPage});
  CHECK(pg::alloc_map(o.bytes) && o.at(0) == a.base);
  CHECK(pd::counted_resting().second == 0);
  const auto c = pd::take_counts();
  CHECK(c[pd::kRested] == 1 && c[pd::kInFlightAsks] >= 2);
  pg::free_map(n.bytes);
  pg::free_map(o.bytes);
  CHECK(pd::committed_bytes() == 0 && pd::breaches() == 0);
}

TEST(gpu_pager_lowers_the_titles_budgets_for_the_launch_or_a_small_card) {
  constexpr u64 kGib = u64{1} << 30;
  const auto categories = [] {
    for (usize i = 0; i < 10; ++i) g_title.categories[i] = (i + 1) * 100 * kMib;
  };
  {
    // The launch's budget, below the title's: the categories in its ratio,
    // on 64 KiB.
    Arena a(4, 0);
    REQUIRE(a.base != 0);
    pd::reset();
    g_title.budget = 3000 * kMib;
    categories();
    pg::install(where(), nullptr, 1000 * kMib + 12345);
    pg::open(a.base, a.len);
    CHECK(g_title.budget == 1000 * kMib);
    for (usize i = 0; i < 10; ++i) CHECK(g_title.categories[i] == (((i + 1) * 100 * kMib / 3) & ~u64{0xFFFF}));
  }
  {
    // At or above the title's: the title's stays.
    Arena a(4, 0);
    REQUIRE(a.base != 0);
    pd::reset();
    g_title.budget = 3000 * kMib;
    categories();
    pg::install(where(), nullptr, 3000 * kMib);
    pg::open(a.base, a.len);
    CHECK(g_title.budget == 3000 * kMib && g_title.categories[9] == 1000 * kMib);
  }
  {
    // No ask, a card of 8 GiB whose budget is 6 GiB: a third of the budget.
    const gpu::cardmem::CardmemHooks card_before = gpu::cardmem::cardmem_hooks();
    gpu::cardmem::CardmemHooks card;
    card.host_initialized = [] { return true; };
    card.host_video_memory = [](std::array<u64, 4>* out) {
      *out = {u64{6} << 30, 0, 0, 0};
      return true;
    };
    gpu::cardmem::set_cardmem_hooks(card);
    gpu::cardmem::detail::reset();
    Arena a(4, 0);
    REQUIRE(a.base != 0);
    pd::reset();
    g_title.budget = 3000 * kMib;
    categories();
    pg::PagerHooks hooks;
    hooks.host_adapter_memory = [] { return u64{8} << 30; };
    static u64 opened[2];
    hooks.rt_window_opened = [](u64 base, u64 len) {
      opened[0] = base;
      opened[1] = len;
    };
    pg::set_pager_hooks(hooks);
    pg::install(where(), nullptr, std::nullopt);
    pg::open(a.base, a.len);
    CHECK(g_title.budget == 2 * kGib && g_title.categories[2] == ((300 * kMib * 2048 / 3000) & ~u64{0xFFFF}));
    CHECK(opened[0] == a.base && opened[1] == a.len);
    // A card of 16 GiB: the title's own.
    pd::reset();
    g_title.budget = 3000 * kMib;
    hooks.host_adapter_memory = [] { return u64{16} << 30; };
    pg::set_pager_hooks(hooks);
    pg::install(where(), nullptr, std::nullopt);
    pg::open(a.base, a.len);
    CHECK(g_title.budget == 3000 * kMib);
    gpu::cardmem::set_cardmem_hooks(card_before);
    gpu::cardmem::detail::reset();
  }
  // install_hooks() puts in_arena behind the resources' and the mips' tables.
  const gpu::resource::ResourceHooks resource_before = gpu::resource::resource_hooks();
  const gpu::mips::MipsHooks mips_before = gpu::mips::mips_hooks();
  pg::install_hooks();
  {
    Arena a(4, kPage);
    REQUIRE(a.base != 0);
    CHECK(gpu::resource::resource_hooks().pager_in_arena(a.base + 5, 1) && gpu::mips::mips_hooks().pager_in_arena(a.base, kPage));
    CHECK(!gpu::mips::mips_hooks().pager_in_arena(a.base + 4 * kPage, 1));
  }
  gpu::resource::set_resource_hooks(resource_before);
  gpu::mips::set_mips_hooks(mips_before);
}

namespace {

// Compile-time verification of pager admission and watermark constants
// (static_assert avoids MSVC C4127 in CHECK(...)).
static_assert(pd::kParkTimeoutMs == 2);
static_assert(pd::kSizeClasses == 53);
static_assert(pd::starve_high_watermark(0) == 0);
static_assert(pd::starve_low_watermark(0) == 0);
static_assert(pd::starve_high_watermark(100 * kPage) == 85 * kPage);
static_assert(pd::starve_low_watermark(100 * kPage) == 75 * kPage);
static_assert(pd::starve_high_watermark(~u64{0}) > pd::starve_low_watermark(~u64{0}));
static_assert(pd::chunk_size_class(0, false) == 0);
static_assert(pd::chunk_size_class(4096, false) == 0);
static_assert(pd::chunk_size_class(61441, false) == 15);
static_assert(pd::chunk_size_class(0, true) == 16);
static_assert(pd::chunk_size_class(61441, true) == 31);
static_assert(pd::chunk_size_class(61442, false) == 32);
static_assert(pd::chunk_size_class(2 * kPage, true) == 33);
static_assert(pd::chunk_size_class(4 * kPage, false) == 34);

struct ScopedParkEnv {
  explicit ScopedParkEnv(const char* value) { _putenv_s("LARP_NEO_PAGER_PARK", value != nullptr ? value : ""); }
  ~ScopedParkEnv() {
    _putenv_s("LARP_NEO_PAGER_PARK", "");
    pd::reset();
  }
  ScopedParkEnv(const ScopedParkEnv&) = delete;
  ScopedParkEnv& operator=(const ScopedParkEnv&) = delete;
};

// Thread-safe stand-in for the title's pager lock and counters for concurrent
// stress and 7x ABBA tests.
struct ConcurrentTitle {
  SRWLOCK srw = SRWLOCK_INIT;
  std::atomic<u64> lock_acquisitions{0};
  u64 used = 0;
  u64 budget = 0;
  u64 peak = 0;
  u8 starved = 0;
  u64 categories[10] = {};
};
ConcurrentTitle g_mt_title;

void __stdcall mt_take_lock(usize lock) {
  g_mt_title.lock_acquisitions.fetch_add(1, std::memory_order_relaxed);
  AcquireSRWLockExclusive(reinterpret_cast<PSRWLOCK>(lock));
}
void __stdcall mt_give_lock(usize lock) { ReleaseSRWLockExclusive(reinterpret_cast<PSRWLOCK>(lock)); }

pg::Title mt_where() {
  pg::Title t;
  t.lock = reinterpret_cast<usize>(&g_mt_title.srw);
  t.lock_fn = reinterpret_cast<usize>(&mt_take_lock);
  t.unlock_fn = reinterpret_cast<usize>(&mt_give_lock);
  t.used = reinterpret_cast<usize>(&g_mt_title.used);
  t.budget = reinterpret_cast<usize>(&g_mt_title.budget);
  t.starved = reinterpret_cast<usize>(&g_mt_title.starved);
  t.peak = reinterpret_cast<usize>(&g_mt_title.peak);
  t.categories = reinterpret_cast<usize>(&g_mt_title.categories[0]);
  return t;
}

struct MtArena {
  usize base = 0;
  usize len = 0;
  pg::PagerHooks before;
  MtArena(u32 pages, u64 budget, bool (*may_park_fn)() noexcept = nullptr) {
    before = pg::pager_hooks();
    pd::reset();
    g_mt_title.srw = SRWLOCK_INIT;
    g_mt_title.lock_acquisitions.store(0, std::memory_order_relaxed);
    g_mt_title.used = 0;
    g_mt_title.budget = budget;
    g_mt_title.peak = 0;
    g_mt_title.starved = 0;
    std::memset(g_mt_title.categories, 0, sizeof g_mt_title.categories);
    len = usize{pages} * kPage;
    base = reinterpret_cast<usize>(VirtualAlloc(nullptr, len, MEM_RESERVE, PAGE_NOACCESS));
    pg::PagerHooks hooks;
    hooks.may_park = may_park_fn;
    pg::set_pager_hooks(hooks);
    pg::install(mt_where(), nullptr, std::nullopt);
    if (base != 0) pg::open(base, len);
  }
  ~MtArena() {
    if (base != 0) VirtualFree(reinterpret_cast<void*>(base), 0, MEM_RELEASE);
    pd::reset();
    pg::set_pager_hooks(before);
  }
};

struct SplitMix64 {
  u64 s;
  u64 next() noexcept {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) noexcept { return static_cast<u32>(next() % n); }
};

struct TraceSnap {
  std::vector<u64> outcomes;
  u64 used = 0;
  u64 peak = 0;
  u64 committed = 0;
  u64 counted = 0;
  usize resting = 0;
  u64 breaches = 0;
  u64 fast_refusals = 0;
};

TraceSnap run_differential_trace(const char* env_val) {
  ScopedParkEnv env(env_val);
  Arena a(24, 16 * kPage);
  pg::PagerHooks hooks = pg::pager_hooks();
  hooks.may_park = []() noexcept { return false; };
  pg::set_pager_hooks(hooks);

  SplitMix64 rng{0x51f0'2026'1213ull};
  std::vector<Map> live;
  TraceSnap snap;
  for (u32 step = 0; step < 300; ++step) {
    if ((step % 17) == 0) {
      g_busy[0] = a.base + usize{rng.below(12)} * kPage;
      g_busy[1] = g_busy[0] + kPage;
    } else if ((step % 9) == 0) {
      g_busy[0] = g_busy[1] = 0;
    }
    if ((step % 31) == 0) {
      g_title.budget = u64{4 + rng.below(24)} * kPage;
    }
    const bool do_alloc = live.empty() || (live.size() < 18 && rng.below(10) < 7);
    if (do_alloc) {
      const u8 v_cnt = static_cast<u8>(rng.below(3));
      const u8 p_cnt = static_cast<u8>(v_cnt == 0 ? (1 + rng.below(2)) : rng.below(3));
      Map m(0, 0, {});
      m.bytes[0] = v_cnt;
      m.bytes[1] = p_cnt;
      const usize total_chunks = usize{v_cnt} + p_cnt;
      for (usize i = 0; i < total_chunks; ++i) {
        u64 sz = 0;
        switch (rng.below(6)) {
          case 0:
            sz = 0;
            break;
          case 1:
            sz = u64{1 + rng.below(16)} * 4096 - rng.below(128);
            break;
          case 2:
            sz = 61440 + rng.below(4);
            break;
          case 3:
            sz = kPage * u64{1 + rng.below(4)};
            break;
          case 4:
            sz = kPage * u64{1 + rng.below(6)} - rng.below(4096);
            break;
          default:
            sz = rng.below(3 * kPage);
            break;
        }
        std::memcpy(m.bytes + 16 + 24 * i + 16, &sz, 8);
      }
      const bool ok = pg::alloc_map(m.bytes);
      snap.outcomes.push_back(ok ? 1 : 0);
      if (ok) {
        for (usize i = 0; i < total_chunks; ++i) {
          snap.outcomes.push_back(m.at(i) - a.base);
        }
        live.push_back(m);
      }
    } else {
      const usize idx = rng.below(static_cast<u32>(live.size()));
      Map m = live[idx];
      live[idx] = live.back();
      live.pop_back();
      pg::free_map(m.bytes);
      snap.outcomes.push_back(0xF000ull + live.size());
    }
  }
  const auto [counted, resting] = pd::counted_resting();
  snap.used = g_title.used;
  snap.peak = g_title.peak;
  snap.committed = pd::committed_bytes();
  snap.counted = counted;
  snap.resting = resting;
  snap.breaches = pd::breaches();
  snap.fast_refusals = pd::park_stats().fast_refusals;
  for (Map& m : live) pg::free_map(m.bytes);
  return snap;
}

template <class T>
T quantile_sorted(const std::vector<T>& sorted, f64 q) {
  if (sorted.empty()) return T{};
  const f64 pos = q * static_cast<f64>(sorted.size() - 1);
  const usize idx = static_cast<usize>(pos + 0.5);
  return sorted[idx < sorted.size() ? idx : sorted.size() - 1];
}

struct SummaryStats {
  f64 median = 0.0;
  f64 iqr = 0.0;
};

SummaryStats summarize_f64(std::vector<f64> v) {
  if (v.empty()) return {};
  std::sort(v.begin(), v.end());
  const usize n = v.size();
  const f64 med = (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  const f64 q1 = quantile_sorted(v, 0.25);
  const f64 q3 = quantile_sorted(v, 0.75);
  return {med, q3 - q1};
}

}  // namespace

TEST(gpu_pager_park_legacy_zero_parity_and_differential_oracle) {
  // (a) Switch parsing when unset or non-truthy keeps legacy =0 behavior and
  // logs switch state once at startup.
  static std::vector<std::string> said_lines;
  static std::string fake_env;
  static bool fake_env_set = false;
  const gpu::neo::NeoCalls saved_neo = gpu::neo::neo_calls();
  gpu::neo::set_neo_calls(gpu::neo::NeoCalls{
      .var = [](std::string_view name) -> std::optional<std::string> {
        if (name == "LARP_NEO_PAGER_PARK" && fake_env_set) return fake_env;
        return std::nullopt;
      },
      .say = [](Level, std::string_view, std::string_view text) { said_lines.emplace_back(text); },
  });

  for (const char* off_val : {"0", " off ", "false", "yes", "2", ""}) {
    said_lines.clear();
    fake_env = off_val;
    fake_env_set = true;
    Arena a(256, 100 * kPage);
    REQUIRE(a.base != 0);
    CHECK(!pd::park_enabled());
    CHECK(said_lines.size() == 1);
    if (!said_lines.empty()) {
      CHECK(said_lines[0].find("LARP_NEO_PAGER_PARK") != std::string::npos);
      CHECK(said_lines[0].find("on=false") != std::string::npos);
    }
    // Under =0: 85% usage does NOT raise starved; budget refusal takes Locked
    // every call; freeing down to 0% does NOT clear starved.
    Map m85(1, 0, {85 * kPage});
    CHECK(pg::alloc_map(m85.bytes));
    CHECK(g_title.starved == 0);
    const int locks_before = g_title.locks;
    Map over(1, 0, {16 * kPage});
    for (int i = 0; i < 8; ++i) CHECK(!pg::alloc_map(over.bytes));
    CHECK(g_title.locks == locks_before + 8);
    CHECK(g_title.starved == 1);
    CHECK(pd::park_stats().fast_refusals == 0 && pd::park_stats().park_waits == 0);
    pg::free_map(m85.bytes);
    CHECK(g_title.used == 0 && g_title.starved == 1);
  }
  gpu::neo::set_neo_calls(saved_neo);

  // Differential oracle: 300 randomized multi-chunk / slot / block / resting
  // steps must produce 100% identical allocation decisions and addresses under
  // =0 and =1 (non-parking), while =1 exercises fast_refusals > 0.
  const TraceSnap baseline = run_differential_trace("0");
  const TraceSnap candidate = run_differential_trace("1");
  CHECK(baseline.outcomes == candidate.outcomes);
  CHECK(baseline.used == candidate.used && baseline.peak == candidate.peak);
  CHECK(baseline.committed == candidate.committed && baseline.counted == candidate.counted);
  CHECK(baseline.resting == candidate.resting);
  CHECK(baseline.breaches == 0 && candidate.breaches == 0);
  CHECK(baseline.fast_refusals == 0 && candidate.fast_refusals > 0);
}

TEST(gpu_pager_park_runtime_whitespace_switch_hysteresis_and_size_classes) {
  // (b) Runtime ASCII whitespace-trimmed LARP_NEO_PAGER_PARK=" 1 " and "\ton\n"
  // adherence, single startup log, 85%/75% starve hysteresis, and per-class
  // g_fail_epoch isolation.
  {
    ScopedParkEnv env("\t on \r\n");
    Arena a(8, 8 * kPage);
    REQUIRE(a.base != 0);
    CHECK(pd::park_enabled());
  }

  ScopedParkEnv env(" 1 ");
  Arena a(256, 100 * kPage);
  REQUIRE(a.base != 0);
  CHECK(pd::park_enabled());
  CHECK(pd::free_epoch() >= 1);
  CHECK(pd::free_bytes_mirror() == 100 * kPage);

  // 84% -> starved stays 0; 85% -> starved raised to 1.
  Map m75(1, 0, {75 * kPage});
  Map m9(1, 0, {9 * kPage});
  Map m1(1, 0, {1 * kPage});
  CHECK(pg::alloc_map(m75.bytes));
  CHECK(pg::alloc_map(m9.bytes));
  CHECK(g_title.used == 84 * kPage && g_title.starved == 0);
  CHECK(pg::alloc_map(m1.bytes));
  CHECK(g_title.used == 85 * kPage && g_title.starved == 1);

  // Freeing to 84% stays starved (hysteresis band 75%..85%); freeing to 75%
  // clears starved back to 0.
  const u32 epoch_before_free = pd::free_epoch();
  pg::free_map(m1.bytes);
  CHECK(g_title.used == 84 * kPage && g_title.starved == 1);
  CHECK(pd::free_epoch() == epoch_before_free + 1);
  pg::free_map(m9.bytes);
  CHECK(g_title.used == 75 * kPage && g_title.starved == 0);
  CHECK(pd::free_bytes_mirror() == 25 * kPage);

  // Fast-fail budget refusal at 75% usage: takes ZERO title locks, raises
  // starved, increments fast_refusals and bounded 2 ms park_waits.
  const int locks_before = g_title.locks;
  Map over(1, 0, {26 * kPage});
  CHECK(!pg::alloc_map(over.bytes));
  CHECK(g_title.locks == locks_before);
  CHECK(g_title.starved == 1);
  const pd::ParkStats st1 = pd::park_stats();
  CHECK(st1.fast_refusals == 1 && st1.park_waits == 1 && pd::park_waiters() == 0);
  pg::free_map(m75.bytes);
  CHECK(g_title.used == 0 && g_title.starved == 0);

  // Per-size-class g_fail_epoch isolation under arena fragmentation:
  // Reserve an 8-page arena with 8-page budget, pin odd pages [1, 3, 5, 7] so
  // 4 pages remain free as four disjoint 1-page blocks [0, 2, 4, 6].
  Arena frag(8, 8 * kPage);
  REQUIRE(frag.base != 0);
  Map p[8] = {
      Map(1, 0, {kPage}), Map(1, 0, {kPage}), Map(1, 0, {kPage}), Map(1, 0, {kPage}),
      Map(1, 0, {kPage}), Map(1, 0, {kPage}), Map(1, 0, {kPage}), Map(1, 0, {kPage}),
  };
  for (int i = 0; i < 8; ++i) CHECK(pg::alloc_map(p[i].bytes));
  for (int i = 0; i < 8; i += 2) pg::free_map(p[i].bytes);
  CHECK(pd::free_bytes_mirror() == 4 * kPage);

  // First 2-page request enters slow path, fails buddy.take(1), records
  // fail_epoch for order-1 blocks, and parks 2 ms.
  const usize cls_two = pd::chunk_size_class(2 * kPage, false);
  const usize cls_one = pd::chunk_size_class(kPage, false);
  const int locks_frag0 = g_title.locks;
  Map two(1, 0, {2 * kPage});
  CHECK(!pg::alloc_map(two.bytes));
  CHECK(g_title.locks == locks_frag0 + 1);
  CHECK(pd::fail_epoch(cls_two) == pd::free_epoch());
  CHECK(pd::fail_epoch(cls_one) != pd::free_epoch());

  // Second 2-page request fast-fails lock-free via g_fail_epoch[cls_two].
  CHECK(!pg::alloc_map(two.bytes));
  CHECK(g_title.locks == locks_frag0 + 1);

  // A 1-page request (cls_one) is NOT blocked by cls_two and succeeds at once!
  Map one(1, 0, {kPage});
  CHECK(pg::alloc_map(one.bytes) && one.at(0) == frag.base);
  pg::free_map(one.bytes);

  // Freeing odd page 1 coalesces [0, 1], bumps free_epoch, and unblocks `two`.
  pg::free_map(p[1].bytes);
  CHECK(pg::alloc_map(two.bytes) && two.at(0) == frag.base);
  pg::free_map(two.bytes);
  for (const int odd : {3, 5, 7}) pg::free_map(p[odd].bytes);
  CHECK(g_title.used == 0 && pd::breaches() == 0);
}

TEST(gpu_pager_park_same_buddy_order_budget_and_room_bytes_regression) {
  // Regression for same-buddy-order block sizes (3 * kPage and 4 * kPage share
  // order = 2, cls = 34):
  // 1) Lowering g_title.budget in-image to 3 * kPage and refusing a 4 * kPage
  //    request on the slow path must NOT poison cls = 34 against an immediate
  //    3 * kPage request that fits both budget and arena.
  ScopedParkEnv env("1");
  {
    Arena a(8, 8 * kPage);
    REQUIRE(a.base != 0);
    g_title.budget = 3 * kPage;
    (void)pd::take_counts();

    Map four(1, 0, {4 * kPage});
    CHECK(!pg::alloc_map(four.bytes));
    CHECK(pd::fail_epoch(pd::chunk_size_class(4 * kPage, false)) == 0);

    Map three(1, 0, {3 * kPage});
    CHECK(pg::alloc_map(three.bytes));
    CHECK(g_title.used == 3 * kPage);

    // Now that 3 * kPage is in use, budget_free == 0, so a subsequent 4 * kPage
    // request fast-fails lock-free via total > g_budget_free_bytes.
    const int locks_before = g_title.locks;
    CHECK(!pg::alloc_map(four.bytes));
    CHECK(g_title.locks == locks_before);

    const auto c = pd::take_counts();
    CHECK(c[pd::kRefusedBudget] == 2 && c[pd::kRefusedBudgetBytes] == 8 * kPage);
    pg::free_map(three.bytes);
    CHECK(g_title.used == 0 && pd::breaches() == 0);
  }

  // 2) When cls = 34 fails on RoomBuddy (fragmented 8-page arena with four
  //    disjoint 1-page free blocks and 4 * kPage budget headroom), a 3 * kPage
  //    slow-path refusal followed by a 4 * kPage fast-path refusal must sum
  //    3 * kPage + 4 * kPage = 7 * kPage in kRefusedRoomBytes (not stale 3 + 3).
  {
    Arena frag(8, 8 * kPage);
    REQUIRE(frag.base != 0);
    Map p[8] = {
        Map(1, 0, {kPage}), Map(1, 0, {kPage}), Map(1, 0, {kPage}), Map(1, 0, {kPage}),
        Map(1, 0, {kPage}), Map(1, 0, {kPage}), Map(1, 0, {kPage}), Map(1, 0, {kPage}),
    };
    for (int i = 0; i < 8; ++i) CHECK(pg::alloc_map(p[i].bytes));
    for (int i = 0; i < 8; i += 2) pg::free_map(p[i].bytes);
    (void)pd::take_counts();

    Map three(1, 0, {3 * kPage});
    Map four(1, 0, {4 * kPage});
    const int locks0 = g_title.locks;
    CHECK(!pg::alloc_map(three.bytes));
    CHECK(g_title.locks == locks0 + 1);
    CHECK(!pg::alloc_map(four.bytes));
    CHECK(g_title.locks == locks0 + 1);

    const auto c = pd::take_counts();
    CHECK(c[pd::kRefusedRoom] == 2);
    CHECK(c[pd::kRefusedRoomBytes] == 3 * kPage + 4 * kPage);
    CHECK(c[pd::kRefusedMaps] == 2);

    for (const int odd : {1, 3, 5, 7}) pg::free_map(p[odd].bytes);
    CHECK(g_title.used == 0 && pd::breaches() == 0);
  }
}

TEST(gpu_pager_park_non_parking_render_thread_never_sleeps) {
  // (c) may_park() == false (render/recording/mixer thread) still fast-fails
  // lock-free in O(1) without ever sleeping in WaitOnAddress.
  ScopedParkEnv env(" 1 ");
  Arena a(4, 4 * kPage);
  REQUIRE(a.base != 0);
  pg::PagerHooks hooks = pg::pager_hooks();
  hooks.may_park = []() noexcept { return false; };
  pg::set_pager_hooks(hooks);

  Map full(1, 0, {4 * kPage});
  CHECK(pg::alloc_map(full.bytes));
  const int locks_saturated = g_title.locks;
  Map ask(1, 0, {kPage});

  const auto t0 = std::chrono::steady_clock::now();
  for (u32 i = 0; i < 20'000; ++i) {
    CHECK(!pg::alloc_map(ask.bytes));
  }
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

  const pd::ParkStats stats = pd::park_stats();
  CHECK(stats.fast_refusals == 20'000);
  CHECK(stats.park_waits == 0 && stats.park_wakes == 0);
  CHECK(pd::park_waiters() == 0);
  CHECK(g_title.locks == locks_saturated);
  // 20,000 2 ms sleeps would take 40,000 ms; non-parking fast-fail finishes in < 200 ms.
  CHECK(elapsed_ms < 200);

  pg::free_map(full.bytes);
  CHECK(pd::breaches() == 0);
}

TEST(gpu_pager_park_wake_during_wait_rechecks_predicate_and_allocates) {
  // When a caller parks in WaitOnAddress on the fast-fail path and free_map
  // releases the needed space before WaitOnAddress returns (either via
  // WakeByAddressAll or right before timeout), that same alloc_map call must
  // recheck the admission predicate, retry the allocation path, and succeed.
  ScopedParkEnv env("1");

  // 1) Budget saturation: caller parks waiting on g_free_epoch, free_map frees
  //    the chunk while the caller is parked, and the parked alloc_map succeeds.
  {
    MtArena a(2, kPage);
    REQUIRE(a.base != 0);
    pd::set_park_timeout_ms_for_tests(1000);

    Map held(0, 1, {kPage});
    REQUIRE(pg::alloc_map(held.bytes));
    CHECK(pd::free_bytes_mirror() == 0);

    Map req(0, 1, {kPage});
    std::atomic<bool> ok{false};
    std::thread waiter([&] { ok.store(pg::alloc_map(req.bytes), std::memory_order_release); });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (pd::park_waiters() == 0 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    REQUIRE(pd::park_waiters() == 1);

    pg::free_map(held.bytes);
    waiter.join();

    const pd::ParkStats st = pd::park_stats();
    CHECK(ok.load(std::memory_order_acquire));
    CHECK(req.at(0) == a.base);
    CHECK(st.park_waits == 1 && st.park_wakes == 1);
    CHECK(st.fast_refusals == 0);
    CHECK(pd::park_waiters() == 0);

    pg::free_map(req.bytes);
    CHECK(g_mt_title.used == 0 && pd::breaches() == 0);
  }

  // 2) Per-size-class buddy fragmentation: first 2-page ask stamps fail_epoch;
  //    second 2-page ask parks on the fast-fail path; freeing the coalescing
  //    neighbor page while parked lets that second ask wake and succeed.
  {
    MtArena frag(4, 4 * kPage);
    REQUIRE(frag.base != 0);
    Map p0(0, 1, {kPage});
    Map p1(0, 1, {kPage});
    Map p2(0, 1, {kPage});
    Map p3(0, 1, {kPage});
    REQUIRE(pg::alloc_map(p0.bytes) && pg::alloc_map(p1.bytes) && pg::alloc_map(p2.bytes) && pg::alloc_map(p3.bytes));
    pg::free_map(p0.bytes);
    pg::free_map(p2.bytes);

    // Stamp fail_epoch for 2-page order-1 blocks without sleeping 1000 ms.
    pd::set_park_timeout_ms_for_tests(1);
    Map prime(0, 1, {2 * kPage});
    CHECK(!pg::alloc_map(prime.bytes));
    REQUIRE(pd::fail_epoch(pd::chunk_size_class(2 * kPage, true)) == pd::free_epoch());

    pd::set_park_timeout_ms_for_tests(1000);
    Map two(0, 1, {2 * kPage});
    std::atomic<bool> ok{false};
    std::thread waiter([&] { ok.store(pg::alloc_map(two.bytes), std::memory_order_release); });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (pd::park_waiters() == 0 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    REQUIRE(pd::park_waiters() == 1);

    // Freeing p1 coalesces [0, 1] into a 2-page block and wakes the waiter.
    pg::free_map(p1.bytes);
    waiter.join();

    CHECK(ok.load(std::memory_order_acquire));
    CHECK(two.at(0) == frag.base);
    pg::free_map(two.bytes);
    pg::free_map(p3.bytes);
    CHECK(g_mt_title.used == 0 && pd::breaches() == 0);
  }

  // 3) Freeing an insufficient smaller chunk wakes the parked caller, rechecks
  //    the predicate, sees it still fails, and refuses without taking locks.
  {
    MtArena small_free(4, 2 * kPage);
    REQUIRE(small_free.base != 0);
    pd::set_park_timeout_ms_for_tests(1000);

    Map m1(0, 1, {kPage});
    Map m2(0, 1, {kPage});
    REQUIRE(pg::alloc_map(m1.bytes) && pg::alloc_map(m2.bytes));
    const u64 locks_before = g_mt_title.lock_acquisitions.load(std::memory_order_relaxed);

    Map ask_two(0, 1, {2 * kPage});
    std::atomic<bool> ok{true};
    std::thread waiter([&] { ok.store(pg::alloc_map(ask_two.bytes), std::memory_order_release); });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (pd::park_waiters() == 0 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    REQUIRE(pd::park_waiters() == 1);

    // Only 1 page is freed; ask_two needs 2 pages.
    pg::free_map(m1.bytes);
    waiter.join();

    const pd::ParkStats st = pd::park_stats();
    CHECK(!ok.load(std::memory_order_acquire));
    CHECK(st.park_waits == 1 && st.park_wakes == 1 && st.fast_refusals == 1);
    // free_map(m1) took the title lock once; the fast-failing waiter took zero.
    CHECK(g_mt_title.lock_acquisitions.load(std::memory_order_relaxed) == locks_before + 1);

    pg::free_map(m2.bytes);
    CHECK(g_mt_title.used == 0 && pd::breaches() == 0);
  }
}

TEST(gpu_pager_park_concurrent_50k_cycles_zero_lost_wakeups) {
  // (d) 50,000+ concurrent producer/consumer cycles on a capacity-1 saturated
  // pool proving 0 lost wakeups under WaitOnAddress / WakeByAddressAll.
  ScopedParkEnv env("1");

  // Phase 1: 50,000 concurrent slot-capacity-1 cycles across 2 streaming
  // producer threads and 1 consumer thread (1 page arena, 1 slot pinned so the
  // remaining 15 slots toggle g_free_bytes between 64 KiB and 0 on every cycle).
  {
    MtArena a(1, 2 * kPage);
    REQUIRE(a.base != 0);
    Map pin(1, 0, {4096});
    REQUIRE(pg::alloc_map(pin.bytes));

    constexpr u32 kCycles = 50'000;
    std::atomic<u32> claimed{0};
    std::atomic<u32> freed{0};
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<Map> ready;

    const auto started = std::chrono::steady_clock::now();
    std::thread consumer([&] {
      while (freed.load(std::memory_order_acquire) < kCycles) {
        Map item(0, 0, {});
        {
          std::unique_lock lk(q_mu);
          q_cv.wait(lk, [&] { return !ready.empty() || freed.load(std::memory_order_relaxed) >= kCycles; });
          if (ready.empty()) continue;
          item = ready.front();
          ready.pop_front();
        }
        pg::free_map(item.bytes);
        freed.fetch_add(1, std::memory_order_release);
      }
    });

    auto producer_fn = [&] {
      for (;;) {
        const u32 id = claimed.fetch_add(1, std::memory_order_acq_rel);
        if (id >= kCycles) break;
        Map req(1, 0, {15 * 4096});
        while (!pg::alloc_map(req.bytes)) {
          // alloc_map already parked up to 2 ms on WaitOnAddress(&g_free_epoch).
        }
        {
          const std::lock_guard lk(q_mu);
          ready.push_back(req);
        }
        q_cv.notify_one();
      }
    };

    std::thread p1(producer_fn);
    std::thread p2(producer_fn);
    p1.join();
    p2.join();
    q_cv.notify_all();
    consumer.join();

    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count();
    const pd::ParkStats stats = pd::park_stats();
    CHECK(freed.load() == kCycles);
    CHECK(stats.park_waits > 0 && stats.park_wakes > 0);
    CHECK(pd::park_waiters() == 0);
    CHECK(pd::breaches() == 0);
    // 50,000 lost wakeups at 2 ms each would stall for 100,000 ms; prompt
    // WakeByAddressAll handoffs finish well under 15,000 ms.
    CHECK(elapsed_ms < 15'000);

    pg::free_map(pin.bytes);
    CHECK(g_mt_title.used == 0 && pd::committed_bytes() == 0);
  }

  // Phase 2: 2,000 whole-block (VirtualAlloc commit/decommit + budget exhaustion)
  // concurrent producer/consumer cycles (total = 52,000 cycles).
  {
    MtArena a(1, kPage);
    REQUIRE(a.base != 0);
    constexpr u32 kBlockCycles = 2'000;
    std::atomic<u32> claimed{0};
    std::atomic<u32> freed{0};
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<Map> ready;

    std::thread consumer([&] {
      while (freed.load(std::memory_order_acquire) < kBlockCycles) {
        Map item(0, 0, {});
        {
          std::unique_lock lk(q_mu);
          q_cv.wait(lk, [&] { return !ready.empty() || freed.load(std::memory_order_relaxed) >= kBlockCycles; });
          if (ready.empty()) continue;
          item = ready.front();
          ready.pop_front();
        }
        pg::free_map(item.bytes);
        freed.fetch_add(1, std::memory_order_release);
      }
    });

    auto producer_fn = [&] {
      for (;;) {
        const u32 id = claimed.fetch_add(1, std::memory_order_acq_rel);
        if (id >= kBlockCycles) break;
        Map req(0, 1, {kPage});
        while (!pg::alloc_map(req.bytes)) {
        }
        {
          const std::lock_guard lk(q_mu);
          ready.push_back(req);
        }
        q_cv.notify_one();
      }
    };

    std::thread p1(producer_fn);
    std::thread p2(producer_fn);
    p1.join();
    p2.join();
    q_cv.notify_all();
    consumer.join();

    CHECK(freed.load() == kBlockCycles);
    CHECK(pd::park_waiters() == 0 && pd::breaches() == 0);
    CHECK(g_mt_title.used == 0 && pd::committed_bytes() == 0);
  }
}

TEST(gpu_pager_park_abba_4thread_saturated_refusal_benchmark) {
  // (e) 7x ABBA 4-thread saturated-pool refusal benchmark (3 refusing streaming
  // threads requesting 128 KiB + 1 frame-retirement thread freeing/reallocating
  // 64 KiB maps every ~400 us while 15/16 pages remain pinned).
  using Steady = std::chrono::steady_clock;

  struct LegResult {
    f64 secs = 0.0;
    u64 refusals = 0;
    u64 fast_refusals = 0;
    u64 lock_acqs = 0;
    std::vector<u64> free_ns;
    u64 breaches = 0;
    u32 waiters_left = 0;
  };

  const auto run_leg = [](bool park_on) -> LegResult {
    ScopedParkEnv env(park_on ? "1" : "0");
    MtArena a(32, 16 * kPage);
    if (a.base == 0) return {};

    std::array<Map, 15> pinned = {
        Map(0, 1, {kPage}), Map(0, 1, {kPage}), Map(0, 1, {kPage}), Map(0, 1, {kPage}), Map(0, 1, {kPage}),
        Map(0, 1, {kPage}), Map(0, 1, {kPage}), Map(0, 1, {kPage}), Map(0, 1, {kPage}), Map(0, 1, {kPage}),
        Map(0, 1, {kPage}), Map(0, 1, {kPage}), Map(0, 1, {kPage}), Map(0, 1, {kPage}), Map(0, 1, {kPage}),
    };
    for (Map& m : pinned) {
      if (!pg::alloc_map(m.bytes)) return {};
    }
    Map churn(0, 1, {kPage});
    if (!pg::alloc_map(churn.bytes)) return {};

    constexpr u32 kStreamers = 3;
    constexpr u32 kRetirements = 60;
    constexpr auto kCadence = std::chrono::microseconds(400);

    std::atomic<u32> ready{0};
    std::atomic<bool> go{false};
    std::atomic<bool> stop{false};
    std::array<u64, kStreamers> thread_refusals{};
    std::vector<u64> free_samples;
    free_samples.reserve(kRetirements);

    std::array<std::thread, kStreamers> streamers;
    for (u32 s = 0; s < kStreamers; ++s) {
      streamers[s] = std::thread([&, s] {
        ready.fetch_add(1, std::memory_order_acq_rel);
        while (!go.load(std::memory_order_acquire)) _mm_pause();
        u64 refused_local = 0;
        Map ask(0, 1, {2 * kPage});
        while (!stop.load(std::memory_order_acquire)) {
          if (!pg::alloc_map(ask.bytes)) {
            ++refused_local;
          } else {
            pg::free_map(ask.bytes);
          }
        }
        thread_refusals[s] = refused_local;
      });
    }

    while (ready.load(std::memory_order_acquire) < kStreamers) _mm_pause();
    const pd::ParkStats stats_before = pd::park_stats();
    const u64 locks_before = g_mt_title.lock_acquisitions.load(std::memory_order_relaxed);
    const auto t_start = Steady::now();
    go.store(true, std::memory_order_release);

    for (u32 r = 0; r < kRetirements; ++r) {
      const auto due = t_start + (r + 1) * kCadence;
      while (Steady::now() < due) _mm_pause();
      const auto f0 = Steady::now();
      pg::free_map(churn.bytes);
      const auto f1 = Steady::now();
      free_samples.push_back(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(f1 - f0).count()));
      while (!pg::alloc_map(churn.bytes)) _mm_pause();
    }

    const auto t_end = Steady::now();
    const u64 locks_after = g_mt_title.lock_acquisitions.load(std::memory_order_relaxed);
    stop.store(true, std::memory_order_release);
    // Wake any parked streamer promptly so leg teardown does not wait out 2 ms.
    pg::line(1.0);
    for (std::thread& th : streamers) th.join();

    const pd::ParkStats stats_after = pd::park_stats();
    u64 sum_refusals = 0;
    for (const u64 n : thread_refusals) sum_refusals += n;

    LegResult out;
    out.secs = std::chrono::duration<f64>(t_end - t_start).count();
    out.refusals = sum_refusals;
    out.fast_refusals = stats_after.fast_refusals - stats_before.fast_refusals;
    out.lock_acqs = locks_after - locks_before;
    out.free_ns = std::move(free_samples);
    out.breaches = pd::breaches();
    out.waiters_left = pd::park_waiters();

    pg::free_map(churn.bytes);
    for (Map& m : pinned) pg::free_map(m.bytes);
    return out;
  };

  // Warmup pair (excluded from confirmatory N = 7 ABBA statistics).
  (void)run_leg(false);
  (void)run_leg(true);

  constexpr usize kBlocks = 7;
  std::vector<f64> a_ref_rates, b_ref_rates, ref_ratios;
  std::vector<f64> a_lock_rates, b_lock_rates, lock_ratios;
  std::vector<f64> a_p50s, b_p50s, a_p99s, b_p99s;
  u64 total_b_refusals = 0, total_b_fast = 0;

  for (usize block = 0; block < kBlocks; ++block) {
    const LegResult a1 = run_leg(false);
    const LegResult b1 = run_leg(true);
    const LegResult b2 = run_leg(true);
    const LegResult a2 = run_leg(false);

    REQUIRE(a1.secs > 0.0 && a2.secs > 0.0 && b1.secs > 0.0 && b2.secs > 0.0);
    CHECK(a1.breaches == 0 && a2.breaches == 0 && b1.breaches == 0 && b2.breaches == 0);
    CHECK(b1.waiters_left == 0 && b2.waiters_left == 0);

    const f64 a_ref = static_cast<f64>(a1.refusals + a2.refusals) / (a1.secs + a2.secs);
    const f64 b_ref = static_cast<f64>(b1.refusals + b2.refusals) / (b1.secs + b2.secs);
    const f64 a_lck = static_cast<f64>(a1.lock_acqs + a2.lock_acqs) / (a1.secs + a2.secs);
    const f64 b_lck = static_cast<f64>(b1.lock_acqs + b2.lock_acqs) / (b1.secs + b2.secs);

    std::vector<u64> a_free = a1.free_ns;
    a_free.insert(a_free.end(), a2.free_ns.begin(), a2.free_ns.end());
    std::sort(a_free.begin(), a_free.end());

    std::vector<u64> b_free = b1.free_ns;
    b_free.insert(b_free.end(), b2.free_ns.begin(), b2.free_ns.end());
    std::sort(b_free.begin(), b_free.end());

    a_ref_rates.push_back(a_ref);
    b_ref_rates.push_back(b_ref);
    ref_ratios.push_back(b_ref > 0.0 ? a_ref / b_ref : 0.0);
    a_lock_rates.push_back(a_lck);
    b_lock_rates.push_back(b_lck);
    lock_ratios.push_back(b_lck > 0.0 ? a_lck / b_lck : 0.0);
    a_p50s.push_back(static_cast<f64>(quantile_sorted(a_free, 0.50)));
    b_p50s.push_back(static_cast<f64>(quantile_sorted(b_free, 0.50)));
    a_p99s.push_back(static_cast<f64>(quantile_sorted(a_free, 0.99)));
    b_p99s.push_back(static_cast<f64>(quantile_sorted(b_free, 0.99)));

    total_b_refusals += b1.refusals + b2.refusals;
    total_b_fast += b1.fast_refusals + b2.fast_refusals;
  }

  const SummaryStats s_a_ref = summarize_f64(a_ref_rates);
  const SummaryStats s_b_ref = summarize_f64(b_ref_rates);
  const SummaryStats s_ratio = summarize_f64(ref_ratios);
  const SummaryStats s_a_lck = summarize_f64(a_lock_rates);
  const SummaryStats s_b_lck = summarize_f64(b_lock_rates);
  const SummaryStats s_lratio = summarize_f64(lock_ratios);
  const SummaryStats s_a_p50 = summarize_f64(a_p50s);
  const SummaryStats s_b_p50 = summarize_f64(b_p50s);
  const SummaryStats s_a_p99 = summarize_f64(a_p99s);
  const SummaryStats s_b_p99 = summarize_f64(b_p99s);

  std::printf(
      "  [abba-pager 7x] refusals/s: A(=0) med=%.0f (IQR=%.0f) vs B(=1) med=%.0f (IQR=%.0f) [%.1fx collapse]\n"
      "  [abba-pager 7x] locks/s:    A(=0) med=%.0f (IQR=%.0f) vs B(=1) med=%.0f (IQR=%.0f) [%.1fx collapse]\n"
      "  [abba-pager 7x] free_map:   A(=0) p50=%.0f ns (IQR=%.0f) p99=%.0f ns (IQR=%.0f) | "
      "B(=1) p50=%.0f ns (IQR=%.0f) p99=%.0f ns (IQR=%.0f) | B fast_share=%.2f%%\n",
      s_a_ref.median, s_a_ref.iqr, s_b_ref.median, s_b_ref.iqr, s_ratio.median, s_a_lck.median, s_a_lck.iqr,
      s_b_lck.median, s_b_lck.iqr, s_lratio.median, s_a_p50.median, s_a_p50.iqr, s_a_p99.median, s_a_p99.iqr,
      s_b_p50.median, s_b_p50.iqr, s_b_p99.median, s_b_p99.iqr,
      total_b_refusals > 0 ? (100.0 * static_cast<f64>(total_b_fast) / static_cast<f64>(total_b_refusals)) : 0.0);

  CHECK(s_ratio.median >= 10.0);
  CHECK(s_lratio.median >= 10.0);
  CHECK(total_b_refusals > 0 && total_b_fast * 100 >= total_b_refusals * 95);
}

static_assert(pd::is_non_parking_thread_name("title-main"));
static_assert(pd::is_non_parking_thread_name("Title-Main"));
static_assert(pd::is_non_parking_thread_name("render"));
static_assert(pd::is_non_parking_thread_name("RenderThread"));
static_assert(pd::is_non_parking_thread_name("larp apu"));
static_assert(pd::is_non_parking_thread_name("gameinput: poll"));
static_assert(pd::is_non_parking_thread_name("xasync: worker"));
static_assert(pd::is_non_parking_thread_name("dstorage-worker"));
static_assert(!pd::is_non_parking_thread_name(""));
static_assert(!pd::is_non_parking_thread_name("StreamingWorker0"));

TEST(gpu_pager_fastfail_switch_skips_locks_without_parking) {
  _putenv_s("LARP_NEO_PAGER_PARK", "0");
  _putenv_s("LARP_NEO_PAGER_FASTFAIL", " 1 ");
  pd::reset();

  Arena a(4, 4 * kPage);
  REQUIRE(a.base != 0);
  CHECK(pd::fastfail_enabled());
  CHECK(!pd::park_enabled());

  Map full(1, 0, {4 * kPage});
  REQUIRE(pg::alloc_map(full.bytes));
  const int locks_saturated = g_title.locks;

  Map ask(1, 0, {kPage});
  const auto t0 = std::chrono::steady_clock::now();
  for (u32 i = 0; i < 20'000; ++i) {
    CHECK(!pg::alloc_map(ask.bytes));
  }
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

  const pd::ParkStats stats = pd::park_stats();
  CHECK(stats.fast_refusals == 20'000);
  CHECK(stats.park_waits == 0 && stats.park_wakes == 0);
  CHECK(g_title.locks == locks_saturated);
  CHECK(elapsed_ms < 200);

  pg::free_map(full.bytes);
  CHECK(pd::breaches() == 0);
  _putenv_s("LARP_NEO_PAGER_FASTFAIL", "");
  _putenv_s("LARP_NEO_PAGER_PARK", "");
  pd::reset();
}

TEST(gpu_pager_park_runtime_thread_filter_and_stagnant_burst_cap) {
  // 1) runtime_caller_may_park() rejects title-main, render, host threads, and
  //    threads marked via mark_non_parking_thread(), while allowing unnamed
  //    background streaming worker threads.
  {
    std::atomic<bool> main_ok{true};
    std::thread t_main([&] {
      (void)::SetThreadDescription(::GetCurrentThread(), L"title-main");
      main_ok.store(pg::runtime_caller_may_park(), std::memory_order_release);
    });
    t_main.join();
    CHECK(!main_ok.load(std::memory_order_acquire));

    std::atomic<bool> unnamed_before{false};
    std::atomic<bool> unnamed_after_mark{true};
    std::thread t_worker([&] {
      unnamed_before.store(pg::runtime_caller_may_park(), std::memory_order_release);
      pg::mark_non_parking_thread();
      unnamed_after_mark.store(pg::runtime_caller_may_park(), std::memory_order_release);
    });
    t_worker.join();
    CHECK(unnamed_before.load(std::memory_order_acquire));
    CHECK(!unnamed_after_mark.load(std::memory_order_acquire));
  }

  // 2) Saturated burst of 1,722 consecutive refused requests with zero free_map
  //    progress must cap stagnant WaitOnAddress timeouts to <= 2 per 16 ms window
  //    (finishing in tens of ms instead of 3,444 ms), then re-arm once free_map
  //    advances g_free_epoch.
  ScopedParkEnv env("1");
  Arena a(4, 4 * kPage);
  REQUIRE(a.base != 0);

  Map pin1(1, 0, {2 * kPage});
  Map pin2(1, 0, {2 * kPage});
  REQUIRE(pg::alloc_map(pin1.bytes) && pg::alloc_map(pin2.bytes));
  const int locks_saturated = g_title.locks;

  Map ask(1, 0, {kPage});
  constexpr u32 kBurst = 1722;
  const auto t0 = std::chrono::steady_clock::now();
  for (u32 i = 0; i < kBurst; ++i) {
    CHECK(!pg::alloc_map(ask.bytes));
  }
  const auto burst_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

  const pd::ParkStats st_burst = pd::park_stats();
  CHECK(st_burst.fast_refusals == kBurst);
  CHECK(st_burst.park_waits >= pd::kMaxStagnantTimeoutsPerWindow);
  CHECK(st_burst.park_waits <= pd::kMaxStagnantTimeoutsPerWindow * 2);
  CHECK(st_burst.stagnant_skips >= kBurst - st_burst.park_waits);
  CHECK(g_title.locks == locks_saturated);
  // Without the stagnant-epoch cap, 1,722 * 2 ms sleeps would freeze for ~3,444 ms.
  CHECK(burst_ms < 250);

  // Releasing one chunk advances g_free_epoch and immediately re-arms parking
  // for a larger 3-page request that still exceeds remaining headroom.
  pg::free_map(pin2.bytes);
  Map ask_large(1, 0, {3 * kPage});
  CHECK(!pg::alloc_map(ask_large.bytes));
  const pd::ParkStats st_after = pd::park_stats();
  CHECK(st_after.park_waits == st_burst.park_waits + 1);

  pg::free_map(pin1.bytes);
  CHECK(pd::breaches() == 0);
}
