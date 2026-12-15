// Staged views (descriptor/stage.rs): the index of ranges, the words a
// record carries, the log of changes, the entries of placed views, and with
// the host's d3d12.dll a staged view from its making to its slot given back.
#include <windows.h>
#include <d3d12.h>

#include <array>
#include <atomic>
#include <barrier>
#include <cstdio>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/neo.h"

using namespace larp;
namespace ds = larp::gpu::descriptor;
namespace dh = larp::gpu::descriptor::host;
namespace st = larp::gpu::descriptor::stage;

#define CK(...) CHECK((__VA_ARGS__))
#define RQ(...) REQUIRE((__VA_ARGS__))

namespace {

using Met = std::vector<std::pair<u32, u32>>;

Met meeting(const st::detail::Ranged<u32, u32>& r, u64 start, u64 end) {
  Met met;
  r.meeting(start, end, [&met](u32 id, const u32& with) { met.emplace_back(id, with); });
  return met;
}

ID3D12Device* g_device = nullptr;
u32 g_retired = 0;
u32 g_reaped = 0;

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

// Exercise both retirement paths on a real buffer. Stamp the old and new shifts
// separately. A slot stays populated until the last list that could see it
// has ended, even when lists finish out of order.
void check_retired_views(const dh::Shifts* shifts, const u32* card) {
  static ID3D12Resource* g_buffer = nullptr;
  const D3D12_HEAP_PROPERTIES props{D3D12_HEAP_TYPE_DEFAULT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN,
                                    1, 1};
  D3D12_RESOURCE_DESC rd{};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  rd.Width = 4096;
  rd.Height = rd.DepthOrArraySize = rd.MipLevels = 1;
  rd.SampleDesc.Count = 1;
  rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  RQ(SUCCEEDED(g_device->CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                 __uuidof(ID3D12Resource), reinterpret_cast<void**>(&g_buffer))));
  const dh::Kept owner = dh::Kept::adopt(g_buffer);
  dh::HostHooks host_hooks;
  host_hooks.device = [] { return g_device; };
  // Every title address is found in the one copy, at its start.
  static const int copy = 0;
  host_hooks.shadow_found = host_hooks.shadow_find = [](u64, u64) { return dh::Shadow(&copy, [](const void*) {}); };
  host_hooks.shadow_buffer = [](const void*) { return g_buffer; };
  host_hooks.shadow_host_shape = [](const void*, u64* width, u32* flags) { *width = 4096, *flags = 0; };
  dh::set_host_hooks(host_hooks);
  static std::atomic<u64> told{1};
  st::StageHooks hooks;
  hooks.host_retire_release = [](dh::Kept) { ++g_retired; };
  hooks.regions_told = [] { return ++told; };
  // Views of memory in here are per-frame sets' views, others kept ones.
  hooks.regions_graphics_heap = [] { return std::vector<std::pair<u64, u64>>{{0x5100'0000, 0x5200'0000}}; };
  st::set_stage_hooks(hooks);

  // The record of a structured view of a buffer the title placed at `address`, as a slot of the title's holds it.
  const auto record_at = [](u32 address, bool unordered = false, u32 first = 0) {
    ds::Placed placed;
    placed.resource[0] = 1;
    placed.resource[4] = 0x1000;
    placed.desc[1] = 1;
    placed.unordered = unordered;
    if (!unordered) placed.desc[2] = 0x1688;
    const usize start = unordered ? 2 : 4;
    placed.desc[start] = first;
    placed.desc[start + 2] = 4;
    placed.desc[start + 3] = 16;
    placed.desc[10] = address;
    alignas(32) std::array<u32, 8> slot{};
    ds::write_mip_view(reinterpret_cast<u64>(slot.data()), placed);
    return ds::staged_record(reinterpret_cast<u64>(slot.data())).value_or(ds::Record{});
  };
  for (const bool by_frame : {false, true}) {
    const u32 address = by_frame ? 0x5100'1000 : 0x5000'0000;
    const ds::Record record = record_at(address);
    st::Live earlier, later;
    earlier.begin();
    const st::Got first = st::take(record, earlier);
    RQ(first.taken && first.kind == st::Got::Kind::Staged);
    const u32 old = first.taken->index();
    dh::write_shift(shifts, old, 12);
    later.begin();
    if (by_frame) {
      const u64 frame = gpu::frame::current();
      u64 token = 0;
      for (int tries = 0; tries < 3 && gpu::frame::current() == frame; ++tries)
        (void)gpu::frame::wait(nullptr, gpu::frame::kOrigin, 100, nullptr, 0, &token);
      RQ(gpu::frame::current() != frame);
    } else {
      st::changed(address, address + 64);
    }
    const st::Got next = st::take(record, later);
    RQ(next.taken && next.kind == st::Got::Kind::Staged && next.taken->index() != old);
    const u32 fresh = next.taken->index();
    dh::write_shift(shifts, fresh, 4);
    const usize back = st::detail::slots_now().back;
    const u32 count = g_retired;
    later.end();
    CK(card[old] == 12 && card[fresh] == 4);
    CK(g_retired == count && st::detail::slots_now().back == back);
    earlier.end();
    CK(card[old] == 0 && card[fresh] == 4);
    CK(g_retired == count + 1 && st::detail::slots_now().back == back + 1);
    dh::write_shift(shifts, fresh, 0);
  }

  // Force the shared fallback by removing the carried entry and using an
  // address outside the per-frame heap. All readers must see one replacement.
  {
    constexpr u32 address = 0x5000'9000;
    const auto original = record_at(address);
    const ds::Record record{original.i, original.generation, {}};
    RQ(!st::detail::carried_entry(record));
    st::Live live;
    live.begin();
    const auto first = st::take(record, live);
    RQ(first.taken && first.kind == st::Got::Kind::Staged);
    const u32 old = first.taken->index();
    dh::write_shift(shifts, old, 8);
    std::array<std::thread, 4> readers;
    std::array<std::optional<u32>, 4> next{};
    std::atomic<bool> valid{true};
    std::barrier sync(5);
    for (usize i = 0; i < readers.size(); ++i) {
      readers[i] = std::thread([&, i] {
        for (int j = 0; j < 64; ++j) {
          const auto hit = st::find(record, live);
          if (!hit || hit->index() != old) valid.store(false);
        }
        sync.arrive_and_wait();
        sync.arrive_and_wait();
        const auto made = st::take(record, live);
        if (made.taken) next[i] = made.taken->index();
        for (int j = 0; j < 64; ++j) {
          const auto hit = st::find(record, live);
          if (!hit || hit->index() != next[i]) valid.store(false);
        }
      });
    }
    sync.arrive_and_wait();
    st::changed(address, address + 64);
    sync.arrive_and_wait();
    for (auto& reader : readers) reader.join();
    CK(valid.load());
    for (const auto& index : next) CK(index && *index != old && index == next[0]);
    CK(card[old] == 8);
    live.end();
    CK(card[old] == 0);
  }

  // A short-lived worker can take a whole block for one view. Its spare
  // slots must return even if a live list still protects that view.
  const auto outstanding = [] {
    const auto s = st::detail::slots_now();
    return s.taken - s.back;
  };
  st::detail::sweep_again();
  st::sweep();
  const auto baseline = outstanding();
  for (u32 i = 0; i < 4; ++i) {
    const ds::Record record = record_at(0x5100'8000 + i * 0x1000);
    st::Live live;
    live.begin();
    std::optional<u32> slot;
    std::thread worker([&] {
      const auto got = st::take(record, live);
      if (got.kind == st::Got::Kind::Staged && got.taken) slot = got.taken->index();
    });
    worker.join();
    RQ(slot.has_value());
    dh::write_shift(shifts, *slot, 12);
    const auto before = g_retired;
    st::detail::sweep_again();
    st::sweep();
    CK(outstanding() == baseline + 1 && card[*slot] == 12 && g_retired == before);
    live.end();
    CK(outstanding() == baseline && card[*slot] == 0 && g_retired == before + 1);
    st::detail::sweep_again();
    st::sweep();
    CK(outstanding() == baseline);
  }

  // Replace the address mapping after the descriptor has selected its copy.
  // The first bind still names that copy. A later bind must see the new one.
  static dh::Shadow current;
  static const void* bound = nullptr;
  static u64 replace_at = 0;
  auto changing = host_hooks;
  changing.shadow_found = changing.shadow_find = [](u64, u64) { return current; };
  changing.shadow_buffer = [](const void* shadow) {
    bound = shadow;
    return g_buffer;
  };
  changing.shadow_host_shape = [](const void*, u64* width, u32* flags) {
    *width = 4096;
    *flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (const u64 at = std::exchange(replace_at, 0)) {
      current = std::make_shared<int>(2);
      st::changed(at, at + 4096);
    }
  };
  dh::set_host_hooks(changing);
  for (const u32 address : {0x5000'3000u, 0x5100'3000u}) {
    for (const bool unordered : {false, true}) {
      const ds::Record record = record_at(address, unordered, 1);
      current = std::make_shared<int>(1);
      const std::weak_ptr<const void> original = current;
      replace_at = address;
      st::Live live;
      live.begin();
      const auto first = st::take(record, live);
      RQ(first.taken && first.taken->answer());
      const auto old = first.taken->answer();
      CK(replace_at == 0 && !original.expired() && old->resolved->copy == original.lock());
      CK(old->resolved->copy.get() == bound && old->resolved->at == address + 16 && old->resolved->len == 64);
      CK(!st::find(record, live));
      const auto next = st::take(record, live);
      RQ(next.taken && next.taken->answer());
      CK(next.taken->index() != first.taken->index());
      CK(next.taken->answer()->resolved->copy == current && current.get() == bound && current != old->resolved->copy);
      live.end();
    }
  }
  bound = nullptr;
  current.reset();
  dh::set_host_hooks(host_hooks);
}

}  // namespace

TEST(gpu_stage_ranges_are_found_by_what_they_meet) {
  using R = st::detail::Ranged<u32, u32>;
  // A range of a class is shorter than 2^class bytes.
  CK(R::class_of(0, 0) == 1 && R::class_of(0, 1) == 1 && R::class_of(0, 2) == 2 && R::class_of(8, 4) == 1);
  CK(R::class_of(0x1000, 0x1100) == 9 && R::class_of(0, ~u64{0}) == 64);
  CK(R::blocks(9, 0x1000, 0x1100) == std::pair<u64, u64>(8, 8) && R::blocks(64, 5, ~u64{0}) == std::pair<u64, u64>(0, 0));
  CK(R::blocks(4, 0x1e, 0x22) == std::pair<u64, u64>(1, 2));

  R r;
  CK(!r.insert(1, 10, 0x1000, 0x1100) && !r.insert(2, 20, 0x10f0, 0x1200) && !r.insert(3, 30, 0x9000, 0x9001));
  CK(r.size() == 3);
  CK(meeting(r, 0x10f8, 0x10f9) == Met{{1, 10}, {2, 20}});
  CK(meeting(r, 0x1100, 0x1101) == Met{{2, 20}});
  CK(meeting(r, 0x0, 0x1000).empty() && meeting(r, 0x1200, 0x9000).empty());
  CK(meeting(r, 0x0, 0x10000) == Met{{3, 30}, {1, 10}, {2, 20}});
  // A class none of whose blocks a small change touches is not searched.
  const auto apart = r.meeting(0x5000, 0x5001, [](u32, const u32&) {});
  CK(apart.first == 0 && apart.second == 0);
  // Put again elsewhere: what was kept with it comes back, and it is found there alone.
  CK(r.insert(1, 11, 0x4000, 0x4008) == std::optional<u32>(10));
  CK(meeting(r, 0x10f8, 0x10f9) == Met{{2, 20}} && meeting(r, 0x4007, 0x4008) == Met{{1, 11}});
  CK(r.remove(2) == std::optional<u32>(20) && !r.remove(2) && meeting(r, 0x1000, 0x1200).empty());
  CK(r.remove(1) == std::optional<u32>(11) && r.remove(3) == std::optional<u32>(30) && r.size() == 0);
  CK(meeting(r, 0, ~u64{0}).empty());
}

TEST(gpu_stage_carried_words_are_checked_with_the_record) {
  const ds::Record bare{0x1234, ds::kPlaced << ds::kKindShift | 7, {}};
  ds::Record r = bare;
  r.carried = st::detail::entry_words(bare, 77, 3);
  CK(r.carried[0] == 77 && r.carried[1] == 3 && r.carried[2] == 0 && r.carried[3] == st::detail::kEntry);
  CK((r.carried[4] & 1) == 1);
  CK(st::detail::carried_entry(r) == std::optional<std::pair<u32, u32>>({77, 3}) && !st::carried_bytes(r));
  // Another record's words, or a word changed: no entry.
  ds::Record other = r;
  other.i ^= 1;
  CK(!st::detail::carried_entry(other));
  other = r;
  other.carried[1] = 4;
  CK(!st::detail::carried_entry(other));
  other = r;
  other.carried[4] = 0;
  CK(!st::detail::carried_entry(other));

  r.carried = st::detail::bytes_words(bare, 0x12'3456'7890ull, 4096);
  CK(st::carried_bytes(r) == std::optional<std::pair<u64, u32>>({0x12'3456'7890ull, 4096}) && !st::detail::carried_entry(r));
  other = r;
  other.carried[0] = 4097;
  CK(!st::carried_bytes(other));
  // No slot carried answers with no staged region or for a set that is gone.
  r.carried = st::detail::carried_words(bare, st::detail::Carried{0, 5, 99, 2});
  CK(!st::carried_bytes(r) && !st::detail::carried_entry(r));
  const ds::Record nothing{1, 2, {}};
  CK(!st::carried_bytes(nothing) && !st::detail::carried_entry(nothing));

  CK(st::detail::answers(u64{7} << 32 | 9, 7) && st::detail::answers(u64{0x8000'0007} << 32 | 9, 7));
  CK(!st::detail::answers(0, 0) && !st::detail::answers(u64{7} << 32 | 9, 8));
  const std::vector<std::pair<u64, u64>> runs = {{0x1000, 0x2000}, {0x8000, 0x9000}};
  CK(st::detail::within(runs, 0x1000, 0x2000) && st::detail::within(runs, 0x8800, 0x8801));
  CK(!st::detail::within(runs, 0x1800, 0x2001) && !st::detail::within(runs, 0x3000, 0x3001) && !st::detail::within({}, 0, 1));
}

TEST(gpu_stage_changes_are_logged_in_order) {
  const u64 before = st::seq();
  st::changed(0x9000, 0x9000);  // nothing
  st::changed(0x9100, 0x9000);
  CK(st::seq() == before);
  st::changed(0xA000, 0xA040);
  st::changed(0xB000, 0xB001);
  CK(st::seq() == before + 2);
  const auto both = st::changes_in(before, before + 2);
  RQ(both.has_value());
  CK(*both == std::vector<std::pair<u64, u64>>{{0xB000, 0xB001}, {0xA000, 0xA040}});
  const auto first = st::changes_in(before, before + 1);
  CK(first && *first == std::vector<std::pair<u64, u64>>{{0xA000, 0xA040}});
  CK(st::changes_in(before + 2, before + 2)->empty() && st::changes_in(before + 5, before + 1)->empty());
  CK(st::met_since(before, {0xA03f, 0xA041}) && !st::met_since(before, {0xA040, 0xB000}));
  CK(st::met_since(before, {0, ~u64{0}}) && !st::met_since(before + 1, {0xA000, 0xA040}));
  CK(st::met_since(before + 1, {0xB000, 0xB001}) && !st::met_since(before + 2, {0, ~u64{0}}));
  // Past the log's length the oldest are gone: asked for, they are all lost, and anything may have been met.
  for (u64 n = 0; n < st::kLog; ++n) st::changed(0xC000 + n, 0xC001 + n);
  CK(!st::changes_in(before, before + 2) && st::met_since(before, {0x10, 0x11}));
  CK(st::changes_in(st::seq() - st::kLog, st::seq())->size() == st::kLog);
  CK(!st::met_since(st::seq() - 1, {0x10, 0x11}) && st::met_since(st::seq() - 1, {0xC000 + st::kLog - 1, 0xC000 + st::kLog}));
}

TEST(gpu_stage_the_order_of_lists_gives_back_what_no_live_list_may_name) {
  st::detail::Order<u32> order;
  CK(order.ready().empty());
  // Ended with no list live: given back at once.
  order.ended.emplace_back(order.serial, 1);
  CK(order.ready() == std::vector<u32>{1});
  // A list made live, then two end: they wait for it, whatever is made live after.
  order.live.insert(++order.serial);  // 1
  order.ended.emplace_back(order.serial, 2);
  order.live.insert(++order.serial);  // 2
  order.ended.emplace_back(order.serial, 3);
  CK(order.ready().empty());
  // The first list ends: what ended before the second was made live goes.
  order.live.erase(1);
  CK(order.ready() == std::vector<u32>{2});
  order.live.erase(2);
  CK(order.ready() == std::vector<u32>{3} && order.ended.empty());

  st::Live live;
  CK(live.serial() == 0);
  const u64 serial = live.begin();
  CK(serial != 0 && live.begin() == serial && live.serial() == serial && st::detail::order_now().serial >= serial);
  const usize live_now = st::detail::order_now().live;
  live.end();
  live.end();
  CK(live.serial() == 0 && st::detail::order_now().live == live_now - 1);
  CK(live.begin() > serial);
}

TEST(gpu_stage_entries_of_placed_views_end_when_what_they_view_leaves) {
  using st::detail::named;
  const u64 place = 0x7'7000'0000ull;
  const u64 key_a = u64{ds::kPlaced << ds::kKindShift | 0x111} << 32 | 0xAAA1;
  const u64 key_b = u64{ds::kPlaced << ds::kKindShift | 0x111} << 32 | 0xAAA2;
  const u64 ended_before = st::detail::counted(st::detail::kNNamedEnded);
  const auto a = named(key_a, place);
  const auto b = named(key_b, place + 0x10);
  RQ(a.has_value() && b.has_value());
  CK(a->first != b->first && a->second >= 1 && named(key_a, place) == a);
  // A record of the entry carries it, and finds no view yet.
  const ds::Record bare{0xAAA1, ds::kPlaced << ds::kKindShift | 0x111, {}};
  ds::Record r = bare;
  r.carried = st::detail::entry_words(bare, a->first, a->second);
  CK(st::detail::carried_entry(r) == a && !st::quick(r));
  // What lay there leaves: the entry ends and is given out again at another generation.
  st::left(place, place + 1);
  CK(st::detail::counted(st::detail::kNNamedEnded) == ended_before + 1);
  const auto again = named(key_a, place);
  RQ(again.has_value());
  CK(again->first == a->first && again->second == a->second + 1);
  CK(named(key_b, place + 0x10) == b);
  st::left(place, place + 0x11);
  CK(st::detail::counted(st::detail::kNNamedEnded) == ended_before + 3);
  st::left(place, place + 0x11);  // nothing there now
  CK(st::detail::counted(st::detail::kNNamedEnded) == ended_before + 3);
}

// Entries given back by a range's leaving are given out again last-ended-first, at the next generation, and a
// record named again keeps its entry (the named/left nodes are reused, h37).
TEST(gpu_stage_named_entries_given_back_in_order) {
  using st::detail::named;
  const u64 base = 0x7'A5E0'0000ull;
  const auto key = [](u32 n) { return u64{ds::kPlaced << ds::kKindShift | 0x222} << 32 | (0xB000 + n); };
  const auto a = named(key(1), base + 0x1000);
  const auto b = named(key(2), base + 0x2000);
  const auto b2 = named(key(3), base + 0x2000);
  const auto c = named(key(4), base + 0x3000);
  RQ(a && b && b2 && c);
  CK(named(key(2), base + 0x2000) == b);
  st::left(base + 0x2000, base + 0x3001);  // b, b2, c end, in that order
  const auto d = named(key(5), base + 0x9000);
  RQ(d.has_value());
  CK(d->first == c->first && d->second == c->second + 1);
  CK(named(key(5), base + 0x9000) == d);  // a hit while spare nodes exist
  const auto e = named(key(6), base + 0x9000);
  RQ(e.has_value());
  CK(e->first == b2->first && e->second == b2->second + 1);
  const auto f = named(key(2), base + 0x2000);
  RQ(f.has_value());
  CK(f->first == b->first && f->second == b->second + 1);
  CK(named(key(1), base + 0x1000) == a);
  st::left(base, base + 0x10000);
}

TEST(gpu_stage_views_of_nothing_and_ways) {
  CK(st::of_nothing(ds::Shader{0, {}}) && st::of_nothing(ds::Unordered{0, 0, {}}));
  CK(!st::of_nothing(ds::Shader{0x1000, {}}) && !st::of_nothing(ds::Constant{0x1000, 256}) && !st::of_nothing(ds::Placed{}));
  // A placed texture view's changes are those of its address; an unordered one has none.
  ds::Placed texture;
  texture.resource[0] = 3;
  texture.desc[10] = 0x5000;
  texture.desc[11] = 0x2;
  CK(st::detail::range(texture) == std::optional<std::pair<u64, u64>>({0x2'0000'5000ull, 0x2'0000'5001ull}));
  texture.unordered = true;
  CK(!st::detail::range(texture));
  ds::Placed buffer;
  buffer.unordered = true;
  buffer.resource[0] = 1;
  buffer.resource[4] = 0x300;
  buffer.desc[10] = 0x8000;
  CK(st::detail::range(buffer) == std::optional<std::pair<u64, u64>>({0x8000, 0x8300}));
  buffer.resource[4] = 0;
  CK(st::detail::range(buffer) == std::optional<std::pair<u64, u64>>({0x8000, 0x8001}));
  CK(!st::detail::range(ds::Constant{0x1000, 256}) && !st::detail::range(ds::Sampler{}));
  // Any other view carries nothing.
  CK(st::carry(ds::Shader{0, {}}, 1, 2) == std::array<u32, 5>{} && st::carry(ds::Constant{0x1000, 256}, 1, 2) == std::array<u32, 5>{});
  // The ways are counted only where a report is printed.
  const auto before = st::ways::totals();
  for (u32 n = 0; n < 2 * st::ways::kTogether; ++n) st::ways::add(st::Way::Typed);
  CK(st::ways::totals() == before);
  st::StageHooks hooks;
  hooks.cardzones_times = [] { return true; };
  st::set_stage_hooks(hooks);
  for (u32 n = 0; n < 2 * st::ways::kTogether; ++n) st::ways::add(st::Way::Typed);
  CK(st::ways::totals()[1] == before[1] + 2 * st::ways::kTogether && st::ways::totals()[0] == before[0]);
  st::set_stage_hooks({});
}

TEST(gpu_stage_sweep_slices_cover_each_page_and_catch_up_after_gaps) {
  using st::detail::kPageEntries;
  using st::detail::sweep_window;
  constexpr usize slice = kPageEntries / st::kSweepFrames;
  CK(sweep_window(5, 5).count == 0 && sweep_window(7, 5).count == 0);
  CK(sweep_window(st::detail::kSweepAgain, 0).count == kPageEntries);
  std::array<u8, kPageEntries> visits{};
  for (u64 frame = 1; frame <= st::kSweepFrames; ++frame) {
    const auto window = sweep_window(frame - 1, frame);
    RQ(window.count == slice);
    for (usize i = 0; i < window.count; ++i) ++visits[window.index(i)];
  }
  for (const u8 count : visits) CK(count == 1);
  const auto wrap = sweep_window(st::kSweepFrames - 1, st::kSweepFrames + 1);
  CK(wrap.count == 2 * slice && wrap.index(0) == kPageEntries - slice);
  CK(wrap.index(slice - 1) == kPageEntries - 1 && wrap.index(slice) == 0);
  const auto full = sweep_window(3, 3 + 5 * st::kSweepFrames);
  CK(full.first == 0 && full.count == kPageEntries);
}

TEST(gpu_stage_a_staged_view_on_the_host) {
  if (!host_device()) {
    std::printf("  (no host D3D12 device: staged views not tested)\n");
    return;
  }
  ds::detail::reset();
  ds::set_host_side({});
  ds::set_descriptor_hooks({});
  dh::HostHooks host_hooks;
  host_hooks.device = [] { return g_device; };
  dh::set_host_hooks(host_hooks);
  st::StageHooks hooks;
  hooks.host_retire_release = [](dh::Kept) { ++g_retired; };
  hooks.host_reap_now = [](std::shared_ptr<void>) { ++g_reaped; };
  st::set_stage_hooks(hooks);

  // Before a region: a view is made at a single slot of the list's.
  std::array<u32, 10> desc{};
  desc[0] = 28;      // R8G8B8A8_UNORM
  desc[1] = 4;       // a 2D texture
  desc[2] = 0x1688;  // the default mapping
  desc[4] = 1;       // one mip
  const ds::View null_view = ds::Shader{0, desc};
  const ds::Words words = ds::detail::entry_kept(null_view, 0);
  const ds::Record r{words[0], words[1], {}};
  st::Live live;
  live.begin();
  const bool region_before = st::numbered(0).has_value() || st::detail::slots_now().slots != 0;
  if (!region_before) {
    const st::Got direct = st::take(r, live);
    CK(direct.kind == st::Got::Kind::Direct && direct.view == null_view && !st::quick(r) && !st::find(r, live));
  }

  D3D12_DESCRIPTOR_HEAP_DESC hd{};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  hd.NumDescriptors = 1024;
  ID3D12DescriptorHeap* heap = nullptr;
  RQ(SUCCEEDED(g_device->CreateDescriptorHeap(&hd, __uuidof(ID3D12DescriptorHeap), reinterpret_cast<void**>(&heap))));
  const u32 step = g_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  const u32 base = 256, slots = 768;
  static std::array<u32, base + slots> card{};
  const auto shifts = std::make_shared<dh::Shifts>(card.data(), dh::Kept{});
  st::use_region(heap, heap->GetCPUDescriptorHandleForHeapStart().ptr, step, base, slots, shifts);
  RQ(st::region_in(heap));
  CK(st::numbered(base) == std::optional<usize>(0) && st::numbered(base + slots - 1) == std::optional<usize>(slots - 1));
  CK(!st::numbered(base - 1) && !st::numbered(base + slots));
  // A second heap is told nothing.
  st::use_region(nullptr, 0, step, 0, 16, nullptr);
  CK(st::region_in(heap) && st::detail::slots_now().slots == slots);

  // The title's null view is staged as the host's, once.
  const u64 moved_before = st::moved();
  const st::Got made = st::take(r, live);
  RQ(made.kind == st::Got::Kind::Staged && made.taken.has_value());
  CK(made.taken->made && made.taken->found == st::Found::Table && made.taken->view() == null_view);
  CK(!made.taken->answer() && made.taken->texture() == nullptr);
  const u32 index = made.taken->index();
  CK(st::numbered(index).has_value());
  const auto quick = st::quick(r);
  RQ(quick.has_value());
  CK(quick->index == index && !quick->carried);
  const st::Got again = st::take(r, live);
  RQ(again.kind == st::Got::Kind::Staged);
  CK(!again.taken->made && again.taken->index() == index);
  const auto found = st::find(r, live);
  CK(found && found->index() == index && st::moved() == moved_before);
  // Another generation of the entry does not answer.
  const ds::Record older{r.i, r.generation + 1, {}};
  CK(!st::quick(older) && !st::find(older, live));

  // The title releases what it viewed: the entry answers no more, and a bind makes the view again in another slot.
  st::forgot(r.i, r.generation);
  CK(!st::quick(r) && !st::find(r, live) && st::moved() == moved_before + 1);
  st::forgot(r.i, r.generation);
  CK(st::moved() == moved_before + 1);
  const usize waiting_before = st::detail::order_now().waiting;
  const usize back_before = st::detail::slots_now().back;
  const st::Got remade = st::take(r, live);
  RQ(remade.kind == st::Got::Kind::Staged);
  CK(remade.taken->made && remade.taken->index() != index);
  // The old one waits for the list that may still name it, its slot kept.
  CK(st::detail::order_now().waiting == waiting_before + 1 && st::detail::slots_now().back == back_before);
  // A list made live after it ended does not hold it back.
  {
    st::Live later;
    later.begin();
    live.end();
    CK(st::detail::order_now().waiting == waiting_before && st::detail::slots_now().back == back_before + 1);
  }

  // A sampler and a constant buffer view are the list's own to make.
  st::Live second;
  second.begin();
  const ds::Words constant = ds::detail::entry_kept(ds::Sampler{}, 0);
  const st::Got other = st::take(ds::Record{constant[0], constant[1], {}}, second);
  CK(other.kind == st::Got::Kind::Other && other.view == ds::View(ds::Sampler{}));
  // A record that names no view.
  CK(st::take(ds::Record{0x00ff'fff0, 5, {}}, second).kind == st::Got::Kind::Gone);
  CK(st::take(ds::Record{0, ds::kConstant << ds::kKindShift, {}}, second).kind == st::Got::Kind::Gone);
  second.end();

  // One full batch and a tail. The order holds the old slots for every
  // list that could see them. The reaper then holds them until it drops
  // the batch. A newer list must not keep that batch in the order.
  static std::shared_ptr<void> pending;
  hooks.host_reap_now = [](std::shared_ptr<void> batch) { pending = std::move(batch); };
  st::set_stage_hooks(hooks);
  st::Live guarded;
  guarded.begin();
  constexpr u32 views = static_cast<u32>(st::kReapedFrom) + 1;
  for (u32 i = 0; i < views; ++i) {
    desc[2] = D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(i % 6, (i / 6) % 6, 2, 1);
    const auto entry = ds::detail::entry_kept(ds::Shader{0, desc}, 0);
    const ds::Record record{entry[0], entry[1], {}};
    RQ(st::take(record, guarded).kind == st::Got::Kind::Staged);
    st::forgot(record.i, record.generation);
  }
  const auto free_before = st::detail::slots_now().back;
  const auto queued_before = st::detail::order_now().waiting;
  st::detail::sweep_again();
  st::sweep();
  CK(!pending && st::detail::slots_now().back == free_before);
  CK(st::detail::order_now().waiting == queued_before + views);
  st::Live newer;
  newer.begin();
  guarded.end();
  CK(pending && st::detail::order_now().waiting == queued_before);
  CK(st::detail::slots_now().back == free_before);
  pending.reset();
  CK(st::detail::slots_now().back == free_before + views);
  newer.end();

  check_retired_views(shifts.get(), card.data());
  heap->Release();
  st::set_stage_hooks({});
  dh::set_host_hooks({});
  ds::detail::reset();
}

TEST(gpu_stage_fast_heap_pass_enlarges_change_log) {
  const auto saved = larp::gpu::neo::neo_calls();
  struct Restore {
    larp::gpu::neo::NeoCalls calls;
    ~Restore() {
      larp::gpu::neo::set_neo_calls(calls);
      larp::gpu::neo::detail::reset_fast_heap_pass();
      // Trim back to the default kLog cap for any later test.
      st::changed(0xD000, 0xD001);
    }
  } restore{saved};
  larp::gpu::neo::set_neo_calls(larp::gpu::neo::NeoCalls{
      [](std::string_view name) -> std::optional<std::string> {
        if (name == "LARP_NEO_FAST_HEAP_PASS") return std::string("1");
        return std::nullopt;
      },
      [](Level, std::string_view, std::string_view) {}});
  larp::gpu::neo::detail::reset_fast_heap_pass();
  const u64 before = st::seq();
  constexpr usize kCount = st::kLog + 256;
  for (usize i = 0; i < kCount; ++i) st::changed(0x100000 + u64{i} * 16, 0x100008 + u64{i} * 16);
  const auto kept = st::changes_in(before, st::seq());
  RQ(kept.has_value());
  CK(kept->size() == kCount);
}
