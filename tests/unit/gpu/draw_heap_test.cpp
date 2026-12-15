// draw.rs's pass over the view heap's buffer views (gpu/draw_heap.h,
// gpu-draw-7b): view_shifts' cache and its buffer kept at its first use, a
// sampler heap passed over; heap_buffers' pass once per list and once per
// frame, every slot at a heap's first pass and the named ones after, the
// copies refreshed in the order of their numbers over the span their views
// cover, an unwatched copy at most once a frame. Through the templates with
// a stand-in of what they ask. The refdiff mode gpu-draw-heap runs them
// against the Rust's lines.
#include <algorithm>
#include <array>
#include <random>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw_heap.h"
#include "larp/gpu/shadow_copy.h"

using namespace larp;
namespace dr = larp::gpu::draw;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct Host {
  int n = 0;
};
struct St {
  std::array<usize, 2> heaps{};
  std::array<std::tuple<u64, std::array<usize, 2>, u64>, 2> heap_tables{};
};

struct Fake {
  u64 id = 1;
  std::set<usize> used;
  std::vector<usize> kept;
  bool sampler_one = false;
  u64 frame_now = 1;
  std::vector<u32> written;
  u32 count = 4;
  std::array<sh::ShadowRef, 2> copies{sh::Shadow::make(std::make_shared<u64>(1), nullptr, 0, 0x1000, 0x1000),
                                      sh::Shadow::make(std::make_shared<u64>(2), nullptr, 0, 0x2000, 0x1000)};
  std::vector<std::tuple<int, u64, u64>> refreshed;
  Host host_heap{7};
  int passes_logged = 0;

  u64 list_id() const { return id; }
  bool first_use(usize key) { return used.insert(key).second; }
  void keep(usize buffer) { kept.push_back(buffer); }
  static bool fast() { return true; }
  u64 frame() const { return frame_now; }
  static usize heap(usize h) { return h; }
  bool samplers(usize h) const { return sampler_one && h == 1; }
  const Host* host(usize) const { return &host_heap; }
  static std::optional<u64> shifts_gpu(const Host&) { return 0xa000; }
  static std::optional<usize> shifts_buffer(const Host&) { return 0x50; }
  static std::optional<u64> strides_gpu(const Host&) { return 0xb000; }
  static std::optional<usize> strides_buffer(const Host&) { return 0x60; }
  static usize host_key(const Host& h) { return reinterpret_cast<usize>(&h); }
  static u64 seq() { return 0; }
  static u64 ended_count() { return 0; }
  static std::optional<std::vector<std::pair<u64, u64>>> changes_in(u64, u64) {
    return std::vector<std::pair<u64, u64>>{};
  }
  static std::optional<std::vector<u32>> ended_in(u64, u64) { return std::vector<u32>{}; }
  std::vector<u32> buffer_changes(const Host&) { return std::exchange(written, {}); }
  std::vector<u32> buffer_slots(const Host&) const {
    std::vector<u32> out;
    for (u32 i = 0; i < count; ++i) out.push_back(i);
    return out;
  }
  static std::optional<u64> handle(usize, u32 index) { return 0x100 + u64{index}; }
  static std::optional<u32> mirror(const Host&, u32 index, u64) { return index; }
  static std::optional<std::string> device_removed() { return std::nullopt; }
  static std::optional<u32> view(u64 h) { return static_cast<u32>(h); }
  static std::string view_debug(u32 v) { return std::to_string(v); }
  static void removed(const std::string&, u32, const std::string&) {}
  static void log_removal_context() {}
  // Slot i reads copy i % 2 at [start + 16 i, + 16).
  std::optional<dr::HeapWatched> buffer_copy_watched(u32 i) const {
    dr::HeapWatched w;
    const u64 start = (i % 2 == 0 ? 0x1000 : 0x2000) + 16 * u64{i};
    w.watch = {start, start + 16};
    w.copy = std::tuple<dr::ShadowRef, u64, u64>{copies[i % 2], start, 16};
    return w;
  }
  static std::optional<u32> entry_at(u64) { return std::nullopt; }
  bool unwatched(const dr::ShadowRef& s) const { return s == copies[1]; }
  int number(const dr::ShadowRef& s) const { return s == copies[0] ? 1 : 2; }
  u64 copy_id(const dr::ShadowRef& s) const { return static_cast<u64>(number(s)); }
  void refresh(const dr::ShadowRef& s, u64 from, u64 len) { refreshed.emplace_back(number(s), from, len); }
  void debug_log(usize, u32, usize, u64, u64) { ++passes_logged; }
};

}  // namespace

TEST(draw_heap_view_shifts) {
  Fake f;
  St st;
  st.heaps = {1, 2};
  CK(dr::view_shifts_by(f, st) == 0xa000u);
  CK(f.kept.size() == 1u && f.kept[0] == 0x50u);
  CK(std::get<0>(st.heap_tables[1]) == 1u && std::get<2>(st.heap_tables[1]) == 0xa000u);
  // The cache: nothing asked again, nothing kept again.
  CK(dr::view_shifts_by(f, st) == 0xa000u);
  CK(f.kept.size() == 1u);
  // Another list: the table asked again; the buffer is kept once per list
  // (this stand-in's lists share their first uses, so not again).
  f.id = 2;
  CK(dr::view_shifts_by(f, st) == 0xa000u);
  CK(std::get<0>(st.heap_tables[1]) == 2u && f.kept.size() == 1u);
  // A sampler heap first: the other one is the view heap; none bound: none.
  f.sampler_one = true;
  st.heaps = {1, 0};
  CK(!dr::view_shifts_by(f, st).has_value());
}

TEST(draw_heap_heap_buffers) {
  Fake f;
  St st;
  st.heaps = {1, 0};
  dr::HeapPass pass;
  {
    const std::lock_guard lock(dr::heap_picks_lock());
    dr::heap_picks().erase(Fake::host_key(f.host_heap));
  }
  // The heap's first pass: every slot; copy 1 (slots 0, 2) over 0x1000..0x1030,
  // copy 2 (slots 1, 3) over 0x2010..0x2040, in the order of their numbers.
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(f.kept.size() == 1u && f.kept[0] == 0x60u);
  CK(f.refreshed.size() == 2u);
  CK(f.refreshed[0] == std::tuple<int, u64, u64>{1, 0x1000, 0x30});
  CK(f.refreshed[1] == std::tuple<int, u64, u64>{2, 0x2010, 0x30});
  CK(pass.logged.load() == 4u && f.passes_logged == 1);
  // Another list in the same frame: its strides kept, no pass.
  f.id = 2;
  f.used.clear();
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(f.kept.size() == 2u && f.refreshed.size() == 2u);
  // The next frame, a third list: slot 3 was written and is looked at;
  // both copies refreshed again (copy 2's whole refresh was last frame's).
  f.id = 3;
  f.used.clear();
  f.frame_now = 2;
  f.written = {3};
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(f.refreshed.size() == 4u);
  // The same frame for a fourth list after the FRAME mark is set back (as a
  // pass would see the frame again): copy 2 is unwatched, not refreshed twice
  // in one frame; copy 1 is.
  f.id = 4;
  f.used.clear();
  pass.frame.store(1);
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(f.refreshed.size() == 5u && std::get<0>(f.refreshed[4]) == 1);
  {
    const std::lock_guard lock(dr::heap_picks_lock());
    const dr::Picks& p = dr::heap_picks().at(Fake::host_key(f.host_heap));
    CK(p.passes == 3u && p.views == 4u && p.slots.size() == 4u && p.spans.size() == 2u);
    dr::heap_picks().erase(Fake::host_key(f.host_heap));
  }
}

TEST(draw_heap_changed_slots_match_full_scan) {
  using Range = std::pair<u64, u64>;
  dr::Picks picks;
  std::map<u32, Range> expected;
  constexpr u64 page = dr::Picks::kPage;
  const auto put = [&](u32 slot, Range range) {
    (void)picks.take(slot);
    picks.put(slot, dr::Picked{{}, range, {}});
    expected[slot] = range;
  };
  const auto verify = [&](std::vector<Range> changes) {
    dr::joined(changes);
    std::vector<u32> want{9999}, got{9999};
    for (const auto& [slot, watch] : expected)
      if (dr::meets(changes, watch)) want.push_back(slot);
    picks.changed_slots(changes, got);
    std::ranges::sort(want);
    std::ranges::sort(got);
    CK(want == got);
  };
  put(1, {page - 1, 6 * page});
  put(2, {page, page + 1});
  put(3, {page, page + 1});
  put(4, {~u64{0} - 1, ~u64{0}});
  put(5, {0, 1});
  verify({});
  verify({{0, page}, {6 * page, 7 * page}});
  verify({{5 * page, 5 * page + 1}});
  verify({{~u64{0} - 1, ~u64{0}}});
  put(2, {page - 1, 6 * page});
  verify({{page, page + 1}});
  std::mt19937_64 rng(8675309);
  const auto interval = [&]() -> Range {
    const u64 start = rng() % (96 * page);
    return {start, start + rng() % (3 * page)};
  };
  for (u32 i = 0; i < 4096; ++i) {
    const u32 slot = static_cast<u32>(rng() % 512);
    if (i % 5 == 0) {
      (void)picks.take(slot);
      expected.erase(slot);
    } else {
      put(slot, i % 3 == 0 ? Range{12, 25} : interval());
    }
    if (i % 8 == 0) verify({interval(), interval(), {17, 18}, interval()});
  }
  verify({{0, ~u64{0}}});
  for (const auto& item : expected) (void)picks.take(item.first);
  CK(picks.pages.empty() && picks.by_watch.empty() && picks.slots.empty());
}

TEST(draw_heap_cached_spans_invalidates_only_on_boundary_change) {
  struct FastFake : Fake {
    bool enable_fast = true;
    std::map<u32, std::tuple<int, u64, u64>> slot_views;
    bool fast_heap_pass() const { return enable_fast; }
    std::optional<dr::HeapWatched> buffer_copy_watched(u32 i) const {
      const auto it = slot_views.find(i);
      if (it == slot_views.end()) return std::nullopt;
      const auto [which, from, len] = it->second;
      dr::HeapWatched w;
      w.watch = {from, from + len};
      w.copy = std::tuple<dr::ShadowRef, u64, u64>{copies[static_cast<usize>(which)], from, len};
      return w;
    }
    std::vector<u32> buffer_slots(const Host&) const {
      std::vector<u32> out;
      for (const auto& [slot, _] : slot_views) out.push_back(slot);
      return out;
    }
  };
  FastFake f;
  f.slot_views = {{0, {0, 0x1000, 0x20}}, {1, {0, 0x1020, 0x20}}, {2, {0, 0x1040, 0x20}}, {3, {1, 0x2000, 0x10}}};
  St st;
  st.heaps = {1, 0};
  dr::HeapPass pass;
  const usize key = Fake::host_key(f.host_heap);
  {
    const std::lock_guard lock(dr::heap_picks_lock());
    dr::heap_picks().erase(key);
  }
  const auto cached_ptr = [&]() -> const void* {
    const std::lock_guard lock(dr::heap_picks_lock());
    return dr::heap_picks().at(key).cached_spans.get();
  };
  const auto is_dirty = [&]() -> bool {
    const std::lock_guard lock(dr::heap_picks_lock());
    return dr::heap_picks().at(key).spans_dirty;
  };
  // Pass 1: initial build caches sorted spans and clears spans_dirty.
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  const void* const ptr1 = cached_ptr();
  CK(ptr1 != nullptr && !is_dirty());
  CK(f.refreshed.size() == 2u);
  CK(f.refreshed[0] == std::tuple<int, u64, u64>{1, 0x1000, 0x60});
  CK(f.refreshed[1] == std::tuple<int, u64, u64>{2, 0x2000, 0x10});

  // Pass 2: interior slot 1 moves inside [0x1000, 0x1060); bounds stay unchanged
  // so cached_spans is reused without rebuild.
  f.id = 2;
  f.used.clear();
  f.frame_now = 2;
  f.slot_views[1] = {0, 0x1010, 0x20};
  f.written = {1};
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(cached_ptr() == ptr1 && !is_dirty());

  // Pass 3: adding duplicate boundary slot 4 on [0x1000, 0x1060) and later
  // removing slot 0 leaves [min, max] unchanged and keeps the cached snapshot.
  f.id = 3;
  f.used.clear();
  f.frame_now = 3;
  f.slot_views[4] = {0, 0x1000, 0x60};
  f.written = {4};
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(cached_ptr() == ptr1 && !is_dirty());

  f.id = 4;
  f.used.clear();
  f.frame_now = 4;
  f.slot_views.erase(0);
  f.written = {0};
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(cached_ptr() == ptr1 && !is_dirty());

  // Pass 5: expanding upper bound on slot 2 invalidates and rebuilds cache.
  f.id = 5;
  f.used.clear();
  f.frame_now = 5;
  f.slot_views[2] = {0, 0x1040, 0x80};
  f.written = {2};
  f.refreshed.clear();
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  const void* const ptr2 = cached_ptr();
  CK(ptr2 != nullptr && ptr2 != ptr1 && !is_dirty());
  CK(f.refreshed.size() == 2u && f.refreshed[0] == std::tuple<int, u64, u64>{1, 0x1000, 0xc0});

  // Pass 6: removing copy 2's only slot invalidates and drops it from spans.
  f.id = 6;
  f.used.clear();
  f.frame_now = 6;
  f.slot_views.erase(3);
  f.written = {3};
  f.refreshed.clear();
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(cached_ptr() != ptr2 && !is_dirty());
  CK(f.refreshed.size() == 1u && std::get<0>(f.refreshed[0]) == 1);

  {
    const std::lock_guard lock(dr::heap_picks_lock());
    dr::heap_picks().erase(key);
  }
}

TEST(draw_heap_fast_pass_batches_only_held_and_skips_whole) {
  struct BatchFake : Fake {
    bool enable_fast = true;
    std::array<sh::ShadowRef, 4> mix{
        sh::Shadow::make(std::make_shared<u64>(1), nullptr, 0, 0x1000, 0x1000),  // 0: CPU watched
        sh::Shadow::make(std::make_shared<u64>(2), nullptr, 0, 0x2000, 0x1000),  // 1: CPU unwatched
        sh::Shadow::make(std::make_shared<u64>(3), nullptr, 0, 0x3000, 0x1000),  // 2: only_held + unwatched
        sh::Shadow::make(std::make_shared<u64>(4), nullptr, 0, 0x4000, 0x1000),  // 3: only_held
    };
    std::vector<std::vector<u64>> batches;
    BatchFake() {
      count = 4;
      mix[2]->owned_memory = true;
      mix[3]->owned_memory = true;
    }
    bool fast_heap_pass() const { return enable_fast; }
    std::optional<dr::HeapWatched> buffer_copy_watched(u32 i) const {
      dr::HeapWatched w;
      const u64 start = 0x1000 * u64{i + 1};
      w.watch = {start, start + 0x20};
      w.copy = std::tuple<dr::ShadowRef, u64, u64>{mix[i], start, 0x20};
      return w;
    }
    bool unwatched(const dr::ShadowRef& s) const { return s == mix[1] || s == mix[2]; }
    bool only_held(const dr::ShadowRef& s) const { return s->only_held(); }
    u64 copy_id(const dr::ShadowRef& s) const {
      for (u64 i = 0; i < mix.size(); ++i)
        if (s == mix[i]) return i + 1;
      return 0;
    }
    void hold_only_held(std::span<const dr::ShadowRef* const> list) {
      std::vector<u64> ids;
      ids.reserve(list.size());
      for (const dr::ShadowRef* entry : list) ids.push_back(copy_id(*entry));
      batches.push_back(std::move(ids));
    }
    void refresh(const dr::ShadowRef& s, u64 from, u64 len) {
      refreshed.emplace_back(static_cast<int>(copy_id(s)), from, len);
    }
  };
  BatchFake f;
  St st;
  st.heaps = {1, 0};
  dr::HeapPass pass;
  const usize key = Fake::host_key(f.host_heap);
  {
    const std::lock_guard lock(dr::heap_picks_lock());
    dr::heap_picks().erase(key);
  }
  // Fast pass: only_held copies 3 and 4 are batched in order and never touch
  // pass.whole; CPU copies 1 (watched) and 2 (unwatched) go through refresh.
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(f.batches.size() == 1u && f.batches[0] == (std::vector<u64>{3, 4}));
  CK(f.refreshed.size() == 2u);
  CK(f.refreshed[0] == std::tuple<int, u64, u64>{1, 0x1000, 0x20});
  CK(f.refreshed[1] == std::tuple<int, u64, u64>{2, 0x2000, 0x20});
  {
    const std::lock_guard lock(pass.whole_lock);
    CK(pass.whole.size() == 1u && pass.whole.contains(2u));
  }

  // Same frame with pass.frame reset: CPU unwatched copy 2 is still skipped by
  // pass.whole, CPU watched copy 1 refreshes, and only_held copies are still
  // batched for the new list.
  f.id = 2;
  f.used.clear();
  pass.frame.store(0);
  f.refreshed.clear();
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(f.batches.size() == 2u && f.batches[1] == (std::vector<u64>{3, 4}));
  CK(f.refreshed.size() == 1u && std::get<0>(f.refreshed[0]) == 1);

  // Disabled fast path: drops cached_spans, skips hold_only_held, and falls
  // back to refresh + pass.whole for every span.
  f.enable_fast = false;
  f.id = 3;
  f.used.clear();
  f.frame_now = 2;
  f.refreshed.clear();
  CK(dr::heap_buffers_by(f, st, pass) == 0xb000u);
  CK(f.batches.size() == 2u);
  CK(f.refreshed.size() == 4u);
  {
    const std::lock_guard lock(dr::heap_picks_lock());
    CK(dr::heap_picks().at(key).cached_spans == nullptr);
    dr::heap_picks().erase(key);
  }
}
