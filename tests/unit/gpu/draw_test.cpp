// draw.rs's tests of its state that needs no host (gpu/draw.h): the joined
// ranges, the root constants' spans and their cache, the fixed-function
// caches, the scratch length, the heap picks forgotten and the HUD's
// scissors. The refdiff mode gpu-draw-state runs the same functions against
// the Rust's lines.
#include <limits>
#include <optional>
#include <vector>

#include "check.h"
#include "larp/gpu/draw.h"

using namespace larp;
namespace dr = larp::gpu::draw;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

using Ranges = std::vector<std::pair<u64, u64>>;

bool span_is(dr::Span32 s, usize a, usize b) { return s.begin == a && s.end == b; }

dr::Viewport vp(f32 w, f32 h) { return dr::Viewport{0.0f, 0.0f, w, h, 0.0f, 1.0f}; }

}  // namespace

TEST(gpu_draw_joins_overlapping_adjacent_and_nested_ranges_in_place) {
  Ranges ranges;
  ranges.reserve(16);
  ranges = {{20, 30}, {10, 20}, {12, 15}, {35, 40}, {35, 38}, {50, 60}};
  ranges.reserve(16);
  const usize capacity = ranges.capacity();
  dr::joined(ranges);
  CK(ranges == Ranges{{10, 30}, {35, 40}, {50, 60}});
  CK(ranges.capacity() == capacity);
}

TEST(gpu_draw_joins_empty_ranges_without_allocating) {
  Ranges ranges;
  dr::joined(ranges);
  CK(ranges.empty());
  CK(ranges.capacity() == 0);
}

TEST(gpu_draw_root_changes_and_list_reset_invalidate_cached_words) {
  dr::State state;
  const std::vector<u32> a = {1, 2, 3, 4};
  const std::vector<u32> b = {1, 9, 3, 4};
  bool rebound = false;
  state.bind_root_if_changed(false, 1, [] {});
  state.bind_root_if_changed(true, 1, [] {});
  CK(span_is(state.sent.update_constants(false, 0, a), 0, 4));
  CK(span_is(state.sent.update_constants(false, 1, a), 0, 4));
  CK(span_is(state.sent.update_constants(true, 0, a), 0, 4));
  state.bind_root_if_changed(false, 1, [&] { rebound = true; });
  CK(!rebound);
  CK(span_is(state.sent.update_constants(false, 0, b), 1, 2));
  CK(state.sent.update_constants(false, 0, b).empty());

  // An isolated word write invalidates just its parameter.
  state.sent.forget(false, 0);
  CK(span_is(state.sent.update_constants(false, 0, b), 0, 4));
  CK(state.sent.update_constants(false, 1, a).empty());

  // A graphics signature change leaves the compute arguments intact.
  state.bind_root_if_changed(false, 2, [] {});
  CK(span_is(state.sent.update_constants(false, 0, a), 0, 4));
  CK(span_is(state.sent.update_constants(false, 1, a), 0, 4));
  CK(span_is(state.sent.update_constants(true, 0, b), 1, 2));
  state.host_compute_lost();
  state.bind_root_if_changed(true, 1, [] {});
  CK(span_is(state.sent.update_constants(true, 0, b), 0, 4));
  CK(state.sent.update_constants(false, 0, a).empty());

  // Reset and reuse the same list, signatures and values.
  state.reset(0);
  state.bind_root_if_changed(false, 2, [] {});
  state.bind_root_if_changed(true, 1, [] {});
  CK(span_is(state.sent.update_constants(false, 0, a), 0, 4));
  CK(span_is(state.sent.update_constants(true, 0, b), 0, 4));
}

TEST(gpu_draw_root_invalidation_and_constant_span) {
  const std::vector<u32> a = {1, 2, 3, 4, 5, 6};
  const std::vector<u32> b = {1, 7, 3, 8, 5, 6};
  const std::vector<u32> a3(a.begin(), a.begin() + 3);
  CK(span_is(dr::constant_span(nullptr, a), 0, 6));
  CK(span_is(dr::constant_span(&a3, a), 0, 6));
  CK(dr::constant_span(&a, a).empty());
  CK(span_is(dr::constant_span(&a, b), 1, 4));
}

TEST(gpu_draw_changing_constants_reconstruct_every_word) {
  u64 seed = 23;
  for (usize len = 1; len <= 64; ++len) {
    std::vector<u32> old(len, 0);
    for (usize i = 0; i < 500; ++i) {
      std::vector<u32> now = old;
      for (usize k = 0; k < i % 9; ++k) {
        seed = seed * 6364136223846793005ull + 1;
        now[static_cast<usize>(seed >> 32) % len] = static_cast<u32>(seed);
      }
      const dr::Span32 r = dr::constant_span(i % 13 != 0 ? &old : nullptr, now);
      if (i % 13 == 0) CK(span_is(r, 0, len));
      for (usize k = r.begin; k < r.end; ++k) old[k] = now[k];
      CK(old == now);
    }
  }
}

TEST(gpu_draw_f32_array_eq_is_bitwise_exact) {
  const std::array<f32, 4> a = {0.0f, 1.0f, -0.0f, 2.5f};
  CK(dr::f32_array_eq(a, a));
  const std::array<f32, 2> p = {0.0f, 1.0f};
  const std::array<f32, 2> n = {-0.0f, 1.0f};
  CK(!dr::f32_array_eq(p, n));
  const std::array<f32, 1> nan = {std::numeric_limits<f32>::quiet_NaN()};
  CK(dr::f32_array_eq(nan, nan));
}

TEST(gpu_draw_viewports_eq_checks_length_and_all_fields) {
  const dr::Viewport v = vp(3840.0f, 2160.0f);
  const std::vector<dr::Viewport> one = {v};
  const std::vector<dr::Viewport> two = {v, v};
  CK(dr::viewports_eq(one, one));
  CK(!dr::viewports_eq(one, two));
  dr::Viewport neg_zero = v;
  neg_zero.x = -0.0f;
  CK(!dr::viewports_eq(one, std::vector{neg_zero}));
  dr::Viewport diff_depth = v;
  diff_depth.max_depth = 0.5f;
  CK(!dr::viewports_eq(one, std::vector{diff_depth}));
}

TEST(gpu_draw_empty_viewport_and_scissor_updates_are_never_suppressed) {
  dr::State state;
  const std::vector<dr::Viewport> none;
  const std::vector<dr::Rect> no_rects;
  const std::vector<dr::Viewport> v = {vp(1920.0f, 1080.0f)};
  const std::vector<dr::Rect> rect = {{0, 0, 1920, 1080}};

  CK(state.cache_viewports(none));
  CK(state.cache_viewports(none));
  CK(state.cache_scissors(no_rects));
  CK(state.cache_scissors(no_rects));

  CK(state.cache_viewports(v));
  CK(!state.cache_viewports(v));
  CK(state.cache_scissors(rect));
  CK(!state.cache_scissors(rect));

  std::vector<dr::Viewport> neg = v;
  neg[0].x = -0.0f;
  CK(state.cache_viewports(neg));
  CK(!state.cache_viewports(neg));

  CK(state.cache_viewports(none));
  CK(state.cache_viewports(none));
  CK(state.cache_viewports(v));

  CK(state.cache_scissors(no_rects));
  CK(state.cache_scissors(no_rects));
  CK(state.cache_scissors(rect));
}

TEST(gpu_draw_pipeline_switch_and_clear_preserve_and_reset_cached_fixed_state) {
  dr::State state;
  const std::vector<dr::Viewport> v = {vp(2560.0f, 1440.0f)};
  const std::vector<dr::Rect> rect = {{0, 0, 2560, 1440}};
  const std::array<f32, 4> blend = {1.0f, 0.5f, 0.25f, 1.0f};

  CK(state.cache_topology(4));
  CK(state.cache_viewports(v));
  CK(state.cache_scissors(rect));
  CK(state.cache_blend_factor(&blend));
  CK(state.cache_stencil_ref(0x7F));
  CK(state.cache_depth_bounds(0.1f, 0.9f));

  // A pipeline switch keeps the fixed-function cache.
  state.set_pipeline(0xDEAD'BEEF);
  CK(!state.cache_topology(4));
  CK(!state.cache_viewports(v));
  CK(!state.cache_scissors(rect));
  CK(!state.cache_blend_factor(&blend));
  CK(!state.cache_stencil_ref(0x7F));
  CK(!state.cache_depth_bounds(0.1f, 0.9f));

  // A clear (list reset) invalidates every entry.
  state.clear();
  CK(state.cache_topology(4));
  CK(state.cache_viewports(v));
  CK(state.cache_scissors(rect));
  CK(state.cache_blend_factor(&blend));
  CK(state.cache_stencil_ref(0x7F));
  CK(state.cache_depth_bounds(0.1f, 0.9f));
}

TEST(gpu_draw_rects_scratch_len_keeps_valid_products) {
  const std::pair<u64, u64> cases[] = {
      {0, 16}, {1, 16}, {1, ~u64{0} / 6}, {1'431'655'765, 16}, {u64{0xFFFF'FFFF} / 3, 2}, {1'000'000, 1024}};
  for (const auto& [rects, stride] : cases) {
    CK(dr::rects_scratch_len(rects, 3, stride) == std::optional<u64>(rects * 3 * stride));
    CK(dr::rects_scratch_len(rects, 6, stride) == std::optional<u64>(rects * 6 * stride));
  }
}

TEST(gpu_draw_rects_scratch_len_refuses_overflow) {
  volatile u64 big = 0xFFFF'FFFF;
  const u64 rects = big / 3;
  const u64 stride = big;
  // The unchecked product wraps to this wrong small value.
  CK(rects * 6 * stride == 18446744056529682434ull);
  CK(!dr::rects_scratch_len(rects, 6, stride).has_value());
  CK(dr::rects_scratch_len(rects, 3, stride) == std::optional<u64>(rects * 3 * stride));
}

TEST(gpu_draw_rects_scratch_len_refuses_u32_narrowing) {
  const u64 rects = 699'050;
  const u64 stride = 2'048;
  const auto vertex = dr::rects_scratch_len(rects, 3, stride);
  const auto scratch = dr::rects_scratch_len(rects, 6, stride);
  CK(vertex.has_value() && scratch.has_value());
  CK(*vertex <= 0xFFFF'FFFFull);
  CK(*vertex == 4'294'963'200ull);
  CK(*scratch > 0xFFFF'FFFFull);
  CK(*scratch == 8'589'926'400ull);
  CK(static_cast<u64>(static_cast<u32>(*scratch)) != *scratch);
}

TEST(gpu_draw_forgetting_a_heap_drops_only_that_heaps_picks) {
  const usize gone = ~usize{0} - 1;
  const usize kept = ~usize{0} - 2;
  {
    const std::lock_guard lock(dr::heap_picks_lock());
    dr::heap_picks().try_emplace(gone);
    dr::heap_picks().try_emplace(kept);
  }
  dr::forget_heap_at(gone);
  {
    const std::lock_guard lock(dr::heap_picks_lock());
    CK(!dr::heap_picks().contains(gone));
    CK(dr::heap_picks().contains(kept));
  }
  dr::forget_heap_at(kept);
}

TEST(gpu_draw_hud_scissors_reuse_capacity_and_clear_previous) {
  const std::vector<dr::Rect> source = {{10, 20, 30, 40}};
  const dr::Viewport v = vp(1920.0f, 1080.0f);
  std::vector<dr::Rect> output;
  dr::map_hud_scissors_into(output, source, v);
  const usize capacity = output.capacity();
  CK(output.size() == 1);
  CK(output[0].left == 5 && output[0].top == 10 && output[0].right == 15 && output[0].bottom == 20);
  dr::map_hud_scissors_into(output, source, v);
  CK(output.capacity() == capacity);
  dr::map_hud_scissors_into(output, {}, v);
  CK(output.empty());
  CK(output.capacity() == capacity);
}

TEST(gpu_draw_hud_empty_scissors_stay_empty_at_fractional_edges) {
  const std::vector<dr::Rect> source = {{101, 100, 101, 200}, {100, 101, 200, 101}, {101, 101, 102, 102}};
  std::vector<dr::Rect> output;
  dr::map_hud_scissors_into(output, source, {960, 1080, 1920, 1080, 0, 1});
  REQUIRE(output.size() == 3);
  CK(output[0].left == 1010 && output[0].right == 1010);
  CK(output[1].top == 1130 && output[1].bottom == 1130);
  CK(output[2].left == 1010 && output[2].right == 1011 && output[2].top == 1130 && output[2].bottom == 1131);
}

TEST(gpu_draw_bits_and_seen_empty_by_kind) {
  dr::Bits bits;
  bits.set(3);
  bits.set(130);
  CK(bits.test(3) && bits.test(130) && !bits.test(4) && !bits.test(1000));
  bits.clear();
  CK(!bits.test(3) && !bits.test(130));
  CK(bits.words.size() == 3);

  dr::Built built;
  built.words.resize(4096);
  built.entries.resize(16);
  built.made = true;
  built.reuse();
  CK(!built.made && built.words.capacity() == 0 && built.entries.empty() && built.entries.capacity() >= 16);
  CK(dr::lasts_of(u32{2} << dr::kLastsShift) == dr::Lasts::List);
  CK(dr::own_of(u32{3} << dr::kOwnShift) == dr::Own::Place);
}
