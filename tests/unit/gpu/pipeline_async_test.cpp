// Patch upstream-open/0208 (async pipelines) in pipeline_make_win.cpp: the Rust's own tests of pipeline/make.rs's
// world_load_tests, LARP_ASYNC_PIPELINES' words, and `ready`'s default path (detail::ready_with) with fake waits.
// The refdiff mode gpu-pipeline-async runs the same against the Rust's lines.
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_meter.h"
#include "larp/gpu/meter_wiring.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/pipeline_parts.h"

namespace make = larp::gpu::pipeline::make;
using larp::u64;
using larp::gpu::pipeline::Shader;
using larp::gpu::pipeline::Shaders;

namespace {

struct Fresh {
  Fresh() {
    make::detail::set_phases_done(false);
    make::detail::forget_world_frames();
  }
  ~Fresh() {
    make::detail::set_phases_done(false);
    make::detail::forget_world_frames();
  }
};

struct Calls {
  bool opt_in = false;
  int* waited = nullptr;
  bool profile = false;
  bool profile_wait() const { return profile; }
  u64 frame() const { return 7; }
  void note_quad(const std::string&) const {}
  void note_drawn(const std::string&) const {}
  void start(const std::shared_ptr<make::Pending>&) const {}
  std::optional<std::chrono::milliseconds> wait_budget() const { return std::nullopt; }
  bool quad_variant_waits() const { return false; }
  make::detail::MissPolicy miss_policy() const { return make::detail::native_miss_policy(opt_in); }
  bool waits_for_all() const { return true; }
  void wait_budgeted(const std::shared_ptr<make::Pending>&, u64, std::chrono::milliseconds) const {}
  void wait_for(const std::shared_ptr<make::Pending>&, u64) const { ++*waited; }
  void wait(const std::shared_ptr<make::Pending>&, u64) const {}
  void wait_lasting(const std::shared_ptr<make::Pending>&, u64) const {}
};

std::shared_ptr<make::Pending> graphics(const char* pixel) {
  return std::make_shared<make::Pending>(
      Shaders{std::make_shared<Shader>("vertex", "1111111111111111", std::vector<larp::u8>{}),
              std::make_shared<Shader>("pixel", pixel, std::vector<larp::u8>{})},
      nullptr);
}

void load_world() {
  make::detail::set_phases_done(true);
  make::note_gameplay_frames(120);
}

}  // namespace

TEST(gpu_pipeline_async_world_loaded_resets_across_menu_and_world_reload) {
  const Fresh fresh;
  // Even >=120 high-draw frames before the phases are built must not unlock async skips.
  make::note_gameplay_frames(150);
  CHECK(!make::world_loaded());
  make::detail::set_phases_done(true);
  CHECK(make::world_loaded());
  make::note_non_gameplay_window();
  make::note_non_gameplay_window();
  CHECK(make::world_loaded());
  make::note_non_gameplay_window();
  CHECK(!make::world_loaded());
  make::note_gameplay_frames(60);
  CHECK(!make::world_loaded());
  make::note_gameplay_frames(60);
  CHECK(make::world_loaded());
}

TEST(gpu_pipeline_async_native_wait_policy_includes_the_first_draw) {
  using make::detail::MissPolicy;
  using make::detail::should_skip_wait_in_play;
  CHECK(!should_skip_wait_in_play(false, false, false, MissPolicy::Worker));
  CHECK(!should_skip_wait_in_play(true, true, false, MissPolicy::Worker));
  CHECK(!should_skip_wait_in_play(false, true, false, MissPolicy::Wait));
  CHECK(!should_skip_wait_in_play(false, true, true, MissPolicy::Wait));
  CHECK(should_skip_wait_in_play(false, true, false, MissPolicy::Once));
  CHECK(!should_skip_wait_in_play(false, true, true, MissPolicy::Once));
  CHECK(should_skip_wait_in_play(false, true, false, MissPolicy::Worker));
  CHECK(should_skip_wait_in_play(false, true, true, MissPolicy::Worker));
}

TEST(gpu_pipeline_async_switch_words) {
  using make::detail::async_pipelines_asked;
  for (const char* v : {"1", " 1 ", "true", "TRUE", "Yes", "on", " On\t", "1\r\n"}) CHECK(async_pipelines_asked(v));
  CHECK(!async_pipelines_asked(std::nullopt));
  for (const char* v : {"", "0", "off", "no", "2", "yes!", "y"}) CHECK(!async_pipelines_asked(v));
}

TEST(gpu_pipeline_full_wait_needs_a_heartbeat_and_a_running_feeder) {
  const Fresh fresh;
  load_world();
  struct Probe : Calls {
    larp::usize heartbeat = 0;
    mutable int limited = 0;
    bool waits_for_all() const { return heartbeat != 0; }
    void wait(const std::shared_ptr<make::Pending>&, u64) const { ++limited; }
  } calls;
  int full = 0;
  calls.waited = &full;
  const auto p = graphics("3333333333333333");
  int starts = 0;
  const auto start = [&] { return ++starts > 1; };
  // No known address. Do not start a thread just to discover that.
  calls.heartbeat = make::detail::active_heartbeat(0, start);
  CHECK(starts == 0 && calls.heartbeat == 0);
  CHECK(make::detail::ready_with(p, calls) == nullptr);
  CHECK(calls.limited == 1 && full == 0);

  // Known address but failed start. Even profile warmup must use the
  // ordinary fallback without the feeder.
  calls.heartbeat = make::detail::active_heartbeat(8, start);
  CHECK(starts == 1 && calls.heartbeat == 0);
  calls.profile = true;
  CHECK(make::detail::ready_with(p, calls) == nullptr);
  CHECK(calls.limited == 2 && full == 0);

  // A successful start preserves full waits and eligible worker skips.
  calls.heartbeat = make::detail::active_heartbeat(8, start);
  CHECK(starts == 2 && calls.heartbeat == 8);
  CHECK(make::detail::ready_with(p, calls) == nullptr);
  CHECK(calls.limited == 2 && full == 1);
  calls.profile = false;
  calls.opt_in = true;
  CHECK(make::detail::ready_with(p, calls) == nullptr);
  CHECK(calls.limited == 2 && full == 1 && p->dropped_once.load());
}

TEST(gpu_profile_warmup_waits_on_first_graphics_miss_in_play) {
  const Fresh fresh;
  load_world();
  int waited = 0;
  const auto p = graphics("3333333333333333");
  const Calls calls{false, &waited, true};
  CHECK(make::detail::ready_with(p, calls) == nullptr);
  CHECK(waited == 1 && !p->dropped_once.load());
  const auto quad = make::Pending::quad_of(p);
  CHECK(make::detail::ready_with(quad, calls) == nullptr);
  CHECK(waited == 2 && !quad->dropped_once.load());
}

TEST(gpu_pipeline_async_ready_waits_unless_the_worker_policy_is_selected) {
  const Fresh fresh;
  int waited = 0;
  const auto p = graphics("2222222222222222");
  // Not loaded: waited for, as the release.
  CHECK(make::detail::ready_with(p, Calls{false, &waited}) == nullptr);
  CHECK(waited == 1 && !p->dropped_once.load());
  load_world();
  // Native wait mode preserves the first and each later draw.
  CHECK(make::detail::ready_with(p, Calls{false, &waited}) == nullptr);
  CHECK(waited == 2 && !p->dropped_once.load());
  CHECK(make::detail::ready_with(p, Calls{false, &waited}) == nullptr);
  CHECK(waited == 3 && !p->dropped_once.load());
  // Worker mode may skip repeated misses during gameplay.
  CHECK(make::detail::ready_with(p, Calls{true, &waited}) == nullptr);
  CHECK(make::detail::ready_with(p, Calls{true, &waited}) == nullptr);
  CHECK(waited == 3 && p->dropped_once.load());
  // A lasting one (the decoration bake) is always waited for.
  const auto bake = graphics("c0a7fe77b1862e10");
  CHECK(make::detail::ready_with(bake, Calls{true, &waited}) == nullptr);
  CHECK(waited == 4 && !bake->dropped_once.load());
}

// host::Side PipelineGameplayFrames / PipelineNonGameplayWindow: the real meter's side() feeds the counters, as
// host.rs's Meter calls pipeline::note_gameplay_frames / note_non_gameplay_window each second.
TEST(gpu_pipeline_async_meter_side_feeds_the_world_frames) {
  namespace ho = larp::gpu::host;
  const Fresh fresh;
  ho::set_meter_calls(ho::MeterCalls{});  // all real
  const auto side = ho::meter_calls().side;
  CHECK(side != nullptr);
  make::detail::set_phases_done(true);
  side(ho::Side::PipelineGameplayFrames, 119.0);
  CHECK(!make::world_loaded());
  side(ho::Side::PipelineGameplayFrames, 1.0);
  CHECK(make::world_loaded());
  for (int i = 0; i < 3; ++i) side(ho::Side::PipelineNonGameplayWindow, 0.0);
  CHECK(!make::world_loaded());
}

#ifdef _WIN32
TEST(gpu_pipeline_installed_meter_preserves_startup_and_menu_waits) {
  namespace ho = larp::gpu::host;
  const Fresh fresh;
  struct RestoreMeter {
    ho::MeterCalls saved = ho::meter_calls();
    ~RestoreMeter() { ho::set_meter_calls(saved); }
  } restore;
  ho::fill_meter_calls();
  const auto side = ho::meter_calls().side;
  REQUIRE(side != nullptr);
  int waited = 0;
  const auto p = graphics("2222222222222222");
  const Calls worker{true, &waited};
  make::detail::set_phases_done(true);
  side(ho::Side::PipelineGameplayFrames, 119.0);
  CHECK(make::detail::ready_with(p, worker) == nullptr);
  CHECK(waited == 1 && !p->dropped_once.load());
  side(ho::Side::PipelineGameplayFrames, 1.0);
  CHECK(make::world_loaded());
  CHECK(make::detail::ready_with(p, worker) == nullptr);
  CHECK(waited == 1 && p->dropped_once.load());
  for (int i = 0; i < 3; ++i) side(ho::Side::PipelineNonGameplayWindow, 0.0);
  CHECK(!make::world_loaded());
  CHECK(make::detail::ready_with(p, worker) == nullptr);
  CHECK(waited == 2);
}
#endif
