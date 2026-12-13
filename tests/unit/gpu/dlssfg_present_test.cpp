// dlssfg.rs part 3d2 on stand-ins: present off with nothing of ours left, plain, without inputs or without a camera
// of the dispatch is presented as it is (counted; the camera's line said once); with inputs, FSR's generation runs
// (configure, prepare, generate) and the generated picture and the title's wait at even steps; a failing generation
// is counted and said once, and the title's picture is shown from ours. The calls tables (dlssfg's and fsrfg's)
// saved and restored.
#include <d3d12.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <expected>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/ffx.h"
#include "larp/gpu/fsrfg.h"
#include "larp/gpu/resource.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;
namespace ffx = larp::gpu::ffx;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
std::vector<u64> g_ffx;  // the runtime's calls by kind
u32 g_ffx_answer = ffx::kOk;
u32 g_next = 100;
u64 g_clock = 0;
u32 g_hudless = 0;
u32 g_generated = 0;

template <class T = void>
T* ptr(usize i) {
  return reinterpret_cast<T*>(i);
}
std::string n(const void* p) { return std::to_string(reinterpret_cast<usize>(p)); }

// A title texture's host copy standing for one (only its `texture` is read): storage with the texture written where
// the class keeps it (its first member); never destroyed.
const gpu::resource::HostTexture& host_texture(usize id) {
  static auto* all = new std::map<usize, void*>();
  void*& at = (*all)[id];
  if (at == nullptr) {
    at = ::operator new(sizeof(gpu::resource::HostTexture), std::align_val_t{alignof(gpu::resource::HostTexture)});
    std::memset(at, 0, sizeof(gpu::resource::HostTexture));
    ID3D12Resource* const t = ptr<ID3D12Resource>(id);
    std::memcpy(at, &t, sizeof t);
  }
  return *static_cast<const gpu::resource::HostTexture*>(at);
}

u32 __cdecl ffx_create(ffx::Context* c, ffx::Header*, const void*) {
  *c = ptr<void>(0xF5C);
  return ffx::kOk;
}
u32 __cdecl ffx_destroy(ffx::Context*, const void*) { return ffx::kOk; }
u32 __cdecl ffx_configure(ffx::Context*, const ffx::Header* d) {
  g_ffx.push_back(d->kind);
  return ffx::kOk;
}
u32 __cdecl ffx_query(ffx::Context*, ffx::Header*) { return 1; }
u32 __cdecl ffx_dispatch(ffx::Context*, const ffx::Header* d) {
  g_ffx.push_back(d->kind);
  return d->kind == ffx::kDispatchFramegeneration ? g_ffx_answer : ffx::kOk;
}
const ffx::Api g_api{ffx_create, ffx_destroy, ffx_configure, ffx_query, ffx_dispatch};

struct Calls {
  fg::DlssfgCalls before = fg::dlssfg_calls();
  gpu::fsrfg::FsrfgCalls fsr_before = gpu::fsrfg::fsrfg_calls();
  Calls() {
    g_said.clear();
    g_ffx.clear();
    g_ffx_answer = ffx::kOk;
    g_next = 100;
    g_clock = 0;
    g_hudless = 0;
    g_generated = 0;
    fg::DlssfgCalls c;
    c.log = [](int level, const std::string& text) { g_said.push_back(std::to_string(level) + " " + text); };
    c.env = [](const char*) -> std::optional<std::string> { return std::nullopt; };
    c.create_texture = [](const D3D12_RESOURCE_DESC*, i32) -> std::optional<std::expected<ID3D12Resource*, std::string>> {
      return ptr<ID3D12Resource>(g_next++);
    };
    c.desc = [](ID3D12Resource*, D3D12_RESOURCE_DESC* out) { *out = D3D12_RESOURCE_DESC{}; };
    c.release = [](ID3D12Resource*) {};
    c.release_object = [](void* o) { g_said.push_back("obj " + n(o)); };
    c.create_fence = []() -> void* { return ptr(7); };
    c.fence_completed = [](void*) -> u64 { return 0; };
    c.create_allocator = []() -> std::expected<ID3D12CommandAllocator*, std::string> {
      return ptr<ID3D12CommandAllocator>(g_next++);
    };
    c.create_list = [](ID3D12CommandAllocator*) -> std::expected<ID3D12GraphicsCommandList*, std::string> {
      return ptr<ID3D12GraphicsCommandList>(g_next++);
    };
    c.close_list = [](ID3D12GraphicsCommandList*) -> std::expected<void, std::string> { return {}; };
    c.reset_allocator = [](ID3D12CommandAllocator*) -> std::expected<void, std::string> { return {}; };
    c.reset_list = [](ID3D12GraphicsCommandList*, ID3D12CommandAllocator*) -> std::expected<void, std::string> {
      return {};
    };
    c.run_own = [](ID3D12GraphicsCommandList*, void*, u64) -> fg::RunResult { return {fg::Submission::Tracked, {}}; };
    c.back_buffer = [](void*) -> std::expected<ID3D12Resource*, std::string> { return ptr<ID3D12Resource>(9); };
    c.present = [](void* sc, u32) -> i32 {
      g_said.push_back("present " + n(sc));
      return 0;
    };
    c.card_times = [] { return false; };
    c.zones_begin = [](gpu::cardzones::OwnerLanded&, ID3D12GraphicsCommandList*, const char*) {};
    c.zones_close = [](gpu::cardzones::OwnerLanded&, ID3D12GraphicsCommandList*) {};
    c.zones_not_sent = [](gpu::cardzones::OwnerLanded&) {};
    c.zones_landed = [](gpu::cardzones::OwnerLanded&) {};
    c.zones_mark = [](gpu::cardzones::OwnerLanded&, ID3D12GraphicsCommandList*, const char*) {};
    c.now = [] { return fg::Instant(fg::Nanos(static_cast<i64>(g_clock))); };
    c.sleep = [](std::chrono::nanoseconds d) { g_clock += static_cast<u64>(d.count()); };
    c.start_pacer = [] {};
    c.has_host = [] { return true; };
    c.hudless_presented = [](ID3D12Resource*) -> ID3D12Resource* {
      ++g_hudless;
      return nullptr;
    };
    c.frames_generated = [] { ++g_generated; };
    fg::set_dlssfg_calls(c);
    gpu::fsrfg::FsrfgCalls f;
    f.api = [](ffx::Library) -> const ffx::Api* { return &g_api; };
    f.backend = []() -> std::optional<ffx::BackendDx12> { return ffx::BackendDx12{}; };
    f.provider = [](ffx::Library, ffx::Context*) -> std::optional<std::string> { return std::nullopt; };
    f.resource = [](ID3D12Resource* t, u32 state) {
      ffx::Resource r;
      r.resource = t;
      r.state = state;
      return r;
    };
    f.log = [](int, const std::string&) {};
    gpu::fsrfg::set_fsrfg_calls(f);
    fg::detail::reset_for_tests();
    fg::detail::reset_presenting_for_tests();
  }
  ~Calls() {
    fg::detail::reset_presenting_for_tests();
    fg::detail::reset_for_tests();
    fg::detail::InputState& in = fg::detail::inputs_state();
    {
      std::lock_guard held(in.submitted_lock);
      in.submitted.reset();
    }
    fg::set_dlssfg_calls(before);
    gpu::fsrfg::set_fsrfg_calls(fsr_before);
  }
  Calls(const Calls&) = delete;
  Calls& operator=(const Calls&) = delete;
};

// FSR offered and asked for, one generated to each frame.
void fsr_wanted() {
  fg::detail::State& s = fg::detail::state();
  s.offered[fg::index(fg::Generator::Fsr)].set(3u);
  s.asked_generator.store(2);
  s.asked.store(1);
}

// Inputs whose camera is the dispatch's (or none), submitted.
void submit(bool camera) {
  auto copies = std::make_shared<fg::InputCopies>();
  copies->depth = ptr<ID3D12Resource>(60);
  copies->vectors = ptr<ID3D12Resource>(61);
  fg::Inputs i;
  i.copies = std::move(copies);
  i.render = {32, 32};
  i.vectors_size = {32, 32};
  i.planes = {0.1f, 1000.0f};
  i.fov = static_cast<f32>(60.0 * (std::numbers::pi / 180.0));
  if (camera) {
    fg::Camera c;
    c.matrix = {{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}};
    c.near_plane = 0.1f;
    c.far_plane = 1000.0f;
    c.fov_degrees = 60.0f;
    c.aspect = 1.0f;
    i.camera = c;
  }
  fg::detail::InputState& in = fg::detail::inputs_state();
  std::lock_guard held(in.submitted_lock);
  in.submitted = std::move(i);
}

bool present(bool plain = false) {
  return fg::present(ptr(5), host_texture(501), {}, {64, 64}, {64, 64}, 28, plain);
}

}  // namespace

TEST(dlssfg_present_ngx_tracks_the_dispatch_camera_and_restarts_after_camera_loss) {
  Calls calls;
  using gpu::dlss::Params;
  // Observe the parameters delivered to the fake NGX core, without supplying an Evaluation or a previous view.
  struct Snapshot {
    u32 reset = 2;
    u32 motion = 0;
    u32 depth_width = 0;
    u32 vectors_width = 0;
    f32 x = 0;
    fg::F4 to_previous{};
    fg::F4 to_current{};
  };
  static Snapshot pending, evaluated;
  static u32 evaluations;
  static std::array<usize, 17> table{};
  static Params params{table.data()};
  static gpu::dlss::Ngx core{};
  core.layout = gpu::dlss::kLayouts[1];
  void (*set_u32)(Params*, const char*, u32) = [](Params*, const char* key, u32 v) {
    if (std::strcmp(key, "DLSSG.Reset") == 0) pending.reset = v;
    if (std::strcmp(key, "DLSSG.CameraMotionIncluded") == 0) pending.motion = v;
    if (std::strcmp(key, "DLSSG.DepthSubrectWidth") == 0) pending.depth_width = v;
    if (std::strcmp(key, "DLSSG.MVecsSubrectWidth") == 0) pending.vectors_width = v;
  };
  void (*set_f32)(Params*, const char*, f32) = [](Params*, const char* key, f32 v) {
    if (std::strcmp(key, "DLSSG.CameraPosX") == 0) pending.x = v;
  };
  void (*set_resource)(Params*, const char*, void*) = [](Params*, const char*, void*) {};
  void (*set_pointer)(Params*, const char*, const void*) = [](Params*, const char* key, const void* v) {
    if (!v) return;
    if (std::strcmp(key, "DLSSG.ClipToPrevClip") == 0) std::memcpy(pending.to_previous.data(), v, sizeof(fg::F4));
    if (std::strcmp(key, "DLSSG.PrevClipToClip") == 0) std::memcpy(pending.to_current.data(), v, sizeof(fg::F4));
  };
  table[core.layout.set_u32] = reinterpret_cast<usize>(set_u32);
  table[core.layout.set_f32] = reinterpret_cast<usize>(set_f32);
  table[core.layout.set_d3d12] = reinterpret_cast<usize>(set_resource);
  table[core.layout.set_pointer] = reinterpret_cast<usize>(set_pointer);
  core.allocate = [](Params** out) {
    *out = &params;
    return 1u;
  };
  core.destroy = [](Params*) { return 1u; };
  core.create = [](void*, i32 id, Params*, void** handle) {
    CK(id == fg::kNgxFeatureFrameGeneration);
    *handle = ptr(77);
    return 1u;
  };
  core.release = [](void*) { return 1u; };
  core.evaluate = [](void*, const void*, const Params*, const void*) {
    evaluated = pending;
    ++evaluations;
    return 1u;
  };

  auto c = fg::dlssfg_calls();
  c.ngx = []() -> const gpu::dlss::Ngx* { return &core; };
  c.effective_max_generated = [](u32 raw) { return raw; };
  c.host_resource = [](gpu::object::This r) { return ptr<ID3D12Resource>(reinterpret_cast<usize>(r)); };
  static u32 vector_extent;
  vector_extent = 32;
  c.desc = [](ID3D12Resource* r, D3D12_RESOURCE_DESC* out) {
    *out = D3D12_RESOURCE_DESC{};
    out->Width = out->Height = r == ptr<ID3D12Resource>(61) ? vector_extent : 32u;
    out->Format = r == ptr<ID3D12Resource>(60) ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R16G16_FLOAT;
  };
  fg::set_dlssfg_calls(c);
  static std::optional<fg::Camera> viewport;
  fg::set_camera_source([] { return viewport; });
  auto& state = fg::detail::state();
  state.offered[fg::index(fg::Generator::Dlss)].set(1u);
  state.asked_generator.store(1);
  state.asked.store(1);
  CK(!present() && fg::running() == fg::Generator::Dlss && fg::generated_each() == 1);

  fg::Dispatched d;
  d.depth = ptr<gpu::object::Object>(60);
  d.vectors = ptr<gpu::object::Object>(61);
  d.render[0] = d.render[1] = 32;
  d.upscale[0] = d.upscale[1] = 64;
  d.planes[0] = 2.0f;
  d.planes[1] = 1.0f;
  d.depth_inverted = true;
  d.fov = std::numbers::pi_v<f32> / 2.0f;
  const gpu::object::This lists[] = {ptr<gpu::object::Object>(50)};
  const auto frame = [&](std::optional<f32> x) {
    pending = evaluated = Snapshot{};
    evaluations = 0;
    if (x) {
      viewport = fg::Camera{fg::kIdentity, 1.0f, 2.0f, 90.0f, 1.0f};
      viewport->matrix[3][0] = *x;
    }
    fg::dispatched(ptr<gpu::list::HostList>(7), lists[0], d);
    viewport.reset();  // Only the recording thread has the viewport at dispatch time.
    fg::submitted(lists);
    g_clock += 16'000'000;
    return present();
  };
  // With these inverted planes and unit focal length a translation dx adds dx * (z + w) / 2 to clip x.
  const auto translation = [](f32 dx) {
    auto m = fg::kIdentity;
    m[2][0] = m[3][0] = dx / 2.0f;
    return m;
  };
  const auto check_frame = [&](f32 x, u32 reset, f32 dx) {
    CK(frame(x));
    CK(evaluations == 1 && evaluated.reset == reset && evaluated.motion == 1 && evaluated.x == x);
    CK(evaluated.to_previous == translation(dx) && evaluated.to_current == translation(-dx));
  };
  check_frame(5.0f, 1, 0.0f);
  check_frame(7.0f, 0, 2.0f);
  CK(!frame(std::nullopt) && evaluations == 0);
  check_frame(25.0f, 1, 0.0f);
  check_frame(23.0f, 0, -2.0f);
  const auto& s = fg::detail::presenting_state();
  CK(s.no_camera.load() == 1 && s.resets.load() == 2 && g_generated == 4);

  // A valid camera alone cannot make a 64x64 motion rectangle fit a 32x32 copy.
  const u64 missing = s.no_inputs.load();
  d.vectors_at_output = true;
  CK(!frame(26.0f) && evaluations == 0 && s.no_inputs.load() == missing + 1);
  vector_extent = 64;
  check_frame(28.0f, 1, 0.0f);
  CK(evaluated.depth_width == 32 && evaluated.vectors_width == 64);
  check_frame(29.0f, 0, 1.0f);

  // Check the depth against its own smaller copy. Keep the valid feature
  // available across skipped frames and never interpolate across the gap.
  d.render[1] = 33;
  CK(!frame(30.0f) && evaluations == 0);
  d.render[1] = 32;
  d.upscale[0] = 0;
  CK(!frame(31.0f) && evaluations == 0);
  d.upscale[0] = 64;
  d.jitter[1] = std::numeric_limits<f32>::infinity();
  CK(!frame(32.0f) && evaluations == 0);
  d.jitter[1] = 0.0f;
  d.vectors_scale[0] = std::numeric_limits<f32>::quiet_NaN();
  CK(!frame(33.0f) && evaluations == 0);
  d.vectors_scale[0] = 0.0f;
  check_frame(35.0f, 1, 0.0f);
  CK(s.no_inputs.load() == missing + 5 && s.no_camera.load() == 1);
  CK(s.resets.load() == 4 && g_generated == 7 && s.failed[fg::index(fg::Generator::Dlss)].load() == 0);

  // A finite viewport cannot describe an infinite dispatch angle or depth plane.
  // A camera gap restarts interpolation without creating a new NGX feature.
  const u64 made = fg::features_made(fg::Generator::Dlss);
  const f32 inf = std::numeric_limits<f32>::infinity();
  d.fov = inf;
  CK(!frame(36.0f) && evaluations == 0);
  d.fov = std::numbers::pi_v<f32> / 2.0f;
  d.planes[0] = inf;
  CK(!frame(37.0f) && evaluations == 0);
  d.planes[0] = 2.0f;
  d.planes[1] = -inf;
  CK(!frame(38.0f) && evaluations == 0);
  d.planes[1] = 1.0f;
  CK(s.no_camera.load() == 4 && s.no_inputs.load() == missing + 5);
  check_frame(40.0f, 1, 0.0f);
  check_frame(41.0f, 0, 1.0f);
  CK(s.resets.load() == 5 && g_generated == 9 && fg::features_made(fg::Generator::Dlss) == made);
  fg::detail::reset_features_for_tests();
}

TEST(dlssfg_present_off_plain_without_inputs_or_camera_is_presented_as_it_is) {
  Calls calls;
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  // Off, nothing of ours left: the colour without the interface is taken all the same.
  CK(!present() && g_hudless == 1 && !s.presenting.has_value());
  fsr_wanted();
  CK(!present(true) && s.presenting.has_value() && s.stepped_aside.load() == 1 && s.title_frames.load() == 1);
  CK(!present() && s.no_inputs.load() == 1);
  g_said.clear();
  submit(false);
  CK(!present());
  submit(false);
  CK(!present());
  CK(s.no_camera.load() == 2 && s.title_frames.load() == 4);
  // Said once: the camera's line.
  CK(g_said.size() == 1 && g_said[0].starts_with("2 frame generation: the title's viewport record is not the camera") &&
     g_said[0].ends_with(" camera=None planes=[0.1, 1000.0] fov=1.0471976"));
  std::lock_guard held(s.lock);
  CK(s.presenting->anew && !s.presenting->earlier.has_value());
}

TEST(dlssfg_present_generates_with_fsr_and_queues_what_waits) {
  Calls calls;
  fsr_wanted();
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  CK(!present());  // switched on: no inputs yet
  g_clock = 16'000'000;
  submit(true);
  g_ffx.clear();
  CK(present());
  // The context's configuration, AMD's preparation and the generation.
  CK(g_ffx.size() == 3 && g_ffx[0] == ffx::kConfigureFramegeneration &&
     g_ffx[1] == ffx::kDispatchFramegenerationPrepareV2 && g_ffx[2] == ffx::kDispatchFramegeneration);
  CK(s.generated[fg::index(fg::Generator::Fsr)].load() == 1 && s.resets.load() == 1 && g_generated == 1);
  CK(fg::features_made(fg::Generator::Fsr) >= 1);
  std::lock_guard held(s.lock);
  const fg::Presenting& p = *s.presenting;
  CK(!p.anew && p.failures == 0 && p.earlier.has_value() && p.feature != nullptr);
  // The title's own waits half its frame time (the interval, 16 ms then smoothed) after this present.
  CK(p.waiting.size() == 1 && p.waiting[0].second.kept &&
     p.waiting[0].first == fg::Instant(fg::Nanos(16'000'000)) + p.interval / 2);
}

TEST(dlssfg_present_failing_generation_is_counted_and_said_once) {
  Calls calls;
  fsr_wanted();
  fg::detail::PresentingState& s = fg::detail::presenting_state();
  CK(!present());
  g_ffx_answer = 0x8000'0002u;
  g_said.clear();
  for (u32 k = 0; k < 2; ++k) {
    g_clock += 16'000'000;
    submit(true);
    // Shown from ours: the title's picture is in it.
    CK(present());
  }
  CK(s.failed[fg::index(fg::Generator::Fsr)].load() == 2 && s.generated[fg::index(fg::Generator::Fsr)].load() == 0);
  usize errors = 0;
  for (const std::string& l : g_said) {
    if (l.starts_with("3 FSR frame generation: the generation returned FidelityFX 2147483650; the frame is presented as it is")) {
      ++errors;
    }
  }
  CK(errors == 1 && g_generated == 0);
  std::lock_guard held(s.lock);
  CK(s.presenting->failures == 2 && s.presenting->anew && !s.presenting->earlier.has_value());
}

TEST(dlssfg_uncertain_generation_holds_title_inputs_without_resubmitting) {
  Calls calls;
  auto c = fg::dlssfg_calls();
  c.run_own = [](ID3D12GraphicsCommandList*, void*, u64) -> fg::RunResult {
    g_said.emplace_back("execute");
    return {fg::Submission::Uncertain, "signal failed"};
  };
  c.signal_only = [](void* fence, u64 target) {
    CK(fence == ptr(7) && target == 1);
    g_said.emplace_back("retry");
    return true;
  };
  c.hold_sources = [](ID3D12Resource* source, std::span<const fg::PlaneOver> planes) {
    CK(source == ptr<ID3D12Resource>(501) && planes.size() == 1 && planes[0].first == ptr<ID3D12Resource>(502));
    g_said.emplace_back("retained");
    return std::shared_ptr<void>(ptr(1001), [](void*) { g_said.emplace_back("released"); });
  };
  fg::set_dlssfg_calls(c);
  fsr_wanted();
  CK(!present());  // Start the generator before collecting inputs.
  submit(true);
  const std::array<fg::Over, 1> over{{{&host_texture(502), 28}}};
  CK(!fg::present(ptr(5), host_texture(501), over, {64, 64}, {64, 64}, 28, false));
  auto& s = fg::detail::presenting_state();
  REQUIRE(s.draining.load() && s.presenting);
  CK(s.uncertain_submissions == 1 && s.presenting->sent == 1 && s.presenting->waiting.empty());
  fg::detail::state().asked.store(0);
  CK(!present() && g_clock == 0);
  CK(std::ranges::count(g_said, std::string("execute")) == 1);
  CK(std::ranges::count(g_said, std::string("retry")) == 1);
  CK(std::ranges::count(g_said, std::string("retained")) == 1);
  CK(std::ranges::count(g_said, std::string("released")) == 0);
  c.fence_completed = [](void*) -> u64 { return 1; };
  fg::set_dlssfg_calls(c);
  CK(!present() && !s.draining.load() && !s.presenting && s.deferred_released == 1);
  CK(std::ranges::count(g_said, std::string("released")) == 1 && g_generated == 0);
}

TEST(dlssfg_failed_show_falls_back_without_scheduling_even_after_failed_evaluation) {
  for (const bool evaluate : {false, true}) {
    Calls calls;
    auto c = fg::dlssfg_calls();
    c.run_own = [](ID3D12GraphicsCommandList*, void*, u64 target) -> fg::RunResult {
      g_said.emplace_back("execute");
      if (target == 1) return {fg::Submission::Tracked, {}};
      CK(target == 2);
      return {fg::Submission::Uncertain, "show signal"};
    };
    c.device_removed = [] { return true; };
    c.signal_only = [](void*, u64) {
      CHECK(false);  // Do not send more work after confirmed device loss.
      return false;
    };
    c.release = [](ID3D12Resource* texture) { g_said.push_back("rel " + n(texture)); };
    fg::set_dlssfg_calls(c);
    fsr_wanted();
    CK(!present());
    submit(true);
    g_ffx_answer = evaluate ? ffx::kOk : 1;
    CK(!present());
    auto& s = fg::detail::presenting_state();
    REQUIRE(s.presenting && s.draining.load());
    CK(!s.presenting->anchor && s.presenting->waiting.empty() && s.presenting->sent == 2);
    const auto count = [](const char* line) { return std::ranges::count(g_said, std::string(line)); };
    CK(count("execute") == 2 && count("present 5") == 0 && count("rel 9") == 0);
    CK(count("rel 60") == 0 && count("rel 61") == 0 && fg::generated_each() == 0);
    CK(!present() && s.device_lost && !s.presenting && !s.draining.load());
    CK(count("execute") == 2 && count("rel 9") == 1 && count("rel 60") == 1 && count("rel 61") == 1);
  }
}

TEST(dlssfg_allocation_failure_after_execution_keeps_inputs_until_confirmed) {
  Calls calls;
  auto c = fg::dlssfg_calls();
  c.run_own = [](ID3D12GraphicsCommandList*, void*, u64 target) -> fg::RunResult {
    CK(target == 1);
    g_said.emplace_back("execute");
    throw std::bad_alloc{};
  };
  c.hudless_presented = [](ID3D12Resource*) -> ID3D12Resource* {
    return ++g_hudless == 2 ? ptr<ID3D12Resource>(998) : nullptr;
  };
  c.add_ref_object = [](void* p) { CK(p != ptr(998)); };  // transfer the original reference on failure
  c.release = [](ID3D12Resource* texture) { g_said.push_back("rel " + n(texture)); };
  c.hold_sources = [](ID3D12Resource*, std::span<const fg::PlaneOver>) {
    return std::shared_ptr<void>(ptr(1001), [](void*) { g_said.emplace_back("source released"); });
  };
  c.signal_only = [](void*, u64) {
    CHECK(false);  // The original signal completed before the host polled.
    return false;
  };
  fg::set_dlssfg_calls(c);
  fsr_wanted();
  CK(!present());
  submit(true);
  CK(!present());
  auto& s = fg::detail::presenting_state();
  REQUIRE(s.presenting && s.draining.load());
  CK(s.reason == fg::DeferredReason::Allocation && s.presenting->retained);
  const auto count = [](const char* line) { return std::ranges::count(g_said, std::string(line)); };
  CK(count("execute") == 1 && count("obj 998") == 0 && count("source released") == 0);
  CK(count("rel 60") == 0 && count("rel 61") == 0);
  fg::detail::state().asked.store(0);
  c.fence_completed = [](void*) -> u64 { return 1; };
  fg::set_dlssfg_calls(c);
  CK(!present() && !s.draining.load() && !s.presenting && s.deferred_released == 1);
  CK(count("execute") == 1 && count("obj 998") == 1 && count("source released") == 1);
  CK(count("rel 60") == 1 && count("rel 61") == 1);
}
