// dlssfg.rs part 3e (with Neo patch 0110, #3838): the four Rust tests of Streamline's camera (a moving camera gives
// Streamline the transform between its two frames, one at rest identities, the history starts anew when the camera
// comes or goes, no camera gets the dispatch's projection and identities), and for_streamline on stand-in inputs: the
// earlier camera kept between frames and let go where no frame is given, a frame that does not fit, and
// LARP_SLFG_NO_CAMERA. The calls table saved and restored.
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/dlssfg.h"

using namespace larp;
namespace fg = larp::gpu::dlssfg;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

constexpr f32 kNear = 0.2f;
constexpr f32 kFar = 900.0f;
constexpr f32 kFovDegrees = 60.0f;
const f32 kFov = kFovDegrees * (std::numbers::pi_v<f32> / 180.0f);

std::vector<std::string> g_said;
std::optional<std::string> g_env;

struct Calls {
  fg::DlssfgCalls before = fg::dlssfg_calls();
  Calls() {
    g_said.clear();
    g_env.reset();
    fg::DlssfgCalls c;
    c.env = [](const char*) { return g_env; };
    c.log = [](int, const std::string& text) { g_said.push_back(text); };
    c.release = [](ID3D12Resource*) {};
    fg::set_dlssfg_calls(c);
    fg::detail::reset_for_tests();
    fg::detail::presenting_state().title_frames.store(0);
    fg::detail::presenting_state().no_camera.store(0);
  }
  ~Calls() {
    fg::detail::reset_for_tests();
    fg::set_dlssfg_calls(before);
  }
};

fg::Camera camera_at(std::array<f32, 3> at, f32 yaw) {
  const f32 s = std::sin(yaw);
  const f32 c = std::cos(yaw);
  return fg::Camera{{{{c, 0.0f, -s, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {s, 0.0f, c, 0.0f}, {at[0], at[1], at[2], 1.0f}}},
                    kNear,
                    kFar,
                    kFovDegrees,
                    16.0f / 9.0f};
}

// A camera at `at`, turned by `yaw` radians about its up axis; the dispatch's depth inverted (its planes swapped).
fg::View view(std::array<f32, 3> at, f32 yaw) {
  const std::optional<fg::View> v = fg::View::of(camera_at(at, yaw), fg::ViewInputs{{kFar, kNear}, kFov, true});
  CK(v.has_value());
  return v.value_or(fg::View{});
}

fg::StreamlineProjection projection() { return *fg::StreamlineProjection::make({kFar, kNear}, kFov, {1280, 720}, true); }

using P3 = std::array<f64, 3>;

// A point of the world in a view's clip space, divided.
P3 seen(const fg::View& v, P3 point) {
  const auto through = [](const fg::M4& m, std::array<f64, 4> p) {
    std::array<f64, 4> out{};
    for (usize j = 0; j < 4; ++j) {
      for (usize k = 0; k < 4; ++k) out[j] += p[k] * m[k][j];
    }
    return out;
  };
  const auto clip = through(v.to_clip, through(v.from_world, {point[0], point[1], point[2], 1.0}));
  return {clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]};
}

P3 through(const fg::F4& m, P3 v) {
  const std::array<f64, 4> p{v[0], v[1], v[2], 1.0};
  std::array<f64, 4> out{};
  for (usize j = 0; j < 4; ++j) {
    for (usize k = 0; k < 4; ++k) out[j] += p[k] * static_cast<f64>(m[k][j]);
  }
  return {out[0] / out[3], out[1] / out[3], out[2] / out[3]};
}

// Inputs of a frame that fit their copies, with a camera of `camera` (none: no camera).
void submit(std::optional<fg::Camera> camera) {
  auto copies = std::make_shared<fg::InputCopies>();
  copies->depth = reinterpret_cast<ID3D12Resource*>(usize{11});
  copies->vectors = reinterpret_cast<ID3D12Resource*>(usize{12});
  copies->made_for = {fg::TextureKey{1280, 720, 41}, fg::TextureKey{1280, 720, 16}};
  fg::Inputs in;
  in.copies = copies;
  in.render = {1280, 720};
  in.vectors_size = {1280, 720};
  in.vectors_scale = {0.0f, 2.0f};
  in.planes = {kFar, kNear};
  in.fov = kFov;
  in.depth_inverted = true;
  in.camera = camera;
  fg::detail::InputState& s = fg::detail::inputs_state();
  std::lock_guard held(s.submitted_lock);
  s.submitted = std::move(in);
}

}  // namespace

TEST(dlssfg_streamline_a_moving_camera_gives_streamline_the_transform_between_its_two_frames) {
  // #3838: a point at rest in the world, seen by a camera that moved and turned between two frames.
  const fg::View earlier = view({10.0f, 2.0f, 5.0f}, 0.10f);
  const fg::View now = view({10.6f, 2.0f, 4.1f}, 0.14f);
  const auto [camera, anew] = fg::streamline_camera(std::optional<fg::View>(earlier), now);
  CK(!anew);
  REQUIRE(camera.has_value());
  const fg::StreamlineCameraConstants c = fg::StreamlineCameraConstants::of(&*camera, projection());
  CK(c.clip_to_prev_clip != fg::kIdentity);
  const P3 point{12.0, 3.0, -20.0};
  const P3 was = seen(earlier, point);
  const P3 is = seen(now, point);
  CK(std::abs(is[0]) < 1.0 && std::abs(is[1]) < 1.0 && is[2] >= 0.0 && is[2] < 1.0);
  CK(std::abs(was[0] - is[0]) > 0.01);
  const P3 back = through(c.clip_to_prev_clip, is);
  const P3 forth = through(c.prev_clip_to_clip, was);
  for (usize i = 0; i < 3; ++i) {
    CK(std::abs(back[i] - was[i]) < 1e-3);
    CK(std::abs(forth[i] - is[i]) < 1e-3);
  }
  // The camera in the world, looking down its negative third axis.
  const auto& [right, up, forward, at] = c.axes;
  CK(at == std::array<f32, 3>{10.6f, 2.0f, 4.1f});
  CK(up == std::array<f32, 3>{0.0f, 1.0f, 0.0f});
  CK(std::abs(right[0] - std::cos(0.14f)) < 1e-6f && std::abs(forward[2] + std::cos(0.14f)) < 1e-6f);
  CK(c.to_clip[2][3] == -1.0f);
  CK(c.near_plane == kNear && c.far_plane == kFar);
}

TEST(dlssfg_streamline_a_camera_at_rest_gives_streamline_identities) {
  const fg::View now = view({1.0f, 2.0f, 3.0f}, 0.5f);
  const auto [camera, anew] = fg::streamline_camera(std::optional<fg::View>(now), now);
  CK(!anew);
  const fg::StreamlineCameraConstants c = fg::StreamlineCameraConstants::of(&*camera, projection());
  for (usize i = 0; i < 4; ++i) {
    for (usize j = 0; j < 4; ++j) CK(std::abs(c.clip_to_prev_clip[i][j] - fg::kIdentity[i][j]) < 1e-4f);
  }
}

TEST(dlssfg_streamline_history_starts_anew_when_the_camera_comes_or_goes) {
  const fg::View now = view({0.0f, 0.0f, 0.0f}, 0.0f);
  using Previous = std::optional<std::optional<fg::View>>;
  // The first frame after none: no earlier camera, identities, anew.
  auto [first, anew1] = fg::streamline_camera(Previous{}, now);
  CK(anew1 && first && !first->earlier);
  const fg::StreamlineCameraConstants c = fg::StreamlineCameraConstants::of(&*first, projection());
  CK(c.clip_to_prev_clip == fg::kIdentity);
  CK(c.prev_clip_to_clip == fg::kIdentity);
  // The camera comes, and goes.
  auto [comes, anew2] = fg::streamline_camera(Previous{std::optional<fg::View>{}}, now);
  CK(anew2 && comes && !comes->earlier);
  auto [goes, anew3] = fg::streamline_camera(Previous{std::optional<fg::View>(now)}, std::nullopt);
  CK(anew3 && !goes);
  // No camera on either frame: as before, nothing anew.
  auto [neither, anew4] = fg::streamline_camera(Previous{std::optional<fg::View>{}}, std::nullopt);
  CK(!anew4 && !neither);
}

TEST(dlssfg_streamline_without_a_camera_gets_the_dispatch_projection_and_identities) {
  const fg::StreamlineProjection p = projection();
  const fg::StreamlineCameraConstants c = fg::StreamlineCameraConstants::of(nullptr, p);
  CK(c.clip_to_prev_clip == fg::kIdentity);
  CK(c.prev_clip_to_clip == fg::kIdentity);
  CK(c.to_clip == p.to_clip);
  CK(c.from_clip == p.from_clip);
  CK(c.axes == std::array<std::array<f32, 3>, 4>{{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f},
                                                  {0.0f, 0.0f, 0.0f}}});
}

TEST(dlssfg_streamline_for_streamline_keeps_the_earlier_camera_between_frames) {
  Calls calls;
  fg::detail::PresentingState& st = fg::detail::presenting_state();
  // Nothing submitted: no frame, and the earlier camera is none.
  CK(!fg::for_streamline(true));
  submit(camera_at({10.0f, 2.0f, 5.0f}, 0.10f));
  const std::optional<fg::ForStreamline> a = fg::for_streamline(true);
  REQUIRE(a.has_value());
  CK(a->has_camera() && !a->camera->earlier && a->reset);  // the first frame starts anew
  CK(a->depth == a->keep->depth && a->vectors == a->keep->vectors);
  submit(camera_at({10.6f, 2.0f, 4.1f}, 0.14f));
  const std::optional<fg::ForStreamline> b = fg::for_streamline(true);
  REQUIRE(b.has_value());
  CK(b->has_camera() && b->camera->earlier.has_value() && !b->reset);
  const gpu::slfg::abi::Constants k = b->constants(false);
  CK(k.clip_to_prev_clip != fg::kIdentity && k.reset == 0 && k.camera_motion_included == 1);
  CK(k.mvec_scale[0] == 1.0f / 1280.0f && k.mvec_scale[1] == 2.0f / 720.0f);
  CK(b->constants(true).reset == 1);
  // The camera goes: anew, the dispatch's projection.
  submit(std::nullopt);
  const std::optional<fg::ForStreamline> c = fg::for_streamline(true);
  REQUIRE(c.has_value());
  CK(!c->has_camera() && c->reset);
  CK(c->constants(false).camera_view_to_clip == c->projection.to_clip);
  // Off: the frame is taken all the same, and the next one has no earlier camera.
  submit(camera_at({1.0f, 2.0f, 3.0f}, 0.0f));
  CK(!fg::for_streamline(false));
  {
    fg::detail::InputState& s = fg::detail::inputs_state();
    std::lock_guard held(s.submitted_lock);
    CK(!s.submitted.has_value());
  }
  {
    fg::detail::StreamlineState& sl = fg::detail::streamline_state();
    std::lock_guard held(sl.lock);
    CK(!sl.earlier.has_value());
  }
  CK(st.title_frames.load() == 3 && st.no_camera.load() == 0);
}

TEST(dlssfg_a_missing_depth_plane_cannot_match_both_camera_planes) {
  // min/max would otherwise duplicate the only finite plane, within tolerance of both.
  auto camera = camera_at({0.0f, 0.0f, 0.0f}, 0.0f);
  camera.near_plane = 1.0f;
  camera.far_plane = 1.0005f;
  const f32 missing_plane = std::numeric_limits<f32>::quiet_NaN();
  CK(fg::View::of(camera, {{1.0005f, 1.0f}, kFov, true}).has_value());
  CK(!fg::View::of(camera, {{missing_plane, 1.0f}, kFov, true}));
  CK(!fg::View::of(camera, {{1.0f, missing_plane}, kFov, false}));
}

TEST(dlssfg_streamline_an_infinite_far_plane_keeps_the_dispatch_projection) {
  Calls calls;
  const auto camera = camera_at({1.0f, 2.0f, 3.0f}, 0.0f);
  submit(camera);
  const auto first = fg::for_streamline(true);
  REQUIRE(first && first->has_camera());
  submit(camera);
  {
    auto& s = fg::detail::inputs_state();
    std::lock_guard held(s.submitted_lock);
    s.submitted->planes[0] = std::numeric_limits<f32>::infinity();
  }
  const auto frame = fg::for_streamline(true);
  REQUIRE(frame.has_value());
  CK(!frame->has_camera() && frame->reset);
  const auto constants = frame->constants(false);
  CK(constants.camera_view_to_clip == frame->projection.to_clip && std::isfinite(constants.camera_far));
  CK(constants.clip_to_prev_clip == fg::kIdentity && constants.prev_clip_to_clip == fg::kIdentity);
  submit(camera);
  const auto resumed = fg::for_streamline(true);
  CK(resumed && resumed->has_camera() && resumed->reset && !resumed->camera->earlier);
}

TEST(dlssfg_streamline_a_frame_that_does_not_fit_or_has_no_projection_is_not_given) {
  Calls calls;
  fg::detail::PresentingState& st = fg::detail::presenting_state();
  submit(std::nullopt);
  {
    fg::detail::InputState& s = fg::detail::inputs_state();
    std::lock_guard held(s.submitted_lock);
    s.submitted->render = {1281, 720};
  }
  CK(!fg::for_streamline(true));
  submit(std::nullopt);
  {
    fg::detail::InputState& s = fg::detail::inputs_state();
    std::lock_guard held(s.submitted_lock);
    s.submitted->planes = {0.0f, kFar};
  }
  CK(!fg::for_streamline(true));
  CK(st.no_camera.load() == 1 && st.title_frames.load() == 0);
}

TEST(dlssfg_streamline_no_camera_switch_gives_streamline_no_camera) {
  Calls calls;
  g_env = " On ";
  submit(camera_at({10.0f, 2.0f, 5.0f}, 0.10f));
  const std::optional<fg::ForStreamline> a = fg::for_streamline(true);
  REQUIRE(a.has_value());
  CK(!a->has_camera());
  CK(fg::streamline_without_camera());
  CK(g_said.size() == 1 && g_said[0].find("LARP_SLFG_NO_CAMERA") != std::string::npos);
  fg::detail::reset_streamline_for_tests();
  g_env = "maybe";
  CK(fg::streamline_without_camera());
  CK(g_said.size() == 3 && g_said[1].find("is not a switch word") != std::string::npos);
}
