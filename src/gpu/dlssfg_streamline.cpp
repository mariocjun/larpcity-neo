// dlssfg.rs (larp-gpu 06c7b857 with Neo patch upstream/0110, #3838), part 3e: the frame given to Streamline's frame
// generation (ForStreamline, for_streamline, the title's camera for Streamline). See dlssfg.h.
#include <cmath>
#include <format>
#include <string>
#include <utility>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/dlssfg.h"

namespace larp::gpu::dlssfg {

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr std::string_view kModule = "larp_gpu::dlssfg";

const DlssfgCalls& calls() { return dlssfg_calls(); }

void say(int level, const std::string& text, std::string_view target = kModule) {
  if (calls().log) {
    calls().log(level, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, target, text);
}

// larp_core::switch::on(name) through DlssfgCalls::env: unset or an off word is off, an on word on, anything else on
// with larp_core::switch's warning.
bool switch_on(const char* name) {
  const std::optional<std::string> value = calls().env ? calls().env(name) : std::nullopt;
  if (!value) return false;
  std::string said(switches::detail::trimmed(*value));
  for (char& ch : said) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
  }
  if (said == "1" || said == "on" || said == "true" || said == "yes") return true;
  if (said.empty() || said == "0" || said == "off" || said == "false" || said == "no") return false;
  say(2, std::format("{}: \"{}\" is not a switch word, read as on; use 1 or 0", name, *value), "larp_core::switch");
  return true;
}

bool finite(const F4& m) noexcept {
  for (const auto& row : m) {
    for (const f32 v : row) {
      if (!std::isfinite(v)) return false;
    }
  }
  return true;
}

// The Rust's streamline_frame: SL_EARLIER is kept by the caller where no frame is given.
std::optional<ForStreamline> streamline_frame(bool enabled) {
  std::optional<Inputs> taken;
  {
    detail::InputState& in = detail::inputs_state();
    std::lock_guard held(in.submitted_lock);
    taken = std::exchange(in.submitted, std::nullopt);
  }
  if (!taken) return std::nullopt;
  const Inputs inputs = std::move(*taken);
  if (!enabled || !inputs.valid_sampling_inputs()) return std::nullopt;
  std::optional<StreamlineProjection> projection =
      StreamlineProjection::make(inputs.planes, inputs.fov, inputs.render, inputs.depth_inverted);
  detail::PresentingState& st = detail::presenting_state();
  if (!projection) {
    st.no_camera.fetch_add(1, kRelaxed);
    return std::nullopt;
  }
  std::optional<View> view;
  if (!streamline_without_camera() && inputs.camera) view = View::of(*inputs.camera, inputs.view_inputs());
  std::optional<std::optional<View>> previous;
  {
    detail::StreamlineState& sl = detail::streamline_state();
    std::lock_guard held(sl.lock);
    previous = std::exchange(sl.earlier, std::optional<std::optional<View>>(view));
  }
  auto [camera, anew] = streamline_camera(previous, view);
  st.title_frames.fetch_add(1, kRelaxed);
  ForStreamline f;
  f.depth = inputs.copies->depth;
  f.vectors = inputs.copies->vectors;
  f.render = inputs.render;
  f.vectors_size = inputs.vectors_size;
  f.projection = *projection;
  f.camera = camera;
  f.jitter = inputs.jitter;
  f.vectors_scale = inputs.vectors_scale;
  f.reset = inputs.reset || anew;
  f.depth_inverted = inputs.depth_inverted;
  f.vectors_jittered = inputs.vectors_jittered;
  f.keep = inputs.copies;
  return f;
}

}  // namespace

bool streamline_without_camera() {
  return detail::streamline_state().no_camera_switch.get_or_init([] {
    const bool on = switch_on("LARP_SLFG_NO_CAMERA");
    if (on) say(1, "Streamline: the title's camera is not given to frame generation (LARP_SLFG_NO_CAMERA)");
    return on;
  });
}

std::pair<std::optional<StreamlineCamera>, bool> streamline_camera(std::optional<std::optional<View>> previous,
                                                                   std::optional<View> now) {
  // previous.map(|earlier| earlier.is_some()) != Some(now.is_some())
  const bool anew = !previous || previous->has_value() != now.has_value();
  std::optional<StreamlineCamera> camera;
  if (now) {
    std::optional<View> earlier = previous ? *previous : std::nullopt;
    camera = StreamlineCamera{*now, earlier};
  }
  return {camera, anew};
}

StreamlineCameraConstants StreamlineCameraConstants::of(const StreamlineCamera* camera,
                                                        const StreamlineProjection& projection) {
  StreamlineCameraConstants fallback;
  fallback.to_clip = projection.to_clip;
  fallback.from_clip = projection.from_clip;
  fallback.clip_to_prev_clip = kIdentity;
  fallback.prev_clip_to_clip = kIdentity;
  fallback.axes = {{{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f}}};
  fallback.near_plane = projection.near_plane;
  fallback.far_plane = projection.far_plane;
  fallback.fov = projection.fov;
  fallback.aspect = projection.aspect;
  if (camera == nullptr) return fallback;
  const View& view = camera->view;
  const View& earlier = camera->earlier ? *camera->earlier : view;
  StreamlineCameraConstants with_camera;
  with_camera.to_clip = single(view.to_clip);
  with_camera.from_clip = single(view.from_clip);
  with_camera.clip_to_prev_clip = single(view.clip_to_clip_of(earlier));
  with_camera.prev_clip_to_clip = single(earlier.clip_to_clip_of(view));
  with_camera.axes = view.axes();
  with_camera.near_plane = view.near_plane;
  with_camera.far_plane = view.far_plane;
  with_camera.fov = view.fov;
  with_camera.aspect = view.aspect;
  bool all = finite(with_camera.to_clip) && finite(with_camera.from_clip) && finite(with_camera.clip_to_prev_clip) &&
             finite(with_camera.prev_clip_to_clip);
  for (const auto& axis : with_camera.axes) {
    for (const f32 v : axis) all = all && std::isfinite(v);
  }
  return all ? with_camera : fallback;
}

std::optional<ForStreamline> for_streamline(bool enabled) {
  std::optional<ForStreamline> frame = streamline_frame(enabled);
  if (!frame) {
    // No frame given: the next one has no earlier camera.
    detail::StreamlineState& sl = detail::streamline_state();
    std::lock_guard held(sl.lock);
    sl.earlier.reset();
  }
  return frame;
}

slfg::abi::Constants ForStreamline::constants(bool reset_history) const {
  namespace abi = slfg::abi;
  const auto scale = [](f32 v) { return v == 0.0f ? 1.0f : v; };
  const StreamlineCameraConstants cam = StreamlineCameraConstants::of(camera ? &*camera : nullptr, projection);
  const auto& [right, up, forward, at] = cam.axes;
  abi::Constants c;
  c.base = abi::BaseStructure::make(abi::kConstants, 2);
  c.camera_view_to_clip = cam.to_clip;
  c.clip_to_camera_view = cam.from_clip;
  c.clip_to_lens_clip = kIdentity;
  c.clip_to_prev_clip = cam.clip_to_prev_clip;
  c.prev_clip_to_clip = cam.prev_clip_to_clip;
  c.jitter_offset = jitter;
  c.mvec_scale = {scale(vectors_scale[0]) / static_cast<f32>(vectors_size[0]),
                  scale(vectors_scale[1]) / static_cast<f32>(vectors_size[1])};
  c.camera_pinhole_offset = {0.0f, 0.0f};
  c.camera_pos = at;
  c.camera_up = up;
  c.camera_right = right;
  c.camera_fwd = forward;
  c.camera_near = cam.near_plane;
  c.camera_far = cam.far_plane;
  c.camera_fov = cam.fov;
  c.camera_aspect_ratio = cam.aspect;
  c.motion_vectors_invalid_value = 0.0f;
  c.depth_inverted = abi::boolean(depth_inverted);
  c.camera_motion_included = abi::kTrue;
  c.motion_vectors_3d = abi::kFalse;
  c.reset = abi::boolean(reset || reset_history);
  c.orthographic_projection = abi::kFalse;
  c.motion_vectors_dilated = abi::kFalse;
  c.motion_vectors_jittered = abi::boolean(vectors_jittered);
  c.min_relative_linear_depth_object_separation = 40.0f;
  return c;
}

namespace detail {
StreamlineState& streamline_state() noexcept {
  static StreamlineState s;
  return s;
}

void reset_streamline_for_tests() {
  StreamlineState& s = streamline_state();
  {
    std::lock_guard held(s.lock);
    s.earlier.reset();
  }
  s.no_camera_switch.reset_for_tests();
}
}  // namespace detail

}  // namespace larp::gpu::dlssfg
