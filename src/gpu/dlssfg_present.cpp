// dlssfg.rs (larp-gpu 06c7b857), part 3d2: the title's present (present, dlssfg.rs 2009-2356). See dlssfg.h.
#include <d3d12.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <format>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/fsrfg.h"
#include "larp/gpu/mvfg.h"
#include "larp/gpu/pipeline_state.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::dlssfg {

namespace {

constexpr std::string_view kModule = "larp_gpu::dlssfg";
constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr i32 kCopyDest = D3D12_RESOURCE_STATE_COPY_DEST;
constexpr i32 kNonPixel = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr i32 kUnordered = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

const DlssfgCalls& calls() { return dlssfg_calls(); }

void say(int level, const std::string& text) {
  if (calls().log) {
    calls().log(level, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, kModule, text);
}

Instant now() { return calls().now ? calls().now() : std::chrono::steady_clock::now(); }

// Rust's `Duration / u32` on whole nanoseconds (as dlssfg.cpp's).
Nanos div_duration(Nanos d, u32 rhs) noexcept {
  constexpr u64 kPerSec = 1'000'000'000;
  const u64 n = static_cast<u64>(d.count());
  const u64 secs = n / kPerSec;
  const u64 sub = n % kPerSec;
  const u64 q = secs / rhs;
  const u64 carry = secs - q * rhs;
  const u64 extra = carry * kPerSec / rhs;
  return Nanos(static_cast<i64>(q * kPerSec + sub / rhs + extra));
}

// Rust's Duration::as_secs_f32.
f32 secs_f32(Nanos d) noexcept {
  const u64 n = static_cast<u64>(d.count());
  return static_cast<f32>(n / 1'000'000'000) + static_cast<f32>(n % 1'000'000'000) / 1'000'000'000.0f;
}

// Rust's Display and Debug of an f32.
std::string display(f32 v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  return fsr::detail::f32_text(v);
}
std::string debug(f32 v) { return pipeline::detail::debug_f32(v); }
std::string debug_planes(const std::array<f32, 2>& p) { return std::format("[{}, {}]", debug(p[0]), debug(p[1])); }
// `{:?}` of Option<Camera> (derive(Debug)).
std::string debug_camera(const std::optional<Camera>& c) {
  if (!c) return "None";
  std::string m = "[";
  for (usize r = 0; r < 4; ++r) {
    if (r > 0) m += ", ";
    m += std::format("[{}, {}, {}, {}]", debug(c->matrix[r][0]), debug(c->matrix[r][1]), debug(c->matrix[r][2]),
                     debug(c->matrix[r][3]));
  }
  m += "]";
  return std::format("Some(Camera {{ matrix: {}, near: {}, far: {}, fov_degrees: {}, aspect: {} }})", m,
                     debug(c->near_plane), debug(c->far_plane), debug(c->fov_degrees), debug(c->aspect));
}

// A reference of ours to a texture (hudless's): let go through DlssfgCalls::release_object; a copy takes one more.
struct Ref {
  ID3D12Resource* r = nullptr;
  Ref() = default;
  explicit Ref(ID3D12Resource* owned) : r(owned) {}
  Ref(const Ref& o) : r(o.r) {
    if (r != nullptr && calls().add_ref_object) calls().add_ref_object(r);
  }
  Ref(Ref&& o) noexcept : r(std::exchange(o.r, nullptr)) {}
  Ref& operator=(const Ref&) = delete;
  Ref& operator=(Ref&& o) noexcept {
    if (this != &o) {
      let_go();
      r = std::exchange(o.r, nullptr);
    }
    return *this;
  }
  ~Ref() { let_go(); }
  void let_go() noexcept {
    if (r != nullptr && calls().release_object) calls().release_object(r);
    r = nullptr;
  }
};

// What a list of present's names until it has run: the Rust's tuple (pictures, copies, feature, hudless), let go
// in that order (members go in reverse).
struct Named {
  // The independent FG fence can outlive the title's host submission.
  std::shared_ptr<void> sources;
  Ref hudless;
  std::shared_ptr<Feature> feature;
  std::shared_ptr<InputCopies> copies;
  std::shared_ptr<Pictures> pictures;
};

void one_barrier(ID3D12GraphicsCommandList* list, ID3D12Resource* r, i32 before, i32 after) {
  if (calls().barrier) calls().barrier(list, r, before, after);
}
void some_barriers(ID3D12GraphicsCommandList* list, std::span<const Transition> b) {
  if (calls().barriers) calls().barriers(list, b);
}
void copy_whole(ID3D12GraphicsCommandList* list, ID3D12Resource* to, ID3D12Resource* from) {
  if (calls().copy_whole) calls().copy_whole(list, to, from);
}
std::pair<std::vector<barriers::Texture>, std::vector<barriers::Texture>> bracket(const resource::HostTexture& t) {
  if (calls().bracket) return calls().bracket(t, barriers::kAccessCopySource);
  return {};
}
void record_barriers(ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> b) {
  if (calls().record_textures) calls().record_textures(list, b);
}
D3D12_RESOURCE_DESC desc_of(ID3D12Resource* r) {
  D3D12_RESOURCE_DESC d{};
  if (calls().desc) calls().desc(r, &d);
  return d;
}

}  // namespace

bool present(void* swap_chain, const resource::HostTexture& shown, std::span<const Over> over,
             std::array<u32, 2> size, std::array<u32, 2> window, i32 format, bool plain) {
  detail::PresentingState& st = detail::presenting_state();
  // The frame's colour without the interface: this present's texture joins the ring of textures the title presents,
  // and the first copy submitted for it since its last present, if any, is it (hudless). Taken whether or not this
  // frame is generated: a copy of an earlier frame's composite is never taken for a later one's.
  Ref hudless_taken(calls().hudless_presented ? calls().hudless_presented(shown.texture) : nullptr);
  const std::pair<Generator, u32> target = wanted();
  if (target.second == 0 && generated_each() == 0 && !st.draining.load(std::memory_order_acquire)) {
    // Off, and nothing of ours is left.
    return false;
  }
  std::unique_lock<std::mutex> presenting(st.lock);
  if (!detail::release_if_ready(presenting)) return false;
  const u32 each = switch_to(st.presenting, swap_chain, window, format, target.first, target.second);
  if (each == 0) return false;
  const Generator generator = target.first;
  if (!st.presenting) return false;
  Presenting& p = *st.presenting;
  if (p.swap_chain != swap_chain) {
    // The Rust's `p.swap_chain = swap_chain.clone()`: the new reference taken, then the old one let go.
    if (calls().add_ref_object) calls().add_ref_object(swap_chain);
    void* old = std::exchange(p.swap_chain, swap_chain);
    if (old != nullptr && calls().release_object) calls().release_object(old);
  }
  // (A frame that steps aside below records no list of ours.)
  p.land();
  // What still waits is shown in the window as it was when it was made.
  p.catch_up();
  if (st.draining.load(kRelaxed)) return false;
  p.window_size = window;
  p.window_format = format;
  st.title_frames.fetch_add(1, kRelaxed);
  const Instant at = now();
  if (const std::optional<Instant> last = std::exchange(p.last, at)) {
    p.step = std::chrono::duration_cast<Nanos>(at - *last);
    // Half the last step and half the one before: one long frame does not double the next frame's steps.
    const Nanos step = clamp_step(p.step);
    p.interval = div_duration(p.interval + step, 2);
  }
  std::optional<Inputs> submitted;
  {
    detail::InputState& in = detail::inputs_state();
    std::lock_guard held(in.submitted_lock);
    submitted = std::exchange(in.submitted, std::nullopt);
  }
  // Why this frame is presented as it is, if it is.
  const auto aside = [](Presenting& q, std::atomic<u64>& counter) {
    counter.fetch_add(1, kRelaxed);
    q.anew = true;
    q.earlier.reset();
    return false;
  };
  if (plain) return aside(p, st.stepped_aside);
  // NGX receives both active rectangles unchanged. If either is invalid,
  // show the original frame and restart interpolation on the next good one.
  if (!submitted || (generator == Generator::Dlss && !submitted->valid_sampling_inputs())) {
    return aside(p, st.no_inputs);
  }
  Inputs inputs = std::move(*submitted);
  std::optional<View> viewed;
  if (inputs.camera) viewed = View::of(*inputs.camera, inputs.view_inputs());
  if (!viewed) {
    if (!st.camera_said.exchange(true, kRelaxed)) {
      say(2, std::format("frame generation: the title's viewport record is not the camera of its upscaler dispatch "
                         "(no record, axes not of length one and at right angles, or other planes or field of view); "
                         "such frames are presented as they are (said once; counted) camera={} planes={} fov={}",
                         debug_camera(inputs.camera), debug_planes(inputs.planes), display(inputs.fov)));
    }
    return aside(p, st.no_camera);
  }
  const View view = *viewed;
  if (!st.first_inputs_said.exchange(true, kRelaxed)) {
    say(0, std::format("frame generation: the first frame with inputs camera={} render={}x{} motion_vectors={}x{} "
                       "scale {} {} jitter={} {} depth_inverted={} picture={}x{} format {} window={}x{} planes_over={}",
                       debug_camera(inputs.camera), inputs.render[0], inputs.render[1], inputs.vectors_size[0],
                       inputs.vectors_size[1], display(inputs.vectors_scale[0]), display(inputs.vectors_scale[1]),
                       display(inputs.jitter[0]), display(inputs.jitter[1]), inputs.depth_inverted ? "true" : "false",
                       size[0], size[1], format, window[0], window[1], over.size()));
  }
  std::atomic<u64>& failed = st.failed[index(generator)];
  const PictureKey picture{size[0], size[1], format};
  Made want;
  want.generator = generator;
  want.picture = picture;
  want.render = inputs.render;
  want.flags = (generator == Generator::Fsr || generator == Generator::Ditto)
                   ? fsrfg::flags(inputs.depth_inverted, inputs.vectors_jittered, inputs.vectors_at_output, format)
                   : 0;
  if (p.refused && *p.refused == want) return aside(p, failed);
  std::vector<PlaneOver> planes;
  planes.reserve(over.size());
  for (const Over& o : over) planes.emplace_back(o.first->texture, o.second);
  std::shared_ptr<Pictures> pictures = p.pictures_for(size, format, each, planes);
  if (!pictures) {
    give_up(generator, "no textures for the generated frames", [] { return std::optional<std::string>(); });
    return aside(p, failed);
  }
  const bool reset = p.anew || inputs.reset || !p.earlier;
  const View earlier = p.earlier ? *p.earlier : view;
  std::shared_ptr<Feature> feature = p.feature && p.feature->made_for == want ? p.feature : nullptr;
  // Made at this present: none (not tried), null (could not be) or the feature.
  std::optional<std::shared_ptr<Feature>> made;
  // Why the generation failed, if it did.
  std::optional<std::string> failure;
  void* const chain = p.swap_chain;
  const f32 frame_ms = secs_f32(p.step) * 1000.0f;
  // The colour without the interface is only wanted where the interface is no plane of the present (hudless).
  Ref hudless = over.empty() ? std::move(hudless_taken) : Ref();
  auto captures = std::make_shared<Named>();
  if (calls().hold_sources) captures->sources = calls().hold_sources(shown.texture, planes);
  const bool ran = p.run(kCardKept.data(), [&](ID3D12GraphicsCommandList* list, cardzones::OwnerLanded& zones) {
    if (!feature) {
      std::optional<Feature> f = make_feature(list, want);
      made = f ? std::make_shared<Feature>(std::move(*f)) : std::shared_ptr<Feature>();
      feature = *made;
    }
    // The title's textures, read where the layouts they have hold a copy's read or bracketed to where one does
    // (barriers::bracket); our pictures and copies in their states of rest, which they are left in.
    auto [read, unread] = bracket(shown);
    for (const Over& plane : over) {
      auto [there, from] = bracket(*plane.first);
      read.insert(read.end(), there.begin(), there.end());
      unread.insert(unread.end(), from.begin(), from.end());
    }
    record_barriers(list, read);
    one_barrier(list, pictures->kept, kPictureRest, kCopyDest);
    copy_whole(list, pictures->kept, shown.texture);
    for (usize k = 0; k < std::min(pictures->over.size(), over.size()); ++k) {
      ID3D12Resource* const ours = pictures->over[k].first;
      one_barrier(list, ours, kOverRest, kCopyDest);
      copy_whole(list, ours, over[k].first->texture);
      one_barrier(list, ours, kCopyDest, kOverRest);
    }
    record_barriers(list, unread);
    one_barrier(list, pictures->kept, kCopyDest, kNonPixel);
    if (feature) {
      std::vector<Transition> to_write;
      for (ID3D12Resource* g : pictures->generated) to_write.push_back(Transition{g, kPictureRest, kUnordered});
      some_barriers(list, to_write);
      // The colour without the interface, read by the evaluation (ours, a copy's destination at rest).
      if (hudless.r != nullptr) one_barrier(list, hudless.r, kCopyDest, kNonPixel);
      const std::string card(card_name(feature->made_for.generator));
      if (calls().zones_mark) {
        calls().zones_mark(zones, list, card.c_str());
      } else {
        zones.mark(list, card.c_str());
      }
      if (const NgxFeature* ngx = std::get_if<0>(&feature->of)) {
        Evaluation e;
        e.feature = ngx;
        e.pictures = pictures.get();
        e.inputs = &inputs;
        e.view = &view;
        e.clip_to_earlier = single(view.clip_to_clip_of(earlier));
        e.earlier_to_clip = single(earlier.clip_to_clip_of(view));
        e.reset = reset;
        e.count = each;
        e.hudless = hudless.r;
        for (u32 i = 1; i <= each; ++i) {
          const u32 result = evaluate(list, e, i);
          if (!dlss::succeeded(result)) {
            failure = evaluation_failure(result);
            break;
          }
        }
      } else if (const fsrfg::Context* context = std::get_if<1>(&feature->of)) {
        // DittoSR's generation ignores the picture without the interface its configuration names, and moves all it
        // is given: it is given that picture, and the interface is put back over its frame, unmoved
        // (mvfg::interface_back).
        ID3D12Resource* bare = nullptr;
        if (hudless.r != nullptr && context->library() == ffx::Library::Ditto && mvfg::interface_ready()) {
          const D3D12_RESOURCE_DESC a = desc_of(hudless.r);
          const D3D12_RESOURCE_DESC b = desc_of(pictures->kept);
          if (a.Width == b.Width && a.Height == b.Height && a.Format == b.Format) bare = hudless.r;
        }
        const std::array<std::array<f32, 3>, 4> axes = view.axes();
        fsrfg::Frame frame;
        frame.swap_chain = chain;
        frame.depth = inputs.copies->depth;
        frame.vectors = inputs.copies->vectors;
        frame.picture = bare != nullptr ? bare : pictures->kept;
        frame.output = pictures->generated[0];
        frame.size = size;
        frame.format = format;
        frame.render = inputs.render;
        frame.jitter = inputs.jitter;
        frame.vectors_scale = inputs.vectors_scale;
        frame.planes = inputs.planes;
        frame.fov = inputs.fov;
        frame.frame_ms = frame_ms;
        frame.reset = reset;
        frame.position = axes[3];
        frame.up = axes[1];
        frame.right = axes[0];
        frame.forward = axes[2];
        frame.hudless = hudless.r;
        if (std::expected<void, std::string> r = context->generate(list, frame); !r) failure = std::move(r.error());
        if (!failure && bare != nullptr) {
          const std::span<ID3D12Resource* const> generated(pictures->generated.data(), 1);
          const std::expected<void, std::string> back =
              mvfg::interface_back(list, pictures->kept, bare, generated, size, format);
          if (!back && !st.interface_said.exchange(true, kRelaxed)) {
            say(2, std::format("DittoSR frame generation: the interface not put back ({})", back.error()));
          }
        }
      } else {
        const mvfg::Context& mv = std::get<2>(feature->of);
        mvfg::Frame frame;
        frame.depth = inputs.copies->depth;
        frame.vectors = inputs.copies->vectors;
        frame.picture = pictures->kept;
        frame.outputs = pictures->generated;
        frame.size = size;
        frame.format = format;
        frame.render = inputs.vectors_size;
        frame.vectors_scale = inputs.vectors_scale;
        frame.planes = inputs.planes;
        frame.depth_inverted = inputs.depth_inverted;
        frame.reset = reset;
        if (std::expected<void, std::string> r = mv.generate(list, frame); !r) failure = std::move(r.error());
      }
      std::vector<Transition> to_show;
      for (ID3D12Resource* g : pictures->generated) to_show.push_back(Transition{g, kUnordered, kPictureRest});
      some_barriers(list, to_show);
      if (hudless.r != nullptr) one_barrier(list, hudless.r, kNonPixel, kCopyDest);
    }
    one_barrier(list, pictures->kept, kNonPixel, kPictureRest);
  });
  // What the list names, until it has run.
  captures->pictures = pictures;
  captures->copies = inputs.copies;
  captures->feature = feature;
  if (!ran && st.draining.load(kRelaxed)) {
    captures->hudless = std::move(hudless);
    p.retained = std::move(captures);
    return aside(p, failed);
  }
  captures->hudless = Ref(hudless);
  p.retire(std::move(captures));
  if (made) {
    if (*made) {
      if (std::shared_ptr<Feature> old = std::exchange(p.feature, std::move(*made))) p.retire(std::move(old));
    } else {
      p.refused = want;
    }
  }
  if (!ran) {
    // Nothing of ours ran: the caller's copy shows the frame.
    give_up(generator, "a list of ours did not run", [] { return std::optional<std::string>(); });
    return aside(p, failed);
  }
  if (!feature || failure) {
    failed.fetch_add(1, kRelaxed);
    if (failure) {
      const std::string why = std::move(*failure);
      if (!st.error_said[index(generator)].exchange(true, kRelaxed)) {
        say(3, std::format("{} frame generation: {}; the frame is presented as it is (said once; counted)",
                           name(generator), why));
      }
      p.failures += 1;
      if (gives_up(p.failures)) {
        give_up(generator, failures_in_a_row(why), [generator] {
          const bool named = calls().model_folder_named && calls().model_folder_named();
          return to_try(generator, named, [] { return dlssg_version(); });
        });
      }
    }
    // The title's picture is in ours: shown from there, once.
    p.anew = true;
    p.earlier.reset();
    p.show(Shown{true, 0});
    return !st.draining.load(kRelaxed);
  }
  p.failures = 0;
  p.anew = false;
  p.earlier = view;
  st.resets.fetch_add(reset ? 1 : 0, kRelaxed);
  st.generated[index(generator)].fetch_add(each, kRelaxed);
  if (calls().frames_generated) calls().frames_generated();
  // The first generated frame now; the others and the title's own at even steps of its frame time.
  p.show(Shown{false, 0});
  if (st.draining.load(kRelaxed)) return aside(p, failed);
  // The steps start when the card has made that picture (pacer).
  if (pace_from_made()) {
    p.anchor = std::make_pair(p.sent, at);
  } else {
    p.anchor.reset();
  }
  const Nanos step = div_duration(p.interval, each + 1);
  for (u32 k = 1; k < each; ++k) p.waiting.emplace_back(at + step * k, Shown{false, k});
  p.waiting.emplace_back(at + step * each, Shown{true, 0});
  presenting.unlock();
  st.waiting.notify_one();
  return true;
}

}  // namespace larp::gpu::dlssfg
