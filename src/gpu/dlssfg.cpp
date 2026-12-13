// dlssfg.rs (larp-gpu 06c7b857), part 1: frame generation's pure side. See dlssfg.h.
#include "larp/gpu/dlssfg.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/dlss.h"

namespace larp::gpu::dlssfg {

DlssfgCalls real_dlssfg_calls() noexcept;  // dlssfg_win.cpp

#if !defined(_WIN32)
DlssfgCalls real_dlssfg_calls() noexcept { return {}; }  // nothing to call: the module runs on Windows only
#endif

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;
constexpr std::string_view kModule = "larp_gpu::dlssfg";

std::atomic<const DlssfgCalls*> g_calls{nullptr};
Once<bool> g_pace;
std::atomic<CameraSource> g_camera_source{nullptr};

const DlssfgCalls& calls() { return dlssfg_calls(); }

void say(int level, const std::string& text) {
  if (calls().log) {
    calls().log(level, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, kModule, text);
}

std::string text(std::string_view key) { return calls().i18n_text ? calls().i18n_text(key) : std::string(key); }

std::string format_key(std::string_view key, std::vector<std::string> args) {
  return calls().i18n_format ? calls().i18n_format(key, args) : std::string(key);
}

u32 effective_max_generated(u32 raw) {
  return calls().effective_max_generated ? calls().effective_max_generated(raw) : raw;
}

std::optional<std::string> env(const char* name) { return calls().env ? calls().env(name) : std::nullopt; }

// Rust's f32/f64 min and max: a NaN gives way to the other.
template <class T>
T rmin(T a, T b) noexcept {
  return std::fmin(a, b);
}
template <class T>
T rmax(T a, T b) noexcept {
  return std::fmax(a, b);
}

// Rust's `Duration / u32` on whole nanoseconds (seconds, their carry, then the nanoseconds).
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

using V3 = std::array<f64, 3>;
f64 dot(const V3& a, const V3& b) noexcept { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

}  // namespace

const DlssfgCalls& dlssfg_calls() noexcept {
  if (const DlssfgCalls* c = g_calls.load(std::memory_order_acquire)) return *c;
  static const DlssfgCalls* const real = new DlssfgCalls(real_dlssfg_calls());
  return *real;
}

void set_dlssfg_calls(const DlssfgCalls& c) noexcept {
  const DlssfgCalls r = real_dlssfg_calls();
  auto* t = new DlssfgCalls(c);  // kept for the program's life: a reader may hold the old one
#define LARP_DLSSFG_FILL(e) \
  if (t->e == nullptr) t->e = r.e;
  LARP_DLSSFG_FILL(effective_max_generated)
  LARP_DLSSFG_FILL(mfg_status_note)
  LARP_DLSSFG_FILL(slfg_status)
  LARP_DLSSFG_FILL(upscaler_on)
  LARP_DLSSFG_FILL(env)
  LARP_DLSSFG_FILL(i18n_text)
  LARP_DLSSFG_FILL(i18n_format)
  LARP_DLSSFG_FILL(dlssg_version)
  LARP_DLSSFG_FILL(log)
#undef LARP_DLSSFG_FILL
  g_calls.store(t, std::memory_order_release);
}

std::string_view name(Generator g) noexcept {
  switch (g) {
    case Generator::Dlss: return "DLSS";
    case Generator::Fsr: return "FSR";
    case Generator::Mvfg: return "MVFG";
    case Generator::Ditto: return "DittoSR";
  }
  return "DLSS";
}

std::string_view card_name(Generator g) noexcept {
  switch (g) {
    case Generator::Dlss: return "layer: DLSS frame generation";
    case Generator::Fsr: return "layer: FSR frame generation";
    case Generator::Mvfg: return "layer: MVFG frame generation";
    case Generator::Ditto: return "layer: DittoSR frame generation";
  }
  return "layer: DLSS frame generation";
}

ffx::Library library(Generator g) noexcept { return g == Generator::Ditto ? ffx::Library::Ditto : ffx::Library::Amd; }

namespace detail {
State& state() noexcept {
  static State* const s = new State();
  return *s;
}
void reset_for_tests() {
  State& s = state();
  for (usize g = 0; g < 4; ++g) {
    s.offered[g].reset_for_tests();
    s.gave_up[g].reset_for_tests();
  }
  s.fsr_versions.reset_for_tests();
  {
    std::lock_guard held(s.fsr_runs_lock);
    s.fsr_runs.reset();
  }
  g_pace.reset_for_tests();
  s.asked.store(0, kRelaxed);
  s.asked_generator.store(0, kRelaxed);
  s.generated_each.store(0, kRelaxed);
  s.running.store(0, kRelaxed);
  g_camera_source.store(nullptr, std::memory_order_release);
#if defined(_WIN32)
  reset_inputs_for_tests();  // part 2 (dlssfg_inputs.cpp)
  reset_streamline_for_tests();  // part 3e (dlssfg_streamline.cpp)
#endif
}
}  // namespace detail

std::string not_prepared(Generator generator) {
  std::optional<u32> upscaler;
  switch (generator) {
    case Generator::Dlss: upscaler = dlss::kDlss; break;
    case Generator::Fsr: upscaler = dlss::kFsr; break;
    case Generator::Ditto: upscaler = dlss::kDitto; break;
    case Generator::Mvfg: break;
  }
  const std::optional<std::string> why = upscaler ? dlss::why_missing(*upscaler) : std::nullopt;
  return no_upscaler(why ? std::optional<std::string_view>(*why) : std::nullopt);
}

std::string no_upscaler(std::optional<std::string_view> runtime) {
  if (runtime) {
    return std::format("its runtime is not there ({}), so the layer does not answer the title's upscaler", *runtime);
  }
  return std::string(kNoUpscaler);
}

bool can(Generator generator) {
  const detail::State& s = detail::state();
  const auto* offered = s.offered[index(generator)].get();
  return s.gave_up[index(generator)].get() == nullptr && offered != nullptr && offered->has_value();
}

std::expected<u32, std::string> offered_by(Generator generator) {
  detail::State& s = detail::state();
  if (const std::string* why = s.gave_up[index(generator)].get()) {
    return std::unexpected(std::format("given up for the rest of the run: {}", *why));
  }
  const auto* offered = s.offered[index(generator)].get();
  if (offered == nullptr) return std::unexpected(not_prepared(generator));
  if (!offered->has_value()) return std::unexpected(offered->error());
  const u32 raw = **offered;
  if (generator == Generator::Dlss) return std::clamp(effective_max_generated(raw), 1u, kMostGenerated);
  return raw;
}

Generator chosen() {
  switch (detail::state().asked_generator.load(kRelaxed)) {
    case 1: return Generator::Dlss;
    case 2: return Generator::Fsr;
    case 3: return Generator::Mvfg;
    case 4: return Generator::Ditto;
    default: break;
  }
  if (!can(Generator::Dlss) && can(Generator::Fsr)) return Generator::Fsr;
  return Generator::Dlss;
}

std::expected<std::pair<Generator, u32>, std::string> offered() {
  const Generator generator = chosen();
  auto by = offered_by(generator);
  if (by) return std::pair{generator, *by};
  const std::string& why = by.error();
  if (detail::state().asked_generator.load(kRelaxed) == 0) {
    const auto fsr_by = offered_by(Generator::Fsr);
    const std::string fsr = fsr_by ? std::string() : fsr_by.error();
    return std::unexpected(std::format("DLSS: {}; FSR: {}", why, fsr));
  }
  return std::unexpected(std::format("{}: {}", name(generator), why));
}

u32 ask(u32 count) {
  detail::state().asked.store(std::min(count, kMostGenerated), kRelaxed);
  return wanted().second;
}

void ask_generator(std::optional<u32> which) noexcept {
  const u32 n = which && *which >= 1 && *which <= 4 ? *which : 0;
  detail::state().asked_generator.store(n, kRelaxed);
}

std::string status() {
  const u32 asked_now = asked();
  if (asked_now == 0) return {};
  if (calls().slfg_status) {
    if (std::optional<std::string> said = calls().slfg_status()) return std::move(*said);
  }
  const auto found = offered();
  if (!found) return format_key("status.not_there", {found.error()});
  const auto [generator, most] = *found;
  // The layer's upscaler, whose dispatch gives the inputs.
  if (!(calls().upscaler_on && calls().upscaler_on())) return text("status.fg_needs_upscaler");
  const u32 count = std::min(asked_now, most);
  const std::optional<Generator> now_running = running();
  const u32 now_each = generated_each();
  std::string said;
  if (now_running != generator || now_each != count) {
    said = format_key("status.fg_next_present", {std::string(name(generator))});
  } else {
    const std::string c = std::to_string(count);
    const std::string c1 = std::to_string(count + 1);
    switch (generator) {
      case Generator::Dlss: said = format_key("status.fg_dlss_active", {c, c1}); break;
      case Generator::Fsr: {
        std::string v = fsr_version();
        said = format_key("status.fg_fsr_active", {c, c1, std::move(v)});
        break;
      }
      case Generator::Mvfg: said = format_key("status.fg_mvfg_active", {c, c1}); break;
      case Generator::Ditto: said = format_key("status.fg_ditto_active", {c, c1}); break;
    }
  }
  if (asked_now > most) {
    said.push_back(' ');
    said += format_key("status.fg_most", {std::to_string(most + 1)});
  }
  if (generator == Generator::Dlss && calls().mfg_status_note) {
    if (const std::optional<std::string> note = calls().mfg_status_note()) {
      said.push_back(' ');
      said += *note;
    }
  }
  return said;
}

std::string fsr_version() {
  detail::State& s = detail::state();
  {
    std::lock_guard held(s.fsr_runs_lock);
    if (s.fsr_runs) return *s.fsr_runs;
  }
  const auto* versions = s.fsr_versions.get();
  if (versions == nullptr || versions->empty()) return "?";
  return std::format("{} (offered)", versions->front());
}

u32 asked() noexcept { return detail::state().asked.load(kRelaxed); }

std::pair<Generator, u32> wanted() {
  const Generator generator = chosen();
  const auto by = offered_by(generator);
  if (by && can(generator)) return {generator, std::min(asked(), *by)};
  return {generator, 0};
}

u32 generated_each() noexcept { return detail::state().generated_each.load(kRelaxed); }

std::optional<Generator> running() noexcept {
  const u32 r = detail::state().running.load(kRelaxed);
  for (const Generator g : kAllGenerators) {
    if (static_cast<u32>(index(g)) + 1 == r) return g;
  }
  return std::nullopt;
}

u32 asked_count() noexcept { return asked(); }

void set_camera_source(CameraSource source) noexcept {
  CameraSource none = nullptr;
  g_camera_source.compare_exchange_strong(none, source, std::memory_order_acq_rel);
}

CameraSource camera_source() noexcept { return g_camera_source.load(std::memory_order_acquire); }

std::string_view models_place(bool folder_named) noexcept {
  return folder_named ? "the model folder LARP_DLSS_PATH" : "larp.exe's folder, as LARP_DLSS_PATH names no model folder";
}

std::optional<std::string> count_note(std::optional<u32> most, bool folder_named,
                                      const std::function<std::string()>& dlssg_version) {
  if (most) return std::nullopt;
  const std::string_view place = models_place(folder_named);
  const std::string version = dlssg_version();
  return std::format(
      "frame generation by DLSS: NGX reports no maximum number of generated frames (DLSSG.MultiFrameCountMax), so at "
      "most 1 is generated to each frame of the title (2x)\n  3x and 4x may need a newer nvngx_dlssg.dll in {}; {}",
      place, version);
}

std::optional<std::array<u16, 4>> file_version(std::span<const u8> file) {
  // The signature, then the structure's version.
  static constexpr std::array<u8, 8> kStart = {0xBD, 0x04, 0xEF, 0xFE, 0x00, 0x00, 0x01, 0x00};
  if (file.size() < kStart.size()) return std::nullopt;
  usize at = 0;
  for (;; ++at) {
    if (at + kStart.size() > file.size()) return std::nullopt;
    if (std::equal(kStart.begin(), kStart.end(), file.begin() + static_cast<std::ptrdiff_t>(at))) break;
  }
  const auto u32_at = [&](usize p) -> std::optional<u32> {
    if (p + 4 > file.size()) return std::nullopt;
    return static_cast<u32>(file[p]) | static_cast<u32>(file[p + 1]) << 8 | static_cast<u32>(file[p + 2]) << 16 |
           static_cast<u32>(file[p + 3]) << 24;
  };
  const std::optional<u32> most = u32_at(at + 8);
  if (!most) return std::nullopt;
  const std::optional<u32> least = u32_at(at + 12);
  if (!least) return std::nullopt;
  return std::array<u16, 4>{static_cast<u16>(*most >> 16), static_cast<u16>(*most), static_cast<u16>(*least >> 16),
                            static_cast<u16>(*least)};
}

std::string dlssg_version_said(std::optional<std::array<u16, 4>> loaded, std::optional<std::array<u16, 4>> in_folder) {
  const auto dotted = [](const std::array<u16, 4>& v) { return std::format("{}.{}.{}.{}", v[0], v[1], v[2], v[3]); };
  if (loaded) return std::format("the nvngx_dlssg.dll loaded is version {}", dotted(*loaded));
  if (in_folder) {
    return std::format("the nvngx_dlssg.dll in the model folder is version {}; NGX may have loaded another",
                       dotted(*in_folder));
  }
  return "no nvngx_dlssg.dll is loaded by that name or in the model folder: its version is not known";
}

std::string dlssg_version() {
  if (calls().dlssg_version) return calls().dlssg_version();
  return dlssg_version_said(std::nullopt, std::nullopt);
}

M4 mul(const M4& a, const M4& b) noexcept {
  M4 out{};
  for (usize i = 0; i < 4; ++i) {
    for (usize j = 0; j < 4; ++j) {
      // Rust's f64 Sum starts from -0.0.
      f64 sum = -0.0;
      for (usize k = 0; k < 4; ++k) sum += a[i][k] * b[k][j];
      out[i][j] = sum;
    }
  }
  return out;
}

F4 single(const M4& m) noexcept {
  F4 out{};
  for (usize i = 0; i < 4; ++i) {
    for (usize j = 0; j < 4; ++j) out[i][j] = static_cast<f32>(m[i][j]);
  }
  return out;
}

std::optional<View> View::of(const Camera& camera, const ViewInputs& inputs) {
  const auto& m = camera.matrix;
  const auto axis = [&](usize i) {
    return V3{static_cast<f64>(m[i][0]), static_cast<f64>(m[i][1]), static_cast<f64>(m[i][2])};
  };
  const V3 right = axis(0);
  const V3 up = axis(1);
  const V3 back = axis(2);
  const V3 at = axis(3);
  for (const V3& a : {right, up, back, at}) {
    for (const f64 v : a) {
      if (!std::isfinite(v)) return std::nullopt;
    }
  }
  const auto unit = [](const V3& a) { return std::abs(dot(a, a) - 1.0) < 0.02; };
  const auto square = [](const V3& a, const V3& b) { return std::abs(dot(a, b)) < 0.02; };
  if (!(unit(right) && unit(up) && unit(back) && square(right, up) && square(up, back) && square(back, right))) {
    return std::nullopt;
  }
  // Whichever way round the record has them.
  const f64 near = static_cast<f64>(rmin(camera.near_plane, camera.far_plane));
  const f64 far = static_cast<f64>(rmax(camera.near_plane, camera.far_plane));
  constexpr f64 kRadsPerDeg = std::numbers::pi / 180.0;
  const f64 fov = static_cast<f64>(camera.fov_degrees) * kRadsPerDeg;
  const f64 aspect = static_cast<f64>(camera.aspect);
  if (!(near > 0.0 && far > near && std::isfinite(far) && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0)) {
    return std::nullopt;
  }
  // Check the raw dispatch before min/max can hide a NaN or a relative
  // tolerance can accept infinity <= infinity. Streamline can still build
  // its own infinite-far projection without using this finite camera.
  if (!std::isfinite(inputs.planes[0]) || !std::isfinite(inputs.planes[1]) || !std::isfinite(inputs.fov))
    return std::nullopt;
  // The dispatch's planes and field of view come from this record.
  const f64 least = static_cast<f64>(rmin(inputs.planes[0], inputs.planes[1]));
  const f64 most = static_cast<f64>(rmax(inputs.planes[0], inputs.planes[1]));
  const auto close = [](f64 a, f64 b) { return std::abs(a - b) <= 1e-3 * rmax(std::abs(a), std::abs(b)); };
  if (!(close(near, least) && close(far, most) && close(fov, static_cast<f64>(inputs.fov)))) return std::nullopt;
  View v;
  v.to_world = M4{{{right[0], right[1], right[2], 0.0},
                   {up[0], up[1], up[2], 0.0},
                   {back[0], back[1], back[2], 0.0},
                   {at[0], at[1], at[2], 1.0}}};
  // The inverse of a rotation and a translation.
  v.from_world = M4{{{right[0], up[0], back[0], 0.0},
                     {right[1], up[1], back[1], 0.0},
                     {right[2], up[2], back[2], 0.0},
                     {-dot(at, right), -dot(at, up), -dot(at, back), 1.0}}};
  // The camera looks down its negative third axis; depth 0 at the near plane to 1 at the far one, or reversed.
  const f64 half = std::tan(fov / 2.0);
  const f64 sx = 1.0 / (half * aspect);
  const f64 sy = 1.0 / half;
  f64 a = 0;
  f64 b = 0;
  if (inputs.depth_inverted) {
    a = near / (far - near);
    b = near * far / (far - near);
  } else {
    a = far / (near - far);
    b = near * far / (near - far);
  }
  v.to_clip = M4{{{sx, 0.0, 0.0, 0.0}, {0.0, sy, 0.0, 0.0}, {0.0, 0.0, a, -1.0}, {0.0, 0.0, b, 0.0}}};
  v.from_clip =
      M4{{{1.0 / sx, 0.0, 0.0, 0.0}, {0.0, 1.0 / sy, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0 / b}, {0.0, 0.0, -1.0, a / b}}};
  v.near_plane = static_cast<f32>(near);
  v.far_plane = static_cast<f32>(far);
  v.fov = static_cast<f32>(fov);
  v.aspect = static_cast<f32>(aspect);
  return v;
}

M4 View::clip_to_clip_of(const View& other) const noexcept {
  return mul(mul(mul(from_clip, to_world), other.from_world), other.to_clip);
}

std::array<std::array<f32, 3>, 4> View::axes() const noexcept {
  // `x * sign` as the Rust's release build makes it: LLVM folds `x * -1.0` to a negation, so a NaN's sign flips
  // too (MSVC's multiply would keep it), and `x * 1.0` to x.
  const auto row = [&](usize i, f64 sign) {
    const auto at = [&](usize j) {
      const f64 v = to_world[i][j];
      return static_cast<f32>(sign < 0 ? -v : v);
    };
    return std::array<f32, 3>{at(0), at(1), at(2)};
  };
  return {row(0, 1.0), row(1, 1.0), row(2, -1.0), row(3, 1.0)};
}

std::vector<usize> ran_in_order(std::span<const u64> sent, u64 finished) {
  std::vector<std::pair<u64, usize>> ran;
  for (usize place = 0; place < sent.size(); ++place) {
    if (sent[place] != 0 && sent[place] <= finished) ran.emplace_back(sent[place], place);
  }
  std::sort(ran.begin(), ran.end());
  std::vector<usize> out;
  out.reserve(ran.size());
  for (const auto& r : ran) out.push_back(r.second);
  return out;
}

std::optional<std::pair<Shown, u64>> take_due(std::deque<std::pair<Instant, Shown>>& waiting, Instant now) {
  u64 skipped = 0;
  while (!waiting.empty()) {
    const auto [at, shown] = waiting.front();
    if (at > now) break;
    waiting.pop_front();
    if (shown.kept || waiting.empty() || waiting.front().first > now) return std::pair{shown, skipped};
    skipped += 1;
  }
  return std::nullopt;
}

std::string evaluation_failure(u32 result) {
  return std::format("an evaluation returned {}", dlss::result_text(result));
}

void give_up(Generator generator, std::string why, const std::function<std::optional<std::string>()>& to_try) {
  detail::State& s = detail::state();
  if (s.gave_up[index(generator)].set(why)) {
    const bool named = s.asked_generator.load(kRelaxed) != 0;
    const std::optional<std::string> what = to_try();
    say(3, give_up_line(generator, why, named,
                        what ? std::optional<std::string_view>(*what) : std::optional<std::string_view>()));
  }
}

std::string give_up_line(Generator generator, std::string_view why, bool named,
                         std::optional<std::string_view> to_try) {
  const std::string_view after =
      named ? "the title's frames are presented as they are" : "the other generator takes over where it can";
  const std::string what = to_try ? std::format("\n  to try: {}", *to_try) : std::string();
  return std::format("{} frame generation is off for the rest of the run: {}; {}{}", name(generator), why, after, what);
}

std::string failures_in_a_row(std::string_view why) {
  return std::format("{} generations failed in a row, the last: {}", kFailuresToGiveUp, why);
}

std::optional<std::string> to_try(Generator generator, bool folder_named,
                                  const std::function<std::string()>& dlssg_version) {
  if (generator != Generator::Dlss) return std::nullopt;
  const std::string_view place = models_place(folder_named);
  const std::string version = dlssg_version();
  return std::format(
      "another version of nvngx_dlssg.dll in {} ({}), or another generator: LARP_FRAME_GENERATOR=fsr, mvfg or ditto, "
      "or the layer's menu (with none named, FSR takes over where it can)",
      place, version);
}

bool pace_from_made() {
  return g_pace.get_or_init([] {
    const std::optional<std::string> v = env("LARP_FG_PACE_MADE");
    return !v || switches::detail::trimmed(*v) != "0";
  });
}

Nanos clamp_step(Nanos step) noexcept {
  return std::clamp(step, Nanos(std::chrono::milliseconds(4)), Nanos(std::chrono::milliseconds(160)));
}

Nanos anchor_wait_cap(Nanos interval, u32 each) noexcept {
  const Nanos slot = div_duration(interval, std::max(each, 1u) + 1);
  const Nanos margin = std::min(Nanos(std::chrono::milliseconds(1)), div_duration(slot, 4));
  return slot > margin ? slot - margin : Nanos(0);
}

std::optional<StreamlineProjection> StreamlineProjection::make(std::array<f32, 2> planes, f32 fov,
                                                               std::array<u32, 2> render, bool depth_inverted) {
  constexpr f32 kFarLimit = 1e30f;
  // The title can list the two planes in reverse order; the far-plane constant stays finite at infinity.
  const f32 near = rmin(planes[0], planes[1]);
  const f32 far = rmax(planes[0], planes[1]);
  if (std::isnan(planes[0]) || std::isnan(planes[1]) ||
      !(0.0f < near && near < rmin(far, kFarLimit) && 0.01f < fov && fov < 3.1f) || render[0] == 0 || render[1] == 0) {
    return std::nullopt;
  }
  // Left-handed perspective in Streamline's row-vector layout, worked out in f64.
  const f64 aspect = static_cast<f64>(render[0]) / static_cast<f64>(render[1]);
  const f64 y = 1.0 / std::tan(static_cast<f64>(fov) * 0.5);
  const f64 x = y / aspect;
  const f64 n = static_cast<f64>(near);
  const f64 f = static_cast<f64>(far);
  f64 a = 0;
  f64 b = 0;
  const bool infinite = far >= kFarLimit;
  if (!infinite && !depth_inverted) {
    a = f / (f - n);
    b = -n * f / (f - n);
  } else if (!infinite) {
    a = -n / (f - n);
    b = n * f / (f - n);
  } else if (!depth_inverted) {
    a = 1.0;
    b = -n;
  } else {
    a = 0.0;
    b = n;
  }
  StreamlineProjection p;
  p.to_clip = single(M4{{{x, 0.0, 0.0, 0.0}, {0.0, y, 0.0, 0.0}, {0.0, 0.0, a, 1.0}, {0.0, 0.0, b, 0.0}}});
  p.from_clip =
      single(M4{{{1.0 / x, 0.0, 0.0, 0.0}, {0.0, 1.0 / y, 0.0, 0.0}, {0.0, 0.0, 0.0, 1.0 / b}, {0.0, 0.0, 1.0, -a / b}}});
  for (const F4* m : {&p.to_clip, &p.from_clip}) {
    for (const auto& row : *m) {
      for (const f32 v : row) {
        if (!std::isfinite(v)) return std::nullopt;
      }
    }
  }
  p.near_plane = near;
  p.far_plane = rmin(far, kFarLimit);
  p.fov = fov;
  p.aspect = static_cast<f32>(aspect);
  return p;
}

}  // namespace larp::gpu::dlssfg
