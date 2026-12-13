// dlssfg.rs (rel-src 06c7b857), part 1: frame generation's pure side.
//
// Frame generation between the title's presented frames, by DLSS's (NGX), FSR's (AMD's runtime, fsrfg), the layer's
// own (mvfg) or DittoSR's (the FSR path on DittoSR's runtime). How many frames are generated to each of the title's
// (none, or one to five: 2x to 6x) and by which generator is asked for at any time (ask, ask_generator), within what
// the generator offers (offered); taken at the title's next present.
//
// Part 1 is what needs no card: the generators, what is asked and offered and why not, the menu's status line, the
// texts said of NGX's model and of a generator given up, the camera as the feature wants it (View), the order lists
// ran in, the pacer's due picture and steps, and Streamline's projection. Every call outside the module is a
// `DlssfgCalls` entry.
//
// Part 2 (dlssfg_inputs.cpp) is the frame's inputs: our copies of the depth and motion vectors the title hands its
// upscaler, made where the dispatch stands on the host list, and what the dispatch knows of the frame, kept by the
// title list it was recorded into until that list is submitted, then until a present takes it. The presenting side
// (part 3) comes later.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <expected>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/ffx.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/fsrfg.h"
#include "larp/gpu/mvfg.h"
#include "larp/gpu/object.h"
#include "larp/gpu/slfg_abi.h"

struct ID3D12Resource;
struct D3D12_RESOURCE_DESC;
struct ID3D12CommandAllocator;
struct ID3D12GraphicsCommandList;

namespace larp::gpu::dlss {
struct Ngx;
}  // namespace larp::gpu::dlss

namespace larp::gpu::dlssfg {

// NVSDK_NGX_Feature_FrameGeneration.
inline constexpr i32 kNgxFeatureFrameGeneration = 11;
// The most frames generated to one of the title's (a 6x rate).
inline constexpr u32 kMostGenerated = 5;
// The states our input copies, our pictures and our copies of the planes over the picture rest in between lists.
inline constexpr i32 kInputRest = 0x40;     // D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
inline constexpr i32 kPictureRest = 0x880;  // COPY_SOURCE | PIXEL_SHADER_RESOURCE
inline constexpr i32 kOverRest = 0x80;      // PIXEL_SHADER_RESOURCE
// Evaluations that fail in a row before a generator is given up for the run.
inline constexpr u32 kFailuresToGiveUp = 8;
// The frames FSR generates to one of the title's.
inline constexpr u32 kFsrMost = 1;

// What generates the frames.
enum class Generator : u8 { Dlss = 0, Fsr = 1, Mvfg = 2, Ditto = 3 };
inline constexpr std::array<Generator, 4> kAllGenerators = {Generator::Dlss, Generator::Fsr, Generator::Mvfg,
                                                            Generator::Ditto};
[[nodiscard]] constexpr usize index(Generator g) noexcept { return static_cast<usize>(g); }
[[nodiscard]] std::string_view name(Generator g) noexcept;
// What the card's time in its generation goes under (cardzones).
[[nodiscard]] std::string_view card_name(Generator g) noexcept;
// The FidelityFX runtime of a generator on the FSR path.
[[nodiscard]] ffx::Library library(Generator g) noexcept;

inline constexpr std::string_view kNoUpscaler =
    "the layer does not answer the title's upscaler, and the frame's depth and motion vectors come from its dispatch";
inline constexpr std::string_view kNoCameraHook = "no hook for this build (the title's viewport records): no camera";

// One barrier of a ResourceBarrier call: host::transition of `resource` from `before` to `after`.
struct Transition {
  ID3D12Resource* resource = nullptr;
  i32 before = 0;
  i32 after = 0;
};

using PlaneOver = std::pair<ID3D12Resource*, i32>;  // a title plane's texture and the format it is read in

// NotSubmitted permits immediate reuse. Tracked requires the indicated fence value.
// Uncertain means ExecuteCommandLists ran but the following Signal failed.
enum class Submission : u8 { NotSubmitted, Tracked, Uncertain };
struct RunResult {
  Submission state = Submission::NotSubmitted;
  std::string error;  // Only needed before execution.
  i32 signal_hr = 0;
  bool clock_failed = false;  // The timing clock is independent of the presentation fence.
};

struct DlssfgCalls {
  // mfg::effective_max_generated. Unset: the raw count.
  u32 (*effective_max_generated)(u32 raw) = nullptr;
  // mfg::status_note. Unset: none.
  std::optional<std::string> (*mfg_status_note)() = nullptr;
  // slfg::status (Streamline's own words). Unset: none (slfg.rs not ported).
  std::optional<std::string> (*slfg_status)() = nullptr;
  // dlss::on. Unset: false.
  bool (*upscaler_on)() = nullptr;
  // std::env::var(name) (nullopt: unset or not Unicode). Unset: nullopt.
  std::optional<std::string> (*env)(const char* name) = nullptr;
  // larp_core::i18n::text / format. Unset: the key.
  std::string (*i18n_text)(std::string_view key) = nullptr;
  std::string (*i18n_format)(std::string_view key, std::span<const std::string> args) = nullptr;
  // dlssg_version(): what is said of the version of nvngx_dlssg.dll loaded, else of the model folder's. Unset: the
  // words for neither.
  std::string (*dlssg_version)() = nullptr;
  // The module's lines: level 0 debug, 1 info, 2 warn, 3 error. Unset: core log.
  void (*log)(int level, const std::string& text) = nullptr;
  // --- part 2, the inputs ---
  // slfg::live (Streamline's frame generation runs). Unset: false (slfg.rs not ported).
  bool (*slfg_live)() = nullptr;
  // resource::host_resource (null: none). Unset: none.
  ID3D12Resource* (*host_resource)(object::This resource) = nullptr;
  // ID3D12Resource::GetDesc into `out`. Unset: a zeroed description.
  void (*desc)(ID3D12Resource* texture, D3D12_RESOURCE_DESC* out) = nullptr;
  // host::host()'s device's CreateCommittedResource on the default heap, no heap flags, no clear value: nullopt
  // without a host; the windows crate's Error text where it fails; else what it made (null: none). Unset: no host.
  std::optional<std::expected<ID3D12Resource*, std::string>> (*create_texture)(const D3D12_RESOURCE_DESC* desc,
                                                                               i32 state) = nullptr;
  // A texture create_texture made: hostmem::committed(Pool::FrameGen, the default heap, it), then
  // residency::set_resource(the host's device, it, Priority::Critical). Unset: nothing.
  void (*texture_made)(ID3D12Resource* texture) = nullptr;
  // Release of a texture of ours. Unset: nothing.
  void (*release)(ID3D12Resource* texture) = nullptr;
  // list::uses(list, resource, state). Unset: nothing.
  void (*uses)(const list::HostList* list, object::This resource, u32 state) = nullptr;
  // cardzones::own(*list, name). Unset: nothing.
  void (*cardzones_own)(const list::HostList* list, const char* name) = nullptr;
  // One ResourceBarrier on the list's command list: host::transition of `a`, then of `b`, from `before` to `after`.
  // Unset: nothing.
  void (*transitions)(const list::HostList* list, ID3D12Resource* a, ID3D12Resource* b, i32 before,
                      i32 after) = nullptr;
  // CopyResource(to, from) on the list's command list. Unset: nothing.
  void (*copy_resource)(const list::HostList* list, ID3D12Resource* to, ID3D12Resource* from) = nullptr;
  // list.hold(thing): kept until the list has run. Unset: let go at once.
  void (*hold)(const list::HostList* list, std::shared_ptr<void> thing) = nullptr;
  // --- part 3a, prepare ---
  // dlss::ngx(): NGX once dlss::prepare made it ready (null: not ready). Unset: not ready.
  const dlss::Ngx* (*ngx)() = nullptr;
  // dlss::model_folder() names a folder. Unset: none.
  bool (*model_folder_named)() = nullptr;
  // mfg::try_unlock_loaded_providers. Unset: nothing.
  void (*unlock_loaded_providers)() = nullptr;
  // ffx::prepare(library): its line, or why the runtime is not there. Unset: "not loaded".
  std::expected<std::string, std::string> (*ffx_prepare)(ffx::Library library) = nullptr;
  // ffx::versions(library, create_desc_type): the ids and names it has. Unset: none.
  std::vector<std::pair<u64, std::string>> (*ffx_versions)(ffx::Library library, u64 create_desc_type) = nullptr;
  // --- part 3b, the feature ---
  // host::log_video_memory of the host's adapter, if there is a host. Unset: nothing.
  void (*log_video_memory)(const char* when) = nullptr;
  // fsrfg::Context::make. Unset: fsrfg::Context::make itself.
  std::expected<fsrfg::Context, std::string> (*fsrfg_make)(ffx::Library library, std::array<u32, 2> size, i32 format,
                                                        std::array<u32, 2> render, u32 flags) = nullptr;
  // mvfg::Context::make. Unset: mvfg::Context::make itself.
  std::expected<mvfg::Context, std::string> (*mvfg_make)(std::array<u32, 2> size, i32 format,
                                                      std::array<u32, 2> render) = nullptr;
  // IUnknown::Release of an object of ours (OwnList's allocator and list). Unset: nothing.
  void (*release_object)(void* object) = nullptr;
  // --- part 3c, presenting ---
  // The host's device's CreateFence(0, NONE): an ID3D12Fence (null: no host, or refused). Unset: none.
  void* (*create_fence)() = nullptr;
  // ID3D12Fence::GetCompletedValue. Unset: u64's most (every value reached).
  u64 (*fence_completed)(void* fence) = nullptr;
  // IUnknown::AddRef (the swap chain a Presenting keeps). Unset: nothing.
  void (*add_ref_object)(void* object) = nullptr;
  // The host's device's CreateCommandAllocator(DIRECT) and CreateCommandList(0, DIRECT, allocator, none); a list's
  // Close, an allocator's Reset, a list's Reset(allocator, none): the windows crate's Error text where they fail.
  // Unset: kNoHostDevice.
  std::expected<ID3D12CommandAllocator*, std::string> (*create_allocator)() = nullptr;
  std::expected<ID3D12GraphicsCommandList*, std::string> (*create_list)(ID3D12CommandAllocator* allocator) = nullptr;
  std::expected<void, std::string> (*close_list)(ID3D12GraphicsCommandList* list) = nullptr;
  std::expected<void, std::string> (*reset_allocator)(ID3D12CommandAllocator* allocator) = nullptr;
  std::expected<void, std::string> (*reset_list)(ID3D12GraphicsCommandList* list,
                                                 ID3D12CommandAllocator* allocator) = nullptr;
  // Host::run_own: the closed list on the graphics queue behind everything sent to it, `fence` signalled `value`
  // behind it (the Rust's card_sent of the graphics queue is host's: host-21). Unset: kNoHostDevice.
  RunResult (*run_own)(ID3D12GraphicsCommandList* list, void* fence, u64 value) = nullptr;
  // Hold the title's copy sources for the independent presentation fence.
  std::shared_ptr<void> (*hold_sources)(ID3D12Resource* shown, std::span<const PlaneOver> planes) = nullptr;
  // A failed run_own can follow ExecuteCommandLists. Only a queue signal may be retried.
  bool (*signal_only)(void* fence, u64 value) = nullptr;
  bool (*device_removed)() = nullptr;
  // The swap chain's current buffer (GetCurrentBackBufferIndex, GetBuffer), a reference (let go through release).
  // Unset: kNoHostDevice.
  std::expected<ID3D12Resource*, std::string> (*back_buffer)(void* swap_chain) = nullptr;
  // One ResourceBarrier on `list`: host::transition of `resource`. Unset: nothing.
  void (*barrier)(ID3D12GraphicsCommandList* list, ID3D12Resource* resource, i32 before, i32 after) = nullptr;
  // CopyResource(to, from) on `list`. Unset: nothing.
  void (*copy_whole)(ID3D12GraphicsCommandList* list, ID3D12Resource* to, ID3D12Resource* from) = nullptr;
  // planes::exposure_active; planes::aspect_viewport(size) gives one; planes::record on the host's device.
  // Unset: false, false, nothing.
  bool (*exposure_active)() = nullptr;
  bool (*aspect_viewport)(std::array<u32, 2> size) = nullptr;
  void (*planes_record)(ID3D12GraphicsCommandList* list, ID3D12Resource* back, std::array<u32, 2> size, i32 format,
                        ID3D12Resource* plane, i32 viewed, bool blend) = nullptr;
  // overlay::shown; overlay::record on the host's device: what its copies read, kept until the list has run (null:
  // nothing recorded). Unset: false, null.
  bool (*overlay_shown)() = nullptr;
  std::shared_ptr<void> (*overlay_record)(ID3D12GraphicsCommandList* list, ID3D12Resource* back, i32 format,
                                          u32 width, u32 height) = nullptr;
  // IDXGISwapChain::Present(0, flags): its HRESULT. Unset: 0.
  i32 (*present)(void* swap_chain, u32 flags) = nullptr;
  // host::presented (host_present.h). Unset: nothing.
  void (*presented)(i32 result) = nullptr;
  // cardzones::times; OwnerLanded's begin, close, not_sent and landed on `zones`. Unset: cardzones' own.
  bool (*card_times)() = nullptr;
  void (*zones_begin)(cardzones::OwnerLanded& zones, ID3D12GraphicsCommandList* list, const char* name) = nullptr;
  void (*zones_close)(cardzones::OwnerLanded& zones, ID3D12GraphicsCommandList* list) = nullptr;
  void (*zones_not_sent)(cardzones::OwnerLanded& zones) = nullptr;
  void (*zones_landed)(cardzones::OwnerLanded& zones) = nullptr;
  // The clock and a sleep (Presenting::wait's bound). Unset: steady_clock::now, std::this_thread::sleep_for.
  std::chrono::steady_clock::time_point (*now)() = nullptr;
  void (*sleep)(std::chrono::nanoseconds d) = nullptr;
  // --- part 3d1, the switch and the pacer ---
  // Starts the pacer's thread (pacer_thread), named larp-frame-pacer; called once. Unset: nothing (tests and the
  // refdiff never start a thread).
  void (*start_pacer)() = nullptr;
  // host::frame_thread, first on the pacer's thread. Unset: nothing.
  void (*frame_thread)() = nullptr;
  // Whether there is a host (host::host()). Unset: false.
  bool (*has_host)() = nullptr;
  // --- part 3d2, the present ---
  // hudless::presented: the colour without the interface of the frame whose host texture is `shown` (a reference
  // the caller owns, let go through release_object; null: none). Unset: none.
  ID3D12Resource* (*hudless_presented)(ID3D12Resource* shown) = nullptr;
  // barriers::bracket and barriers::record_textures. Unset: no barriers, nothing.
  std::pair<std::vector<barriers::Texture>, std::vector<barriers::Texture>> (*bracket)(
      const resource::HostTexture& texture, u32 access) = nullptr;
  void (*record_textures)(ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> textures) = nullptr;
  // One ResourceBarrier on `list` of every barrier of `b`. Unset: nothing.
  void (*barriers)(ID3D12GraphicsCommandList* list, std::span<const Transition> b) = nullptr;
  // OwnerLanded::mark on `zones`. Unset: cardzones' own.
  void (*zones_mark)(cardzones::OwnerLanded& zones, ID3D12GraphicsCommandList* list, const char* name) = nullptr;
  // host::frames_generated (host_present.h). Unset: nothing.
  void (*frames_generated)() = nullptr;
};
// The calls in use: those set, the rest the real ones (dlssfg_win.cpp).
[[nodiscard]] const DlssfgCalls& dlssfg_calls() noexcept;
// Null entries are filled with the real ones.
void set_dlssfg_calls(const DlssfgCalls& calls) noexcept;

// std's OnceLock: set once, read without a lock.
template <class T>
class Once {
 public:
  Once() = default;
  Once(const Once&) = delete;
  Once& operator=(const Once&) = delete;
  ~Once() { delete p_.load(std::memory_order_acquire); }
  [[nodiscard]] const T* get() const noexcept { return p_.load(std::memory_order_acquire); }
  // Whether this call set it (else `v` is dropped).
  bool set(T v) {
    T* fresh = new T(std::move(v));
    T* none = nullptr;
    if (p_.compare_exchange_strong(none, fresh, std::memory_order_acq_rel)) return true;
    delete fresh;
    return false;
  }
  template <class F>
  const T& get_or_init(F&& f) {
    if (const T* v = get()) return *v;
    std::lock_guard held(init_);
    if (const T* v = get()) return *v;
    set(f());
    return *get();
  }
  // Tests and the refdiff only: no reader may hold it.
  void reset_for_tests() { delete p_.exchange(nullptr, std::memory_order_acq_rel); }

 private:
  std::atomic<T*> p_{nullptr};
  std::mutex init_;
};

// Neo's patches/rust/common/0007 (#4191): why `generator` has no answer of prepare's. Where its own runtime is not
// there (dlss::why_missing of its upscaler: no fsr\ or dlss\ folder, as with an UPDATE package extracted alone),
// that is said, as what the player can mend; else kNoUpscaler.
[[nodiscard]] std::string not_prepared(Generator generator);
// not_prepared's words, by why the generator's runtime is not there.
[[nodiscard]] std::string no_upscaler(std::optional<std::string_view> runtime);
// `generator` can generate in this run.
[[nodiscard]] bool can(Generator generator);
// The most frames `generator` can generate to one of the title's, or why it cannot in this run.
[[nodiscard]] std::expected<u32, std::string> offered_by(Generator generator);
// The generator ask_generator named; unless it named one, DLSS where it can generate, else FSR where it can.
[[nodiscard]] Generator chosen();
// The generator that generates when frames are asked for and the most it can generate to one of the title's; or why
// there is no frame generation in this run.
[[nodiscard]] std::expected<std::pair<Generator, u32>, std::string> offered();
// Asks for `count` frames generated to each of the title's (0: off), from any thread; taken at the next present.
// What will be generated: `count` within what offered() says, 0 where it offers none.
u32 ask(u32 count);
// Asks for a generator (1 DLSS, 2 FSR, 3 MVFG, 4 DittoSR; nullopt or another number: the default).
void ask_generator(std::optional<u32> which) noexcept;
// The settings menu's line: how frame generation stands (empty while none is asked for).
[[nodiscard]] std::string status();
// The version of FSR frame generation that runs, else the newest offered, else "?".
[[nodiscard]] std::string fsr_version();
// What was asked for.
[[nodiscard]] u32 asked() noexcept;
// The generator asked for, and the count asked for within what it offers.
[[nodiscard]] std::pair<Generator, u32> wanted();
// The frames generated to each of the title's now (0: off), and the generator that generates now.
[[nodiscard]] u32 generated_each() noexcept;
[[nodiscard]] std::optional<Generator> running() noexcept;
// For Streamline's frame generation: the frames asked for (0 off, up to five).
[[nodiscard]] u32 asked_count() noexcept;

// ---- Part 3a (dlssfg.rs 384-465, 710-744; dlssfg_prepare.cpp): each generator asked whether it is there.

// mvfg.rs's MOST: the frames the layer's own generator makes to one of the title's.
inline constexpr u32 kMvfgMost = 5;
// Asks each generator whether it is there and keeps the answers for offered(): NGX, once dlss::prepare made it
// ready (its capability map: available, driver, most generated), AMD's runtime and its frame generation versions
// (kept for fsr_version), DittoSR's runtime, the layer's own; each needs the camera hook. The lines to print:
// each generator's answer, and what frame generation starts with.
std::vector<std::string> prepare();

// The title's camera for the frame it is drawing: its camera matrix (rows right, up, back and position in the world)
// and its projection's near and far distance, vertical field of view in degrees and aspect.
struct Camera {
  std::array<std::array<f32, 4>, 4> matrix{};
  f32 near_plane = 0;
  f32 far_plane = 0;
  f32 fov_degrees = 0;
  f32 aspect = 0;
};
using CameraSource = std::optional<Camera> (*)();
// What reads the title's camera on the thread that records its upscaler dispatch (the first set is kept).
void set_camera_source(CameraSource source) noexcept;
[[nodiscard]] CameraSource camera_source() noexcept;

// Where NGX looks for nvngx_dlssg.dll, as a message says it.
[[nodiscard]] std::string_view models_place(bool folder_named) noexcept;
// What is said where NGX reports no maximum of generated frames (none where it reports one); `dlssg_version` is
// asked only for the note.
[[nodiscard]] std::optional<std::string> count_note(std::optional<u32> most, bool folder_named,
                                                    const std::function<std::string()>& dlssg_version);
// A program file's version from its VS_FIXEDFILEINFO (signature, structure version 1.0).
[[nodiscard]] std::optional<std::array<u16, 4>> file_version(std::span<const u8> file);
// What a message says of nvngx_dlssg.dll's version: the loaded file's, else the model folder's.
[[nodiscard]] std::string dlssg_version_said(std::optional<std::array<u16, 4>> loaded,
                                             std::optional<std::array<u16, 4>> in_folder);
// dlssg_version_said of this process and its model folder (DlssfgCalls::dlssg_version).
[[nodiscard]] std::string dlssg_version();

using M4 = std::array<std::array<f64, 4>, 4>;
using F4 = std::array<std::array<f32, 4>, 4>;
[[nodiscard]] M4 mul(const M4& a, const M4& b) noexcept;
[[nodiscard]] F4 single(const M4& m) noexcept;

// What View::of reads of the dispatch's inputs.
struct ViewInputs {
  std::array<f32, 2> planes{};
  f32 fov = 0;
  bool depth_inverted = false;
};
// A camera as the feature wants it (rows are vectors; translation in the fourth row).
struct View {
  M4 to_world{};
  M4 from_world{};
  M4 to_clip{};
  M4 from_clip{};
  f32 near_plane = 0;
  f32 far_plane = 0;
  f32 fov = 0;  // radians
  f32 aspect = 0;
  // From the title's camera, if it is one: finite, axes of length one at right angles, projection the dispatch's.
  [[nodiscard]] static std::optional<View> of(const Camera& camera, const ViewInputs& inputs);
  // This camera's clip space to `other`'s.
  [[nodiscard]] M4 clip_to_clip_of(const View& other) const noexcept;
  // Its right, up and forward axes and its position.
  [[nodiscard]] std::array<std::array<f32, 3>, 4> axes() const noexcept;
};

// What the card's time goes under in the list that generates (before it) and in a list that shows a picture.
inline constexpr std::string_view kCardKept = "layer: frame generation's copies of the title's picture";
inline constexpr std::string_view kCardShown = "layer: frame generation's pictures into the window";

// Of lists whose last runs our fence was signalled `sent` behind (0: never run), the places of those that have run
// by `finished`, in the order they ran.
[[nodiscard]] std::vector<usize> ran_in_order(std::span<const u64> sent, u64 finished);

// One of our pictures to show: a generated one (its place) or the title's kept one.
struct Shown {
  bool kept = false;
  usize generated = 0;
  friend bool operator==(const Shown&, const Shown&) = default;
};
using Instant = std::chrono::steady_clock::time_point;
// A late pacer keeps the newest picture due, never skipping the title's own; with the pictures skipped.
[[nodiscard]] std::optional<std::pair<Shown, u64>> take_due(std::deque<std::pair<Instant, Shown>>& waiting,
                                                            Instant now);

// Why a generation failed where NGX's evaluation returned `result`.
[[nodiscard]] std::string evaluation_failure(u32 result);
// Only CreateFeature's FeatureNotSupported is a refusal of this NGX session.
// FeatureNotFound describes a handle. Other sizes or formats may still work.
[[nodiscard]] constexpr bool unsupported_creation(u32 result) noexcept { return result == 0xBAD0'0001u; }
// `generator` goes off at the next present and stays off; `to_try` is asked only by the call that gives it up.
void give_up(Generator generator, std::string why, const std::function<std::optional<std::string>()>& to_try);
[[nodiscard]] std::string give_up_line(Generator generator, std::string_view why, bool named,
                                       std::optional<std::string_view> to_try);
[[nodiscard]] constexpr bool gives_up(u32 failures) noexcept { return failures >= kFailuresToGiveUp; }
[[nodiscard]] std::string failures_in_a_row(std::string_view why);
[[nodiscard]] std::optional<std::string> to_try(Generator generator, bool folder_named,
                                                const std::function<std::string()>& dlssg_version);

// Durations as Rust's Duration: whole nanoseconds.
using Nanos = std::chrono::nanoseconds;
// LARP_FG_PACE_MADE: the steps start when the card made the first picture (on unless `0`; read once).
[[nodiscard]] bool pace_from_made();
// A measured title frame step clamped to 4..160 ms.
[[nodiscard]] Nanos clamp_step(Nanos step) noexcept;
// The pacer's anchor shift budget: interval / (each + 1) less a margin of min(1 ms, a quarter of that).
[[nodiscard]] Nanos anchor_wait_cap(Nanos interval, u32 each) noexcept;

// Streamline's projection (row vectors, left-handed), or none where the planes, field of view or size cannot make one.
struct StreamlineProjection {
  F4 to_clip{};
  F4 from_clip{};
  f32 near_plane = 0;
  f32 far_plane = 0;
  f32 fov = 0;
  f32 aspect = 0;
  [[nodiscard]] static std::optional<StreamlineProjection> make(std::array<f32, 2> planes, f32 fov,
                                                                std::array<u32, 2> render, bool depth_inverted);
};

// ---- Part 2 (dlssfg.rs 746-983): the frame's inputs, from the title's upscaler dispatch to its present.

// What the layer's answer to the title's upscaler dispatch (DLSS's or FSR's) knows of the frame.
using Dispatched = fsr::Dispatched;

// A texture's width, height and format (DXGI_FORMAT).
struct TextureKey {
  u64 width = 0;
  u32 height = 0;
  i32 format = 0;
  friend bool operator==(const TextureKey&, const TextureKey&) = default;
};

// Our copies of a frame's depth and motion vectors, owned (released with the last share, depth first). Whoever names
// them in a list holds a share until the list has run.
struct InputCopies {
  ID3D12Resource* depth = nullptr;
  ID3D12Resource* vectors = nullptr;
  // Width, height and format of the title's two textures.
  std::array<TextureKey, 2> made_for{};
  InputCopies() = default;
  InputCopies(const InputCopies&) = delete;
  InputCopies& operator=(const InputCopies&) = delete;
  ~InputCopies();
};

// A frame's inputs, from its dispatch to its present.
struct Inputs {
  std::shared_ptr<InputCopies> copies;
  std::array<u32, 2> render{};
  // The part of the motion vector texture the frame uses.
  std::array<u32, 2> vectors_size{};
  std::array<f32, 2> vectors_scale{};
  std::array<f32, 2> jitter{};
  bool reset = false;
  std::array<f32, 2> planes{};
  f32 fov = 0;
  bool depth_inverted = false;
  bool vectors_jittered = false;
  bool vectors_at_output = false;
  std::optional<Camera> camera;
  // Depth and motion can have different active areas. Each must fit its own copy.
  [[nodiscard]] bool valid_sampling_inputs() const noexcept;
  // What View::of reads of them.
  [[nodiscard]] ViewInputs view_inputs() const noexcept { return ViewInputs{planes, fov, depth_inverted}; }
};

// What the card's time in dispatched's copies goes under (cardzones).
inline constexpr const char* kCardInputs = "layer: frame generation's copies of depth and motion vectors";

// A texture of ours like `desc`, in `state` (D3D12_RESOURCE_STATES): committed, counted in hostmem's frame generation
// pool, resident first; owned by the caller. Null: no host, or refused (said once).
[[nodiscard]] ID3D12Resource* texture(const D3D12_RESOURCE_DESC& desc, i32 state);
// The title's upscaler dispatch was answered on `list`, the host side of `title_list`: the frame's depth and motion
// vectors are copied where the dispatch stands, and its camera is read (FsrCalls::dlssfg_dispatched's signature).
void dispatched(const list::HostList* list, object::This title_list, const Dispatched& d);
// The entry of `list`, taken out of `pending` (the first; nullopt: none).
template <class T>
std::optional<T> take_pending(std::vector<std::pair<usize, T>>& pending, usize list) {
  for (auto it = pending.begin(); it != pending.end(); ++it) {
    if (it->first == list) {
      std::optional<T> taken(std::move(it->second));
      pending.erase(it);
      return taken;
    }
  }
  return std::nullopt;
}
// The title discards this recording on list reset or destruction. Inputs already submitted still belong to the
// upcoming present.
void discard_recording(object::This list);
// The title submits `lists`, in this order, on the thread that presents.
void submitted(std::span<const object::This> lists);
// Fills ListHooks::dlssfg_discard_recording, QueueHooks::dlssfg_submitted and HudlessHooks::dlssfg_texture (each table
// read, only that entry set).
void install_inputs() noexcept;
// Every entry of the other modules that leads into frame generation (the Rust's direct calls; each table read,
// only dlssfg's entries set): install_inputs()'s, HudlessHooks::dlssfg_generated_each, PresentHooks::dlssfg_running/
// dlssfg_generated_each/dlssfg_asked_count, NgxCalls and FsrCalls dlssfg_dispatched, ShowCalls dlssfg_before_resize/
// dlssfg_present, SlfgCalls asked_count/for_streamline (dlssfg_install.cpp). Called once at the switch-on.
void install();

// ---- Part 3b (dlssfg.rs 1099-1182, 1536-1748; dlssfg_feature.cpp): the generators' features, their making and
// NGX's evaluation.

// A list of ours and its allocator, our fence's value behind its last run, and that run's marks for the card's
// time. Holds a reference to each (let go through DlssfgCalls::release_object: the allocator, then the list).
struct OwnList {
  ID3D12CommandAllocator* allocator = nullptr;
  ID3D12GraphicsCommandList* list = nullptr;
  u64 sent = 0;
  // Its marks (cardzones' OwnerLanded holds a lock: kept apart so that the list moves).
  std::unique_ptr<cardzones::OwnerLanded> zones = std::make_unique<cardzones::OwnerLanded>();
  OwnList() = default;
  OwnList(OwnList&& o) noexcept;
  OwnList& operator=(OwnList&& o) noexcept;
  OwnList(const OwnList&) = delete;
  OwnList& operator=(const OwnList&) = delete;
  ~OwnList();
};

// A picture's width, height and format (DXGI_FORMAT).
struct PictureKey {
  u32 width = 0;
  u32 height = 0;
  i32 format = 0;
  friend bool operator==(const PictureKey&, const PictureKey&) = default;
};

// The pictures of ours a frame goes through: the title's own, kept until it is shown, and the generated ones; and
// our copies of the planes the title lays over its picture, each with the format it is read in. Holds a reference
// to each (let go through DlssfgCalls::release: kept, the generated in order, the planes in order).
struct Pictures {
  ID3D12Resource* kept = nullptr;
  std::vector<ID3D12Resource*> generated;
  std::vector<std::pair<ID3D12Resource*, i32>> over;
  PictureKey made_for;
  // Width, height and format of each of the title's planes over it.
  std::vector<TextureKey> over_for;
  Pictures() = default;
  Pictures(Pictures&& o) noexcept;
  Pictures& operator=(Pictures&& o) noexcept;
  Pictures(const Pictures&) = delete;
  Pictures& operator=(const Pictures&) = delete;
  ~Pictures();

 private:
  void let_go() noexcept;
};

// What a generator's feature is made for: one is made again when any of it changes.
struct Made {
  Generator generator = Generator::Dlss;
  // The pictures' width, height and format.
  PictureKey picture;
  std::array<u32, 2> render{};
  // FSR's creation flags (fsrfg.rs's flags); 0 for DLSS.
  u32 flags = 0;
  friend bool operator==(const Made&, const Made&) = default;
};

// NGX's feature and the map it is evaluated with. Let go: the feature released and its map destroyed under
// dlss::lock (every list of ours that evaluated it must have run).
struct NgxFeature {
  usize handle = 0;
  usize params = 0;
  NgxFeature(usize handle, usize params) noexcept;
  NgxFeature(NgxFeature&& o) noexcept;
  NgxFeature& operator=(NgxFeature&& o) noexcept;
  NgxFeature(const NgxFeature&) = delete;
  NgxFeature& operator=(const NgxFeature&) = delete;
  ~NgxFeature();

 private:
  void let_go() noexcept;
  bool owned_ = false;
};

// A generator's feature: NGX's, or a context of FSR's (or DittoSR's) or MVFG's.
using Of = std::variant<NgxFeature, fsrfg::Context, mvfg::Context>;
struct Feature {
  Of of;
  Made made_for;
};

// Makes the feature `made` names (NGX's on `list`): the system's video memory said around it; none (said) where it
// could not be made.
[[nodiscard]] std::optional<Feature> make_feature(ID3D12GraphicsCommandList* list, const Made& made);
// Makes NGX's feature on `list` for pictures of `picture` and inputs of `render`.
[[nodiscard]] std::optional<NgxFeature> make_ngx(ID3D12GraphicsCommandList* list, PictureKey picture,
                                                 std::array<u32, 2> render);

// What one of NGX's evaluations is told, besides its index.
struct Evaluation {
  const NgxFeature* feature = nullptr;
  const Pictures* pictures = nullptr;
  const Inputs* inputs = nullptr;
  const View* view = nullptr;
  F4 clip_to_earlier{};
  F4 earlier_to_clip{};
  bool reset = false;
  u32 count = 0;
  // The colour without the interface (hudless), read as DLSSG.HUDLess; null: the input stays empty.
  ID3D12Resource* hudless = nullptr;
};
// Evaluates NGX's generated frame `index` (from 1) on `list`; the result code (0xBAD00000: NGX not ready).
[[nodiscard]] u32 evaluate(ID3D12GraphicsCommandList* list, const Evaluation& e, u32 index);
// Features made since the start, by generator.
[[nodiscard]] u64 features_made(Generator g) noexcept;
namespace detail {
void reset_features_for_tests() noexcept;
}  // namespace detail

// ---- Part 3c (dlssfg.rs 1226-1534; dlssfg_presenting.cpp): the presenting side.

// What a part 3c call that needs the host's device says where none is set.
inline constexpr std::string_view kNoHostDevice = "no host device";

namespace detail {
// Called by the host with presenting_state().lock held. May unlock while probing or
// disposing a retained owner. False keeps both generation and DXGI resize blocked.
[[nodiscard]] bool release_if_ready(std::unique_lock<std::mutex>& held);
}  // namespace detail

enum class DeferredReason : u8 { None, Signal, Allocation, Fence };

// Our pictures shown in turn between the title's presents, on lists of our own behind a fence of ours.
struct Presenting {
  // The swap chain (IDXGISwapChain3) and our fence (ID3D12Fence): a reference each, let go through
  // DlssfgCalls::release_object.
  void* swap_chain = nullptr;
  // The size and format of the swap chain's buffers.
  std::array<u32, 2> window_size{};
  i32 window_format = 0;
  void* fence = nullptr;
  // The last fence target, including one whose submission is still uncertain.
  u64 sent = 0;
  std::vector<OwnList> lists;
  std::shared_ptr<Pictures> pictures;
  std::shared_ptr<Feature> feature;
  // What a feature that could not be made was asked for: not asked again.
  std::optional<Made> refused;
  // Things lists of ours name, each until our fence passes its value.
  std::vector<std::pair<u64, std::shared_ptr<void>>> retiring;
  // At most one list can fail after submission. Keep its captures without
  // growing the retirement vector, and transfer the acquired GetBuffer reference.
  std::shared_ptr<void> retained;
  ID3D12Resource* retained_back = nullptr;
  // The pictures still to show of the title's last frame, with their times.
  std::deque<std::pair<Instant, Shown>> waiting;
  // The title's last present, and the time between its presents.
  std::optional<Instant> last;
  Nanos interval{33'333'000};
  // The last frame's camera, if the frame before this one was generated to.
  std::optional<View> earlier;
  // The next evaluation starts anew: the frame before it was not given to the feature.
  bool anew = true;
  // The time between the title's last two presents.
  Nanos step{33'333'000};
  u32 failures = 0;
  // The first generated picture of the title's last frame, until the card has made it: our fence's value behind
  // it, and the title's present (the pacer's anchor).
  std::optional<std::pair<u64, Instant>> anchor;

  // With our fence made (none: it could not be), keeping a reference to `swap_chain`.
  [[nodiscard]] static std::optional<Presenting> make(void* swap_chain, std::array<u32, 2> size, i32 format);
  Presenting(Presenting&& o) noexcept;
  Presenting& operator=(Presenting&& o) noexcept;
  Presenting(const Presenting&) = delete;
  Presenting& operator=(const Presenting&) = delete;
  // Lets go in the Rust's field order.
  ~Presenting();

  // With the card's time summed (cardzones::times): every list of ours that has run lands its marks, in the order
  // the lists ran.
  void land();
  // Records with `record` into a list of ours whose last run has finished (a new one if none has), runs it on the
  // graphics queue and signals our fence behind it. False on failure, even after submission. The card's
  // time in the list goes under `name`.
  bool run(const char* name,
           const std::function<void(ID3D12GraphicsCommandList* list, cardzones::OwnerLanded& zones)>& record);
  // Keeps `thing` until the list of ours run last has finished.
  void retire(std::shared_ptr<void> thing);
  // Shows one of our pictures: put into the swap chain's buffer on a list of ours, with the planes over it, then
  // presented.
  void show(Shown shown);
  void present();
  // The title's next frame is here: of what still waits, the generated pictures are let go and the title's own
  // picture is shown now.
  void catch_up();
  // A timeout or a missing completion value leaves the list in flight.
  [[nodiscard]] bool wait();
  // Stop presenting from this owner and retain it until completion or confirmed device loss.
  void defer_release(DeferredReason reason, i32 hr = 0) noexcept;
  // Our pictures for a frame of this size and format, with `count` generated ones, and our copies for the planes
  // `over` it (null: not made).
  [[nodiscard]] std::shared_ptr<Pictures> pictures_for(std::array<u32, 2> size, i32 format, usize count,
                                                      std::span<const PlaneOver> over);

 private:
  Presenting() = default;
  friend bool detail::release_if_ready(std::unique_lock<std::mutex>& held);
  void let_go(std::unique_lock<std::mutex>* held = nullptr) noexcept;
};

namespace detail {
// The presenting side under one lock (PRESENTING), told when its waiting pictures gain one (WAITING); the counts
// since the last report part 3c keeps (PRESENTED, LATE, DROPPED).
struct PresentingState {
  std::mutex lock;
  std::optional<Presenting> presenting;
  std::condition_variable waiting;
  // Only the off fast path reads draining outside the lock. At most one owner can wait.
  std::atomic<bool> draining{false};
  bool polling = false, retry_signal = false, device_lost = false;
  DeferredReason reason = DeferredReason::None;
  i32 signal_hr = 0;
  u64 uncertain_submissions = 0, deferred_released = 0, recovery_errors = 0;
  std::atomic<u64> presented{0};
  std::atomic<u64> late{0};
  std::atomic<u64> dropped{0};
  // Whether switch_to has started the pacer (the Rust's `static PACER: Once`).
  std::atomic<bool> pacer_started{false};
  // Part 3d2's counts (present): the title's frames, and why some were presented as they are, since the last
  // report (TITLE_FRAMES, NO_INPUTS, NO_CAMERA, STEPPED_ASIDE, RESETS, FAILED); generated frames by generator
  // (GENERATED).
  std::atomic<u64> title_frames{0};
  std::atomic<u64> no_inputs{0};
  std::atomic<u64> no_camera{0};
  std::atomic<u64> stepped_aside{0};
  std::atomic<u64> resets{0};
  std::array<std::atomic<u64>, 4> failed{};
  std::array<std::atomic<u64>, 4> generated{};
  // present's lines said once: no camera, the first frame with inputs, a generator's failure, DittoSR's
  // interface not put back.
  std::atomic<bool> camera_said{false};
  std::atomic<bool> first_inputs_said{false};
  std::array<std::atomic<bool>, 4> error_said{};
  std::atomic<bool> interface_said{false};
};
[[nodiscard]] PresentingState& presenting_state() noexcept;
// The Presenting let go, the counts zero.
void reset_presenting_for_tests();
}  // namespace detail

// ---- Part 3d1 (dlssfg.rs 1940-2007, 2357-2368, 2395-2453; dlssfg_switch.cpp): taking up a generator and count,
// the swap chain's resize and the pacer.

// Inputs gathered so far are let go (pending in order, then submitted, then our copies): no present takes them.
void forget_inputs();
// Takes up `wanted` of `generator` at this present of the title's where they are not the ones in use; the count in
// use after. Off: the last frame's own picture shown, our lists waited for and the presenting side let go. On:
// a presenting side made where none is (with the swap chain, an IDXGISwapChain3, and its buffers' size and
// format; the generator given up where no fence can be made) and the pacer started once. `presenting` is
// detail::presenting_state()'s, under its lock. (The Rust's `switch`.)
u32 switch_to(std::optional<Presenting>& presenting, void* swap_chain, std::array<u32, 2> size, i32 format,
              Generator generator, u32 wanted);
// Drop scheduled pictures and wait before making the swap chain's buffers again.
// False defers a resize while an uncertain submission may still name a buffer.
bool before_resize();
// How the pacer waits on presenting_state()'s condition variable with `held` (its lock): at most `at_most`, or
// until told (nullopt). False: the pacer ends (the refdiff's budget; the real wait is always true).
using PacerWait = std::function<bool(std::unique_lock<std::mutex>& held, std::optional<Nanos> at_most)>;
// The thread that shows the pictures that wait, each at its time; none without a host. Waits through `wait`.
void pacer(const PacerWait& wait);
// pacer() on presenting_state()'s condition variable: DlssfgCalls::start_pacer's thread.
void pacer_thread();

// ---- Part 3d2 (dlssfg.rs 2009-2356; dlssfg_present.cpp): the title's present.

// A plane the title lays over its picture: its host texture and the format (DXGI_FORMAT) it is read in.
using Over = std::pair<const resource::HostTexture*, i32>;
// The title presents `shown` (a title texture's host copy of `size`) with the planes `over` it, on `swap_chain` (an
// IDXGISwapChain3) in a window of `window`; `format` is the swap chain's, which fits `shown`. True: its picture is
// shown by us, after the frames generated before it. False: the caller presents it as it always did (`plain`: it
// has to, the frame is read back at once), and nothing of ours waits to be shown.
[[nodiscard]] bool present(void* swap_chain, const resource::HostTexture& shown, std::span<const Over> over,
                           std::array<u32, 2> size, std::array<u32, 2> window, i32 format, bool plain);

namespace detail {
// Part 2's state: our copies; the inputs by the title list their dispatch was recorded into, until it is submitted,
// and whether there are any; the inputs of the dispatch last submitted, until a present takes them; counters since
// the last report (copied, unsubmitted) and since the start (copies_made); texture()'s "said once".
struct InputState {
  std::mutex copies_lock;
  std::shared_ptr<InputCopies> copies;
  std::mutex pending_lock;
  std::vector<std::pair<usize, Inputs>> pending;
  std::atomic<bool> pending_any{false};
  std::mutex submitted_lock;
  std::optional<Inputs> submitted;
  std::atomic<u64> copied{0};
  std::atomic<u64> unsubmitted{0};
  std::atomic<u64> copies_made{0};
  std::atomic<bool> texture_said{false};
};
[[nodiscard]] InputState& inputs_state() noexcept;
// Part 2's state back to the start's: copies and inputs let go (pending in order, then submitted, then the copies).
void reset_inputs_for_tests();
}  // namespace detail

// ---- Part 3e (dlssfg.rs 2553-2842 of the release Rust with Neo patch upstream/0110, #3838;
// dlssfg_streamline.cpp): the frame given to Streamline's frame generation (slfg), with the title's camera.

inline constexpr F4 kIdentity{{{1.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f, 0.0f},
                               {0.0f, 0.0f, 0.0f, 1.0f}}};

// The title's camera of a frame given to Streamline, and of the frame given before it (nullopt: none was, or that one
// had no camera).
struct StreamlineCamera {
  View view;
  std::optional<View> earlier;
};

// LARP_SLFG_NO_CAMERA (a switch, read once through DlssfgCalls::env): Streamline's frame generation is given identity
// clip-to-clip transforms and a camera at the origin, whatever the title's camera is (said once when on).
[[nodiscard]] bool streamline_without_camera();
// The camera to give Streamline for a frame whose view is `now`, after a frame whose camera was `previous`
// (detail::StreamlineState::earlier); and whether the history must start anew: the first frame, or a change between
// the title's camera and none.
[[nodiscard]] std::pair<std::optional<StreamlineCamera>, bool> streamline_camera(
    std::optional<std::optional<View>> previous, std::optional<View> now);

// The camera part of Streamline's constants: the projection and its inverse, the two clip-to-clip transforms, the
// camera in the world (right, up, forward, position), near, far, field of view and aspect.
struct StreamlineCameraConstants {
  F4 to_clip{};
  F4 from_clip{};
  F4 clip_to_prev_clip{};
  F4 prev_clip_to_clip{};
  std::array<std::array<f32, 3>, 4> axes{};
  f32 near_plane = 0;
  f32 far_plane = 0;
  f32 fov = 0;
  f32 aspect = 0;
  // With the title's camera (null: none): its projection and place, and the transforms between its clip space and
  // the earlier frame's (itself where there is none), as NGX gets them in evaluate. Without a camera, or where any
  // of those is not finite: the dispatch's projection, identities and the camera at the origin.
  [[nodiscard]] static StreamlineCameraConstants of(const StreamlineCamera* camera,
                                                    const StreamlineProjection& projection);
};

// A frame's inputs for Streamline's frame generation: our copies of its depth and motion vectors (borrowed: `keep`
// holds them until a later present) and what its constants are made of.
struct ForStreamline {
  ID3D12Resource* depth = nullptr;
  ID3D12Resource* vectors = nullptr;
  std::array<u32, 2> render{};
  std::array<u32, 2> vectors_size{};
  StreamlineProjection projection;
  // The title's camera of the frame and of the frame before it, when the viewport record is the dispatch's camera.
  std::optional<StreamlineCamera> camera;
  std::array<f32, 2> jitter{};
  std::array<f32, 2> vectors_scale{};
  bool reset = false;
  bool depth_inverted = false;
  bool vectors_jittered = false;
  std::shared_ptr<InputCopies> keep;
  // Whether the frame's constants are of the title's camera (else of the dispatch's projection alone).
  [[nodiscard]] bool has_camera() const noexcept { return camera.has_value(); }
  // Streamline's common constants of the frame (the title's vectors include the camera's motion).
  [[nodiscard]] slfg::abi::Constants constants(bool reset_history) const;
};
// The inputs of the frame last submitted, taken (each frame's once; also with generation off), for Streamline's
// frame generation; none where they do not fit their copies, are not finite or make no projection (counted as no
// camera). Counts a title frame where one is given; where none is, the next one has no earlier camera.
[[nodiscard]] std::optional<ForStreamline> for_streamline(bool enabled);

namespace detail {
// Part 3e's state: the camera of the last frame given to Streamline (SL_EARLIER: nullopt where the present before had
// no usable frame, an empty one where its frame had no camera) and LARP_SLFG_NO_CAMERA's answer.
struct StreamlineState {
  std::mutex lock;
  std::optional<std::optional<View>> earlier;
  Once<bool> no_camera_switch;
};
[[nodiscard]] StreamlineState& streamline_state() noexcept;
void reset_streamline_for_tests();
}  // namespace detail

namespace detail {
// The module's state, for its later parts, tests and the refdiff.
struct State {
  std::atomic<u32> asked{0};
  std::atomic<u32> asked_generator{0};
  std::array<Once<std::expected<u32, std::string>>, 4> offered;
  Once<std::vector<std::string>> fsr_versions;
  std::mutex fsr_runs_lock;
  std::optional<std::string> fsr_runs;
  std::array<Once<std::string>, 4> gave_up;
  std::atomic<u32> generated_each{0};
  std::atomic<u32> running{0};
};
[[nodiscard]] State& state() noexcept;
// Every state back to the start's (tests and the refdiff).
void reset_for_tests();
}  // namespace detail

}  // namespace larp::gpu::dlssfg
