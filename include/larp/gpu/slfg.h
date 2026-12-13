// DLSS Frame Generation and Reflex through NVIDIA Streamline (port of larp-gpu slfg.rs): the second frame
// generation backend, opt-in only (LARP_FG_BACKEND=streamline or sl, or `larp run`'s prefer()). Streamline's
// sl.interposer.dll and its plugins are loaded from a folder (dir()) before the host device is made; the direct queue
// is made through Streamline's device proxy and the swap chain through its DXGI factory proxy, so DLSS-G generates
// and paces the frames itself at each of our presents. Reflex's sleep and PCL markers go through Streamline.
//
// Without the Streamline backend nothing of this module runs: init() returns at once, nothing is loaded, and every
// hook sees it as off. The Streamline ABI is gpu/slfg_abi.h (declared by hand as the Rust declares it; no NVIDIA
// header or binary in the tree).
//
// Part 1 (frame generation f6a): the backend's choice, the folder and its files, the load and slInit with the
// adapter checks, the device hand-over and its proxies, frame tokens and Reflex. Part 2 (f6b): the present side.
// Every call outside the module is a `SlfgCalls` entry (unset: nothing, or the real one where noted; install() sets
// the real ones).
#pragma once

#include <array>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/slfg_abi.h"

struct ID3D12Device;

namespace larp::gpu::slfg {

using host::WinError;

inline constexpr std::string_view kInterposer = "sl.interposer.dll";
// What Streamline loads from its folder for frame generation, besides the interposer.
inline constexpr std::array<std::string_view, 4> kPlugins{"sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll",
                                                          "sl.pcl.dll"};
// The project id NGX is given (engine "custom", no NVIDIA application id), and the engine's version.
inline constexpr const char* kProjectId = "4e1b7a3c-52d9-4f60-8c2e-91a7d3b5f04c";
inline constexpr const char* kEngineVersion = "larp 0.1";
// Frame generation wants viewport 0.
inline constexpr u32 kViewportFg = 0;
// D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE: the state of rest of dlssfg's input copies.
inline constexpr u32 kInputState = 0x40;
// DXGI_ADAPTER_FLAG_SOFTWARE.
inline constexpr u32 kAdapterFlagSoftware = 2;

// A LUID (windows::Win32::Foundation::LUID).
struct Luid {
  u32 low_part = 0;
  i32 high_part = 0;
  friend constexpr bool operator==(const Luid&, const Luid&) = default;
};

// What slfg reads of a DXGI_ADAPTER_DESC1: the description (128 UTF-16 units, as given), the flags, the LUID.
struct AdapterDesc {
  std::u16string description;
  u32 flags = 0;
  Luid luid{};
};

// What dlssfg gives a present for Streamline (dlssfg::for_streamline): its input copies of the frame's depth and
// motion vectors (ID3D12Resource*, borrowed: `keep` holds them alive), in their state of rest; the render and the
// motion vectors' sizes; the frame's constants (reset_history: the sizes changed since the last frame tagged).
struct Frame {
  void* depth = nullptr;
  void* vectors = nullptr;
  std::array<u32, 2> render{};
  std::array<u32, 2> vectors_size{};
  std::function<abi::Constants(bool reset_history)> constants;
  // Kept until a later present (the Rust's Box<dyn Any + Send>).
  std::shared_ptr<void> keep;
  // Whether the constants are of the title's camera (dlssfg's ForStreamline::has_camera, 0110).
  bool has_camera = false;
};

// Paths are WTF-8 text (Rust's OsStr on Windows), as shader_replace::wpath takes them.
struct SlfgCalls {
  // std::env::var_os (nullopt: unset).
  std::optional<std::string> (*env)(std::string_view name) = nullptr;
  // std::env::current_exe()'s parent folder (nullopt: none).
  std::optional<std::string> (*exe_dir)() = nullptr;
  // Path::is_file, Path::is_dir.
  bool (*is_file)(const std::string& path) = nullptr;
  bool (*is_dir)(const std::string& path) = nullptr;
  // std::path::absolute (the error's Display text), std::fs::canonicalize (nullopt: an error).
  std::expected<std::string, std::string> (*absolute)(const std::string& path) = nullptr;
  std::optional<std::string> (*canonicalize)(const std::string& path) = nullptr;
  // dlss::model_folder().
  std::optional<std::string> (*model_folder)() = nullptr;
  // WinVerifyTrust (WINTRUST_ACTION_GENERIC_VERIFY_V2, no UI, no revocation, cache-only URLs) of the file, then its
  // state closed: the first call's result.
  i32 (*verify_trust)(const std::u16string& file) = nullptr;
  // LoadLibraryExW(file, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32): the module, or
  // std::io::Error::last_os_error()'s Display text.
  std::expected<void*, std::string> (*load_library)(const std::u16string& file) = nullptr;
  void* (*get_proc)(void* module, const char* name) = nullptr;
  void (*free_library)(void* module) = nullptr;
  // CreateDXGIFactory2<IDXGIFactory6> and its EnumAdapterByGpuPreference(i, HIGH_PERFORMANCE) until the first error,
  // each adapter's GetDesc1 (nullopt: it failed); nullopt: no factory.
  std::optional<std::vector<std::optional<AdapterDesc>>> (*adapters_by_preference)() = nullptr;
  // CreateDXGIFactory1, EnumAdapters1(0), GetDesc1 (nullopt: any of them failed).
  std::optional<AdapterDesc> (*first_adapter)() = nullptr;
  // ID3D12Device::GetAdapterLuid.
  Luid (*adapter_luid)(ID3D12Device* device) = nullptr;
  // ID3D12Device::CreateCommandQueue (DIRECT, the rest zero) on a device: a new reference.
  std::expected<void*, WinError> (*create_queue)(void* device) = nullptr;
  // IUnknown AddRef, Release.
  void (*add_ref)(void* object) = nullptr;
  void (*release)(void* object) = nullptr;
  // The module's lines: level 0 debug, 1 info, 2 warn, 3 error; target "" (the module's) or "streamline"
  // (Streamline's own messages). Unset: core log.
  void (*log)(int level, std::string_view target, const std::string& text) = nullptr;
  // --- part 2 (the present) ---
  // dlssfg::asked_count (unset: 0) and dlssfg::for_streamline(enabled) (unset: none): dlssfg's, set when it is wired.
  u32 (*asked_count)() = nullptr;
  std::optional<Frame> (*for_streamline)(bool enabled) = nullptr;
  // mfg's try_unlock_loaded_providers, effective_max_generated, gate_patched, status_note (unset: mfg's own).
  void (*try_unlock_loaded_providers)() = nullptr;
  u32 (*effective_max_generated)(u32 native_most) = nullptr;
  bool (*gate_patched)() = nullptr;
  std::optional<std::string> (*status_note)() = nullptr;
};
[[nodiscard]] const SlfgCalls& slfg_calls() noexcept;
void set_slfg_calls(const SlfgCalls& calls) noexcept;

// Whether DLSS frame generation goes through Streamline (LARP_FG_BACKEND=streamline or sl, read once; or prefer()).
[[nodiscard]] bool backend_streamline();
// LARP_FG_BACKEND names Streamline (switch::word_in over ngx, streamline, sl).
[[nodiscard]] bool asks_streamline(std::optional<std::string_view> value);
// Picks the Streamline backend without LARP_FG_BACKEND (before the host device is made).
void prefer() noexcept;

// Frame generation through Streamline can run (device and swap chain are its proxies); the device was handed over;
// Reflex goes through Streamline.
[[nodiscard]] bool live() noexcept;
[[nodiscard]] bool ready() noexcept;
[[nodiscard]] bool reflex_ready() noexcept;
// The back buffers of a swap chain Streamline owns (LARP_SL_BUFFERS 2..8, else 4; read once).
[[nodiscard]] u32 buffers();

// The folder Streamline is loaded from: LARP_STREAMLINE_DIR, else the first usual place holding the interposer.
[[nodiscard]] std::optional<std::string> dir();
// A file of Streamline's that is not there, and the folders it was looked for in.
struct MissingFile {
  std::string_view file;
  std::vector<std::string> searched;
  friend bool operator==(const MissingFile&, const MissingFile&) = default;
};
// The three Windows callbacks used to locate the runtime. The mods loader needs them before install().
[[nodiscard]] SlfgCalls runtime_lookup(SlfgCalls calls = {}) noexcept;
// The folder dir() gives if the interposer and every plugin are in it, else the first file missing.
[[nodiscard]] std::expected<std::string, MissingFile> find_runtime(const SlfgCalls& lookup);
[[nodiscard]] std::expected<std::string, MissingFile> find_runtime();

// Loads Streamline and asks for DLSS-G, Reflex and PCL; once, before the host device is made, and only with
// backend_streamline(). Fails soft: logged, and the plain present stays.
void init();

// The host device is made: handed to Streamline, the direct queue made through its device proxy; the native queue
// behind that proxy (a reference of the caller's), or null: the host makes its queue as before.
[[nodiscard]] void* device_made(ID3D12Device* device);
// Streamline's proxy of `factory` and its proxy of the direct queue (references of the caller's), for the swap chain;
// none where frame generation through it is not ready.
[[nodiscard]] std::optional<std::pair<void*, void*>> swap_chain_factory(void* factory);
void swap_chain_made(bool proxied, const WinError* error);

// Reflex through Streamline: slReflexSetOptions (0 off, 1 low latency, 2 with boost), slReflexSleep and
// slPCLSetMarker (NVAPI's marker kinds) for frame `frame`. The SL result; -1 where Streamline cannot.
[[nodiscard]] i32 reflex_set(u32 mode);
[[nodiscard]] i32 reflex_sleep(u64 frame);
[[nodiscard]] i32 pcl_marker(u64 frame, u32 kind);

// --- part 2 (frame generation f6b): frame generation at the present ---
// Before the present of frame `frame` (its Reflex number) of a picture of `size` (the back buffer's): the frame's
// constants and tags, and frame generation switched as the layer's setting asks. Only on Streamline's swap chain.
void before_present(u64 frame, std::array<u32, 2> size);
// After the present: what DLSS-G says it showed.
void after_present();
// Before the swap chain's buffers are made again: frame generation off (asked on again at the next present).
void resizing();
// Frames shown for each of the title's, as DLSS-G last said (1: none generated).
[[nodiscard]] u32 shown_per_frame() noexcept;
// For the layer's menu: what Streamline does, or why it does not (none without the Streamline backend).
[[nodiscard]] std::optional<std::string> status();
// A line for the frame-rate report (debug).
void line(f64 frames);
// The real SlfgCalls entries, and slfg's entries in PresentHooks, host's CreateCalls, PresentCalls and ShowCalls
// (each table read, its slfg entries set, put back). Nothing calls it before host-21.
void install();

namespace detail {
// Frame generation is switched on only once the upscaler's inputs come steadily. A menu, a map or a fade over the
// world gives a tagged present or two between untagged ones; switching on for those and off again resets DLSS-G's
// history and Streamline's pacer each time (81 switches in an hour of play, most of them such pairs, and a present
// skipped beside one). Switching off stays immediate: generating from a present without depth and motion vectors
// would change the picture.
struct OnSettle {
  // Tagged presents in a row, the one asked about included.
  u32 tagged_run = 0;
  // Generation was on at some present since this state was made.
  bool been_on = false;
};
// Whether the present asked about may have generation on. `tagged`: its inputs were tagged. `on_now`: generation
// is on as this present begins. Never true for a present that is not tagged.
[[nodiscard]] bool settled_on(OnSettle& settle, bool tagged, bool on_now) noexcept;
// The length of that run in presents; 0 puts the default back. 1 is the Rust's behaviour, on at the first tagged
// present: refdiff's gpu-slfg-present sets it, so its trace stays comparable with the reference driver's.
void set_settled_run(u32 presents) noexcept;
// DLSS-G's error callback of a present.
void present_error(const i32* error);
// Rust's {:?} of an f32.
[[nodiscard]] std::string f32_debug(f32 v);
// Frame numbers given to Streamline are 32-bit and never 0.
[[nodiscard]] constexpr u32 index(u64 frame) noexcept {
  const u32 low = static_cast<u32>(frame);
  return low < 1 ? 1 : low;
}
// Where the host device is made first: the first card of `listed` that is not a software adapter (a card without a
// description is tried too).
[[nodiscard]] std::optional<usize> first_tried(const std::vector<std::optional<AdapterDesc>>& listed);
// Why Streamline stays out: the device was made on another card than its support was checked on.
[[nodiscard]] std::optional<std::string> another_card(std::optional<Luid> checked, Luid made);
// slInit's plugin folders: Streamline's own first, then the DLSS model folder where it is another one.
[[nodiscard]] std::vector<std::string> plugin_search_paths(const std::string& streamline_dir,
                                                           const std::optional<std::string>& dlss_dir);
[[nodiscard]] bool same_path(const std::string& a, const std::string& b);
// Streamline's log callback.
void log_message(u32 kind, const char* message);
// The process-once state forgotten (tests, refdiff): the library is not freed (the Rust's statics never are); the
// present's state dropped (its kept inputs let go in order) and its counts and once-only lines forgotten.
void reset_for_tests();
}  // namespace detail

}  // namespace larp::gpu::slfg
