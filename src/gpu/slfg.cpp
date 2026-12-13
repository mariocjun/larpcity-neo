// slfg.rs (frame generation f6a, f6b): the backend's choice, Streamline's folder and files, its load and slInit with
// the adapter checks, the device hand-over and its proxies, frame tokens and Reflex; frame generation at the present
// (tags, constants, DLSS-G switched, what it showed, the menu's status). See gpu/slfg.h.
// shader_replace.h first: windows.h (through host_device.h) defines `interface`, a name it uses.
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/slfg.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <deque>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/host_planes.h"
#include "larp/gpu/mfg.h"

namespace larp::gpu::slfg {

namespace wpath = shader_replace::wpath;

namespace {

constexpr std::string_view kModule = "larp_gpu::slfg";

std::mutex g_calls_lock;
SlfgCalls g_calls;
const SlfgCalls& calls() { return g_calls; }

void say(int level, std::string_view target, const std::string& text) {
  if (calls().log) {
    calls().log(level, target, text);
    return;
  }
  const Level l = level >= 3 ? Level::Error : level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug;
  log_text(l, target.empty() ? kModule : target, text);
}
void info(const std::string& text) { say(1, "", text); }
void warn(const std::string& text) { say(2, "", text); }

// The Streamline exports slfg calls (Sl in the Rust); `library` is the module LoadLibraryExW gave.
struct Sl {
  void* library = nullptr;
  abi::SlInit init = nullptr;
  abi::SlIsFeatureSupported is_feature_supported = nullptr;
  abi::SlSetTagForFrame set_tag_for_frame = nullptr;
  abi::SlGetFeatureRequirements get_feature_requirements = nullptr;
  abi::SlGetFeatureVersion get_feature_version = nullptr;
  abi::SlUpgradeInterface upgrade_interface = nullptr;
  abi::SlSetConstants set_constants = nullptr;
  abi::SlGetNativeInterface get_native_interface = nullptr;
  abi::SlGetFeatureFunction get_feature_function = nullptr;
  abi::SlGetNewFrameToken get_new_frame_token = nullptr;
  abi::SlSetD3dDevice set_d3d_device = nullptr;
};

struct Functions {
  abi::SlDlssgSetOptions dlssg_set_options = nullptr;
  abi::SlDlssgGetState dlssg_get_state = nullptr;
  abi::SlReflexSetOptions reflex_set_options = nullptr;
  abi::SlReflexSleep reflex_sleep = nullptr;
  abi::SlPclSetMarker pcl_set_marker = nullptr;
};

struct Proxies {
  void* device = nullptr;
  void* queue = nullptr;
};

// The Rust's process statics (OnceLocks set once; atomics), forgettable by detail::reset_for_tests.
struct Statics {
  std::mutex lock;
  std::optional<bool> backend_on;      // backend_streamline's ON
  std::optional<u32> buffers;          // buffers' N
  bool init_done = false;              // init's ONCE
  std::optional<Sl> sl;                // SL
  std::optional<Functions> functions;  // FUNCTIONS
  std::optional<std::string> why_not;  // WHY_NOT
  std::optional<Luid> checked_on;      // CHECKED_ON
  std::optional<Proxies> proxies;      // PROXIES
};
Statics& statics() {
  static Statics s;
  return s;
}

std::atomic<bool> g_preferred{false};
std::atomic<bool> g_supported{false};
std::atomic<bool> g_fg_ready{false};
std::atomic<bool> g_reflex_ready{false};
std::atomic<bool> g_swap_chain_proxied{false};
std::atomic<u64> g_log_said{0};

std::optional<std::string> env(std::string_view name) { return calls().env ? calls().env(name) : std::nullopt; }
// var_os(name).filter(|v| !v.is_empty()).
std::optional<std::string> env_set(const SlfgCalls& lookup, std::string_view name) {
  auto v = lookup.env ? lookup.env(name) : std::nullopt;
  if (v && v->empty()) v.reset();
  return v;
}
bool is_file(const std::string& p, const SlfgCalls& lookup = calls()) {
  return lookup.is_file && lookup.is_file(p);
}
bool is_dir(const std::string& p) { return calls().is_dir && calls().is_dir(p); }
std::expected<std::string, std::string> absolute(const std::string& p) {
  if (calls().absolute) return calls().absolute(p);
  return p;
}
std::optional<std::string> canonicalize(const std::string& p) {
  return calls().canonicalize ? calls().canonicalize(p) : std::nullopt;
}

// Rust's str::trim_end over Unicode's White_Space.
std::string_view trim_end(std::string_view text) {
  constexpr std::string_view spaces[] = {
      " ",            "\t",           "\n",           "\v",           "\f",           "\r",
      "\xC2\x85",     "\xC2\xA0",     "\xE1\x9A\x80", "\xE2\x80\x80", "\xE2\x80\x81", "\xE2\x80\x82",
      "\xE2\x80\x83", "\xE2\x80\x84", "\xE2\x80\x85", "\xE2\x80\x86", "\xE2\x80\x87", "\xE2\x80\x88",
      "\xE2\x80\x89", "\xE2\x80\x8A", "\xE2\x80\xA8", "\xE2\x80\xA9", "\xE2\x80\xAF", "\xE2\x81\x9F",
      "\xE3\x80\x80",
  };
  for (bool again = true; again;) {
    again = false;
    for (const std::string_view space : spaces) {
      if (text.ends_with(space)) {
        text.remove_suffix(space.size());
        again = true;
      }
    }
  }
  return text;
}

// OsStr::encode_wide of WTF-8 text, NUL-terminated (`wide` in the Rust).
std::u16string wide(std::string_view p) {
  std::u16string out;
  for (usize i = 0; i < p.size();) {
    const auto b = static_cast<unsigned char>(p[i]);
    u32 c = b;
    usize n = 1;
    if (b >= 0xF0 && i + 3 < p.size()) {
      c = ((b & 0x07u) << 18) | ((static_cast<u32>(p[i + 1]) & 0x3Fu) << 12) |
          ((static_cast<u32>(p[i + 2]) & 0x3Fu) << 6) | (static_cast<u32>(p[i + 3]) & 0x3Fu);
      n = 4;
    } else if (b >= 0xE0 && i + 2 < p.size()) {
      c = ((b & 0x0Fu) << 12) | ((static_cast<u32>(p[i + 1]) & 0x3Fu) << 6) | (static_cast<u32>(p[i + 2]) & 0x3Fu);
      n = 3;
    } else if (b >= 0xC0 && i + 1 < p.size()) {
      c = ((b & 0x1Fu) << 6) | (static_cast<u32>(p[i + 1]) & 0x3Fu);
      n = 2;
    }
    if (c >= 0x10000) {
      c -= 0x10000;
      out += static_cast<char16_t>(0xD800 + (c >> 10));
      out += static_cast<char16_t>(0xDC00 + (c & 0x3FF));
    } else {
      out += static_cast<char16_t>(c);
    }
    i += n;
  }
  out += u'\0';
  return out;
}

// String::from_utf16_lossy.
std::string utf16_lossy(std::u16string_view s) {
  std::string out;
  const auto put = [&](u32 c) {
    if (c < 0x80) {
      out += static_cast<char>(c);
    } else if (c < 0x800) {
      out += static_cast<char>(0xC0 | (c >> 6));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
      out += static_cast<char>(0xE0 | (c >> 12));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
      out += static_cast<char>(0xF0 | (c >> 18));
      out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
      out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
      out += static_cast<char>(0x80 | (c & 0x3F));
    }
  };
  for (usize i = 0; i < s.size(); ++i) {
    const u32 u = s[i];
    if (u >= 0xD800 && u < 0xDC00 && i + 1 < s.size() && s[i + 1] >= 0xDC00 && s[i + 1] < 0xE000) {
      put(0x10000 + ((u - 0xD800) << 10) + (static_cast<u32>(s[i + 1]) - 0xDC00));
      ++i;
    } else if (u >= 0xD800 && u < 0xE000) {
      put(0xFFFD);
    } else {
      put(u);
    }
  }
  return out;
}

std::string version_text(const abi::Version& v) { return std::format("{}.{}.{}", v.major, v.minor, v.build); }

// The usual places of Streamline's folder, in the order they are tried.
std::vector<std::string> usual_dirs(const SlfgCalls& lookup) {
  std::vector<std::string> candidates;
  if (const auto exe_dir = lookup.exe_dir ? lookup.exe_dir() : std::nullopt) {
    candidates.push_back(wpath::join(*exe_dir, "streamline"));
    candidates.push_back(wpath::join(*exe_dir, "dlss"));
  }
  if (auto dlss = env_set(lookup, "LARP_DLSS_PATH")) candidates.push_back(std::move(*dlss));
  return candidates;
}

std::optional<std::string> runtime_dir(const SlfgCalls& lookup) {
  if (auto v = env_set(lookup, "LARP_STREAMLINE_DIR")) return v;
  for (std::string& d : usual_dirs(lookup)) {
    if (is_file(wpath::join(d, kInterposer), lookup)) return std::move(d);
  }
  return std::nullopt;
}

std::string requirements(const Sl& sl, u32 feature) {
  abi::FeatureRequirements r{};
  r.base = abi::BaseStructure::make(abi::kFeatureRequirements, 2);
  if (sl.get_feature_requirements(feature, &r) != 0) return "?";
  return std::format("OS {} (needs {}), driver {} (needs {}){}{}", version_text(r.os_version_detected),
                     version_text(r.os_version_required), version_text(r.driver_version_detected),
                     version_text(r.driver_version_required),
                     (r.flags & abi::kRequiresHardwareScheduling) != 0 ? ", hardware GPU scheduling" : "",
                     (r.flags & abi::kRequiresVsyncOff) != 0 ? ", v-sync off" : "");
}

// The card the host device is made on first: the first hardware card of DXGI's high-performance order, else DXGI's
// first card.
std::optional<std::pair<std::string, Luid>> default_adapter() {
  std::vector<std::optional<AdapterDesc>> listed;
  if (calls().adapters_by_preference) {
    if (auto got = calls().adapters_by_preference()) listed = std::move(*got);
  }
  std::optional<AdapterDesc> desc;
  if (const auto at = detail::first_tried(listed)) {
    // A card without a description is tried there too; it has no LUID to check here.
    if (!listed[*at]) return std::nullopt;
    desc = listed[*at];
  } else {
    desc = calls().first_adapter ? calls().first_adapter() : std::nullopt;
    if (!desc) return std::nullopt;
  }
  std::u16string_view text(desc->description);
  if (const usize nul = text.find(u'\0'); nul != std::u16string_view::npos) text = text.substr(0, nul);
  return std::pair{utf16_lossy(text), desc->luid};
}

// The interposer is NVIDIA's, by its Authenticode signature.
std::expected<void, std::string> verify_signature(const std::string& path) {
  const i32 code = calls().verify_trust ? calls().verify_trust(wide(path)) : 0;
  if (code == 0) return {};
  return std::unexpected(std::format("{} is not validly signed ({:#x}; LARP_STREAMLINE_VERIFY=0 skips the check)",
                                     wpath::display(path), static_cast<u32>(code)));
}

std::expected<Sl, std::string> load(const std::string& path) {
  std::expected<void*, std::string> module = std::unexpected(std::string("no loader"));
  if (calls().load_library) module = calls().load_library(wide(path));
  if (!module) return std::unexpected(std::format("{} did not load ({})", kInterposer, module.error()));
  Sl sl;
  sl.library = *module;
  std::string missing;
  const auto find = [&](const char* name) -> void* {
    if (!missing.empty()) return nullptr;
    void* f = calls().get_proc ? calls().get_proc(sl.library, name) : nullptr;
    if (f == nullptr) missing = std::format("{} has no {}", kInterposer, name);
    return f;
  };
  // In the Rust's order; the first missing export ends it and frees the library.
  sl.init = reinterpret_cast<abi::SlInit>(find("slInit"));
  sl.is_feature_supported = reinterpret_cast<abi::SlIsFeatureSupported>(find("slIsFeatureSupported"));
  sl.set_tag_for_frame = reinterpret_cast<abi::SlSetTagForFrame>(find("slSetTagForFrame"));
  sl.get_feature_requirements = reinterpret_cast<abi::SlGetFeatureRequirements>(find("slGetFeatureRequirements"));
  sl.get_feature_version = reinterpret_cast<abi::SlGetFeatureVersion>(find("slGetFeatureVersion"));
  sl.upgrade_interface = reinterpret_cast<abi::SlUpgradeInterface>(find("slUpgradeInterface"));
  sl.set_constants = reinterpret_cast<abi::SlSetConstants>(find("slSetConstants"));
  sl.get_native_interface = reinterpret_cast<abi::SlGetNativeInterface>(find("slGetNativeInterface"));
  sl.get_feature_function = reinterpret_cast<abi::SlGetFeatureFunction>(find("slGetFeatureFunction"));
  sl.get_new_frame_token = reinterpret_cast<abi::SlGetNewFrameToken>(find("slGetNewFrameToken"));
  sl.set_d3d_device = reinterpret_cast<abi::SlSetD3dDevice>(find("slSetD3DDevice"));
  if (!missing.empty()) {
    if (calls().free_library) calls().free_library(sl.library);
    return std::unexpected(std::move(missing));
  }
  return sl;
}

void log_version(const Sl& sl, u32 feature, std::string_view name) {
  abi::FeatureVersion version{};
  version.base = abi::BaseStructure::make(abi::kFeatureVersion, 1);
  if (sl.get_feature_version(feature, &version) == 0) {
    info(std::format("Streamline: {} loaded streamline={} ngx={}", name, version_text(version.version_sl),
                     version_text(version.version_ngx)));
  }
}

std::expected<void, std::string> load_and_init() {
  const auto dir_found = dir();
  if (!dir_found) {
    return std::unexpected(
        std::format("no {} found (LARP_STREAMLINE_DIR, <exe>\\streamline, <exe>\\dlss)", kInterposer));
  }
  const std::string& d = *dir_found;
  auto path = absolute(wpath::join(d, kInterposer));
  if (!path) return std::unexpected(path.error());
  if (!is_file(*path)) return std::unexpected(std::format("no {} in {}", kInterposer, wpath::display(d)));
  const auto verify = env("LARP_STREAMLINE_VERIFY");
  if (verify && wpath::is_str(*verify) && switches::detail::trimmed(*verify) == "0") {
    warn("Streamline: the interposer's signature is not checked (LARP_STREAMLINE_VERIFY=0)");
  } else if (auto checked = verify_signature(*path); !checked) {
    return std::unexpected(checked.error());
  }
  auto loaded = load(*path);
  if (!loaded) return std::unexpected(loaded.error());
  Statics& st = statics();
  {
    std::lock_guard g(st.lock);
    if (!st.sl) {
      st.sl = *loaded;
    } else if (calls().free_library) {
      calls().free_library(loaded->library);
    }
  }
  const Sl sl = *st.sl;
  std::optional<std::string> dlss_dir = calls().model_folder ? calls().model_folder() : std::nullopt;
  if (dlss_dir && !is_dir(*dlss_dir)) dlss_dir.reset();
  const std::vector<std::string> search_dirs = detail::plugin_search_paths(d, dlss_dir);
  std::vector<std::u16string> wide_dirs;
  for (const std::string& p : search_dirs) wide_dirs.push_back(wide(p));
  std::vector<const u16*> paths;
  for (const std::u16string& w : wide_dirs) paths.push_back(reinterpret_cast<const u16*>(w.c_str()));
  std::optional<std::string> log_dir = env("LARP_STREAMLINE_LOG");
  if (log_dir && (log_dir->empty() || *log_dir == "0")) log_dir.reset();
  const std::optional<std::u16string> log_wide = log_dir ? std::optional(wide(*log_dir)) : std::nullopt;
  const std::array<u32, 3> features{abi::kFeatureDlssG, abi::kFeatureReflex, abi::kFeaturePcl};
  abi::Preferences preferences{};
  preferences.base = abi::BaseStructure::make(abi::kPreferences, 1);
  preferences.show_console = false;
  preferences.log_level = log_dir ? abi::kLogVerbose : abi::kLogDefault;
  preferences.paths_to_plugins = paths.data();
  preferences.num_paths_to_plugins = static_cast<u32>(paths.size());
  preferences.path_to_logs_and_data = log_wide ? reinterpret_cast<const u16*>(log_wide->c_str()) : nullptr;
  preferences.log_message_callback = &detail::log_message;
  // No downloads (OTA): only what is in the folder runs.
  preferences.flags = abi::kDisableClStateTracking | abi::kDisableDebugText | abi::kUseManualHooking |
                      abi::kUseDxgiFactoryProxy | abi::kUseFrameBasedResourceTagging;
  preferences.features_to_load = features.data();
  preferences.num_features_to_load = static_cast<u32>(features.size());
  preferences.application_id = 0;
  preferences.engine = abi::kEngineCustom;
  preferences.engine_version = kEngineVersion;
  preferences.project_id = kProjectId;
  preferences.render_api = abi::kRenderApiD3d12;
  if (const i32 code = sl.init(&preferences, abi::kSdkVersion); code != 0) {
    return std::unexpected(std::format("slInit failed: {} ({})", abi::result_name(code), code));
  }
  const auto adapter = default_adapter();
  const std::optional<Luid> luid = adapter ? std::optional(adapter->second) : std::nullopt;
  if (luid) {
    std::lock_guard g(st.lock);
    if (!st.checked_on) st.checked_on = *luid;
  }
  const auto supported = [&](u32 feature, std::string_view name) -> bool {
    if (!luid) return false;
    abi::AdapterInfo adapter_info{};
    adapter_info.base = abi::BaseStructure::make(abi::kAdapterInfo, 1);
    adapter_info.device_luid = reinterpret_cast<const u8*>(&*luid);
    adapter_info.device_luid_size = static_cast<u32>(sizeof(Luid));
    adapter_info.vk_physical_device = nullptr;
    const i32 code = sl.is_feature_supported(feature, &adapter_info);
    const std::string needs = requirements(sl, feature);
    if (code == abi::kResultOk) {
      info(std::format("Streamline: {} is supported on this GPU requirements={}", name, needs));
      return true;
    }
    warn(std::format("Streamline: {} is not supported here: {} ({}) requirements={}", name, abi::result_name(code),
                     code, needs));
    return false;
  };
  const bool framegen = supported(abi::kFeatureDlssG, "DLSS Frame Generation");
  const bool reflex = supported(abi::kFeatureReflex, "Reflex");
  info(std::format("Streamline loaded (manual hooking, no downloads) library={} adapter={} framegen={} reflex={}",
                   wpath::display(*path), adapter ? std::string_view(adapter->first) : std::string_view("?"),
                   framegen, reflex));
  if (!(framegen && reflex)) {
    return std::unexpected(std::string("DLSS Frame Generation or Reflex is not supported on this adapter (see above)"));
  }
  g_supported.store(true, std::memory_order_release);
  return {};
}

void set_why_not(std::string why) {
  Statics& st = statics();
  std::lock_guard g(st.lock);
  if (!st.why_not) st.why_not = std::move(why);
}

std::optional<Sl> sl_of() {
  Statics& st = statics();
  std::lock_guard g(st.lock);
  return st.sl;
}
std::optional<Functions> functions_of() {
  Statics& st = statics();
  std::lock_guard g(st.lock);
  return st.functions;
}

void release(void* object) {
  if (object != nullptr && calls().release) calls().release(object);
}

void* proxied_queue(const Sl& sl, ID3D12Device* device) {
  void* raw = device;
  const i32 code = sl.upgrade_interface(&raw);
  if (code != 0 || raw == nullptr || raw == static_cast<void*>(device)) {
    warn(std::format("Streamline: the device was not upgraded: {} ({})", abi::result_name(code), code));
    return nullptr;
  }
  // The proxy's one reference, now ours.
  void* proxy_device = raw;
  std::expected<void*, WinError> made = std::unexpected(WinError{});
  if (calls().create_queue) made = calls().create_queue(proxy_device);
  if (!made) {
    warn(std::format("Streamline: no queue from the device proxy error={}", host::error_text(made.error())));
    release(proxy_device);
    return nullptr;
  }
  void* proxy_queue = *made;
  void* native = nullptr;
  const i32 got = sl.get_native_interface(proxy_queue, &native);
  if (got != 0 || native == nullptr) {
    warn(std::format("Streamline: no native queue behind the proxy: {} ({})", abi::result_name(got), got));
    release(proxy_queue);
    release(proxy_device);
    return nullptr;
  }
  info("Streamline: the direct queue was made through the device proxy (frame generation)");
  Statics& st = statics();
  bool kept = false;
  {
    std::lock_guard g(st.lock);
    if (!st.proxies) {
      st.proxies = Proxies{proxy_device, proxy_queue};
      kept = true;
    }
  }
  if (!kept) {
    // Already set: this pair is let go, its fields in order.
    release(proxy_device);
    release(proxy_queue);
  }
  return native;
}

std::optional<abi::FrameToken*> frame_token(const Sl& sl, u32 index) {
  abi::FrameToken* token = nullptr;
  const i32 code = sl.get_new_frame_token(&token, &index);
  if (code == 0 && token != nullptr) return token;
  return std::nullopt;
}

// ---- part 2: frame generation at the present ----

struct State {
  // Frame generation on, and the frames generated to each it was asked.
  bool on = false;
  u32 generated = 0;
  // The most the card generates natively, as DLSS-G reported (0 not asked yet).
  u32 native_most = 0;
  // The most the card generates, within DLSS-G and MFG unlocker limits (0 not asked yet).
  u32 most = 0;
  // slDLSSGSetOptions stepped down from a rejected higher count.
  bool stepped_down = false;
  // The input copies tagged last: kept until a later present.
  std::deque<std::shared_ptr<void>> kept;
  // Render, motion-vector and output sizes of the last usable present.
  std::optional<std::array<std::array<u32, 2>, 3>> previous_sizes;
  // The run of tagged presents that decides when generation is switched on.
  detail::OnSettle settle;
};

std::mutex g_state_lock;
std::optional<State> g_state;
std::atomic<u32> g_fg_per{1};
std::atomic<u32> g_fg_status{0};
std::atomic<u64> g_tagged{0};
std::atomic<u64> g_untagged{0};
std::atomic<u64> g_shown{0};
std::atomic<u64> g_presents{0};

// The once! sites of the present side.
enum OnceSite : usize { kOnceNoReflex, kOnceNoToken, kOnceConstants, kOnceTag, kOnceFirstTagged, kOncePresentError, kOnces };
std::array<std::atomic<bool>, kOnces> g_once{};
bool first_time(OnceSite site) { return !g_once[site].exchange(true); }

void debug(const std::string& text) { say(0, "", text); }

u32 asked_count() { return calls().asked_count ? calls().asked_count() : 0; }
std::optional<Frame> for_streamline(bool enabled) {
  return calls().for_streamline ? calls().for_streamline(enabled) : std::nullopt;
}
void try_unlock() {
  if (calls().try_unlock_loaded_providers) {
    calls().try_unlock_loaded_providers();
  } else {
    mfg::try_unlock_loaded_providers();
  }
}
u32 effective_max(u32 native_most) {
  return calls().effective_max_generated ? calls().effective_max_generated(native_most)
                                         : mfg::effective_max_generated(native_most);
}
bool gate_patched() { return calls().gate_patched ? calls().gate_patched() : mfg::gate_patched(); }
std::optional<std::string> status_note() { return calls().status_note ? calls().status_note() : mfg::status_note(); }

// Rust's Display of an f32: fsr's digits, and NaN, inf, -inf as the Rust says them (fsr::detail::f32_text has no
// non-finite case).
std::string f32_display(f32 v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  return fsr::detail::f32_text(v);
}
std::string sizes_debug(std::array<u32, 2> v) { return std::format("[{}, {}]", v[0], v[1]); }
std::string f32s_debug(std::array<f32, 2> v) {
  return std::format("[{}, {}]", detail::f32_debug(v[0]), detail::f32_debug(v[1]));
}

void switch_to(const Functions& functions, State& state, bool on_asked, u32 wanted, std::array<u32, 2> size) {
  const abi::SlDlssgSetOptions set_options = functions.dlssg_set_options;
  if (set_options == nullptr) return;
  const abi::ViewportHandle viewport = abi::ViewportHandle::make(kViewportFg);
  const bool on = on_asked && wanted != 0;
  if (on && state.native_most == 0) {
    try_unlock();
    abi::DlssgOptions options = abi::DlssgOptions::make(abi::kDlssgOn);
    options.num_back_buffers = buffers();
    options.color_width = size[0];
    options.color_height = size[1];
    abi::DlssgState s{};
    const i32 code = functions.dlssg_get_state != nullptr ? functions.dlssg_get_state(&viewport, &s, &options) : -1;
    try_unlock();
    const u32 native_most = code == 0 ? std::clamp(s.num_frames_to_generate_max, 1u, 5u) : 1u;
    state.native_most = native_most;
    state.most = std::clamp(effective_max(native_most), 1u, 5u);
    info(std::format("Streamline: DLSS Frame Generation: most frames generated to each on this card most={} "
                     "native_most={} code={}",
                     state.most, native_most, code));
  } else if (on && state.native_most != 0 && !state.stepped_down) {
    const u32 refreshed = std::clamp(effective_max(state.native_most), 1u, 5u);
    if (refreshed != state.most) state.most = refreshed;
  }
  const u32 generated = on ? std::min(wanted, std::max(state.most, 1u)) : 0;
  if (on == state.on && generated == state.generated) return;
  if (on) try_unlock();
  const auto try_set = [&](bool enable, u32 gen_count) -> i32 {
    abi::DlssgOptions options = abi::DlssgOptions::make(enable ? abi::kDlssgOn : abi::kDlssgOff);
    options.num_frames_to_generate = std::max(gen_count, 1u);
    options.flags = abi::kDlssgRetainResourcesWhenOff;
    options.num_back_buffers = buffers();
    options.color_width = size[0];
    options.color_height = size[1];
    options.on_error_callback = &detail::present_error;
    return set_options(&viewport, &options);
  };
  const bool was_on = state.on;
  const i32 code = try_set(on, generated);
  info(std::format("Streamline: DLSS Frame Generation switched on={} times={} code={} result={}", on,
                   on ? generated + 1 : 1, code, abi::result_name(code)));
  if (code == abi::kResultOk || code == abi::kResultWarnOutOfVram) {
    if (on && !was_on) try_unlock();
    state.on = on;
    state.generated = generated;
    if (on && !gate_patched()) {
      try_unlock();
      const u32 unlocked = std::clamp(effective_max(std::max(state.native_most, 1u)), 1u, 5u);
      if (unlocked > state.most) {
        state.most = unlocked;
        info(std::format("Streamline: DLSS Frame Generation: Ada MFG gate unlocked after provider load most={}",
                         state.most));
      }
    }
    if (!on) g_fg_per.store(1, std::memory_order_relaxed);
    return;
  }
  if (on && generated > 1) {
    std::vector<u32> fallbacks;
    const u32 native = std::clamp(state.native_most, 1u, 5u);
    if (generated > native) fallbacks.push_back(native);
    const u32 last = fallbacks.empty() ? generated : fallbacks.back();
    if (last > 1) fallbacks.push_back(1);
    for (const u32 fallback : fallbacks) {
      const i32 got = try_set(true, fallback);
      warn(std::format("Streamline: slDLSSGSetOptions stepped down generated frames requested_times={} "
                       "fallback_times={} code={} result={}",
                       generated + 1, fallback + 1, got, abi::result_name(got)));
      if (got == abi::kResultOk || got == abi::kResultWarnOutOfVram) {
        state.on = true;
        state.generated = fallback;
        state.most = std::min(state.most, fallback);
        state.stepped_down = true;
        return;
      }
    }
  }
}

}  // namespace

void set_slfg_calls(const SlfgCalls& c) noexcept {
  std::lock_guard g(g_calls_lock);
  g_calls = c;
}
const SlfgCalls& slfg_calls() noexcept { return g_calls; }

bool asks_streamline(std::optional<std::string_view> value) {
  static constexpr std::array<std::string_view, 3> kBackends{"ngx", "streamline", "sl"};
  const auto backend = switches::word_in("LARP_FG_BACKEND", value, kBackends);
  return backend && (*backend == "streamline" || *backend == "sl");
}

bool backend_streamline() {
  Statics& st = statics();
  {
    std::lock_guard g(st.lock);
    if (st.backend_on) return *st.backend_on;
  }
  const auto value = env("LARP_FG_BACKEND");
  const bool on = asks_streamline(value ? std::optional<std::string_view>(*value) : std::nullopt);
  if (on) info("frame generation: Streamline backend asked for (LARP_FG_BACKEND=streamline)");
  const bool answer = on || g_preferred.load(std::memory_order_acquire);
  std::lock_guard g(st.lock);
  if (!st.backend_on) st.backend_on = answer;
  return *st.backend_on;
}

void prefer() noexcept { g_preferred.store(true, std::memory_order_release); }

bool live() noexcept {
  return g_fg_ready.load(std::memory_order_acquire) && g_swap_chain_proxied.load(std::memory_order_acquire);
}
bool ready() noexcept { return g_fg_ready.load(std::memory_order_acquire); }
bool reflex_ready() noexcept { return g_reflex_ready.load(std::memory_order_acquire); }

u32 buffers() {
  Statics& st = statics();
  {
    std::lock_guard g(st.lock);
    if (st.buffers) return *st.buffers;
  }
  // std::env::var (UTF-8 only), trimmed, parsed as a u32, within 2..=8.
  u32 n = 4;
  if (const auto v = env("LARP_SL_BUFFERS"); v && wpath::is_str(*v)) {
    std::string_view t = switches::detail::trimmed(*v);
    if (t.starts_with('+')) t.remove_prefix(1);
    u64 value = 0;
    bool ok = !t.empty();
    for (const char c : t) {
      if (c < '0' || c > '9') {
        ok = false;
        break;
      }
      value = value * 10 + static_cast<u64>(c - '0');
      if (value > 0xFFFF'FFFFull) {
        ok = false;
        break;
      }
    }
    if (ok && value >= 2 && value <= 8) n = static_cast<u32>(value);
  }
  std::lock_guard g(st.lock);
  if (!st.buffers) st.buffers = n;
  return *st.buffers;
}

std::optional<std::string> dir() { return runtime_dir(calls()); }

std::expected<std::string, MissingFile> find_runtime() { return find_runtime(calls()); }

std::expected<std::string, MissingFile> find_runtime(const SlfgCalls& lookup) {
  auto found = runtime_dir(lookup);
  if (found && !is_file(wpath::join(*found, kInterposer), lookup)) found.reset();
  if (!found) {
    std::vector<std::string> searched;
    if (auto v = env_set(lookup, "LARP_STREAMLINE_DIR")) {
      searched.push_back(std::move(*v));
    } else {
      searched = usual_dirs(lookup);
    }
    return std::unexpected(MissingFile{kInterposer, std::move(searched)});
  }
  for (const std::string_view file : kPlugins) {
    if (!is_file(wpath::join(*found, file), lookup)) return std::unexpected(MissingFile{file, {*found}});
  }
  return std::move(*found);
}

void init() {
  Statics& st = statics();
  {
    std::lock_guard g(st.lock);
    if (st.init_done) return;
    st.init_done = true;
  }
  if (!backend_streamline()) return;
  if (auto done = load_and_init(); !done) {
    warn(std::format("Streamline frame generation (LARP_FG_BACKEND=streamline): {}; larp's own present stays",
                     done.error()));
    set_why_not(done.error());
  }
}

void* device_made(ID3D12Device* device) {
  if (!g_supported.load(std::memory_order_acquire)) return nullptr;
  const Luid made = calls().adapter_luid ? calls().adapter_luid(device) : Luid{};
  std::optional<Luid> checked;
  {
    Statics& st = statics();
    std::lock_guard g(st.lock);
    checked = st.checked_on;
  }
  if (auto why = detail::another_card(checked, made)) {
    g_supported.store(false, std::memory_order_release);
    warn(std::format("Streamline frame generation: {}; larp's own present stays", *why));
    set_why_not(std::move(*why));
    return nullptr;
  }
  const auto sl = sl_of();
  if (!sl) return nullptr;
  if (const i32 code = sl->set_d3d_device(device); code != 0) {
    warn(std::format("Streamline: slSetD3DDevice failed: {} ({}); frame generation through it stays off",
                     abi::result_name(code), code));
    return nullptr;
  }
  const auto function = [&](u32 feature, const char* name) -> void* {
    void* f = nullptr;
    const i32 code = sl->get_feature_function(feature, name, &f);
    if (code != 0 || f == nullptr) {
      warn(std::format("Streamline: no {} ({}, {})", name, abi::result_name(code), code));
      return nullptr;
    }
    return f;
  };
  Functions functions;
  functions.dlssg_set_options =
      reinterpret_cast<abi::SlDlssgSetOptions>(function(abi::kFeatureDlssG, "slDLSSGSetOptions"));
  functions.dlssg_get_state = reinterpret_cast<abi::SlDlssgGetState>(function(abi::kFeatureDlssG, "slDLSSGGetState"));
  functions.reflex_set_options =
      reinterpret_cast<abi::SlReflexSetOptions>(function(abi::kFeatureReflex, "slReflexSetOptions"));
  functions.reflex_sleep = reinterpret_cast<abi::SlReflexSleep>(function(abi::kFeatureReflex, "slReflexSleep"));
  functions.pcl_set_marker = reinterpret_cast<abi::SlPclSetMarker>(function(abi::kFeaturePcl, "slPCLSetMarker"));
  log_version(*sl, abi::kFeatureDlssG, "DLSS Frame Generation");
  log_version(*sl, abi::kFeatureReflex, "Reflex");
  const bool reflex = functions.reflex_set_options != nullptr && functions.reflex_sleep != nullptr &&
                      functions.pcl_set_marker != nullptr;
  const bool have = reflex && functions.dlssg_set_options != nullptr && functions.dlssg_get_state != nullptr;
  {
    Statics& st = statics();
    std::lock_guard g(st.lock);
    if (!st.functions) st.functions = functions;
  }
  g_reflex_ready.store(reflex, std::memory_order_release);
  void* queue = have ? proxied_queue(*sl, device) : nullptr;
  g_fg_ready.store(queue != nullptr, std::memory_order_release);
  if (queue == nullptr) warn("Streamline: DLSS Frame Generation stays off: the device hand-over did not complete");
  return queue;
}

std::optional<std::pair<void*, void*>> swap_chain_factory(void* factory) {
  if (!g_fg_ready.load(std::memory_order_acquire)) return std::nullopt;
  const auto sl = sl_of();
  if (!sl) return std::nullopt;
  void* queue = nullptr;
  {
    Statics& st = statics();
    std::lock_guard g(st.lock);
    if (!st.proxies) return std::nullopt;
    queue = st.proxies->queue;
  }
  if (calls().add_ref) calls().add_ref(queue);
  void* raw = factory;
  const i32 code = sl->upgrade_interface(&raw);
  if (code != 0 || raw == nullptr || raw == factory) {
    warn(std::format("Streamline: the DXGI factory was not upgraded: {} ({})", abi::result_name(code), code));
    g_fg_ready.store(false, std::memory_order_release);
    release(queue);
    return std::nullopt;
  }
  return std::pair{raw, queue};
}

void swap_chain_made(bool proxied, const WinError* error) {
  g_swap_chain_proxied.store(proxied, std::memory_order_release);
  if (proxied) {
    const u32 n = buffers();
    info(std::format(
        "Streamline: our swap chain is Streamline's proxy; DLSS Frame Generation runs on its presents buffers={}", n));
  } else {
    g_fg_ready.store(false, std::memory_order_release);
    warn(std::format("Streamline: the swap chain could not be made through the proxy; made as before, frame "
                     "generation off error={}",
                     error != nullptr ? host::error_text(*error) : std::string()));
  }
}

i32 reflex_set(u32 mode) {
  const auto functions = functions_of();
  if (!functions || functions->reflex_set_options == nullptr) return -1;
  abi::ReflexOptions options{};
  options.base = abi::BaseStructure::make(abi::kReflexOptions, 1);
  options.mode = mode;
  options.frame_limit_us = 0;
  options.use_markers_to_optimize = false;
  options.virtual_key = 0;
  options.id_thread = 0;
  return functions->reflex_set_options(&options);
}

i32 reflex_sleep(u64 frame) {
  const auto sl = sl_of();
  const auto functions = functions_of();
  if (!sl || !functions || functions->reflex_sleep == nullptr) return -1;
  const auto token = frame_token(*sl, detail::index(frame));
  if (!token) return -1;
  return functions->reflex_sleep(*token);
}

i32 pcl_marker(u64 frame, u32 kind) {
  const auto sl = sl_of();
  const auto functions = functions_of();
  if (!sl || !functions || functions->pcl_set_marker == nullptr) return -1;
  const auto token = frame_token(*sl, detail::index(frame));
  if (!token) return -1;
  return functions->pcl_set_marker(kind, *token);
}

void before_present(u64 frame, std::array<u32, 2> size) {
  if (!live()) return;
  const auto sl = sl_of();
  const auto functions = functions_of();
  if (!sl || !functions) return;
  g_presents.fetch_add(1, std::memory_order_relaxed);
  const u32 wanted = asked_count();
  std::lock_guard g(g_state_lock);
  if (!g_state) g_state.emplace();
  State& state = *g_state;
  std::optional<Frame> inputs = for_streamline(wanted != 0 && frame != 0);
  const auto previous_sizes = std::exchange(state.previous_sizes, std::nullopt);
  if (frame == 0) {
    // Reflex is not active: no frame number, no markers, no generation.
    if (wanted != 0 && first_time(kOnceNoReflex)) {
      warn("Streamline: a present without a Reflex frame number (Reflex refused?): frame generation needs Reflex");
    }
    (void)detail::settled_on(state.settle, false, state.on);
    switch_to(*functions, state, false, wanted, size);
    return;
  }
  const auto token = frame_token(*sl, detail::index(frame));
  if (!token) {
    if (first_time(kOnceNoToken)) warn(std::format("Streamline: no frame token frame={}", frame));
    (void)detail::settled_on(state.settle, false, state.on);
    switch_to(*functions, state, false, wanted, size);
    return;
  }
  const abi::ViewportHandle viewport = abi::ViewportHandle::make(kViewportFg);
  std::optional<std::array<std::array<u32, 2>, 3>> sizes;
  if (inputs) sizes = std::array<std::array<u32, 2>, 3>{inputs->render, inputs->vectors_size, size};
  const auto tag = [&](const Frame& f) -> bool {
    const abi::Constants constants = f.constants(previous_sizes != sizes);
    if (const i32 code = sl->set_constants(&constants, *token, &viewport); code != 0) {
      if (first_time(kOnceConstants)) {
        warn(std::format("Streamline: slSetConstants: {} ({})", abi::result_name(code), code));
      }
      return false;
    }
    abi::Resource depth = abi::Resource::texture(f.depth, kInputState);
    abi::Resource vectors = abi::Resource::texture(f.vectors, kInputState);
    const std::array<abi::ResourceTag, 2> tags{
        abi::ResourceTag::make(&depth, abi::kBufferDepth, abi::kValidUntilPresent, abi::Extent::sized(f.render)),
        abi::ResourceTag::make(&vectors, abi::kBufferMotionVectors, abi::kValidUntilPresent,
                               abi::Extent::sized(f.vectors_size)),
    };
    if (const i32 code = sl->set_tag_for_frame(*token, &viewport, tags.data(), static_cast<u32>(tags.size()), nullptr);
        code != 0) {
      if (first_time(kOnceTag)) warn(std::format("Streamline: slSetTagForFrame: {} ({})", abi::result_name(code), code));
      return false;
    }
    if (first_time(kOnceFirstTagged)) {
      info(std::format("Streamline: the first frame with depth and motion vectors tagged render={} motion_vectors={} "
                       "back_buffer={} camera={} near={} far={} fov={} depth_inverted={} jitter={} mvec_scale={}",
                       sizes_debug(f.render), sizes_debug(f.vectors_size), sizes_debug(size), f.has_camera,
                       f32_display(constants.camera_near), f32_display(constants.camera_far),
                       f32_display(constants.camera_fov), constants.depth_inverted,
                       f32s_debug(constants.jitter_offset), f32s_debug(constants.mvec_scale)));
    }
    return true;
  };
  const bool tagged = inputs && tag(*inputs);
  if (!tagged && state.on) {
    // A menu, load or rejected input invalidates the previous tags.
    const std::array<abi::ResourceTag, 2> tags{
        abi::ResourceTag::make(nullptr, abi::kBufferDepth, abi::kValidUntilPresent, abi::Extent::sized(size)),
        abi::ResourceTag::make(nullptr, abi::kBufferMotionVectors, abi::kValidUntilPresent, abi::Extent::sized(size)),
    };
    (void)sl->set_tag_for_frame(*token, &viewport, tags.data(), static_cast<u32>(tags.size()), nullptr);
  }
  (tagged ? g_tagged : g_untagged).fetch_add(1, std::memory_order_relaxed);
  if (inputs) {
    state.kept.push_back(std::move(inputs->keep));
    if (state.kept.size() > 4) state.kept.pop_front();
  }
  switch_to(*functions, state, detail::settled_on(state.settle, tagged, state.on), wanted, size);
  if (tagged && state.on) state.previous_sizes = sizes;
}

void after_present() {
  if (!live()) return;
  const auto functions = functions_of();
  if (!functions || functions->dlssg_get_state == nullptr) return;
  bool on = false;
  {
    std::lock_guard g(g_state_lock);
    on = g_state && g_state->on;
  }
  if (!on) return;
  abi::DlssgState state{};
  const abi::ViewportHandle viewport = abi::ViewportHandle::make(kViewportFg);
  if (functions->dlssg_get_state(&viewport, &state, nullptr) != 0) return;
  g_fg_per.store(std::max(state.num_frames_actually_presented, 1u), std::memory_order_relaxed);
  g_shown.fetch_add(state.num_frames_actually_presented, std::memory_order_relaxed);
  const u32 before = g_fg_status.exchange(state.status, std::memory_order_relaxed);
  if (state.status != before) {
    warn(std::format("Streamline: DLSS Frame Generation status changed (0 ok, 1 output too small, 2 Reflex not seen, "
                     "4 HDR format, 8 constants invalid, 16 back buffer index not asked) status={:#x}",
                     state.status));
  }
}

void resizing() {
  if (!live()) return;
  const auto functions = functions_of();
  if (!functions || functions->dlssg_set_options == nullptr) return;
  std::lock_guard g(g_state_lock);
  if (g_state && g_state->on) {
    const abi::DlssgOptions options = abi::DlssgOptions::make(abi::kDlssgOff);
    const abi::ViewportHandle viewport = abi::ViewportHandle::make(kViewportFg);
    (void)functions->dlssg_set_options(&viewport, &options);
    g_state->on = false;
    g_state->generated = 0;
    g_state->previous_sizes.reset();
    g_fg_per.store(1, std::memory_order_relaxed);
  }
}

u32 shown_per_frame() noexcept { return live() ? g_fg_per.load(std::memory_order_relaxed) : 1; }

std::optional<std::string> status() {
  if (!backend_streamline()) return std::nullopt;
  {
    Statics& st = statics();
    std::lock_guard g(st.lock);
    if (st.why_not) return std::format("Streamline: {}.", *st.why_not);
  }
  if (!live()) return std::string("Streamline: not in (see the log).");
  std::string said;
  {
    std::lock_guard g(g_state_lock);
    if (g_state && g_state->on) {
      said = std::format("DLSS-G through Streamline: {}x (shown {}x).", g_state->generated + 1,
                         g_fg_per.load(std::memory_order_relaxed));
    } else {
      said = "DLSS-G through Streamline: off (on at the next frame with the upscaler's inputs).";
    }
  }
  if (const auto note = status_note()) {
    said += ' ';
    said += *note;
  }
  return said;
}

void line(f64 frames) {
  if (!live()) return;
  const u64 presents = g_presents.exchange(0, std::memory_order_relaxed);
  if (presents == 0) return;
  const f64 per = static_cast<f64>(presents) / std::fmax(frames, 1.0);
  const u64 tagged = g_tagged.exchange(0, std::memory_order_relaxed);
  const u64 untagged = g_untagged.exchange(0, std::memory_order_relaxed);
  const u64 shown = g_shown.exchange(0, std::memory_order_relaxed);
  debug(std::format("  Streamline frame generation: {} presents ({:.2f} per title frame), {} tagged, {} without "
                    "inputs, {} frames shown by DLSS-G, status {:#x}",
                    presents, per, tagged, untagged, shown, g_fg_status.load(std::memory_order_relaxed)));
}

namespace detail {

// Tagged presents in a row before generation is switched on again. The pairs seen in play were on for 0.12 to
// 0.2 s (5 to 8 presents at 38 frames a second); 12 is past those and a third of a second at that rate.
constexpr u32 kSettledRun = 12;
std::atomic<u32> g_settled_run{kSettledRun};

void set_settled_run(u32 presents) noexcept {
  g_settled_run.store(presents == 0 ? kSettledRun : presents, std::memory_order_relaxed);
}

bool settled_on(OnSettle& settle, bool tagged, bool on_now) noexcept {
  const u32 run = g_settled_run.load(std::memory_order_relaxed);
  settle.tagged_run = tagged ? std::min(settle.tagged_run, run - 1) + 1 : 0;
  const bool first = !settle.been_on;
  settle.been_on = settle.been_on || on_now;
  if (!tagged) return false;
  // On already: it stays on while the inputs come. The first switch of a run is not held back: nothing was on
  // to be reset, and the world's first frames get generation as before.
  if (on_now || first) {
    settle.been_on = true;
    return true;
  }
  return settle.tagged_run >= run;
}

std::optional<usize> first_tried(const std::vector<std::optional<AdapterDesc>>& listed) {
  for (usize i = 0; i < listed.size(); ++i) {
    if (!listed[i] || (listed[i]->flags & kAdapterFlagSoftware) == 0) return i;
  }
  return std::nullopt;
}

std::optional<std::string> another_card(std::optional<Luid> checked, Luid made) {
  if (!checked) return std::nullopt;
  if (*checked != made) return std::string("the device was made on a different card from the one checked");
  return std::nullopt;
}

std::vector<std::string> plugin_search_paths(const std::string& streamline_dir,
                                             const std::optional<std::string>& dlss_dir) {
  const std::string primary = absolute(streamline_dir).value_or(streamline_dir);
  std::vector<std::string> dirs{primary};
  if (dlss_dir) {
    const std::string secondary = absolute(*dlss_dir).value_or(*dlss_dir);
    if (!same_path(primary, secondary)) dirs.push_back(secondary);
  }
  return dirs;
}

bool same_path(const std::string& a, const std::string& b) {
  // Both asked, as the Rust's tuple does.
  const auto ca = canonicalize(a);
  const auto cb = canonicalize(b);
  if (ca && cb) return wpath::same(*ca, *cb);
  const auto norm = [](const std::string& p) {
    std::string t = wpath::display(p);
    while (!t.empty() && (t.back() == '\\' || t.back() == '/')) t.pop_back();
    for (char& c : t) {
      if (c == '/') c = '\\';
      if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    }
    return t;
  };
  return norm(a) == norm(b);
}

void log_message(u32 kind, const char* message) {
  if (message == nullptr) return;
  const std::string lossy = host::detail::utf8_lossy(std::string_view(message));
  const std::string text(trim_end(lossy));
  // (Every plugin in the folder that was not asked for says so.)
  if (text.find("since it is was not requested by the host") != std::string::npos) return;
  if (kind == abi::kLogError || kind == abi::kLogWarn) {
    // A bound: Streamline repeats itself every frame when unhappy.
    const u64 n = g_log_said.fetch_add(1, std::memory_order_relaxed);
    if (n < 200 || n % 1000 == 0) say(kind == abi::kLogError ? 3 : 2, "streamline", text);
  } else {
    say(0, "streamline", text);
  }
}

void present_error(const i32* error) {
  const i32 code = error != nullptr ? *error : 0;
  if (first_time(kOncePresentError)) {
    warn(std::format("Streamline: DLSS Frame Generation: a present failed hresult={:#x}", static_cast<u32>(code)));
  }
}

std::string f32_debug(f32 v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  const f32 a = std::fabs(v);
  if (v == 0 || (a >= 1e-4f && a < 1e16f)) {
    std::string t = fsr::detail::f32_text(v);
    if (t.find('.') == std::string::npos) t += ".0";
    return t;
  }
  // Exponent form: the shortest digits, "1.5e-5", "1e16".
  char buf[64];
  const auto r = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::scientific);
  std::string t(buf, r.ptr);
  const usize e = t.find('e');
  std::string mant = t.substr(0, e);
  std::string exp = t.substr(e + 1);
  bool neg = false;
  if (!exp.empty() && (exp[0] == '+' || exp[0] == '-')) {
    neg = exp[0] == '-';
    exp.erase(0, 1);
  }
  while (exp.size() > 1 && exp[0] == '0') exp.erase(0, 1);
  return mant + "e" + (neg ? "-" : "") + exp;
}

void reset_for_tests() {
  {
    // The present's state dropped: its kept inputs let go in order.
    std::lock_guard g(g_state_lock);
    if (g_state) {
      while (!g_state->kept.empty()) g_state->kept.pop_front();
    }
    g_state.reset();
  }
  g_fg_per = 1;
  g_fg_status = 0;
  g_tagged = 0;
  g_untagged = 0;
  g_shown = 0;
  g_presents = 0;
  for (auto& o : g_once) o = false;
  Statics& st = statics();
  {
    std::lock_guard g(st.lock);
    st.backend_on.reset();
    st.buffers.reset();
    st.init_done = false;
    st.sl.reset();
    st.functions.reset();
    st.why_not.reset();
    st.checked_on.reset();
    st.proxies.reset();
  }
  g_preferred = false;
  g_supported = false;
  g_fg_ready = false;
  g_reflex_ready = false;
  g_swap_chain_proxied = false;
  g_log_said = 0;
}

}  // namespace detail

}  // namespace larp::gpu::slfg
