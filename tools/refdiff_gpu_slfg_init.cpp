// refdiff gpu-slfg-init <n> and gpu-slfg-present <n> (the second at the end of the file).
// gpu-slfg-init: slfg.rs part 1 (slfg.cpp: the backend's choice, the folder and its files, the load and
// slInit with the adapter checks, the device hand-over and its proxies, frame tokens and Reflex) against the Rust's
// (rd13's own crate: slfg.rs 47-64, 73-588, 640-812 and slfg/abi.rs verbatim but for the stand-ins, the same driver).
// The SlfgCalls entries here are the Rust's stand-ins: the environment, the executable's folder, the file system's
// answers from the world's sets (one in 40 turned over), absolute and canonicalize, the model folder, the loader,
// WinVerifyTrust (both calls said), DXGI's factories and cards, the device's LUID and queue (ids with a reference
// count, " fr<id>" where one reaches 0). Streamline's exports are the same extern "C" stand-ins on both sides, each
// saying what it gets and answering by the world (one failure point failing one call in its odds). One world at a
// time (" Z", one case in 16): the process statics forgotten, then the world (" w...") and prefer() one in four. Then
// 1-6 steps (driver_slfg.rs lists them) and live/ready/reflex_ready. Never two draws of the Mix in one expression.
// shader_replace.h first: windows.h (through host_device.h) defines `interface`, a name it uses.
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/slfg.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/host_device.h"

namespace {

using namespace larp;
namespace sl = larp::gpu::slfg;
namespace abi = larp::gpu::slfg::abi;
namespace ho = larp::gpu::host;
namespace wpath = larp::gpu::shader_replace::wpath;

struct Mix {
  u64 s = 0x51f6'0001;
  u64 next() {
    s += 0x9e37'79b9'7f4a'7c15ull;
    u64 z = s;
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
};
Mix g_mix;
u32 r(u32 n) { return static_cast<u32>(g_mix.next() % n); }

std::string g_said;
template <class... A>
void said(std::format_string<A...> f, A&&... a) {
  g_said += std::format(f, std::forward<A>(a)...);
}

constexpr std::array<u32, 8> kCodes{0x8007'0057, 0x8007'000E, 0x887A'0005, 0x8000'4005,
                                    0x887A'0006, 0xD000'0022, 0x1234'5678, 0};
constexpr std::array<u32, 4> kFails{0x8007'0057, 0x8000'4005, 0x887A'0005, 0x8007'000E};
constexpr std::array<std::string_view, 4> kMsgs{"stand-in: the device said no", "a \"quoted\" \\ name\twith a tab",
                                                "two\nlines\r\nand an \xc3\xa9", "trailing spaces   "};

ho::WinError err() {
  const u32 k = r(10);
  if (k < 2) {
    const usize c = r(4);
    const usize m = r(4);
    return ho::error_new(static_cast<i32>(kFails[c]), kMsgs[m]);
  }
  if (k == 2) return ho::error_empty();
  const usize c = r(8);
  return ho::error_from_hresult(static_cast<i32>(kCodes[c]));
}

// ---- the world ----
constexpr u32 kLoad = 1, kProc = 2, kInit = 3, kSupport = 4, kReq = 5, kFactory = 6, kFirst = 7, kSetDev = 8,
              kFunc = 9, kUpgrade = 10, kQueue = 11, kNative = 12, kToken = 13, kVerify = 14, kAbs = 15,
              kVersion = 16;
constexpr std::array<u32, 22> kFailSet{0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
constexpr std::array<u32, 3> kOddsSet{1, 2, 4};
u32 g_fail = 0;
u32 g_odds = 1;
u32 g_missing = 0;

bool fails(u32 p) { return g_fail == p && r(g_odds) == 0; }

constexpr std::array<i32, 12> kSlCodes{1, 2, 5, 7, 21, 26, 32, 39, 40, -1, 1000, 255};
i32 code() { return kSlCodes[r(12)]; }

// `¤` (U+00A4) stands for a lone surrogate (U+D800, WTF-8 ED A0 80).
std::string os(std::string_view s) {
  std::string out;
  for (usize i = 0; i < s.size(); ++i) {
    if (s.substr(i).starts_with("\xC2\xA4")) {
      out += "\xED\xA0\x80";
      ++i;
    } else {
      out += s[i];
    }
  }
  return out;
}
std::optional<std::string> os_opt(std::optional<std::string_view> s) {
  if (!s) return std::nullopt;
  return os(*s);
}

constexpr std::array<std::string_view, 6> kEnvNames{"LARP_FG_BACKEND",    "LARP_SL_BUFFERS",        "LARP_STREAMLINE_DIR",
                                                    "LARP_DLSS_PATH",     "LARP_STREAMLINE_VERIFY", "LARP_STREAMLINE_LOG"};
using V = std::optional<std::string_view>;
constexpr std::array<V, 10> kBackends{std::nullopt, "streamline", "streamline", "sl", " SL\t", "Streamline", "ngx",
                                      "bogus",      "",           "s\xC2\xA4"};
constexpr std::array<V, 14> kBuffers{std::nullopt, "2",  "8", "9",
                                     "1",          "+3", " 5 ", "-2",
                                     "4294967296", "007", "", "x",
                                     "\xE3\x80\x80" "6", "6\xC2\xA4"};
constexpr std::array<std::string_view, 9> kPaths{
    "C:\\games\\bin\\streamline",   "C:\\games\\bin\\dlss",  "D:/sl/", "sl", "C:\\caf\xC3\xA9\\sl",
    "C:\\bad\xC2\xA4\\sl", "\\\\?\\C:\\long\\sl", "C:\\GAMES\\BIN\\STREAMLINE\\", ""};
constexpr int kNone = -1;
constexpr std::array<int, 11> kSlDirs{kNone, kNone, kNone, 0, 2, 3, 4, 5, 6, 7, 8};
constexpr std::array<int, 7> kDlssPaths{kNone, kNone, 1, 0, 3, 5, 8};
constexpr std::array<V, 7> kVerifies{std::nullopt, std::nullopt, "0", " 0 ", "1", "00", "0\xC2\xA4"};
constexpr std::array<V, 7> kLogs{std::nullopt, std::nullopt, std::nullopt, "0", "", "C:\\logs", "C:\\l\xC2\xA4g"};
constexpr std::array<V, 5> kExes{"C:\\games\\bin", "D:/larp", "rel", std::nullopt, "C:\\caf\xC3\xA9\\b"};
constexpr std::array<int, 6> kModels{kNone, 1, 0, 3, 4, 7};
constexpr std::array<std::string_view, 3> kLoadErrors{"The specified module could not be found. (os error 126)",
                                                      "Access is denied. (os error 5)",
                                                      "caf\xC3\xA9\ttab (os error 193)"};

std::array<std::optional<std::string>, 6> g_env;
V g_exe;
std::optional<std::string> g_model;
std::set<std::string> g_files, g_dirs;

std::optional<std::string> path_of(int i) {
  if (i == kNone) return std::nullopt;
  return os(kPaths[static_cast<usize>(i)]);
}

std::optional<std::string> env_value(usize k) {
  switch (k) {
    case 0: return os_opt(kBackends[r(10)]);
    case 1: return os_opt(kBuffers[r(14)]);
    case 2: return path_of(kSlDirs[r(11)]);
    case 3: return path_of(kDlssPaths[r(7)]);
    case 4: return os_opt(kVerifies[r(7)]);
    default: return os_opt(kLogs[r(7)]);
  }
}

struct Card {
  bool software = false;
  usize luid = 0;
  usize name = 0;
  bool desc_ok = true;
};
constexpr std::array<sl::Luid, 3> kLuids{sl::Luid{0x1234, 0}, sl::Luid{0x5678, 1}, sl::Luid{0x1234, -1}};
std::vector<Card> g_cards;
bool g_f1 = true, g_e1 = true;
Card g_first;
sl::Luid g_dev_luid{};

Card card() {
  Card c;
  c.software = r(3) == 0;
  c.luid = r(4) == 0 ? r(3) : 0;
  c.name = r(5);
  c.desc_ok = r(6) != 0;
  return c;
}

std::u16string description(usize name) {
  std::u16string d(128, u'\0');
  std::u16string text;
  switch (name) {
    case 0: text = u"Stand-in GPU 9000"; break;
    case 1: text = u"caf\u00e9 card \U0001F600"; break;
    case 2: text = std::u16string{char16_t{0x41}, char16_t{0xD800}, char16_t{0x42}, char16_t{0xDC00}, char16_t{0x43}}; break;
    case 3: text = std::u16string(128, u'X'); break;
    default: break;
  }
  d.replace(0, text.size(), text);
  return d;
}
sl::AdapterDesc desc_of(const Card& c) {
  return sl::AdapterDesc{description(c.name), c.software ? 2u : 0u, kLuids[c.luid]};
}

void sb_world() {
  for (usize k = 0; k < 6; ++k) g_env[k] = env_value(k);
  const usize e = r(5);
  g_exe = kExes[e];
  const usize m = r(6);
  g_model = kModels[m] == kNone ? std::nullopt : std::optional(wpath::display(*path_of(kModels[m])));
  const u32 home_k = r(6);
  std::optional<std::string> home;
  switch (home_k) {
    case 0: home = g_env[2]; break;
    case 1: if (g_exe) home = wpath::join(*g_exe, "streamline"); break;
    case 2: if (g_exe) home = wpath::join(*g_exe, "dlss"); break;
    case 3: home = g_env[3]; break;
    case 4: home = std::string(kPaths[0]); break;
    default: break;
  }
  const bool interposer = r(8) != 0;
  const usize missing = r(4) == 0 ? r(4) : 9;
  const bool second = r(3) == 0;
  g_files.clear();
  if (home) {
    if (interposer) g_files.insert(wpath::display(wpath::join(*home, "sl.interposer.dll")));
    const std::array<std::string_view, 4> plugins{"sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll"};
    for (usize i = 0; i < plugins.size(); ++i) {
      if (i != missing) g_files.insert(wpath::display(wpath::join(*home, plugins[i])));
    }
  }
  if (second && g_exe) g_files.insert(wpath::display(wpath::join(wpath::join(*g_exe, "dlss"), "sl.interposer.dll")));
  const bool model_dir = r(4) != 0;
  g_dirs.clear();
  if (model_dir && g_model) g_dirs.insert(*g_model);
  const usize f = r(22);
  g_fail = kFailSet[f];
  const usize o = r(3);
  g_odds = kOddsSet[o];
  g_missing = r(11);
  const u32 n = r(4);
  g_cards.clear();
  for (u32 i = 0; i < n; ++i) g_cards.push_back(card());
  g_f1 = r(8) != 0;
  g_e1 = r(8) != 0;
  g_first = card();
  said(" w{},{},{},{},{},{},{},{},{},{},{},{}", e, m, home ? wpath::display(*home) : std::string("-"),
       interposer ? 1 : 0, missing, second ? 1 : 0, model_dir ? 1 : 0, kFailSet[f], kOddsSet[o], n, g_f1 ? 1 : 0,
       g_e1 ? 1 : 0);
}

// ---- objects ----
usize g_next_id = 1;
std::map<usize, i64> g_refs;

void* alloc() {
  const usize id = g_next_id++;
  g_refs[id] = 1;
  return reinterpret_cast<void*>(id << 4);
}
usize id(const void* p) { return reinterpret_cast<usize>(p) >> 4; }
void sb_add_ref(void* object) { ++g_refs.at(id(object)); }
void sb_release(void* object) {
  const usize i = id(object);
  auto it = g_refs.find(i);
  if (--it->second == 0) {
    g_refs.erase(it);
    said(" fr{}", i);
  }
}

std::string wtext(const u16* p) {
  usize n = 0;
  while (p[n] != 0) ++n;
  return ho::utf16_lossy(std::span<const u16>(p, n));
}
std::string wtext(const std::u16string& s) { return wtext(reinterpret_cast<const u16*>(s.c_str())); }

std::string ascii_lower(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
  }
  return s;
}

// ---- Streamline's exports ----
std::string base_text(const abi::BaseStructure& b) {
  const abi::StructType& k = b.kind;
  std::string s = std::format("{:08x}-{:04x}-{:04x}-", k.data1, k.data2, k.data3);
  for (const u8 x : k.data4) s += std::format("{:02x}", x);
  return std::format("{}v{}{}", s, b.version, b.next == nullptr ? "" : "+");
}
std::string cstr(const char* p) { return p == nullptr ? std::string("-") : std::string(p); }

constexpr std::array<const char*, 8> kMessages{
    "plugin loaded",
    "sl.dlss_g: low memory   ",
    "bad \xff\xfe utf8\n",
    "Ignoring plugin 'sl.nis' since it is was not requested by the host",
    "ideographic\xe3\x80\x80",
    "",
    "  leading kept",
    "tabs\t\r\n",
};

i32 x_never() {
  said(" ?");
  return 0;
}

i32 x_init(const abi::Preferences* prefs, u64 sdk) {
  const abi::Preferences& p = *prefs;
  said(" si{},{},{}", base_text(p.base), p.show_console ? 1 : 0, p.log_level);
  for (u32 i = 0; i < p.num_paths_to_plugins; ++i) said(",p{}", wtext(p.paths_to_plugins[i]));
  if (p.path_to_logs_and_data == nullptr) {
    said(",l-");
  } else {
    said(",l{}", wtext(p.path_to_logs_and_data));
  }
  said(",{}{}{},{:x},f", p.allocate_callback == nullptr ? 1 : 0, p.release_callback == nullptr ? 1 : 0,
       p.log_message_callback != nullptr ? 1 : 0, p.flags);
  for (u32 i = 0; i < p.num_features_to_load; ++i) said("{};", p.features_to_load[i]);
  said(",{},{},{},{},{},{:x}", p.application_id, p.engine, cstr(p.engine_version), cstr(p.project_id), p.render_api,
       sdk);
  if (p.log_message_callback != nullptr) {
    const u32 k = r(5);
    if (k == 0) {
      const u32 n = 1 + r(5);
      for (u32 i = 0; i < n; ++i) {
        const u32 kind = r(4);
        const usize m = r(8);
        p.log_message_callback(kind, kMessages[m]);
      }
    } else if (k == 1) {
      const bool flood = r(25) == 0;
      if (flood) {
        for (int i = 0; i < 1100; ++i) p.log_message_callback(1, "flood");
      }
    }
  }
  const i32 c = fails(kInit) ? code() : 0;
  said("={}", c);
  return c;
}

i32 x_is_feature_supported(u32 feature, const abi::AdapterInfo* info) {
  const abi::AdapterInfo& a = *info;
  said(" fs{},{},", feature, base_text(a.base));
  for (u32 i = 0; i < a.device_luid_size; ++i) said("{:02x}", a.device_luid[i]);
  said(",{},{}", a.device_luid_size, a.vk_physical_device == nullptr ? 1 : 0);
  const i32 c = fails(kSupport) ? code() : 0;
  said("={}", c);
  return c;
}

constexpr std::array<u32, 6> kReqFlags{0, 2, 8, 16, 24, 26};

i32 x_get_feature_requirements(u32 feature, abi::FeatureRequirements* out) {
  abi::FeatureRequirements& q = *out;
  said(" fq{},{},{}", feature, base_text(q.base), q.flags);
  if (fails(kReq)) {
    const i32 c = code();
    said("={}", c);
    return c;
  }
  const u32 a = r(3);
  const u32 b = r(3);
  const u32 c = r(100);
  const usize f = r(6);
  q.os_version_detected = abi::Version{10, 0, 19045 + a};
  q.os_version_required = abi::Version{10, 0, 19041};
  q.driver_version_detected = abi::Version{550 + b, c, 0};
  q.driver_version_required = abi::Version{560, 0, 0};
  q.flags = kReqFlags[f];
  said("=0");
  return 0;
}

i32 x_get_feature_version(u32 feature, abi::FeatureVersion* out) {
  abi::FeatureVersion& v = *out;
  said(" fv{},{}", feature, base_text(v.base));
  if (fails(kVersion)) {
    const i32 c = code();
    said("={}", c);
    return c;
  }
  const u32 a = r(15);
  const u32 b = r(3);
  const u32 c = r(2);
  const u32 d = r(10);
  v.version_sl = abi::Version{2, a, b};
  v.version_ngx = abi::Version{3 + c, d, 0};
  said("=0");
  return 0;
}

i32 x_upgrade_interface(void** raw) {
  said(" ug{}", id(*raw));
  if (fails(kUpgrade)) {
    switch (r(4)) {
      case 0: {
        const i32 c = code();
        said("=E{}", c);
        return c;
      }
      case 1:
        *raw = nullptr;
        said("=null");
        return 0;
      case 2:
        said("=same");
        return 0;
      default: {
        void* n = alloc();
        *raw = n;
        const i32 c = code();
        said("=E{},{}", c, id(n));
        return c;
      }
    }
  }
  void* n = alloc();
  *raw = n;
  said("={}", id(n));
  return 0;
}

i32 x_get_native_interface(void* proxy, void** native) {
  said(" gn{}", id(proxy));
  if (fails(kNative)) {
    if (r(2) == 0) {
      const i32 c = code();
      said("=E{}", c);
      return c;
    }
    *native = nullptr;
    said("=null");
    return 0;
  }
  void* n = alloc();
  *native = n;
  said("={}", id(n));
  return 0;
}

i32 x_dlssg_set_options(const abi::ViewportHandle* viewport, const abi::DlssgOptions* o);
i32 x_dlssg_get_state(const abi::ViewportHandle* viewport, abi::DlssgState* s, const abi::DlssgOptions* o);
i32 x_reflex_set_options(const abi::ReflexOptions* o);
i32 x_reflex_sleep(const abi::FrameToken* token);
i32 x_pcl_set_marker(u32 kind, const abi::FrameToken* token);

void* feature_function(std::string_view name) {
  if (name == "slDLSSGSetOptions") return reinterpret_cast<void*>(&x_dlssg_set_options);
  if (name == "slDLSSGGetState") return reinterpret_cast<void*>(&x_dlssg_get_state);
  if (name == "slReflexSetOptions") return reinterpret_cast<void*>(&x_reflex_set_options);
  if (name == "slReflexSleep") return reinterpret_cast<void*>(&x_reflex_sleep);
  if (name == "slPCLSetMarker") return reinterpret_cast<void*>(&x_pcl_set_marker);
  return nullptr;
}

i32 x_get_feature_function(u32 feature, const char* name_ptr, void** out) {
  const std::string name = cstr(name_ptr);
  said(" gf{},{}", feature, name);
  if (fails(kFunc)) {
    switch (r(3)) {
      case 0: {
        const i32 c = code();
        *out = nullptr;
        said("=E{}", c);
        return c;
      }
      case 1:
        *out = nullptr;
        said("=null");
        return 0;
      default: {
        const i32 c = code();
        *out = feature_function(name);
        said("=E{}+", c);
        return c;
      }
    }
  }
  *out = feature_function(name);
  said("=ok");
  return 0;
}

i32 x_get_new_frame_token(abi::FrameToken** token, const u32* index) {
  const u32 i = *index;
  said(" tk{}", i);
  if (fails(kToken)) {
    if (r(2) == 0) {
      const i32 c = code();
      said("=E{}", c);
      return c;
    }
    *token = nullptr;
    said("=null");
    return 0;
  }
  *token = reinterpret_cast<abi::FrameToken*>(static_cast<usize>(0x7000'0000) + i);
  said("=ok");
  return 0;
}

i32 x_set_d3d_device(void* device) {
  said(" sd{}", id(device));
  const i32 c = fails(kSetDev) ? code() : 0;
  said("={}", c);
  return c;
}

i32 answer() {
  const bool bad = r(6) == 0;
  const i32 c = bad ? code() : 0;
  said("={}", c);
  return c;
}

i32 x_reflex_set_options(const abi::ReflexOptions* o) {
  said(" ro{},{},{},{},{},{}", base_text(o->base), o->mode, o->frame_limit_us, o->use_markers_to_optimize ? 1 : 0,
       o->virtual_key, o->id_thread);
  return answer();
}
i32 x_reflex_sleep(const abi::FrameToken* token) {
  said(" rz{:x}", reinterpret_cast<usize>(token));
  return answer();
}
i32 x_pcl_set_marker(u32 kind, const abi::FrameToken* token) {
  said(" pc{},{:x}", kind, reinterpret_cast<usize>(token));
  return answer();
}

i32 x_set_constants(const abi::Constants* c, const abi::FrameToken* token, const abi::ViewportHandle* viewport);
i32 x_set_tag_for_frame(const abi::FrameToken* token, const abi::ViewportHandle* viewport, const abi::ResourceTag* tags,
                        u32 n, void* list);
i32 x_dlssg_set_options(const abi::ViewportHandle* viewport, const abi::DlssgOptions* o);
i32 x_dlssg_get_state(const abi::ViewportHandle* viewport, abi::DlssgState* s, const abi::DlssgOptions* o);

constexpr std::array<std::string_view, 11> kExports{
    "slInit",           "slIsFeatureSupported", "slSetTagForFrame",     "slGetFeatureRequirements",
    "slGetFeatureVersion", "slUpgradeInterface", "slSetConstants",      "slGetNativeInterface",
    "slGetFeatureFunction", "slGetNewFrameToken", "slSetD3DDevice"};

void* export_of(std::string_view name) {
  if (name == "slInit") return reinterpret_cast<void*>(&x_init);
  if (name == "slIsFeatureSupported") return reinterpret_cast<void*>(&x_is_feature_supported);
  if (name == "slGetFeatureRequirements") return reinterpret_cast<void*>(&x_get_feature_requirements);
  if (name == "slGetFeatureVersion") return reinterpret_cast<void*>(&x_get_feature_version);
  if (name == "slUpgradeInterface") return reinterpret_cast<void*>(&x_upgrade_interface);
  if (name == "slGetNativeInterface") return reinterpret_cast<void*>(&x_get_native_interface);
  if (name == "slGetFeatureFunction") return reinterpret_cast<void*>(&x_get_feature_function);
  if (name == "slGetNewFrameToken") return reinterpret_cast<void*>(&x_get_new_frame_token);
  if (name == "slSetD3DDevice") return reinterpret_cast<void*>(&x_set_d3d_device);
  if (name == "slSetTagForFrame") return reinterpret_cast<void*>(&x_set_tag_for_frame);
  if (name == "slSetConstants") return reinterpret_cast<void*>(&x_set_constants);
  return nullptr;
}

// ---- the SlfgCalls stand-ins ----
usize env_index(std::string_view name) {
  for (usize k = 0; k < kEnvNames.size(); ++k) {
    if (kEnvNames[k] == name) return k;
  }
  std::abort();
}

sl::SlfgCalls stand_ins() {
  sl::SlfgCalls c;
  c.env = [](std::string_view name) -> std::optional<std::string> {
    const usize k = env_index(name);
    said(" e{}", k);
    return g_env[k];
  };
  c.exe_dir = []() -> std::optional<std::string> {
    said(" xe");
    if (!g_exe) return std::nullopt;
    return std::string(*g_exe);
  };
  c.is_file = [](const std::string& p) {
    const std::string t = wpath::display(p);
    const bool yes = g_files.contains(t);
    const bool flip = r(40) == 0;
    const bool a = yes != flip;
    said(" if{}={}", t, a ? 1 : 0);
    return a;
  };
  c.is_dir = [](const std::string& p) {
    const std::string t = wpath::display(p);
    const bool yes = g_dirs.contains(t);
    const bool flip = r(40) == 0;
    const bool a = yes != flip;
    said(" id{}={}", t, a ? 1 : 0);
    return a;
  };
  c.absolute = [](const std::string& p) -> std::expected<std::string, std::string> {
    const std::string t = wpath::display(p);
    said(" ab{}", t);
    if (fails(kAbs)) {
      said("=E");
      return std::unexpected(std::string("stand-in: no current folder"));
    }
    if (r(8) == 0) {
      std::string out = "C:\\cwd\\" + t;
      said("={}", out);
      return out;
    }
    return p;
  };
  c.canonicalize = [](const std::string& p) -> std::optional<std::string> {
    const std::string t = wpath::display(p);
    said(" cn{}", t);
    switch (r(3)) {
      case 0: said("=E"); return std::nullopt;
      case 1: return p;
      default: {
        std::string low = ascii_lower(t);
        said("={}", low);
        return low;
      }
    }
  };
  c.model_folder = []() -> std::optional<std::string> {
    said(" mf");
    return g_model;
  };
  c.verify_trust = [](const std::u16string& file) -> i32 {
    const std::string path = wtext(file);
    said(" wv1,{}", path);
    i32 v = 0;
    if (fails(kVerify)) {
      constexpr std::array<u32, 3> kV{0x800B'0100, 0x800B'0101, 0x8009'6010};
      v = static_cast<i32>(kV[r(3)]);
    }
    said("={:x}", static_cast<u32>(v));
    said(" wv2,{}", path);
    return v;
  };
  c.load_library = [](const std::u16string& file) -> std::expected<void*, std::string> {
    said(" ll{},900", wtext(file));
    if (fails(kLoad)) {
      const usize k = r(3);
      said("=0");
      return std::unexpected(std::string(kLoadErrors[k]));
    }
    const usize i = g_next_id++;
    said("={}", i);
    return reinterpret_cast<void*>(i << 4);
  };
  c.get_proc = [](void*, const char* name) -> void* {
    said(" gp{}", name);
    usize at = kExports.size();
    for (usize i = 0; i < kExports.size(); ++i) {
      if (kExports[i] == name) at = i;
    }
    if (g_fail == kProc && at == g_missing) {
      said("=0");
      return nullptr;
    }
    return export_of(name);
  };
  c.free_library = [](void* module) { said(" fl{}", id(module)); };
  c.adapters_by_preference = []() -> std::optional<std::vector<std::optional<sl::AdapterDesc>>> {
    said(" f2,0");
    if (fails(kFactory)) {
      said("=E");
      return std::nullopt;
    }
    std::vector<std::optional<sl::AdapterDesc>> listed;
    for (u32 i = 0;; ++i) {
      said(" ea{},2", i);
      if (i >= g_cards.size()) {
        said("=E");
        break;
      }
      said(" d1{}", i);
      if (g_cards[i].desc_ok) {
        listed.push_back(desc_of(g_cards[i]));
      } else {
        said("=E");
        listed.push_back(std::nullopt);
      }
    }
    return listed;
  };
  c.first_adapter = []() -> std::optional<sl::AdapterDesc> {
    said(" f1");
    if (!g_f1) {
      said("=E");
      return std::nullopt;
    }
    said(" e10");
    if (!g_e1) {
      said("=E");
      return std::nullopt;
    }
    said(" d1f");
    const bool failed = fails(kFirst);
    if (failed) {
      said("=E");
      return std::nullopt;
    }
    return desc_of(g_first);
  };
  c.adapter_luid = [](ID3D12Device* device) -> sl::Luid {
    said(" lu{}", id(device));
    return g_dev_luid;
  };
  c.create_queue = [](void* device) -> std::expected<void*, ho::WinError> {
    said(" cq{},0,0,0,0", id(device));
    if (fails(kQueue)) {
      said("=E");
      return std::unexpected(err());
    }
    void* q = alloc();
    said("={}", id(q));
    return q;
  };
  c.add_ref = &sb_add_ref;
  c.release = &sb_release;
  c.log = [](int level, std::string_view target, const std::string& text) {
    constexpr std::string_view kLevels = "DIWE";
    const char l = kLevels[static_cast<usize>(level < 0 ? 0 : level > 3 ? 3 : level)];
    if (target.empty()) {
      said(" {}[{}]", l, text);
    } else {
      said(" {}[{}: {}]", l, target, text);
    }
  };
  return c;
}

// ---- driver ----
constexpr std::array<u64, 4> kFrames{0, 1, 0x1'0000'0000ull, ~u64{0}};

void world() {
  said(" Z");
  sl::detail::reset_for_tests();
  sb_world();
  const bool p = r(4) == 0;
  if (p) sl::prefer();
  said(" p{}", p ? 1 : 0);
}

void step() {
  const u32 k = r(20);
  switch (k) {
    case 0: {
      said(" bs");
      const bool b = sl::backend_streamline();
      said("={}", b ? 1 : 0);
      break;
    }
    case 1: {
      said(" bu");
      const u32 n = sl::buffers();
      said("={}", n);
      break;
    }
    case 2: {
      said(" di");
      const auto d = sl::dir();
      said("={}", d ? wpath::display(*d) : std::string("-"));
      break;
    }
    case 3: {
      said(" fn");
      const auto found = sl::find_runtime();
      if (found) {
        said("=ok{}", wpath::display(*found));
      } else {
        said("=no{}[", found.error().file);
        for (const std::string& p : found.error().searched) said("{}|", wpath::display(p));
        said("]");
      }
      break;
    }
    case 4:
    case 5:
      said(" in");
      sl::init();
      break;
    case 6:
    case 7: {
      const usize l = r(5) == 0 ? r(3) : 0;
      g_dev_luid = kLuids[l];
      void* d = alloc();
      said(" dm{},{}", id(d), l);
      void* q = sl::device_made(static_cast<ID3D12Device*>(d));
      if (q != nullptr) {
        said("=q{}", id(q));
        sb_release(q);
      } else {
        said("=-");
      }
      sb_release(d);
      break;
    }
    case 8: {
      void* f = alloc();
      said(" sf{}", id(f));
      const auto got = sl::swap_chain_factory(f);
      if (got) {
        said("=f{}q{}", id(got->first), id(got->second));
        sb_release(got->first);
        sb_release(got->second);
      } else {
        said("=-");
      }
      sb_release(f);
      break;
    }
    case 9: {
      const bool proxied = r(2) == 0;
      std::optional<ho::WinError> e;
      if (!proxied && r(2) == 0) e = err();
      said(" sm{}{}", proxied ? 1 : 0, e ? 1 : 0);
      sl::swap_chain_made(proxied, e ? &*e : nullptr);
      break;
    }
    case 10: {
      const u32 m = r(4);
      said(" rs{}", m);
      const i32 c = sl::reflex_set(m);
      said("={}", c);
      break;
    }
    case 11: {
      const u64 f = kFrames[r(4)];
      said(" rl{}", f);
      const i32 c = sl::reflex_sleep(f);
      said("={}", c);
      break;
    }
    case 12: {
      const u64 f = kFrames[r(4)];
      const u32 kind = r(8);
      said(" pm{},{}", f, kind);
      const i32 c = sl::pcl_marker(f, kind);
      said("={}", c);
      break;
    }
    case 13:
    case 14: {
      const u32 kind = r(4);
      const usize m = r(9);
      said(" lm{},{}", kind, m);
      sl::detail::log_message(kind, m == 8 ? nullptr : kMessages[m]);
      break;
    }
    case 15:
      said(" pf");
      sl::prefer();
      break;
    case 16: {
      const auto v = os_opt(kBackends[r(10)]);
      said(" as");
      const bool a = sl::asks_streamline(v ? std::optional<std::string_view>(*v) : std::nullopt);
      said("={}", a ? 1 : 0);
      break;
    }
    case 17: {
      const usize a = r(9);
      const usize b = r(10);
      said(" ps{},{}", a, b);
      const std::string pa = os(kPaths[a]);
      const std::optional<std::string> pb = b < 9 ? std::optional(os(kPaths[b])) : std::nullopt;
      const auto v = sl::detail::plugin_search_paths(pa, pb);
      said("=");
      for (const std::string& p : v) said("{}|", wpath::display(p));
      break;
    }
    case 18: {
      const usize e = r(6);
      auto v = env_value(e);
      said(" ev{}", e);
      g_env[e] = std::move(v);
      break;
    }
    default:
      said(" ff");
      for (int i = 0; i < 300; ++i) sl::detail::log_message(1, "flood");
      break;
  }
}

void one_case() {
  if (r(16) == 0) world();
  const u32 n = 1 + r(6);
  for (u32 i = 0; i < n; ++i) step();
  said(" |{}{}{}", sl::live() ? 1 : 0, sl::ready() ? 1 : 0, sl::reflex_ready() ? 1 : 0);
}

}  // namespace

int gpu_slfg_init_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-slfg-init") != 0) return -1;
  const u64 n = std::strtoull(argv[2], nullptr, 10);
  const sl::SlfgCalls before = sl::slfg_calls();
  sl::set_slfg_calls(stand_ins());
  world();
  std::string out;
  for (u64 k = 0; k < n; ++k) {
    if (k > 0) g_said.clear();
    one_case();
    out = std::format("c{}:{}\n", k, g_said);
    std::fwrite(out.data(), 1, out.size(), stdout);
  }
  sl::detail::reset_for_tests();
  sl::set_slfg_calls(before);
  return 0;
}

// gpu-slfg-present <n>: slfg.rs part 2 (before_present with its tags and constants, DLSS-G switched and stepped
// down, after_present, resizing, shown_per_frame, status, line) against the Rust's (slfg.rs 814-1123 verbatim as
// well, the same stand-ins; dlssfg's asked_count and for_streamline and mfg's four as stand-ins saying what they
// answer; once! sites forgotten with the world). One world at a time (" Z", one case in 12): the present's state
// dropped and the statics forgotten, a world where Streamline loads (" w..."), init, device_made, swap_chain_factory
// and swap_chain_made; then 1-6 steps (driver_slfg_present.rs lists them) and live/ready/reflex_ready.
namespace {

constexpr std::array<u32, 12> kFailPresent{0, 0, 0, 0, kToken, 17, 18, 19, 19, 20, kFunc, kUpgrade};
constexpr u32 kSetConst = 17, kTag = 18, kSetOpt = 19, kGetState = 20;
constexpr std::array<std::string_view, 3> kBackendsP{"sl", " SL ", "streamline"};
constexpr std::array<V, 4> kBuffersP{std::nullopt, "3", "8", "x"};

void world_present() {
  const usize b = r(3);
  const usize u = r(4);
  for (auto& e : g_env) e.reset();
  g_env[0] = os(kBackendsP[b]);
  g_env[1] = os_opt(kBuffersP[u]);
  g_env[2] = std::string("C:\\sl");
  g_env[4] = std::string("0");
  g_exe = std::nullopt;
  g_model.reset();
  g_files.clear();
  for (const char* f : {"sl.interposer.dll", "sl.common.dll", "sl.dlss_g.dll", "sl.reflex.dll", "sl.pcl.dll"}) {
    g_files.insert(std::string("C:\\sl\\") + f);
  }
  g_dirs.clear();
  const usize f = r(12);
  g_fail = kFailPresent[f];
  const usize o = r(3);
  g_odds = kOddsSet[o];
  g_missing = 0;
  g_cards = {Card{false, 0, 0, true}};
  g_f1 = true;
  g_e1 = true;
  g_first = Card{false, 0, 0, true};
  g_dev_luid = kLuids[0];
  said(" w{},{},{},{}", b, u, kFailPresent[f], kOddsSet[o]);
}

// Floats as bits: 0, -0, 0.5, 1, NaN, inf, 0.1, 1000, -2.5, 1e-5, 3e16, 0.0001.
constexpr std::array<u32, 12> kFloats{0x0000'0000, 0x8000'0000, 0x3f00'0000, 0x3f80'0000, 0x7fc0'0000, 0x7f80'0000,
                                      0x3dcc'cccd, 0x447a'0000, 0xc020'0000, 0x3727'c5ac, 0x5a55'3f75, 0x38d1'b717};
f32 fl() { return std::bit_cast<f32>(kFloats[r(12)]); }

constexpr std::array<u32, 7> kAsked{0, 1, 1, 2, 3, 5, 7};
constexpr std::array<std::array<u32, 2>, 3> kRenders{{{1920, 1080}, {1280, 720}, {0, 0}}};
u64 g_keeps = 0;

abi::Constants constants_of(bool reset) {
  said(" ct{}", reset ? 1 : 0);
  abi::Constants c{};
  c.base = abi::BaseStructure::make(abi::kConstants, 2);
  c.camera_view_to_clip[0][0] = fl();
  c.clip_to_prev_clip[3][2] = fl();
  const f32 j0 = fl();
  const f32 j1 = fl();
  c.jitter_offset = {j0, j1};
  const f32 m0 = fl();
  const f32 m1 = fl();
  c.mvec_scale = {m0, m1};
  c.camera_near = fl();
  c.camera_far = fl();
  c.camera_fov = fl();
  c.depth_inverted = static_cast<u8>(r(2));
  c.reset = reset ? 1 : 0;
  return c;
}

std::optional<sl::Frame> sb_for_streamline(bool enabled) {
  said(" fo{}", enabled ? 1 : 0);
  if (r(5) == 0) {
    said("=-");
    return std::nullopt;
  }
  const usize ri = r(3);
  const bool half = r(3) == 0;
  const std::array<u32, 2> render = kRenders[ri];
  const std::array<u32, 2> vectors_size = half ? std::array<u32, 2>{render[0] / 2, render[1] / 2} : render;
  const u64 k = g_keeps++;
  const usize d = 0x900 + r(4);
  const usize v = 0x910 + r(4);
  const bool camera = r(2) == 1;
  said("={},{},{},{},{},{}", d, v, ri, half ? 1 : 0, k, camera ? 1 : 0);
  sl::Frame f;
  f.depth = reinterpret_cast<void*>(d << 4);
  f.vectors = reinterpret_cast<void*>(v << 4);
  f.render = render;
  f.vectors_size = vectors_size;
  f.constants = [](bool reset) { return constants_of(reset); };
  f.has_camera = camera;
  f.keep = std::shared_ptr<void>(reinterpret_cast<void*>(static_cast<usize>(k) + 1),
                                 [k](void*) { said(" kd{}", k); });
  return f;
}

u64 bits_fnv(const std::vector<f32>& v) {
  u64 h = 0xcbf2'9ce4'8422'2325ull;
  for (const f32 x : v) {
    const u32 b = std::bit_cast<u32>(x);
    for (int i = 0; i < 4; ++i) {
      h ^= (b >> (8 * i)) & 0xFF;
      h *= 0x100'0000'01b3ull;
    }
  }
  return h;
}

std::string vp_text(const abi::ViewportHandle* v) { return std::format("{}:{}", base_text(v->base), v->value); }

i32 x_set_constants(const abi::Constants* cp, const abi::FrameToken* token, const abi::ViewportHandle* viewport) {
  const abi::Constants& c = *cp;
  std::vector<f32> all;
  for (const auto* m : {&c.camera_view_to_clip, &c.clip_to_camera_view, &c.clip_to_lens_clip, &c.clip_to_prev_clip,
                        &c.prev_clip_to_clip}) {
    for (const auto& row : *m) all.insert(all.end(), row.begin(), row.end());
  }
  const auto add = [&](const auto& a) { all.insert(all.end(), a.begin(), a.end()); };
  add(c.jitter_offset);
  add(c.mvec_scale);
  add(c.camera_pinhole_offset);
  add(c.camera_pos);
  add(c.camera_up);
  add(c.camera_right);
  add(c.camera_fwd);
  for (const f32 x : {c.camera_near, c.camera_far, c.camera_fov, c.camera_aspect_ratio, c.motion_vectors_invalid_value,
                      c.min_relative_linear_depth_object_separation}) {
    all.push_back(x);
  }
  said(" sc{:x},{},{},{:016x},{}{}{}{}{}{}{}", reinterpret_cast<usize>(token), vp_text(viewport), base_text(c.base),
       bits_fnv(all), c.depth_inverted, c.camera_motion_included, c.motion_vectors_3d, c.reset,
       c.orthographic_projection, c.motion_vectors_dilated, c.motion_vectors_jittered);
  const i32 k = fails(kSetConst) ? code() : 0;
  said("={}", k);
  return k;
}

i32 x_set_tag_for_frame(const abi::FrameToken* token, const abi::ViewportHandle* viewport, const abi::ResourceTag* tags,
                        u32 n, void* list) {
  said(" st{:x},{},{},{}", reinterpret_cast<usize>(token), vp_text(viewport), n, list == nullptr ? 1 : 0);
  for (u32 i = 0; i < n; ++i) {
    const abi::ResourceTag& t = tags[i];
    const abi::Extent& e = t.extent;
    said(":{},{},{},{},{},{},{},", base_text(t.base), t.kind, t.lifecycle, e.top, e.left, e.width, e.height);
    if (t.resource == nullptr) {
      said("-");
    } else {
      const abi::Resource& q = *t.resource;
      said("{},{},{},{},{}{}{},{},{},{},{},{},{},{},{},{}", base_text(q.base), q.kind, id(q.native), q.state,
           q.memory == nullptr ? 1 : 0, q.view == nullptr ? 1 : 0, q.width, q.height, q.native_format, q.mip_levels,
           q.array_layers, q.gpu_virtual_address, q.flags, q.usage, q.internal_flags, q.reserved);
    }
  }
  const i32 k = fails(kTag) ? code() : 0;
  said("={}", k);
  return k;
}

i32 x_dlssg_set_options(const abi::ViewportHandle* viewport, const abi::DlssgOptions* op) {
  const abi::DlssgOptions& o = *op;
  said(" so{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:08x}", vp_text(viewport), base_text(o.base),
       o.mode, o.num_frames_to_generate, o.flags, o.dynamic_res_width, o.dynamic_res_height, o.num_back_buffers,
       o.mvec_depth_width, o.mvec_depth_height, o.color_width, o.color_height, o.color_buffer_format,
       o.mvec_buffer_format, o.depth_buffer_format, o.hud_less_buffer_format, o.ui_buffer_format,
       o.on_error_callback != nullptr ? 1 : 0, o.reserved15,
       o.queue_parallelism_mode * 10 + static_cast<u32>(o.enable_user_interface_recomposition),
       std::bit_cast<u32>(o.dynamic_target_frame_rate));
  if (o.on_error_callback != nullptr) {
    const bool call = r(10) == 0;
    if (call) {
      const u32 k = r(3);
      constexpr std::array<u32, 3> kErrors{0x887A'0005, 0x8007'000E, 0};
      const i32 e = static_cast<i32>(kErrors[k]);
      said(" pe{}", k);
      o.on_error_callback(k == 2 ? nullptr : &e);
    }
  }
  i32 k = 0;
  if (g_fail == kSetOpt) {
    switch (r(3)) {
      case 0: k = code(); break;
      case 1: k = 39; break;
      default: k = 0; break;
    }
  } else if (r(12) == 0) {
    k = code();
  }
  said("={}", k);
  return k;
}

constexpr std::array<u32, 8> kStatuses{0, 0, 0, 1, 2, 4, 8, 16};

i32 x_dlssg_get_state(const abi::ViewportHandle* viewport, abi::DlssgState* s, const abi::DlssgOptions* o) {
  said(" gs{},{},", vp_text(viewport), base_text(s->base));
  if (o == nullptr) {
    said("-");
  } else {
    said("{},{},{},{},{},{}", base_text(o->base), o->mode, o->num_frames_to_generate, o->num_back_buffers,
         o->color_width, o->color_height);
  }
  if (fails(kGetState)) {
    const i32 k = code();
    said("={}", k);
    return k;
  }
  const u32 most = r(7);
  const u32 shown = r(6);
  const u32 status = kStatuses[r(8)];
  s->num_frames_to_generate_max = most;
  s->num_frames_actually_presented = shown;
  s->status = status;
  said("={},{},{}", most, shown, status);
  return 0;
}

sl::SlfgCalls stand_ins_present() {
  sl::SlfgCalls c = stand_ins();
  c.asked_count = []() -> u32 {
    const u32 a = kAsked[r(7)];
    said(" ac{}", a);
    return a;
  };
  c.for_streamline = &sb_for_streamline;
  c.try_unlock_loaded_providers = [] { said(" tu"); };
  c.effective_max_generated = [](u32 native_most) -> u32 {
    const usize k = r(9);
    const std::array<u32, 9> m{native_most, native_most, 1, 2, 3, 4, 5, 6, 0};
    said(" em{}={}", native_most, m[k]);
    return m[k];
  };
  c.gate_patched = []() -> bool {
    const bool g = r(2) == 0;
    said(" gt{}", g ? 1 : 0);
    return g;
  };
  c.status_note = []() -> std::optional<std::string> {
    const bool n = r(3) == 0;
    said(" sn{}", n ? 1 : 0);
    if (!n) return std::nullopt;
    return std::string("MFG: a note.");
  };
  return c;
}

u64 g_frame_no = 0;
constexpr std::array<std::array<u32, 2>, 4> kSizesP{{{1920, 1080}, {1280, 720}, {0, 0}, {3840, 2160}}};
const std::array<f64, 7> kFramesF{0.0, 1.0, 60.0, 59.94, std::nan(""), -1.0, 1e300};

void world_p() {
  said(" Z");
  sl::detail::reset_for_tests();
  world_present();
  said(" in");
  sl::init();
  void* d = alloc();
  said(" dm{}", id(d));
  void* q = sl::device_made(static_cast<ID3D12Device*>(d));
  if (q != nullptr) {
    said("=q{}", id(q));
    sb_release(q);
  } else {
    said("=-");
  }
  sb_release(d);
  void* f = alloc();
  said(" sf{}", id(f));
  const auto got = sl::swap_chain_factory(f);
  if (got) {
    said("=f{}q{}", id(got->first), id(got->second));
    sb_release(got->first);
    sb_release(got->second);
  } else {
    said("=-");
  }
  sb_release(f);
  const bool ok = r(8) != 0;
  said(" sm{}", ok ? 1 : 0);
  sl::swap_chain_made(ok, nullptr);
}

void step_p() {
  const u32 k = r(16);
  switch (k) {
    case 6:
      said(" ap");
      sl::after_present();
      break;
    case 7:
      said(" rz");
      sl::resizing();
      break;
    case 8: {
      said(" sp");
      const u32 n = sl::shown_per_frame();
      said("={}", n);
      break;
    }
    case 9: {
      said(" st");
      const auto t = sl::status();
      said("={}", t ? *t : std::string("-"));
      break;
    }
    case 10: {
      const usize i = r(7);
      said(" ln{}", i);
      sl::line(kFramesF[i]);
      break;
    }
    case 11: {
      const u64 f = g_frame_no;
      said(" rl{}", f);
      const i32 c = sl::reflex_sleep(f);
      said("={}", c);
      break;
    }
    case 12: {
      const bool ok = r(2) == 0;
      said(" sm{}", ok ? 1 : 0);
      sl::swap_chain_made(ok, nullptr);
      break;
    }
    case 13: {
      const u32 kind = r(4);
      const usize m = r(9);
      said(" lm{},{}", kind, m);
      sl::detail::log_message(kind, m == 8 ? nullptr : kMessages[m]);
      break;
    }
    default: {
      const bool zero = r(10) == 0;
      const u64 frame = zero ? 0 : ++g_frame_no;
      const usize si = r(4);
      said(" bp{},{}", frame, si);
      sl::before_present(frame, kSizesP[si]);
      break;
    }
  }
}

void one_case_p() {
  if (r(12) == 0) world_p();
  const u32 n = 1 + r(6);
  for (u32 i = 0; i < n; ++i) step_p();
  said(" |{}{}{}", sl::live() ? 1 : 0, sl::ready() ? 1 : 0, sl::reflex_ready() ? 1 : 0);
}

}  // namespace

int gpu_slfg_present_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-slfg-present") != 0) return -1;
  const u64 n = std::strtoull(argv[2], nullptr, 10);
  const sl::SlfgCalls before = sl::slfg_calls();
  sl::set_slfg_calls(stand_ins_present());
  // The reference driver switches generation on at the first tagged present; the layer's settling run is not its.
  sl::detail::set_settled_run(1);
  g_mix.s = 0x51f6'0002;
  g_said.clear();
  world_p();
  std::string out;
  for (u64 k = 0; k < n; ++k) {
    if (k > 0) g_said.clear();
    one_case_p();
    out = std::format("c{}:{}\n", k, g_said);
    std::fwrite(out.data(), 1, out.size(), stdout);
  }
  sl::detail::set_settled_run(0);
  sl::detail::reset_for_tests();
  sl::set_slfg_calls(before);
  return 0;
}
