// Port of larp-gpu pipeline/manifest.rs: the warm manifest.
//
// A blob's name is a hash of the host description, which follows from the
// title pipeline's key only for one build of everything between them: the
// executable (translator, root signatures, the host's description of the
// state), the translation's settings, the shader replacements, the driver,
// the static samplers' places, the host's D3D12 runtime and the environment's
// switches. The file holds a hash of all of them (Parts); a file of another
// identity is not read, and the next save writes it anew. A name with this
// run's own sampler places is never kept (note). A pipeline passed over by
// the manifest still has its blob checked on disk (blobs::on_disk), so a
// missing or deleted blob is made as before.
#include <windows.h>
#include <intrin.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>

#include "larp/core/hash.h"
#include "larp/core/log.h"
#include "larp/core/switch.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/shader_cache.h"
#include "larp/shader/emit/emit.h"

namespace larp::gpu::pipeline::manifest {
namespace {

// Variables of these names change nothing a blob's name follows from: runtime
// knobs, logging and this switch itself.
constexpr std::array<std::string_view, 15> kRuntimeOnly = {
    "LARP_PRELOAD",
    "LARP_KEEP_GRAPHICS_PIPELINES",
    "LARP_KEEP_DRAWN_PIPELINES",
    "LARP_KEEP_WORLD_LOAD",
    "LARP_QUAD_PREWARM",
    "LARP_QUAD_VARIANT_WAIT",
    "LARP_PIPELINE_WAIT_MS",
    "LARP_PIPELINE_HOLD_PRIORITY",
    "LARP_PIPELINE_BLOBS_MEMORY_MB",
    "LARP_WORKER_STACK_MB",
    "LARP_LOG",
    "LARP_CARD_TIMES",
    "LARP_TRACY_FINE",
    "LARP_TRACY_WAIT",
    "LARP_WARM_MANIFEST",
};
// Nor do those with these prefixes.
constexpr std::array<std::string_view, 2> kRuntimeOnlyPrefixes = {"LARP_PRELOAD_", "LARP_LOG_"};

// LarpCity Neo (common/0006, pipeline/manifest/neo_runtime.rs of the patched release): variables that change no
// pipeline description, beside kRuntimeOnly, so the warm manifest of one start is read by the next. Neo's
// launchers and larp.exe's start set more LARP_ variables than the release's launchers did: the data folder, the
// frame-rate cap, and the choices of the layer's menu put in the environment at each start. None of them reaches
// a pipeline's description: they are input, display, logging and Neo's own runtime switches.
constexpr std::array<std::string_view, 38> kNeoRuntimeNames = {
    "LARP_DATA_DIR",
    "LARP_FRAME_RATE",
    // Pacing diagnostics change only the records written to the log.
    "LARP_FRAME_INTERVALS",
    "LARP_PERF_LOG",
    "LARP_DEVICE_MEMORY_TRACE",
    // The launcher sets different values for keyboard and controller runs.
    // These exact names affect input only. Keep unknown switches in the hash.
    "LARP_CONTROLS",
    "LARP_CONTROLS_INI",
    "LARP_KEYBOARD_DRIVING",
    "LARP_VEHICLE_AUTO_CENTER",
    "LARP_FLIGHT_MOUSE",
    "LARP_MOUSE_CAMERA",
    "LARP_MOUSE_SENS",
    "LARP_MOUSE_INVERT_Y",
    "LARP_LMB_MELEE",
    "LARP_MAP_MOUSE",
    "LARP_STICK_DRAG_RANGE",
    "LARP_WALK_KEY",
    "LARP_WALK_SCALE",
    "LARP_ADS_SENS",
    "LARP_WHEEL_SCROLL_INVERT",
    "LARP_PROMPTS",
    "LARP_HAPTICS_GAIN_DB",
    "LARP_PERF_OVERLAY",
    "LARP_NO_ADVISOR",
    "LARP_DISPLAY_MODE",
    "LARP_STRETCH",
    "LARP_TRAINER",
    "LARP_MINIDUMP",
    "LARP_RESIDENCY_PRIORITY",
    "LARP_ASYNC_PIPELINES",
    // Scheduling, draw history and resource placement do not change PSO descriptions.
    "LARP_PROFILE_WARMUP",
    "LARP_PIPELINE_NEIGHBORS",
    "LARP_PIPELINE_SEED",
    "LARP_TEXTURE_PACK",
    "LARP_COMPACT_TEXHEAPS",
    "LARP_BUFFER_HEAP_MB",
    "LARP_COLD_SCRATCH",
    "LARP_EXPOSURE_WAIT",
};
// Prefixes: the pad's triggers, light bar and haptics, the panel's place and looks, and Neo's own switches.
constexpr std::array<std::string_view, 3> kNeoRuntimePrefixes = {"LARP_DS_", "LARP_PANEL_", "LARP_NEO_"};

// Whether the variable `key` (upper case) is one of Neo's runtime-only ones.
bool neo_runtime_only(std::string_view key) {
  return std::ranges::find(kNeoRuntimeNames, key) != kNeoRuntimeNames.end() ||
         std::ranges::any_of(kNeoRuntimePrefixes, [&](std::string_view prefix) { return key.starts_with(prefix); });
}

// The words LARP_WARM_MANIFEST takes.
constexpr std::array<std::string_view, 9> kWords = {"0", "off", "false", "no", "1", "on", "true", "yes", "verify"};

struct Loaded {
  Mode mode = Mode::Off;
  Path path;
  std::array<u8, kIdentity> identity{};
  std::mutex mu;
  Entries entries;
  // Changed since the file was read or written.
  bool dirty = false;
};

std::atomic<Loaded*> g_manifest{nullptr};
// One save at a time, in the order their contents were taken.
std::mutex g_flushing;
// Pipelines passed over by the manifest, and entries `verify` found wrong.
std::atomic<u64> g_skipped{0}, g_mismatched{0};

std::span<const u8> bytes_of(std::string_view text) {
  return {reinterpret_cast<const u8*>(text.data()), text.size()};
}

std::string os_error(DWORD code) {
  return std::system_category().message(static_cast<int>(code)) + " (os error " + std::to_string(code) + ")";
}

// UTF-8 of a wide string (what Rust's OsStr holds for valid UTF-16).
std::string utf8(std::wstring_view wide) {
  if (wide.empty()) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr, nullptr);
  std::string out(static_cast<usize>(std::max(n, 0)), '\0');
  WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), out.data(), n, nullptr, nullptr);
  return out;
}

void append(std::vector<u8>& out, std::string_view text) { out.insert(out.end(), text.begin(), text.end()); }
template <class T>
void append_le(std::vector<u8>& out, T v) {
  const u8* const p = reinterpret_cast<const u8*>(&v);
  out.insert(out.end(), p, p + sizeof v);
}

// The settings a translation runs with, as the shader cache's identity takes
// them in: the loop limit, the view heap's null slot and the end of the
// title's slots there, whether the host runs waves of 32, the selected
// adapter vendor and wave profile, the clean-up passes, enabled Intel forms
// and every switch a translation reads, by name whatever their prefix; the
// sources are in the executable's hash (the package version is not part of
// the shader cache's identity since Neo patch upstream/0106). An input
// added to the shader cache's `build` is to be added here.
std::array<u8, 32> translation_settings() {
  Blake3 hash;
  hash.pod(shader::emit::loop_limit());
  // The view heap's limits follow from the host's regions, known once they
  // are probed (as the shader cache's identity probes them).
  if (pipeline_hooks().descriptor_probe_view_limit != nullptr) pipeline_hooks().descriptor_probe_view_limit();
  hash.pod(descriptor::view_heap_limit());
  hash.pod(descriptor::view_title_limit());
  const auto& translator = shader_cache::translator_hooks();
  hash.pod(u8{translator.host_uses_wave32 != nullptr && translator.host_uses_wave32()});
  const auto vendor = shader::emit::host_vendor();
  hash.pod(static_cast<u8>(vendor));
  shader::emit::hash_wave_profile(hash, vendor, shader::emit::host_max_wave());
  // Host defaults need a distinct manifest even with no explicit setting.
  // Per-program shader keys already include the effective discard rule.
  if (vendor == shader::emit::HostVendor::Intel && shader::emit::no_live_quads().all)
    hash.str("INTEL_EARLY_DISCARD");
  hash.pod(shader::emit::shader_opt());
  if (const auto options = shader::emit::translation_options(); options.native_f16) {
    hash.pod(static_cast<u8>(options.supports_f16));
  }
  shader::emit::hash_intel_forms(hash, shader::emit::intel_forms_for(vendor));
  hash.pod(u64{shader::kSwitches.size()});
  for (const std::string_view name : shader::kSwitches) {
    hash.pod(u64{name.size()});
    hash.update(bytes_of(name));
    const auto value = pipeline::detail::env(std::string(name).c_str());
    if (value) {
      hash.pod(u8{1});
      hash.pod(u64{value->size()});
      hash.update(bytes_of(*value));
    } else {
      hash.pod(u8{0});
    }
  }
  return hash.finish256();
}

std::expected<std::array<u8, 32>, std::string> exe_hash() {
  std::wstring path(32'768, L'\0');
  const DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
  if (length == 0 || length >= path.size()) return std::unexpected(os_error(GetLastError()));
  path.resize(length);
  const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) return std::unexpected(os_error(GetLastError()));
  Blake3 hash;
  std::vector<u8> chunk(usize{1} << 16);
  for (;;) {
    DWORD got = 0;
    if (ReadFile(file, chunk.data(), static_cast<DWORD>(chunk.size()), &got, nullptr) == 0) {
      const DWORD why = GetLastError();
      CloseHandle(file);
      return std::unexpected(os_error(why));
    }
    if (got == 0) break;
    hash.update(std::span<const u8>(chunk).first(got));
  }
  CloseHandle(file);
  return hash.finish256();
}

// The loaded module `name`: its path, size and modification time, or that it
// is not loaded.
std::vector<u8> module(std::string_view name) {
  constexpr usize kRoom = 32'768;
  std::vector<u8> out(name.begin(), name.end());
  const std::wstring wide(name.begin(), name.end());
  // A terminated name; no reference is taken.
  const HMODULE handle = GetModuleHandleW(wide.c_str());
  if (handle == nullptr) {
    append(out, ": not loaded");
    return out;
  }
  std::wstring path(kRoom, L'\0');
  const usize length = GetModuleFileNameW(handle, path.data(), static_cast<DWORD>(kRoom));
  // The whole buffer: a path cut short.
  if (length == 0 || length >= kRoom) {
    append(out, ": no path");
    return out;
  }
  path.resize(length);
  append(out, ": ");
  append(out, utf8(path));
  WIN32_FILE_ATTRIBUTE_DATA data{};
  if (GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &data) != 0) {
    append_le(out, u64{data.nFileSizeHigh} << 32 | data.nFileSizeLow);
    // Nanoseconds since the Unix epoch, 16 bytes (0 for a time before it).
    const u64 ticks = u64{data.ftLastWriteTime.dwHighDateTime} << 32 | data.ftLastWriteTime.dwLowDateTime;
    constexpr u64 kEpoch = 116'444'736'000'000'000;
    const u64 since = ticks >= kEpoch ? ticks - kEpoch : 0;
    // since * 100 as a 128-bit value.
    u64 high = 0;
    const u64 low = _umul128(since, 100, &high);
    append_le(out, low);
    append_le(out, high);
  } else {
    append(out, " unreadable " + std::to_string(GetLastError()));
  }
  return out;
}

// This run's identity, none (no manifest) if the executable cannot be read.
std::optional<std::array<u8, kIdentity>> identity_now(const Path& dir) {
  const auto exe = exe_hash();
  if (!exe) {
    LARP_LOG(Warn, "gpu", "pipeline warm manifest: off, the executable cannot be read", log_arg("error", exe.error()));
    return std::nullopt;
  }
  const PipelineHooks& hooks = pipeline_hooks();
  detail::Parts parts;
  const std::string folder = utf8(dir.native());
  parts.dir.assign(folder.begin(), folder.end());
  parts.exe = *exe;
  parts.translation = translation_settings();
  parts.diagnostics = false;
  if (hooks.replace_identity != nullptr) parts.replacements = hooks.replace_identity();
  if (hooks.host_nvidia_driver_version != nullptr) parts.driver = hooks.host_nvidia_driver_version();
  parts.blackwell = hooks.host_is_nvidia_blackwell != nullptr && hooks.host_is_nvidia_blackwell();
  // After the host is made: its device primes the samplers.
  parts.samplers = samplers::identity();
  parts.modules = {module("d3d12.dll"), module("D3D12Core.dll")};
  std::vector<std::pair<std::string, std::string>> vars;
  if (wchar_t* const block = GetEnvironmentStringsW()) {
    for (const wchar_t* at = block; *at != L'\0';) {
      const std::wstring_view entry(at);
      at += entry.size() + 1;
      // (a name can begin with `=`: the drives' current folders)
      const usize eq = entry.find(L'=', 1);
      if (eq == std::wstring_view::npos) continue;
      vars.emplace_back(utf8(entry.substr(0, eq)), utf8(entry.substr(eq + 1)));
    }
    FreeEnvironmentStringsW(block);
  }
  parts.env = detail::blob_env(vars);
  return parts.identity();
}

std::string to_hex(const std::array<u8, 16>& bytes) { return pipeline::detail::hex(bytes); }

// Puts `key`'s `name` in `entries`; whether that changed them.
bool note_into(Entries& entries, std::string_view key, std::string_view name) {
  const auto k = detail::hex16(key);
  const auto n = detail::hex16(name);
  if (!k || !n) return false;
  const auto [at, inserted] = entries.try_emplace(*k, *n);
  if (inserted) return true;
  if (at->second == *n) return false;
  at->second = *n;
  return true;
}

// Writes `bytes` to a temporary name beside `path`, renamed over it when
// whole: the file under `path` is always a whole one.
std::expected<void, std::string> write_whole_file(const Path& path, std::span<const u8> bytes) {
  const Path tmp = path.parent_path() / ("warm-manifest-v1." + std::to_string(GetCurrentProcessId()) + ".tmp");
  const HANDLE file = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  DWORD why = ERROR_SUCCESS;
  bool ok = file != INVALID_HANDLE_VALUE;
  if (!ok) why = GetLastError();
  if (ok) {
    usize at = 0;
    while (ok && at < bytes.size()) {
      DWORD wrote = 0;
      ok = WriteFile(file, bytes.data() + at, static_cast<DWORD>(std::min<usize>(bytes.size() - at, usize{1} << 30)),
                     &wrote, nullptr) != 0;
      at += wrote;
    }
    if (ok) ok = FlushFileBuffers(file) != 0;
    if (!ok) why = GetLastError();
    CloseHandle(file);
  }
  if (ok) {
    ok = MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
    if (!ok) why = GetLastError();
  }
  if (!ok) {
    DeleteFileW(tmp.c_str());
    return std::unexpected(os_error(why));
  }
  return {};
}

std::string_view mode_text(Mode mode) {
  switch (mode) {
    case Mode::Off: return "Off";
    case Mode::On: return "On";
    case Mode::Verify: return "Verify";
  }
  return "";
}

}  // namespace

Warm warm_decision(Mode mode, bool warming, bool listed, bool on_disk) noexcept {
  if (!warming || !listed || !on_disk) return Warm::Normal;
  switch (mode) {
    case Mode::Off: return Warm::Normal;
    case Mode::On: return Warm::Skip;
    case Mode::Verify: return Warm::Verify;
  }
  return Warm::Normal;
}

void load() {
  if (g_manifest.load(std::memory_order_acquire) != nullptr) return;
  const auto value = pipeline::detail::env("LARP_WARM_MANIFEST");
  const Mode mode = detail::parse_mode(value ? std::optional<std::string_view>(*value) : std::nullopt);
  if (mode == Mode::Off) {
    LARP_LOG(Info, "gpu", "pipeline warm manifest: off (LARP_WARM_MANIFEST)");
    return;
  }
  const auto dir = blobs::entries_dir();
  if (!dir) {
    LARP_LOG(Debug, "gpu", "pipeline warm manifest: off, the pipelines' blobs are not kept on disk");
    return;
  }
  const auto began = std::chrono::steady_clock::now();
  const auto identity = identity_now(*dir);
  if (!identity) return;
  auto* const loaded = new Loaded;
  loaded->mode = mode;
  loaded->path = *dir / kFile;
  loaded->identity = *identity;
  std::string_view found = "none";
  bool missing = false;
  if (const auto bytes = pipeline::detail::read_file(loaded->path, &missing)) {
    if (auto entries = detail::decode(*bytes, *identity)) {
      loaded->entries = std::move(*entries);
      found = "this build's";
    } else {
      found = "another build's, replaced at the next save";
    }
  } else if (!missing) {
    LARP_LOG(Warn, "gpu", "pipeline warm manifest: not read, written anew", log_arg("path", loaded->path.string()));
    found = "unreadable";
  }
  const usize count = loaded->entries.size();
  Loaded* none = nullptr;
  if (!g_manifest.compare_exchange_strong(none, loaded, std::memory_order_acq_rel)) {
    delete loaded;
    return;
  }
  const u64 ms = static_cast<u64>(
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - began).count());
  if (count > 0)
    LARP_LOG(Info, "gpu", "pipeline warm manifest: loaded, pipelines with a blob on disk are passed over undescribed",
             log_arg("entries", count), log_arg("mode", mode_text(mode)), log_arg("ms", ms));
  else
    LARP_LOG(Debug, "gpu", "pipeline warm manifest: no entries", log_arg("file", found),
             log_arg("mode", mode_text(mode)), log_arg("ms", ms));
}

Mode mode() noexcept {
  const Loaded* const loaded = g_manifest.load(std::memory_order_acquire);
  return loaded != nullptr ? loaded->mode : Mode::Off;
}

std::optional<std::string> expected(std::string_view key) {
  Loaded* const loaded = g_manifest.load(std::memory_order_acquire);
  if (loaded == nullptr) return std::nullopt;
  const auto k = detail::hex16(key);
  if (!k) return std::nullopt;
  std::lock_guard lock(loaded->mu);
  const auto at = loaded->entries.find(*k);
  if (at == loaded->entries.end()) return std::nullopt;
  return to_hex(at->second);
}

void note(std::string_view key, const std::optional<std::string>& name, bool run_own) {
  Loaded* const loaded = g_manifest.load(std::memory_order_acquire);
  if (loaded == nullptr) return;
  std::lock_guard lock(loaded->mu);
  if (detail::described_into(loaded->entries, key, name ? std::optional<std::string_view>(*name) : std::nullopt,
                             run_own))
    loaded->dirty = true;
}

void forget(std::string_view key) {
  Loaded* const loaded = g_manifest.load(std::memory_order_acquire);
  const auto k = detail::hex16(key);
  if (loaded == nullptr || !k) return;
  std::lock_guard lock(loaded->mu);
  if (loaded->entries.erase(*k) != 0) loaded->dirty = true;
}

bool verified(std::string_view key, std::string_view expected_name, const std::optional<std::string>& actual) {
  if (actual && *actual == expected_name) return true;
  if (g_mismatched.fetch_add(1, std::memory_order_relaxed) < 16)
    LARP_LOG(Warn, "gpu",
             "pipeline warm manifest: an entry names another blob than the pipeline's (LARP_WARM_MANIFEST=verify), it "
             "is replaced",
             log_arg("pipeline", key), log_arg("expected", expected_name),
             log_arg("actual", actual ? std::string_view(*actual) : std::string_view("none")));
  return false;
}

std::optional<std::expected<usize, std::string>> flush() {
  Loaded* const loaded = g_manifest.load(std::memory_order_acquire);
  if (loaded == nullptr) return std::nullopt;
  std::lock_guard one(g_flushing);
  Entries entries;
  {
    std::lock_guard lock(loaded->mu);
    if (!loaded->dirty) return std::nullopt;
    loaded->dirty = false;
    entries = loaded->entries;
  }
  const usize count = entries.size();
  const std::vector<u8> bytes = detail::encode(loaded->identity, entries);
  if (auto written = write_whole_file(loaded->path, bytes); !written) {
    std::lock_guard lock(loaded->mu);
    loaded->dirty = true;
    return std::unexpected(std::move(written.error()));
  }
  LARP_LOG(Debug, "gpu", "pipeline warm manifest: written", log_arg("entries", count),
           log_arg("skipped", g_skipped.load(std::memory_order_relaxed)),
           log_arg("mismatched", g_mismatched.load(std::memory_order_relaxed)));
  return count;
}

u64 skipped() noexcept { return g_skipped.load(std::memory_order_relaxed); }
u64 mismatched() noexcept { return g_mismatched.load(std::memory_order_relaxed); }
void count_skipped() noexcept { g_skipped.fetch_add(1, std::memory_order_relaxed); }

namespace detail {

void detach_loaded() noexcept {
  // The worker fixture installs one process-lifetime manifest. Detach it
  // without freeing storage a background writer might still reference.
  g_manifest.store(nullptr, std::memory_order_release);
}

Mode parse_mode(std::optional<std::string_view> value) {
  const auto word = switches::word_in("LARP_WARM_MANIFEST", value, kWords);
  if (!word) return Mode::On;
  if (*word == "0" || *word == "off" || *word == "false" || *word == "no") return Mode::Off;
  if (*word == "verify") return Mode::Verify;
  return Mode::On;
}

std::optional<std::array<u8, 16>> hex16(std::string_view text) noexcept {
  if (text.size() != 32) return std::nullopt;
  const auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
  };
  std::array<u8, 16> bytes{};
  for (usize i = 0; i < 16; ++i) {
    const int high = nibble(text[i * 2]);
    const int low = nibble(text[i * 2 + 1]);
    if (high < 0 || low < 0) return std::nullopt;
    bytes[i] = static_cast<u8>(high << 4 | low);
  }
  return bytes;
}

bool described_into(Entries& entries, std::string_view key, std::optional<std::string_view> name, bool run_own) {
  if (run_own) {
    const auto k = hex16(key);
    return k && entries.erase(*k) != 0;
  }
  return name && note_into(entries, key, *name);
}

std::optional<Entries> decode(std::span<const u8> bytes, const std::array<u8, kIdentity>& identity) {
  if (bytes.size() < kHeader || std::memcmp(bytes.data(), kMagic.data(), kMagic.size()) != 0 ||
      std::memcmp(bytes.data() + kMagic.size(), identity.data(), kIdentity) != 0)
    return std::nullopt;
  Entries entries;
  // A torn last record is left out; of two records of one key the later wins.
  for (usize at = kHeader; at + kRecord <= bytes.size(); at += kRecord) {
    std::array<u8, 16> key, name;
    std::memcpy(key.data(), bytes.data() + at, 16);
    std::memcpy(name.data(), bytes.data() + at + 16, 16);
    entries.insert_or_assign(key, name);
  }
  return entries;
}

std::vector<u8> encode(const std::array<u8, kIdentity>& identity, const Entries& entries) {
  // (the map is in sorted order, so that one content is one file)
  std::vector<u8> bytes;
  bytes.reserve(kHeader + entries.size() * kRecord);
  bytes.insert(bytes.end(), kMagic.begin(), kMagic.end());
  bytes.insert(bytes.end(), identity.begin(), identity.end());
  for (const auto& [key, name] : entries) {
    bytes.insert(bytes.end(), key.begin(), key.end());
    bytes.insert(bytes.end(), name.begin(), name.end());
  }
  return bytes;
}

std::expected<void, std::string> write_whole(const Path& path, std::span<const u8> bytes) {
  return write_whole_file(path, bytes);
}

std::array<u8, kIdentity> Parts::identity() const {
  Blake3 hash;
  const auto part = [&](std::span<const u8> bytes) {
    hash.pod(u64{bytes.size()});
    hash.update(bytes);
  };
  part(bytes_of(kVersion));
  part(dir);
  part(exe);
  part(translation);
  const u8 diag = diagnostics ? 1 : 0;
  part({&diag, 1});
  part(replacements);
  std::vector<u8> driver_part{static_cast<u8>(driver.has_value() ? 1 : 0)};
  append_le(driver_part, driver.value_or(0));
  driver_part.push_back(blackwell ? 1 : 0);
  part(driver_part);
  part(bytes_of(samplers));
  for (const auto& loaded_module : modules) part(loaded_module);
  const u64 count = env.size();
  part({reinterpret_cast<const u8*>(&count), 8});
  for (const auto& [key, value] : env) {
    part(bytes_of(key));
    part(bytes_of(value));
  }
  return hash.finish256();
}

bool affects_blobs(std::string_view key) {
  std::string upper(key);
  for (char& c : upper)
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 32);
  if (!upper.starts_with("LARP_") && !upper.starts_with("VKD3D_")) return false;
  if (std::ranges::find(kRuntimeOnly, std::string_view(upper)) != kRuntimeOnly.end()) return false;
  // translation_settings hashes the resolved override, including the adapter default.
  if (upper == "LARP_COMMITTED_GUARD") return false;
  if (neo_runtime_only(upper)) return false;
  return !std::ranges::any_of(kRuntimeOnlyPrefixes, [&](std::string_view prefix) { return upper.starts_with(prefix); });
}

std::vector<std::pair<std::string, std::string>> blob_env(std::span<const std::pair<std::string, std::string>> vars) {
  std::vector<std::pair<std::string, std::string>> env;
  for (const auto& var : vars)
    if (affects_blobs(var.first)) env.push_back(var);
  std::ranges::sort(env);
  return env;
}

}  // namespace detail

}  // namespace larp::gpu::pipeline::manifest
