#include "larp/shader/emit/dense.h"
#include "larp/shader/emit/emit.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <string>

#include "larp/core/platform.h"
#include "larp/shader/emit/container.h"
#include "larp/shader/emit/sites.h"

namespace larp::shader::emit {

namespace detail {
thread_local bool lane_pairs = false;
thread_local std::optional<u32> table_cbv_limit;
}

namespace {

std::atomic<u32> g_host_max_wave{0};

// Rust's `str::trim`: without the leading and trailing White_Space code points.
std::string_view trimmed(std::string_view s) noexcept {
  // The length of the white-space code point `s` starts with, or 0.
  const auto leading = [](std::string_view t) -> usize {
    if (t.empty()) return 0;
    const u8 a = static_cast<u8>(t[0]);
    if ((a >= 0x09 && a <= 0x0D) || a == 0x20) return 1;
    if (t.size() >= 2 && a == 0xC2) {
      const u8 b = static_cast<u8>(t[1]);
      return b == 0x85 || b == 0xA0 ? 2 : 0;
    }
    if (t.size() >= 3) {
      const u8 b = static_cast<u8>(t[1]);
      const u8 c = static_cast<u8>(t[2]);
      if (a == 0xE1 && b == 0x9A && c == 0x80) return 3;                                   // U+1680
      if (a == 0xE2 && b == 0x80 && ((c >= 0x80 && c <= 0x8A) || c == 0xA8 || c == 0xA9 || c == 0xAF))
        return 3;                                                                          // U+2000-200A, 2028, 2029, 202F
      if (a == 0xE2 && b == 0x81 && c == 0x9F) return 3;                                   // U+205F
      if (a == 0xE3 && b == 0x80 && c == 0x80) return 3;                                   // U+3000
    }
    return 0;
  };
  while (const usize n = leading(s)) s.remove_prefix(n);
  for (;;) {
    // The last code point: back over continuation bytes.
    usize at = s.size();
    if (at == 0) break;
    --at;
    while (at > 0 && (static_cast<u8>(s[at]) & 0xC0) == 0x80) --at;
    const std::string_view last = s.substr(at);
    if (leading(last) != last.size()) break;
    s.remove_suffix(last.size());
  }
  return s;
}

// Rust's `u32::from_str_radix`: digits with an optional leading `+`; none on
// any other character, on no digit, and on a value past u32.
std::optional<u32> parse_u32(std::string_view s, u32 radix) noexcept {
  if (!s.empty() && s[0] == '+') s.remove_prefix(1);
  if (s.empty()) return std::nullopt;
  u64 v = 0;
  for (const char ch : s) {
    u32 d = 0;
    if (ch >= '0' && ch <= '9') {
      d = static_cast<u32>(ch - '0');
    } else if (ch >= 'a' && ch <= 'z') {
      d = static_cast<u32>(ch - 'a') + 10;
    } else if (ch >= 'A' && ch <= 'Z') {
      d = static_cast<u32>(ch - 'A') + 10;
    } else {
      return std::nullopt;
    }
    if (d >= radix) return std::nullopt;
    v = v * radix + d;
    if (v > 0xFFFF'FFFFull) return std::nullopt;
  }
  return static_cast<u32>(v);
}

std::optional<u32> parsed(std::optional<std::string_view> value) noexcept {
  if (!value) return std::nullopt;
  const std::string_view v = trimmed(*value);
  if (v.starts_with("0x")) return parse_u32(v.substr(2), 16);
  return parse_u32(v, 10);
}

std::optional<std::string> env(const char* name) {
  const char* v = std::getenv(name);
  if (!v) return std::nullopt;
  return std::string(v);
}

}  // namespace

bool NoLiveQuads::takes(u64 hash) const noexcept { return all || std::ranges::binary_search(named, hash); }

// Match the explicit settings in LarpCity v1.3.1-arc-rc.3. A malformed list
// selects nothing unless it explicitly asks for all programs.
NoLiveQuads parse_no_live_quads(std::string_view setting) {
  NoLiveQuads result;
  bool invalid = false;
  while (!setting.empty()) {
    const auto comma = setting.find(',');
    std::string_view word = trimmed(setting.substr(0, comma));
    setting.remove_prefix(comma == std::string_view::npos ? setting.size() : comma + 1);
    if (word.empty()) continue;
    if (word.size() <= 4) {
      std::string lower(word);
      for (char& c : lower)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
      if (lower == "all" || lower == "1" || lower == "on" || lower == "true" || lower == "yes")
        return {true, {}};
    }
    if (word.starts_with("0x") || word.starts_with("0X")) word.remove_prefix(2);
    u64 hash = 0;
    const auto* end = word.data() + word.size();
    const auto read = std::from_chars(word.data(), end, hash, 16);
    if (word.size() == 16 && read.ec == std::errc{} && read.ptr == end)
      result.named.push_back(hash);
    else
      invalid = true;
  }
  if (invalid) return {};
  std::ranges::sort(result.named);
  result.named.erase(std::unique(result.named.begin(), result.named.end()), result.named.end());
  return result;
}

const NoLiveQuads& no_live_quads_for(HostVendor vendor, bool wine, const NoLiveQuads* configured) {
  if (configured) return *configured;
  // The native IGC compiler can fail while creating a discard pipeline.
  // Never cache the vendor here. It can be unknown at first lookup.
  static const NoLiveQuads early{true, {}};
  static const NoLiveQuads live{};
  return vendor == HostVendor::Intel && !wine ? early : live;
}

const NoLiveQuads& no_live_quads() {
  static const auto setting = env("LARP_NO_LIVE_QUADS").transform(parse_no_live_quads);
#ifdef _WIN32
  const bool wine = thread::under_wine();
#else
  constexpr bool wine = true;
#endif
  return no_live_quads_for(host_vendor(), wine, setting ? &*setting : nullptr);
}

void set_host_max_wave(u32 lanes) noexcept { g_host_max_wave.store(lanes, std::memory_order_relaxed); }

u32 host_max_wave() noexcept { return g_host_max_wave.load(std::memory_order_relaxed); }

void hash_wave_profile(Blake3& hash, HostVendor vendor, u32 max_wave) noexcept {
  // The existing wave32 flag is false for both unknown and 64 lanes. The
  // full-wave retry also depends on the profile with an explicit layout.
  if (nvidia_wave64(vendor, max_wave)) hash.str("NVIDIA_WAVE64");
}

bool host_uses_wave32() noexcept {
  // (lane pairs: lowered for waves of 64, which the pairing then makes of the host's)
  if (detail::lane_pairs) return false;
  return host_max_wave() == 32;
}

// Set by the adapter callback or by the selected offline profile.
namespace {
std::atomic<HostVendor> g_host_vendor{HostVendor::Other};
std::atomic<bool> g_host_native_f16{false};
}

void set_host_vendor(HostVendor vendor) noexcept { g_host_vendor.store(vendor, std::memory_order_relaxed); }

HostVendor host_vendor() noexcept { return g_host_vendor.load(std::memory_order_relaxed); }

bool committed_guard_for(HostVendor vendor, bool wine, std::string_view setting) noexcept {
  setting = trimmed(setting);
  if (setting == "1") return true;
  if (setting == "0") return false;
  return vendor == HostVendor::Intel && !wine;
}

u8 intel_forms_for(HostVendor vendor) {
  // The adapter callback can run after an earlier query of the options.
  static const auto setting = env("LARP_COMMITTED_GUARD").value_or("");
#ifdef _WIN32
  const bool wine = thread::under_wine();
#else
  constexpr bool wine = true;  // No native Windows driver.
#endif
  return committed_guard_for(vendor, wine, setting) ? kIntelCommittedGuard : u8{0};
}

void hash_intel_forms(Blake3& hash, u8 forms) noexcept {
  constexpr std::string_view tag = "INTEL_FORMS=";
  if (forms) hash.update(tag.data(), tag.size()).pod(forms).pod(u8{0});
}

void set_host_nvidia(bool nvidia) noexcept { set_host_vendor(nvidia ? HostVendor::Nvidia : HostVendor::Other); }

bool host_nvidia() noexcept { return host_vendor() == HostVendor::Nvidia; }

u32 parse_shader_opt(std::optional<std::string_view> value) noexcept {
  if (value == "direct") return kOptAll | kOptFuse | kOptSift | kOptDirectWords;
  if (value == "ping") return kOptAll | kOptFuse | kOptSift | kOptPing;
  if (value == "sift") return kOptAll | kOptFuse | kOptSift;
  if (value == "address") return kOptAll | kOptFuse | kOptSift | kOptAddress;
  if (value == "combined") return kOptAll | kOptFuse | kOptSift | kOptAddress | kOptZeroPair | kOptPing;
  if (value == "looptables") return parse_shader_opt("combined") | kOptLoopTables;
  if (value == "saturate") return parse_shader_opt("joined") | kOptSaturate;
  if (value == "joined") return parse_shader_opt("scaled") | kOptJoined;
  if (value == "grouped") return kOptAll | kOptJoined;
  if (value == "scaled") return parse_shader_opt("spans") | kOptScaled;
  if (value == "spans") return parse_shader_opt("dense") | kOptReadSpans;
  if (value == "livemesh") return parse_shader_opt("dense") | kOptLiveMesh;
  if (value == "dense") return parse_shader_opt("packedbias") | kOptDense;
  if (value == "biasbase") return parse_shader_opt("combined") | kOptDirectWords;
  if (value == "packedbias") return parse_shader_opt("biasbase") | kOptPackedBias;
  if (value == "dynamic") return parse_shader_opt("combined") | kOptDynamicSmem;
  if (value == "defer") return parse_shader_opt("dynamic") | kOptDefer;
  if (value == "pages") return parse_shader_opt("combined") | kOptPages;
  if (value == "norm") return parse_shader_opt("combined") | kOptNorm;
  if (value == "waves") return parse_shader_opt("combined") | kOptWaves;
  if (value == "zeropair") return kOptAll | kOptFuse | kOptSift | kOptZeroPair;
  if (value == "guards") return kOptAll | kOptFuse | kOptGuards;
  if (value == "fuse") return kOptAll | kOptFuse;
  const auto n = parsed(value);
  return n ? *n & kOptAll : kOptAll;
}

u32 parse_loop_limit(std::optional<std::string_view> value) noexcept {
  const auto n = parsed(value);
  return n && *n > 0 ? *n : kDefaultLoopLimit;
}

u32 loop_limit() {
  static const u32 limit = [] {
    if (!sites::counted()) return kDefaultLoopLimit;
    const auto v = env("LARP_SHADER_LOOP_LIMIT");
    return parse_loop_limit(v ? std::optional<std::string_view>(*v) : std::nullopt);
  }();
  return limit;
}

bool loop_report() {
  static const bool on = [] {
    if (!sites::counted()) return false;
    const auto v = env("LARP_LOOP_REPORT");
    return v && *v != "0";
  }();
  return on;
}

u32 shader_opt() {
  static const u32 passes = [] {
    const auto v = env("LARP_SHADER_OPT");
    return parse_shader_opt(v ? std::optional<std::string_view>(*v) : std::nullopt);
  }();
  return passes;
}

void set_host_native_f16(bool supported) noexcept {
  g_host_native_f16.store(supported, std::memory_order_relaxed);
}

bool heap_first_lane_for(HostVendor vendor, std::string_view setting) noexcept {
  return vendor == HostVendor::Amd && trimmed(setting) == "1";
}

TranslationOptions translation_options() {
  static const bool convert = env("LARP_NATIVE_F16") == "convert";
  static const TranslationOptions requested = {
      env("LARP_FAST_MINMAX") == "1", env("LARP_MESH_COUNTS") == "1", convert || env("LARP_NATIVE_F16") == "1"};
  TranslationOptions result = requested;
  // A tool can query translation options before it selects the adapter.
  static const auto layout = env("LARP_DXIL_LAYOUT").value_or("");
  static const auto first_lane = env("LARP_HEAP_FIRST_LANE").value_or("");
  const auto vendor = host_vendor();
  result.sdk_layout = sdk_layout_for(vendor, layout, host_max_wave());
  result.heap_first_lane = heap_first_lane_for(vendor, first_lane);
  result.convert_half = convert;
  result.supports_f16 = requested.native_f16 && g_host_native_f16.load(std::memory_order_relaxed);
  static const bool compact = env("LARP_COMPACT_HALF") == "1";
  static const bool wide = env("LARP_WIDE_SMEM") == "1";
  static const bool bounds = env("LARP_TABLE_BOUNDS") == "1";
  result.table_bounds = bounds;
  result.wide_smem = wide;
  result.compact_half = compact;
  static const bool fixed = env("LARP_ROOT_CBV") == "fixed";
  result.fixed_cbv = fixed;
  // Explicit root-budget retries and replacement shaders need the original
  // interface. Do not stack the two independent root promotions.
  result.direct_words = (shader_opt() & kOptDirectWords) && !detail::table_cbv_limit && !table_cbv_limit();
  return result;
}

u32 table_cbv_limit() {
  static const auto mode = env("LARP_ROOT_CBV");
  static const bool on = mode == "1" || mode == "fixed";
  return detail::table_cbv_limit.value_or(on ? resource::kTableCbvLimit : 0u);
}

u32 corner_index_mask() {
  static const bool on = [] {
    const auto v = env("LARP_MESH_EDGE_FLAGS");
    return v && *v == "1";
  }();
  return on ? 0x1FF : 0x3FF;
}

std::array<u8, 16> container_digest(std::span<const u8> container) noexcept {
  return container::hash(container.size() >= 20 ? container.subspan(20) : std::span<const u8>{});
}

u32 HostShader::user_data_dwords() const noexcept {
  u32 n = 0;
  for (const UserData& u : user_data) n = std::max(n, u.index + 1);
  // (next_multiple_of(4), wrapping as the Rust's release build)
  return (n + 3) & ~u32{3};
}

std::expected<NativeProgram, ShaderError> translated_program(const Container& c) {
  const Part* dxil = c.part(fourcc::kDxil);
  if (!dxil) return std::unexpected(ShaderError::malformed("no DXIL part"));
  auto programs = native_programs(dxil->data);
  if (!programs) return std::unexpected(programs.error());
  for (NativeProgram& p : *programs) {
    if (p.stage == HwStage::Vs || p.stage == HwStage::Ps || p.stage == HwStage::Cs || p.stage == HwStage::Ms)
      return std::move(p);
  }
  return std::unexpected(
      ShaderError::unsupported(0, "a container without a vertex, pixel, compute or mesh program"));
}

bool differs_by_diagnostics(std::span<const u8> container) {
  if (!sites::counted()) return false;
  const auto c = Container::parse(container);
  return c && sites::has_bodies(by_hash::hash(*c));
}

}  // namespace larp::shader::emit
