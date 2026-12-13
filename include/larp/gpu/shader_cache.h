// Translated shaders kept on disk (port of larp-gpu shader_cache.rs): under
// the configured cache folder, keyed by the container's content, by the
// translator that translated it, by the host's wave mode, and by the rules by
// hash that apply to the container's program, so a changed translator never
// serves an old translation. Entries go through larp-pipeline's
// content-addressed cache (pipeline/cache.h), which writes them atomically;
// an entry that does not read back is translated again.
//
// The entry is our own encoding of HostShader (`VSH1`), byte for byte the
// Rust's, under the Rust's converter names and version: a C++ and a Rust
// build that name the same translator share their entries.
//
// When `LARP_NEO_TRACE_CACHE=1` (or `on`), entries use the verifying-trace
// container (`VTR1`, design/ARCHITECTURE.md §5.2-5.3) keyed by
// `(ContainerBytes, VariantEnvironmentDigest)` without `shader::sources()`,
// verifying dynamic `(RuleId, version)` dependencies and `rules_for` digests
// on lookup (`verifyVT`) with Early Cutoff on unchanged `HostShaderId`.
#pragma once

#include <array>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/platform.h"
#include "larp/gpu/host_shader.h"
#include "larp/shader/rule_trace.h"

namespace larp::gpu::shader_cache {

using Translation = std::expected<HostShader, std::string>;

// Each is named for the larp-shader function it stands for; null: the
// translator is not there.
struct TranslatorHooks {
  // emit::translate: the vertex, pixel, compute or mesh program of a console
  // shader container; the error's text if it does not translate.
  Translation (*translate)(std::span<const u8> container) = nullptr;
  // emit::translate_quad_masked: a pixel program's quad mask variant.
  Translation (*translate_quad_masked)(std::span<const u8> container) = nullptr;
  // shader_cache::build: what identifies the translator. False: not known.
  bool (*build)(std::array<u8, 32>* out) = nullptr;
  // Variant environment digest (options, host wave/vendor, switches, view
  // limits, shader_opt) without shader::sources(), for LARP_NEO_TRACE_CACHE=1.
  bool (*variant_environment)(std::array<u8, 32>* out) = nullptr;
  // emit::host_uses_wave32, emit::differs_by_diagnostics, emit::rules_for.
  bool (*host_uses_wave32)() = nullptr;
  bool (*differs_by_diagnostics)(std::span<const u8> container) = nullptr;
  std::array<u8, 32> (*rules_for)(std::span<const u8> container) = nullptr;
  // emit::live_quads_fell_back: the error of the attempt that had a pixel
  // program's killed lanes go on with their quad, taken once, if the last
  // translation on this thread fell back.
  std::optional<std::string> (*live_quads_fell_back)() = nullptr;
  // emit::quad_mask_ps: the pixel stage that kills by the quad mask, for the
  // translated first stage `first` (its DXIL).
  Translation (*quad_mask_ps)(std::span<const u8> first) = nullptr;
  // emit::rect_list_gs: the geometry stage that completes the console's
  // rectangles, for a translated vertex stage and (`ps` not null) pixel stage.
  std::expected<std::vector<u8>, std::string> (*rect_list_gs)(std::span<const u8> vs,
                                                              const std::span<const u8>* ps) = nullptr;
  // emit::sites::listed: whether the program with this hash has sites in the table.
  bool (*sites_listed)(u64 hash) = nullptr;
};
// Set at start-up, before any shader is translated.
void set_translator_hooks(const TranslatorHooks& hooks) noexcept;
[[nodiscard]] const TranslatorHooks& translator_hooks() noexcept;

// Keeps translated shaders in `dir` from now on (the first one set stays).
void use_shader_cache(Path dir);

// Shaders found in the cache and translated since the start.
[[nodiscard]] std::pair<u64, u64> counts() noexcept;

// Whether `LARP_NEO_TRACE_CACHE` (`1` or `on`, ASCII whitespace-trimmed) is active.
[[nodiscard]] bool trace_cache_enabled() noexcept;

struct TraceCacheStats {
  u64 trace_hits = 0;
  u64 trace_misses = 0;
  u64 early_cutoff_hits = 0;
};
[[nodiscard]] TraceCacheStats trace_counts() noexcept;

// The translation of a console shader container, from the cache when there
// is one.
[[nodiscard]] Translation host_shader(std::span<const u8> container);
// The quad mask variant of a pixel program's translation, from the cache
// when there is one: an entry of its own, beside the program's translation.
[[nodiscard]] Translation host_shader_quad_masked(std::span<const u8> container);

// Cache version-hygiene audit (design/ARCHITECTURE.md §5.3 item 2):
// re-translates `container` and checks that if `verifyVT` returned `true`,
// the newly emitted `HostShaderId` matches the stored `host_shader_id`.
enum class AuditStatus : u8 {
  VerifiedMatch = 0,
  StaleTraceInvalidated = 1,
  CacheEntryMissing = 2,
  TranslationFailed = 3,
  UnbumpedRuleDetected = 4,
};

struct AuditResult {
  using Status = AuditStatus;
  static constexpr Status VerifiedMatch = AuditStatus::VerifiedMatch;
  static constexpr Status StaleTraceInvalidated = AuditStatus::StaleTraceInvalidated;
  static constexpr Status CacheEntryMissing = AuditStatus::CacheEntryMissing;
  static constexpr Status TranslationFailed = AuditStatus::TranslationFailed;
  static constexpr Status UnbumpedRuleDetected = AuditStatus::UnbumpedRuleDetected;

  Status status = CacheEntryMissing;
  std::vector<std::string> fired_rules;
  std::array<u8, 32> stored_host_shader_id{};
  std::array<u8, 32> actual_host_shader_id{};
  std::string message;

  [[nodiscard]] constexpr bool ok() const noexcept {
    return status == VerifiedMatch || status == StaleTraceInvalidated;
  }
  friend constexpr bool operator==(const AuditResult& a, Status s) noexcept { return a.status == s; }
  friend constexpr bool operator==(Status s, const AuditResult& a) noexcept { return a.status == s; }
};

[[nodiscard]] AuditResult audit_cached_shader(std::span<const u8> container, bool quad_masked = false);

// The converters' names and version (version 1 did not distinguish
// translations made for 32-lane hosts).
inline constexpr std::string_view kConverter = "shader.dxil";
inline constexpr std::string_view kQuadConverter = "shader-quad-mask.dxil";
inline constexpr u32 kVersion = 3;
// The key's bytes before the container: the build, the host wave mode, the
// diagnostics mark and the rules.
inline constexpr usize kKeyed = 32 + 1 + 1 + 32;

// Verifying-trace converters (`VTR1` payload).
inline constexpr std::string_view kTraceConverter = "shader.trace.dxil";
inline constexpr std::string_view kTraceQuadConverter = "shader-quad-mask.trace.dxil";
inline constexpr u32 kTraceVersion = 1;

namespace detail {
// Little-endian words and length-prefixed lists (`VSH1`).
[[nodiscard]] std::vector<u8> encode(const HostShader& shader);
[[nodiscard]] std::optional<HostShader> decode(std::span<const u8> bytes);

// `VTR1` payload encoding and zero-copy header view.
struct Vtr1View {
  std::array<shader::trace::RulePair, shader::trace::kRuleCount> pairs{};
  u16 trace_count = 0;
  std::array<u8, 32> rules_for_digest{};
  std::array<u8, 32> host_shader_id{};
  std::span<const u8> vsh1_bytes;

  [[nodiscard]] std::span<const shader::trace::RulePair> trace_pairs() const noexcept {
    return {pairs.data(), trace_count};
  }
};

[[nodiscard]] std::vector<u8> encode_vtr1(std::span<const shader::trace::RulePair> pairs,
                                          const std::array<u8, 32>& rules_for_digest,
                                          const std::array<u8, 32>& host_shader_id, std::span<const u8> vsh1_bytes);
[[nodiscard]] std::optional<Vtr1View> decode_vtr1(std::span<const u8> bytes) noexcept;
[[nodiscard]] bool parse_trace_cache_switch(std::optional<std::string_view> value) noexcept;

// Tests: forgets the cache folder and re-reads `LARP_NEO_TRACE_CACHE` on next access.
void reset();
void reset_trace_counts() noexcept;
}  // namespace detail

}  // namespace larp::gpu::shader_cache
