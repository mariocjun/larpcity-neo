// Verifying-trace rule registry and zero-heap thread-local trace recorder
// (design/ARCHITECTURE.md §5.2-5.3; Mokhov, Mitchell, Peyton Jones,
// "Build Systems a la Carte", ICFP 2018 / JFP 2020).
#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <span>
#include <string_view>

#include "larp/core/base.h"

namespace larp::shader::trace {

enum class RuleId : u16 {
  P0_Container = 0,
  P1_NativeExtract = 1,
  P2_Gfx10Decode = 2,
  P3_SsaSpill = 3,
  P4_StructureBdd = 4,
  P5_ResourceIo = 5,
  P7_RayQuerySites = 6,
  P8_WaveAnalysis = 7,
  LowerSalu = 8,
  LowerValuInt = 9,
  LowerValuFloat = 10,
  LowerCmp = 11,
  LowerSmem = 12,
  LowerBuf = 13,
  LowerImage = 14,
  LowerSample = 15,
  LowerInterpExport = 16,
  LowerLds = 17,
  LowerWave = 18,
  LowerBvhRayQuery = 19,
  LowerHalves = 20,
  LowerMesh = 21,
  OptDeadFoldReuse = 22,
  OptFactsLoadsFixed = 23,
  PairsWave64To32 = 24,
  BitcodeContainerEmit = 25,
  QuadMaskPs = 26,
  RectListGs = 27,
  Count = 28,
};

inline constexpr usize kRuleCount = static_cast<usize>(RuleId::Count);
inline constexpr u64 kValidRuleMask = kRuleCount == 64 ? ~u64{0} : ((u64{1} << kRuleCount) - 1);

struct RuleDef {
  u16 id;
  u16 version;
  std::string_view name;
};

struct RulePair {
  u16 id = 0;
  u16 version = 0;
  friend constexpr bool operator==(const RulePair&, const RulePair&) = default;
};

#define LARP_RULE(rule_id, ver) \
  ::larp::shader::trace::RuleDef { static_cast<::larp::u16>(::larp::shader::trace::RuleId::rule_id), (ver), #rule_id }

inline constexpr std::array<RuleDef, kRuleCount> kRuleCatalog = {{
    LARP_RULE(P0_Container, 1),      LARP_RULE(P1_NativeExtract, 1),
    LARP_RULE(P2_Gfx10Decode, 1),    LARP_RULE(P3_SsaSpill, 1),
    LARP_RULE(P4_StructureBdd, 1),   LARP_RULE(P5_ResourceIo, 1),
    LARP_RULE(P7_RayQuerySites, 1),  LARP_RULE(P8_WaveAnalysis, 1),
    LARP_RULE(LowerSalu, 1),         LARP_RULE(LowerValuInt, 1),
    LARP_RULE(LowerValuFloat, 1),    LARP_RULE(LowerCmp, 1),
    LARP_RULE(LowerSmem, 1),         LARP_RULE(LowerBuf, 1),
    LARP_RULE(LowerImage, 1),        LARP_RULE(LowerSample, 1),
    LARP_RULE(LowerInterpExport, 1), LARP_RULE(LowerLds, 1),
    LARP_RULE(LowerWave, 1),         LARP_RULE(LowerBvhRayQuery, 1),
    LARP_RULE(LowerHalves, 1),       LARP_RULE(LowerMesh, 1),
    LARP_RULE(OptDeadFoldReuse, 1),  LARP_RULE(OptFactsLoadsFixed, 1),
    LARP_RULE(PairsWave64To32, 1),   LARP_RULE(BitcodeContainerEmit, 1),
    LARP_RULE(QuadMaskPs, 1),        LARP_RULE(RectListGs, 1),
}};

// Proves at compile time that all RuleIds are dense 0..N-1 (N <= 64), unique,
// version >= 1, and non-empty named.
consteval bool verify_rule_catalog(std::span<const RuleDef> rules) noexcept {
  if (rules.empty() || rules.size() > 64) return false;
  u64 seen = 0;
  for (usize i = 0; i < rules.size(); ++i) {
    const RuleDef& r = rules[i];
    if (r.id != i || r.id >= rules.size()) return false;
    if (r.version < 1) return false;
    if (r.name.empty()) return false;
    const u64 bit = u64{1} << r.id;
    if ((seen & bit) != 0) return false;
    seen |= bit;
  }
  const u64 expected = rules.size() == 64 ? ~u64{0} : ((u64{1} << rules.size()) - 1);
  return seen == expected;
}

static_assert(verify_rule_catalog(kRuleCatalog),
              "Rule catalog must have dense unique ids 0..N-1 (N <= 64), version >= 1, and non-empty names");

// Zero-heap thread-local bitmask of rules consulted during the current translation.
inline thread_local u64 g_tls_trace_bits = 0;

inline void record_rule(RuleId id) noexcept { g_tls_trace_bits |= (u64{1} << static_cast<u16>(id)); }

// Captures the mask of rules consulted within its dynamic extent, isolating nested or
// prior untraced calls without heap allocations.
class TraceScope {
 public:
  TraceScope() noexcept : saved_(g_tls_trace_bits) { g_tls_trace_bits = 0; }
  TraceScope(const TraceScope&) = delete;
  TraceScope& operator=(const TraceScope&) = delete;
  ~TraceScope() noexcept {
    if (!finished_) g_tls_trace_bits = saved_ | g_tls_trace_bits;
  }

  [[nodiscard]] u64 fired_mask() const noexcept { return finished_ ? captured_ : g_tls_trace_bits; }

  [[nodiscard]] u64 finish() noexcept {
    if (!finished_) {
      captured_ = g_tls_trace_bits;
      g_tls_trace_bits = saved_ | captured_;
      finished_ = true;
    }
    return captured_;
  }

 private:
  u64 saved_ = 0;
  u64 captured_ = 0;
  bool finished_ = false;
};

namespace detail {
inline std::array<std::atomic<u16>, kRuleCount> g_version_overrides{};
}  // namespace detail

[[nodiscard]] inline u16 current_rule_version(u16 id) noexcept {
  if (id >= kRuleCount) return 0;
  const u16 ov = detail::g_version_overrides[id].load(std::memory_order_relaxed);
  return ov != 0 ? ov : kRuleCatalog[id].version;
}

[[nodiscard]] inline u16 current_rule_version(RuleId id) noexcept { return current_rule_version(static_cast<u16>(id)); }

[[nodiscard]] inline std::string_view rule_name(u16 id) noexcept {
  return id < kRuleCount ? kRuleCatalog[id].name : std::string_view{"UnknownRule"};
}

[[nodiscard]] inline std::string_view rule_name(RuleId id) noexcept { return rule_name(static_cast<u16>(id)); }

inline void set_rule_version_override_for_tests(RuleId id, u16 version) noexcept {
  const u16 idx = static_cast<u16>(id);
  if (idx < kRuleCount) detail::g_version_overrides[idx].store(version, std::memory_order_relaxed);
}

inline void clear_rule_version_overrides_for_tests() noexcept {
  for (auto& ov : detail::g_version_overrides) ov.store(0, std::memory_order_relaxed);
}

struct ExpandedTrace {
  std::array<RulePair, kRuleCount> pairs{};
  u16 count = 0;
  [[nodiscard]] std::span<const RulePair> span() const noexcept { return {pairs.data(), count}; }
};

// Expands `fired_mask` in ascending RuleId order to sorted (RuleId, active version) pairs.
[[nodiscard]] inline ExpandedTrace expand_trace_mask(u64 fired_mask) noexcept {
  ExpandedTrace out;
  u64 bits = fired_mask & kValidRuleMask;
  while (bits != 0) {
    const u16 id = static_cast<u16>(std::countr_zero(bits));
    out.pairs[out.count++] = RulePair{id, current_rule_version(id)};
    bits &= (bits - 1);
  }
  return out;
}

[[nodiscard]] inline bool verify_trace_pairs(std::span<const RulePair> pairs) noexcept {
  for (const RulePair& p : pairs) {
    if (p.id >= kRuleCount || p.version != current_rule_version(p.id)) return false;
  }
  return true;
}

}  // namespace larp::shader::trace
