// Unit tests for `larp::shader::trace` (`consteval` rule registry + TLS trace
// bitmask) and `larp::gpu::shader_cache` Verifying-Trace (`VTR1`), Early Cutoff,
// selective invalidation, and `audit_cached_shader` (`design/ARCHITECTURE.md`
// §5.2-5.3).
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <latch>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#include <windows.h>
#endif

#include "check.h"
#include "larp/core/hash.h"
#include "larp/core/platform.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/shader_cache.h"
#include "larp/shader/dxbc.h"
#include "larp/shader/emit/by_hash.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/lower.h"
#include "larp/shader/io.h"
#include "larp/shader/ir.h"
#include "larp/shader/native.h"
#include "larp/shader/resource.h"
#include "larp/shader/rule_trace.h"
#include "larp/shader/structure.h"

using namespace larp;
namespace fs = std::filesystem;
namespace sc = larp::gpu::shader_cache;
namespace tr = larp::shader::trace;
namespace sh = larp::shader;
namespace em = larp::shader::emit;

namespace {

// ---- Compile-time negative proofs for `consteval verify_rule_catalog` ----
constexpr std::array<tr::RuleDef, 0> kEmptyCatalog{};
constexpr std::array<tr::RuleDef, 2> kDuplicateIdCatalog = {{
    {0, 1, "First"},
    {0, 1, "Duplicate"},
}};
constexpr std::array<tr::RuleDef, 2> kGapIdCatalog = {{
    {0, 1, "First"},
    {2, 1, "Gap"},
}};
constexpr std::array<tr::RuleDef, 2> kOutOfOrderCatalog = {{
    {1, 1, "Second"},
    {0, 1, "First"},
}};
constexpr std::array<tr::RuleDef, 2> kZeroVersionCatalog = {{
    {0, 1, "First"},
    {1, 0, "ZeroVer"},
}};
constexpr std::array<tr::RuleDef, 2> kEmptyNameCatalog = {{
    {0, 1, "First"},
    {1, 1, ""},
}};

static_assert(tr::verify_rule_catalog(tr::kRuleCatalog));
static_assert(!tr::verify_rule_catalog(kEmptyCatalog));
static_assert(!tr::verify_rule_catalog(kDuplicateIdCatalog));
static_assert(!tr::verify_rule_catalog(kGapIdCatalog));
static_assert(!tr::verify_rule_catalog(kOutOfOrderCatalog));
static_assert(!tr::verify_rule_catalog(kZeroVersionCatalog));
static_assert(!tr::verify_rule_catalog(kEmptyNameCatalog));

void set_trace_env(const char* kv) {
#ifdef _WIN32
  (void)_putenv(kv);
#else
  (void)kv;
#endif
}

// Restores global shader_cache state, env var, and version overrides after each test.
struct TraceTestGuard {
  sc::TranslatorHooks prev_hooks;
  TraceTestGuard() : prev_hooks(sc::translator_hooks()) {
    tr::clear_rule_version_overrides_for_tests();
    sc::detail::reset();
    sc::detail::reset_trace_counts();
  }
  ~TraceTestGuard() {
    tr::clear_rule_version_overrides_for_tests();
    set_trace_env("LARP_NEO_TRACE_CACHE=");
    sc::set_translator_hooks(prev_hooks);
    sc::detail::reset();
    sc::detail::reset_trace_counts();
  }
};

Path test_cache_dir(std::string_view sub) {
  const Path dir = check::temp_dir() / "shader-trace-cache" / sub;
  std::error_code ec;
  fs::remove_all(dir, ec);
  return dir;
}

std::vector<u8> unhex_bytes(std::string_view s) {
  const auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  std::vector<u8> out;
  out.reserve(s.size() / 2);
  for (usize i = 0; i + 1 < s.size(); i += 2) {
    const int hi = nibble(s[i]);
    const int lo = nibble(s[i + 1]);
    if (hi < 0 || lo < 0) break;
    out.push_back(static_cast<u8>((hi << 4) | lo));
  }
  return out;
}

// Loads up to `max_count` valid console DXBC containers from `tests/unit/translate_cases_500.txt`.
std::vector<std::vector<u8>> load_sample_containers(usize max_count) {
  std::vector<std::vector<u8>> out;
  const fs::path cases_path = fs::path(LARP_SOURCE_ROOT) / "tests/unit/translate_cases_500.txt";
  std::ifstream in(cases_path);
  std::string line;
  while (out.size() < max_count && std::getline(in, line)) {
    const usize sp = line.find(' ');
    if (sp == std::string::npos) continue;
    std::string_view hex(line);
    hex.remove_prefix(sp + 1);
    while (!hex.empty() && (hex.back() == '\r' || hex.back() == '\n' || hex.back() == ' ')) hex.remove_suffix(1);
    std::vector<u8> bytes = unhex_bytes(hex);
    if (!bytes.empty()) out.push_back(std::move(bytes));
  }
  return out;
}

gpu::HostShader as_gpu_shader(const em::HostShader& s) {
  gpu::HostShader out;
  out.stage = s.stage;
  out.dxil = s.dxil;
  out.user_data.reserve(s.user_data.size());
  for (const em::UserData& u : s.user_data) out.user_data.push_back({u.index, u.slot, u.root, u.dword});
  out.samplers = s.samplers;
  out.static_samplers = s.static_samplers;
  out.root_cbvs = s.root_cbvs;
  out.table_cbvs = s.table_cbvs;
  out.root_srvs = s.root_srvs;
  out.root_uavs = s.root_uavs;
  out.root_indexed_views = s.root_indexed_views;
  out.half_views = s.half_views;
  out.half_accesses = s.half_accesses;
  out.lds_meetings = s.lds_meetings;
  out.constant_reads.reserve(s.constant_reads.size());
  for (const auto& [a, b, c, d] : s.constant_reads) out.constant_reads.push_back({u32{a}, b, c, d});
  out.slot_views = s.slot_views;
  return out;
}

// Synthetic minimal DXBC container tagged with `salt` and `kind_tag`.
std::vector<u8> synthetic_container(u32 salt, u8 kind_tag = 0) {
  std::vector<u8> c(0x28, 0);
  std::memcpy(c.data(), "DXBC", 4);
  c[0x14] = 1;
  const u32 total = static_cast<u32>(c.size());
  std::memcpy(c.data() + 0x18, &total, 4);
  std::memcpy(c.data() + 0x20, &salt, 4);
  c[0x24] = kind_tag;
  return c;
}

// Translates a real GFX10 `image_bvh64_intersect_ray` compute program through
// `ir::build -> structure -> resource::track -> io::raise -> lower::lower`,
// exercising the real `Lower::bvh` rule hook in `lower_intersect.cpp`.
sc::Translation translate_real_bvh_program(u32 salt) {
  // s[4:7] = title-memory BVH descriptor (word1 = 0x80000000, word3 = 0x81000000);
  // initialize v[20:31]; image_bvh64_intersect_ray v[32:35], v[20:31], s[4:7]; s_endpgm.
  std::vector<u32> words = {
      0xbe84'0380, 0xbe85'03ff, 0x8000'0000, 0xbe86'03c1, 0xbe87'03ff, 0x8100'0000,
  };
  for (u32 r = 20; r < 32; ++r) words.push_back(0x7e00'0280u | (r << 17) | (salt & 7u));
  words.push_back(0xf19c'0f01);
  words.push_back(0x0001'2014);
  words.push_back(0xbf81'0000);
  sh::NativeProgram native;
  native.stage = sh::HwStage::Cs;
  native.vgprs = 64;
  native.wave64 = false;
  native.io = sh::ComputeIo{.rsrc2 = 0, .threads = {64, 1, 1}};
  native.code.resize(words.size() * 4);
  std::memcpy(native.code.data(), words.data(), native.code.size());

  auto p = sh::ir::build(native.code, native.wave64, native.vgprs);
  if (!p) return std::unexpected(p.error().message());
  auto st = sh::structure::structure(*p);
  if (!st) return std::unexpected(st.error().message());
  auto res = sh::resource::track(*p, native.layout, native.stage, &*st);
  if (!res) return std::unexpected(res.error().message());
  auto io = sh::io::raise(*p, native);
  if (!io) return std::unexpected(io.error().message());
  const em::lower::Parts parts{
      .native = native,
      .p = *p,
      .st = *st,
      .io = *io,
      .res = *res,
  };
  auto lowered = em::lower::lower(parts);
  if (!lowered) return std::unexpected(lowered.error().message());
  gpu::HostShader out;
  out.stage = sh::HwStage::Cs;
  out.dxil = std::move(lowered->dxil);
  for (const em::UserData& u : lowered->user_data) out.user_data.push_back({u.index, u.slot, u.root, u.dword});
  out.root_cbvs = std::move(lowered->root_cbvs);
  out.root_srvs = std::move(lowered->root_srvs);
  out.root_uavs = std::move(lowered->root_uavs);
  return out;
}

std::vector<Path> regular_files_under(const Path& root) {
  std::vector<Path> files;
  std::error_code ec;
  if (!fs::exists(root, ec)) return files;
  for (const auto& e : fs::recursive_directory_iterator(root, ec)) {
    if (e.is_regular_file(ec)) files.push_back(e.path());
  }
  std::ranges::sort(files);
  return files;
}

}  // namespace

TEST(shader_rule_trace_scope_zero_heap_and_nesting) {
  TraceTestGuard guard;
  // Untraced rule before scope must NOT leak into a fresh TraceScope.
  tr::record_rule(tr::RuleId::LowerMesh);
  u64 outer_mask = 0;
  u64 inner_mask = 0;
  {
    tr::TraceScope outer;
    tr::record_rule(tr::RuleId::P0_Container);
    {
      tr::TraceScope inner;
      tr::record_rule(tr::RuleId::LowerBvhRayQuery);
      inner_mask = inner.finish();
    }
    tr::record_rule(tr::RuleId::BitcodeContainerEmit);
    outer_mask = outer.finish();
  }
  CHECK(inner_mask == (u64{1} << static_cast<u16>(tr::RuleId::LowerBvhRayQuery)));
  const u64 expected_outer = (u64{1} << static_cast<u16>(tr::RuleId::P0_Container)) |
                             (u64{1} << static_cast<u16>(tr::RuleId::LowerBvhRayQuery)) |
                             (u64{1} << static_cast<u16>(tr::RuleId::BitcodeContainerEmit));
  CHECK(outer_mask == expected_outer);

  const auto expanded = tr::expand_trace_mask(outer_mask);
  REQUIRE(expanded.count == 3);
  CHECK(expanded.pairs[0] == (tr::RulePair{static_cast<u16>(tr::RuleId::P0_Container), 1}));
  CHECK(expanded.pairs[1] == (tr::RulePair{static_cast<u16>(tr::RuleId::LowerBvhRayQuery), 1}));
  CHECK(expanded.pairs[2] == (tr::RulePair{static_cast<u16>(tr::RuleId::BitcodeContainerEmit), 1}));
  CHECK(tr::verify_trace_pairs(expanded.span()));

  tr::set_rule_version_override_for_tests(tr::RuleId::LowerBvhRayQuery, 2);
  CHECK(!tr::verify_trace_pairs(expanded.span()));
  tr::clear_rule_version_overrides_for_tests();
  CHECK(tr::verify_trace_pairs(expanded.span()));
}

// (a) Default `=0` legacy `VSH1` parity + (b) `LARP_NEO_TRACE_CACHE=" 1 "` runtime adherence.
TEST(shader_trace_cache_legacy_vsh1_parity_and_switch_adherence) {
  TraceTestGuard guard;

  CHECK(!sc::detail::parse_trace_cache_switch(std::nullopt));
  CHECK(!sc::detail::parse_trace_cache_switch(""));
  CHECK(!sc::detail::parse_trace_cache_switch("   "));
  CHECK(!sc::detail::parse_trace_cache_switch("0"));
  CHECK(!sc::detail::parse_trace_cache_switch(" 0 "));
  CHECK(!sc::detail::parse_trace_cache_switch("off"));
  CHECK(!sc::detail::parse_trace_cache_switch("false"));
  CHECK(sc::detail::parse_trace_cache_switch("1"));
  CHECK(sc::detail::parse_trace_cache_switch(" 1 "));
  CHECK(sc::detail::parse_trace_cache_switch("\t1\r\n"));
  CHECK(sc::detail::parse_trace_cache_switch("on"));
  CHECK(sc::detail::parse_trace_cache_switch(" ON "));

  static std::atomic<u32> s_calls{0};
  static u8 s_build_byte = 0x42;
  static constexpr u8 kEnvByte = 0x77;

  sc::TranslatorHooks hooks;
  hooks.translate = [](std::span<const u8> c) -> sc::Translation {
    s_calls.fetch_add(1, std::memory_order_relaxed);
    auto r = em::translate(c);
    if (!r) return std::unexpected(r.error().message());
    return as_gpu_shader(*r);
  };
  hooks.build = [](std::array<u8, 32>* out) {
    out->fill(s_build_byte);
    return true;
  };
  hooks.variant_environment = [](std::array<u8, 32>* out) {
    out->fill(kEnvByte);
    return true;
  };
  hooks.rules_for = [](std::span<const u8> c) { return em::rules_for(c); };
  hooks.host_uses_wave32 = [] { return false; };
  sc::set_translator_hooks(hooks);

  const auto samples = load_sample_containers(8);
  REQUIRE(!samples.empty());
  std::vector<u8> valid_container;
  for (const auto& c : samples) {
    if (em::translate(c).has_value()) {
      valid_container = c;
      break;
    }
  }
  REQUIRE(!valid_container.empty());

  // ---- (a) Legacy default `=0`: writes `VSH1` and keys on `build` ----
  set_trace_env("LARP_NEO_TRACE_CACHE=0");
  sc::detail::reset();
  CHECK(!sc::trace_cache_enabled());
  const Path legacy_dir = test_cache_dir("legacy-vsh1");
  sc::use_shader_cache(legacy_dir);
  s_calls.store(0);
  s_build_byte = 0x42;

  const auto legacy_first = sc::host_shader(valid_container);
  REQUIRE(legacy_first.has_value());
  CHECK(s_calls.load() == 1);
  const auto legacy_second = sc::host_shader(valid_container);
  REQUIRE(legacy_second.has_value());
  CHECK(s_calls.load() == 1);
  CHECK(*legacy_first == *legacy_second);

  const auto legacy_files = regular_files_under(legacy_dir);
  REQUIRE(legacy_files.size() == 1);
  {
    const auto mapped = MappedFile::open_read(legacy_files[0]);
    REQUIRE(mapped.has_value());
    REQUIRE(mapped->bytes().size() > 4);
    CHECK(std::memcmp(mapped->bytes().data(), "VSH1", 4) == 0);
    CHECK(!sc::detail::decode_vtr1(mapped->bytes()).has_value());
  }
  // Changing monolithic `build` digest invalidates in legacy `VSH1` mode.
  s_build_byte = 0x43;
  CHECK(sc::host_shader(valid_container).has_value());
  CHECK(s_calls.load() == 2);

  // ---- (b) Runtime `LARP_NEO_TRACE_CACHE=" 1 "`: writes `VTR1` and ignores monolithic `build` ----
  set_trace_env("LARP_NEO_TRACE_CACHE= 1 ");
  sc::detail::reset();
  sc::detail::reset_trace_counts();
  CHECK(sc::trace_cache_enabled());
  const Path trace_dir = test_cache_dir("trace-vtr1");
  sc::use_shader_cache(trace_dir);
  s_calls.store(0);

  const auto trace_first = sc::host_shader(valid_container);
  REQUIRE(trace_first.has_value());
  CHECK(s_calls.load() == 1);
  CHECK(*trace_first == *legacy_first);
  CHECK(sc::trace_counts().trace_misses == 1 && sc::trace_counts().trace_hits == 0);

  // Monolithic `build` changes (e.g. unrelated shader::sources() edit), `variant_environment` and rules do not -> HIT!
  s_build_byte = 0x99;
  const auto trace_second = sc::host_shader(valid_container);
  REQUIRE(trace_second.has_value());
  CHECK(s_calls.load() == 1);
  CHECK(*trace_second == *trace_first);
  CHECK(sc::trace_counts().trace_hits == 1 && sc::trace_counts().trace_misses == 1);

  const auto trace_files = regular_files_under(trace_dir);
  REQUIRE(trace_files.size() == 1);
  {
    const auto mapped = MappedFile::open_read(trace_files[0]);
    REQUIRE(mapped.has_value());
    const auto view = sc::detail::decode_vtr1(mapped->bytes());
    REQUIRE(view.has_value());
    CHECK(view->trace_count >= 5);
    CHECK(view->rules_for_digest == em::rules_for(valid_container));
    CHECK(view->host_shader_id == blake3_256(view->vsh1_bytes));
    const auto decoded = sc::detail::decode(view->vsh1_bytes);
    REQUIRE(decoded.has_value());
    CHECK(*decoded == *trace_first);
  }
}

// (c) Selective invalidation: bumping `LowerBvhRayQuery` invalidates ONLY shaders whose trace
// recorded `LowerBvhRayQuery`, yielding 100% cache hits (`0` re-translations) on pure ALU/pixel shaders.
TEST(shader_trace_cache_selective_invalidation_bvh_vs_alu) {
  TraceTestGuard guard;
  set_trace_env("LARP_NEO_TRACE_CACHE=1");
  sc::detail::reset();
  sc::detail::reset_trace_counts();

  // Collect real pure ALU/pixel/vertex containers from `translate_cases_500.txt` that translate cleanly
  // without firing `LowerBvhRayQuery`.
  const auto raw_cases = load_sample_containers(60);
  std::vector<std::vector<u8>> alu_containers;
  for (const auto& c : raw_cases) {
    tr::TraceScope scope;
    const auto r = em::translate(c);
    const u64 mask = scope.finish();
    if (!r) continue;
    if ((mask & (u64{1} << static_cast<u16>(tr::RuleId::LowerBvhRayQuery))) == 0) {
      alu_containers.push_back(c);
      if (alu_containers.size() == 8) break;
    }
  }
  REQUIRE(alu_containers.size() >= 4);

  // Create 3 distinct BVH containers backed by the real `Lower::bvh` GFX10 translator path.
  std::vector<std::vector<u8>> bvh_containers;
  for (u32 k = 0; k < 3; ++k) bvh_containers.push_back(synthetic_container(0xB700 + k, /*kind_tag=*/0xB7));

  static std::atomic<u32> s_alu_translations{0};
  static std::atomic<u32> s_bvh_translations{0};
  s_alu_translations.store(0);
  s_bvh_translations.store(0);

  sc::TranslatorHooks hooks;
  hooks.translate = [](std::span<const u8> c) -> sc::Translation {
    if (c.size() == 0x28 && c[0x24] == 0xB7) {
      s_bvh_translations.fetch_add(1, std::memory_order_relaxed);
      u32 salt = 0;
      std::memcpy(&salt, c.data() + 0x20, 4);
      return translate_real_bvh_program(salt);
    }
    s_alu_translations.fetch_add(1, std::memory_order_relaxed);
    auto r = em::translate(c);
    if (!r) return std::unexpected(r.error().message());
    return as_gpu_shader(*r);
  };
  hooks.variant_environment = [](std::array<u8, 32>* out) {
    out->fill(0x55);
    return true;
  };
  hooks.rules_for = [](std::span<const u8> c) { return em::rules_for(c); };
  hooks.host_uses_wave32 = [] { return false; };
  sc::set_translator_hooks(hooks);

  const Path cache_dir = test_cache_dir("selective-bvh");
  sc::use_shader_cache(cache_dir);

  // Cold pass: populate all ALU and BVH shaders.
  for (const auto& c : alu_containers) REQUIRE(sc::host_shader(c).has_value());
  for (const auto& c : bvh_containers) {
    const auto r = sc::host_shader(c);
    if (!r) std::printf("BVH translate error: %s\n", r.error().c_str());
    REQUIRE(r.has_value());
  }
  CHECK(s_alu_translations.load() == alu_containers.size());
  CHECK(s_bvh_translations.load() == bvh_containers.size());

  // Warm pass before bump: 100% hits across both sets.
  sc::detail::reset_trace_counts();
  for (const auto& c : alu_containers) REQUIRE(sc::host_shader(c).has_value());
  for (const auto& c : bvh_containers) {
    const auto r = sc::host_shader(c);
    if (!r) std::printf("BVH translate error: %s\n", r.error().c_str());
    REQUIRE(r.has_value());
  }
  CHECK(s_alu_translations.load() == alu_containers.size());
  CHECK(s_bvh_translations.load() == bvh_containers.size());
  CHECK(sc::trace_counts().trace_hits == alu_containers.size() + bvh_containers.size());
  CHECK(sc::trace_counts().trace_misses == 0);

  // Bump `LowerBvhRayQuery` version 1 -> 2!
  tr::set_rule_version_override_for_tests(tr::RuleId::LowerBvhRayQuery, 2);
  sc::detail::reset_trace_counts();
  s_alu_translations.store(0);
  s_bvh_translations.store(0);

  // Pure ALU/pixel shaders: 100% cache hits, ZERO re-translations!
  for (const auto& c : alu_containers) REQUIRE(sc::host_shader(c).has_value());
  CHECK(s_alu_translations.load() == 0);
  CHECK(sc::trace_counts().trace_hits == alu_containers.size());
  CHECK(sc::trace_counts().trace_misses == 0);

  // BVH ray-query shaders: 100% invalidated and re-translated!
  for (const auto& c : bvh_containers) {
    const auto r = sc::host_shader(c);
    if (!r) std::printf("BVH translate error: %s\n", r.error().c_str());
    REQUIRE(r.has_value());
  }
  CHECK(s_bvh_translations.load() == bvh_containers.size());
  CHECK(sc::trace_counts().trace_misses == bvh_containers.size());
  // Because emitted DXIL of the BVH shaders did not change on a version-only bump, Early Cutoff fires on all 3!
  CHECK(sc::trace_counts().early_cutoff_hits == bvh_containers.size());

  // Subsequent lookup of BVH shaders hits `verifyVT` with updated `(LowerBvhRayQuery, 2)` in VTR1!
  sc::detail::reset_trace_counts();
  s_bvh_translations.store(0);
  for (const auto& c : bvh_containers) {
    const auto r = sc::host_shader(c);
    if (!r) std::printf("BVH translate error: %s\n", r.error().c_str());
    REQUIRE(r.has_value());
  }
  CHECK(s_bvh_translations.load() == 0);
  CHECK(sc::trace_counts().trace_hits == bvh_containers.size());
}

// (d) `by_hash` (`rules_for`) digest change invalidates ONLY the affected shader,
// and (e) Early Cutoff increments iff re-translated `HostShaderId` matches prior `HostShaderId`.
TEST(shader_trace_cache_by_hash_invalidation_and_early_cutoff) {
  TraceTestGuard guard;
  set_trace_env("LARP_NEO_TRACE_CACHE=1");
  sc::detail::reset();
  sc::detail::reset_trace_counts();

  static std::atomic<u32> s_translates_a{0};
  static std::atomic<u32> s_translates_b{0};
  static u8 s_rules_digest_a = 0x10;
  static u8 s_dxil_mutation_b = 0x00;
  s_translates_a.store(0);
  s_translates_b.store(0);
  s_rules_digest_a = 0x10;
  s_dxil_mutation_b = 0x00;

  const auto container_a = synthetic_container(1, 0xA1);
  const auto container_b = synthetic_container(2, 0xB2);

  sc::TranslatorHooks hooks;
  hooks.translate = [](std::span<const u8> c) -> sc::Translation {
    tr::record_rule(tr::RuleId::P0_Container);
    tr::record_rule(tr::RuleId::LowerValuFloat);
    tr::record_rule(tr::RuleId::BitcodeContainerEmit);
    gpu::HostShader h;
    h.stage = sh::HwStage::Ps;
    if (c[0x24] == 0xA1) {
      s_translates_a.fetch_add(1, std::memory_order_relaxed);
      h.dxil = {0xAA, 0x01, 0x02, 0x03};
    } else {
      s_translates_b.fetch_add(1, std::memory_order_relaxed);
      h.dxil = {0xBB, 0x01, 0x02, s_dxil_mutation_b};
    }
    return h;
  };
  hooks.variant_environment = [](std::array<u8, 32>* out) {
    out->fill(0x33);
    return true;
  };
  hooks.rules_for = [](std::span<const u8> c) {
    std::array<u8, 32> d{};
    d.fill(c[0x24] == 0xA1 ? s_rules_digest_a : u8{0x20});
    return d;
  };
  sc::set_translator_hooks(hooks);

  sc::use_shader_cache(test_cache_dir("by-hash-and-cutoff"));
  REQUIRE(sc::host_shader(container_a).has_value());
  REQUIRE(sc::host_shader(container_b).has_value());
  CHECK(s_translates_a.load() == 1 && s_translates_b.load() == 1);

  // ---- (d) Change `rules_for` ONLY for shader A ----
  s_rules_digest_a = 0x11;
  sc::detail::reset_trace_counts();
  REQUIRE(sc::host_shader(container_b).has_value());
  CHECK(s_translates_b.load() == 1);  // Unchanged shader B is untouched!
  CHECK(sc::trace_counts().trace_hits == 1);

  REQUIRE(sc::host_shader(container_a).has_value());
  CHECK(s_translates_a.load() == 2);  // Only affected shader A re-translated!
  CHECK(sc::trace_counts().trace_misses == 1);
  CHECK(sc::trace_counts().early_cutoff_hits == 1);  // Same DXIL -> Early Cutoff!

  // ---- (e) Bump `LowerValuFloat` when A's DXIL stays identical vs B's DXIL changes ----
  s_dxil_mutation_b = 0xFF;  // B will now emit different DXIL bytes!
  tr::set_rule_version_override_for_tests(tr::RuleId::LowerValuFloat, 2);
  sc::detail::reset_trace_counts();

  REQUIRE(sc::host_shader(container_a).has_value());
  CHECK(s_translates_a.load() == 3);
  CHECK(sc::trace_counts().early_cutoff_hits == 1);  // A's HostShaderId matched!

  const auto updated_b = sc::host_shader(container_b);
  REQUIRE(updated_b.has_value());
  CHECK(updated_b->dxil.back() == 0xFF);
  CHECK(s_translates_b.load() == 2);
  CHECK(sc::trace_counts().early_cutoff_hits == 1);  // B's HostShaderId changed -> NO early cutoff!
}

// (f) `audit_cached_shader` catches unbumped rule mutation and names the fired rules.
TEST(shader_trace_cache_audit_catches_unbumped_mutation) {
  TraceTestGuard guard;
  set_trace_env("LARP_NEO_TRACE_CACHE=1");
  sc::detail::reset();

  static u8 s_emitted_byte = 0x10;
  s_emitted_byte = 0x10;
  const auto c = synthetic_container(0x9001, 0xC1);

  sc::TranslatorHooks hooks;
  hooks.translate = [](std::span<const u8>) -> sc::Translation {
    tr::record_rule(tr::RuleId::P0_Container);
    tr::record_rule(tr::RuleId::LowerSample);
    tr::record_rule(tr::RuleId::OptDeadFoldReuse);
    tr::record_rule(tr::RuleId::BitcodeContainerEmit);
    gpu::HostShader h;
    h.stage = sh::HwStage::Ps;
    h.dxil = {0x44, 0x58, 0x42, 0x43, s_emitted_byte};
    return h;
  };
  hooks.variant_environment = [](std::array<u8, 32>* out) {
    out->fill(0x88);
    return true;
  };
  hooks.rules_for = [](std::span<const u8>) {
    std::array<u8, 32> d{};
    d.fill(0x01);
    return d;
  };
  sc::set_translator_hooks(hooks);

  sc::use_shader_cache(test_cache_dir("audit-cache"));
  // Before caching: missing.
  CHECK(sc::audit_cached_shader(c) == sc::AuditResult::CacheEntryMissing);

  REQUIRE(sc::host_shader(c).has_value());
  // Consistent cache + translator: VerifiedMatch.
  const sc::AuditResult clean = sc::audit_cached_shader(c);
  CHECK(clean == sc::AuditResult::VerifiedMatch && clean.ok());
  CHECK(clean.stored_host_shader_id == clean.actual_host_shader_id);

  // Simulate a developer mutating `LowerSample` output WITHOUT bumping `RuleDef::version`!
  s_emitted_byte = 0x22;
  const sc::AuditResult caught = sc::audit_cached_shader(c);
  CHECK(caught == sc::AuditResult::UnbumpedRuleDetected && !caught.ok());
  CHECK(caught.stored_host_shader_id != caught.actual_host_shader_id);
  CHECK(std::ranges::find(caught.fired_rules, "LowerSample") != caught.fired_rules.end());
  CHECK(std::ranges::find(caught.fired_rules, "OptDeadFoldReuse") != caught.fired_rules.end());
  CHECK(caught.message.find("LowerSample") != std::string::npos);

  // Once the developer bumps `LowerSample`, `verifyVT` already invalidates the entry -> StaleTraceInvalidated (ok).
  tr::set_rule_version_override_for_tests(tr::RuleId::LowerSample, 2);
  const sc::AuditResult bumped = sc::audit_cached_shader(c);
  CHECK(bumped == sc::AuditResult::StaleTraceInvalidated && bumped.ok());
}

TEST(shader_trace_cache_corrupted_decodable_vsh1_payload_misses_and_retranslates) {
  TraceTestGuard guard;
  set_trace_env("LARP_NEO_TRACE_CACHE=1");
  sc::detail::reset();
  sc::detail::reset_trace_counts();

  static std::atomic<u32> s_translates{0};
  s_translates.store(0);
  const auto c = synthetic_container(0x9100, 0xD4);
  const std::vector<u8> expected_dxil = {0x44, 0x58, 0x42, 0x43, 0x11, 0x22, 0x33, 0x44};

  sc::TranslatorHooks hooks;
  hooks.translate = [](std::span<const u8>) -> sc::Translation {
    s_translates.fetch_add(1, std::memory_order_relaxed);
    tr::record_rule(tr::RuleId::P0_Container);
    tr::record_rule(tr::RuleId::BitcodeContainerEmit);
    gpu::HostShader h;
    h.stage = sh::HwStage::Ps;
    h.dxil = {0x44, 0x58, 0x42, 0x43, 0x11, 0x22, 0x33, 0x44};
    return h;
  };
  hooks.variant_environment = [](std::array<u8, 32>* out) {
    out->fill(0x77);
    return true;
  };
  hooks.rules_for = [](std::span<const u8>) {
    std::array<u8, 32> d{};
    d.fill(0x42);
    return d;
  };
  sc::set_translator_hooks(hooks);

  const Path cache_dir = test_cache_dir("corrupt-decodable-vsh1");
  sc::use_shader_cache(cache_dir);

  const auto first = sc::host_shader(c);
  REQUIRE(first.has_value());
  CHECK(first->dxil == expected_dxil);
  CHECK(s_translates.load() == 1);

  // Locate the VTR1 record on disk and flip one byte inside the embedded DXIL
  // payload so both `decode_vtr1` and `detail::decode(view->vsh1_bytes)` remain
  // structurally valid while `blake3_256(view->vsh1_bytes)` mismatches `host_shader_id`.
  Path entry_path;
  for (const auto& de : fs::recursive_directory_iterator(cache_dir)) {
    if (de.is_regular_file()) {
      entry_path = de.path();
      break;
    }
  }
  REQUIRE(!entry_path.empty());

  std::vector<u8> raw;
  {
    std::ifstream in(entry_path, std::ios::binary);
    raw.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
  const auto orig_view = sc::detail::decode_vtr1(raw);
  REQUIRE(orig_view.has_value());
  CHECK(blake3_256(orig_view->vsh1_bytes) == orig_view->host_shader_id);

  // Find `expected_dxil` inside the VTR1 payload and flip its last byte (0x44 ^ 0xFF).
  const auto it = std::search(raw.begin(), raw.end(), expected_dxil.begin(), expected_dxil.end());
  REQUIRE(it != raw.end());
  *(it + static_cast<std::ptrdiff_t>(expected_dxil.size() - 1)) ^= 0xFFu;

  // Confirm the mutated record still parses cleanly in both `decode_vtr1` and `detail::decode`.
  const auto damaged_view = sc::detail::decode_vtr1(raw);
  REQUIRE(damaged_view.has_value());
  const auto damaged_shader = sc::detail::decode(damaged_view->vsh1_bytes);
  REQUIRE(damaged_shader.has_value());
  CHECK(damaged_shader->dxil != expected_dxil);
  CHECK(blake3_256(damaged_view->vsh1_bytes) != damaged_view->host_shader_id);

  {
    std::ofstream out(entry_path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
  }

  CHECK(sc::audit_cached_shader(c) == sc::AuditResult::CacheEntryMissing);

  // Looking up `host_shader(c)` must reject the damaged VSH1 payload, retranslate,
  // repair the cache entry on disk, and return the intact DXIL bytes.
  sc::detail::reset_trace_counts();
  const auto recovered = sc::host_shader(c);
  REQUIRE(recovered.has_value());
  CHECK(recovered->dxil == expected_dxil);
  CHECK(s_translates.load() == 2);
  CHECK(sc::trace_counts().trace_hits == 0);
  CHECK(sc::trace_counts().trace_misses == 1);
  CHECK(sc::trace_counts().early_cutoff_hits == 0);

  // Subsequent warm lookup now hits the repaired VTR1 record cleanly.
  sc::detail::reset_trace_counts();
  const auto warm = sc::host_shader(c);
  REQUIRE(warm.has_value());
  CHECK(warm->dxil == expected_dxil);
  CHECK(s_translates.load() == 2);
  CHECK(sc::trace_counts().trace_hits == 1);

  std::error_code ec;
  fs::remove_all(cache_dir, ec);
}

// Multi-threaded NTFS stress: concurrent reader/rebuilder threads sharing `VTR1` entries across
// rule version invalidations without `MapViewOfFile` vs `MoveFileExW` replacement races.
TEST(shader_trace_cache_concurrent_readers_and_rebuild_on_ntfs) {
  TraceTestGuard guard;
  set_trace_env("LARP_NEO_TRACE_CACHE=1");
  sc::detail::reset();
  sc::detail::reset_trace_counts();

  std::vector<std::vector<u8>> containers;
  for (u32 i = 0; i < 8; ++i) containers.push_back(synthetic_container(0x4000 + i, static_cast<u8>(i & 1)));

  sc::TranslatorHooks hooks;
  hooks.translate = [](std::span<const u8> c) -> sc::Translation {
    tr::record_rule(tr::RuleId::P0_Container);
    u8 ver_byte = 1;
    if (c[0x24] != 0) {
      tr::record_rule(tr::RuleId::LowerBvhRayQuery);
      ver_byte = static_cast<u8>(tr::current_rule_version(tr::RuleId::LowerBvhRayQuery));
    }
    tr::record_rule(tr::RuleId::BitcodeContainerEmit);
    gpu::HostShader h;
    h.stage = sh::HwStage::Cs;
    h.dxil = {0x44, 0x58, c[0x20], c[0x24], ver_byte};
    return h;
  };
  hooks.variant_environment = [](std::array<u8, 32>* out) {
    out->fill(0xAA);
    return true;
  };
  hooks.rules_for = [](std::span<const u8>) {
    std::array<u8, 32> d{};
    d.fill(0x07);
    return d;
  };
  sc::set_translator_hooks(hooks);
  sc::use_shader_cache(test_cache_dir("concurrent-ntfs"));

  for (const auto& c : containers) REQUIRE(sc::host_shader(c).has_value());

  std::atomic<u32> failures{0};
  for (u16 ver = 2; ver <= 5; ++ver) {
    std::latch start_gate(4);
    tr::set_rule_version_override_for_tests(tr::RuleId::LowerBvhRayQuery, ver);
    std::vector<std::thread> workers;
    workers.reserve(4);
    for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&, t, ver] {
        start_gate.arrive_and_wait();
        for (int iter = 0; iter < 16; ++iter) {
          const auto& c = containers[static_cast<usize>((t * 3 + iter) & 7)];
          const auto r = sc::host_shader(c);
          if (!r || r->dxil.size() != 5) {
            failures.fetch_add(1, std::memory_order_relaxed);
            continue;
          }
          const u8 expected_ver = c[0x24] != 0 ? static_cast<u8>(ver) : u8{1};
          if (r->dxil[4] != expected_ver) failures.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    for (auto& w : workers) w.join();
  }
  CHECK(failures.load() == 0);
  for (const auto& c : containers) {
    const auto audit = sc::audit_cached_shader(c);
    CHECK(audit == sc::AuditResult::VerifiedMatch);
  }
}

// Optional `7x ABBA` real-corpus benchmark when `LARP_TRACE_BENCH_CORPUS` points to an external
// `created-shaders.bin` (or cache folder containing `pipelines/created-shaders.bin`).
// No-op during normal `ctest` runs when unset.
TEST(shader_trace_cache_abba_benchmark) {
  // NOLINTNEXTLINE(concurrency-mt-unsafe)
  const char* corpus_env = std::getenv("LARP_TRACE_BENCH_CORPUS");
  if (corpus_env == nullptr || corpus_env[0] == '\0') return;

  TraceTestGuard guard;
  Path bin_path(corpus_env);
  std::error_code ec;
  if (fs::is_directory(bin_path, ec)) {
    if (fs::is_regular_file(bin_path / "pipelines" / "created-shaders.bin", ec)) {
      bin_path = bin_path / "pipelines" / "created-shaders.bin";
    } else if (fs::is_regular_file(bin_path / "created-shaders.bin", ec)) {
      bin_path = bin_path / "created-shaders.bin";
    }
  }
  const auto mapped = MappedFile::open_read(bin_path);
  REQUIRE(mapped.has_value());

  auto parsed = gpu::pipeline::created::detail::parse_shaders(mapped->bytes()).first;
  std::vector<std::pair<std::string, std::vector<u8>>> sorted_all;
  sorted_all.reserve(parsed.size());
  for (auto& kv : parsed) sorted_all.emplace_back(kv.first, std::move(kv.second));
  std::ranges::sort(sorted_all, [](const auto& a, const auto& b) { return a.first < b.first; });

  const auto run_parallel = [](usize count, usize workers, auto&& fn) {
    std::atomic<usize> next{0};
    auto body = [&] {
      for (;;) {
        const usize idx = next.fetch_add(1, std::memory_order_relaxed);
        if (idx >= count) break;
        fn(idx);
      }
    };
#ifdef _WIN32
    using BodyFn = decltype(body);
    struct Thunk {
      static unsigned __stdcall run(void* arg) {
        (*static_cast<BodyFn*>(arg))();
        return 0;
      }
    };
    std::vector<uintptr_t> handles;
    handles.reserve(workers);
    for (usize t = 0; t < workers; ++t) {
      const uintptr_t h = _beginthreadex(nullptr, 16u << 20, &Thunk::run, &body, 0, nullptr);
      if (h != 0) handles.push_back(h);
    }
    if (handles.empty()) body();
    for (const uintptr_t h : handles) {
      WaitForSingleObject(reinterpret_cast<HANDLE>(h), INFINITE);
      CloseHandle(reinterpret_cast<HANDLE>(h));
    }
#else
    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (usize t = 0; t < workers; ++t) pool.emplace_back(body);
    for (auto& w : pool) w.join();
#endif
  };

  // Scan candidate containers in parallel (16 workers, 16 MiB stack) to assemble a deterministic
  // sample of >= 1,024 translatable containers (general containers <= 12 KiB plus real BVH & Mesh
  // containers from the corpus).
  constexpr usize kWorkers = 16;
  constexpr usize kTargetSample = 1024;
  const usize scan_limit = std::min<usize>(sorted_all.size(), 6000);
  std::vector<u8> ok_flag(scan_limit, 0);
  std::vector<u64> rule_masks(scan_limit, 0);
  run_parallel(scan_limit, kWorkers, [&](usize i) {
    const auto& bytes = sorted_all[i].second;
    // Translate <= 12 KiB general shaders and any candidate up to 64 KiB that may carry BVH/Mesh instructions.
    if (bytes.size() > 65536) return;
    tr::TraceScope scope;
    const auto r = em::translate(bytes);
    const u64 mask = scope.finish();
    if (!r) return;
    ok_flag[i] = 1;
    rule_masks[i] = mask;
  });

  std::vector<std::vector<u8>> corpus;
  corpus.reserve(kTargetSample + 64);
  usize bvh_in_sample = 0;
  usize mesh_in_sample = 0;
  for (usize i = 0; i < scan_limit; ++i) {
    if (ok_flag[i] == 0) continue;
    const u64 mask = rule_masks[i];
    const bool is_bvh = (mask & (u64{1} << static_cast<u16>(tr::RuleId::LowerBvhRayQuery))) != 0;
    const bool is_mesh = (mask & (u64{1} << static_cast<u16>(tr::RuleId::LowerMesh))) != 0;
    const bool small_general = sorted_all[i].second.size() <= 12288;
    const bool take = (small_general && corpus.size() < kTargetSample) || (is_bvh && bvh_in_sample < 16) ||
                      (is_mesh && mesh_in_sample < 64 && sorted_all[i].second.size() <= 16384);
    if (take && corpus.size() < kTargetSample + 64) {
      if (is_bvh) ++bvh_in_sample;
      if (is_mesh) ++mesh_in_sample;
      corpus.push_back(std::move(sorted_all[i].second));
    }
    if (corpus.size() >= kTargetSample && bvh_in_sample >= 8 && mesh_in_sample >= 32) break;
  }
  REQUIRE(corpus.size() >= 1000);

  static std::atomic<u64> s_bench_translations{0};
  sc::TranslatorHooks hooks;
  hooks.translate = [](std::span<const u8> c) -> sc::Translation {
    s_bench_translations.fetch_add(1, std::memory_order_relaxed);
    auto r = em::translate(c);
    if (!r) return std::unexpected(r.error().message());
    return as_gpu_shader(*r);
  };
  hooks.build = [](std::array<u8, 32>* out) {
    static const std::array<u8, 32> kBuildId = [] {
      Blake3 h;
      for (const sh::Source& src : sh::sources()) {
        h.pod(u64{src.text.size()});
        h.update(src.text.data(), src.text.size());
      }
      return h.finish256();
    }();
    *out = kBuildId;
    return true;
  };
  hooks.variant_environment = [](std::array<u8, 32>* out) {
    Blake3 h;
    h.pod(em::loop_limit());
    h.pod(em::shader_opt());
    h.pod(static_cast<u8>(em::host_uses_wave32()));
    h.pod(static_cast<u8>(em::host_nvidia()));
    *out = h.finish256();
    return true;
  };
  hooks.rules_for = [](std::span<const u8> c) { return em::rules_for(c); };
  hooks.host_uses_wave32 = [] { return em::host_uses_wave32(); };
  hooks.differs_by_diagnostics = [](std::span<const u8> c) { return em::differs_by_diagnostics(c); };
  sc::set_translator_hooks(hooks);

  const Path bench_dir = test_cache_dir("abba-bench");
  // Warm both VSH1 (`=0`) and VTR1 (`=1`) entries in `bench_dir` in parallel before timing warm lookups.
  set_trace_env("LARP_NEO_TRACE_CACHE=0");
  sc::detail::reset();
  sc::use_shader_cache(bench_dir);
  (void)sc::trace_cache_enabled();
  run_parallel(corpus.size(), kWorkers, [&](usize i) { CHECK(sc::host_shader(corpus[i]).has_value()); });

  set_trace_env("LARP_NEO_TRACE_CACHE=1");
  sc::detail::reset();
  sc::use_shader_cache(bench_dir);
  (void)sc::trace_cache_enabled();
  run_parallel(corpus.size(), kWorkers, [&](usize i) { CHECK(sc::host_shader(corpus[i]).has_value()); });

  using Clock = std::chrono::steady_clock;
  const auto run_lookup_pass = [&](bool trace_on) -> double {
    set_trace_env(trace_on ? "LARP_NEO_TRACE_CACHE=1" : "LARP_NEO_TRACE_CACHE=0");
    sc::detail::reset();
    sc::use_shader_cache(bench_dir);
    (void)sc::trace_cache_enabled();
    const auto t0 = Clock::now();
    u64 dxil_sum = 0;
    for (const auto& c : corpus) {
      const auto r = sc::host_shader(c);
      CHECK(r.has_value());
      if (r) dxil_sum += r->dxil.size();
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    CHECK(dxil_sum > 0);
    return ms;
  };

  // 1 untimed warmup pair.
  (void)run_lookup_pass(false);
  (void)run_lookup_pass(true);

  const auto summarize = [](std::vector<double> vals) -> std::array<double, 4> {
    std::ranges::sort(vals);
    const double med = vals[vals.size() / 2];
    const double iqr = vals[(vals.size() * 3) / 4] - vals[vals.size() / 4];
    return {med, iqr, vals.front(), vals.back()};
  };

  std::printf("\n=== 7x ABBA Warm Lookup Benchmark (N=%zu real containers, BVH=%zu, Mesh=%zu) ===\n", corpus.size(),
              bvh_in_sample, mesh_in_sample);
  std::vector<double> vsh1_ms, vtr1_ms;
  for (int round = 1; round <= 7; ++round) {
    const double a1 = run_lookup_pass(false);
    const double b1 = run_lookup_pass(true);
    const double b2 = run_lookup_pass(true);
    const double a2 = run_lookup_pass(false);
    const double a_avg = 0.5 * (a1 + a2);
    const double b_avg = 0.5 * (b1 + b2);
    vsh1_ms.push_back(a_avg);
    vtr1_ms.push_back(b_avg);
    std::printf(
        "  Round %d: A1(VSH1)=%.2f ms, B1(VTR1)=%.2f ms, B2(VTR1)=%.2f ms, A2(VSH1)=%.2f ms | "
        "pair avg VSH1=%.2f ms vs VTR1=%.2f ms\n",
        round, a1, b1, b2, a2, a_avg, b_avg);
    std::fflush(stdout);
  }
  const auto [vsh1_med, vsh1_iqr, vsh1_min, vsh1_max] = summarize(vsh1_ms);
  const auto [vtr1_med, vtr1_iqr, vtr1_min, vtr1_max] = summarize(vtr1_ms);
  std::printf(
      "  Summary (N=7): VSH1 median=%.2f ms (IQR=%.2f, [%.2f..%.2f], %.2f us/shader) | "
      "VTR1 verifyVT median=%.2f ms (IQR=%.2f, [%.2f..%.2f], %.2f us/shader) | ratio=%.2fx\n",
      vsh1_med, vsh1_iqr, vsh1_min, vsh1_max, (vsh1_med * 1000.0) / static_cast<double>(corpus.size()), vtr1_med,
      vtr1_iqr, vtr1_min, vtr1_max, (vtr1_med * 1000.0) / static_cast<double>(corpus.size()), vsh1_med / vtr1_med);
  std::fflush(stdout);

  // Selective rebuild 7x ABBA (16 workers): bumping a single rule in `VTR1` vs 100% monolithic rebuild in `VSH1`.
  static u8 s_mono_bump = 1;
  hooks.build = [](std::array<u8, 32>* out) {
    out->fill(s_mono_bump);
    return true;
  };
  sc::set_translator_hooks(hooks);

  const auto run_mono = [&]() -> std::pair<double, u64> {
    const Path mono_dir = test_cache_dir("abba-mono");
    set_trace_env("LARP_NEO_TRACE_CACHE=0");
    sc::detail::reset();
    sc::use_shader_cache(mono_dir);
    (void)sc::trace_cache_enabled();
    ++s_mono_bump;
    s_bench_translations.store(0);
    const auto t0 = Clock::now();
    run_parallel(corpus.size(), kWorkers, [&](usize i) { CHECK(sc::host_shader(corpus[i]).has_value()); });
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    const u64 built = s_bench_translations.load();
    fs::remove_all(mono_dir, ec);
    return {ms, built};
  };

  const auto run_abba_selective = [&](tr::RuleId rule_id, const char* rule_label, usize expected_rebuilt) {
    u16 next_ver = 2;
    const auto run_sel = [&]() -> std::pair<double, u64> {
      set_trace_env("LARP_NEO_TRACE_CACHE=1");
      sc::detail::reset();
      sc::detail::reset_trace_counts();
      sc::use_shader_cache(bench_dir);
      (void)sc::trace_cache_enabled();
      tr::set_rule_version_override_for_tests(rule_id, next_ver++);
      s_bench_translations.store(0);
      const auto t0 = Clock::now();
      run_parallel(corpus.size(), kWorkers, [&](usize i) { CHECK(sc::host_shader(corpus[i]).has_value()); });
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      return {ms, s_bench_translations.load()};
    };

    // 1 untimed warmup pair.
    (void)run_mono();
    (void)run_sel();

    std::printf("\n=== 7x ABBA Rebuild After %s Edit (N=%zu real containers, affected=%zu, 16 workers) ===\n",
                rule_label, corpus.size(), expected_rebuilt);
    std::fflush(stdout);
    std::vector<double> cold_ms, sel_ms;
    for (int round = 1; round <= 7; ++round) {
      const auto [a1, a1_n] = run_mono();
      const auto [b1, b1_n] = run_sel();
      const auto [b2, b2_n] = run_sel();
      const auto [a2, a2_n] = run_mono();
      const double a_avg = 0.5 * (a1 + a2);
      const double b_avg = 0.5 * (b1 + b2);
      cold_ms.push_back(a_avg);
      sel_ms.push_back(b_avg);
      std::printf(
          "  Round %d: A1(100%% cold)=%.2f ms (%llu built), B1(selective)=%.2f ms (%llu built), "
          "B2(selective)=%.2f ms (%llu built), A2(100%% cold)=%.2f ms (%llu built) | "
          "pair avg cold=%.2f ms vs selective=%.2f ms (%.2fx)\n",
          round, a1, static_cast<unsigned long long>(a1_n), b1, static_cast<unsigned long long>(b1_n), b2,
          static_cast<unsigned long long>(b2_n), a2, static_cast<unsigned long long>(a2_n), a_avg, b_avg,
          a_avg / b_avg);
      std::fflush(stdout);
      CHECK(a1_n == corpus.size() && a2_n == corpus.size());
      CHECK(b1_n == expected_rebuilt && b2_n == expected_rebuilt);
    }
    const auto [cold_med, cold_iqr, cold_min, cold_max] = summarize(cold_ms);
    const auto [sel_med, sel_iqr, sel_min, sel_max] = summarize(sel_ms);
    std::printf(
        "  Summary (N=7): 100%% cold median=%.2f ms (IQR=%.2f, [%.2f..%.2f]) | "
        "Selective %s median=%.2f ms (IQR=%.2f, [%.2f..%.2f], early_cutoff=%llu/%zu) | speedup=%.2fx\n",
        cold_med, cold_iqr, cold_min, cold_max, rule_label, sel_med, sel_iqr, sel_min, sel_max,
        static_cast<unsigned long long>(sc::trace_counts().early_cutoff_hits), expected_rebuilt, cold_med / sel_med);
    tr::clear_rule_version_overrides_for_tests();
    // Re-sync VTR1 entries back to version 1 before next rule benchmark.
    set_trace_env("LARP_NEO_TRACE_CACHE=1");
    sc::detail::reset();
    sc::use_shader_cache(bench_dir);
    (void)sc::trace_cache_enabled();
    run_parallel(corpus.size(), kWorkers, [&](usize i) { CHECK(sc::host_shader(corpus[i]).has_value()); });
  };

  run_abba_selective(tr::RuleId::LowerBvhRayQuery, "LowerBvhRayQuery", bvh_in_sample);
  run_abba_selective(tr::RuleId::LowerMesh, "LowerMesh", mesh_in_sample);
  fs::remove_all(bench_dir, ec);
}
