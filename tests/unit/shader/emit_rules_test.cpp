// emit/by_hash.h, emit/emit.h and the table of emit/sites.h on small cases:
// the tables' own keys, the digest of the rules that apply to a program, the
// switches' values, and a site's synthetic instructions. The modules as a
// whole are checked against the Rust by `refdiff emit by-hash`.
#include "larp/shader/emit/amd_compat.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/core/platform.h"
#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/by_hash.h"
#include "larp/shader/emit/dense.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/lower.h"
#include "larp/shader/emit/mask_sift.h"
#include "larp/shader/emit/rayquery.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/emit/sites.h"
#include "larp/shader/emit/validator.h"
#include "larp/shader/gfx10.h"

using namespace larp;
namespace bh = larp::shader::emit::by_hash;
namespace em = larp::shader::emit;
namespace si = larp::shader::emit::sites;
namespace ir = larp::shader::ir;

TEST(emit_table_bias_profile) {
  namespace res = shader::resource;
  const u32 base = em::parse_shader_opt("biasbase");
  CHECK(em::parse_shader_opt("dense") == (em::parse_shader_opt("packedbias") | em::kOptDense));
  CHECK(!(em::parse_shader_opt("packedbias") & em::kOptDense));
  CHECK(base == (em::parse_shader_opt("combined") | em::kOptDirectWords));
  CHECK(em::parse_shader_opt("packedbias") == (base | em::kOptPackedBias));
  CHECK(!(base & em::kOptPackedBias));
  for (u32 slot : {0u, 1u, 606783u, 999999u, res::kIndexMask}) {
    for (u8 shift : std::array<u8, 5>{0, 4, 8, 12, 128}) {
      const u32 packed = res::pack_bias(slot, shift);
      CHECK((packed & res::kIndexMask) == slot);
      CHECK((packed >> res::kBiasBit) == shift);
      CHECK((packed >> 31) == 0);
    }
  }
  for (u32 item : {0x8000'0000u, 0x8000'0001u, 0x87ff'f000u, 0xffff'ffffu})
    CHECK(res::pack_bias(item, 12) == item);
}

TEST(emit_sample_level_keeps_the_instruction_minimum_lod) {
  // The same vertex shader reads a texture, then exports the sample and
  // the three constants as its position. Only the final address register
  // changes. Without _cl that byte is padding, so both translations match.
  const auto lower = [](u32 opcode, u32 last, std::vector<u8>& dxil) {
    std::vector<u32> words{
        0xBE81'0380, 0xF40C'0400, 0xFA00'0000,  // SRV in s[16:23] from table s0
        0xBE83'0380, 0xF408'0601, 0xFA00'0000,  // sampler in s[24:27] from table s2
        0x7E02'0280, 0x7E04'02F4, 0x7E06'02F2,  // v1 = 0, v2 = 2, v3 = 1
    };
    const u32 image = 0xF000'0100u | (opcode << 18);
    if (opcode == 0x22 || opcode == 0x23) {
      // Cube, gradients (1,0) and (0,1), coordinates (1,1,0), then clamp.
      words.insert(words.end(), {image | 0x1Cu, 0x00C4'0403, 0x0303'0101, 0x0103u | (last << 16)});
    } else if (opcode == 0x25 || opcode == 0x26) {
      // 2D, bias 1, coordinates (0,2), then clamp.
      words.insert(words.end(), {image | 0x0Au, 0x00C4'0403, 0x0201u | (last << 16)});
    } else {
      // 2D, coordinates (0,2), then clamp.
      words.insert(words.end(), {image | 0x0Au, 0x00C4'0401, 2u | (last << 8)});
    }
    words.insert(words.end(), {0xF800'08CF, 0x0302'0104, 0xBF81'0000});  // exp pos0 v4,v1,v2,v3, end
    shader::NativeProgram n;
    n.stage = shader::HwStage::Vs;
    n.io = shader::VsIo{};
    n.vgprs = 5;
    n.layout = {{shader::RootType::Table, 0, 1, 0, 0, 0}, {shader::RootType::Table, 0, 1, 0, 2, 1}};
    n.used = {{shader::ResourceType::Srv, shader::RootType::Table, 0, 0, 0, 8, 0, 0},
              {shader::ResourceType::Sampler, shader::RootType::Table, 0, 0, 0, 4, 2, 1}};
    n.code.resize(words.size() * sizeof(u32));
    std::memcpy(n.code.data(), words.data(), n.code.size());
    const auto p = ir::build(n.code, false, n.vgprs);
    REQUIRE(p);
    const auto st = shader::structure::structure(*p);
    const auto io = shader::io::raise(*p, n);
    REQUIRE(st && io);
    const auto res = shader::resource::track(*p, n.layout, n.stage, &*st);
    REQUIRE(res);
    const em::container::SigElement pos{"SV_Position", 0, 3, 9, 4, 0, 0, 4, 15, false};
    const auto out = em::lower::lower({n, *p, *st, *io, *res, {}, {pos}, {}});
    REQUIRE(out && !out->dxil.empty());
    dxil = out->dxil;
  };
  // image_sample, image_sample_b and image_sample_d, each with and without _cl.
  for (const u32 plain : {0x20u, 0x25u, 0x22u}) {
    std::vector<u8> a, b, low, high;
    lower(plain, 1, a);
    lower(plain, 2, b);
    CHECK(a == b);
    lower(plain + 1, 1, low);
    lower(plain + 1, 2, high);
    CHECK(low != high);
  }
}

TEST(emit_table_cbv_fixed_and_computed) {
  // Load a descriptor from table slot 3, entry 1, then load s8 at
  // byte 20 and s9 at the offset in s8. Keep the result live in LDS.
  const u32 words[] = {0xBE81'0380, 0xF408'0400, 0xFA00'0020,
                       0xF420'0208, 0xFA00'0014, 0xF420'0248, 0x1000'0000,
                       0x7E02'0209, 0xD834'0000, 0x0000'0100, 0xBF81'0000};
  shader::NativeProgram n;
  n.stage = shader::HwStage::Cs;
  n.io = shader::ComputeIo{0x8002, {32, 1, 1}};
  n.vgprs = 2;
  n.layout.push_back({shader::RootType::Table, 0, 1, 0, 0, 3});
  n.used.push_back({shader::ResourceType::Cbv, shader::RootType::Table, 8, 0, 0, 4, 0, 3});
  n.code.resize(sizeof(words));
  std::memcpy(n.code.data(), words, sizeof(words));
  const auto p = ir::build(n.code, false, 32);
  REQUIRE(p.has_value());
  const auto st = shader::structure::structure(*p);
  const auto io = shader::io::raise(*p, n);
  REQUIRE(st && io);
  auto res = shader::resource::track(*p, n.layout, n.stage, &*st);
  REQUIRE(res.has_value());
  const auto run = [&] { return em::emit(shader::Container{}, n, *p, *st, *io, *res); };
  const auto raw = em::with_table_cbv_limit(0, run);
  const auto cbv = em::with_table_cbv_limit(shader::resource::kTableCbvLimit, run);
  REQUIRE(raw && cbv);
  CHECK(raw->table_cbvs.empty() && std::ranges::find(raw->root_srvs, 252) != raw->root_srvs.end());
  CHECK(raw->constant_reads == cbv->constant_reads);
  CHECK(cbv->dxil != raw->dxil && cbv->root_srvs.empty());
  REQUIRE(cbv->table_cbvs.size() == 1);
  CHECK((cbv->table_cbvs[0] == shader::resource::TableCbv{3, 8, 24, 1}));
  CHECK(std::ranges::any_of(cbv->user_data, [](const auto& u) {
    return static_cast<u32>(u.root) == shader::resource::kUserTableBias && u.slot == 3 && u.dword == 8;
  }));
#ifdef _WIN32
  if (auto validator = em::Validator::load(em::Validator::default_path())) {
    auto bytes = cbv->dxil;
    auto result = validator->validate(bytes);
    if (!result) std::printf("table CBV validation failed %s\n", result.error().c_str());
    REQUIRE(result.has_value());
  }
#endif
  const auto container = shader::Container::parse(cbv->dxil);
  REQUIRE(container.has_value());
  const auto* psv = container->part(shader::fourcc::kPsv0);
  REQUIRE(psv && psv->data.size() >= 108);
  // Two PSV bindings: b0 (user data) then b0 in space 3, CBV shape 13.
  const u32 binding[] = {2, 3, 0, 0, 13, 0};
  CHECK(psv->data[52] == 2 && std::memcmp(psv->data.data() + 84, binding, sizeof(binding)) == 0);
  CHECK(em::with_table_cbv_limit(0, run) == raw);
  const auto direct = [&] {
    return em::lower::lower({n, *p, *st, *io, *res, {}, {}, {}, 0, {.direct_words = true}});
  };
  const auto promoted = direct();
  REQUIRE(promoted.has_value());
  CHECK(promoted->root_srvs.empty());
  CHECK(std::ranges::count_if(promoted->user_data, [](const auto& u) {
          return static_cast<u32>(u.root) == shader::resource::kUserTableWord && u.slot == 3 &&
                 u.dword == (8u | ((em::shader_opt() & em::kOptPackedBias) ? shader::resource::kRequestBias : 0u));
        }) == 1);
#ifdef _WIN32
  if (auto validator = em::Validator::load(em::Validator::default_path())) {
    auto bytes = promoted->dxil;
    REQUIRE(validator->validate(bytes).has_value());
  }
#endif
  const em::lower::Parts parts{n, *p, *st, *io, *res, {}, {}, {}, 0, {.fixed_cbv = true}};
  const auto mixed = em::with_table_cbv_limit(4, [&] { return em::lower::lower(parts); });
  REQUIRE(mixed && mixed->table_cbvs.size() == 1);
  CHECK((mixed->table_cbvs[0] == shader::resource::TableCbv{3, 8, 24, 0}));
  CHECK(std::ranges::find(mixed->root_srvs, 252) != mixed->root_srvs.end());
#ifdef _WIN32
  if (auto validator = em::Validator::load(em::Validator::default_path())) {
    auto bytes = mixed->dxil;
    REQUIRE(validator->validate(bytes).has_value());
  }
#endif
  res->waterfall.loads.emplace_back(0, 1);
  const auto dynamic = direct();
  REQUIRE(dynamic.has_value());
  CHECK(std::ranges::find(dynamic->root_srvs, 252) != dynamic->root_srvs.end());
  const auto per_lane = em::with_table_cbv_limit(4, run);
  REQUIRE(per_lane.has_value());
  CHECK(per_lane->table_cbvs.empty() && std::ranges::find(per_lane->root_srvs, 252) != per_lane->root_srvs.end());

  // Raw SRVs need both the slot and its byte bias. The waterfall case
  // must retain both lookups even when fixed slots carry their bias.
  n.used.front().kind = shader::ResourceType::Srv;
  const auto reads = [](const auto& h, u8 slot) {
    return std::ranges::find(h.root_srvs, slot) != h.root_srvs.end();
  };
  const auto lanes = direct();
  REQUIRE(lanes && reads(*lanes, 252) && reads(*lanes, 253));
  CHECK(std::ranges::none_of(lanes->user_data, [](const auto& u) {
    return static_cast<u32>(u.root) == shader::resource::kUserTableWord;
  }));
  const auto plain = em::lower::lower({n, *p, *st, *io, *res, {}, {}, {}, 0, {.direct_words = false}});
  REQUIRE(plain.has_value());
  CHECK(lanes->user_data == plain->user_data);
  CHECK(lanes->dxil == plain->dxil);
  res->waterfall.loads.pop_back();
  const auto fixed = direct();
  REQUIRE(fixed.has_value());
  CHECK(!reads(*fixed, 252));
  // An unused trailing range must not inflate the dense host indices.
  n.layout.push_back({shader::RootType::Constants, 0, 1, 0, 13, 4});
  const auto sparse = direct();
  REQUIRE(sparse && !sparse->user_data.empty());
  if (em::shader_opt() & em::kOptDense) {
    CHECK(fixed->user_data == sparse->user_data);
    CHECK(fixed->dxil == sparse->dxil);
    for (usize i = 0; i < sparse->user_data.size(); ++i) CHECK(sparse->user_data[i].index == i);
  } else {
    CHECK(sparse->user_data.back().index >= 14);
  }
  CHECK(reads(*fixed, 253) == ((em::shader_opt() & em::kOptPackedBias) == 0));
#ifdef _WIN32
  if (auto validator = em::Validator::load(em::Validator::default_path())) {
    auto bytes = fixed->dxil;
    REQUIRE(validator->validate(bytes).has_value());
  }
#endif
}

TEST(emit_committed_guard_follows_the_adapter_unless_overridden) {
  using Vendor = em::HostVendor;
  for (const Vendor vendor : {Vendor::Other, Vendor::Nvidia, Vendor::Amd, Vendor::Intel}) {
    for (bool wine : {false, true}) {
      const bool native = vendor == Vendor::Intel && !wine;
      CHECK(em::committed_guard_for(vendor, wine, "") == native);
      CHECK(em::committed_guard_for(vendor, wine, "true") == native);
      CHECK(em::committed_guard_for(vendor, wine, " 1\t"));
      CHECK(!em::committed_guard_for(vendor, wine, "\n0 "));
    }
  }
  struct Restore {
    Vendor saved = em::host_vendor();
    ~Restore() { em::set_host_vendor(saved); }
  } restore;
  const char* value = std::getenv("LARP_COMMITTED_GUARD");  // NOLINT(concurrency-mt-unsafe)
  const std::string setting = value ? value : "";
#ifdef _WIN32
  const bool wine = thread::under_wine();
#else
  constexpr bool wine = true;
#endif
  for (const Vendor vendor : {Vendor::Other, Vendor::Intel, Vendor::Amd, Vendor::Nvidia, Vendor::Intel}) {
    em::set_host_vendor(vendor);
    const bool expected = em::committed_guard_for(vendor, wine, setting);
    CHECK(em::committed_guard() == expected);
    CHECK(em::intel_forms() == (expected ? em::kIntelCommittedGuard : 0));
  }
}

TEST(emit_intel_forms_leave_disabled_cache_keys_intact) {
  Blake3 plain, off, on, tagged;
  em::hash_intel_forms(off, 0);
  em::hash_intel_forms(on, em::kIntelCommittedGuard);
  tagged.update("INTEL_FORMS=\x01\x00", 14);
  for (auto* key : {&plain, &off, &on, &tagged}) key->pod(u32{0x1234});
  CHECK(off.finish256() == plain.finish256());
  CHECK(on.finish256() == tagged.finish256());
  CHECK(on.finish256() != off.finish256());
}

TEST(emit_sdk_layout_defaults_follow_the_selected_adapter) {
  using Vendor = em::HostVendor;
  for (const Vendor vendor : {Vendor::Other, Vendor::Nvidia, Vendor::Amd, Vendor::Intel}) {
    CHECK(em::sdk_layout_for(vendor, {}) == (vendor == Vendor::Amd || vendor == Vendor::Intel));
    CHECK(em::sdk_layout_for(vendor, "sdk"));
    CHECK(!em::sdk_layout_for(vendor, "original"));
    CHECK(!em::sdk_layout_for(vendor, "unknown"));
  }
}

TEST(emit_wave64_metadata_follows_positive_capability_only) {
  using Vendor = em::HostVendor;
  for (const Vendor vendor : {Vendor::Other, Vendor::Nvidia, Vendor::Amd, Vendor::Intel}) {
    for (const u32 lanes : {0u, 16u, 32u, 64u, 128u}) {
      const bool mixed = vendor == Vendor::Nvidia && lanes == 64;
      CHECK(em::nvidia_wave64(vendor, lanes) == mixed);
      CHECK(em::sdk_layout_for(vendor, {}, lanes) == (mixed || vendor == Vendor::Amd || vendor == Vendor::Intel));
      CHECK(em::sdk_layout_for(vendor, "sdk", lanes));
      CHECK(!em::sdk_layout_for(vendor, "original", lanes));
      Blake3 plain, effective;
      em::hash_wave_profile(effective, vendor, lanes);
      CHECK((plain.finish256() != effective.finish256()) == mixed);
    }
  }
  const auto saved = em::host_max_wave();
  em::set_host_max_wave(32);
  CHECK(em::with_lane_pairs([] { return em::host_max_wave() == 32 && !em::host_uses_wave32(); }));
  em::set_host_max_wave(saved);
}

TEST(emit_adapter_vendor_and_fog_scope) {
  using Vendor = em::HostVendor;
  struct Restore {
    Vendor vendor = em::host_vendor();
    ~Restore() { em::set_host_vendor(vendor); }
  } restore;
  CHECK(em::vendor_for_pci(0) == Vendor::Other);
  CHECK(em::vendor_for_pci(0x8086) == Vendor::Intel);
  CHECK(em::vendor_for_pci(0xffff) == Vendor::Other);
  CHECK(em::vendor_for_pci(0x10de) == Vendor::Nvidia);
  CHECK(em::vendor_for_pci(0x1002) == Vendor::Amd);
  static_assert(static_cast<u8>(Vendor::Nvidia) == 1 && static_cast<u8>(Vendor::Other) == 0);
  static_assert(static_cast<u8>(Vendor::Amd) == 2 && static_cast<u8>(Vendor::Intel) == 3);
  for (const Vendor vendor : {Vendor::Other, Vendor::Nvidia, Vendor::Amd, Vendor::Intel}) {
    em::set_host_vendor(vendor);
    CHECK(em::host_nvidia() == (vendor == Vendor::Nvidia));
    CHECK(em::host_amd() == (vendor == Vendor::Amd));
    for (const bool wave32 : {true, false}) {
      usize guarded = 0;
      for (const auto& code : bh::codes()) {
        const bool fog = code.len == 2240 && code.fnv == 0x344d'95a2'00f6'26b7;
        CHECK(code.amd_only == fog);
        if (fog) ++guarded;
        CHECK(code.enabled_on(wave32, em::host_amd()) ==
              (fog ? vendor == Vendor::Amd : (code.every_host || wave32)));
      }
      CHECK(guarded == 4);
    }
  }
}

TEST(emit_by_hash_tables) {
  REQUIRE(!bh::codes().empty() && !bh::table().empty() && !bh::whole().empty());
  // Every rule replaces whole words inside its program's code, with no more words than the stretch holds.
  for (const bh::Code& c : bh::codes()) {
    CHECK(c.from % 4 == 0 && c.to % 4 == 0 && c.from < c.to && c.to <= c.len);
    CHECK(c.words.size() * 4 <= c.to - c.from);
  }
  for (const bh::Row& r : bh::table()) {
    CHECK(bh::rules_of(r.key) == r.rules);
    CHECK(r.rules != bh::Rules{});
  }
  for (const bh::Whole& w : bh::whole()) CHECK(bh::rule_of(w.hash) == w.rule);
  for (const bh::OwnBarriers& o : bh::own_barriers()) CHECK(bh::lowering_of(o.hash).own_barriers == o.dwords);
  CHECK(bh::rules_of(std::nullopt) == bh::Rules{} && bh::rules_of(1) == bh::Rules{});
  CHECK(!bh::rule_of(1) && bh::lowering_of(1) == bh::Lowering{} && !bh::idle_lds_reads_of(1) && !bh::stripped_gone_of(1));
  // FNV-1a.
  CHECK(bh::code_key({}) == 0xcbf2'9ce4'8422'2325ull);
  const u8 a[1] = {'a'};
  CHECK(bh::code_key(a) == 0xaf63'dc4c'8601'ec8cull);
}

TEST(emit_by_hash_entered) {
  CHECK(bh::current() == bh::Rules{} && bh::current_hash() == 0 && bh::current_lowering() == bh::Lowering{});
  {
    const bh::Row& row = bh::table().front();
    const bh::Entered a(row.rules);
    const bh::EnteredHash b(42);
    CHECK(bh::current() == row.rules && bh::current_hash() == 42);
    {
      const bh::Entered c(bh::Rules{});
      const bh::EnteredHash d(7);
      CHECK(bh::current() == bh::Rules{} && bh::current_hash() == 7);
    }
    CHECK(bh::current() == row.rules && bh::current_hash() == 42);
  }
  CHECK(bh::current() == bh::Rules{} && bh::current_hash() == 0);
}

namespace {
std::vector<u8> words_of(std::initializer_list<u32> words) {
  std::vector<u8> b;
  for (const u32 w : words)
    for (usize k = 0; k < 4; ++k) b.push_back(static_cast<u8>(w >> (8 * k)));
  return b;
}
// by_hash.rs tests' cs_program: a compute program that is s_endpgm alone.
shader::NativeProgram cs_program(bool wave64, std::array<u32, 3> threads) {
  shader::NativeProgram p;
  p.stage = shader::HwStage::Cs;
  p.wave64 = wave64;
  p.io = shader::ComputeIo{0, threads};
  p.code = words_of({0xBF81'0000});
  return p;
}
// by_hash.rs ALIKE[0].
u64 first_alike() {
  for (const bh::NamedList& l : bh::lists())
    if (l.name == "alike" && !l.hashes.empty()) return l.hashes.front();
  return 0;
}
bool has(const std::vector<u64>& tags, u64 t) { return std::ranges::find(tags, t) != tags.end(); }
std::array<u8, 32> digest(u64 h, const shader::NativeProgram* p, bool wave32, std::vector<u64>* tags = nullptr) {
  return bh::detail::rules_digest(p, std::nullopt, h, wave32, bh::scoped_digests(), tags);
}
}  // namespace

TEST(emit_first_lane_requires_an_explicit_amd_setting) {
  using Vendor = em::HostVendor;
  for (const Vendor vendor : {Vendor::Other, Vendor::Intel, Vendor::Nvidia, Vendor::Amd}) {
    for (const char* setting : {"", "0", "default", "on", "01", "1x"})
      CHECK(!em::heap_first_lane_for(vendor, setting));
    for (const char* setting : {"1", " 1 "})
      CHECK(em::heap_first_lane_for(vendor, setting) == (vendor == Vendor::Amd));
  }
}

TEST(emit_first_lane_changes_only_pixel_cache_rules) {
  using Stage = shader::HwStage;
  const auto key = [](Stage stage, bool first_lane, bool discard) {
    shader::NativeProgram p;
    p.stage = stage;
    p.code = words_of({0xbf81'0000});
    if (stage == Stage::Ps) p.io = shader::PsIo{};
    em::TranslationOptions options;
    options.heap_first_lane = first_lane;
    em::NoLiveQuads quads;
    quads.all = discard;
    std::vector<u64> tags;
    const auto result = bh::detail::rules_digest(&p, std::nullopt, 1, false, bh::scoped_digests(), &tags,
                                                 &options, &quads);
    CHECK(has(tags, 29) == (stage == Stage::Ps && first_lane));
    CHECK(has(tags, 27) == (stage == Stage::Ps && discard));
    return result;
  };
  for (const Stage stage : {Stage::Ls, Stage::Hs, Stage::Es, Stage::Gs, Stage::Vs, Stage::Ps, Stage::Ms, Stage::Cs})
    for (const bool discard : {false, true})
      CHECK((key(stage, false, discard) != key(stage, true, discard)) == (stage == Stage::Ps));
  CHECK(key(Stage::Ps, true, false) != key(Stage::Ps, false, true));
}

TEST(emit_first_lane_preserves_divergent_indices_and_precedes_the_clamp) {
  namespace bc = em::bitcode;
  struct Input {
    bool enabled = true;
    bool pixel = true;
    bool nonuniform = false;
    bool constant = false;
  };
  for (const bool sampler : {false, true}) {
    const auto probe = [sampler](Input in, bool expect_wave) {
      // Make a dynamic index from a table load, as in Lower::heap_index.
      em::shader::Shader s(in.pixel);
      s.heap_first_lane = in.enabled;
      const auto row = s.table_slot(s.entry, s.m.i32_const(32));
      const auto slot = s.m.cast(s.entry, bc::Cast::Bitcast, s.m.extract(s.entry, row, 0), s.t.i32);
      REQUIRE(slot.kind == bc::V::Inst);
      const auto index = in.constant ? s.m.i32_const(7) : slot;
      const auto handle = s.heap_handle(s.entry, index, sampler, in.nonuniform, {sampler ? 14u : 11u, 0});
      REQUIRE(handle.kind == bc::V::Inst);
      u32 next = slot.index + 1;
      if (expect_wave) CHECK(s.m.dx_code(next++) == 118);
      if (sampler || em::shader::view_heap_limit() != 0) CHECK(s.m.dx_code(next++) == 40);
      CHECK(s.m.dx_code(next++) == 218);
      CHECK(handle.index == next && s.m.dx_code(next) == 216);
      CHECK(((s.flags & em::shader::flags::kWaveOps) != 0) == expect_wave);
      s.m.terminate(s.entry, bc::Term::ret());
      CHECK(s.m.usage().wave_ops == expect_wave);
      CHECK(!s.m.failed() && s.m.write().has_value());
    };
    probe({}, true);
    probe({.enabled = false}, false);
    probe({.pixel = false}, false);
    probe({.nonuniform = true}, false);
    probe({.constant = true}, false);
    em::with_lane_pairs([&] { probe({}, false); });
    probe({}, true);
  }
}

TEST(emit_native_intel_early_discard_tracks_the_adapter_and_explicit_overrides) {
  using Host = em::HostVendor;
  const auto off = em::parse_no_live_quads("0");
  const auto named = em::parse_no_live_quads("b4f899363a543ccb");
  const auto all = em::parse_no_live_quads("all");
  constexpr u64 pixel = 0xb4f899363a543ccbull;
  for (const auto vendor : {Host::Other, Host::Intel, Host::Amd, Host::Nvidia, Host::Intel}) {
    for (const bool wine : {true, false}) {
      CHECK(em::no_live_quads_for(vendor, wine, nullptr).all == (vendor == Host::Intel && !wine));
      CHECK(!em::no_live_quads_for(vendor, wine, &off).takes(pixel));
      CHECK(em::no_live_quads_for(vendor, wine, &all).all);
      CHECK(em::no_live_quads_for(vendor, wine, &named).takes(pixel));
      CHECK(!em::no_live_quads_for(vendor, wine, &named).takes(pixel + 1));
    }
  }
}

TEST(emit_early_discard_selects_only_requested_pixel_keys) {
  constexpr u64 named = 0xabcd;
  const auto selected = em::parse_no_live_quads(" 0X000000000000ABcD, ,0000000000000001,000000000000abcd ");
  CHECK((selected.named == std::vector<u64>{1, named}));
  CHECK(!selected.all && selected.takes(named) && !selected.takes(named + 1));
  for (const char* setting : {"", "0", "Off", "none", "0000abcd", "000000000000abcd,error", "000000000000abcd0"})
    CHECK(!em::parse_no_live_quads(setting).takes(named));
  for (const char* setting : {"1", "All", "yes", "TRUE", "on", "0000000000000001,all"})
    CHECK(em::parse_no_live_quads(setting).all);

  const auto key = [](shader::HwStage stage, u64 hash, const em::NoLiveQuads& quads) {
    auto program = cs_program(false, {32, 1, 1});
    program.stage = stage;
    if (stage == shader::HwStage::Ps) program.io = shader::PsIo{};
    std::vector<u64> tags;
    const auto result = bh::detail::rules_digest(&program, std::nullopt, hash, false, bh::scoped_digests(), &tags,
                                                 nullptr, &quads);
    CHECK(has(tags, 27) == (stage == shader::HwStage::Ps && quads.takes(hash)));
    return result;
  };
  const auto all = em::parse_no_live_quads("all");
  const auto ps = shader::HwStage::Ps;
  CHECK(key(ps, named, selected) == key(ps, named, all));
  CHECK(key(ps, named, selected) != key(ps, named, {}));
  CHECK(key(ps, named + 1, selected) == key(ps, named + 1, {}));
  CHECK(key(shader::HwStage::Cs, named, all) == key(shader::HwStage::Cs, named, {}));
}

TEST(emit_early_discard_does_not_change_later_quad_branches) {
  namespace st = shader::structure;
  // Compare v1 and v2, take their complement in EXEC into s0, branch on
  // the remaining lanes, then widen that mask with s_wqm_b64.
  const auto p = ir::build(words_of({0x7c08'0501, 0x8a80'6a7e, 0xbf84'0001, 0xbe82'0a00, 0xbf81'0000}), true, 32);
  REQUIRE(p && !st::live_quad_sources(*p).empty());
  const auto early = st::without_live_quads([&] { return st::structure(*p); });
  const auto live = st::structure(*p);
  REQUIRE(early && live && !early->exits.empty() && !live->exits.empty());
  const auto uses_quad = [](const st::Structured& result) {
    return std::ranges::any_of(result.bools.support(result.exits[0].when),
                               [](const st::Atom& atom) { return atom.kind == st::Atom::QuadLive; });
  };
  CHECK(!uses_quad(*early));
  CHECK(uses_quad(*live));
}

TEST(emit_sdk_layout_rekeys_after_adapter_selection) {
  using Vendor = em::HostVendor;
  struct Restore {
    Vendor vendor = em::host_vendor();
    ~Restore() { em::set_host_vendor(vendor); }
  } restore;

  // An offline tool can ask for options before selecting a vendor. A cached
  // environment override must still allow the implicit default to follow it.
  const char* value = std::getenv("LARP_DXIL_LAYOUT");  // NOLINT(concurrency-mt-unsafe)
  const std::string setting = value ? value : "";
  const auto program = cs_program(false, {32, 1, 1});
  for (const Vendor vendor : {Vendor::Other, Vendor::Amd, Vendor::Nvidia, Vendor::Intel, Vendor::Amd, Vendor::Other}) {
    em::set_host_vendor(vendor);
    const bool sdk = em::sdk_layout_for(vendor, setting, em::host_max_wave());
    auto options = em::translation_options();
    CHECK(options.sdk_layout == sdk);
    std::vector<u64> tags;
    const auto key = digest(1, &program, false, &tags);
    CHECK(has(tags, 24) == sdk);
    options.sdk_layout = !sdk;
    const auto other = bh::detail::rules_digest(&program, std::nullopt, 1, false, bh::scoped_digests(), nullptr,
                                                &options);
    CHECK(key != other);
  }
}

TEST(emit_rules_amd_integer_call_isolation) {
  namespace bc = larp::shader::emit::bitcode;
  using Vendor = em::HostVendor;
  struct Restore {
    Vendor vendor = em::host_vendor();
    u32 max_wave = em::host_max_wave();
    ~Restore() {
      em::set_host_vendor(vendor);
      em::set_host_max_wave(max_wave);
    }
  } restore;

  // Both copies of the clamp feed the output. Use the same merge walk
  // with and without reuse, so each module has the same helper constants.
  const auto build = [](u64 hash, bool twice, bool reuse) {
    const bh::EnteredHash entered(hash);
    bc::Module m;
    const auto w = m.int_ty(32), empty = m.void_ty();
    m.function("main", m.func_ty(empty, {}), std::nullopt, true);
    const auto input = m.function("input", m.func_ty(w, {}), bc::Attr::ReadNone, false);
    const auto clamp = m.function("dx.op.binary.i32", m.func_ty(w, {w, w, w}), bc::Attr::ReadNone, false);
    const auto sink = m.function("output", m.func_ty(empty, {w, w}), bc::Attr::NoUnwind, false);
    m.new_block();
    const auto x = m.call(0, input, {});
    const auto umin = [&] { return m.call(0, clamp, {m.i32_const(40), x, m.i32_const(4095)}); };
    const auto first = umin();
    const auto second = twice ? umin() : first;
    m.call(0, sink, {first, second});
    m.terminate(0, bc::Term::ret());
    m.optimise(bc::opt::kLoads | (reuse ? bc::opt::kReuse : 0u));
    return m.write();
  };
  const auto program = cs_program(false, {32, 1, 1});
  constexpr u64 affected = 0xc1ee'e35d'bc50'a9efull;
  const auto merged = build(affected, false, false);
  const auto separate = build(affected, true, false);
  REQUIRE(merged && separate && merged != separate);
  struct Adapter {
    Vendor vendor;
    u32 max_wave;
  };
  constexpr Adapter cases[] = {
      {Vendor::Other, 64}, {Vendor::Amd, 0},     {Vendor::Nvidia, 32}, {Vendor::Nvidia, 64},
      {Vendor::Nvidia, 0}, {Vendor::Intel, 64}, {Vendor::Nvidia, 128}, {Vendor::Amd, 64},
  };
  for (const auto [vendor, lanes] : cases) {
    em::set_host_vendor(vendor);
    em::set_host_max_wave(lanes);
#ifdef LARP_CPP_AMD
    constexpr bool keep = true;
#else
    const bool keep = vendor == Vendor::Amd || (vendor == Vendor::Nvidia && lanes == 64);
#endif
    std::vector<u64> tags;
    const auto key = digest(affected, &program, true, &tags);
    const auto other = digest(affected ^ 1, &program, true);
    CHECK(bh::keep_integer_calls(affected) == keep);
    CHECK(!bh::keep_integer_calls(affected ^ 1));
    CHECK(has(tags, 26) == keep && (key != other) == keep);
    CHECK(build(affected, true, true) == (keep ? separate : merged));
    CHECK(build(affected ^ 1, true, true) == merged);
  }
}

TEST(emit_join_retries_revisit_dependent_failure_reasons) {
  using namespace em::lower;
  const ir::Value a{1}, b{2}, via{3}, other{4};
  const std::vector<std::pair<ir::Value, Why>> failures{{a, kMaskElsewhere}, {b, kOnlyData}};
  ir::Program p;
  // Readers uses only the SSA edges of these blocks.
  p.blocks.resize(3);
  p.blocks[0].phis.push_back({ir::Reg::s(0), a, {{10}, {11}}});
  p.blocks[2].phis.push_back({ir::Reg::s(0), b, {other, {12}}});
  auto retry = [&] {
    auto batch = failures;
    em::lower::detail::limit_join_retries(p, batch);
    return batch;
  };
  CHECK(retry() == failures);
  // B sees a number from A, then a descriptor. Retrying A first makes
  // its mask error precede the descriptor on B's first incoming edge.
  auto& input = p.blocks[2].phis[0].args[0];
  input = a;
  const std::vector<std::pair<ir::Value, Why>> first{failures.front()};
  CHECK(retry() == first);
  // A may reach B through a register write and an intervening join.
  input = via;
  ir::Inst copy{};
  copy.reads.emplace_back(ir::Reg::s(0), a);
  copy.writes.emplace_back(ir::Reg::s(1), other);
  p.blocks[0].insts.push_back(copy);
  p.blocks[1].phis.push_back({ir::Reg::s(1), via, {other, {13}}});
  CHECK(retry() == first);
  // A loop back to the rejected join is also conservative.
  input = b;
  CHECK(retry() == first);
  // Removing the link to A makes these independent again.
  input = via;
  p.blocks[0].insts[0].reads.clear();
  CHECK(retry() == failures);
}

TEST(emit_join_retries_preserve_the_first_failure) {
  std::vector<usize> needs{3, 5};
  em::lower::detail::RetryWindow window{4, needs.size()};
  CHECK(window.stable(needs, 4));
  CHECK(!window.stable(needs, 5));  // A new read can make a dead edge live.
  needs.push_back(7);
  needs.push_back(9);
  CHECK(!window.stable(needs, 4));
  CHECK(needs == std::vector<usize>({3, 5}));
  window.stopped = true;
  CHECK(!window.stable(needs, 4));
  needs.push_back(11);
  CHECK(!window.stable(needs, 5));
  CHECK(needs == std::vector<usize>({3, 5}));
}

TEST(emit_rules_for) {
  // Not a container, and a program no table names: no rules.
  const u8 junk[4] = {1, 2, 3, 4};
  CHECK(em::by_hash::rules_for(junk) == bh::kNoRules);
  const shader::NativeProgram plain = cs_program(false, {64, 1, 1});
  CHECK(bh::detail::rules_for_keyed(&plain, std::nullopt, 1) == bh::kNoRules);
  // (no program: the code's subsystems are taken to apply, Neo patch upstream/0108)
  CHECK(bh::detail::rules_for_keyed(nullptr, std::nullopt, 1) != bh::kNoRules);
  // Each table's entry gives a digest of its own.
  std::vector<std::array<u8, 32>> seen;
  const auto fresh = [&](const std::array<u8, 32>& d) {
    const bool is = d != bh::kNoRules && std::ranges::find(seen, d) == seen.end();
    seen.push_back(d);
    return is;
  };
  for (const bh::Row& r : bh::table()) CHECK(fresh(bh::detail::rules_for_keyed(nullptr, r.key, 1)));
  // (the digest is of the rule, not of the hash: programs with one rule share it)
  for (const bh::Whole& w : bh::whole()) CHECK(bh::detail::rules_for_keyed(nullptr, std::nullopt, w.hash) != bh::kNoRules);
  for (usize k = 0; k < si::programs(); ++k)
    CHECK(fresh(bh::detail::rules_for_keyed(nullptr, std::nullopt, *si::program_hash(k))));
}

TEST(emit_switch_values) {
  CHECK(em::parse_shader_opt(std::nullopt) == em::kOptAll);
  CHECK(em::parse_shader_opt("0") == 0 && em::parse_shader_opt(" 0x5 ") == 5 && em::parse_shader_opt("0x7f") == 0x7f);
  CHECK(em::parse_shader_opt("direct") == (em::kOptAll | em::kOptFuse | em::kOptSift | em::kOptDirectWords));
  CHECK(em::parse_shader_opt("ping") == (em::kOptAll | em::kOptFuse | em::kOptSift | em::kOptPing));
  CHECK(em::parse_shader_opt("sift") == (em::kOptAll | em::kOptFuse | em::kOptSift));
  CHECK(em::parse_shader_opt("address") == (em::parse_shader_opt("sift") | em::kOptAddress));
  CHECK(em::parse_shader_opt("combined") == (em::parse_shader_opt("address") | em::kOptPing | em::kOptZeroPair));
  CHECK(em::parse_shader_opt("looptables") == (em::parse_shader_opt("combined") | em::kOptLoopTables));
  CHECK(em::parse_shader_opt("dynamic") == (em::parse_shader_opt("combined") | em::kOptDynamicSmem));
  CHECK(em::parse_shader_opt("waves") == (em::parse_shader_opt("combined") | em::kOptWaves));
  CHECK(em::parse_shader_opt("defer") == (em::parse_shader_opt("dynamic") | em::kOptDefer));
  CHECK(em::parse_shader_opt("8192") == 0);
  CHECK(em::parse_shader_opt("zeropair") == (em::kOptAll | em::kOptFuse | em::kOptSift | em::kOptZeroPair));
  CHECK(em::parse_shader_opt("guards") == (em::kOptAll | em::kOptFuse | em::kOptGuards));
  CHECK(em::parse_shader_opt("fuse") == (em::kOptAll | em::kOptFuse));
  CHECK(em::parse_shader_opt("zz") == em::kOptAll);
  CHECK(em::parse_loop_limit(std::nullopt) == em::kDefaultLoopLimit);
  CHECK(em::parse_loop_limit("4096") == 4096 && em::parse_loop_limit("x") == em::kDefaultLoopLimit);
  em::set_host_max_wave(64);
  CHECK(!em::host_uses_wave32());
  em::set_host_max_wave(32);
  CHECK(em::host_uses_wave32());
  CHECK(!em::with_lane_pairs([] { return em::host_uses_wave32(); }));
  CHECK(em::host_uses_wave32());
  em::set_host_max_wave(0);
  // The library's sources, in path order, without the tables of the rules by hash.
  const auto sources = larp::shader::sources();
  REQUIRE(sources.size() > 20);
  for (usize i = 0; i < sources.size(); ++i) {
    CHECK(!sources[i].text.empty());
    CHECK(i == 0 || sources[i - 1].path < sources[i].path);
    CHECK(sources[i].path.find("_table") == std::string_view::npos);
  }
}

TEST(emit_sites_table) {
  REQUIRE(si::programs() == si::table().size() && si::sites_listed() > 0);
  usize n = 0;
  for (usize k = 0; k < si::programs(); ++k) {
    const si::Entry& e = si::table()[k];
    CHECK(si::listed(e.hash) && si::program(e.hash) == k && si::program_hash(k) == e.hash);
    for (const si::Site& s : e.sites) {
      REQUIRE(si::site(static_cast<u32>(n)) != nullptr);
      CHECK(si::site(static_cast<u32>(n))->entry == s.entry);
      CHECK(si::has_body(n) == s.body.has_value());
      ++n;
    }
  }
  CHECK(n == si::sites_listed() && si::site(static_cast<u32>(n)) == nullptr && !si::listed(1));
  // A synthetic instruction is told from its words, and reads its site's ray.
  const si::Synthetic s{si::Kind::Query, 0, 64, 70};
  const ir::Inst inst = s.inst(0x40, false);
  const auto back = si::Synthetic::of(inst.machine);
  REQUIRE(back.has_value());
  CHECK(back->kind == si::Kind::Query && back->site == 0 && back->spare == 64 && back->fields == 70);
  const auto [reads, writes] = s.effects(1);
  for (const u8 r : si::table()[0].sites[0].ray) CHECK(std::ranges::find(reads, ir::Reg::v(r)) != reads.end());
  CHECK(!writes.empty());
}

// by_hash.rs tag13_gate_respects_wave64_cs_threads_and_host, tag13_includes_local_waves, tag12_iff_alike,
// tag11_iff_sites (Neo patches upstream/0107, 0108).
TEST(emit_rules_for_scoped_tags) {
  constexpr u64 kUnlisted = 0xDEAD'BEEF'CAFE'0001ull;
  REQUIRE(!bh::rule_of(kUnlisted));
  std::vector<u64> tags;
  for (const std::array<u32, 3> threads : {std::array<u32, 3>{64, 1, 1}, {8, 8, 1}, {128, 1, 1}}) {
    const auto p = cs_program(true, threads);
    tags.clear();
    CHECK(digest(kUnlisted, &p, true, &tags) != bh::kNoRules && has(tags, 13));
    tags.clear();
    CHECK(digest(kUnlisted, &p, false, &tags) == bh::kNoRules && !has(tags, 13));
  }
  const auto small = cs_program(true, {32, 1, 1});
  tags.clear();
  CHECK(digest(kUnlisted, &small, true, &tags) == bh::kNoRules && !has(tags, 13));
  const auto w32 = cs_program(false, {64, 1, 1});
  tags.clear();
  (void)digest(kUnlisted, &w32, true, &tags);
  CHECK(!has(tags, 13));
  for (const shader::HwStage stage : {shader::HwStage::Ps, shader::HwStage::Vs}) {
    auto gfx = cs_program(true, {64, 1, 1});
    gfx.stage = stage;
    gfx.io = std::monostate{};
    tags.clear();
    (void)digest(kUnlisted, &gfx, true, &tags);
    CHECK(!has(tags, 13));
  }
  // LocalWaves falls back to own_bits: tag 13 stays.
  constexpr u64 kLocal = 0x1aa2'47ed'3653'b616ull;
  CHECK(bh::rule_of(kLocal) == bh::Rule::LocalWaves);
  const auto big = cs_program(true, {128, 1, 1});
  tags.clear();
  (void)digest(kLocal, &big, true, &tags);
  CHECK(has(tags, 3) && has(tags, 13));
  // Tag 12 iff ALIKE.
  const u64 alike = first_alike();
  REQUIRE(alike != 0);
  const auto off = cs_program(true, {32, 1, 1});
  tags.clear();
  (void)digest(alike, &off, false, &tags);
  CHECK(has(tags, 4) && has(tags, 12));
  tags.clear();
  (void)digest(0xDEAD'BEEF'CAFE'0002ull, &off, false, &tags);
  CHECK(!has(tags, 12));
  // Tags 7, 11 and 17 iff a site.
  const u64 site = *si::program_hash(0);
  tags.clear();
  (void)digest(site, &w32, false, &tags);
  CHECK(has(tags, 7) && has(tags, 11) && has(tags, 17));
  tags.clear();
  (void)digest(0xDEAD'BEEF'CAFE'0003ull, &w32, false, &tags);
  CHECK(!has(tags, 7) && !has(tags, 11) && !has(tags, 17));
}

// by_hash.rs tags_14_to_17_gate_by_rule_and_code_features (Neo patch upstream/0108).
TEST(emit_rules_for_code_tags) {
  constexpr u64 kUnlisted = 0xDEAD'BEEF'CAFE'0004ull;
  u64 pairs = 0;
  for (const bh::Whole& w : bh::whole())
    if (w.rule == bh::Rule::LanePairs) {
      pairs = w.hash;
      break;
    }
  REQUIRE(pairs != 0);
  const auto cs64 = cs_program(true, {64, 1, 1});
  std::vector<u64> tags;
  (void)digest(pairs, &cs64, true, &tags);
  CHECK(has(tags, 14));
  tags.clear();
  (void)digest(pairs, &cs64, false, &tags);
  CHECK(!has(tags, 14));
  const auto with_code = [](std::initializer_list<u32> words) {
    auto p = cs_program(false, {64, 1, 1});
    p.code = words_of(words);
    return p;
  };
  const auto bvh = with_code({0xF000'0000u | (0x67u << 18) | 1, 0, 0xBF81'0000});
  tags.clear();
  (void)digest(kUnlisted, &bvh, false, &tags);
  CHECK(has(tags, 15) && !has(tags, 16) && !has(tags, 17));
  const auto perm = with_code({0xD400'0000u | (0x344u << 16), 0x0402'0000, 0xBF81'0000});
  tags.clear();
  (void)digest(kUnlisted, &perm, false, &tags);
  CHECK(has(tags, 16) && !has(tags, 15) && !has(tags, 17));
  const auto loop = with_code({0x0600'0200, 0xBF82'FFFE, 0xBF81'0000});
  tags.clear();
  (void)digest(kUnlisted, &loop, false, &tags);
  CHECK(has(tags, 17) && !has(tags, 15) && !has(tags, 16));
  tags.clear();
  (void)digest(kUnlisted, nullptr, false, &tags);
  CHECK(has(tags, 15) && has(tags, 16) && has(tags, 17));
}

// by_hash.rs flipping_each_scoped_digest_changes_only_matching_programs: a change to one scoped source changes
// the key of the programs it applies to and of no other.
TEST(emit_rules_for_scoped_flips) {
  constexpr u64 kUnlisted = 0xDEAD'BEEF'CAFE'0011ull;
  const u64 site = *si::program_hash(0);
  const u64 alike = first_alike();
  u64 pairs = 0;
  for (const bh::Whole& w : bh::whole())
    if (w.rule == bh::Rule::LanePairs) {
      pairs = w.hash;
      break;
    }
  REQUIRE(alike != 0 && pairs != 0);
  const auto with_code = [](bool wave64, std::array<u32, 3> threads, std::initializer_list<u32> words) {
    auto p = cs_program(wave64, threads);
    p.code = words_of(words);
    return p;
  };
  const auto plain = cs_program(false, {64, 1, 1});
  const auto own_off = cs_program(true, {32, 1, 1});
  const auto own_on = cs_program(true, {64, 1, 1});
  const auto p_pairs = cs_program(true, {32, 1, 1});
  const auto p_bvh = with_code(false, {64, 1, 1}, {0xF000'0000u | (0x67u << 18) | 1, 0, 0xBF81'0000});
  const auto p_perm = with_code(false, {64, 1, 1}, {0xD400'0000u | (0x344u << 16), 0x0402'0000, 0xBF81'0000});
  const auto p_loop = with_code(false, {64, 1, 1}, {0x0600'0200, 0xBF82'FFFE, 0xBF81'0000});
  const std::array<std::pair<u64, const shader::NativeProgram*>, 8> programs = {{{site, &plain},
                                                                                 {alike, &own_off},
                                                                                 {kUnlisted, &own_on},
                                                                                 {pairs, &p_pairs},
                                                                                 {kUnlisted, &p_bvh},
                                                                                 {kUnlisted, &p_perm},
                                                                                 {kUnlisted, &p_loop},
                                                                                 {kUnlisted, &plain}}};
  bh::ScopedDigests base{};
  for (usize i = 0; i < base.size(); ++i) base[i].fill(static_cast<u8>(0x10 + i));
  const auto eval = [&](const bh::ScopedDigests& d) {
    std::vector<std::array<u8, 32>> out;
    for (const auto& [h, p] : programs) out.push_back(bh::detail::rules_digest(p, std::nullopt, h, true, d));
    return out;
  };
  const auto ref = eval(base);
  // rayquery -> 0, sites/plan -> 0, alike -> 1, own_bits -> 2, pairs -> 3, intersect -> 4, perm -> 5,
  // counted -> 0 and 6.
  const std::array<std::vector<usize>, 8> expected = {{{0}, {0}, {1}, {2}, {3}, {4}, {5}, {0, 6}}};
  for (usize slot = 0; slot < 8; ++slot) {
    auto mutated = base;
    mutated[slot][0] ^= 1;
    const auto got = eval(mutated);
    for (usize i = 0; i < got.size(); ++i)
      CHECK((got[i] != ref[i]) == (std::ranges::find(expected[slot], i) != expected[slot].end()));
  }
}

TEST(emit_mask_sift_preserves_every_lane) {
  namespace ms = larp::shader::emit::mask_sift;
  // Three pairs. With all left inputs before all right inputs, equality
  // needs a different path for each prefix. Interleaving reduces the graph.
  ms::Plan p;
  const auto build = [&](auto&& self, u32 bit, u32 bits) -> u32 {
    if (bit == 6) return (bits & 7u) == (bits >> 3) ? 1u : 0u;
    const u32 a = self(self, bit + 1, bits);
    const u32 b = self(self, bit + 1, bits | (1u << bit));
    if (a == b) return a;
    for (u32 j = 2; j < p.nodes.size(); ++j) {
      const auto& v = p.nodes[j];
      if (v.var == bit && v.lo == a && v.hi == b) return j;
    }
    p.nodes.push_back({bit, a, b});
    return static_cast<u32>(p.nodes.size() - 1);
  };
  p.root = build(build, 0, 0);
  const auto verify = [](const ms::Plan& plan) {
    for (usize i = 2; i < plan.nodes.size(); ++i) {
      CHECK(plan.nodes[i].lo < i && plan.nodes[i].hi < i);
    }
    for (u32 bits = 0; bits < 64; ++bits) {
      u32 i = plan.root;
      while (i >= 2) {
        const auto& v = plan.nodes.at(i);
        i = (bits & (1u << v.var)) ? v.hi : v.lo;
      }
      CHECK(i == ((bits & 7u) == (bits >> 3) ? 1u : 0u));
    }
  };
  verify(p);
  for (u32 i = 0; i < 5; ++i) verify(p.swap_adjacent(i, i + 1));
  const usize size = p.nodes.size();
  p.sift();
  verify(p);
  CHECK(p.nodes.size() < size);
}

namespace {
// Exercise the fog tile-list bounds guard from by_hash::codes() on synthetic dispatches
// (port of Rust crates/larp-shader/tests/fog_tile_bounds.rs, ebdec909 + 1205bba8).
using FogCompares = std::array<std::pair<usize, usize>, 2>;

// The guard's two compares as (dimension, coordinate) indices, decoded from the table's words; none (with a
// failure recorded) when they are not the bounds check. The C++ decoder gives names and offsets only, so the
// VOPC operands are read from the word: src0 bits 0..8 (an SGPR below 106), vsrc1 bits 9..16.
std::optional<FogCompares> fog_bounds_compares() {
  std::span<const u32> guard;
  for (const bh::Code& c : bh::codes()) {
    if (c.len == 2240 && c.fnv == 0x344d'95a2'00f6'26b7 && c.from == 0x750) {
      guard = c.words;
      break;
    }
  }
  CHECK(guard.size() == 3);
  if (guard.size() != 3) return std::nullopt;
  constexpr usize kEnd = 0x7b4 - 0x750;
  std::vector<u32> code(kEnd / 4 + 1, 0xbf81'0000u);
  std::copy(guard.begin(), guard.end(), code.begin());
  std::vector<u8> bytes(code.size() * 4);
  std::memcpy(bytes.data(), code.data(), bytes.size());
  const auto ins = shader::gfx10::decode(bytes);
  CHECK(ins.has_value() && ins->size() == 5);
  if (!ins || ins->size() != 5) return std::nullopt;
  CHECK((*ins)[2].name() == "s_cbranch_execz");
  CHECK((*ins)[3].offset == guard.size() * 4);
  CHECK((*ins)[4].offset == kEnd);
  FogCompares out{};
  for (usize i = 0; i < 2; ++i) {
    const auto& in = (*ins)[i];
    CHECK(in.name() == "v_cmpx_gt_u32");
    CHECK(in.words.size() == 1);
    if (in.name() != "v_cmpx_gt_u32" || in.words.size() != 1) return std::nullopt;
    const u32 src0 = in.words[0] & 0x1ffu;
    const u32 vsrc1 = (in.words[0] >> 9) & 0xffu;
    const usize dimension = src0 == 12 ? 0 : (src0 == 13 ? 1 : 99);   // s12 width, s13 height
    const usize coordinate = vsrc1 == 0 ? 0 : (vsrc1 == 5 ? 1 : 99);  // v0 x, v5 y
    CHECK(dimension < 2 && coordinate < 2);
    if (dimension >= 2 || coordinate >= 2) return std::nullopt;
    out[i] = {dimension, coordinate};
  }
  return out;
}

std::optional<std::array<bool, 4>> fog_append_lanes(
    const FogCompares& compares,
    const std::array<u32, 2>& size,
    const std::array<std::array<u32, 2>, 4>& tiles) {
  std::array<bool, 4> exec{true, true, true, true};
  for (const auto [dimension, coordinate] : compares) {
    for (usize i = 0; i < 4; ++i) {
      exec[i] = exec[i] && (size[dimension] > tiles[i][coordinate]);
    }
  }
  if (std::ranges::any_of(exec, [](bool b) { return b; })) return exec;
  return std::nullopt;
}
}  // namespace

TEST(partial_fog_groups_only_reserve_visible_tiles) {
  constexpr std::array<u32, 5> kSizes{1, 2, 159, 160, 161};
  const auto found = fog_bounds_compares();
  REQUIRE(found.has_value());
  const FogCompares compares = *found;
  for (const u32 width : kSizes) {
    for (const u32 height : kSizes) {
      const std::array<u32, 2> size{width, height};
      for (usize axis = 0; axis < 2; ++axis) {
        const u32 n = size[axis];
        const std::array<u32, 6> splits{0, 1, 2, n > 0 ? n - 1 : 0, n, n + 1};
        for (const u32 split : splits) {
          std::array<std::vector<std::array<u32, 2>>, 2> lists;
          for (u32 y = 0; y < height + 2; y += 2) {
            for (u32 x = 0; x < width + 2; x += 2) {
              const std::array<std::array<u32, 2>, 4> tiles{
                  std::array<u32, 2>{x, y}, {x + 1, y}, {x, y + 1}, {x + 1, y + 1}};
              const auto exec = fog_append_lanes(compares, size, tiles);
              if (!exec) continue;
              for (usize i = 0; i < 4; ++i) {
                if ((*exec)[i]) {
                  const usize cls = tiles[i][axis] < split ? 1 : 0;
                  lists[cls].push_back(tiles[i]);
                }
              }
            }
          }
          CHECK(lists[1].size() == static_cast<usize>(std::min(split, n) * size[1 - axis]));
          std::vector<bool> seen(static_cast<usize>(width) * height, false);
          for (const auto& list : lists) {
            for (const auto [x, y] : list) {
              REQUIRE(x < width && y < height);
              const usize idx = static_cast<usize>(y) * width + x;
              REQUIRE(!seen[idx]);
              seen[idx] = true;
            }
          }
          CHECK(std::ranges::all_of(seen, [](bool present) { return present; }));
        }
      }
    }
  }
}

TEST(fog_guard_checks_unsigned_coordinates_before_append) {
  const auto found = fog_bounds_compares();
  REQUIRE(found.has_value());
  const FogCompares compares = *found;
  constexpr u32 kMax = std::numeric_limits<u32>::max();
  constexpr u32 kSign = 1u << 31;
  constexpr u32 kI32Max = static_cast<u32>(std::numeric_limits<i32>::max());
  for (usize axis = 0; axis < 2; ++axis) {
    const auto tiles_at = [axis](const std::array<u32, 4>& values) {
      std::array<std::array<u32, 2>, 4> tiles{};
      for (usize i = 0; i < 4; ++i) tiles[i][axis] = values[i];
      return tiles;
    };
    CHECK((fog_append_lanes(compares, {160, 160}, tiles_at({159, 160, kMax, kSign})) ==
          std::optional<std::array<bool, 4>>({true, false, false, false})));

    struct Case {
      u32 bound;
      std::array<u32, 4> coords;
      std::optional<std::array<bool, 4>> expected;
    };
    const std::array<Case, 3> cases{{
        {0, {0, 1, kSign, kMax}, std::nullopt},
        {kSign, {kI32Max, kSign, kMax - 1, kMax}, std::array<bool, 4>{true, false, false, false}},
        {kMax, {kI32Max, kSign, kMax - 1, kMax}, std::array<bool, 4>{true, true, true, false}},
    }};
    for (const auto& c : cases) {
      std::array<u32, 2> size{1, 1};
      size[axis] = c.bound;
      CHECK(fog_append_lanes(compares, size, tiles_at(c.coords)) == c.expected);
    }
  }
}

TEST(largest_fog_grid_keeps_both_lists_addressable) {
  constexpr u32 kD3d12TextureAxis = 16'384;
  constexpr u32 kAxis = (kD3d12TextureAxis + 7) / 8;
  constexpr u32 kLast = kAxis - 1;
  constexpr u32 kMax = std::numeric_limits<u32>::max();
  const std::array<std::array<u32, 2>, 4> tiles{
      std::array<u32, 2>{kLast, kLast}, {kAxis, kLast}, {kLast, kAxis}, {kMax, kLast}};
  const auto found = fog_bounds_compares();
  REQUIRE(found.has_value());
  CHECK((fog_append_lanes(*found, {kAxis, kAxis}, tiles) ==
        std::optional<std::array<bool, 4>>({true, false, false, false})));
  constexpr i64 kStride = static_cast<i64>(kAxis) * kAxis;
  static_assert(kStride == 4'194'304);
  static_assert(kStride + (kStride - 1) == 8'388'607);
  static_assert(kStride + (kStride - 1) <= std::numeric_limits<i32>::max());
}

// The ray query's validity check and trace (Rust main's emit/rayquery.rs tests
// ray_valid_emits_select_clamp_and_validates and trace_ray_inline_receives_clamped_tmin_only_when_clamped, 9d77f0d4
// + 3c5225dc). The two GPU tests of the Rust (check_ray_valid_on_gpu) are not ported: larp_unit has no D3D12 device.
namespace {
namespace bc = larp::shader::emit::bitcode;

// Whether the module declared FMax (dx.op.binary.f32): the range check compares bits, never through FMax.
bool declares_fmax(em::shader::Shader& s) {
  const bc::V f = s.m.f32_const(0);
  const std::array<bc::V, 2> args{f, f};
  return s.m.existing_dx_op("binary.f32", s.t.f32, s.t.i32, args).has_value();
}

#ifdef _WIN32
void validate_ray_shader(std::vector<u8> dxil, const char* what) {
  if (auto validator = em::Validator::load(em::Validator::default_path())) {
    auto result = validator->validate(dxil);
    if (!result) std::printf("%s validation failed %s\n", what, result.error().c_str());
    CHECK(result.has_value());
  }
}
#endif
}  // namespace

TEST(emit_ray_constant_bits_stop_on_cycles_and_preserve_signed_zero) {
  bc::Module m;
  const usize b = m.new_block();
  const auto f = m.float_ty();
  const auto cycle = m.cast(b, bc::Cast::Bitcast, bc::V::inst(0), f);
  CHECK(cycle == bc::V::inst(0));
  CHECK(!m.float_k(cycle));
  CHECK(!m.float_k(bc::V::inst(500)));
  CHECK(!m.float_k(m.i8_const(0)));
  for (u32 bits : {0u, 0x8000'0000u, 1u, 0x8000'0001u, 0x7f80'0000u}) {
    const auto cast = m.cast(b, bc::Cast::Bitcast, m.i32_const(bits), f);
    const auto value = m.float_k(cast);
    REQUIRE(value.has_value());
    CHECK(std::bit_cast<u32>(*value) == bits);
  }
}

TEST(emit_ray_valid_emits_select_clamp_and_validates) {
  em::shader::Shader s(false);
  s.threads = std::array<u32, 3>{1, 1, 1};
  s.user_data = 8;
  const usize b = s.entry;
  const bc::V zero = s.m.i32_const(0);
  const bc::V one = s.m.i32_const(1);
  const bc::V h_ud = s.user_data_handle();
  const bc::V h_uav = s.root_uav_handle(0);
  const bc::V row0 = s.op(b, "cbufferLoadLegacy.i32", bc::Attr::ReadOnly, s.t.cbuf_ret, 59, {h_ud, zero});
  const bc::V row1 = s.op(b, "cbufferLoadLegacy.i32", bc::Attr::ReadOnly, s.t.cbuf_ret, 59, {h_ud, one});
  std::array<bc::V, 8> f{};
  for (u32 c = 0; c < 4; ++c) {
    f[c] = s.m.cast(b, bc::Cast::Bitcast, s.m.extract(b, row0, c), s.t.f32);
    f[4 + c] = s.m.cast(b, bc::Cast::Bitcast, s.m.extract(b, row1, c), s.t.f32);
  }
  const auto [valid, clamped] =
      em::emit_ray_valid(s, b, f[0], true, f[1], {f[2], f[3], f[4]}, {f[5], f[6], f[7]}, true);
  CHECK(clamped != f[0]);
  const bc::V valid_i32 = s.m.select(b, valid, one, zero);
  const bc::V clamped_i32 = s.m.cast(b, bc::Cast::Bitcast, clamped, s.t.i32);
  const bc::V undef = s.m.undef(s.t.i32);
  const bc::V four = s.m.i32_const(4);
  const bc::V mask = s.m.i8_const(0xF);
  s.op(b, "rawBufferStore.i32", bc::Attr::NoUnwind, s.t.void_, 140,
       {h_uav, zero, undef, valid_i32, clamped_i32, zero, zero, mask, four});
  s.m.terminate(b, bc::Term::ret());
  CHECK(!declares_fmax(s));
  std::vector<u8> dxil = s.finish();
  CHECK(!dxil.empty());
#ifdef _WIN32
  validate_ray_shader(std::move(dxil), "ray_valid shader");
#endif
}

TEST(emit_trace_ray_inline_receives_clamped_tmin_only_when_clamped) {
  struct Restore {
    em::HostVendor vendor = em::host_vendor();
    ~Restore() { em::set_host_vendor(vendor); }
  } restore;
  struct Case { bool clamp_tmin, amd, raw; };
  constexpr Case cases[] = {{true, true, false}, {false, true, false}, {true, true, true},
                            {true, false, true}, {false, false, true}};
  for (const auto [clamp_tmin, amd, raw] : cases) {
    em::set_host_vendor(amd ? em::HostVendor::Amd : em::HostVendor::Nvidia);
    em::shader::Shader s(false);
    s.threads = std::array<u32, 3>{1, 1, 1};
    s.user_data = 8;
    const usize b = s.entry;
    const bc::V zero = s.m.i32_const(0);
    const bc::V one = s.m.i32_const(1);
    const bc::V h_ud = s.user_data_handle();
    const bc::V row0 = s.op(b, "cbufferLoadLegacy.i32", bc::Attr::ReadOnly, s.t.cbuf_ret, 59, {h_ud, zero});
    const bc::V tmin_raw = s.m.cast(b, bc::Cast::Bitcast, s.m.extract(b, row0, 0), s.t.f32);
    const bc::V tmin = clamp_tmin ? tmin_raw : s.m.f32_const(0);
    const bc::V tmax = s.m.cast(b, bc::Cast::Bitcast, s.m.extract(b, row0, 1), s.t.f32);
    const bc::V fz = s.m.f32_const(0);
    const std::array<bc::V, 3> origin{fz, fz, fz};
    const std::array<bc::V, 3> direction{fz, fz, s.m.f32_const(0x3f80'0000u)};
    const auto [valid, clamped] = em::emit_ray_valid(s, b, tmin, clamp_tmin, tmax, origin, direction, amd);
    // Match site_ray's actual binding. Slot zero describes a raw SRV in the metadata.
    const bc::V handle = s.rtas_handle(si::kSlotRtas);
    if (raw) {
      const bc::V uav = s.root_uav_handle(0);
      const bc::V undef = s.m.undef(s.t.i32);
      const bc::V mask = s.m.i8_const(0xF);
      const bc::V four = s.m.i32_const(4);
      s.op(b, "rawBufferStore.i32", bc::Attr::NoUnwind, s.t.void_, 140,
           {uav, zero, undef, one, zero, zero, zero, mask, four});
    }
    const usize trace = s.m.new_block();
    const usize exit = s.m.new_block();
    s.m.terminate(b, bc::Term::cond_br(valid, trace, exit));
    const bc::V flags = s.m.i32_const(0x200);  // RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES
    const bc::V rq = s.op(trace, "allocateRayQuery", bc::Attr::NoUnwind, s.t.i32, 178, {flags});
    const std::vector<bc::V> args =
        em::emit_trace_ray_inline(s, trace, rq, handle, flags, one, origin, clamped, direction, tmax);
    s.m.terminate(trace, bc::Term::br(exit));
    s.m.terminate(exit, bc::Term::ret());
    // After the opcode: rq, handle, flags, mask, origin (4..6), t min (7), direction (8..10), t max (11).
    REQUIRE(args.size() == 12);
    CHECK(args[7] == clamped);
    if (clamp_tmin && amd) {
      CHECK(clamped != tmin);
    } else {
      CHECK(clamped == tmin);  // +0, or an adapter using the original ordered comparison
    }
    CHECK(!declares_fmax(s));
    std::vector<u8> dxil = s.finish();
    CHECK(!dxil.empty());
    CHECK((s.flags & em::shader::flags::kRaytracingTier11) != 0);
    CHECK(((s.flags & em::shader::flags::kRawBuffers) != 0) == raw);
#ifdef _WIN32
    validate_ray_shader(std::move(dxil), "TraceRayInline shader");
#endif
  }
}

TEST(emit_shadow_rules_nvidia_cascades_and_rounded_point_samples) {
  constexpr u64 kCascadesAlphaCb = 0x922e'1d0e'e1e1'9a85ull;
  constexpr u64 kSunShadowMinMax = 0x52a8'6f2c'41d1'882bull;
  constexpr std::array<u64, 6> kTiledCascadesLanePairs = {
      0xf133'e35e'fed2'a48aull, 0x20b7'8ee1'2ecd'b57dull, 0xce79'e9eb'a7ae'0348ull,
      0xfa0b'd10a'35bf'ef3cull, kCascadesAlphaCb,         0xbe6c'e5d8'49d5'1127ull,
  };
  for (const u64 h : kTiledCascadesLanePairs) {
    CHECK(bh::rule_for_host(h, true) == bh::Rule::LanePairs);
    CHECK(bh::rule_for_host(h, false) == bh::Rule::LanePairs);
    CHECK(!bh::stripped_gone_of(h));
  }
  constexpr std::array<u64, 3> kStrippedShadows = {
      0xd7db'5773'1ada'919bull, 0xb4b0'4272'3270'7598ull, 0xabd7'a221'0689'8c66ull,
  };
  for (const u64 h : kStrippedShadows) {
    CHECK(bh::stripped_gone_of(h));
  }
  CHECK(bh::lowering_of(kSunShadowMinMax).rounded_points);
  CHECK(!bh::lowering_of(0).rounded_points);
  const auto plain = cs_program(false, {64, 1, 1});
  std::vector<u64> tags;
  const auto key = digest(kSunShadowMinMax, &plain, false, &tags);
  CHECK(key != bh::kNoRules && has(tags, 4));

  // End-to-end lowering of image_sample_lz (2D) through an immediate sampler:
  // emits the +1/512 texel division only when rounded_points is active AND point_rounds(w0, w2) holds,
  // and passes dxil.dll validation.
  const auto lower_point_sample = [](bool listed, u32 word0, u32 word2) -> std::vector<u8> {
    const bh::EnteredLowering entered(bh::Lowering{.rounded_points = listed});
    const auto s_mov_b32 = [](u8 sdst, u8 src0) -> u32 {
      return 0xBE80'0000u | (static_cast<u32>(sdst) << 16) | (0x03u << 8) | src0;
    };
    const auto vop1 = [](u16 op, u8 vdst, u16 src0) -> u32 {
      return 0x7E00'0000u | (static_cast<u32>(vdst) << 17) | (static_cast<u32>(op) << 9) | (src0 & 0x1FFu);
    };
    std::vector<u32> words = {
        s_mov_b32(5, 0x80),
        s_mov_b32(7, 0x80),
        (0x3Du << 26) | (0x02u << 18) | (8u << 6) | (4u >> 1),
        125u << 25,
        (0x3Du << 26) | (0x03u << 18) | (16u << 6) | (6u >> 1),
        125u << 25,
    };
    for (u8 i = 0; i < 4; ++i) words.push_back(vop1(0x001, static_cast<u8>(i + 1), i));
    const std::array<std::pair<u8, u32>, 4> s_words = {{{24, word0}, {25, 0u}, {26, word2}, {27, 0u}}};
    for (const auto [reg, word] : s_words) {
      words.push_back(s_mov_b32(reg, 0xFF));
      words.push_back(word);
    }
    // image_sample_lz v5, v[1:2], s[16:23], s[24:27] dmask:0x1 dim:2D
    words.push_back((0x3Cu << 26) | (0x27u << 18) | (1u << 8) | (1u << 3));
    words.push_back((6u << 21) | (4u << 16) | (5u << 8) | 1u);
    // v_mov_b32 v0, v5; buffer_store_dword v0, off, s[8:11], 0; s_endpgm
    words.push_back(vop1(0x001, 0, 256 + 5));
    words.push_back((0x38u << 26) | (0x1Cu << 18));
    words.push_back((0x80u << 24) | (2u << 16));
    words.push_back(0xBF81'0000u);

    shader::NativeProgram n;
    n.stage = shader::HwStage::Cs;
    n.wave64 = false;
    n.io = shader::ComputeIo{7u << 1, {1, 1, 1}};
    n.vgprs = 8;
    n.layout.push_back({shader::RootType::Constants, 0, 4, 0, 0, 0});
    n.layout.push_back({shader::RootType::Table, 0, 1, 0, 4, 1});
    n.layout.push_back({shader::RootType::Table, 0, 1, 0, 6, 2});
    n.used.push_back({shader::ResourceType::Uav, shader::RootType::Table, 0, 0, 0, 4, 4, 1});
    n.used.push_back({shader::ResourceType::Srv, shader::RootType::Table, 0, 0, 0, 8, 6, 2});
    n.code.resize(words.size() * sizeof(u32));
    std::memcpy(n.code.data(), words.data(), n.code.size());
    const auto p = ir::build(n.code, false, 32);
    CHECK(p.has_value());
    if (!p) return {};
    const auto st = shader::structure::structure(*p);
    const auto io = shader::io::raise(*p, n);
    CHECK(st && io);
    if (!st || !io) return {};
    const auto res = shader::resource::track(*p, n.layout, n.stage, &*st);
    CHECK(res.has_value());
    if (!res) return {};
    const auto out = em::lower::lower({n, *p, *st, *io, *res, {}, {}, {}, 0, {}});
    CHECK(out.has_value());
    if (!out) return {};
#ifdef _WIN32
    if (auto validator = em::Validator::load(em::Validator::default_path())) {
      auto bytes = out->dxil;
      const auto ok = validator->validate(bytes);
      if (!ok) std::printf("rounded point sample DXIL validation failed: %s\n", ok.error().c_str());
      CHECK(ok.has_value());
    }
#endif
    return out->dxil;
  };

  constexpr u32 kClamp = 2u | (2u << 3) | (2u << 6);
  const auto rounded = lower_point_sample(true, kClamp, 0);
  const auto unlisted = lower_point_sample(false, kClamp, 0);
  REQUIRE(!rounded.empty() && !unlisted.empty());
  CHECK(rounded != unlisted && rounded.size() > unlisted.size());
  // Non-rounding samplers (truncating bit set, linear mag, linear min, linear mip) emit byte-identical DXIL
  // whether or not the program is in kRoundedPointSamples:
  CHECK(lower_point_sample(true, kClamp | (u32{1} << 27), 0) == lower_point_sample(false, kClamp | (u32{1} << 27), 0));
  CHECK(lower_point_sample(true, kClamp, u32{1} << 20) == lower_point_sample(false, kClamp, u32{1} << 20));
  CHECK(lower_point_sample(true, kClamp, u32{1} << 22) == lower_point_sample(false, kClamp, u32{1} << 22));
  CHECK(lower_point_sample(true, kClamp, u32{2} << 26) == lower_point_sample(false, kClamp, u32{2} << 26));
}

// Adapted from the synthetic divergent-mask test in upstream #5459.
TEST(emit_wave64_reused_parked_mask_keeps_the_two_halves_together) {
  // Compare the thread id to a root constant and enter with part of EXEC.
  // Save ~VCC as two parked scalars, restore them, reuse lane 4 alone,
  // select using the restored mask and store the result to a raw UAV.
  const u32 words[] = {
      0xBE85'0380, 0xF408'0202, 0xFA00'0000, 0x7D88'0000, 0xBE94'246A, 0xBF88'0010,
      0xBE98'086A, 0xD761'000A, 0x0001'0818, 0xD761'000A, 0x0001'0A19, 0x7E04'0281,
      0xD760'001A, 0x0001'090A, 0xD760'001B, 0x0001'0B0A, 0xD761'000A, 0x0001'081E,
      0xD760'001F, 0x0001'090A, 0xD501'0001, 0x0069'0280, 0x88FE'147E,
      0xE070'0000, 0x8002'0100, 0xBF81'0000,
  };
  shader::NativeProgram n;
  n.stage = shader::HwStage::Cs;
  n.wave64 = true;
  n.vgprs = 16;
  n.io = shader::ComputeIo{5u << 1, {64, 1, 1}};
  n.layout = {{shader::RootType::Constants, 0, 4, 0, 0, 0}, {shader::RootType::Table, 0, 1, 0, 4, 1}};
  n.used = {{shader::ResourceType::Uav, shader::RootType::Table, 0, 0, 0, 4, 4, 1}};
  n.code.resize(sizeof(words));
  std::memcpy(n.code.data(), words, sizeof(words));
  struct Restore {
    u32 wave;
    ~Restore() { em::set_host_max_wave(wave); }
  } restore{em::host_max_wave()};
  em::set_host_max_wave(64);
  const auto p = ir::build(n.code, true, n.vgprs, true);
  REQUIRE(p);
  const auto st = shader::structure::structure(*p);
  const auto io = shader::io::raise(*p, n);
  REQUIRE(st && io);
  const auto res = shader::resource::track(*p, n.layout, n.stage, &*st);
  REQUIRE(res);
  const auto out = em::emit(shader::Container{}, n, *p, *st, *io, *res);
  REQUIRE(out && !out->dxil.empty());
#ifdef _WIN32
  if (auto validator = em::Validator::load(em::Validator::default_path())) {
    auto dxil = out->dxil;
    CHECK(validator->validate(dxil).has_value());
  }
#endif
}
