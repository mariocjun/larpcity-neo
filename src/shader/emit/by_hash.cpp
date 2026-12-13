#include "larp/shader/emit/amd_compat.h"
#include "larp/shader/emit/by_hash.h"

#include <algorithm>
#include <vector>

#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/scoped_digests.h"  // generated (tools/scoped_digests.cpp)
#include "larp/shader/emit/sites.h"
#include "larp/shader/gfx10.h"
#include "larp/shader/rule_trace.h"

namespace larp::shader::emit::by_hash {

namespace {

#include "by_hash_tables.inc"

constexpr u32 kSNop = 0xBF80'0000;

thread_local Rules t_current{};
thread_local u64 t_hash = 0;
thread_local Lowering t_lowering{};

bool contains(std::span<const u64> list, u64 h) noexcept { return std::ranges::find(list, h) != list.end(); }

// The first 8 bytes of a BLAKE3 hash, big-endian.
u64 first8(std::span<const u8> bytes) noexcept {
  const std::array<u8, 32> h = blake3_256(bytes);
  u64 v = 0;
  for (usize i = 0; i < 8; ++i) v = v << 8 | h[i];
  return v;
}

// The rules of the code table for a program's GFX10 code as stored, on this
// host, in the table's order: a program may have several, each a stretch of
// its own.
std::vector<const Code*> code_rules(std::span<const u8> code) {
  const usize len = code.size();
  const u64 fnv = code_key(code);
  std::vector<const Code*> out;
  for (const Code& r : kCode) {
    if (r.len == len && r.fnv == fnv && r.enabled_on(host_uses_wave32(), host_amd())) out.push_back(&r);
  }
  return out;
}

}  // namespace

std::span<const Code> codes() noexcept { return kCode; }
std::span<const Row> table() noexcept { return kTable; }
std::span<const Whole> whole() noexcept { return kWhole; }
std::span<const u64> stripped_gone_list() noexcept { return kStrippedGone; }
std::span<const OwnBarriers> own_barriers() noexcept { return kOwnBarriers; }
std::span<const NamedList> lists() noexcept {
  static constexpr NamedList kLists[] = {
      {"idle_lds_reads", kIdleLdsReads},
      {"alike", kAlike},
      {"half_wave_lds", kHalfWaveLds},
      {"batched_lane_reads", kBatchedLaneReads},
      {"counted_views", kCountedViews},
      {"chosen_samplers", kChosenSamplers},
      {"ordered_views", kOrderedViews},
      {"exchanged_adds", kExchangedAdds},
      {"rounded_point_samples", kRoundedPointSamples},
      {"stripped_gone", kStrippedGone},
  };
  return kLists;
}

bool replace_code(std::span<u8> code) {
  const std::vector<const Code*> matched = code_rules(code);
  if (!matched.empty()) trace::record_rule(trace::RuleId::P1_NativeExtract);
  for (const Code* rule : matched) {
    usize k = 0;
    for (usize at = rule->from; at < rule->to; at += 4, ++k) {
      const u32 word = k < rule->words.size() ? rule->words[k] : kSNop;
      if (at + 4 < at || at + 4 > code.size()) return false;
      for (usize i = 0; i < 4; ++i) code[at + i] = static_cast<u8>(word >> (8 * i));
    }
  }
  return true;
}

std::optional<u64> key(const Container& c) {
  const Part* part = c.part(fourcc::kDxil);
  if (!part) return std::nullopt;
  return first8(part->data);
}

Rules rules_of(std::optional<u64> key) {
  if (!key) return {};
  for (const Row& row : kTable)
    if (row.key == *key) return row.rules;
  return {};
}

Rules rules(const Container& c) { return rules_of(key(c)); }

Entered::Entered(Rules rules) noexcept : before_(t_current) { t_current = rules; }
Entered::~Entered() { t_current = before_; }
Rules current() noexcept { return t_current; }

EnteredHash::EnteredHash(u64 hash) noexcept : before_(t_hash) { t_hash = hash; }
EnteredHash::~EnteredHash() { t_hash = before_; }
u64 current_hash() noexcept { return t_hash; }

bool idle_lds_reads_of(u64 h) noexcept { return contains(kIdleLdsReads, h); }
bool idle_lds_reads(const Container& c) { return idle_lds_reads_of(hash(c)); }

Lowering lowering_of(u64 h) noexcept {
  Lowering l;
  l.alike = contains(kAlike, h);
  l.halves = contains(kHalfWaveLds, h);
  l.batch = contains(kBatchedLaneReads, h);
  l.counted = contains(kCountedViews, h);
  l.chosen_samplers = contains(kChosenSamplers, h);
  for (const OwnBarriers& e : kOwnBarriers) {
    if (e.hash == h) {
      l.own_barriers = e.dwords;
      break;
    }
  }
  l.ordered_views = contains(kOrderedViews, h);
  l.exchanged_adds = contains(kExchangedAdds, h);
  l.rounded_points = contains(kRoundedPointSamples, h);
  // The shadow and raster classifiers access packed tile flags through R32_UINT.
  if (h == 0x9991'e29f'eaa2'6e3eull || h == 0x6735'3810'417f'6c19ull || h == 0x4e9b'58cc'637d'9272ull)
    l.uint_buffer = std::pair<u8, u32>{u8{4}, 480u};
  return l;
}
Lowering lowering(const Container& c) { return lowering_of(hash(c)); }

EnteredLowering::EnteredLowering(Lowering l) noexcept : before_(t_lowering) { t_lowering = l; }
EnteredLowering::~EnteredLowering() { t_lowering = before_; }
Lowering current_lowering() noexcept { return t_lowering; }

bool stripped_gone_of(u64 h) noexcept { return contains(kStrippedGone, h); }
bool stripped_gone(const Container& c) { return stripped_gone_of(hash(c)); }

u64 hash(const Container& c) { return first8(c.raw); }

std::optional<Rule> rule_for_host(u64 h, bool nvidia) noexcept {
  // All six CS_ShadowRenderTiled* programs stay in kWhole as Rule::LanePairs until
  // non-uniform lane-mask exchange lowering (#432) is ported to shader.dxil v3.
  (void)nvidia;
  for (const Whole& e : kWhole)
    if (e.hash == h) return e.rule;
  return std::nullopt;
}
std::optional<Rule> rule_of(u64 h) noexcept { return rule_for_host(h, host_nvidia()); }
std::optional<Rule> rule(const Container& c) { return rule_of(hash(c)); }

void Feed::u64_(u64 v) noexcept {
  std::array<u8, 8> le{};
  for (usize i = 0; i < 8; ++i) le[i] = static_cast<u8>(v >> (8 * i));
  hasher_.update(le);
}

void Feed::reg(ir::Reg r) noexcept {
  if (r.is_s()) {
    u64_(0);
    u8_(r.n());
  } else if (r.is_scc()) {
    u64_(1);
  } else {
    u64_(2);
    u8_(r.n());
  }
}

const ScopedDigests& scoped_digests() noexcept {
  static_assert(generated::kScopedDigests.size() == kScopedCount);
  return generated::kScopedDigests;
}

bool tag13_gate(const NativeProgram& program, bool host_wave32) noexcept {
  if (!host_wave32 || !program.wave64) return false;
  const auto* cs = std::get_if<ComputeIo>(&program.io);
  // (the Rust's u32 product, which wraps as this one does)
  return cs && cs->threads[0] * cs->threads[1] * cs->threads[2] > 32;
}

namespace detail {

std::array<u8, 32> rules_for_keyed(const NativeProgram* program, std::optional<u64> key, u64 h) {
  return rules_digest(program, key, h, host_uses_wave32(), scoped_digests());
}

std::array<u8, 32> rules_digest(const NativeProgram* program, std::optional<u64> key, u64 h, bool host_wave32,
                                const ScopedDigests& scoped, std::vector<u64>* tags,
                                const TranslationOptions* override_options, const NoLiveQuads* quads) {
  Feed f;
  bool any = false;
  const auto tag = [&](u64 t) {
    f.u64_(t);
    if (tags) tags->push_back(t);
  };
  // The code table, by the code of the program translate builds from, on this host.
  if (program) {
    for (const Code* rule : code_rules(program->code)) {
      tag(1);
      f.usize_(rule->len);
      f.u64_(rule->fnv);
      f.usize_(rule->from);
      f.usize_(rule->to);
      f.list(rule->words, [](Feed& g, const u32& w) { g.u32_(w); });
      f.bool_(rule->every_host);
      any = true;
    }
  }
  // The lowering rules, by the code's key.
  const Rules r = rules_of(key);
  if (r != Rules{}) {
    tag(2);
    f.bool_(r.swizzle_exec);
    f.list(r.unread.span(), [](Feed& g, const Unread& u) {
      g.usize_(u.join);
      g.usize_(u.from);
      g.list(u.regs.span(), [](Feed& g2, const ir::Reg& reg) { g2.reg(reg); });
    });
    any = true;
  }
  // The forms by hash.
  if (const auto rule = rule_of(h)) {
    tag(3);
    u64 n = 0;
    switch (*rule) {
      case Rule::WaveWide: n = 0; break;
      case Rule::LanePairs: n = 1; break;
      case Rule::ConsoleBranches: n = 2; break;
      case Rule::WaveWideMade: n = 3; break;
      case Rule::LocalWaves: n = 4; break;
    }
    f.u64_(n);
    any = true;
  }
  // The lowering lists.
  const Lowering l = lowering_of(h);
  if (l != Lowering{}) {
    tag(4);
    for (const bool on : {l.alike, l.halves, l.batch, l.counted, l.chosen_samplers}) f.bool_(on);
    if (l.own_barriers) {
      f.u64_(1);
      f.u32_(*l.own_barriers);
    } else {
      f.u64_(0);
    }
    f.bool_(l.ordered_views);
    f.bool_(l.exchanged_adds);
    if (l.uint_buffer) {
      f.u64_(8);
      f.u64_(u64{l.uint_buffer->first});
      f.u32_(l.uint_buffer->second);
    }
    if (l.rounded_points) f.u64_(10);
    any = true;
  }
  if (idle_lds_reads_of(h)) {
    tag(5);
    any = true;
  }
  if (stripped_gone_of(h)) {
    tag(6);
    any = true;
  }
  // (tag 7, and tag 11 for the scoped rayquery.rs and sites/plan.rs)
  const bool has_site = sites::feed(h, f);
  if (has_site) {
    if (tags) tags->push_back(7);
    tag(11);
    f.bytes(scoped[kScopedRayquery]);
    f.bytes(scoped[kScopedSitesPlan]);
    any = true;
  }
  if (l.alike) {
    tag(12);
    f.bytes(scoped[kScopedAlike]);
    any = true;
  }
  if (program && tag13_gate(*program, host_wave32)) {
    tag(13);
    f.bytes(scoped[kScopedOwnBits]);
    any = true;
  }
  if (host_wave32 && rule_of(h) == Rule::LanePairs && (!program || (program->stage == HwStage::Cs && program->wave64))) {
    tag(14);
    f.bytes(scoped[kScopedPairs]);
    any = true;
  }
  // By the code translate decodes (NativeProgram::patched_code; all three when there is none, or it cannot be
  // patched: the Rust's would not return).
  gfx10::CodeFeatures features = gfx10::CodeFeatures::all();
  if (program) {
    if (const auto code = program->patched_code()) features = gfx10::scan_features(*code);
  }
  if (features.bvh) {
    tag(15);
    f.bytes(scoped[kScopedIntersect]);
    any = true;
  }
  if (features.perm_or_indexed_vgpr) {
    tag(16);
    f.bytes(scoped[kScopedPerm]);
    any = true;
  }
  if (features.backward_branch || has_site) {
    tag(17);
    f.bytes(scoped[kScopedCounted]);
    any = true;
  }
  const auto options = override_options ? *override_options : translation_options();
  if (options.fixed_cbv) {
    tag(21);
    any = true;
  }
  if (program && program->stage == HwStage::Ps && options.heap_first_lane) {
    tag(29);
    any = true;
  }
  if (options.sdk_layout) {
    tag(24);
    any = true;
  }
  if (options.convert_half) {
    tag(23);
    f.bool_(host_nvidia());
    any = true;
  }
  if (program && program->stage == HwStage::Ps && (quads ? *quads : no_live_quads()).takes(h)) {
    tag(27);
    any = true;
  }
  if (keep_integer_calls(h)) {
    tag(26);
    any = true;
  }
  if (options.table_bounds) {
    tag(25);
    any = true;
  }
  if (options.wide_smem) {
    tag(22);
    any = true;
  }
  if (options.compact_half) {
    tag(20);
    any = true;
  }
  if (options.fast_minmax || options.mesh_counts || options.native_f16) {
    tag(options.native_f16 && options.supports_f16 ? 19 : 18);  // Revised half narrowing opcode.
    f.bool_(options.fast_minmax);
    if (options.fast_minmax) f.bool_(host_nvidia());
    f.bool_(options.mesh_counts);
    f.bool_(options.native_f16);
    f.bool_(options.supports_f16);
    any = true;
  }
  return any ? f.finish() : kNoRules;
}

}  // namespace detail

std::array<u8, 32> rules_for(std::span<const u8> container) {
  const auto c = Container::parse(container);
  if (!c) return kNoRules;
  const auto program = translated_program(*c);
  return detail::rules_for_keyed(program ? &*program : nullptr, key(*c), hash(*c));
}

}  // namespace larp::shader::emit::by_hash
