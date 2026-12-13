#include "larp/shader/gfx10.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>

#include "larp/shader/rule_trace.h"

namespace larp::shader::gfx10 {
namespace {

struct Op {
  u16 opcode;
  std::string_view name;
};

#include "gfx10_opcodes.inc"

// Per-opcode compile-time trait byte:
//   bits 0..2: FlowTrait (Next, Stop, Jump, Branch, Setpc)
//   bit 3:     extra 32-bit literal word implied by opcode (VOP2 madmk/madak/fmamk/fmaak, SOPK s_setreg_imm32_b32)
//   bits 4..5: far-jump sequence role (None, s_add_u32, s_sub_u32, s_getpc_b64)
//   bit 6:     MIMG image_bvh* feature
//   bit 7:     v_perm_b32 / v_movrel* feature
enum FlowTrait : u8 {
  kFlowNext = 0,
  kFlowStop = 1,
  kFlowJump = 2,
  kFlowBranch = 3,
  kFlowSetpc = 4,
};
constexpr u8 kFlowMask = 0x07;
constexpr u8 kTraitExtraWord = 0x08;
constexpr u8 kFarMask = 0x30;
constexpr u8 kFarAdd = 0x10;
constexpr u8 kFarSub = 0x20;
constexpr u8 kFarGetpc = 0x30;
constexpr u8 kTraitBvh = 0x40;
constexpr u8 kTraitPermMovrel = 0x80;

consteval bool is_mk_ak_name(std::string_view n) {
  constexpr std::string_view kNames[] = {"v_madmk_f32", "v_madak_f32", "v_fmamk_f32", "v_fmaak_f32",
                                         "v_madmk_f16", "v_madak_f16", "v_fmamk_f16", "v_fmaak_f16"};
  for (std::string_view s : kNames) {
    if (n == s) return true;
  }
  return false;
}

consteval u8 classify_traits(Encoding enc, std::string_view n) {
  u8 t = kFlowNext;
  switch (enc) {
    case Encoding::Sopp:
      if (n == "s_endpgm" || n == "s_endpgm_saved" || n == "s_endpgm_ordered_ps_done" || n == "s_code_end") {
        t |= kFlowStop;
      } else if (n == "s_branch") {
        t |= kFlowJump;
      } else if (n.starts_with("s_cbranch_")) {
        t |= kFlowBranch;
      }
      break;
    case Encoding::Sopk:
      if (n == "s_call_b64") t |= kFlowBranch;
      if (n == "s_setreg_imm32_b32") t |= kTraitExtraWord;
      break;
    case Encoding::Sop1:
      if (n == "s_setpc_b64") t |= kFlowSetpc;
      if (n == "s_getpc_b64") t |= kFarGetpc;
      break;
    case Encoding::Sop2:
      if (n == "s_add_u32") t |= kFarAdd;
      if (n == "s_sub_u32") t |= kFarSub;
      break;
    case Encoding::Vop2:
      if (is_mk_ak_name(n)) t |= kTraitExtraWord;
      break;
    case Encoding::Mimg:
      if (n.starts_with("image_bvh")) t |= kTraitBvh;
      break;
    default:
      break;
  }
  if (n == "v_perm_b32" || n.starts_with("v_movrel")) t |= kTraitPermMovrel;
  return t;
}

template <usize Bound>
struct FlatOpTable {
  std::array<std::string_view, Bound> names{};
  std::array<u8, Bound> traits{};

  template <usize N>
  consteval void add(Encoding enc, const Op (&src)[N], usize base = 0, usize limit = Bound) {
    for (usize i = 0; i < N; ++i) {
      const auto& [op, name] = src[i];
      if (name.empty() || (i && op <= src[i - 1].opcode)) throw "invalid opcode table";
      const usize slot = base + op;
      if (op >= limit || slot >= Bound || !names[slot].empty()) throw "invalid opcode slot";
      names[slot] = name;
      traits[slot] = classify_traits(enc, name);
    }
  }
};

template <usize Bound, usize N>
consteval FlatOpTable<Bound> make_flat_table(Encoding enc, const Op (&src)[N]) {
  FlatOpTable<Bound> out{};
  out.add(enc, src);
  return out;
}

consteval FlatOpTable<1024> make_vop3_table() {
  // VOP3 promotes three ranges. A hole in a promoted range must stay a hole.
  for (const Op& o : kVop3) {
    if (o.opcode < 0x140 || (o.opcode >= 0x180 && o.opcode < 0x200)) throw "reserved VOP3 slot";
  }
  FlatOpTable<1024> out{};
  out.add(Encoding::Vop3, kVopc, 0, 0x100);
  out.add(Encoding::Vop3, kVop2, 0x100, 0x40);
  out.add(Encoding::Vop3, kVop1, 0x180, 0x80);
  out.add(Encoding::Vop3, kVop3);
  return out;
}

constexpr auto kSop2Flat = make_flat_table<64>(Encoding::Sop2, kSop2);
constexpr auto kSopkFlat = make_flat_table<32>(Encoding::Sopk, kSopk);
constexpr auto kSop1Flat = make_flat_table<128>(Encoding::Sop1, kSop1);
constexpr auto kSopcFlat = make_flat_table<32>(Encoding::Sopc, kSopc);
constexpr auto kSoppFlat = make_flat_table<64>(Encoding::Sopp, kSopp);
constexpr auto kSmemFlat = make_flat_table<256>(Encoding::Smem, kSmem);
constexpr auto kVop2Flat = make_flat_table<64>(Encoding::Vop2, kVop2);
constexpr auto kVop1Flat = make_flat_table<128>(Encoding::Vop1, kVop1);
constexpr auto kVopcFlat = make_flat_table<256>(Encoding::Vopc, kVopc);
constexpr auto kVop3Flat = make_vop3_table();
constexpr auto kVop3pFlat = make_flat_table<64>(Encoding::Vop3p, kVop3P);
constexpr auto kVintrpFlat = make_flat_table<4>(Encoding::Vintrp, kVintrp);
constexpr auto kDsFlat = make_flat_table<256>(Encoding::Ds, kDs);
constexpr auto kMubufFlat = make_flat_table<256>(Encoding::Mubuf, kMubuf);
constexpr auto kMtbufFlat = make_flat_table<16>(Encoding::Mtbuf, kMtbuf);
constexpr auto kMimgFlat = make_flat_table<256>(Encoding::Mimg, kMimg);
constexpr auto kFlatFlat = make_flat_table<128>(Encoding::Flat, kFlat);
constexpr auto kGlobalFlat = make_flat_table<128>(Encoding::Global, kGlobal);
constexpr auto kScratchFlat = make_flat_table<64>(Encoding::Scratch, kScratch);

struct EncodingDispatch {
  const std::string_view* names;
  const u8* traits;
  u16 bound;
};

template <usize Bound>
consteval EncodingDispatch view_of(const FlatOpTable<Bound>& t) {
  static_assert(Bound <= 0xFFFF);
  return {t.names.data(), t.traits.data(), static_cast<u16>(Bound)};
}

// Indexed directly by static_cast<usize>(Encoding) (0..19).
constexpr EncodingDispatch kDispatch[] = {
    view_of(kSop2Flat),                     // Sop2
    view_of(kSopkFlat),                     // Sopk
    view_of(kSop1Flat),                     // Sop1
    view_of(kSopcFlat),                     // Sopc
    view_of(kSoppFlat),                     // Sopp
    view_of(kSmemFlat),                     // Smem
    view_of(kVop2Flat),                     // Vop2
    view_of(kVop1Flat),                     // Vop1
    view_of(kVopcFlat),                     // Vopc
    view_of(kVop3Flat),                     // Vop3
    view_of(kVop3pFlat),                    // Vop3p
    view_of(kVintrpFlat),                   // Vintrp
    view_of(kDsFlat),                       // Ds
    view_of(kMubufFlat),                    // Mubuf
    view_of(kMtbufFlat),                    // Mtbuf
    view_of(kMimgFlat),                     // Mimg
    EncodingDispatch{nullptr, nullptr, 0},  // Exp ("exp" handled directly)
    view_of(kFlatFlat),                     // Flat
    view_of(kGlobalFlat),                   // Global
    view_of(kScratchFlat),                  // Scratch
};
static_assert(std::size(kDispatch) == static_cast<usize>(Encoding::Scratch) + 1);

constexpr std::optional<std::string_view> lookup_name(Encoding encoding, u16 op) noexcept {
  if (encoding == Encoding::Exp) return "exp";
  const usize idx = static_cast<usize>(encoding);
  if (idx >= std::size(kDispatch)) return std::nullopt;
  const EncodingDispatch& d = kDispatch[idx];
  if (op >= d.bound) return std::nullopt;
  const std::string_view s = d.names[op];
  if (s.empty()) return std::nullopt;
  return s;
}

constexpr u8 lookup_traits(Encoding encoding, u16 op) noexcept {
  const usize idx = static_cast<usize>(encoding);
  if (idx >= std::size(kDispatch)) return 0;
  const EncodingDispatch& d = kDispatch[idx];
  return op < d.bound ? d.traits[op] : u8{0};
}

static_assert(lookup_name(Encoding::Vop3, 0x13C) == lookup_name(Encoding::Vop2, 0x3C));
static_assert(!lookup_name(Encoding::Vop3, 0x13F) && !lookup_name(Encoding::Vop3, 0x400));
static_assert((lookup_traits(Encoding::Vop2, 0x20) & kTraitExtraWord) != 0);
static_assert((lookup_traits(Encoding::Vop3, 0x120) & kTraitExtraWord) == 0);

std::unexpected<IsaError> isa(usize offset, std::string_view reason) {
  return std::unexpected(IsaError{offset, reason});
}

std::expected<Flow, IsaError> flow_from_trait(const Instruction& inst, u8 trait, usize next, usize len) {
  const u8 fk = trait & kFlowMask;
  if (fk == kFlowNext) return Flow{Flow::Next};
  if (fk == kFlowStop || fk == kFlowSetpc) return Flow{Flow::Stop};
  const i64 delta = 4 * static_cast<i64>(static_cast<i16>(static_cast<u16>(inst.words[0])));
  const i64 t = static_cast<i64>(next) + delta;
  if (t < 0 || static_cast<u64>(t) >= len) return isa(inst.offset, "branch target outside the code");
  return Flow{fk == kFlowJump ? Flow::Jump : Flow::Branch, static_cast<usize>(t)};
}

// Resolves the far jump compilers emit beyond the reach of a branch offset:
// s_getpc_b64 s[n:n+1], s_add_u32|s_sub_u32 sn, sn, literal, a carry into
// s(n+1), s_setpc_b64 s[n:n+1], looking back over the straight-line run just
// decoded. Any other s_setpc_b64 gives none.
template <class Before>
std::expected<std::optional<usize>, IsaError> far_jump(Before&& before, const Instruction& setpc, usize len) {
  const u32 n = setpc.words[0] & 0xFF;
  std::optional<i64> delta;
  usize at = setpc.offset;
  for (int k = 0; k < 4; ++k) {
    const Instruction* prev = before(at);
    if (prev == nullptr) break;
    if (prev->offset + 4 * prev->words.size() != at) break;
    if (prev->words.empty()) break;
    const u32 w = prev->words[0];
    const u32 sdst = (w >> 16) & 0x7F, ssrc0 = w & 0xFF, ssrc1 = (w >> 8) & 0xFF;
    const u8 far_role = lookup_traits(prev->encoding, prev->opcode) & kFarMask;
    if ((far_role == kFarAdd || far_role == kFarSub) && sdst == n && ssrc0 == n && ssrc1 == 0xFF && !delta) {
      // The low dword of a signed 64-bit offset: a backward jump adds a
      // negative one (its high dword is -1).
      if (prev->words.size() < 2) break;
      const i64 literal = static_cast<i32>(prev->words[1]);
      delta = far_role == kFarAdd ? literal : -literal;
    } else if (far_role == kFarGetpc && sdst == n) {
      if (!delta) break;
      // s_getpc_b64 yields the address of the instruction after it.
      const i64 t = static_cast<i64>(prev->offset) + 4 + *delta;
      if (t < 0 || static_cast<u64>(t) >= len) return isa(setpc.offset, "far jump target outside the code");
      return std::optional<usize>(static_cast<usize>(t));
    }
    at = prev->offset;
  }
  return std::optional<usize>();
}

template <class Before>
std::expected<Flow, IsaError> control_with_trait(const Instruction& inst, u8 trait, usize len, Before&& before) {
  auto f = flow_from_trait(inst, trait, inst.offset + 4 * inst.words.size(), len);
  if (!f) return f;
  if ((trait & kFlowMask) == kFlowSetpc) {
    const auto far = far_jump(before, inst, len);
    if (!far) return std::unexpected(far.error());
    return *far ? Flow{Flow::Jump, **far} : Flow{Flow::Stop};
  }
  return f;
}

std::expected<Instruction, IsaError> instruction(std::span<const u8> code, usize offset) {
  const auto word = [&](usize i) -> std::expected<u32, IsaError> {
    const usize at = offset + 4 * i;
    if (at + 4 > code.size() || at + 4 < at) return isa(offset, "instruction runs past the end of the code");
    u32 v;
    std::memcpy(&v, code.data() + at, 4);
    return v;
  };
  const auto w0 = word(0);
  if (!w0) return std::unexpected(w0.error());
  const u32 w = *w0;
  Encoding encoding;
  u32 opcode;
  usize len;
  if (w >> 31 == 0) {
    const u32 src0 = w & 0x1FF;
    // Literal constant, SDWA, DPP16, DPP8, DPP8 with fetch-inactive.
    const usize extra = (src0 == 0xFF || src0 == 0xF9 || src0 == 0xFA || src0 == 0xE9 || src0 == 0xEA) ? 1 : 0;
    const u32 op = w >> 25;
    if (op == 0x3F) {
      encoding = Encoding::Vop1, opcode = (w >> 9) & 0xFF, len = 1 + extra;
    } else if (op == 0x3E) {
      encoding = Encoding::Vopc, opcode = (w >> 17) & 0xFF, len = 1 + extra;
    } else {
      const usize mk_ak = (kVop2Flat.traits[op] & kTraitExtraWord) != 0 ? 1 : 0;
      encoding = Encoding::Vop2, opcode = op, len = 1 + std::max(extra, mk_ak);
    }
  } else if (w >> 30 == 0b10) {
    const auto literal = [](std::initializer_list<u32> srcs) -> usize {
      return 1 + (std::ranges::find(srcs, 0xFFu) != srcs.end() ? 1 : 0);
    };
    const u32 top = w >> 23;
    if (top == 0x17D) {
      encoding = Encoding::Sop1, opcode = (w >> 8) & 0xFF, len = literal({w & 0xFF});
    } else if (top == 0x17E) {
      encoding = Encoding::Sopc, opcode = (w >> 16) & 0x7F, len = literal({w & 0xFF, (w >> 8) & 0xFF});
    } else if (top == 0x17F) {
      encoding = Encoding::Sopp, opcode = (w >> 16) & 0x7F, len = 1;
    } else if (w >> 28 == 0b1011) {
      const u32 op = (w >> 23) & 0x1F;
      const bool imm32 = (kSopkFlat.traits[op] & kTraitExtraWord) != 0;
      encoding = Encoding::Sopk, opcode = op, len = 1 + (imm32 ? 1 : 0);
    } else {
      encoding = Encoding::Sop2, opcode = (w >> 23) & 0x7F, len = literal({w & 0xFF, (w >> 8) & 0xFF});
    }
  } else {
    const auto vop3 = [&]() -> std::expected<usize, IsaError> {
      const auto w1 = word(1);
      if (!w1) return std::unexpected(w1.error());
      const bool lit = (*w1 & 0x1FF) == 0xFF || ((*w1 >> 9) & 0x1FF) == 0xFF || ((*w1 >> 18) & 0x1FF) == 0xFF;
      return usize{2} + (lit ? 1 : 0);
    };
    switch (w >> 26) {
      case 0x32: encoding = Encoding::Vintrp, opcode = (w >> 16) & 0x3, len = 1; break;
      case 0x33: {
        const auto l = vop3();
        if (!l) return std::unexpected(l.error());
        encoding = Encoding::Vop3p, opcode = (w >> 16) & 0x7F, len = *l;
        break;
      }
      case 0x35: {
        const auto l = vop3();
        if (!l) return std::unexpected(l.error());
        encoding = Encoding::Vop3, opcode = (w >> 16) & 0x3FF, len = *l;
        break;
      }
      case 0x36: encoding = Encoding::Ds, opcode = (w >> 18) & 0xFF, len = 2; break;
      case 0x37:
        switch ((w >> 14) & 3) {
          case 0: encoding = Encoding::Flat; break;
          case 1: encoding = Encoding::Scratch; break;
          case 2: encoding = Encoding::Global; break;
          default: return isa(offset, "reserved FLAT segment");
        }
        opcode = (w >> 18) & 0x7F, len = 2;
        break;
      case 0x38: encoding = Encoding::Mubuf, opcode = ((w >> 18) & 0x7F) | ((w >> 25) & 1) << 7, len = 2; break;
      case 0x3A: {
        const auto w1 = word(1);
        if (!w1) return std::unexpected(w1.error());
        encoding = Encoding::Mtbuf, opcode = ((w >> 16) & 0x7) | ((*w1 >> 21) & 1) << 3, len = 2;
        break;
      }
      // Bits 2:1 count extra dwords of non-sequential address registers.
      case 0x3C:
        encoding = Encoding::Mimg, opcode = ((w >> 18) & 0x7F) | (w & 1) << 7, len = 2 + ((w >> 1) & 3);
        break;
      case 0x3D: encoding = Encoding::Smem, opcode = (w >> 18) & 0xFF, len = 2; break;
      case 0x3E: encoding = Encoding::Exp, opcode = 0, len = 2; break;
      default: return isa(offset, "unknown encoding");
    }
  }
  Instruction inst;
  inst.offset = offset;
  inst.encoding = encoding;
  inst.opcode = static_cast<u16>(opcode);
  inst.words.reserve(len);
  for (usize i = 0; i < len; ++i) {
    const auto v = word(i);
    if (!v) return std::unexpected(v.error());
    inst.words.push_back(*v);
  }
  return inst;
}

}  // namespace

std::string_view encoding_name(Encoding e) noexcept {
  static constexpr std::string_view kNames[] = {"Sop2", "Sopk", "Sop1", "Sopc", "Sopp", "Smem", "Vop2",
                                                "Vop1", "Vopc", "Vop3", "Vop3p", "Vintrp", "Ds", "Mubuf",
                                                "Mtbuf", "Mimg", "Exp", "Flat", "Global", "Scratch"};
  return kNames[static_cast<usize>(e)];
}

std::optional<std::string_view> name(Encoding encoding, u16 op) noexcept { return lookup_name(encoding, op); }

std::optional<std::string_view> Instruction::name() const noexcept { return lookup_name(encoding, opcode); }

std::expected<Flow, IsaError> control(const Instruction& inst, usize len,
                                      const std::function<const Instruction*(usize)>& before) {
  if (inst.words.empty()) return isa(inst.offset, "instruction has no words");
  return control_with_trait(inst, lookup_traits(inst.encoding, inst.opcode), len, before);
}

namespace {

// gfx10/mod.rs walk_code: decode's walk, which `stop` ends early (then the instructions kept so far): it is
// called with each instruction newly reached and its flow, before the instruction is kept.
template <class Stop>
std::expected<std::vector<Instruction>, IsaError> walk_code(std::span<const u8> code, Stop&& stop) {
  if (code.size() % 4 != 0) return isa(code.size(), "code size is not a multiple of 4");
  std::map<usize, Instruction> found;
  std::vector<usize> pending{0};
  const auto before = [&](usize at) -> const Instruction* {
    auto it = found.lower_bound(at);
    if (it == found.begin()) return nullptr;
    return &std::prev(it)->second;
  };
  while (!pending.empty()) {
    usize offset = pending.back();
    pending.pop_back();
    while (!found.contains(offset)) {
      auto inst = instruction(code, offset);
      if (!inst) return std::unexpected(inst.error());
      const usize next = offset + 4 * inst->words.size();
      const u8 trait = lookup_traits(inst->encoding, inst->opcode);
      const auto f = control_with_trait(*inst, trait, code.size(), before);
      if (!f) return std::unexpected(f.error());
      if (stop(*inst, trait, *f)) {
        std::vector<Instruction> kept;
        kept.reserve(found.size());
        for (auto& [o, i] : found) kept.push_back(std::move(i));
        return kept;
      }
      found.emplace(offset, std::move(*inst));
      if (f->kind == Flow::Next) {
        offset = next;
      } else if (f->kind == Flow::Stop) {
        break;
      } else if (f->kind == Flow::Jump) {
        offset = f->target;
      } else {
        pending.push_back(f->target);
        offset = next;
      }
    }
  }
  std::vector<Instruction> list;
  list.reserve(found.size());
  for (auto& [o, i] : found) list.push_back(std::move(i));
  for (usize k = 1; k < list.size(); ++k)
    if (list[k - 1].offset + 4 * list[k - 1].words.size() > list[k].offset)
      return isa(list[k].offset, "a branch lands inside an instruction");
  return list;
}

}  // namespace

std::expected<std::vector<Instruction>, IsaError> decode(std::span<const u8> code) {
  trace::record_rule(trace::RuleId::P2_Gfx10Decode);
  return walk_code(code, [](const Instruction&, u8, const Flow&) { return false; });
}

CodeFeatures scan_features(std::span<const u8> code) {
  CodeFeatures features;
  const auto walked = walk_code(code, [&](const Instruction& inst, u8 trait, const Flow& flow) {
    if ((trait & kTraitBvh) != 0) features.bvh = true;
    if ((trait & kTraitPermMovrel) != 0) features.perm_or_indexed_vgpr = true;
    if ((trait & kFlowMask) == kFlowSetpc ||
        ((flow.kind == Flow::Jump || flow.kind == Flow::Branch) && flow.target <= inst.offset))
      features.backward_branch = true;
    return features.is_all();
  });
  return walked ? features : CodeFeatures::all();
}

}  // namespace larp::shader::gfx10
