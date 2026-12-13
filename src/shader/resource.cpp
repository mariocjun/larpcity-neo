#include "larp/shader/resource.h"

#include <algorithm>
#include <bit>
#include <map>
#include <string_view>

#include "larp/shader/rule_trace.h"

namespace larp::shader::resource {

using gfx10::Fields;
using gfx10::kNull;
using gfx10::Operand;
using ir::Exit;
using ir::Inst;
using ir::kExec;
using ir::Program;
using ir::Reg;
using ir::Value;
using structure::Bool;
using structure::LaneExit;
using structure::Structured;
namespace gf = gfx10::fields;

std::vector<const Source*> Source::leaves() const {
  std::vector<const Source*> out;
  switch (kind) {
    case Phi:
    case Select:
    case Lanes:
      for (const Source& a : args) {
        const auto more = a.leaves();
        out.insert(out.end(), more.begin(), more.end());
      }
      break;
    case LanePhi:
      for (const auto& a : lane_args) {
        if (!a) continue;
        const auto more = a->leaves();
        out.insert(out.end(), more.begin(), more.end());
      }
      break;
    default: out.push_back(this); break;
  }
  return out;
}

std::optional<u32> inline_constant(u8 code) noexcept {
  if (code >= 128 && code <= 192) return u32{code} - 128;
  if (code >= 193 && code <= 208) return static_cast<u32>(192 - static_cast<i32>(code));
  switch (code) {
    case 240: return std::bit_cast<u32>(0.5f);
    case 241: return std::bit_cast<u32>(-0.5f);
    case 242: return std::bit_cast<u32>(1.0f);
    case 243: return std::bit_cast<u32>(-1.0f);
    case 244: return std::bit_cast<u32>(2.0f);
    case 245: return std::bit_cast<u32>(-2.0f);
    case 246: return std::bit_cast<u32>(4.0f);
    case 247: return std::bit_cast<u32>(-4.0f);
    case 248: return 0x3E22'F983u;
    default: return std::nullopt;
  }
}

namespace {

using Why = std::string_view;
template <class T>
using Traced = std::expected<T, Why>;

// The reasons an address traces to no root parameter for which the address
// is then taken as it stands (kMemory).
constexpr Why kRaw[] = {
    "an address not from a root parameter",
    "an address from a root parameter that is no address",
    "an address in an SGPR that is no root parameter",
    "an address loaded from memory",
    "an address from a phi",
};

constexpr usize kMaxRounds = 64;
constexpr usize kMaxJoins = 8;
// VGPR values followed for one dword of a descriptor kept per lane.
constexpr usize kMaxCopies = 64;
// The joins entry of a select: a marker no block index reaches.
constexpr usize kSelect = ~usize{0};

// A dword after copy propagation: a constant or a value.
struct Term {
  bool is_const = true;
  u32 n = 0;
  static constexpr Term konst(u32 c) noexcept { return {true, c}; }
  static constexpr Term val(Value v) noexcept { return {false, v.id}; }
  [[nodiscard]] constexpr bool is_value() const noexcept { return !is_const; }
  [[nodiscard]] constexpr Value value() const noexcept { return Value{n}; }
  friend constexpr bool operator==(const Term&, const Term&) = default;
};

// A 32-bit sum: optional root parameter (as its first dword), constant,
// optional computed term.
struct Sum {
  std::optional<Value> base;
  u32 offset = 0;
  std::optional<Value> dynamic;
};

// What a move copies.
using Moved = Term;

// What lanes are known to satisfy: each Bool where its flag is set, its
// negation where not.
using Known = std::vector<std::pair<Bool, bool>>;

// Scalar register `code + k`, wrapping as the Rust's u8 does.
constexpr Reg sreg(u8 code, usize k = 0) noexcept { return Reg::s(static_cast<u8>(code + k)); }
constexpr Reg vreg(u8 reg, usize k = 0) noexcept { return Reg::v(static_cast<u8>(reg + k)); }

constexpr bool is_scalar(const Operand& op) noexcept { return op.kind == Operand::Scalar; }
constexpr bool is_vector(const Operand& op) noexcept { return op.kind == Operand::Vector; }

bool has(std::string_view name, std::string_view part) noexcept { return name.find(part) != std::string_view::npos; }

bool among(std::string_view name, std::initializer_list<std::string_view> names) noexcept {
  return std::find(names.begin(), names.end(), name) != names.end();
}

bool plain(const gfx10::Valu& f) noexcept { return f.abs == 0 && f.neg == 0 && !f.sdwa && !f.dpp; }

template <class T>
bool contains(const std::vector<T>& list, const T& x) {
  return std::find(list.begin(), list.end(), x) != list.end();
}

// A lane select given as a constant.
std::optional<u32> lane_of(const Operand& op) {
  switch (op.kind) {
    case Operand::Const: return inline_constant(op.code);
    case Operand::Literal: return op.literal;
    default: return std::nullopt;
  }
}

// The low or high dword of a 64-bit inline integer (sign-extended).
std::optional<u32> wide_inline(u8 code, usize k) {
  const auto low = inline_constant(code);
  if (!low) return std::nullopt;
  return k == 0 ? *low : static_cast<u32>(static_cast<i32>(*low) >> 31);
}

// What dword `k` of a move's result copies.
std::optional<Moved> copy_source(const Inst& inst, usize k) {
  const auto* f = std::get_if<gf::Sop>(&inst.fields);
  if (!f) return std::nullopt;
  const std::string_view name = inst.name();
  if (name == "s_movk_i32") {
    if (!f->imm) return std::nullopt;
    return Moved::konst(static_cast<u32>(static_cast<i32>(static_cast<i16>(*f->imm))));
  }
  if (f->src.empty()) return std::nullopt;
  const Operand& src = f->src.front();
  const bool mov32 = name == "s_mov_b32", mov64 = name == "s_mov_b64";
  if ((mov32 || mov64) && is_scalar(src)) {
    if (src.code == kNull) return Moved::konst(0);
    const auto v = inst.read(sreg(src.code, k));
    return v ? std::optional(Moved::val(*v)) : std::nullopt;
  }
  if (mov32 && src.kind == Operand::Literal) return Moved::konst(src.literal);
  if (src.kind != Operand::Const) return std::nullopt;
  const auto c = inline_constant(src.code);
  if (mov32) return c ? std::optional(Moved::konst(*c)) : std::nullopt;
  // shortcut: only the one-operand ways the compiler makes a constant that
  // has no inline form; fold more if descriptors need it.
  if (name == "s_brev_b32") {
    if (!c) return std::nullopt;
    u32 x = *c, r = 0;
    for (u32 i = 0; i < 32; ++i) r |= (x >> i & 1) << (31 - i);
    return Moved::konst(r);
  }
  if (name == "s_not_b32") return c ? std::optional(Moved::konst(~*c)) : std::nullopt;
  // 64-bit inline integers are sign-extended.
  if (mov64 && src.code >= 128 && src.code <= 208) {
    const auto w = wide_inline(src.code, k);
    return w ? std::optional(Moved::konst(*w)) : std::nullopt;
  }
  return std::nullopt;
}

class Tracer {
 public:
  Tracer(const Program& p, std::span<const RootParam> layout, HwStage stage, const Structured* lanes)
      : p_(p), layout_(layout), stage_(stage), lanes_(lanes) {}

  // Fills the tables; the error of copies that do not settle.
  [[nodiscard]] std::optional<ShaderError> init() {
    usize n = 0;
    const auto count = [&](Value v) { n = std::max(n, usize{v.id} + 1); };
    for (const auto& in : p_.inputs) count(in.second);
    for (const auto& block : p_.blocks) {
      for (const auto& phi : block.phis) count(phi.value);
      for (const auto& inst : block.insts)
        for (const auto& w : inst.writes) count(w.second);
    }
    defs_.assign(n, std::nullopt);
    phis_.assign(n, std::nullopt);
    inputs_.assign(n, std::nullopt);
    for (const auto& [reg, v] : p_.inputs) inputs_[v.id] = reg;
    for (usize b = 0; b < p_.blocks.size(); ++b) {
      const auto& block = p_.blocks[b];
      for (usize i = 0; i < block.phis.size(); ++i) phis_[block.phis[i].value.id] = Site{b, i};
      for (usize i = 0; i < block.insts.size(); ++i)
        for (const auto& w : block.insts[i].writes) defs_[w.second.id] = Site{b, i};
    }
    rpo_.assign(p_.blocks.size(), ~usize{0});
    const auto order = ir::reverse_postorder(p_.blocks);
    for (usize k = 0; k < order.size(); ++k) rpo_[order[k]] = k;
    return propagate_copies(n, order);
  }

  // Whether the Rust would have indexed out of range.
  [[nodiscard]] bool bad() const noexcept { return bad_; }
  [[nodiscard]] bool has_lanes() const noexcept { return lanes_ != nullptr; }
  void set_at(std::optional<usize> b) const noexcept { at_ = b; }
  [[nodiscard]] std::vector<Site> take_lane_copied() const { return std::move(lane_copied_); }

  [[nodiscard]] const Inst& inst_at(Site s) const {
    if (s.first < p_.blocks.size() && s.second < p_.blocks[s.first].insts.size())
      return p_.blocks[s.first].insts[s.second];
    bad_ = true;
    static const Inst none{};
    return none;
  }

  [[nodiscard]] Term origin(Value v) const { return at(origin_, v.id); }

  // Layout index and dword of the root parameter `reg` holds on entry.
  [[nodiscard]] std::optional<std::pair<usize, u32>> param_of(Reg reg) const {
    if (!reg.is_s()) return std::nullopt;
    const u32 code = reg.n();
    for (usize i = 0; i < layout_.size(); ++i) {
      const RootParam& param = layout_[i];
      const u32 first = user_sgpr(stage_, param.user_data);
      if (code < first) continue;
      const u32 dword = code - first;
      if (dword < param.sgprs) return std::pair{i, dword};
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<RootIndexedView> root_indexed_view(
      const Descriptor& descriptor, const std::vector<std::pair<Site, Address>>& scalar) const {
    if (descriptor.role != Role::Resource) return std::nullopt;
    if (descriptor.source.kind != Source::Loaded) return std::nullopt;
    const Site load = descriptor.source.load;
    const u8 first = descriptor.source.first;
    const auto it = std::lower_bound(scalar.begin(), scalar.end(), load,
                                     [](const std::pair<Site, Address>& s, const Site& x) { return s.first < x; });
    if (it == scalar.end() || it->first != load) return std::nullopt;
    const Address addr = it->second;
    if (addr.param >= layout_.size()) return std::nullopt;
    const RootParam& base = layout_[addr.param];
    if (base.root != RootType::Table) return std::nullopt;
    if (!addr.dynamic) return std::nullopt;
    const Value dynamic = *addr.dynamic;
    Value input = dynamic;
    u8 shift = 0;
    if (const auto s = sop2(dynamic, {"s_lshl_b32"}); s && s->second[0].is_value() && s->second[1].is_const) {
      input = s->second[0].value();
      shift = static_cast<u8>(s->second[1].n & 31);
    }
    const auto reg = at(inputs_, input.id);
    if (!reg) return std::nullopt;
    const auto param = param_of(*reg);
    if (!param) return std::nullopt;
    if (param->first >= layout_.size()) return std::nullopt;
    const RootParam& constant = layout_[param->first];
    if (constant.root != RootType::Constants) return std::nullopt;
    return RootIndexedView{base.slot, constant.slot, param->second, addr.offset + u32{first} * 4, shift};
  }

  // The address of an access that traces to no root parameter (`why` says
  // how it failed): title memory at the address as it stands, in a compute program.
  [[nodiscard]] Traced<Address> by_address(Why why) const {
    if (stage_ == HwStage::Cs && std::find(std::begin(kRaw), std::end(kRaw), why) != std::end(kRaw))
      return Address{kMemory, 0, std::nullopt};
    return std::unexpected(why);
  }

  // A global memory address: an SGPR pair plus a VGPR offset, or a VGPR pair.
  [[nodiscard]] Traced<Address> flat_address(const Inst& inst, const std::optional<Operand>& addr,
                                             const std::optional<Operand>& saddr, i16 offset) const {
    if (!addr || !is_vector(*addr)) return std::unexpected("a global address not in VGPRs");
    const u8 reg = addr->code;
    const u32 off = static_cast<u32>(static_cast<i32>(offset));
    if (saddr && is_scalar(*saddr) && saddr->code != kNull) {
      const u8 code = saddr->code;
      const auto lo = inst.read(sreg(code, 0)), hi = inst.read(sreg(code, 1));
      if (!lo || !hi) return std::unexpected("an address not in SGPRs");
      const auto v = inst.read(vreg(reg));
      if (!v) return std::unexpected("a global address");
      Sum extra = sum(vorigin(*v));
      if (extra.base) return std::unexpected("an offset from a root parameter");
      extra.offset += off;
      return address(origin(*lo), origin(*hi), extra);
    }
    const auto lo = inst.read(vreg(reg, 0)), hi = inst.read(vreg(reg, 1));
    if (!lo || !hi) return std::unexpected("a global address");
    return address(vorigin(*lo), vorigin(*hi), Sum{std::nullopt, off, std::nullopt});
  }

  [[nodiscard]] Traced<Address> smem_address(const Inst& inst, const Operand& base, i32 offset,
                                             const Operand& soffset) const {
    if (!is_scalar(base)) return std::unexpected("an address not in SGPRs");
    const auto lo = inst.read(sreg(base.code, 0)), hi = inst.read(sreg(base.code, 1));
    if (!lo || !hi) return std::unexpected("an address not in SGPRs");
    const auto t = term(inst, soffset);
    if (!t) return std::unexpected("an unknown offset operand");
    Sum extra = sum(*t);
    if (extra.base) return std::unexpected("an offset from a root parameter");
    extra.offset += static_cast<u32>(offset);
    return address(origin(*lo), origin(*hi), extra);
  }

  // The source of the descriptor operand `op` of `inst`, the instruction at `site`.
  [[nodiscard]] Traced<Source> descriptor(const Inst& inst, const Operand& op, Site site) const {
    const auto words = operand_words(inst, op);
    if (!words) return std::unexpected("a descriptor not in SGPRs");
    // Only the lanes that reach the access read the descriptor,
    const auto [at_block, i] = site;
    Known known;
    if (lanes_) known.emplace_back(reach(at_block), true);
    // and of those only the lanes in EXEC there (phi).
    exec_ = std::nullopt;
    if (lanes_ && at_block < lanes_->guards.size() && i < lanes_->guards[at_block].size())
      exec_ = lanes_->guards[at_block][i];
    std::vector<usize> joins;
    auto source = classify(*words, joins, known);
    exec_ = std::nullopt;
    return source;
  }

  // The v_readfirstlane_b32 result the scalar load at `load` adds to its
  // address as a table offset (the console's waterfall, s_load_dwordx8 ..,
  // s[4:5], s20): track proves the waterfall from it, and lowering reads it
  // per lane there.
  [[nodiscard]] std::optional<Value> first_lane_offset(Site load) const {
    const Inst& in = inst_at(load);
    const auto* f = std::get_if<gf::Smem>(&in.fields);
    if (!f) return std::nullopt;
    read_first_lane_ = true;
    const auto addr = smem_address(in, f->base, f->offset, f->soffset);
    read_first_lane_ = false;
    if (!addr || !addr->dynamic) return std::nullopt;
    const Term t = origin(*addr->dynamic);
    if (t.is_value() && first_lane_source(t.value())) return t.value();
    return std::nullopt;
  }

  // Whether the descriptor operand `op` of `inst` is one the code keeps per lane (lane_copies).
  [[nodiscard]] bool kept_per_lane(const Inst& inst, const Operand& op) const {
    const auto words = operand_words(inst, op);
    return words && lane_copies(*words).has_value();
  }

  // The v_readfirstlane_b32 results the descriptor operand `op` of `inst`
  // is, when every dword is one.
  [[nodiscard]] std::optional<std::vector<Value>> first_lane_words(const Inst& inst, const Operand& op) const {
    if (!is_scalar(op)) return std::nullopt;
    std::vector<Value> out;
    for (usize k = 0; k < op.dwords; ++k) {
      const auto read = inst.read(sreg(op.code, k));
      if (!read) return std::nullopt;
      const Term t = origin(*read);
      if (t.is_const || !first_lane_source(t.value())) return std::nullopt;
      out.push_back(t.value());
    }
    return out;
  }

  // Prove a single-block waterfall at the descriptor access. In each
  // iteration the access serves exactly the matching lanes, and the back edge
  // keeps exactly the other lanes active. Otherwise, why not.
  //
  // shortcut: only the accesses are proven. Any other per-lane work in the
  // loop is taken to run once for each lane, as the access does; a body whose
  // effect adds up over the passes a lane waits through (a counter before the
  // mask is narrowed) would differ. Compilers put nothing but the reads, the
  // compares and the access in these loops.
  [[nodiscard]] Traced<Waterfall> waterfall(usize b, const std::vector<usize>& accesses,
                                            const std::vector<Value>& reads) const {
    constexpr Why kLoop = "a descriptor read from the first lane outside a waterfall loop";
    constexpr Why kSplit = "a waterfall loop nested in another or split over blocks";
    constexpr Why kChoose = "a waterfall loop whose compares do not select the access's lanes";
    constexpr Why kRetry = "a waterfall loop whose retry does not keep the lanes still waiting";
    if (accesses.empty() || reads.empty() || b >= p_.blocks.size()) {
      bad_ = true;
      return std::unexpected(kLoop);
    }
    const usize access = accesses[0];
    const ir::Block& block = p_.blocks[b];
    if (!lanes_) return std::unexpected(kLoop);
    const Structured& lanes = *lanes_;
    if (block.insts.empty()) return std::unexpected(kLoop);
    const Inst& exit = block.insts.back();
    if (!(block.exit.kind == Exit::Branch && block.exit.taken == b && block.exit.not_taken != b) ||
        exit.name() != "s_cbranch_execnz")
      return std::unexpected(kLoop);
    const auto mask = [&](std::optional<Value> low, std::optional<Value> high) -> std::optional<Bool> {
      std::optional<Value> hi;
      if (p_.wave64) {
        if (!high) return std::nullopt;
        hi = high;
      }
      if (!low) return std::nullopt;
      return lanes.mask_bits(*low, hi);
    };
    const auto exec = [&](const Inst& in) { return mask(in.read(sreg(kExec)), in.read(sreg(kExec, 1))); };
    // The reads belong to this loop's own block: a loop around this one (one
    // per operand, as LLVM nests them for a per-lane image and sampler) is
    // not followed.
    for (const Value v : reads) {
      const auto d = at(defs_, v.id);
      if (!d || d->first != b) return std::unexpected(kSplit);
    }
    for (const usize i : accesses)
      if (i >= block.insts.size()) {
        bad_ = true;
        return std::unexpected(kLoop);
      }
    const auto selected_opt = exec(block.insts[access]);
    if (!selected_opt) return std::unexpected(kChoose);
    const Bool selected = *selected_opt;
    for (const usize i : accesses)
      if (exec(block.insts[i]) != selected_opt) return std::unexpected(kChoose);
    const auto retry_opt = exec(exit);
    if (!retry_opt) return std::unexpected(kRetry);
    const Bool retry = *retry_opt;
    const auto first = at(defs_, reads[0].id);
    if (!first) return std::unexpected(kLoop);
    const auto remaining_opt = exec(inst_at(*first));
    if (!remaining_opt) return std::unexpected(kChoose);
    const Bool remaining = *remaining_opt;
    for (const Value v : reads) {
      const auto d = at(defs_, v.id);
      if (!d || d->second >= access || exec(inst_at(*d)) != remaining_opt) return std::unexpected(kChoose);
    }
    const std::pair<Bool, bool> reached{reach(b), true};
    const auto meets = [&](std::initializer_list<std::pair<Bool, bool>> conditions) {
      return meet(lanes, std::span<const std::pair<Bool, bool>>(conditions.begin(), conditions.size()));
    };
    Waterfall out;
    Known required{{remaining, true}};
    for (usize i = 0; i < access; ++i) {
      const Inst& in = block.insts[i];
      const auto* f = std::get_if<gfx10::Valu>(&in.fields);
      if (!f) continue;
      const std::string_view name = in.name();
      std::string_view ty;
      if (name.starts_with("v_cmp_eq_")) ty = name.substr(9);
      else if (name.starts_with("v_cmpx_eq_")) ty = name.substr(10);
      else continue;
      usize dwords = 0;
      if (ty == "u32" || ty == "i32") dwords = 1;
      else if (ty == "u64" || ty == "i64") dwords = 2;
      else continue;
      if (!plain(*f)) continue;
      // The first lane's dwords on one side, the lane's own on the other.
      const auto pair = [&](const Operand& first_op, const Operand& own) -> std::optional<std::vector<Value>> {
        if (!is_scalar(first_op) || !is_vector(own)) return std::nullopt;
        std::vector<Value> xs;
        for (usize k = 0; k < dwords; ++k) {
          const auto read = in.read(sreg(first_op.code, k));
          if (!read) return std::nullopt;
          const Term t = origin(*read);
          if (t.is_const) return std::nullopt;
          const Value x = t.value();
          const auto lane = in.read(vreg(own.code, k));
          if (!lane) return std::nullopt;
          const auto d = at(defs_, x.id);
          if (!d) return std::nullopt;
          if (!(contains(reads, x) && d->second < i)) return std::nullopt;
          const auto src = first_lane_source(x);
          if (!src) return std::nullopt;
          if (lane_term(Term::val(*src)) != lane_term(Term::val(*lane))) return std::nullopt;
          xs.push_back(x);
        }
        return xs;
      };
      if (f->src.size() < 2) continue;
      const Operand& a = f->src[0];
      const Operand& c = f->src[1];
      auto xs = pair(a, c);
      if (!xs) xs = pair(c, a);
      if (!xs) continue;
      u8 code = 0;
      if (name.starts_with("v_cmpx_")) code = kExec;
      else if (f->dst && is_scalar(*f->dst)) code = f->dst->code;
      else continue;
      const auto matched = mask(in.write(sreg(code)), in.write(sreg(code, 1)));
      if (!matched) continue;
      if (meets({reached, {selected, true}, {*matched, false}})) continue;
      required.emplace_back(*matched, true);
      out.compares.emplace_back(b, i);
      for (const Value x : *xs)
        if (!contains(out.reads, x)) out.reads.push_back(x);
    }
    bool missing = false;
    for (const Value v : reads)
      if (!contains(out.reads, v)) {
        missing = true;
        break;
      }
    if (missing || meets({reached, {selected, true}, {remaining, false}})) return std::unexpected(kChoose);
    // The access must take every match.
    required.push_back(reached);
    required.emplace_back(selected, false);
    if (meet(lanes, required)) return std::unexpected(kChoose);
    // The retry must keep exactly the lanes that were eligible but did not
    // perform the access.
    if (meets({reached, {retry, true}, {remaining, false}}) || meets({reached, {retry, true}, {selected, true}}) ||
        meets({reached, {remaining, true}, {selected, false}, {retry, false}}))
      return std::unexpected(kRetry);
    return out;
  }

 private:
  template <class T>
  [[nodiscard]] const T& at(const std::vector<T>& list, usize i) const {
    if (i < list.size()) return list[i];
    bad_ = true;
    static const T none{};
    return none;
  }

  // What holds in every lane that enters `block` (lanes_ is set).
  [[nodiscard]] Bool reach(usize block) const { return at(lanes_->reach, block); }

  // Argument `j` of phi `i` of `block`.
  [[nodiscard]] Value phi_arg(usize block, usize i, usize j) const {
    if (block < p_.blocks.size() && i < p_.blocks[block].phis.size() && j < p_.blocks[block].phis[i].args.size())
      return p_.blocks[block].phis[i].args[j];
    bad_ = true;
    return Value{0};
  }
  [[nodiscard]] const std::vector<Value>& phi_args(Site phi) const {
    if (phi.first < p_.blocks.size() && phi.second < p_.blocks[phi.first].phis.size())
      return p_.blocks[phi.first].phis[phi.second].args;
    bad_ = true;
    static const std::vector<Value> none;
    return none;
  }

  // The origins of the dwords of a scalar operand as `inst` reads them.
  [[nodiscard]] std::optional<std::vector<Term>> operand_words(const Inst& inst, const Operand& op) const {
    if (!is_scalar(op)) return std::nullopt;
    std::vector<Term> words;
    for (usize k = 0; k < op.dwords; ++k) {
      const auto v = inst.read(sreg(op.code, k));
      if (!v) return std::nullopt;
      words.push_back(origin(*v));
    }
    return words;
  }

  // Optimistic copy propagation: a move's result is its source's origin, a
  // phi's the one origin its arguments agree on.
  [[nodiscard]] std::optional<ShaderError> propagate_copies(usize n, const std::vector<usize>& order) {
    std::vector<std::optional<Term>> o(n);
    for (const auto& in : p_.inputs) o[in.second.id] = Term::val(in.second);
    for (usize round = 0; round < kMaxRounds; ++round) {
      bool changed = false;
      for (const usize b : order) {
        const ir::Block& block = p_.blocks[b];
        for (const auto& phi : block.phis) {
          const Term own = Term::val(phi.value);
          std::optional<Term> next;
          for (const Value a : phi.args) {
            const auto t = at(o, a.id);
            if (!t || *t == own) continue;
            if (!next) {
              next = *t;
            } else if (*t != *next) {
              next = own;
              break;
            }
          }
          if (next && next != o[phi.value.id]) {
            o[phi.value.id] = next;
            changed = true;
          }
        }
        for (const auto& inst : block.insts) {
          for (usize k = 0; k < inst.writes.size(); ++k) {
            const Value v = inst.writes[k].second;
            auto moved = copy_source(inst, k);
            if (!moved) moved = restored(inst);
            std::optional<Term> next;
            if (!moved) next = Term::val(v);
            else if (moved->is_const) next = *moved;
            else next = at(o, moved->n);
            if (next && next != o[v.id]) {
              o[v.id] = next;
              changed = true;
            }
          }
        }
      }
      if (!changed) {
        origin_.resize(n);
        for (usize v = 0; v < n; ++v) origin_[v] = o[v] ? *o[v] : Term::val(Value{static_cast<u32>(v)});
        return std::nullopt;
      }
    }
    return ShaderError::unsupported(0, "copies that do not settle");
  }

  // Whether some lane can satisfy all of `conditions` (Bools::meet).
  [[nodiscard]] bool meet(const Structured& lanes, std::span<const std::pair<Bool, bool>> conditions) const {
    return lanes.bools.meet_seen(conditions, meets_);
  }

  [[nodiscard]] const Inst* def(Value v) const {
    const auto s = at(defs_, v.id);
    return s ? &inst_at(*s) : nullptr;
  }

  // The origin of a one-dword operand as `inst` reads it.
  [[nodiscard]] std::optional<Term> term(const Inst& inst, const Operand& op) const {
    switch (op.kind) {
      case Operand::Scalar: {
        if (op.code == kNull) return Term::konst(0);
        const auto v = inst.read(sreg(op.code));
        return v ? std::optional(origin(*v)) : std::nullopt;
      }
      case Operand::Const: {
        const auto c = inline_constant(op.code);
        return c ? std::optional(Term::konst(*c)) : std::nullopt;
      }
      case Operand::Literal: return Term::konst(op.literal);
      default: return std::nullopt;
    }
  }

  // The SOP2 operands of `v` if an instruction with one of `names` wrote it.
  [[nodiscard]] std::optional<std::pair<const Inst*, std::array<Term, 2>>> sop2(
      Value v, std::initializer_list<std::string_view> names) const {
    const Inst* in = def(v);
    if (!in) return std::nullopt;
    if (!among(in->name(), names) || in->writes.empty() || in->writes.front().second != v) return std::nullopt;
    const auto* f = std::get_if<gf::Sop>(&in->fields);
    if (!f || f->src.size() < 2) return std::nullopt;
    const auto a = term(*in, f->src[0]);
    if (!a) return std::nullopt;
    const auto b = term(*in, f->src[1]);
    if (!b) return std::nullopt;
    return std::pair{in, std::array{*a, *b}};
  }
  // The operands of the addition (SOP2 or VALU) writing `v`.
  [[nodiscard]] std::optional<std::array<Term, 2>> added(Value v) const {
    if (const auto s = sop2(v, {"s_add_u32", "s_add_i32"})) return s->second;
    return vadd(v);
  }

  [[nodiscard]] Sum sum(Term t) const {
    if (t.is_const) return Sum{std::nullopt, t.n, std::nullopt};
    const Value v = t.value();
    const Sum dynamic{std::nullopt, 0, v};
    if (const auto reg = at(inputs_, v.id)) {
      const auto param = param_of(*reg);
      if (param && param->second == 0) return Sum{v, 0, std::nullopt};
      return dynamic;
    }
    if (getpc(v)) return Sum{v, 0, std::nullopt};
    // Paths that each add an index to a table in the code and meet before one
    // load: the join itself is the computed term. Lowering gives every
    // s_getpc_b64 its own offset in the code as its value, so the join is the
    // byte in the code whichever table a path took (address adds no base to it).
    if (const auto pc = code_join(v)) return Sum{*pc, 0, v};
    // An address computed in VGPRs and taken from the first lane (a table in
    // the code indexed by a value held per lane, or a table offset held per
    // lane, the console's waterfall): the sum of what the lanes hold. Loads
    // at one offset in different loops (each with its own
    // v_readfirstlane_b32) then have one address, which is what tells
    // lowering that they read one descriptor. With read_first_lane_ a
    // first-lane read of an index alone stays the computed term
    // (first_lane_offset).
    if (const auto lane = first_lane(v)) {
      const Sum per_lane = sum(vorigin(*lane));
      return (per_lane.base || !read_first_lane_) ? per_lane : dynamic;
    }
    const auto terms = added(v);
    if (!terms) return dynamic;
    const Sum x = sum((*terms)[0]), y = sum((*terms)[1]);
    if ((x.base && y.base) || (x.dynamic && y.dynamic)) return dynamic;
    return Sum{x.base ? x.base : y.base, x.offset + y.offset, x.dynamic ? x.dynamic : y.dynamic};
  }

  // For a join `v` whose every incoming value adds to an s_getpc_b64 low
  // dword: the first of those (one level of joins only). The paths may add to
  // different ones: two tables in the code, one picked by control flow.
  [[nodiscard]] std::optional<Value> code_join(Value v) const {
    const auto phi = at(phis_, v.id);
    if (!phi) return std::nullopt;
    std::optional<Value> base;
    for (const Value a : phi_args(*phi)) {
      const Term t = vorigin(a);
      if (t.is_const) return std::nullopt;
      const Value x = t.value();
      if (x == v) continue;
      const auto pc = code_base(x, 4);
      if (!pc) return std::nullopt;
      if (!base) base = pc;
    }
    return base;
  }

  // `t` is the high dword of an s_getpc_b64, or s_addc_u32s of one: the carry
  // may be added in steps (the counter's high dword plus 0 where the table's
  // offset is added, then plus the index's high dword). At most `depth`
  // additions deep.
  [[nodiscard]] bool code_high(Term t, u32 depth = 4) const {
    if (t.is_const) return false;
    const Value x = t.value();
    if (const Inst* i = def(x); i && i->name() == "s_getpc_b64" && i->writes.size() > 1 && i->writes[1].second == x)
      return true;
    if (depth == 0) return false;
    const auto s = sop2(x, {"s_addc_u32"});
    return s && (code_high(s->second[0], depth - 1) || code_high(s->second[1], depth - 1));
  }

  // The s_getpc_b64 low dword among the terms `v` adds up (`depth` additions
  // deep; joins are not followed).
  [[nodiscard]] std::optional<Value> code_base(Value v, u32 depth) const {
    if (getpc(v)) return v;
    // Computed in VGPRs and taken from the first lane.
    if (const auto lane = first_lane(v)) {
      const Term t = vorigin(*lane);
      return t.is_value() ? code_base(t.value(), depth) : std::nullopt;
    }
    if (depth == 0 || at(phis_, v.id)) return std::nullopt;
    const auto terms = added(v);
    if (!terms) return std::nullopt;
    for (const Term t : *terms) {
      if (t.is_const) continue;
      if (const auto pc = code_base(t.value(), depth - 1)) return pc;
    }
    return std::nullopt;
  }

  // `t` is `high` or an s_addc_u32 of it.
  [[nodiscard]] bool is_high(Term t, Value high) const {
    if (t.is_const) return false;
    if (t.value() == high) return true;
    const auto s = sop2(t.value(), {"s_addc_u32"});
    return s && (s->second[0] == Term::val(high) || s->second[1] == Term::val(high));
  }

  // The VGPR value v_readfirstlane_b32 reads to write the scalar `v`.
  [[nodiscard]] std::optional<Value> first_lane(Value v) const {
    const Inst* in = def(v);
    if (!in) return std::nullopt;
    if (in->name() != "v_readfirstlane_b32" || in->writes.empty() || in->writes.front().second != v)
      return std::nullopt;
    const auto* f = std::get_if<gfx10::Valu>(&in->fields);
    if (!f || !plain(*f) || f->src.empty() || !is_vector(f->src.front())) return std::nullopt;
    return in->read(vreg(f->src.front().code));
  }

  // The s_getpc_b64 writing `lo` as its low dword.
  [[nodiscard]] const Inst* getpc(Value lo) const {
    const Inst* in = def(lo);
    if (!in) return nullptr;
    return (in->name() == "s_getpc_b64" && !in->writes.empty() && in->writes.front().second == lo) ? in : nullptr;
  }

  // The operands of a VALU addition (v_add_co_u32, v_add_nc_u32) writing
  // `v`, through VGPR copies of scalars.
  [[nodiscard]] std::optional<std::array<Term, 2>> vadd(Value v) const {
    const Inst* in = def(v);
    if (!in) return std::nullopt;
    const auto* f = std::get_if<gfx10::Valu>(&in->fields);
    if (!f) return std::nullopt;
    if (!among(in->name(), {"v_add_co_u32", "v_add_nc_u32"}) || !f->dst || !is_vector(*f->dst) ||
        in->write(vreg(f->dst->code)) != std::optional(v) || !plain(*f))
      return std::nullopt;
    if (f->src.size() < 2) return std::nullopt;
    const auto a = vterm(*in, f->src[0]);
    if (!a) return std::nullopt;
    const auto b = vterm(*in, f->src[1]);
    if (!b) return std::nullopt;
    return std::array{*a, *b};
  }

  // The origin of a VALU operand.
  [[nodiscard]] std::optional<Term> vterm(const Inst& inst, const Operand& op) const {
    if (is_vector(op)) {
      const auto v = inst.read(vreg(op.code));
      return v ? std::optional(vorigin(*v)) : std::nullopt;
    }
    return term(inst, op);
  }

  // The plain v_mov_b32 writing `v`.
  [[nodiscard]] const gfx10::Valu* vmov(Value v, const Inst*& in) const {
    in = def(v);
    if (!in || in->name() != "v_mov_b32") return nullptr;
    const auto* f = std::get_if<gfx10::Valu>(&in->fields);
    return (f && plain(*f) && !f->src.empty()) ? f : nullptr;
  }

  // A VGPR value's origin through v_mov_b32 copies.
  [[nodiscard]] Term vorigin(Value v) const {
    const Inst* in = nullptr;
    if (const auto* f = vmov(v, in))
      if (const auto t = vterm(*in, f->src.front())) return *t;
    return origin(v);
  }

  // The address `lo` and `hi` hold, plus `extra` (an instruction's immediate
  // and offset register).
  [[nodiscard]] Traced<Address> address(Term lo, Term hi_in, const Sum& extra) const {
    // The high half as the lanes that read through the address hold it, where
    // that is a constant or what a register held on entry (the code clears a
    // table address's high half inside a branch and uses the address after
    // the join).
    Term hi = hi_in;
    if (const Term l = live(hi_in); l.is_const || at(inputs_, l.n)) hi = l;
    const Sum s = sum(lo);
    if (s.dynamic && extra.dynamic) return std::unexpected("an address with two computed terms");
    if (!s.base) return std::unexpected(why_no_base(s.dynamic));
    const Value base = *s.base;
    if (const Inst* pc = getpc(base)) {
      // A table in the code: the base is the next instruction's offset.
      const std::optional<Value> high = pc->writes.size() > 1 ? std::optional(pc->writes[1].second) : std::nullopt;
      if (!high_half(hi, high) && !(high && carried(hi, *high)))
        return std::unexpected("an address with an untracked high half");
      // A join of paths into tables in the code is the byte in the code
      // already: each path's s_getpc_b64 counts as its own offset.
      const bool joined = s.dynamic && code_join(*s.dynamic);
      const u32 first = joined ? 0 : static_cast<u32>(pc->machine.offset) + 4;
      return Address{kCode, first + s.offset + extra.offset, s.dynamic ? s.dynamic : extra.dynamic};
    }
    const auto reg = at(inputs_, base.id);
    if (!reg) return std::unexpected("an address not from a root parameter");
    const auto found = param_of(*reg);
    if (!found) return std::unexpected("an address not from a root parameter");
    const usize param = found->first;
    std::optional<Value> high;
    switch (layout_[param].root) {
      case RootType::Table:
      case RootType::ResourceHeap:
      case RootType::SamplerHeap: break;
      case RootType::Descriptor: {
        const Reg high_reg = sreg(user_sgpr(stage_, layout_[param].user_data), 1);
        const auto input = std::find_if(p_.inputs.begin(), p_.inputs.end(),
                                        [&](const std::pair<Reg, Value>& in) { return in.first == high_reg; });
        if (input == p_.inputs.end()) return std::unexpected("a root descriptor without its high half");
        high = input->second;
        break;
      }
      default: return std::unexpected("an address from a root parameter that is no address");
    }
    // shortcut: with a computed term, a high half that adds anything to the
    // base's is taken as the carry of that term (offsets below 4 GB).
    const std::optional<Value> dynamic = s.dynamic ? s.dynamic : extra.dynamic;
    if (!high_half(hi, high) && !(dynamic && high && carried(hi, *high)))
      return std::unexpected("an address with an untracked high half");
    return Address{param, s.offset + extra.offset, dynamic};
  }

  // `hi` is `high` (0 for a table), possibly plus a carry.
  [[nodiscard]] bool high_half(Term hi, std::optional<Value> high) const {
    const Term want = high ? Term::val(*high) : Term::konst(0);
    if (hi == want) return true;
    if (hi.is_const) return false;
    const auto s = sop2(hi.value(), {"s_addc_u32"});
    if (!s) return false;
    const Term a = s->second[0], b = s->second[1];
    return (a == want && b == Term::konst(0)) || (b == want && a == Term::konst(0));
  }

  // Whether one of the first two sources of the v_add_co_ci_u32 writing `x` satisfies `is`.
  template <class F>
  [[nodiscard]] bool carry_add(Value x, F&& is) const {
    const Inst* in = def(x);
    if (!in) return false;
    const auto* f = std::get_if<gfx10::Valu>(&in->fields);
    if (!f || in->name() != "v_add_co_ci_u32") return false;
    for (usize k = 0; k < std::min<usize>(2, f->src.size()); ++k) {
      const auto t = vterm(*in, f->src[k]);
      if (t && is(*t)) return true;
    }
    return false;
  }

  // `hi` adds something (with carry) to `high`: s_addc_u32 or
  // v_add_co_ci_u32 with `high` as an operand.
  [[nodiscard]] bool carried(Term hi, Value high) const {
    if (hi.is_const) return false;
    const Value v = hi.value();
    if (v == high) return true;
    // A join (code_join): every path carries into the table's high half.
    if (const auto phi = at(phis_, v.id)) {
      // A path may carry into another table's high half (code_join).
      const auto high_of = [&](Term t) { return is_high(t, high) || code_high(t); };
      for (const Value a : phi_args(*phi)) {
        const Term t = vorigin(a);
        if (t == Term::val(v) || high_of(t)) continue;
        if (t.is_const) return false;
        // Computed in VGPRs and taken from the first lane.
        Value x = t.value();
        if (const auto lane = first_lane(x)) {
          const Term y = vorigin(*lane);
          if (y.is_const) return false;
          x = y.value();
        }
        if (!carry_add(x, high_of)) return false;
      }
      return true;
    }
    if (const auto lane = first_lane(v)) return carried(vorigin(*lane), high);
    if (const auto s = sop2(v, {"s_addc_u32"})) return carried(s->second[0], high) || carried(s->second[1], high);
    return carry_add(v, [&](Term t) { return carried(t, high); });
  }

  // Whether one of the terms of the additions that compute `v` is an s_getpc_b64 result.
  [[nodiscard]] bool pc_leaf(Value v) const {
    if (const auto s = sop2(v, {"s_add_u32", "s_add_i32"})) {
      for (const Term t : s->second)
        if (t.is_value() && pc_leaf(t.value())) return true;
      return false;
    }
    const Inst* in = def(v);
    return in && in->name() == "s_getpc_b64";
  }

  [[nodiscard]] Why why_no_base(std::optional<Value> dynamic) const {
    if (!dynamic) return "a constant address";
    const Value v = *dynamic;
    if (at(inputs_, v.id)) return "an address in an SGPR that is no root parameter";
    if (pc_leaf(v)) return "an address relative to the program counter";
    const Inst* in = def(v);
    if (!in) return "an address from a phi";
    if (in->name().starts_with("s_load_")) return "an address loaded from memory";
    return "an address not from a root parameter";
  }

  // The source of a descriptor's words; `joins` are the phi blocks being
  // resolved, `known` holds in every lane that reads them.
  [[nodiscard]] Traced<Source> classify(const std::vector<Term>& words, std::vector<usize>& joins,
                                        Known& known) const {
    {
      auto source = joined_phi(words, joins, known);
      if (!source) return std::unexpected(source.error());
      if (*source) return std::move(**source);
    }
    {
      auto source = select(words, joins, known);
      if (!source) return std::unexpected(source.error());
      if (*source) return std::move(**source);
    }
    const auto read = [&](const Term& w) { return w.is_value() ? first_lane_source(w.value()) : std::nullopt; };
    std::vector<Term> lanes;
    bool some = false;
    for (const Term& w : words) {
      const auto v = read(w);
      if (v) {
        some = true;
        lanes.push_back(Term::val(*v));
      }
    }
    if (lanes.size() == words.size()) {
      // One descriptor the code keeps per lane: the lanes agree.
      if (auto source = lane_copies(words)) return std::move(*source);
      // Read from the first active lane, as a waterfall loop does: the dwords
      // each lane holds.
      return per_lane(lanes, joins, known);
    }
    if (some) return std::unexpected("a descriptor partly read from the first lane");
    if (std::all_of(words.begin(), words.end(), [](const Term& w) { return w.is_const; })) {
      std::vector<u32> consts;
      for (const Term& w : words) consts.push_back(w.n);
      return Source::fixed(std::move(consts));
    }
    if (auto source = loaded(words)) return std::move(*source);
    if (words.size() == 4 && words[2].is_const && words[3].is_const) {
      Term hi = words[1];
      u32 bits = 0;
      while (hi.is_value()) {
        const auto more = set_bits(hi.value());
        if (!more) break;
        hi = more->first;
        bits |= more->second;
      }
      const auto a = address(words[0], hi, Sum{});
      if (!a) return std::unexpected(a.error());
      return Source::built(*a, bits, {words[2].n, words[3].n});
    }
    for (const Term& w : words) {
      if (w.is_const) continue;
      const Inst* in = def(w.value());
      if (in && in->name().starts_with("s_load_")) return std::unexpected("a descriptor changed after loading");
    }
    return std::unexpected("a descriptor neither loaded nor built");
  }

  // The conditions of the edge `j` (from `q`) into `block`, added to `known`.
  void push_edge(const Structured& lanes, usize block, usize q, Known& known) const {
    known.emplace_back(reach(q), true);
    const LaneExit& x = at(lanes.exits, q);
    if (x.kind == LaneExit::Branch && x.taken != x.not_taken) known.emplace_back(x.when, x.taken == block);
  }

  // Whether a predecessor of `block` comes at or after it in reverse postorder.
  [[nodiscard]] bool loop_header(usize block) const {
    for (const usize q : p_.blocks[block].preds)
      if (at(rpo_, q) >= at(rpo_, block)) return true;
    return false;
  }

  // The one edge into the join `block` that lanes satisfying `known` can have
  // taken, if the lanes' paths (Structured) rule out every other: the console
  // compiler loads a descriptor (or clears an address's high half) inside a
  // branch that skips code when no lane is left for it, and uses it after the
  // join, where only lanes that ran the branch are left (the registers'
  // values from before the branch, which the join also sees, are what a wave
  // with no such lane holds). None at loop headers and without the lanes' paths.
  [[nodiscard]] std::optional<usize> only_edge(usize block, Known& known) const {
    if (!lanes_) return std::nullopt;
    const auto& preds = p_.blocks[block].preds;
    if (preds.size() < 2 || loop_header(block)) return std::nullopt;
    std::optional<usize> only;
    for (usize j = 0; j < preds.size(); ++j) {
      const usize n = known.size();
      push_edge(*lanes_, block, preds[j], known);
      const bool possible = meet(*lanes_, known);
      known.resize(n);
      if (possible) {
        if (only) return std::nullopt;
        only = j;
      }
    }
    return only;
  }

  // Whether lowering can make a handle for `source` in any block: its heap
  // index comes from root parameters and constants alone (a table offset the
  // code computes exists only where the load is).
  [[nodiscard]] bool anywhere(const Source& source) const {
    switch (source.kind) {
      case Source::Constant: return true;
      case Source::Built: return !source.address.dynamic;
      case Source::Loaded: {
        const Inst& in = inst_at(source.load);
        const auto* f = std::get_if<gf::Smem>(&in.fields);
        if (!f) return false;
        const auto a = smem_address(in, f->base, f->offset, f->soffset);
        return a && !a->dynamic;
      }
      default: return false;
    }
  }

  // `t` as the lanes that reach the access being traced hold it: through
  // joins they can have entered by one edge only (only_edge).
  [[nodiscard]] Term live(Term t) const {
    if (!at_ || !lanes_) return t;
    Known known{{reach(*at_), true}};
    for (usize round = 0; round < kMaxJoins; ++round) {
      if (t.is_const) break;
      const auto phi = at(phis_, t.n);
      if (!phi) break;
      const auto j = only_edge(phi->first, known);
      if (!j) break;
      t = origin(phi_arg(phi->first, phi->second, *j));
    }
    return t;
  }

  [[nodiscard]] std::optional<Site> phi_of(const Term& w) const {
    return w.is_value() ? at(phis_, w.n) : std::nullopt;
  }

  // The block whose phis join `words`; an error where they are joined in
  // several blocks; none without a phi.
  [[nodiscard]] Traced<std::optional<usize>> join_of(const std::vector<Term>& words) const {
    std::optional<usize> block;
    for (const Term& w : words)
      if (const auto f = phi_of(w)) {
        block = f->first;
        break;
      }
    if (!block) return std::optional<usize>();
    for (const Term& w : words)
      if (const auto f = phi_of(w); f && f->first != *block)
        return std::unexpected("a descriptor joined in several blocks");
    return block;
  }

  // Words that phis of one block join, traced per predecessor (words defined
  // before the join hold on every edge).
  [[nodiscard]] Traced<std::optional<Source>> joined_phi(const std::vector<Term>& words, std::vector<usize>& joins,
                                                 Known& known) const {
    const auto joined = join_of(words);
    if (!joined) return std::unexpected(joined.error());
    if (!*joined) return std::optional<Source>();
    const usize block = **joined;
    if (contains(joins, block)) return std::unexpected("a descriptor that changes in a loop");
    // Each level multiplies the sources by the predecessor count.
    if (joins.size() >= kMaxJoins) return std::unexpected("a descriptor joined too often");
    joins.push_back(block);
    const auto edge = [&](usize j) {
      std::vector<Term> out;
      for (const Term& w : words) {
        const auto f = phi_of(w);
        out.push_back(f ? origin(phi_arg(block, f->second, j)) : w);
      }
      return out;
    };
    Source all;
    all.kind = Source::Phi;
    all.block = block;
    std::optional<Why> failed;
    for (usize j = 0; j < p_.blocks[block].preds.size(); ++j) {
      auto arg = classify(edge(j), joins, known);
      if (!arg) {
        failed = arg.error();
        break;
      }
      all.args.push_back(std::move(*arg));
    }
    Traced<std::optional<Source>> source = std::optional<Source>();
    if (!failed) {
      source = std::optional(std::move(all));
    } else {
      // An edge holds no descriptor. With only one edge the lanes that read
      // the descriptor can have come by, it is what the registers hold on
      // that one (a wave that took another edge has no lane left that reads
      // it), if that can be named where it is read.
      auto only = only_edge(block, known);
      if (!only) only = only_edge_in_exec(block, known);
      source = std::unexpected(*failed);
      if (only) {
        auto one = classify(edge(*only), joins, known);
        if (one && anywhere(*one)) source = std::optional(std::move(*one));
      }
    }
    joins.pop_back();
    return source;
  }

  // only_edge for the lanes that are also in EXEC at the access being traced:
  // asked only where the lanes that reach the access can have come by several
  // edges. A lane that walks the code with its EXEC bit clear reads no
  // descriptor. In a form of a program without its early-outs every lane
  // reaches every access, and what tells the lanes that ran a branch from
  // those whose wave skipped it is EXEC alone.
  [[nodiscard]] std::optional<usize> only_edge_in_exec(usize block, Known& known) const {
    if (!exec_) return std::nullopt;
    const usize n = known.size();
    known.emplace_back(*exec_, true);
    const auto only = only_edge(block, known);
    known.resize(n);
    return only;
  }

  // What picks a dword: the SCC or lane mask read, the dword where it is
  // set, then where it is clear.
  struct Pick {
    Value by;
    Term set, clear;
  };

  // `words` with each picked dword replaced by one side's.
  [[nodiscard]] static std::vector<Term> side(const std::vector<Term>& words,
                                              const std::vector<std::optional<Pick>>& picks, bool set) {
    std::vector<Term> out;
    for (usize k = 0; k < words.size(); ++k)
      out.push_back(picks[k] ? (set ? picks[k]->set : picks[k]->clear) : words[k]);
    return out;
  }

  // Words that s_cselect (or s_cmov) picks by one SCC value, traced per
  // outcome (other words are the same for both).
  [[nodiscard]] Traced<std::optional<Source>> select(const std::vector<Term>& words, std::vector<usize>& joins,
                                                    Known& known) const {
    std::vector<std::optional<Pick>> picks;
    for (const Term& w : words) picks.push_back(w.is_value() ? picked(w.value()) : std::nullopt);
    std::optional<Value> scc;
    for (const auto& pick : picks)
      if (pick) {
        scc = pick->by;
        break;
      }
    if (!scc) return std::optional<Source>();
    for (const auto& pick : picks)
      if (pick && pick->by != *scc) return std::unexpected("a descriptor chosen by several conditions");
    // Each level doubles the sources; selects count like joins.
    if (joins.size() >= kMaxJoins) return std::unexpected("a descriptor joined too often");
    joins.push_back(kSelect);
    Source all;
    all.kind = Source::Select;
    all.value = *scc;
    std::optional<Why> failed;
    for (const bool set : {true, false}) {
      auto arg = classify(side(words, picks, set), joins, known);
      if (!arg) {
        failed = arg.error();
        break;
      }
      all.args.push_back(std::move(*arg));
    }
    joins.pop_back();
    if (failed) return std::unexpected(*failed);
    return std::optional(std::move(all));
  }

  // For `v` written by s_cselect_b32/_b64 or s_cmov_b32/_b64: the SCC it
  // reads and the dword it is when SCC is set, then clear.
  [[nodiscard]] std::optional<Pick> picked(Value v) const {
    const Inst* in = def(v);
    if (!in) return std::nullopt;
    const auto* f = std::get_if<gf::Sop>(&in->fields);
    if (!f) return std::nullopt;
    usize k = 0;
    while (k < in->writes.size() && in->writes[k].second != v) ++k;
    if (k == in->writes.size()) return std::nullopt;
    const u8 k8 = static_cast<u8>(k);
    const std::string_view name = in->name();
    bool wide = false;
    if (name == "s_cselect_b32" || name == "s_cmov_b32") wide = false;
    else if (name == "s_cselect_b64" || name == "s_cmov_b64") wide = true;
    else return std::nullopt;
    // A dword of a 32- or 64-bit operand: 64-bit inline integers are
    // sign-extended; 64-bit literals and float constants are not followed.
    const auto dword = [&](const Operand& op) -> std::optional<Term> {
      switch (op.kind) {
        case Operand::Scalar: {
          if (op.code == kNull) return Term::konst(0);
          const auto r = in->read(sreg(op.code, k8));
          return r ? std::optional(origin(*r)) : std::nullopt;
        }
        case Operand::Const: {
          if (!wide) {
            const auto c = inline_constant(op.code);
            return c ? std::optional(Term::konst(*c)) : std::nullopt;
          }
          if (op.code < 128 || op.code > 208) return std::nullopt;
          const auto c = wide_inline(op.code, k8);
          return c ? std::optional(Term::konst(*c)) : std::nullopt;
        }
        case Operand::Literal: return wide ? std::nullopt : std::optional(Term::konst(op.literal));
        default: return std::nullopt;
      }
    };
    if (f->src.empty()) return std::nullopt;
    const auto set = dword(f->src[0]);
    if (!set) return std::nullopt;
    std::optional<Term> clear;
    if (name.starts_with("s_cmov")) {
      if (!f->dst) return std::nullopt;
      clear = dword(*f->dst);
    } else {
      if (f->src.size() < 2) return std::nullopt;
      clear = dword(f->src[1]);
    }
    if (!clear) return std::nullopt;
    const auto scc = in->read(Reg::scc());
    if (!scc) return std::nullopt;
    return Pick{*scc, *set, *clear};
  }

  // `v` as some other dword with constant bits set.
  [[nodiscard]] std::optional<std::pair<Term, u32>> set_bits(Value v) const {
    if (const auto s = sop2(v, {"s_or_b32"})) {
      const Term a = s->second[0], b = s->second[1];
      if (b.is_const) return std::pair{a, b.n};
      if (a.is_const) return std::pair{b, a.n};
    }
    const Inst* in = def(v);
    if (!in) return std::nullopt;
    const auto* f = std::get_if<gf::Sop>(&in->fields);
    if (!f || !f->dst || !is_scalar(*f->dst)) return std::nullopt;
    if (f->src.empty()) return std::nullopt;
    const auto bit = term(*in, f->src.front());
    if (!bit) return std::nullopt;
    if (in->name() != "s_bitset1_b32" || !bit->is_const) return std::nullopt;
    const auto old = in->read(sreg(f->dst->code));
    if (!old) return std::nullopt;
    return std::pair{origin(*old), u32{1} << (bit->n & 31)};
  }

  // For a v_readfirstlane_b32 result: the VGPR value it reads.
  [[nodiscard]] std::optional<Value> first_lane_source(Value v) const {
    const Inst* in = def(v);
    if (!in) return std::nullopt;
    const auto* f = std::get_if<gfx10::Valu>(&in->fields);
    if (!f) return std::nullopt;
    if (in->name() != "v_readfirstlane_b32" || f->sdwa || f->dpp) return std::nullopt;
    if (f->src.empty() || !is_vector(f->src.front())) return std::nullopt;
    return in->read(vreg(f->src.front().code));
  }

  // `t` through VGPR copies (of VGPRs or of scalars) and copies.
  [[nodiscard]] Term lane_term(Term t) const {
    for (usize round = 0; round < kMaxJoins * 2; ++round) {
      if (t.is_const) break;
      const Term next = vorigin(t.value());
      if (next == t) break;
      t = next;
    }
    return t;
  }

  // Whether `t` is a value each lane holds its own of (one in VGPRs).
  [[nodiscard]] bool varies(Term t) const {
    if (t.is_const) return false;
    const Value v = t.value();
    if (const auto reg = at(inputs_, v.id)) return reg->is_v();
    if (const auto phi = at(phis_, v.id)) {
      if (phi->first < p_.blocks.size() && phi->second < p_.blocks[phi->first].phis.size())
        return p_.blocks[phi->first].phis[phi->second].reg.is_v();
      bad_ = true;
      return false;
    }
    const Inst* in = def(v);
    if (!in) return false;
    for (const auto& w : in->writes)
      if (w.second == v) return w.first.is_v();
    return false;
  }

  // lane_term, where every lane in `known` runs each VGPR copy it follows.
  [[nodiscard]] Traced<Term> lane_value(Term t, const Known& known) const {
    for (usize round = 0; round < kMaxJoins * 2; ++round) {
      if (t.is_const) break;
      const Value v = t.value();
      const Term next = vstep(v);
      if (next == t) break;
      if (varies(t))
        if (const auto site = at(defs_, v.id))
          if (const auto why = runs(*site, known)) return std::unexpected(*why);
      t = next;
    }
    return t;
  }

  // One copy of vorigin: what the v_mov_b32 writing `v` reads, or `v`'s origin.
  [[nodiscard]] Term vstep(Value v) const {
    const Inst* in = nullptr;
    if (const auto* f = vmov(v, in))
      if (const auto t = raw(*in, f->src.front())) return *t;
    return origin(v);
  }

  // A VALU operand as `inst` reads it: a VGPR's value itself, other operands' origins.
  [[nodiscard]] std::optional<Term> raw(const Inst& inst, const Operand& op) const {
    if (is_vector(op)) {
      const auto v = inst.read(vreg(op.code));
      return v ? std::optional(Term::val(*v)) : std::nullopt;
    }
    return term(inst, op);
  }

  // Why not, unless every lane in `known` that reaches the vector instruction
  // at `site` runs it: one with its EXEC bit clear there keeps what the
  // registers held before.
  [[nodiscard]] std::optional<Why> runs(Site site, const Known& known) const {
    if (!lanes_) return std::nullopt;
    const auto& guards = lanes_->guards;
    if (site.first >= guards.size() || site.second >= guards[site.first].size()) return std::nullopt;
    const auto guard = guards[site.first][site.second];
    if (!guard) return std::nullopt;
    Known skips = known;
    skips.emplace_back(reach(site.first), true);
    skips.emplace_back(*guard, false);
    if (meet(*lanes_, skips)) return "a per-lane descriptor written where some lanes may keep the old one";
    return std::nullopt;
  }

  // The source of descriptor dwords each lane holds its own of (a waterfall
  // loop reads them from the first active lane): the same in every lane,
  // loaded per lane from memory a heap address points to, or picked per lane
  // between such sources, by a lane mask or by the path the lane took.
  // `known` holds in every lane that accesses them.
  [[nodiscard]] Traced<Source> per_lane(const std::vector<Term>& from, std::vector<usize>& joins,
                                        Known& known) const {
    std::vector<Term> words;
    for (const Term& w : from) {
      const auto t = lane_value(w, known);
      if (!t) return std::unexpected(t.error());
      words.push_back(*t);
    }
    std::optional<Term> lane;
    for (const Term& w : words)
      if (varies(w)) {
        lane = w;
        break;
      }
    if (!lane) return classify(words, joins, known);
    {
      auto source = fetched(words, known);
      if (!source) return std::unexpected(source.error());
      if (*source) return std::move(**source);
    }
    {
      auto source = lane_select(words, joins, known);
      if (!source) return std::unexpected(source.error());
      if (*source) return std::move(**source);
    }
    {
      auto source = lane_phi(words, joins, known);
      if (!source) return std::unexpected(source.error());
      if (*source) return std::move(**source);
    }
    const Value v = lane->value();
    if (at(inputs_, v.id)) return std::unexpected("a descriptor read from the first lane of an input VGPR");
    const Inst* in = def(v);
    if (!in) return std::unexpected("a descriptor read from the first lane of a phi");
    const std::string_view n = in->name();
    if (n.starts_with("ds_read")) return std::unexpected("a descriptor read from the first lane of an LDS read");
    if (n.starts_with("buffer_load"))
      return std::unexpected("a descriptor read from the first lane of a buffer load");
    if (n.starts_with("global_load") || n.starts_with("flat_load"))
      return std::unexpected("a descriptor read from the first lane of a partial or mixed load");
    return std::unexpected("a descriptor read from the first lane of computed VGPRs");
  }

  // Dwords of global_load_dword* that line up: `first..` of one load, then
  // the bytes that follow (an image descriptor takes two global_load_dwordx4).
  [[nodiscard]] Traced<std::optional<Source>> fetched(const std::vector<Term>& words, const Known& known) const {
    std::vector<std::pair<Site, usize>> sites;
    for (const Term& w : words) {
      if (w.is_const) return std::optional<Source>();
      const Value v = w.value();
      const auto site = at(defs_, v.id);
      if (!site) return std::optional<Source>();
      const Inst& in = inst_at(*site);
      if (!in.name().starts_with("global_load_dword")) return std::optional<Source>();
      usize k = 0;
      bool found = false;
      for (const auto& wr : in.writes) {
        if (!wr.first.is_v()) continue;
        if (wr.second == v) {
          found = true;
          break;
        }
        ++k;
      }
      if (!found) return std::optional<Source>();
      sites.emplace_back(*site, k);
    }
    if (sites.empty()) {
      bad_ = true;
      return std::optional<Source>();
    }
    const auto address_of = [&](Site site) -> Traced<Address> {
      const Inst& in = inst_at(site);
      const auto* f = std::get_if<gf::Flat>(&in.fields);
      if (!f) return std::unexpected("a global load");
      return flat_address(in, f->addr, f->saddr, f->offset);
    };
    const auto [load, first] = sites[0];
    const auto a0 = address_of(load);
    if (!a0) return std::unexpected(a0.error());
    for (usize k = 0; k < sites.size(); ++k) {
      const auto [site, dword] = sites[k];
      if (const auto why = runs(site, known)) return std::unexpected(*why);
      const auto a = address_of(site);
      if (!a) return std::unexpected(a.error());
      const u32 want = a0->offset + 4 * static_cast<u32>(first + k);
      if (a->param != a0->param || a->dynamic != a0->dynamic || a->offset + 4 * static_cast<u32>(dword) != want)
        return std::unexpected("a descriptor read from the first lane of loads that do not line up");
    }
    return std::optional(Source::fetched(load, static_cast<u8>(first)));
  }

  // Words that v_cndmask_b32 picks by one lane mask, traced per outcome
  // (other words are the same for both).
  [[nodiscard]] Traced<std::optional<Source>> lane_select(const std::vector<Term>& words, std::vector<usize>& joins,
                                                         Known& known) const {
    std::vector<std::optional<Pick>> picks;
    for (const Term& w : words) picks.push_back(w.is_value() ? lane_picked(w.value()) : std::nullopt);
    std::optional<Value> mask;
    for (const auto& pick : picks)
      if (pick) {
        mask = pick->by;
        break;
      }
    if (!mask) return std::optional<Source>();
    for (const auto& pick : picks)
      if (pick && pick->by != *mask) return std::unexpected("a descriptor chosen per lane by several masks");
    for (usize k = 0; k < words.size(); ++k) {
      if (!words[k].is_value() || !picks[k]) continue;
      if (const auto site = at(defs_, words[k].n))
        if (const auto why = runs(*site, known)) return std::unexpected(*why);
    }
    if (joins.size() >= kMaxJoins) return std::unexpected("a descriptor joined too often");
    joins.push_back(kSelect);
    // Each side holds where the lane's bit of the mask is set, or clear.
    std::optional<Bool> bit;
    if (lanes_)
      if (const auto it = lanes_->masks.find(*mask); it != lanes_->masks.end()) bit = it->second;
    Source all;
    all.kind = Source::Lanes;
    all.value = *mask;
    std::optional<Why> failed;
    for (const bool set : {true, false}) {
      const usize n = known.size();
      if (bit) known.emplace_back(*bit, set);
      auto arg = per_lane(side(words, picks, set), joins, known);
      known.resize(n);
      if (!arg) {
        failed = arg.error();
        break;
      }
      all.args.push_back(std::move(*arg));
    }
    joins.pop_back();
    if (failed) return std::unexpected(*failed);
    return std::optional(std::move(all));
  }

  // For `v` written by a plain v_cndmask_b32: the low dword of the lane mask
  // it reads, and the dword it is where the lane's bit is set (src1), then
  // clear (src0).
  [[nodiscard]] std::optional<Pick> lane_picked(Value v) const {
    const Inst* in = def(v);
    if (!in) return std::nullopt;
    const auto* f = std::get_if<gfx10::Valu>(&in->fields);
    if (!f || !f->dst || !is_vector(*f->dst)) return std::nullopt;
    if (in->name() != "v_cndmask_b32" || in->write(vreg(f->dst->code)) != std::optional(v) || !plain(*f) ||
        f->clamp || f->omod != 0)
      return std::nullopt;
    if (f->src.size() != 3 || !is_scalar(f->src[2])) return std::nullopt;
    const auto mask = in->read(sreg(f->src[2].code));
    if (!mask) return std::nullopt;
    const auto set = raw(*in, f->src[1]);
    if (!set) return std::nullopt;
    const auto clear = raw(*in, f->src[0]);
    if (!clear) return std::nullopt;
    return Pick{*mask, *set, *clear};
  }

  // Per-lane words that phis of one block join, as an if/else on a per-lane
  // condition leaves them: traced on each edge into the block that lanes in
  // `known` can take (other words hold on every edge). Lanes take their own
  // paths (Structured), so each gets the value of the edge it came by; an
  // edge they cannot take is none (a flow block's phi joins an arm's dwords
  // with what lanes that skipped the arm held before, which only they read).
  [[nodiscard]] Traced<std::optional<Source>> lane_phi(const std::vector<Term>& words, std::vector<usize>& joins,
                                                      Known& known) const {
    const auto joined = join_of(words);
    if (!joined) return std::unexpected(joined.error());
    if (!*joined) return std::optional<Source>();
    const usize block = **joined;
    if (contains(joins, block)) return std::unexpected("a descriptor that changes in a loop");
    const auto& preds = p_.blocks[block].preds;
    // shortcut: what a lane holds after some passes is not traced.
    if (loop_header(block))
      return std::unexpected("a descriptor read from the first lane of a phi at a loop header");
    if (!lanes_)
      return std::unexpected("a descriptor read from the first lane of a phi, without the lanes' paths");
    // The other words must be there before the join: defined in a block that
    // dominates it, which (both dominating the access) is one the join does
    // not reach.
    for (const Term& w : words) {
      if (w.is_const || phi_of(w)) continue;
      const auto d = at(defs_, w.n);
      if (d && (d->first == block || reaches(block, d->first)))
        return std::unexpected("a descriptor partly joined by control flow");
    }
    if (joins.size() >= kMaxJoins) return std::unexpected("a descriptor joined too often");
    joins.push_back(block);
    Source all;
    all.kind = Source::LanePhi;
    all.block = block;
    for (usize j = 0; j < preds.size(); ++j) {
      const usize n = known.size();
      push_edge(*lanes_, block, preds[j], known);
      Traced<std::optional<Source>> arg = std::optional<Source>();
      if (meet(*lanes_, known)) {
        std::vector<Term> edge;
        for (const Term& w : words) {
          const auto f = phi_of(w);
          edge.push_back(f ? Term::val(phi_arg(block, f->second, j)) : w);
        }
        auto one = per_lane(edge, joins, known);
        if (one) arg = std::optional(std::move(*one));
        else arg = std::unexpected(one.error());
      }
      known.resize(n);
      if (!arg) {
        joins.pop_back();
        return std::unexpected(arg.error());
      }
      all.lane_args.push_back(std::move(*arg));
    }
    joins.pop_back();
    return std::optional(std::move(all));
  }

  // Whether a path leads from block `from` to block `to` (to `from` itself
  // only through a back edge).
  [[nodiscard]] bool reaches(usize from, usize to) const {
    std::vector<bool> seen(p_.blocks.size(), false);
    std::vector<usize> stack = p_.blocks[from].exit.successors();
    while (!stack.empty()) {
      const usize x = stack.back();
      stack.pop_back();
      if (x == to) return true;
      if (x >= seen.size()) {
        bad_ = true;
        return false;
      }
      if (seen[x]) continue;
      seen[x] = true;
      const auto next = p_.blocks[x].exit.successors();
      stack.insert(stack.end(), next.begin(), next.end());
    }
    return false;
  }

  // Consecutive dwords of one scalar load.
  [[nodiscard]] std::optional<Source> loaded(const std::vector<Term>& words) const {
    if (words.empty()) {
      bad_ = true;
      return std::nullopt;
    }
    if (words[0].is_const) return std::nullopt;
    const Value v0 = words[0].value();
    const auto load = at(defs_, v0.id);
    if (!load) return std::nullopt;
    const Inst& in = inst_at(*load);
    if (!in.name().starts_with("s_load_")) return std::nullopt;
    usize first = 0;
    while (first < in.writes.size() && in.writes[first].second != v0) ++first;
    if (first == in.writes.size()) return std::nullopt;
    for (usize k = 0; k < words.size(); ++k)
      if (first + k >= in.writes.size() || words[k] != Term::val(in.writes[first + k].second)) return std::nullopt;
    return Source::loaded(*load, static_cast<u8>(first));
  }

  // A descriptor the code keeps per lane: every dword of `words` is the first
  // lane (v_readfirstlane_b32) of a VGPR that v_mov_b32 filled from SGPRs.
  // The console compiler does this to a descriptor loaded on both sides of a
  // per-lane branch: the join is per lane, so it lives in VGPRs, and the
  // instruction that needs it in SGPRs runs in a loop over the distinct
  // values (the first lane's, the lanes holding the same, then the rest).
  // When every scalar those moves copy is the same dword of loads from one
  // constant address, the lanes agree and the descriptor is any of those loads.
  //
  // shortcut: what else the VGPRs held (numbers, on paths or in lanes that
  // never read them as a descriptor) is ignored, and a move is taken to leave
  // either its source or what a move before it wrote; a descriptor read per
  // lane from memory (global_load_*) refuses.
  [[nodiscard]] std::optional<Source> lane_copies(const std::vector<Term>& words) const {
    std::vector<Site> loads;
    std::optional<usize> first;
    for (usize k = 0; k < words.size(); ++k) {
      if (words[k].is_const) return std::nullopt;
      const auto lane = first_lane(words[k].value());
      if (!lane) return std::nullopt;
      std::vector<Term> copies;
      if (!scalar_copies(*lane, copies)) return std::nullopt;
      bool found = false;
      for (const Term c : copies) {
        if (c.is_const) continue;
        const auto site = at(defs_, c.n);
        if (!site) continue;
        const Inst& load = inst_at(*site);
        if (!load.name().starts_with("s_load_")) continue;
        // Dword k of the operand is dword `first + k` of each load.
        usize dword = 0;
        while (dword < load.writes.size() && load.writes[dword].second != c.value()) ++dword;
        if (dword == load.writes.size() || dword < k) return std::nullopt;
        const usize f = dword - k;
        if (!first) first = f;
        if (*first != f) return std::nullopt;
        if (!contains(loads, *site)) loads.push_back(*site);
        found = true;
      }
      if (!found) return std::nullopt;
    }
    const auto address_of = [&](Site site) -> std::optional<Address> {
      const Inst& in = inst_at(site);
      const auto* f = std::get_if<gf::Smem>(&in.fields);
      if (!f) return std::nullopt;
      const auto a = smem_address(in, f->base, f->offset, f->soffset);
      return a ? std::optional(*a) : std::nullopt;
    };
    if (loads.empty()) return std::nullopt;
    const auto a = address_of(loads.front());
    if (!a || a->dynamic) return std::nullopt;
    for (const Site l : loads)
      if (address_of(l) != a) return std::nullopt;
    // The handle is made where the descriptor is used, from the load's
    // operands: take a load whose base is the root parameter's own SGPR.
    std::sort(loads.begin(), loads.end());
    const auto load = std::find_if(loads.begin(), loads.end(), [&](Site l) { return base_from_entry(l); });
    if (load == loads.end()) return std::nullopt;
    lane_copied_.insert(lane_copied_.end(), loads.begin(), loads.end());
    if (!first) return std::nullopt;
    return Source::loaded(*load, static_cast<u8>(*first));
  }

  // The scalars (as origins) that v_mov_b32 copies put in VGPR value `v`,
  // through joins, moves between VGPRs and per-lane selects; a move keeps
  // what it wrote over in the lanes it does not run. False if the VGPR may
  // hold something read per lane from memory.
  [[nodiscard]] bool scalar_copies(Value from, std::vector<Term>& out) const {
    std::vector<Value> seen, work{from};
    while (!work.empty()) {
      const Value v = work.back();
      work.pop_back();
      if (contains(seen, v)) continue;
      if (seen.size() == kMaxCopies) return false;
      seen.push_back(v);
      if (const auto phi = at(phis_, v.id)) {
        const auto& args = phi_args(*phi);
        work.insert(work.end(), args.begin(), args.end());
        continue;
      }
      // An entry value, or a number some instruction computed.
      const Inst* in = def(v);
      if (!in) continue;
      const std::string_view name = in->name();
      if (name.starts_with("global_load_")) return false;
      const auto* f = std::get_if<gfx10::Valu>(&in->fields);
      if (!f) continue;
      usize sources = 0;
      if (name == "v_mov_b32") sources = 1;
      else if (name == "v_cndmask_b32") sources = 2;
      else continue;
      if (!plain(*f)) continue;
      for (usize k = 0; k < std::min(sources, f->src.size()); ++k) {
        const Operand& op = f->src[k];
        if (is_vector(op)) {
          if (const auto r = in->read(vreg(op.code))) work.push_back(*r);
        } else if (is_scalar(op) && op.code != kNull) {
          if (const auto s = in->read(sreg(op.code))) out.push_back(origin(*s));
        }
      }
      // Lanes outside EXEC keep the old value.
      if (f->dst && is_vector(*f->dst))
        if (const auto r = in->read(vreg(f->dst->code))) work.push_back(*r);
    }
    return true;
  }

  // The load at `site` has a constant offset and takes its base from a root
  // parameter's SGPR through moves alone: a value that exists wherever the
  // descriptor is used.
  [[nodiscard]] bool base_from_entry(Site site) const {
    const Inst& in = inst_at(site);
    const auto* f = std::get_if<gf::Smem>(&in.fields);
    if (!f || !is_scalar(f->base) || !is_scalar(f->soffset) || f->soffset.code != kNull) return false;
    auto read = in.read(sreg(f->base.code));
    if (!read) return false;
    Value v = *read;
    for (;;) {
      if (at(inputs_, v.id)) return true;
      const Inst* d = def(v);
      if (!d) return false;
      usize k = 0;
      while (k < d->writes.size() && d->writes[k].second != v) ++k;
      if (k == d->writes.size()) return false;
      const auto moved = copy_source(*d, k);
      if (!moved || moved->is_const) return false;
      v = moved->value();
    }
  }

  // For v_readlane_b32 of a constant lane: the SGPR spilled to that lane,
  // found by following the VGPR's v_writelane_b32 writes.
  [[nodiscard]] std::optional<Moved> restored(const Inst& inst) const {
    const auto* f = std::get_if<gfx10::Valu>(&inst.fields);
    if (!f) return std::nullopt;
    if (inst.name() != "v_readlane_b32") return std::nullopt;
    if (f->src.size() != 2 || !is_vector(f->src[0])) return std::nullopt;
    const auto v = inst.read(vreg(f->src[0].code));
    if (!v) return std::nullopt;
    const auto lane = lane_of(f->src[1]);
    if (!lane) return std::nullopt;
    std::vector<Value> seen;
    const Spilled s = spilled(*v, *lane, seen);
    return s.failed ? std::nullopt : s.moved;
  }

  struct Spilled {
    bool failed = false;
    std::optional<Moved> moved;
  };

  // What lane `lane` of VGPR value `v` holds: nothing for a phi in `seen`
  // (already being resolved), failed if not a spilled SGPR.
  [[nodiscard]] Spilled spilled(Value v, u32 lane, std::vector<Value>& seen) const {
    constexpr Spilled kFailed{true, std::nullopt};
    if (const auto phi = at(phis_, v.id)) {
      if (contains(seen, v)) return {};
      seen.push_back(v);
      std::optional<Moved> found;
      for (const Value a : phi_args(*phi)) {
        const Spilled s = spilled(a, lane, seen);
        if (s.failed) return kFailed;
        if (s.moved) {
          if (found && *found != *s.moved) return kFailed;
          found = s.moved;
        }
      }
      return {false, found};
    }
    const Inst* in = def(v);
    if (!in) return kFailed;
    const auto* w = std::get_if<gfx10::Valu>(&in->fields);
    if (!w) return kFailed;
    if (!w->dst || !is_vector(*w->dst) || w->src.size() != 2) return kFailed;
    if (in->name() != "v_writelane_b32") return kFailed;
    const auto at_lane = lane_of(w->src[1]);
    if (!at_lane) return kFailed;
    if (*at_lane != lane) {
      const auto old = in->read(vreg(w->dst->code));
      if (!old) return kFailed;
      return spilled(*old, lane, seen);
    }
    const Operand& value = w->src[0];
    std::optional<Moved> moved;
    if (is_scalar(value) && value.code != kNull) {
      if (const auto s = in->read(sreg(value.code))) moved = Moved::val(*s);
    } else if (value.kind == Operand::Literal) {
      moved = Moved::konst(value.literal);
    } else if (value.kind == Operand::Const) {
      if (const auto c = inline_constant(value.code)) moved = Moved::konst(*c);
    }
    if (!moved) return kFailed;
    return {false, moved};
  }

  const Program& p_;
  std::span<const RootParam> layout_;
  HwStage stage_;
  const Structured* lanes_;
  // Defining instruction per value (phis and inputs have none).
  std::vector<std::optional<Site>> defs_;
  // Block and index of each phi value.
  std::vector<std::optional<Site>> phis_;
  // Register per input value.
  std::vector<std::optional<Reg>> inputs_;
  std::vector<Term> origin_;
  // Reverse-postorder index per block.
  std::vector<usize> rpo_;
  // See Resources::lane_copied.
  mutable std::vector<Site> lane_copied_;
  // While set, sum keeps the first-lane read of an index as the computed
  // term instead of what the lanes hold.
  mutable bool read_first_lane_ = false;
  // What the conditions asked of the lanes so far came down to: the proofs of
  // one program ask about the same blocks and masks again and again.
  mutable structure::Meets meets_;
  // The block of the access being traced (live).
  mutable std::optional<usize> at_;
  // The guard of the access whose descriptor is being traced, where it has
  // one: the lanes in EXEC there (only_edge_in_exec).
  mutable std::optional<Bool> exec_;
  mutable bool bad_ = false;
};

std::expected<Resources, ShaderError> track_in(const Tracer& t, const Program& p) {
  Resources out;
  for (const auto& [reg, v] : p.inputs)
    if (const auto param = t.param_of(reg)) out.params.push_back({v, param->first, param->second});
  // Group accesses in the same loop so a shared mask can select several
  // descriptors together.
  struct FirstLane {
    std::vector<usize> accesses;
    std::vector<Value> reads;
  };
  std::map<usize, FirstLane> first_lane_at;
  // The console compiler's waterfall reads the first lane's table offset and
  // loads that entry: accesses, offset reads and loads by block.
  struct Offsets {
    std::vector<usize> accesses;
    std::vector<Value> reads;
    std::vector<Site> loads;
  };
  std::map<usize, Offsets> offset_at;
  for (usize b = 0; b < p.blocks.size(); ++b) {
    const ir::Block& block = p.blocks[b];
    t.set_at(b);
    for (usize i = 0; i < block.insts.size(); ++i) {
      const Inst& inst = block.insts[i];
      const Site site{b, i};
      const auto fail = [&](Why what) { return std::unexpected(ShaderError::unsupported(inst.machine.offset, what)); };
      std::vector<Value> first_lane;
      std::vector<std::pair<Value, Site>> offset;
      const auto descriptor = [&](const Operand& op, Role role) -> std::optional<Why> {
        auto source = t.descriptor(inst, op, site);
        if (!source) return source.error();
        // A descriptor the code keeps per lane (lane_copies) is the same in
        // every lane: its loop is lowered as it stands and needs no proof.
        if (!t.kept_per_lane(inst, op))
          if (const auto words = t.first_lane_words(inst, op))
            first_lane.insert(first_lane.end(), words->begin(), words->end());
        if (source->kind == Source::Loaded) {
          const Site load = source->load;
          if (std::any_of(out.scalar.begin(), out.scalar.end(), [&](const auto& s) { return s.first == load; }))
            if (const auto v = t.first_lane_offset(load)) offset.emplace_back(*v, load);
        }
        out.descriptors.push_back(Descriptor{site, role, std::move(*source)});
        return std::nullopt;
      };
      const std::string_view name = inst.name();
      if (const auto* image = std::get_if<gf::Image>(&inst.fields)) {
        if (name.starts_with("image_bvh")) {
          // The ray and node test names no texture. A descriptor whose flag
          // dwords the code sets as numbers and whose type is a ray-tracing
          // structure is a range of title memory (the title: all of it, or
          // from one structure's address on), and the node's address is among
          // the operands; any other descriptor must be a resource of the host.
          const auto word = [&](u8 k) -> std::optional<u32> {
            const Operand& rsrc = image->rsrc;
            if (rsrc.kind != Operand::Scalar || k >= rsrc.dwords) return std::nullopt;
            const auto v = inst.read(Reg::s(static_cast<u8>(rsrc.code + k)));
            if (!v) return std::nullopt;
            const Term o = t.origin(*v);
            return o.is_const ? std::optional(o.n) : std::nullopt;
          };
          const auto word1 = word(1), word3 = word(3);
          if (word1 && word3 && *word3 >> 28 == kBvhDescriptorType) {
            out.bvh.emplace_back(site, BvhNodes{BvhNodes::Memory, *word1, *word3});
          } else {
            if (const auto why = descriptor(image->rsrc, Role::Resource)) return fail(*why);
            out.bvh.emplace_back(site, BvhNodes{BvhNodes::Resource, 0, 0});
          }
        } else {
          if (const auto why = descriptor(image->rsrc, Role::Resource)) return fail(*why);
          if (image->sampler)
            if (const auto why = descriptor(*image->sampler, Role::Sampler)) return fail(*why);
        }
      } else if (const auto* buffer = std::get_if<gf::Buffer>(&inst.fields)) {
        // Cache invalidations name a buffer's address space but do not read
        // its descriptor; the host has no cache to drop.
        if (!name.ends_with("_inv"))
          if (const auto why = descriptor(buffer->rsrc, Role::Resource)) return fail(*why);
      } else if (const auto* smem = std::get_if<gf::Smem>(&inst.fields)) {
        if (name.starts_with("s_buffer_")) {
          if (const auto why = descriptor(smem->base, Role::Resource)) return fail(*why);
        } else if (has(name, "_load_") || has(name, "_store_")) {
          auto address = t.smem_address(inst, smem->base, smem->offset, smem->soffset);
          if (!address) address = t.by_address(address.error());
          if (!address) return fail(address.error());
          out.scalar.emplace_back(site, *address);
        }
      } else if (const auto* flat = std::get_if<gf::Flat>(&inst.fields)) {
        if (name.starts_with("global_")) {
          auto address = t.flat_address(inst, flat->addr, flat->saddr, flat->offset);
          if (!address) address = t.by_address(address.error());
          if (!address) return fail(address.error());
          out.scalar.emplace_back(site, *address);
        }
      }
      if (!first_lane.empty()) {
        FirstLane& at = first_lane_at[b];
        at.accesses.push_back(i);
        at.reads.insert(at.reads.end(), first_lane.begin(), first_lane.end());
      }
      if (!offset.empty()) {
        Offsets& at = offset_at[b];
        at.accesses.push_back(i);
        for (const auto& [v, load] : offset) {
          at.reads.push_back(v);
          at.loads.push_back(load);
        }
      }
    }
  }
  // What follows traces no access of one block.
  t.set_at(std::nullopt);
  // The proof needs the per-lane form. Without it nothing is emitted, and its
  // failure is the one to report, so the reads stay unproven here.
  if (!t.has_lanes()) return out;
  const auto sorted = [](std::vector<Value>& reads) {
    std::sort(reads.begin(), reads.end());
    reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
  };
  for (auto& [block, at] : first_lane_at) {
    sorted(at.reads);
    const auto proof = t.waterfall(block, at.accesses, at.reads);
    if (!proof)
      return std::unexpected(
          ShaderError::unsupported(t.inst_at(Site{block, at.accesses[0]}).machine.offset, proof.error()));
    out.waterfall.compares.insert(out.waterfall.compares.end(), proof->compares.begin(), proof->compares.end());
    out.waterfall.reads.insert(out.waterfall.reads.end(), proof->reads.begin(), proof->reads.end());
  }
  // Unproven, an offset read stays the first lane's (one uniform entry),
  // which is what the hardware reads outside a waterfall loop.
  for (auto& [block, at] : offset_at) {
    sorted(at.reads);
    const auto proof = t.waterfall(block, at.accesses, at.reads);
    if (!proof) continue;
    out.waterfall.compares.insert(out.waterfall.compares.end(), proof->compares.begin(), proof->compares.end());
    out.waterfall.reads.insert(out.waterfall.reads.end(), proof->reads.begin(), proof->reads.end());
    out.waterfall.loads.insert(out.waterfall.loads.end(), at.loads.begin(), at.loads.end());
  }
  out.lane_copied = t.take_lane_copied();
  std::sort(out.lane_copied.begin(), out.lane_copied.end());
  out.lane_copied.erase(std::unique(out.lane_copied.begin(), out.lane_copied.end()), out.lane_copied.end());
  for (const Descriptor& d : out.descriptors)
    if (const auto view = t.root_indexed_view(d, out.scalar)) out.root_indexed_views.push_back(*view);
  return out;
}

}  // namespace

std::expected<Resources, ShaderError> track(const Program& p, std::span<const RootParam> layout, HwStage stage,
                                            const Structured* lanes) {
  trace::record_rule(trace::RuleId::P5_ResourceIo);
  Tracer t(p, layout, stage, lanes);
  const auto unsettled = t.init();
  if (t.bad()) return std::unexpected(ShaderError::malformed(kMalformedProgram));
  if (unsettled) return std::unexpected(*unsettled);
  auto out = track_in(t, p);
  if (t.bad()) return std::unexpected(ShaderError::malformed(kMalformedProgram));
  return out;
}

}  // namespace larp::shader::resource
