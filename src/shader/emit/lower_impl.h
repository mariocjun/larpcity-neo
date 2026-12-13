// What the lower_*.cpp files share: `Lower` and the private items of
// emit/lower.rs. One attempt at lowering a program is one `Lower`; `lower`
// makes them until one stands.
//
// Errors inside the lowering are C++ exceptions where the Rust returns a
// Result: a function whose Rust returns `Result<T, Why>` returns `T` and
// throws `WhyErr`; `Result<T, Stop>` throws `Stop`; a Rust panic throws
// `Panic`. `attempt` gives back the Result where the Rust looks at one.
#pragma once

#include <algorithm>
#include <array>
#include <expected>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "larp/shader/emit/alike.h"
#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/by_hash.h"
#include "larp/shader/emit/counted.h"
#include "larp/shader/emit/lower.h"
#include "larp/shader/emit/made.h"
#include "larp/shader/emit/own_bits.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/emit/sites.h"
#include "larp/shader/emit/wave.h"
#include "larp/shader/gfx10_fields.h"
#include "larp/shader/rule_trace.h"

// The Rust shadows locals freely, and names locals as it names methods.
#pragma warning(disable : 4456 4457 4458 4459)

namespace larp::shader::emit::lower {

using bitcode::Attr;
using bitcode::Bin;
using bitcode::Cast;
using bitcode::Rmw;
using bitcode::Term;
using bitcode::V;
namespace pred = bitcode::pred;
namespace flags = shader::flags;
using shader::Shader;

// ---- errors ----

struct WhyErr {
  Why why;
};
struct Panic {
  std::string_view what;
};
[[noreturn]] inline void fail(Why why) { throw WhyErr{why}; }
[[noreturn]] inline void panic(std::string_view what = "panic") { throw Panic{what}; }

// `opt.ok_or(why)?`
template <class T>
[[nodiscard]] T some_or(const std::optional<T>& o, Why why) {
  if (!o) fail(why);
  return *o;
}
template <class T>
[[nodiscard]] const T& some_or(const T* o, Why why) {
  if (o == nullptr) fail(why);
  return *o;
}
// `opt.unwrap()` / `.expect(..)`
template <class T>
[[nodiscard]] T must(const std::optional<T>& o, std::string_view what = "unwrap on None") {
  if (!o) panic(what);
  return *o;
}
template <class T>
[[nodiscard]] const T& must(const T* o, std::string_view what = "unwrap on None") {
  if (o == nullptr) panic(what);
  return *o;
}

// The Result of a call whose Rust returns `Result<T, Why>`, where the Rust looks at it.
template <class F>
[[nodiscard]] auto attempt(F&& f) -> std::expected<std::invoke_result_t<F>, Why> {
  try {
    if constexpr (std::is_void_v<std::invoke_result_t<F>>) {
      f();
      return {};
    } else {
      return f();
    }
  } catch (const WhyErr& e) {
    return std::unexpected(e.why);
  }
}

// All joins rejected during one speculative pass. The caller discards
// the entire partial module before retrying with those values marked bad.
struct JoinRetries {
  std::vector<std::pair<ir::Value, Why>> entries;
};

// A phi whose incoming value has no DXIL form was read: redo with it missing (Retry).
// Branches a stripped form left out (by block) with a meeting of the group behind them: redo
// with the whole group asked there whether a lane is left (`Lower::gone`); and those behind
// which lanes may not leave loops on their own (`Lower::exit`); and those of the first where
// each console wave can answer for itself (Ask: sites, held, own).
struct Stop {
  enum Kind : u8 { Retry, Ask, Fail };
  Kind kind = Fail;
  // Retry
  ir::Value v{};
  Why why;
  // Ask
  std::vector<usize> sites, held, own;
  // Fail
  ShaderError error{};
  static Stop retry(ir::Value v, Why why) { return {Retry, v, why, {}, {}, {}, {}}; }
  static Stop ask(std::vector<usize> sites, std::vector<usize> held, std::vector<usize> own) {
    return {Ask, {}, {}, std::move(sites), std::move(held), std::move(own), {}};
  }
  static Stop failed(ShaderError e) { return {Fail, {}, {}, {}, {}, {}, e}; }
};
[[nodiscard]] inline Stop unsupported(usize offset, Why what) {
  return Stop::failed(ShaderError::unsupported(offset, what));
}
// `x.map_err(|why| unsupported(offset, why))?`
template <class F>
auto or_unsupported(usize offset, F&& f) -> std::invoke_result_t<F> {
  try {
    return f();
  } catch (const WhyErr& e) {
    throw unsupported(offset, e.why);
  }
}
// The Result of a call whose Rust returns `Result<T, Stop>`, where the Rust looks at it.
template <class F>
[[nodiscard]] auto attempt_stop(F&& f) -> std::expected<std::invoke_result_t<F>, Stop> {
  try {
    if constexpr (std::is_void_v<std::invoke_result_t<F>>) {
      f();
      return {};
    } else {
      return f();
    }
  } catch (Stop& e) {
    return std::unexpected(std::move(e));
  }
}

// ---- small values ----

// How an interpolation evaluates an input channel.
struct Eval {
  enum Kind : u8 {
    // Loaded with this DXIL interpolation mode (1: constant, P0).
    Mode,
    // From the vertex values of a constant element: P0 when `p0`, plus i (P1 - P0), plus
    // j (P2 - P0), weights as floats.
    Weights,
  };
  Kind kind = Mode;
  u8 mode = 0;
  bool p0 = false;
  std::optional<V> i, j;
  static Eval of_mode(u8 m) { return {Mode, m, false, {}, {}}; }
  static Eval weights(bool p0, std::optional<V> i, std::optional<V> j) { return {Weights, 0, p0, i, j}; }
};

struct Val {
  enum Kind : u8 { I32, Bit, Missing };
  Kind kind = Missing;
  V v{};
  Why why;
  static Val i32(V v) { return {I32, v, {}}; }
  static Val bit(V v) { return {Bit, v, {}}; }
  static Val missing(Why why) { return {Missing, {}, why}; }
};

inline constexpr f32 kTwoPi = 6.28318530717958647692528676655900577f;
inline constexpr u16 kGsAllocReq = 9;

[[nodiscard]] u32 inline_f16(u8 c);

enum class Numeric : u8 { Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float };

// The channel widths and numeric type of a buffer format the lowering loads.
[[nodiscard]] std::optional<std::pair<std::span<const u32>, Numeric>> buffer_format(u8 format);
[[nodiscard]] u32 half_shift(u32 width);

// ---- what one program's attempts share ----

// Which instructions read, and which phis take, each value (lower.rs `Readers`).
struct Readers {
  std::map<ir::Value, std::vector<ir::Value>> phis;
  std::map<ir::Value, std::vector<resource::Site>> insts;
  std::map<resource::Site, std::set<resource::Site>> taken;
  std::map<resource::Site, std::vector<std::pair<resource::Site, u8>>> loaded_uses;
  std::set<resource::Site> sampler_loads;

  [[nodiscard]] static Readers of(const ir::Program& p, const resource::Resources& res);
  [[nodiscard]] static Readers from_program(const ir::Program& p);
};

struct Fixed {
  ir::ValueMap<std::pair<usize, usize>> phi_at;
  Readers readers;
  ir::ValueMap<std::pair<usize, u32>> params;
  std::map<std::pair<resource::Site, bool>, const resource::Source*> descriptors;
  std::map<resource::Site, resource::Address> scalar;
  std::map<resource::Site, const io::Export*> exports;
  std::map<resource::Site, const io::Interp*> interps;
  ir::ValueMap<usize> def_block;
  std::vector<std::optional<u8>> round16;
  // `all_lane_blocks`, made at the first attempt that needs it (`whole_blocks`): the Rust's OnceCell.
  std::optional<std::optional<std::vector<bool>>> whole_blocks_cell;
  std::optional<std::vector<bool>> every;
  std::vector<ir::Left> left;
  std::map<u8, std::pair<bool, std::optional<u8>>> half_outputs;
  bool writes_uavs = false;

  explicit Fixed(const Parts& x);
  // `all_lane_blocks` of `st` (the program's structure), made once for every attempt.
  [[nodiscard]] const std::vector<bool>* whole_blocks(const structure::Structured& st);
};

inline constexpr usize kMaxKnown = 4;

// The walks back from joins already made, by what each knew (lower.rs `Walked`; the Rust's set
// is only looked up).
template <class C>
struct Walked {
  using Key = std::pair<ir::Value, std::array<std::optional<C>, kMaxKnown>>;
  // (a hash set: only probed and filled, never iterated; C is a (Bool, bool) pair)
  struct KeyHash {
    usize operator()(const Key& k) const noexcept {
      u64 h = static_cast<u64>(k.first.id) * 0x9E37'79B9'7F4A'7C15ull;
      for (const std::optional<C>& c : k.second) {
        const u64 x = c ? (static_cast<u64>(c->first.id) << 2 | (c->second ? 2u : 0u) | 1u) : 0u;
        h = (h ^ x) * 0xC2B2'AE3D'27D4'EB4Full;
        h ^= h >> 29;
      }
      return static_cast<usize>(h);
    }
  };
  std::unordered_set<Key, KeyHash> sets;

  // Whether a walk back from join `v` knowing `known` (at most kMaxKnown conditions, as a
  // set) is new, which it records: not when every condition of a set walked from `v` before
  // is among them (these lanes are some of those).
  bool first(ir::Value v, std::span<const C> known) {
    std::array<std::optional<C>, kMaxKnown> set{};
    usize n = 0;
    for (const C& c : known) {
      bool has = false;
      for (usize k = 0; k < n; ++k) has = has || set[k] == std::optional<C>(c);
      if (!has) set[n++] = c;
    }
    std::sort(set.begin(), set.begin() + n);
    // (each subset of `set`, in its order: how a set walked before is kept; the whole set
    // first, as a walk that comes again is the likeliest)
    bool seen = false;
    for (u32 pick = u32{1} << n; pick-- > 0 && !seen;) {
      std::array<std::optional<C>, kMaxKnown> sub{};
      usize m = 0;
      for (usize j = 0; j < n; ++j) {
        if ((pick >> j & 1) != 0) sub[m++] = set[j];
      }
      seen = sets.contains({v, sub});
    }
    if (!seen) sets.insert({v, set});
    return !seen;
  }
};

[[nodiscard]] std::optional<u8> round16_after(const ir::Inst& inst, std::optional<u8> mode);
[[nodiscard]] std::vector<std::optional<u8>> round16(const ir::Program& p);

// A branch a stripped form left out, as the lowering asks about it (lower.rs `Gone`).
struct Gone {
  V gone{};
  V live{};
  V leaves{};
  V stays{};
  bool ended = false;
};

struct Span {
  usize head = 0;
  usize join = 0;
  std::vector<std::pair<ir::Value, V>> written;
};

enum class MaskData : u8 { Console, Host, None };

void need(usize block);

// lower.rs's own `Made` (what `scalar_made` finds), not made.rs's.
struct Made {
  std::set<ir::Value> makes;
  std::set<std::pair<usize, usize>> evals;
  std::set<std::pair<usize, usize>> reads;
};
[[nodiscard]] Made scalar_made(const ir::Program& p, const structure::Structured& st, const std::vector<bool>& all,
                               std::span<const ir::Value> per_lane);

inline constexpr u32 kMeetingMode = 1 | 8;

struct Meetings {
  bool start = false;
  bool exit = false;
  bool exit_writes = false;
};
[[nodiscard]] std::optional<std::vector<Meetings>> lds_meetings(const ir::Program& p, const structure::Structured& st,
                                                               const std::vector<bool>& all,
                                                               std::optional<ir::Value> lane);

struct LdsLeft {
  std::set<std::pair<usize, usize>> reads;
  std::vector<bool> start;
  std::vector<bool> exit;
};
enum class LdsUse : u8 { Read, Write, Barrier, None };
[[nodiscard]] LdsUse lds_use(const ir::Inst& inst);
// `meet`: null for the Rust's None.
[[nodiscard]] LdsLeft lds_left_out(const ir::Program& p, const structure::Structured& st, const std::vector<bool>& all,
                                   const std::vector<Meetings>* meet);
[[nodiscard]] std::optional<ir::Value> half_lane(const ir::Program& p, const NativeProgram& native);
[[nodiscard]] std::pair<std::vector<structure::Atom>, std::vector<structure::Atom>> half_atoms(const ir::Program& p,
                                                                                               ir::Value lane);
// (node, atom) answered before; an atom by (kind, value, high, constant), as Atom has no order.
using HoldsMemo = std::map<std::tuple<u32, u8, u32, u32, u64>, bool>;
[[nodiscard]] bool holds_only_with(const structure::Structured& st, structure::Bool b, structure::Atom a,
                                   HoldsMemo& memo);
[[nodiscard]] bool lane_constant_masks(const structure::Structured& st);
[[nodiscard]] bool implicit_derivatives(std::string_view name);
[[nodiscard]] bool quad_swizzle(u32 offset);

// Per register, per element: (row, column, ...) as the Rust's PackedLayout.
using PackedLayout = std::vector<std::pair<u8, std::vector<std::tuple<u8, u8, u8, u8>>>>;
using Packs = std::span<const std::pair<u8, std::optional<u8>>>;
[[nodiscard]] PackedLayout packed_layout(std::span<const container::SigElement> elements, Packs packs);
[[nodiscard]] std::optional<std::pair<u8, u8>> packed_half(std::span<const container::SigElement> elements,
                                                           Packs packs, u8 a, u8 h);
[[nodiscard]] std::vector<std::pair<u8, std::optional<u8>>> input_packs(
    const StageIo& io, std::span<const container::SigElement> inputs);
[[nodiscard]] std::map<u8, std::pair<bool, std::optional<u8>>> half_outputs(
    const StageIo& io, std::span<const container::SigElement> outputs);
[[nodiscard]] std::map<u8, u8> half_input_partners(const StageIo& io, std::span<const container::SigElement> inputs);

// The free functions after `impl Lower` (lower.rs 15166 on).
[[nodiscard]] std::optional<u8> interp_mode(io::Barycentric kind);
[[nodiscard]] bool operand_has_reg(const gfx10::Operand& op, ir::Reg r);
[[nodiscard]] bool is_type_neutral_passthrough(const ir::Inst& u, std::span<const ir::Reg> regs);
[[nodiscard]] bool is_int_only_consumer(const ir::Inst& u, std::span<const ir::Reg> regs);

// The largest exponent field Lower::rcp_rounded corrects: above it the reciprocal is
// near or below the smallest normal, where a host that flushes denormals may return zero.
// (lower.rs RCP_EXP_MAX; Neo patch upstream/0101.)
inline constexpr u32 kRcpExpMax = 251;
// Roundings to a whole number: a reciprocal they read soon after is corrected
// (Lower::rcp_quantized). (lower.rs RCP_QUANTIZERS.)
inline constexpr std::string_view kRcpQuantizers[] = {
    "v_ceil_f32",   "v_floor_f32",       "v_trunc_f32",       "v_rndne_f32", "v_fract_f32",
    "v_cvt_u32_f32", "v_cvt_i32_f32",    "v_cvt_flr_i32_f32", "v_cvt_rpi_i32_f32",
};
// The most kRcpCarriers a reciprocal may pass through to a rounding and be corrected.
inline constexpr u32 kRcpQuantDepth = 1;
// Float operations a reciprocal's error carries through on its way to a rounding.
inline constexpr std::string_view kRcpCarriers[] = {
    "v_mul_f32",  "v_mul_legacy_f32", "v_mac_f32",  "v_mac_legacy_f32", "v_fmac_f32",   "v_fmac_legacy_f32",
    "v_mad_f32",  "v_madak_f32",      "v_madmk_f32", "v_mad_legacy_f32", "v_fma_f32",   "v_fmaak_f32",
    "v_fmamk_f32", "v_fma_legacy_f32", "v_add_f32", "v_sub_f32",        "v_subrev_f32", "v_min_f32",
    "v_max_f32",
};

}  // namespace larp::shader::emit::lower

// Types of the submodules of lower.rs (rayquery.rs, halves.rs, lower/perm.rs, intersect.rs).
#include "lower_ext.h"

namespace larp::shader::emit::lower {

struct Lower {
  Shader s_;
  const Parts& x_;
  // Values that turned out to have no DXIL form on an earlier attempt.
  const std::map<ir::Value, Why>& bad_;
  ir::ValueMap<Why> lane_fail_;
  ir::ValueMap<Val> vals_;
  ir::ValueMap<V> floats_;
  std::vector<std::optional<usize>> block_;
  usize cur_ = 0;
  std::map<std::tuple<usize, bool, structure::Bool>, V> bools_;
  structure::Reordered reordered_;
  usize sift_left_ = 32;  // Cap the extra searches per lowering attempt.
  ir::ValueMap<V> lane_bits_;
  const ir::ValueMap<std::pair<usize, usize>>& phi_at_;
  const Readers& readers_;
  ir::ValueSet stale_;
  ir::ValueMap<V> mask_phis_;
  std::vector<std::tuple<V, usize, usize>> pending_masks_;
  std::vector<std::tuple<V, usize, usize>> data_phis_;
  std::set<ir::Value> read_phis_;
  const ir::ValueMap<std::pair<usize, u32>>& params_;
  std::optional<V> user_data_;
  std::map<u32, UserData> user_reads_;
  std::set<std::pair<u8, u32>> half_views_;
  u32 half_accesses_ = 0;
  std::map<std::pair<u8, u32>, std::pair<u32, u32>> constant_reads_;
  std::vector<std::pair<u8, u32>> ranked_cbvs_;
  std::vector<resource::TableCbv> table_cbvs_;
  void rank_table_cbvs(u32 limit);
  std::optional<std::pair<V, V>> table_cbv(const resource::Source& src, std::optional<u32> end);
  std::set<std::pair<u8, u32>> slot_entries_;
  std::set<std::pair<u8, u32>> halves_only_;
  std::vector<std::array<u32, 4>> samplers_;
  const std::map<std::pair<resource::Site, bool>, const resource::Source*>& descriptors_;
  const std::map<resource::Site, resource::Address>& scalar_;
  const std::map<resource::Site, const io::Export*>& exports_;
  const std::map<resource::Site, const io::Interp*>& interps_;
  std::map<std::tuple<usize, resource::Site, u8, bool, std::pair<u32, u32>>, V> handles_;
  std::map<std::tuple<usize, resource::Site, u8>, V> strides_;
  std::map<std::tuple<usize, resource::Site, u8>, V> shifts_;
  std::map<std::tuple<usize, resource::Site, u8>, std::pair<V, V>> constants_;
  std::map<std::pair<usize, usize>, usize> edges_;
  std::vector<bool> exported_;
  std::vector<usize> rpo_;
  std::vector<std::optional<usize>> tail_;
  bool writes_uavs_ = false;
  std::optional<V> src0_;
  bool console_lanes_ = false;
  std::optional<V> flat_;
  std::set<usize> no_barrier_;
  bool split_lds_ = false;
  std::optional<std::pair<std::vector<bool>, std::vector<Meetings>>> lds_meet_;
  LdsLeft lds_left_;
  std::array<u32, 2> lds_counts_{};
  std::optional<std::tuple<u32, bool, std::vector<bool>>> exchange_;
  bool local_ = false;
  bool local_ok_ = false;
  bool local_any_ = false;
  ir::ValueSet uniform_;
  // Fixed::whole_blocks_cell.
  std::optional<std::optional<std::vector<bool>>>& whole_blocks_;
  std::map<const resource::Source*, bool> joined_alike_memo_;
  bool split_join_needed_ = false;
  std::optional<alike::Alike> alike_;
  std::optional<std::pair<u32, u32>> batch_slots_;
  std::map<std::pair<usize, usize>, V> lane_batch_;
  own_bits::OwnBits own_bits_;
  std::optional<V> clane_;
  std::optional<V> pair_;
  std::optional<u32> alternating_base_;
  std::map<usize, usize> exchanges_in_block_;
  std::map<usize, bitcode::Module::Exchanges> exchanges_;
  std::optional<u32> halves_;
  std::optional<V> wave_base_;
  const std::map<u8, std::pair<bool, std::optional<u8>>>& half_outputs_;
  MaskData mask_data_ = MaskData::None;
  bool mask_ok_ = false;
  ir::ValueMap<std::pair<V, V>> ballots_;
  ir::ValueSet balloting_;
  const ir::ValueMap<usize>& def_block_;
  usize cur_ir_ = 0;
  std::pair<usize, usize> cur_site_{};
  Made made_of_;
  ir::ValueMap<V> made_;
  std::vector<std::tuple<V, usize, usize>> made_phis_;
  bool unguarded_ = false;
  usize cur_inst_ = 0;
  made::Made scalars_;
  ir::ValueMap<V> free_;
  bool free_on_ = false;
  std::vector<std::tuple<V, usize, usize>> free_phis_;
  ir::ValueSet free_bits_;
  std::map<usize, std::map<usize, wave::Section>> sections_;
  ir::ValueSet section_out_;
  std::optional<std::tuple<V, u32, u32>> code_table_;
  std::map<usize, std::pair<V, std::vector<std::pair<V, usize>>>> counters_;
  std::optional<usize> abort_;
  by_hash::Rules rules_;
  std::vector<usize> meets_;
  std::span<const ir::Left> left_;
  std::vector<std::optional<usize>> inner_;
  std::vector<std::optional<ir::Way>> ways_;
  std::map<usize, Gone> gone_;
  const std::set<usize>& ask_;
  const std::set<usize>& together_;
  const std::set<usize>& wavewise_;
  std::optional<u32> gone_slot_;
  std::optional<V> gone_own_;
  const std::optional<std::vector<bool>>& every_;
  ir::ValueMap<V> quad_live_;
  ir::ValueSet quad_live_on_;
  std::optional<std::optional<std::vector<bool>>> quad_whole_;
  std::optional<V> quad_pos_;
  std::optional<std::optional<std::vector<bool>>> quad_every_;
  std::optional<Span> span_;
  std::map<std::pair<usize, V>, V> live_guards_;
  std::span<const std::optional<u8>> round16_;
  std::optional<u8> mode16_;
  std::map<u32, OpenQuery> ray_queries_;
  // The shader::kUserZero dword once loaded, and whether it is being loaded
  // (user_at; Neo patch upstream/0105).
  std::optional<V> user_zero_;
  bool user_zero_loading_ = false;

  // lower.rs `Lower::new`.
  Lower(const Parts& x, Fixed& fixed, const std::map<ir::Value, Why>& bad, const std::set<usize>& ask,
        const std::set<usize>& together, const std::set<usize>& wavewise);

#include "lower_methods.inc"
#include "lower_ext_methods.inc"
};

}  // namespace larp::shader::emit::lower
