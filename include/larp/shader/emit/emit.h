// DXIL emission, the items of larp-shader's emit/mod.rs that the rules by
// hash and the shader cache need: the program a container translates, the
// host's wave size, the translation's switches, HostShader and UserData, and
// the translator's identity (lib.rs `sources`, `SWITCHES`).
//
// The translation itself (`translate`, `emit` and the forms they try) is
// src/shader/emit/translate.cpp. `host_uses_wave32`, `set_host_max_wave`,
// `with_lane_pairs` and the loop limit are lower.rs's; they live here.
#pragma once

#include <array>
#include <expected>
#include <optional>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/hash.h"
#include "larp/shader/dxbc.h"
#include "larp/shader/emit/by_hash.h"
#include "larp/shader/emit/sampler.h"
#include "larp/shader/error.h"
#include "larp/shader/io.h"
#include "larp/shader/ir.h"
#include "larp/shader/native.h"
#include "larp/shader/resource.h"
#include "larp/shader/structure.h"

namespace larp::shader {

// The translator's own sources, by which translations kept on disk tell
// whether this translator made them: a rebuild that changed no file here
// keeps them. Every source file of the library but the data files of the
// rules by hash (src/shader/emit/by_hash_tables.inc and sites_table.inc):
// each translation is kept by what of them applies to its program instead
// (emit::rules_for). Each file is (its path in the tree, its bytes), in path
// order; the build embeds them (cmake/ShaderSources.cmake).
struct Source {
  std::string_view path;
  std::string_view text;
};
[[nodiscard]] std::span<const Source> sources() noexcept;

// Global translator switches. LARP_NO_LIVE_QUADS is keyed separately by
// rules_for, so selecting a pixel program leaves unrelated entries usable.
inline constexpr std::array<std::string_view, 14> kSwitches = {
    "LARP_TABLE_BOUNDS",
    "LARP_DXIL_LAYOUT",
    "LARP_WIDE_SMEM",
    "LARP_COMPACT_HALF",
    "LARP_FAST_MINMAX",
    "LARP_MESH_COUNTS",
    "LARP_NATIVE_F16",
    "LARP_LOOP_REPORT",
    "LARP_MESH_EDGE_FLAGS",
    "LARP_ROOT_CBV",
    "LARP_SAFE_BDD_RESTRICT",
    "LARP_SHADER_LOOP_LIMIT",
    "LARP_SHADER_OPT",
    "LARP_SHADER_RELMASK",
};

namespace emit {

using by_hash::code_key;
using by_hash::rules_for;

// The widest wave the host GPU runs (its WaveLaneCountMax; 0: not known, no
// host-specific forms): 32 lets console wave64 compute programs whose
// cross-lane code stays inside 32-lane halves run in waves of 32.
void set_host_max_wave(u32 lanes) noexcept;
// The device capability, independent of a temporary lane-pair lowering.
[[nodiscard]] u32 host_max_wave() noexcept;
// Whether lowering uses the forms for an adapter limited to 32 lanes.
[[nodiscard]] bool host_uses_wave32() noexcept;
// One byte in the translation, offline index and pipeline cache identities.
// Keep the earlier generic and NVIDIA values. Unknown adapters must not opt
// into AMD-specific corrections.
enum class HostVendor : u8 { Other = 0, Nvidia = 1, Amd = 2, Intel = 3 };
[[nodiscard]] constexpr HostVendor vendor_for_pci(u32 id) noexcept {
  if (id == 0x10de) return HostVendor::Nvidia;
  if (id == 0x1002) return HostVendor::Amd;
  if (id == 0x8086) return HostVendor::Intel;
  return HostVendor::Other;
}
void set_host_vendor(HostVendor vendor) noexcept;
[[nodiscard]] HostVendor host_vendor() noexcept;
[[nodiscard]] inline bool host_amd() noexcept { return host_vendor() == HostVendor::Amd; }

// Intel Xe2 on native Windows requires committed ray getters behind a
// triangle-hit branch (LarpCity b69ac242, MaxiMaster3557's 55edfe65).
// LARP_COMMITTED_GUARD=0 or 1 overrides that default on any adapter.
inline constexpr u8 kIntelCommittedGuard = 1;
[[nodiscard]] bool committed_guard_for(HostVendor vendor, bool wine, std::string_view setting) noexcept;
[[nodiscard]] u8 intel_forms_for(HostVendor vendor);
[[nodiscard]] inline u8 intel_forms() { return intel_forms_for(host_vendor()); }
[[nodiscard]] inline bool committed_guard() { return (intel_forms() & kIntelCommittedGuard) != 0; }
// The cache, offline index and warm manifest share the effective bits.
// When all are off, append nothing to the existing key.
void hash_intel_forms(Blake3& hash, u8 forms) noexcept;

// A wrapper can report the NVIDIA vendor ID on a 64-lane device. Do not
// infer this profile from a missing wave query or a temporary lowering.
[[nodiscard]] constexpr bool nvidia_wave64(HostVendor vendor, u32 max_wave) noexcept {
  return vendor == HostVendor::Nvidia && max_wave == 64;
}
void hash_wave_profile(Blake3& hash, HostVendor vendor, u32 max_wave) noexcept;

// Empty and absent settings share a cache key. Use SDK container metadata
// on AMD, Intel and devices reporting the mixed vendor and wave profile.
// LARP_DXIL_LAYOUT=original selects the earlier layout for comparisons.
[[nodiscard]] constexpr bool sdk_layout_for(HostVendor vendor, std::string_view setting, u32 max_wave = 0) noexcept {
  if (!setting.empty()) return setting == "sdk";
  return vendor == HostVendor::Amd || vendor == HostVendor::Intel || nvidia_wave64(vendor, max_wave);
}

// LARP_HEAP_FIRST_LANE=1 is experimental on AMD. Its cache key belongs to
// pixel programs in rules_for, leaving the other stages unchanged.
[[nodiscard]] bool heap_first_lane_for(HostVendor vendor, std::string_view setting) noexcept;

// This compatibility setter treats false as an unspecified vendor.
// Use set_host_vendor for AMD and Intel.
void set_host_nvidia(bool nvidia) noexcept;
// NVIDIA's graphics stages add the host's zero to their user-data rows
// (shader::kUserZero says why, Neo patch upstream/0105).
[[nodiscard]] bool host_nvidia() noexcept;

// Pixel discard compatibility (LarpCity #353, Dyll-Dot, and Arc 0ecb14e51).
// Discarded lanes leave at the discard. Derivatives along alpha-tested edges
// can differ. Only the native Windows Intel profile takes this by default.
struct NoLiveQuads {
  bool all = false;
  std::vector<u64> named;
  [[nodiscard]] bool takes(u64 hash) const noexcept;
};
[[nodiscard]] NoLiveQuads parse_no_live_quads(std::string_view setting);
// Resolve after adapter discovery. Even an explicit off setting wins.
[[nodiscard]] const NoLiveQuads& no_live_quads_for(HostVendor vendor, bool wine,
                                                  const NoLiveQuads* configured);
[[nodiscard]] const NoLiveQuads& no_live_quads();

// Optional lowering rules. Keep the requested bits distinct from hardware support
// so even an unsupported request has its own cache identity.
struct TranslationOptions {
  bool fast_minmax = false;
  bool mesh_counts = false;
  bool native_f16 = false;
  bool supports_f16 = false;
  bool convert_half = false;  // NVIDIA conversion only, with f32 arithmetic.
  bool sdk_layout = false;
  bool table_bounds = false;
  bool wide_smem = false;
  bool compact_half = false;
  bool fixed_cbv = false;  // Promote only fixed-offset table loads.
  bool direct_words = false;  // Put fixed descriptor entries in user data.
  bool heap_first_lane = false;  // Scalarize uniform pixel shader heap indices.
};
void set_host_native_f16(bool supported) noexcept;
[[nodiscard]] TranslationOptions translation_options();

namespace detail {
extern thread_local bool lane_pairs;
extern thread_local std::optional<u32> table_cbv_limit;
}  // namespace detail
// LARP_ROOT_CBV=1 enables up to four table views per stage. A pipeline
// that exceeds the root budget can request a smaller, uncached variant.
[[nodiscard]] u32 table_cbv_limit();
template <class F>
auto with_table_cbv_limit(u32 limit, F&& f) {
  struct Restore {
    std::optional<u32> before;
    ~Restore() { detail::table_cbv_limit = before; }
  } restore{detail::table_cbv_limit};
  detail::table_cbv_limit = limit < resource::kTableCbvLimit ? limit : resource::kTableCbvLimit;
  return f();
}

// Runs `f` with a console wave64 program lowered for waves of 64 that the
// lane pairing then makes of the host's (host_uses_wave32 is false inside).
template <class F>
auto with_lane_pairs(F&& f) {
  struct Restore {
    bool before;
    ~Restore() { detail::lane_pairs = before; }
  } restore{detail::lane_pairs};
  detail::lane_pairs = true;
  return f();
}

// The loop limit without an override: 2^20.
inline constexpr u32 kDefaultLoopLimit = u32{1} << 20;
// The iteration count after which a translated loop is left, per lane and
// per entry into the loop: kDefaultLoopLimit. In diagnostics builds
// LARP_SHADER_LOOP_LIMIT (decimal or 0x hex, at least 1) sets it instead.
// Read once.
[[nodiscard]] u32 loop_limit();
// Whether a lane stopped by the iteration limit says so: in diagnostics
// builds with LARP_LOOP_REPORT set (not `0`). Read once.
[[nodiscard]] bool loop_report();
// The clean-up passes that run over a translated program before it is
// written (bitcode/opt.rs's pass bits): LARP_SHADER_OPT, every pass when it
// is unset. Read once.
[[nodiscard]] u32 shader_opt();
// The pass bits of bitcode/opt.rs (the passes: src/shader/emit/opt.cpp, bitcode::opt has the same bits).
inline constexpr u32 kOptDead = 1, kOptFold = 2, kOptReuse = 4, kOptFacts = 8, kOptLoads = 16, kOptFirst = 32,
                     kOptFixed = 64;
// LARP_SHADER_OPT=fuse opts into repeated-branch fusion alongside the normal passes.
inline constexpr u32 kOptFuse = 128;
// LARP_SHADER_OPT=guards also shares predicates across nested selections.
inline constexpr u32 kOptGuards = 256;
// LARP_SHADER_OPT=sift searches smaller decision diagrams for large pixel masks.
inline constexpr u32 kOptSift = 512;
// Alternate private exchange slots inside a single 64-thread compute block.
inline constexpr u32 kOptPing = 1024;
inline constexpr u32 kOptDirectWords = 2048;
inline constexpr u32 kOptZeroPair = 4096;
// Unsigned maximum preserves the unshifted byte offset on overflow.
inline constexpr u32 kOptAddress = 8192;
inline constexpr u32 kOptLoopTables = 16384;
inline constexpr u32 kOptDynamicSmem = 32768;
inline constexpr u32 kOptScaled = 1u << 24;
// LARP_SHADER_OPT=grouped adds only grouped phi retries to the default
// passes. The joined profile also enables the scaled profile's passes.
inline constexpr u32 kOptJoined = 1u << 25;
inline constexpr u32 kOptSaturate = 1u << 26;
inline constexpr u32 kOptReadSpans = 1u << 23;
inline constexpr u32 kOptLiveMesh = 1u << 22;
inline constexpr u32 kOptDefer = 65536;
inline constexpr u32 kOptPages = 131072;
inline constexpr u32 kOptWaves = 262144;
inline constexpr u32 kOptNorm = 524288;
inline constexpr u32 kOptPackedBias = 1048576;

// For normalized fields of 1 to 16 bits. Split x/(2^w-1) into a
// power-of-two scaling and a small correction to avoid shader division.
struct NormFactors { f32 scale, correction; };
constexpr NormFactors norm_factors(u32 w) {
  const u32 base = 1u << w;
  return {1.0f / static_cast<f32>(base), static_cast<f32>(1.0 / static_cast<double>(base - 1))};
}

// Two overlapping 32 KiB halves allow a fixed read up to 32 KiB from any
// aligned base in the first half. Only publish complete 64 KiB views.
namespace constant_pages {
inline constexpr u32 kFirst = 2, kCount = 8192, kStep = 32768, kWidth = 2 * kStep;
inline constexpr u32 kTag = 1u << 30, kRows = kStep / 16;
constexpr u32 count(u64 bytes) noexcept {
  if (bytes < kWidth) return 0;
  const u64 n = 1 + (bytes - kWidth) / kStep;
  return n > kCount ? kCount : static_cast<u32>(n);
}
constexpr u32 mark(u32 units, u32 pages) noexcept {
  return units / kRows < pages ? units | kTag : units;
}
}  // namespace constant_pages
inline constexpr u32 kOptAll = kOptDead | kOptFold | kOptReuse | kOptFacts | kOptLoads | kOptFixed | kOptFirst;
// LARP_SHADER_OPT's value; every pass when it is unset or unreadable.
[[nodiscard]] u32 parse_shader_opt(std::optional<std::string_view> value) noexcept;
// LARP_SHADER_LOOP_LIMIT's value; the default when it is unset, unreadable or 0.
[[nodiscard]] u32 parse_loop_limit(std::optional<std::string_view> value) noexcept;

// The digest D3D12 checks in a DXBC container's header (bytes 4..20): the
// hash of the container's bytes from 20 on, as translations carry it.
[[nodiscard]] std::array<u8, 16> container_digest(std::span<const u8> container) noexcept;

// One dword of user data and the root parameter that fills it.
struct UserData {
  // Dword in the user-data buffer (the console's user-data index).
  u32 index = 0;
  // Root parameter index in the title's root signature.
  u8 slot = 0;
  // Constants or Table.
  RootType root{};
  // Dword within the parameter.
  u32 dword = 0;
  friend constexpr bool operator==(const UserData&, const UserData&) = default;
};

// The entry of HostShader::slot_views that stands for every entry of its table.
inline constexpr u32 kEveryEntry = 0xFFFF'FFFF;

// A translated shader and what the host binds for it (the binding scheme: the
// Rust's module notes).
struct HostShader {
  HwStage stage{};
  // The DXIL container, hashed as D3D12 expects.
  std::vector<u8> dxil;
  // The user-data dwords the shader reads.
  std::vector<UserData> user_data;
  // Immediate samplers: the four sampler words of s<n>.
  std::vector<std::array<u32, 4>> samplers;
  // The same samplers decoded, s<n> at position n.
  std::vector<StaticSampler> static_samplers;
  // Root CBVs, SRVs (raw buffers) and UAVs the shader reads: root parameter indices.
  std::vector<u8> root_cbvs;
  std::vector<resource::TableCbv> table_cbvs;
  std::vector<u8> root_srvs;
  std::vector<u8> root_uavs;
  // Heap descriptors that can be selected from root state at bind time.
  std::vector<resource::RootIndexedView> root_indexed_views;
  // Table descriptors (root parameter, dword in the table), in order, whose
  // buffer the shader moves sixteen bits a channel through as unsigned integers.
  std::vector<std::pair<u8, u32>> half_views;
  // The accesses lowered so, for the log.
  u32 half_accesses = 0;
  // A console wave64 compute program run as two host waves of 32 that meet at
  // a group barrier around its LDS accesses: the meetings made, and those left out.
  std::array<u32, 2> lds_meetings{};
  // The tables' constant views the program reads: root parameter, dword of
  // the view in its table, the end of the bytes it reads there at fixed
  // offsets, and the number of its reads at computed offsets.
  std::vector<std::tuple<u8, u32, u32, u32>> constant_reads;
  // The table entries (root parameter, entry) whose dword the program takes
  // as a view's heap slot alone; kEveryEntry for any entry of the table.
  std::vector<std::pair<u8, u32>> slot_views;

  // Size of the user-data buffer the shader declares, in dwords (a multiple
  // of 4; 0 when it reads none). Root constants must cover it.
  [[nodiscard]] u32 user_data_dwords() const noexcept;
  friend bool operator==(const HostShader&, const HostShader&) = default;
};

// The program of `c` that translate translates: its vertex, pixel, compute
// or mesh program.
[[nodiscard]] std::expected<NativeProgram, ShaderError> translated_program(const Container& c);

// Whether a translation of `container` can differ between builds with and
// without diagnostics: in a diagnostics build, for a program with a site
// with a candidate body in sites' table. The shader cache keys on it.
[[nodiscard]] bool differs_by_diagnostics(std::span<const u8> container);

// The bits of a corner's vertex index in a mesh primitive export. The
// hardware's export gives each corner ten bits: a 9-bit index and above it
// the corner's edge flag (bits 9, 19 and 29), which is no part of the index.
// `LARP_MESH_EDGE_FLAGS=1` reads it so; without it all ten bits are taken as
// the index. Read once.
[[nodiscard]] u32 corner_index_mask();

// The translation of a console shader container: its vertex, pixel, compute
// or mesh program as a host DXIL container (emit/mod.rs `translate`). Host
// ray queries in place of listed structure walks (sites) first; as before if
// that form does not translate.
[[nodiscard]] std::expected<HostShader, ShaderError> translate(std::span<const u8> container);

// `translate` of a pixel program's container, as the variant that takes the
// quad sample mask: the program begins by killing every pixel whose bit of
// the kUserQuadMask dword is clear, and is depth-tested after it runs.
// Programs of other stages translate as by `translate`.
[[nodiscard]] std::expected<HostShader, ShaderError> translate_quad_masked(std::span<const u8> container);

// The pixel stage of the quad mask variant of a pipeline that has none (depth
// or stencil only): it reads the position the first stage writes (`first`,
// its translation's container, at the same row of its signature), kills the
// pixels whose bit of the kUserQuadMask dword is clear and writes no target.
[[nodiscard]] std::expected<HostShader, ShaderError> quad_mask_ps(std::span<const u8> first);

// Whether the last translation on this thread fell back to killed lanes
// leaving at the kill, with the error of the attempt that had them go on;
// taken once.
[[nodiscard]] std::optional<ShaderError> live_quads_fell_back();

// The kills of the last emission on this thread (`emit`) whose branch a lane
// takes by its quad (structure::live_quad_sources): those where a quad with
// no live lane leaves, and those where every lane goes on.
[[nodiscard]] std::array<u32, 2> live_quads_lowered();

// The kills of `container`'s pixel program whose killed lanes go on with
// their quad: mask operations whose result an `s_wqm` reads and whose SCC a
// branch reads. Zero for any other program, and for one that does not build.
[[nodiscard]] usize live_quad_kills(std::span<const u8> container);

// The instructions of `container`'s program that read other lanes as the
// console's lanes: [pixel reads within a quad, compute samples with implicit
// derivatives, `ds_bpermute_b32` in a compute wave of 64]. Zeros for a
// program that does not build.
[[nodiscard]] std::array<usize, 3> lane_reads(std::span<const u8> container);

// Emits a program whose earlier stages already ran.
[[nodiscard]] std::expected<HostShader, ShaderError> emit(const Container& c, const NativeProgram& native,
                                                          const ir::Program& p, const structure::Structured& st,
                                                          const io::Io& io, const resource::Resources& res);

}  // namespace emit
}  // namespace larp::shader
