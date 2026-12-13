// Small native programs through SSA, structurisation and DXIL emission.
#include <bit>
#include <cmath>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "larp/core/hash.h"
#include "larp/shader/emit/bitcode.h"
#include "larp/shader/emit/compact_half.h"
#include "larp/shader/emit/lower.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/emit/validator.h"

namespace larp::shader::emit::bitcode::opt {
void set_extra_passes_for_test(larp::u32 extra) noexcept;
[[nodiscard]] larp::u64 take_facts_cmp_folds_for_test() noexcept;
}  // namespace larp::shader::emit::bitcode::opt

#ifdef _WIN32
// clang-format off
#include <windows.h>
#include <unknwn.h>
#include <wrl/client.h>
#include <dxcapi.h>
// clang-format on
#endif

namespace {
using namespace larp;
namespace sh = larp::shader;
namespace em = sh::emit;
using Options = em::TranslationOptions;
using Words = std::vector<u32>;

constexpr Options kCompact{.compact_half = true};
constexpr Options kFast{.fast_minmax = true};
constexpr Options kCounts{.mesh_counts = true};
constexpr Options kConvert{.native_f16 = true, .supports_f16 = true, .convert_half = true};
constexpr Options kNative{.native_f16 = true, .supports_f16 = true};

std::vector<u8> translate(Words words, Options options, bool mesh = false, u32 threads = 4) {
  sh::NativeProgram native;
  native.stage = mesh ? sh::HwStage::Ms : sh::HwStage::Ps;
  native.vgprs = 8;
  std::vector<em::container::SigElement> inputs, outputs;
  if (mesh) {
    native.io = sh::MeshIo{.outputs = {}, .threads = threads, .max_vertices = 128,
                           .max_primitives = 128, .topology = 2};
    outputs.push_back({"SV_Position", 0, 3, 9, 0, 0, 0, 4});
  } else {
    native.io = sh::PsIo{.inputs = {}, .input_addr = 0x300, .patches = {}};
    inputs.push_back({"SV_Position", 0, 3, 9, 4, 0, 0, 4});
    outputs.push_back({"SV_Target", 0, 16, 9, 0, 0, 0, 1});
    words.insert(words.end(), {0xf800'1801, 2});  // exp mrt0, v2
  }
  words.push_back(0xbf81'0000);
  native.code.resize(words.size() * 4);
  std::memcpy(native.code.data(), words.data(), native.code.size());
  const auto error = [](const sh::ShaderError& e) {
    std::printf("translation failed %s\n", e.message().c_str());
    CHECK(false);
    return std::vector<u8>{};
  };
  const auto p = sh::ir::build(native.code, false, native.vgprs);
  if (!p) return error(p.error());
  const auto st = sh::structure::structure(*p);
  if (!st) return error(st.error());
  const auto res = sh::resource::track(*p, native.layout, native.stage, &*st);
  if (!res) return error(res.error());
  const auto io = sh::io::raise(*p, native);
  if (!io) return error(io.error());
  const em::lower::Parts parts{native, *p, *st, *io, *res, inputs, outputs, {}, 0, options};
  auto out = em::lower::lower(parts);
  if (!out) return error(out.error());
#ifdef _WIN32
  static auto validator = em::Validator::load(em::Validator::default_path());
  if (validator) {
    auto copy = out->dxil;
    auto result = validator->validate(copy);
    if (!result) std::printf("validator %s\n", result.error().c_str());
    CHECK(result.has_value());
  }
#endif
  return out->dxil;
}

// Compare the relevant instructions as well as the complete container hashes.
void instructions(const std::vector<u8>& bytes, std::string_view present, std::string_view absent) {
#ifdef _WIN32
  using Microsoft::WRL::ComPtr;
  const auto path = em::Validator::default_path();
  if (!path) return;
  static const HMODULE dll = LoadLibraryW((std::filesystem::path(*path).parent_path() / L"dxcompiler.dll").c_str());
  REQUIRE(dll);
  const auto create =
      reinterpret_cast<DxcCreateInstanceProc>(reinterpret_cast<void*>(GetProcAddress(dll, "DxcCreateInstance")));
  REQUIRE(create);
  ComPtr<IDxcCompiler3> compiler;
  REQUIRE(SUCCEEDED(create(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler))));
  const DxcBuffer input{bytes.data(), bytes.size(), 0};
  ComPtr<IDxcResult> result;
  REQUIRE(SUCCEEDED(compiler->Disassemble(&input, IID_PPV_ARGS(&result))) && result);
  ComPtr<IDxcBlob> text;
  REQUIRE(SUCCEEDED(result->GetResult(&text)) && text);
  const std::string_view listing(static_cast<const char*>(text->GetBufferPointer()), text->GetBufferSize());
  CHECK(listing.contains(present));
  CHECK(!listing.contains(absent));
#else
  (void)bytes;
  (void)present;
  (void)absent;
#endif
}

void golden(const char* name, const std::vector<u8>& bytes) {
  const auto hash = to_hex(blake3_128(bytes));
  std::printf("golden %s %.32s\n", name, hash.data());
  CHECK(!bytes.empty());
}

TEST(translation_option_keys) {
  std::set<std::array<u8, 32>> keys;
  for (const auto options : {Options{}, Options{.table_bounds = true}, kCompact, kFast, kCounts, kNative, kConvert,
                             Options{.sdk_layout = true}, Options{.native_f16 = true}}) {
    const auto digest =
        em::by_hash::detail::rules_digest(nullptr, {}, 0, false, em::by_hash::scoped_digests(), nullptr, &options);
    CHECK(keys.insert(digest).second);
  }
}

TEST(translation_table_bounds) {
  using S = em::shader::Shader;
  constexpr u64 reach = em::shader::kConstantsReach;
  CHECK(S::shared_row_bound(0));
  CHECK(S::shared_row_bound(4092));
  CHECK(!S::shared_row_bound(4093));
  CHECK(!S::shared_row_bound(0xffff'ffffu));
  for (u32 row = 0; row < 4096; ++row) {
    CHECK(S::shared_row_bound(row) == (reach + 16 * row <= 0x7fff'ffc0u));
  }
}

TEST(translation_minmax) {
  struct Restore {
    em::HostVendor vendor = em::host_vendor();
    ~Restore() { em::set_host_vendor(vendor); }
  } restore;
  const auto digest = [] {
    return em::by_hash::detail::rules_digest(nullptr, {}, 0, false, em::by_hash::scoped_digests(), nullptr, &kFast);
  };
  em::set_host_nvidia(false);
  const auto other = digest();
  // Export the raw result, including the zero sign.
  for (u32 op : {0x2004'0300u, 0x1e04'0300u, 0x7204'0300u, 0x7404'0300u}) {
    const Words program{op};
    em::set_host_nvidia(false);
    const auto fixed = translate(program, {});
    CHECK(translate(program, kFast) == fixed);
    em::set_host_nvidia(true);
    CHECK(digest() != other);
    CHECK(translate(program, {}) == fixed);
    const auto fast = translate(program, kFast);
    CHECK(fixed != fast);
    if (op == 0x2004'0300u) {
      instructions(fixed, "select i1", "binary.f32(i32 36,");
      instructions(fast, "binary.f32(i32 35,", "select i1");
      golden("max_off", fixed);
      golden("max_on", fast);
    }
  }
}

TEST(translation_mesh_counts) {
  // m0 = 4 vertices and 1 primitive. Export all four positions,
  // then only thread 0 exports triangle (0,1,2).
  const Words program{0xbefc'03ff,
                      0x1004,
                      0xbf90'0009,
                      0x7e00'02f2,
                      0x7e02'02ff,
                      0x0020'0400,
                      0xf800'00cf,
                      0,
                      0xd765'0002,
                      0x0001'00c1,
                      0x7da8'0481,
                      0xf800'0941,
                      1};
  const auto off = translate(program, {}, true);
  const auto on = translate(program, kCounts, true);
  CHECK(off != on);
  constexpr auto small_counts = "setMeshOutputCounts(i32 168, i32 4, i32 1)";
  constexpr auto full_counts = "setMeshOutputCounts(i32 168, i32 128, i32 128)";
  instructions(off, full_counts, small_counts);
  instructions(on, small_counts, full_counts);
  golden("mesh_off", off);
  golden("mesh_on", on);
  for (u32 bad : {0x1003u, 0x2004u, 0x1005u, 0x81004u}) {
    auto changed = program;
    changed[1] = bad;
    CHECK(translate(changed, {}, true) == translate(changed, kCounts, true));
  }
  // Four waves. Add the wave base (s3 >> 19) to the per-wave count.
  auto multi = program;
  multi[1] = 0x1080;
  multi.insert(multi.begin() + 10, {0x9004'9303, 0x4a04'0404});
  const auto reduced = translate(multi, kCounts, true, 128);
  CHECK(reduced != translate(multi, {}, true, 128));
  instructions(reduced, "setMeshOutputCounts(i32 168, i32 128, i32 1)", full_counts);
  // Without that add each wave exports its first lane. A single
  // primitive would discard three of those exports.
  multi.erase(multi.begin() + 10, multi.begin() + 12);
  CHECK(translate(multi, kCounts, true, 128) == translate(multi, {}, true, 128));
  auto missing = program;
  missing[2] = 0xbf80'0000;
  CHECK(translate(missing, {}, true) == translate(missing, kCounts, true));
  auto twice = program;
  twice.insert(twice.begin() + 3, 0xbf90'0009);
  CHECK(translate(twice, {}, true) == translate(twice, kCounts, true));
}

TEST(translation_compact_half) {
  using Bin = em::bitcode::Bin;
  const auto narrow = [](u32 bits, bool rtz) {
    return em::lower::compact_half_bits(
        bits, rtz, [](u32 x) { return x; },
        [](Bin op, u32 x, u32 y) -> u32 {
          switch (op) {
            case Bin::And:
              return x & y;
            case Bin::Or:
              return x | y;
            case Bin::Add:
              return x + y;
            case Bin::Sub:
              return x - y;
            case Bin::Shl:
              return x << y;
            case Bin::LShr:
              return x >> y;
            default:
              CHECK(false);
              return 0;
          }
        },
        [](u32 x, u32 y, u32 left, u32 right) { return x > y ? left : right; });
  };
  // Every positive finite half and its successor are exact in binary32.
  // Include the virtual successor of 65504 for the overflow midpoint.
  const auto wide = [](u32 h) {
    const int exponent = static_cast<int>(h >> 10);
    return std::ldexp(static_cast<float>((h & 1023u) + (exponent ? 1024u : 0u)), exponent ? exponent - 25 : -24);
  };
  for (u32 sign : {0u, 0x8000u}) {
    const u32 top = sign << 16;
    for (u32 h = 0; h < 0x7c00u; ++h) {
      const float a = wide(h), b = wide(h + 1);
      const u32 mid = std::bit_cast<u32>((a + b) * 0.5f);
      const u32 lo = sign | h;
      REQUIRE(narrow(top | std::bit_cast<u32>(a), false) == lo);
      REQUIRE(narrow(top | std::bit_cast<u32>(a), true) == lo);
      REQUIRE(narrow(top | (mid - 1), false) == lo);
      REQUIRE(narrow(top | mid, false) == lo + (h & 1u));
      REQUIRE(narrow(top | (mid + 1), false) == lo + 1);
      REQUIRE(narrow(top | (std::bit_cast<u32>(b) - 1), true) == lo);
    }
    for (bool rtz : {false, true}) {
      REQUIRE(narrow(top | 1u, rtz) == sign);
      REQUIRE(narrow(top | 0x7f7fffffu, rtz) == sign + (rtz ? 0x7bffu : 0x7c00u));
      REQUIRE(narrow(top | 0x7f800000u, rtz) == sign + 0x7c00u);
      for (u32 i = 0; i < 1024; ++i) REQUIRE(narrow(top | 0x7f800001u | (i << 13), rtz) == (sign | 0x7e00u | i));
    }
  }
  for (const Words& program : {Words{0x6404'0300}, Words{0xbfa4'000c, 0x6404'0300}}) {
    const auto standard = translate(program, {});
    const auto compact = translate(program, kCompact);
    CHECK(standard != compact);
  }
}

TEST(translation_convert_half) {
  struct Restore {
    em::HostVendor vendor = em::host_vendor();
    ~Restore() { em::set_host_vendor(vendor); }
  } restore;
  for (const Words& op : {Words{0x6404'0300}, Words{0xcc0e'4002, 0x1c02'0300}}) {
    for (const bool zero : {false, true}) {
      Words program = op;
      if (zero) program.insert(program.begin(), 0xbfa4'000c);
      em::set_host_nvidia(false);
      CHECK(translate(program, kConvert) == translate(program, {}));
      em::set_host_nvidia(true);
      Options no_caps = kConvert;
      no_caps.supports_f16 = false;
      CHECK(translate(program, no_caps) == translate(program, {}));
      const auto converted = translate(program, kConvert);
      const auto cast = "fptrunc float";
      const auto legacy = "legacyF32ToF16(i32 130";
      instructions(converted, zero ? legacy : cast, zero ? cast : legacy);
      instructions(converted, "legacyF16ToF32", "fadd half");
    }
  }
}

TEST(translation_native_half) {
  // add, subtract, reverse subtract, multiply, FMA, and both halves
  // of packed add, multiply and FMA. Inputs are runtime position bits.
  const Words programs[] = {{0x6404'0300},
                            {0x6604'0300},
                            {0x6804'0300},
                            {0x6a04'0300},
                            {0xd74b'0002, 0x0402'0300},
                            {0xcc0f'0002, 0x1802'0300},
                            {0xcc10'0002, 0x1802'0300},
                            {0xcc0e'4002, 0x1c02'0300}};
  for (const auto& program : programs) {
    const auto off = translate(program, {});
    const auto on = translate(program, kNative);
    CHECK(off != on);
    const auto container = sh::Container::parse(on);
    REQUIRE(container.has_value());
    const auto* flags = container->part(sh::fourcc::kSfi0);
    REQUIRE(flags && flags->data.size() == 8);
    CHECK((flags->data[2] & 4) != 0);
    CHECK(translate(program, Options{.native_f16 = true}) == off);
    if (program == programs[0] || program == programs[7]) {
      const auto native = program == programs[0] ? "fadd half" : "tertiary.f16(i32 46,";
      instructions(off, "legacyF16ToF32", native);
      instructions(on, native, "fast half");
      instructions(on, "fptrunc float", "fpext float");
      golden("half_off", off);
      golden("half_on", on);
    }
    auto rtz = program;
    rtz.insert(rtz.begin(), 0xbfa4'000c);
    CHECK(translate(rtz, {}) == translate(rtz, kNative));
  }
  // Directed rounding, an unknown MODE write and an output clamp.
  for (u32 mode : {0xbfa4'0004u, 0xbfa4'0008u, 0xb980'0881u}) {
    const Words changed{mode, 0x6404'0300};
    CHECK(translate(changed, {}) == translate(changed, kNative));
  }
  const Words clamp{0xd74b'8002, 0x0402'0300};
  CHECK(translate(clamp, {}) == translate(clamp, kNative));
  const Words min16{0x7404'0300};
  CHECK(translate(min16, {}) == translate(min16, kNative));
}

constexpr u32 kOptRelMask = 128u;

struct ScopedRelMask {
  explicit ScopedRelMask(u32 extra) noexcept { em::bitcode::opt::set_extra_passes_for_test(extra); }
  ~ScopedRelMask() { em::bitcode::opt::set_extra_passes_for_test(0); }
};

TEST(opt_facts_zero_heap_oracle_parity) {
  namespace bc = em::bitcode;
  bc::Module m;
  const bc::Ty void_t = m.void_ty();
  const bc::Ty i32t = m.int_ty(32);
  m.function("main", m.func_ty(void_t, {}), std::nullopt, true);
  const bc::Ty load_ty = m.func_ty(i32t, {i32t, i32t});
  m.ptr(load_ty);
  const bc::V load_fn = m.function("dx.op.rawBufferLoad.i32", load_ty, bc::Attr::ReadOnly, false);
  const bc::Ty store_ty = m.func_ty(void_t, {i32t, i32t, i32t});
  m.ptr(store_ty);
  const bc::V store_fn = m.function("dx.op.rawBufferStore.i32", store_ty, std::nullopt, false);

  const usize entry = m.new_block();
  const usize taken = m.new_block();
  const usize other = m.new_block();
  const usize join = m.new_block();
  const bc::V a = m.call(entry, load_fn, {m.i32_const(139), m.i32_const(0)});
  const bc::V b = m.call(entry, load_fn, {m.i32_const(139), m.i32_const(4)});
  const bc::V c = m.call(entry, load_fn, {m.i32_const(139), m.i32_const(8)});
  const bc::V lt = m.cmp(entry, bc::pred::kSlt, a, b);
  const bc::V eq = m.cmp(entry, bc::pred::kEq, b, c);
  const bc::V neq = m.bin(entry, bc::Bin::Xor, eq, m.bool_const(true));
  const bc::V cond = m.bin(entry, bc::Bin::And, lt, neq);
  m.terminate(entry, bc::Term::cond_br(cond, taken, other));

  // Opposite predicates fold in `taken` and do not leak into `other` or `join`.
  const bc::V opp1 = m.cmp(taken, bc::pred::kSge, a, b);
  const bc::V opp2 = m.cmp(taken, bc::pred::kNe, b, c);
  m.call(taken, store_fn, {m.i32_const(140), m.i32_const(0), m.cast(taken, bc::Cast::ZExt, opp1, i32t)});
  m.call(taken, store_fn, {m.i32_const(140), m.i32_const(4), m.cast(taken, bc::Cast::ZExt, opp2, i32t)});
  m.terminate(taken, bc::Term::br(join));

  const bc::V sib = m.cmp(other, bc::pred::kSge, a, b);
  m.call(other, store_fn, {m.i32_const(140), m.i32_const(8), m.cast(other, bc::Cast::ZExt, sib, i32t)});
  m.terminate(other, bc::Term::br(join));

  const bc::V after = m.cmp(join, bc::pred::kNe, b, c);
  m.call(join, store_fn, {m.i32_const(140), m.i32_const(12), m.cast(join, bc::Cast::ZExt, after, i32t)});
  m.terminate(join, bc::Term::ret());

  (void)bc::opt::take_facts_cmp_folds_for_test();
  m.optimise(bc::opt::kModule);
  CHECK(bc::opt::take_facts_cmp_folds_for_test() == 2);
  CHECK(m.write().has_value());
}

TEST(opt_relmask_float_nan_and_signed_zero) {
  namespace bc = em::bitcode;
  // 1. Ordered negation !(x <_o y) allows NaN: uge folds to true, oge stays
  // dynamic until ord(x, y) is also established; swapped ole(y, x) then folds.
  {
    bc::Module m;
    const bc::Ty void_t = m.void_ty();
    const bc::Ty i32t = m.int_ty(32);
    const bc::Ty f32t = m.float_ty();
    m.function("main", m.func_ty(void_t, {}), std::nullopt, true);
    const bc::Ty fload_ty = m.func_ty(f32t, {i32t, i32t});
    m.ptr(fload_ty);
    const bc::V fload = m.function("dx.op.rawBufferLoad.f32", fload_ty, bc::Attr::ReadOnly, false);
    const bc::Ty store_ty = m.func_ty(void_t, {i32t, i32t, i32t});
    m.ptr(store_ty);
    const bc::V store = m.function("dx.op.rawBufferStore.i32", store_ty, std::nullopt, false);

    const usize entry = m.new_block();
    const usize t1 = m.new_block();
    const usize f1 = m.new_block();
    const usize f1_ord = m.new_block();
    const usize exit = m.new_block();
    const bc::V x = m.call(entry, fload, {m.i32_const(139), m.i32_const(0)});
    const bc::V y = m.call(entry, fload, {m.i32_const(139), m.i32_const(4)});
    m.terminate(entry, bc::Term::cond_br(m.cmp(entry, bc::pred::kOlt, x, y), t1, f1));
    m.terminate(t1, bc::Term::br(exit));

    const bc::V uge = m.cmp(f1, bc::pred::kUge, x, y);
    const bc::V oge_maybe_nan = m.cmp(f1, bc::pred::kOge, x, y);
    m.call(f1, store, {m.i32_const(140), m.i32_const(0), m.cast(f1, bc::Cast::ZExt, uge, i32t)});
    m.call(f1, store, {m.i32_const(140), m.i32_const(4), m.cast(f1, bc::Cast::ZExt, oge_maybe_nan, i32t)});
    m.terminate(f1, bc::Term::cond_br(m.cmp(f1, bc::pred::kOrd, x, y), f1_ord, exit));

    const bc::V oge_ord = m.cmp(f1_ord, bc::pred::kOge, x, y);
    const bc::V ole_flip = m.cmp(f1_ord, bc::pred::kOle, y, x);
    m.call(f1_ord, store, {m.i32_const(140), m.i32_const(8), m.cast(f1_ord, bc::Cast::ZExt, oge_ord, i32t)});
    m.call(f1_ord, store, {m.i32_const(140), m.i32_const(12), m.cast(f1_ord, bc::Cast::ZExt, ole_flip, i32t)});
    m.terminate(f1_ord, bc::Term::br(exit));
    m.terminate(exit, bc::Term::ret());

    bc::Module base = m;
    (void)bc::opt::take_facts_cmp_folds_for_test();
    base.optimise(bc::opt::kModule);
    const u64 base_folds = bc::opt::take_facts_cmp_folds_for_test();

    (void)bc::opt::take_facts_cmp_folds_for_test();
    m.optimise(bc::opt::kModule | kOptRelMask);
    const u64 rel_folds = bc::opt::take_facts_cmp_folds_for_test();
    // Base folds only `uge` (opposite of `olt`); RelMask also folds `oge_ord` and `ole_flip`,
    // while leaving `oge_maybe_nan` unfolded because x or y could be NaN in `f1`.
    CHECK(base_folds == 1);
    CHECK(rel_folds == 3);
    CHECK(m.write().has_value());
  }

  // 2. Signed-zero preservation: x ==_o +0.0f folds FCmp predicates (including
  // against -0.0f), but never replaces x itself with +0.0f.
  {
    bc::Module m;
    const bc::Ty void_t = m.void_ty();
    const bc::Ty i32t = m.int_ty(32);
    const bc::Ty f32t = m.float_ty();
    m.function("main", m.func_ty(void_t, {}), std::nullopt, true);
    const bc::Ty fload_ty = m.func_ty(f32t, {i32t, i32t});
    m.ptr(fload_ty);
    const bc::V fload = m.function("dx.op.rawBufferLoad.f32", fload_ty, bc::Attr::ReadOnly, false);
    const bc::Ty store_ty = m.func_ty(void_t, {i32t, i32t, i32t});
    m.ptr(store_ty);
    const bc::V store = m.function("dx.op.rawBufferStore.i32", store_ty, std::nullopt, false);

    const usize entry = m.new_block();
    const usize taken = m.new_block();
    const usize exit = m.new_block();
    const bc::V x = m.call(entry, fload, {m.i32_const(139), m.i32_const(0)});
    const bc::V pos_zero = m.f32_const(0x0000'0000u);
    const bc::V neg_zero = m.f32_const(0x8000'0000u);
    m.terminate(entry, bc::Term::cond_br(m.cmp(entry, bc::pred::kOeq, x, pos_zero), taken, exit));

    const bc::V eq_neg_zero = m.cmp(taken, bc::pred::kOeq, x, neg_zero);
    const bc::V uno_self = m.cmp(taken, bc::pred::kUno, x, x);
    const bc::V raw_bits = m.cast(taken, bc::Cast::Bitcast, x, i32t);
    m.call(taken, store, {m.i32_const(140), m.i32_const(0), m.cast(taken, bc::Cast::ZExt, eq_neg_zero, i32t)});
    m.call(taken, store, {m.i32_const(140), m.i32_const(4), m.cast(taken, bc::Cast::ZExt, uno_self, i32t)});
    m.call(taken, store, {m.i32_const(140), m.i32_const(8), raw_bits});
    m.terminate(taken, bc::Term::br(exit));
    m.terminate(exit, bc::Term::ret());

    (void)bc::opt::take_facts_cmp_folds_for_test();
    m.optimise(bc::opt::kModule | kOptRelMask);
    CHECK(bc::opt::take_facts_cmp_folds_for_test() == 2);
    // Replace `raw_bits` with constant 0 in a reference module: the optimised
    // module must NOT match it, because `x` (potentially -0.0f) stayed intact.
    bc::Module clobbered;
    const bc::Ty cv = clobbered.void_ty();
    const bc::Ty ci = clobbered.int_ty(32);
    const bc::Ty cf = clobbered.float_ty();
    clobbered.function("main", clobbered.func_ty(cv, {}), std::nullopt, true);
    const bc::Ty cfl = clobbered.func_ty(cf, {ci, ci});
    clobbered.ptr(cfl);
    const bc::V cfl_fn = clobbered.function("dx.op.rawBufferLoad.f32", cfl, bc::Attr::ReadOnly, false);
    const bc::Ty cst = clobbered.func_ty(cv, {ci, ci, ci});
    clobbered.ptr(cst);
    const bc::V cst_fn = clobbered.function("dx.op.rawBufferStore.i32", cst, std::nullopt, false);
    const usize ce = clobbered.new_block();
    const usize ct = clobbered.new_block();
    const usize cx_blk = clobbered.new_block();
    const bc::V cx = clobbered.call(ce, cfl_fn, {clobbered.i32_const(139), clobbered.i32_const(0)});
    clobbered.terminate(ce,
                        bc::Term::cond_br(clobbered.cmp(ce, bc::pred::kOeq, cx, clobbered.f32_const(0)), ct, cx_blk));
    clobbered.call(ct, cst_fn, {clobbered.i32_const(140), clobbered.i32_const(0), clobbered.i32_const(1)});
    clobbered.call(ct, cst_fn, {clobbered.i32_const(140), clobbered.i32_const(4), clobbered.i32_const(0)});
    clobbered.call(ct, cst_fn, {clobbered.i32_const(140), clobbered.i32_const(8), clobbered.i32_const(0)});
    clobbered.terminate(ct, bc::Term::br(cx_blk));
    clobbered.terminate(cx_blk, bc::Term::ret());
    clobbered.optimise(bc::opt::kModule);
    CHECK(m.write() != clobbered.write());
  }
}

TEST(opt_relmask_signed_unsigned_coupling_and_vrp) {
  namespace bc = em::bitcode;
  bc::Module m;
  const bc::Ty void_t = m.void_ty();
  const bc::Ty i32t = m.int_ty(32);
  m.function("main", m.func_ty(void_t, {}), std::nullopt, true);
  const bc::Ty load_ty = m.func_ty(i32t, {i32t, i32t});
  m.ptr(load_ty);
  const bc::V load = m.function("dx.op.rawBufferLoad.i32", load_ty, bc::Attr::ReadOnly, false);
  const bc::Ty store_ty = m.func_ty(void_t, {i32t, i32t, i32t});
  m.ptr(store_ty);
  const bc::V store = m.function("dx.op.rawBufferStore.i32", store_ty, std::nullopt, false);

  const usize entry = m.new_block();
  const usize in_range = m.new_block();
  const usize out_of_range = m.new_block();
  const usize exit = m.new_block();
  const bc::V idx = m.call(entry, load, {m.i32_const(139), m.i32_const(0)});
  const bc::V a = m.call(entry, load, {m.i32_const(139), m.i32_const(4)});
  const bc::V b = m.call(entry, load, {m.i32_const(139), m.i32_const(8)});
  // idx >=_s 0 && idx <_s 16 && idx != 0 && a <=_s b && a >=_s b -> idx in [1, 15], a == b.
  const bc::V c1 = m.cmp(entry, bc::pred::kSge, idx, m.i32_const(0));
  const bc::V c2 = m.cmp(entry, bc::pred::kSlt, idx, m.i32_const(16));
  const bc::V c3 = m.cmp(entry, bc::pred::kNe, idx, m.i32_const(0));
  const bc::V c4 = m.cmp(entry, bc::pred::kSle, a, b);
  const bc::V c5 = m.cmp(entry, bc::pred::kSge, a, b);
  const bc::V g12 = m.bin(entry, bc::Bin::And, c1, c2);
  const bc::V g123 = m.bin(entry, bc::Bin::And, g12, c3);
  const bc::V g45 = m.bin(entry, bc::Bin::And, c4, c5);
  const bc::V guard = m.bin(entry, bc::Bin::And, g123, g45);
  m.terminate(entry, bc::Term::cond_br(guard, in_range, out_of_range));

  const bc::V q_uge1 = m.cmp(in_range, bc::pred::kIuge, idx, m.i32_const(1));
  const bc::V q_ult64 = m.cmp(in_range, bc::pred::kIult, idx, m.i32_const(64));
  const bc::V q_eq16 = m.cmp(in_range, bc::pred::kEq, idx, m.i32_const(16));
  const bc::V q_ab_ule = m.cmp(in_range, bc::pred::kIule, a, b);
  const bc::V q_ba_ugt = m.cmp(in_range, bc::pred::kIugt, b, a);
  for (u32 k = 0; const bc::V q : {q_uge1, q_ult64, q_eq16, q_ab_ule, q_ba_ugt}) {
    m.call(in_range, store, {m.i32_const(140), m.i32_const(k * 4), m.cast(in_range, bc::Cast::ZExt, q, i32t)});
    ++k;
  }
  m.terminate(in_range, bc::Term::br(exit));

  // Sibling block must not inherit `in_range`'s VRP bounds.
  const bc::V q_sib = m.cmp(out_of_range, bc::pred::kIult, idx, m.i32_const(64));
  m.call(out_of_range, store, {m.i32_const(140), m.i32_const(32), m.cast(out_of_range, bc::Cast::ZExt, q_sib, i32t)});
  m.terminate(out_of_range, bc::Term::br(exit));
  m.terminate(exit, bc::Term::ret());

  (void)bc::opt::take_facts_cmp_folds_for_test();
  m.optimise(bc::opt::kModule | kOptRelMask);
  CHECK(bc::opt::take_facts_cmp_folds_for_test() == 5);
  CHECK(m.write().has_value());
}

TEST(opt_relmask_end_to_end_dxil_validates) {
  // v_cmp_gt_f32 vcc, v0, v1; s_cbranch_vccz +2; v_cmp_le_f32 vcc, v0, v1; v_cndmask_b32 v2, v0, v1, vcc
  const Words program{0x7c08'0300, 0xbf86'0002, 0x7c06'0300, 0x0204'0300};
  (void)em::bitcode::opt::take_facts_cmp_folds_for_test();
  const auto off = translate(program, {});
  const u64 off_folds = em::bitcode::opt::take_facts_cmp_folds_for_test();

  std::vector<u8> on;
  u64 on_folds = 0;
  {
    const ScopedRelMask scope(kOptRelMask);
    (void)em::bitcode::opt::take_facts_cmp_folds_for_test();
    on = translate(program, {});
    on_folds = em::bitcode::opt::take_facts_cmp_folds_for_test();
  }
  CHECK(off_folds == 0);
  CHECK(on_folds >= 1);
  CHECK(on.size() <= off.size());
  CHECK(on != off);
  instructions(off, "fcmp ole", "no_such_op");
  instructions(on, "fcmp ogt", "fcmp ole");
}

TEST(opt_relmask_float_undo_crossed_bounds_and_switch_registered) {
  bool switch_registered = false;
  for (const std::string_view name : sh::kSwitches) {
    if (name == "LARP_SHADER_RELMASK") switch_registered = true;
  }
  CHECK(switch_registered);

  // Regression for FloatUndo unwind when unordered bounds cross (ugt 5.0f ->
  // ult 2.0f leaves lo=5.0f > hi=2.0f with can_nan=true, can_ord=false), a
  // second float `y` allocates slot 1, and `ord x, x` flips can_nan -> false.
  namespace bc = em::bitcode;
  bc::Module m;
  const bc::Ty void_t = m.void_ty();
  const bc::Ty i32t = m.int_ty(32);
  const bc::Ty f32t = m.float_ty();
  m.function("main", m.func_ty(void_t, {}), std::nullopt, true);
  const bc::Ty fload_ty = m.func_ty(f32t, {i32t, i32t});
  m.ptr(fload_ty);
  const bc::V fload = m.function("dx.op.rawBufferLoad.f32", fload_ty, bc::Attr::ReadOnly, false);
  const bc::Ty store_ty = m.func_ty(void_t, {i32t, i32t, i32t});
  m.ptr(store_ty);
  const bc::V store = m.function("dx.op.rawBufferStore.i32", store_ty, std::nullopt, false);

  const usize entry = m.new_block();
  const usize b1 = m.new_block();
  const usize b_sib = m.new_block();
  const usize b2 = m.new_block();
  const usize b1_else = m.new_block();
  const usize b3 = m.new_block();
  const usize b2_else = m.new_block();
  const usize b2_else_ylt = m.new_block();
  const usize b2_else_yge = m.new_block();
  const usize exit = m.new_block();

  const bc::V x = m.call(entry, fload, {m.i32_const(139), m.i32_const(0)});
  const bc::V y = m.call(entry, fload, {m.i32_const(139), m.i32_const(4)});
  const bc::V f_neg1 = m.f32_const(std::bit_cast<u32>(-1.0f));
  const bc::V f_zero = m.f32_const(std::bit_cast<u32>(0.0f));
  const bc::V f_two = m.f32_const(std::bit_cast<u32>(2.0f));
  const bc::V f_four = m.f32_const(std::bit_cast<u32>(4.0f));
  const bc::V f_five = m.f32_const(std::bit_cast<u32>(5.0f));

  // Define cy and cx_ord in entry (where x and y are TOP) so cx_ord is not
  // pre-folded before b3's learn(g_b3, true) runs on x's crossed-bounds slot.
  const bc::V cy = m.cmp(entry, bc::pred::kOgt, y, f_zero);
  const bc::V cx_ord = m.cmp(entry, bc::pred::kOrd, x, x);
  const bc::V g_b3 = m.bin(entry, bc::Bin::And, cy, cx_ord);

  // entry: ugt x, 5.0f -> b1 (true), b_sib (false: ordered x <= 5.0f).
  m.terminate(entry, bc::Term::cond_br(m.cmp(entry, bc::pred::kUgt, x, f_five), b1, b_sib));

  // b1: ult x, 2.0f -> b2 (true: x is NaN, lo=5 > hi=2, can_ord=false), b1_else (false: ordered x > 5.0f).
  m.terminate(b1, bc::Term::cond_br(m.cmp(b1, bc::pred::kUlt, x, f_two), b2, b1_else));

  // b2: g_b3 (y > 0.0f && ord(x, x)) -> b3 (allocates slot 1 for y, then flips x.can_nan -> false), b2_else.
  m.terminate(b2, bc::Term::cond_br(g_b3, b3, b2_else));

  m.call(b3, store, {m.i32_const(140), m.i32_const(0), m.i32_const(99)});
  m.terminate(b3, bc::Term::br(exit));

  // b2_else: after unwinding b3, x must still be known NaN (2 folds), while y unwound to TOP (not folded)
  // and can safely allocate slot 1 again on its own branch without stack desync.
  const bc::V q_x_uno = m.cmp(b2_else, bc::pred::kUno, x, f_zero);
  const bc::V q_x_ord = m.cmp(b2_else, bc::pred::kOrd, x, f_zero);
  const bc::V q_y_live = m.cmp(b2_else, bc::pred::kOgt, y, f_four);
  m.call(b2_else, store, {m.i32_const(140), m.i32_const(4), m.cast(b2_else, bc::Cast::ZExt, q_x_uno, i32t)});
  m.call(b2_else, store, {m.i32_const(140), m.i32_const(8), m.cast(b2_else, bc::Cast::ZExt, q_x_ord, i32t)});
  m.call(b2_else, store, {m.i32_const(140), m.i32_const(12), m.cast(b2_else, bc::Cast::ZExt, q_y_live, i32t)});
  m.terminate(b2_else, bc::Term::cond_br(m.cmp(b2_else, bc::pred::kOlt, y, f_neg1), b2_else_ylt, b2_else_yge));

  const bc::V q_y_oge0 = m.cmp(b2_else_ylt, bc::pred::kOge, y, f_zero);  // folds to false (3rd fold)
  m.call(b2_else_ylt, store, {m.i32_const(140), m.i32_const(16), m.cast(b2_else_ylt, bc::Cast::ZExt, q_y_oge0, i32t)});
  m.terminate(b2_else_ylt, bc::Term::br(exit));
  m.terminate(b2_else_yge, bc::Term::br(exit));

  // b1_else: ordered x > 5.0f -> ogt(x, 4.0f) == true, uno(x, x) == false (folds 4 & 5).
  const bc::V q_gt4 = m.cmp(b1_else, bc::pred::kOgt, x, f_four);
  const bc::V q_nan = m.cmp(b1_else, bc::pred::kUno, x, x);
  m.call(b1_else, store, {m.i32_const(140), m.i32_const(20), m.cast(b1_else, bc::Cast::ZExt, q_gt4, i32t)});
  m.call(b1_else, store, {m.i32_const(140), m.i32_const(24), m.cast(b1_else, bc::Cast::ZExt, q_nan, i32t)});
  m.terminate(b1_else, bc::Term::br(exit));

  // b_sib: ordered x <= 5.0f -> ole(x, 5.0f) == true (6th fold).
  const bc::V q_le5 = m.cmp(b_sib, bc::pred::kOle, x, f_five);
  m.call(b_sib, store, {m.i32_const(140), m.i32_const(28), m.cast(b_sib, bc::Cast::ZExt, q_le5, i32t)});
  m.terminate(b_sib, bc::Term::br(exit));
  m.terminate(exit, bc::Term::ret());

  (void)bc::opt::take_facts_cmp_folds_for_test();
  m.optimise(bc::opt::kModule | kOptRelMask);
  CHECK(bc::opt::take_facts_cmp_folds_for_test() == 6);
  CHECK(m.write().has_value());
}
}  // namespace
