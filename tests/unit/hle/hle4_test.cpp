// Unit tests for the fourth batch of the runtime: net, dsp, audio.
//
// What is tested is what the Rust modules hold:
// * net: reading and showing addresses and names, and the decisions made on
//   them (loopback or not, lookups, bind narrowing). net.rs maps no socket
//   options, so there is nothing of that kind to test. No test calls into
//   Winsock or WinHTTP.
// * dsp: the partitioned convolution against a direct transform written
//   from the Rust formulas (the module has no filter or resampler), the
//   stream description rules, and the command/status protocol.
// * audio: the device address ranges, context bit fields, the heap exports,
//   the coprocessor's message queue, XMA packet headers through
//   larp/formats/xma.h, and an XMA context whose input is empty (the
//   decoder thread reports the end of input). audio.rs has no mixing
//   helpers; its only sample conversion is the decoder's 16-bit output.
//   Nothing needs an audio device.
// Nothing is written to disk.
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/formats/xma.h"
#include "larp/hle/modules/audio.h"
#include "larp/hle/modules/dsp.h"
#include "larp/hle/modules/net.h"
#include "larp/hle/modules/xasync.h"

using namespace larp;
namespace net = larp::hle::net;
namespace dsp = larp::hle::dsp;
namespace audio = larp::hle::audio;
using larp::hle::xasync::kInvalidArg;
using larp::hle::xgameruntime::kOk;

// net.

TEST(net_parse_ipv4) {
  using net::detail::parse_ip;
  const auto a = parse_ip("127.0.0.1");
  REQUIRE(a.has_value());
  CHECK(!a->v6);
  CHECK(*a == net::detail::ipv4(127, 0, 0, 1));
  CHECK(parse_ip("0.0.0.0").has_value());
  CHECK(parse_ip("255.255.255.255").has_value());
  // As Rust's parser: four parts, decimal, no leading zeros.
  CHECK(!parse_ip("127.1").has_value());
  CHECK(!parse_ip("01.2.3.4").has_value());
  CHECK(!parse_ip("256.1.1.1").has_value());
  CHECK(!parse_ip("1.2.3.4.5").has_value());
  CHECK(!parse_ip("1.2.3.4:").has_value());
  CHECK(!parse_ip("0x7f.0.0.1").has_value());
  CHECK(!parse_ip("1.2.3.").has_value());
  CHECK(!parse_ip(" 1.2.3.4").has_value());
  CHECK(!parse_ip("").has_value());
}

TEST(net_parse_ipv6) {
  using net::detail::parse_ip;
  const auto one = parse_ip("::1");
  REQUIRE(one.has_value());
  CHECK(one->v6);
  CHECK(one->bytes[15] == 1);
  CHECK(*parse_ip("0:0:0:0:0:0:0:1") == *one);
  CHECK(parse_ip("::").has_value());
  CHECK(parse_ip("1::").has_value());
  const auto mid = parse_ip("1::2:3");
  REQUIRE(mid.has_value());
  CHECK(mid->bytes[1] == 1);
  CHECK(mid->bytes[13] == 2);
  CHECK(mid->bytes[15] == 3);
  const auto tail = parse_ip("1:2:3:4:5:6:1.2.3.4");
  REQUIRE(tail.has_value());
  CHECK(tail->bytes[12] == 1);
  CHECK(tail->bytes[15] == 4);
  const auto mapped = parse_ip("::FFFF:127.0.0.1");
  REQUIRE(mapped.has_value());
  CHECK(mapped->bytes[10] == 0xff);
  CHECK(mapped->bytes[12] == 127);
  CHECK(!parse_ip(":::").has_value());
  CHECK(!parse_ip("1:2:3:4:5:6:7:8:9").has_value());
  CHECK(!parse_ip("1:2:3:4:5:6:7").has_value());
  CHECK(!parse_ip("12345::").has_value());
  CHECK(!parse_ip("::1%1").has_value());
  CHECK(!parse_ip("[::1]").has_value());
  CHECK(!parse_ip("1.2.3.4::").has_value());
  CHECK(!parse_ip("1::2::3").has_value());
  CHECK(!parse_ip("1:2:3:4:5:6:7::8").has_value());
}

TEST(net_show_addresses) {
  using net::detail::parse_ip;
  using net::detail::to_string;
  CHECK(to_string(*parse_ip("10.20.30.40")) == "10.20.30.40");
  CHECK(to_string(*parse_ip("::")) == "::");
  CHECK(to_string(*parse_ip("0:0:0:0:0:0:0:1")) == "::1");
  CHECK(to_string(*parse_ip("2001:0DB8:0:0:0:0:0:1")) == "2001:db8::1");
  // The first longest run of zeros is compressed; a single zero is not.
  CHECK(to_string(*parse_ip("1:0:0:2:0:0:0:3")) == "1:0:0:2::3");
  CHECK(to_string(*parse_ip("1:0:0:2:3:0:0:4")) == "1::2:3:0:0:4");
  CHECK(to_string(*parse_ip("1:0:2:3:4:5:6:7")) == "1:0:2:3:4:5:6:7");
  CHECK(to_string(*parse_ip("::ffff:1.2.3.4")) == "::ffff:1.2.3.4");
  CHECK(to_string(net::detail::SocketAddr{*parse_ip("127.0.0.1"), 8080}) == "127.0.0.1:8080");
  CHECK(to_string(net::detail::SocketAddr{*parse_ip("::1"), 80}) == "[::1]:80");
}

TEST(net_sockaddr) {
  using net::detail::socket_addr;
  u8 v4[16] = {};
  v4[0] = 2;  // AF_INET, little endian
  v4[2] = 0x1F;
  v4[3] = 0x90;  // port 8080, network order
  v4[4] = 127;
  v4[7] = 1;
  const auto a = socket_addr(v4, 16);
  REQUIRE(a.has_value());
  CHECK(a->port == 8080);
  CHECK(a->ip == net::detail::ipv4(127, 0, 0, 1));
  CHECK(!socket_addr(v4, 15).has_value());
  CHECK(!socket_addr(v4, -1).has_value());
  CHECK(!socket_addr(nullptr, 16).has_value());

  u8 v6[28] = {};
  v6[0] = 23;  // AF_INET6
  v6[3] = 80;
  v6[23] = 1;
  const auto b = socket_addr(v6, 28);
  REQUIRE(b.has_value());
  CHECK(b->ip.v6);
  CHECK(b->port == 80);
  CHECK(net::detail::loopback(b->ip));
  CHECK(!socket_addr(v6, 27).has_value());

  u8 other[32] = {};
  other[0] = 1;  // AF_UNIX
  CHECK(!socket_addr(other, 32).has_value());
}

TEST(net_raw_ip) {
  using net::detail::raw_ip;
  const char v4[4] = {127, 0, 0, 2};
  const auto a = raw_ip(v4, 4, 2);
  REQUIRE(a.has_value());
  CHECK(net::detail::loopback(*a));
  CHECK(!raw_ip(v4, 3, 2).has_value());
  CHECK(!raw_ip(v4, 4, 23).has_value());
  CHECK(!raw_ip(v4, 4, -1).has_value());
  CHECK(!raw_ip(v4, 4, 0x10002).has_value());
  CHECK(!raw_ip(nullptr, 4, 2).has_value());
  char v6[16] = {};
  v6[15] = 1;
  const auto b = raw_ip(v6, 16, 23);
  REQUIRE(b.has_value());
  CHECK(b->v6);
  CHECK(net::detail::loopback(*b));
}

TEST(net_loopback_and_names) {
  using namespace net::detail;
  CHECK(loopback(*parse_ip("127.0.0.1")));
  CHECK(loopback(*parse_ip("127.255.0.9")));
  CHECK(loopback(*parse_ip("::1")));
  CHECK(loopback(*parse_ip("::ffff:127.0.0.1")));
  CHECK(!loopback(*parse_ip("::ffff:10.0.0.1")));
  CHECK(!loopback(*parse_ip("128.0.0.1")));
  CHECK(!loopback(*parse_ip("::2")));
  CHECK(!loopback(*parse_ip("0.0.0.0")));
  CHECK(unspecified(*parse_ip("0.0.0.0")));
  CHECK(unspecified(*parse_ip("::")));
  CHECK(!unspecified(*parse_ip("::ffff:0.0.0.0")));

  CHECK(loopback_name("localhost"));
  CHECK(loopback_name("LocalHost"));
  CHECK(loopback_name("127.9.9.9"));
  CHECK(loopback_name("[::1]"));
  CHECK(loopback_name("[[::1]]"));
  CHECK(!loopback_name("localhost."));
  CHECK(!loopback_name("example.com"));
  CHECK(!loopback_name("8.8.8.8"));
  CHECK(!loopback_name("127.1"));
  CHECK(!loopback_name(""));

  CHECK(lookup_allowed(""));
  CHECK(lookup_allowed("LOCALHOST"));
  CHECK(lookup_allowed("8.8.8.8"));
  CHECK(lookup_allowed("2001:db8::1"));
  CHECK(!lookup_allowed("example.com"));
  CHECK(!lookup_allowed("[::1]"));

  CHECK(connect_name_error("localhost") == 0);
  CHECK(connect_name_error("127.0.0.1") == 0);
  CHECK(connect_name_error("8.8.8.8") == net::kNetUnreach);
  CHECK(connect_name_error("example.com") == net::kHostNotFound);
}

TEST(net_bind_narrowing) {
  using net::detail::Bind;
  using net::detail::bind_target;
  std::vector<u8> local;
  u8 any4[16] = {};
  any4[0] = 2;
  any4[3] = 80;
  CHECK(bind_target(any4, 16, local) == Bind::Narrow);
  REQUIRE(local.size() == 16);
  CHECK(local[0] == 2 && local[3] == 80);
  CHECK(local[4] == 127 && local[5] == 0 && local[6] == 0 && local[7] == 1);

  u8 any6[28] = {};
  any6[0] = 23;
  CHECK(bind_target(any6, 28, local) == Bind::Narrow);
  REQUIRE(local.size() == 28);
  CHECK(local[23] == 1);
  CHECK(local[22] == 0);

  u8 lo[16] = {};
  lo[0] = 2;
  lo[4] = 127;
  lo[7] = 1;
  CHECK(bind_target(lo, 16, local) == Bind::Pass);

  u8 lan[16] = {};
  lan[0] = 2;
  lan[4] = 10;
  lan[7] = 1;
  CHECK(bind_target(lan, 16, local) == Bind::Block);
  CHECK(bind_target(nullptr, 16, local) == Bind::Block);
  CHECK(bind_target(any4, 8, local) == Bind::Block);
}

TEST(net_utf8) {
  using net::detail::utf8_lossy;
  CHECK(utf8_lossy(L"localhost") == "localhost");
  CHECK(utf8_lossy(L"\x00E9") == "\xC3\xA9");
  CHECK(utf8_lossy(L"\x20AC") == "\xE2\x82\xAC");
  const wchar_t pair[] = {static_cast<wchar_t>(0xD83D), static_cast<wchar_t>(0xDE00), 0};
  CHECK(utf8_lossy(pair) == "\xF0\x9F\x98\x80");
  const wchar_t lone[] = {static_cast<wchar_t>(0xD83D), L'a', 0};
  CHECK(utf8_lossy(lone) == "\xEF\xBF\xBD" "a");
}

TEST(net_module_table) {
  const auto m = net::module();
  CHECK(m.name == "net");
  CHECK(m.serves("ws2_32.dll"));
  CHECK(m.serves("winhttp.dll"));
  CHECK(m.exports.size() == 38);
  uptr by_name = 0;
  uptr by_ordinal = 0;
  for (const auto& e : m.exports) {
    if (e.name == "connect") by_name = e.address;
    if (e.name == "#4") by_ordinal = e.address;
  }
  CHECK(by_name != 0);
  CHECK(by_name == by_ordinal);
}

// dsp.

namespace {

bool dsp_done(const dsp::Status* status, u32 ticket);

constexpr usize kBlock = dsp::kBlockSize;
constexpr usize kN = 2 * kBlock;

struct Lcg {
  u32 state;
  float next() {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<i32>(state >> 8) - (1 << 23)) / static_cast<float>(1 << 23);
  }
};

using Cd = std::complex<double>;

// e^(sign * 2 pi i k / N), k taken modulo N.
struct Roots {
  std::vector<Cd> w;
  Roots() : w(kN) {
    for (usize k = 0; k < kN; ++k) {
      const double a = 2.0 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(kN);
      w[k] = Cd(std::cos(a), std::sin(a));
    }
  }
  Cd forward(usize k) const { return std::conj(w[k % kN]); }
  Cd inverse(usize k) const { return w[k % kN]; }
};

// Bins 0..1024 of the block zero-padded to 2048 samples.
std::vector<Cd> spectrum(const Roots& roots, const std::vector<float>& x) {
  std::vector<Cd> out(kBlock);
  for (usize b = 0; b < kBlock; ++b) {
    Cd sum = 0.0;
    for (usize n = 0; n < kBlock; ++n) sum += static_cast<double>(x[n]) * roots.forward(b * n);
    out[b] = sum;
  }
  return out;
}

// The Rust's output for an accumulated half spectrum: mirrored (bin 1024
// zero), inverse transformed, the second half scaled by 2/N and the gain
// ramp.
std::vector<double> reference_output(const Roots& roots, const std::vector<Cd>& acc, double g0, double g1) {
  std::vector<Cd> full(kN, Cd(0.0, 0.0));
  for (usize b = 0; b < kBlock; ++b) full[b] = acc[b];
  for (usize b = 1; b < kBlock; ++b) full[kN - b] = std::conj(acc[b]);
  std::vector<double> out(kBlock);
  for (usize i = 0; i < kBlock; ++i) {
    Cd sum = 0.0;
    for (usize b = 0; b < kN; ++b) sum += full[b] * roots.inverse(b * (kBlock + i));
    const double g = g0 + (g1 - g0) * static_cast<double>(i) / static_cast<double>(kBlock);
    out[i] = sum.real() * (2.0 / static_cast<double>(kN)) * g;
  }
  return out;
}

Cd bin(const std::vector<float>& partitioned, usize partition, usize b) {
  return Cd(partitioned[partition * kN + 2 * b], partitioned[partition * kN + 2 * b + 1]);
}

double max_error(const std::vector<float>& got, const std::vector<double>& want) {
  double worst = 0.0;
  for (usize i = 0; i < want.size(); ++i) worst = std::max(worst, std::abs(static_cast<double>(got[i]) - want[i]));
  return worst;
}

// A mono 1024-frame convolution over `ir` (the Rust's `test_desc`).
dsp::StreamDesc conv_desc(std::span<const float> ir, u32 kind = dsp::kConvolution, u32 frames = 0x400,
                          u32 channels = 1) {
  dsp::StreamDesc d{};
  d.kind = kind;
  d.frames = frames;
  d.channels = channels;
  d.ir_floats = static_cast<u32>(ir.size());
  d.ir = ir.empty() ? nullptr : ir.data();
  return d;
}

// What one unit bin 4 of response gives for a unit impulse at sample 0.
float bin4_expected(usize i, float gain) {
  const float n = static_cast<float>(kBlock + i);
  return 2.0f * std::cos(2.0f * std::numbers::pi_v<float> * 4.0f * n / static_cast<float>(kN)) *
         dsp::fft::kIfftScale * gain;
}

bool all_below(const std::vector<float>& v, float limit) {
  for (const float x : v) {
    if (!(std::abs(x) < limit)) return false;
  }
  return true;
}

}  // namespace

TEST(dsp_convolver_partitions) {
  using dsp::convolution::ConvolutionState;
  std::vector<float> ir(2 * kN, 0.25f);
  CHECK(!ConvolutionState::from_desc(conv_desc(std::span<const float>(ir.data(), kN - 1))).has_value());
  CHECK(!ConvolutionState::from_desc(conv_desc({})).has_value());
  // No response pointer, another kind, stereo, 512 frames: not computed.
  dsp::StreamDesc null_ir = conv_desc(ir);
  null_ir.ir = nullptr;
  CHECK(!ConvolutionState::from_desc(null_ir).has_value());
  CHECK(!ConvolutionState::from_desc(conv_desc(ir, 2)).has_value());
  CHECK(!ConvolutionState::from_desc(conv_desc(ir, dsp::kConvolution, 0x400, 2)).has_value());
  CHECK(!ConvolutionState::from_desc(conv_desc(ir, dsp::kConvolution, 0x200, 1)).has_value());
  const auto two = ConvolutionState::from_desc(conv_desc(ir));
  REQUIRE(two.has_value());
  CHECK(two->num_partitions() == 2);
  // A trailing partition that starts with the marker word is not response.
  const u32 marker = 0xFFFFACE1u;
  std::memcpy(&ir[kN], &marker, sizeof marker);
  const auto one = ConvolutionState::from_desc(conv_desc(ir));
  REQUIRE(one.has_value());
  CHECK(one->num_partitions() == 1);
  // Only the last whole partition is looked at, and a marker alone is nothing.
  CHECK(!ConvolutionState::from_desc(conv_desc(std::span<const float>(ir.data() + kN, kN))).has_value());
  const auto ragged = ConvolutionState::from_desc(conv_desc(std::span<const float>(ir.data(), kN + 100)));
  REQUIRE(ragged.has_value());
  CHECK(ragged->num_partitions() == 1);
}

TEST(dsp_convolver_delay_response) {
  // A response of (-1)^b in every bin delays the padded block by 1024
  // samples, so the newest half is the input, times the 2/N scale's factor
  // of two. The input has no energy in the dropped bin 1024.
  std::vector<float> ir(kN, 0.0f);
  for (usize b = 0; b < kBlock; ++b) ir[2 * b] = (b % 2 == 0) ? 1.0f : -1.0f;
  auto c = dsp::convolution::ConvolutionState::from_desc(conv_desc(ir));
  REQUIRE(c.has_value());
  std::vector<float> in(kBlock, 0.0f);
  in[5] = 1.0f;
  in[6] = 1.0f;
  in[700] = -0.5f;
  in[701] = -0.5f;
  std::vector<float> out(kBlock, 9.0f);
  c->process(in, out, {1.0f, 1.0f});
  double worst = 0.0;
  for (usize i = 0; i < kBlock; ++i) worst = std::max(worst, std::abs(static_cast<double>(out[i]) - 2.0 * in[i]));
  CHECK(worst < 1e-3);
  // One partition: the next block does not hear the previous one. The gain
  // ramps from 0 to 1 across the block.
  std::vector<float> in2(kBlock, 0.0f);
  in2[512] = 1.0f;
  in2[513] = 1.0f;
  c->process(in2, out, {0.0f, 1.0f});
  CHECK(std::abs(out[512] - 2.0f * 512.0f / 1024.0f) < 1e-3f);
  CHECK(std::abs(out[513] - 2.0f * 513.0f / 1024.0f) < 1e-3f);
  CHECK(std::abs(out[5]) < 1e-3f);
  CHECK(std::abs(out[700]) < 1e-3f);
}

TEST(dsp_convolver_matches_direct_transform) {
  const Roots roots;
  Lcg rng{12345};
  std::vector<float> ir(2 * kN);
  for (float& v : ir) v = rng.next();
  std::vector<float> x0(kBlock);
  std::vector<float> x1(kBlock);
  for (float& v : x0) v = rng.next();
  for (float& v : x1) v = rng.next();

  auto c = dsp::convolution::ConvolutionState::from_desc(conv_desc(ir));
  REQUIRE(c.has_value());
  REQUIRE(c->num_partitions() == 2);
  std::vector<float> out0(kBlock);
  std::vector<float> out1(kBlock);
  c->process(x0, out0, {1.0f, 1.0f});
  c->process(x1, out1, {0.5f, 1.5f});

  const auto s0 = spectrum(roots, x0);
  const auto s1 = spectrum(roots, x1);
  // Block 0: only the newest spectrum is in the ring.
  std::vector<Cd> acc(kBlock);
  for (usize b = 0; b < kBlock; ++b) acc[b] = s0[b] * bin(ir, 0, b);
  CHECK(max_error(out0, reference_output(roots, acc, 1.0, 1.0)) < 5e-3);
  // Block 1: partition 0 meets the newest block, partition 1 the one before.
  for (usize b = 0; b < kBlock; ++b) acc[b] = s1[b] * bin(ir, 0, b) + s0[b] * bin(ir, 1, b);
  CHECK(max_error(out1, reference_output(roots, acc, 0.5, 1.5)) < 5e-3);
  // Not silence.
  double energy = 0.0;
  for (const float v : out1) energy += static_cast<double>(v) * v;
  CHECK(energy > 1.0);
}

// dsp/fft.rs `fft1024_roundtrip_and_skip_stage0_packing_match`.
TEST(dsp_fft1024_roundtrip_and_skip_stage0) {
  namespace fft = dsp::fft;
  const fft::FftPlan& plan = fft::fft_plan();
  auto buf = std::make_unique<fft::Spectrum>();
  auto orig = std::make_unique<fft::Spectrum>();
  for (usize i = 0; i < fft::kCfftSize; ++i) {
    orig->re[i] = std::sin(static_cast<float>(i * 17) * 0.031f);
    orig->im[i] = std::cos(static_cast<float>(i * 11) * 0.019f) * 0.5f;
  }
  *buf = *orig;
  const float inv_cfft = 1.0f / static_cast<float>(fft::kCfftSize);
  fft::bit_reverse_swap(*buf, plan);
  fft::fft1024(*buf, plan, false, false);
  fft::bit_reverse_swap(*buf, plan);
  fft::fft1024(*buf, plan, true, false);
  float worst = 0.0f;
  for (usize i = 0; i < fft::kCfftSize; ++i) {
    worst = std::max(worst, std::abs(buf->re[i] * inv_cfft - orig->re[i]));
    worst = std::max(worst, std::abs(buf->im[i] * inv_cfft - orig->im[i]));
  }
  CHECK(worst < 1e-4f);

  // Packing with stage 0 folded in equals the explicit zero-padded stage 0,
  // bit for bit.
  std::vector<float> samples(kBlock);
  for (usize i = 0; i < kBlock; ++i) samples[i] = std::sin(static_cast<float>(i * 23) * 0.013f);
  auto fast = std::make_unique<fft::Spectrum>();
  fft::pack_zero_padded_input(std::span<const float, kBlock>(samples.data(), kBlock), *fast, plan);
  fft::fft1024(*fast, plan, false, true);
  auto full = std::make_unique<fft::Spectrum>();
  for (usize j = 0; j < fft::kCfftHalf; ++j) {
    full->re[j] = samples[2 * j];
    full->im[j] = samples[2 * j + 1];
  }
  fft::bit_reverse_swap(*full, plan);
  fft::fft1024(*full, plan, false, false);
  CHECK(fast->re == full->re);
  CHECK(fast->im == full->im);
}

TEST(dsp_fft_packing_preserves_finite_sample_bits) {
  namespace fft = dsp::fft;
  const auto& plan = fft::fft_plan();
  auto packed = std::make_unique<fft::Spectrum>();
  std::vector<float> input(kBlock);
  // Both signs and all exponents, with zero and maximal mantissas. Includes
  // signed zero, subnormals, the largest finite floats, infinities and NaNs.
  for (u32 pair = 0; pair < kBlock / 2; ++pair) {
    const u32 bits = pair << 23;
    input[2 * pair] = std::bit_cast<float>(bits);
    input[2 * pair + 1] = std::bit_cast<float>(bits | 0x007F'FFFFu);
  }
  fft::pack_zero_padded_input(std::span<const float, kBlock>(input.data(), kBlock), *packed, plan);
  const auto expected = [](float v) { return std::isfinite(v) ? std::bit_cast<u32>(v) : 0u; };
  for (usize i = 0; i < kBlock; ++i) {
    const usize j = 2 * plan.bit_rev_9[i / 2];
    CHECK(std::bit_cast<u32>(packed->re[i]) == expected(input[j]));
    CHECK(std::bit_cast<u32>(packed->im[i]) == expected(input[j + 1]));
  }
}

// dsp/convolution.rs `convolution_bin_scale_and_gain_ramp`,
// `ir_sentinel_skips_final_partition`, `spectrum_ring_delays_by_partition`.
TEST(dsp_convolution_bin_scale_gain_and_ring) {
  using dsp::convolution::ConvolutionState;
  std::vector<float> impulse(kBlock, 0.0f);
  impulse[0] = 1.0f;
  const std::vector<float> zeros(kBlock, 0.0f);
  {
    std::vector<float> ir(kN, 0.0f);
    ir[2 * 4] = 1.0f;
    auto conv = ConvolutionState::from_desc(conv_desc(ir));
    REQUIRE(conv.has_value());
    std::vector<float> output(kBlock, 0.0f);
    conv->process(impulse, output, {0.25f, 0.75f});
    float worst = 0.0f;
    for (usize i = 0; i < kBlock; ++i) {
      const float gain = 0.25f + 0.5f * (static_cast<float>(i) / static_cast<float>(kBlock));
      worst = std::max(worst, std::abs(output[i] - bin4_expected(i, gain)));
    }
    CHECK(worst < 1e-5f);
  }
  {
    std::vector<float> ir(2 * kN, 0.0f);
    const u32 marker = 0xFFFFACE1u;
    std::memcpy(&ir[kN], &marker, sizeof marker);
    ir[kN + 2 * 4] = 1.0f;
    auto conv = ConvolutionState::from_desc(conv_desc(ir));
    REQUIRE(conv.has_value());
    CHECK(conv->num_partitions() == 1);
    std::vector<float> output(kBlock, 1.0f);
    conv->process(impulse, output, {1.0f, 1.0f});
    CHECK(all_below(output, 1e-6f));
    conv->process(zeros, output, {1.0f, 1.0f});
    CHECK(all_below(output, 1e-6f));
    std::vector<float> only_sentinel(kN, 0.0f);
    std::memcpy(&only_sentinel[0], &marker, sizeof marker);
    CHECK(!ConvolutionState::from_desc(conv_desc(only_sentinel)).has_value());
  }
  {
    std::vector<float> ir(2 * kN, 0.0f);
    ir[kN + 2 * 4] = 1.0f;
    auto conv = ConvolutionState::from_desc(conv_desc(ir));
    REQUIRE(conv.has_value());
    std::vector<float> output(kBlock, 0.0f);
    conv->process(impulse, output, {1.0f, 1.0f});
    CHECK(all_below(output, 1e-6f));
    conv->process(zeros, output, {1.0f, 1.0f});
    float worst = 0.0f;
    for (usize i = 0; i < kBlock; ++i) worst = std::max(worst, std::abs(output[i] - bin4_expected(i, 1.0f)));
    CHECK(worst < 1e-5f);
    conv->process(zeros, output, {1.0f, 1.0f});
    CHECK(all_below(output, 1e-6f));
  }
}

// dsp/convolution.rs `transient_nan_input_clears_after_num_partitions_blocks`:
// a block with NaNs leaves the ring after as many blocks as there are
// partitions, and the output is then what a stream that heard silence gives.
TEST(dsp_convolution_nan_clears) {
  using dsp::convolution::ConvolutionState;
  Lcg rng{0x8765'4321u};
  for (const usize partitions : {usize{1}, usize{2}, usize{7}}) {
    std::vector<float> ir(partitions * kN);
    for (float& v : ir) v = rng.next();
    auto dirty = ConvolutionState::from_desc(conv_desc(ir));
    auto clean_conv = ConvolutionState::from_desc(conv_desc(ir));
    REQUIRE(dirty.has_value() && clean_conv.has_value());
    std::vector<float> clean(kBlock);
    for (float& v : clean) v = rng.next();
    const std::vector<float> zeros(kBlock, 0.0f);
    std::vector<float> want(kBlock);
    std::vector<float> out(kBlock);
    clean_conv->process(clean, want, {1.0f, 1.0f});
    dirty->process(clean, out, {1.0f, 1.0f});
    std::vector<float> nan_block = clean;
    nan_block[0] = nan_block[511] = nan_block[1023] = std::numeric_limits<float>::quiet_NaN();
    clean_conv->process(zeros, want, {0.5f, 0.75f});
    dirty->process(nan_block, out, {0.5f, 0.75f});
    for (usize i = 0; i < partitions; ++i) {
      for (float& v : clean) v = rng.next();
      clean_conv->process(clean, want, {0.25f, 0.9f});
      dirty->process(clean, out, {0.25f, 0.9f});
    }
    bool finite = true;
    for (const float v : out) finite = finite && std::isfinite(v);
    CHECK(finite);
    CHECK(std::memcmp(out.data(), want.data(), kBlock * sizeof(float)) == 0);
  }
}

TEST(dsp_invalid_response_coefficients_and_gain_endpoints_are_zero) {
  using dsp::convolution::ConvolutionState;
  constexpr float bad = std::numeric_limits<float>::quiet_NaN();
  constexpr float inf = std::numeric_limits<float>::infinity();
  std::vector<float> ir(2 * kN, 0.0f);
  for (usize b = 0; b < kBlock; ++b) ir[2 * b] = (b % 2 == 0) ? 1.0f : -1.0f;
  // The trailing marker is itself a NaN bit pattern. It must still be
  // recognized before replacing invalid coefficients.
  ir[kN] = std::bit_cast<float>(0xFFFF'ACE1u);
  ir[8] = 0.0f;
  auto baseline = ConvolutionState::from_desc(conv_desc(ir));
  ir[8] = bad;
  ir[11] = -inf;
  auto actual = ConvolutionState::from_desc(conv_desc(ir));
  REQUIRE(baseline && actual);
  CHECK(actual->num_partitions() == 1);
  std::vector<float> input(kBlock, 0.0f);
  input[2] = input[3] = 0.5f;
  std::vector<float> want(kBlock), out(kBlock);
  for (int block = 0; block < 3; ++block) {
    const bool last = block == 2;
    baseline->process(input, want, {block == 0 ? 0.0f : 1.0f, last ? 0.0f : 1.0f});
    actual->process(input, out, {block == 0 ? inf : 1.0f, last ? bad : 1.0f});
    CHECK(std::memcmp(out.data(), want.data(), kBlock * sizeof(float)) == 0);
    CHECK(std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }));
  }
}

TEST(dsp_dry_path_clears_invalid_samples_and_gains) {
  constexpr float bad = std::numeric_limits<float>::quiet_NaN();
  constexpr float inf = std::numeric_limits<float>::infinity();
  std::vector<float> input(kBlock, 1.0f), out(kBlock);
  input[0] = bad;
  input[1] = -inf;
  dsp::detail::dry_passthrough(input, out, {1.0f, inf});
  CHECK(out[0] == 0.0f && out[1] == 0.0f && out[kBlock / 2] == 0.5f);
  dsp::detail::dry_passthrough(input, out, {bad, 1.0f});
  CHECK(out[0] == 0.0f && out[1] == 0.0f && out[kBlock / 4] == 0.25f);
}

// dsp.rs `reverb_switch_defaults_on_and_accepts_off_values`,
// `dry_bypass_preserves_input_and_gain_ramp`.
TEST(dsp_reverb_switch_and_dry_bypass) {
  using dsp::detail::reverb_enabled_value;
  CHECK(reverb_enabled_value(std::nullopt));
  CHECK(reverb_enabled_value("1"));
  CHECK(reverb_enabled_value("true"));
  CHECK(reverb_enabled_value(""));
  CHECK(!reverb_enabled_value("0"));
  CHECK(!reverb_enabled_value("off"));
  CHECK(!reverb_enabled_value(" false "));
  CHECK(!reverb_enabled_value("NO"));

  const std::vector<float> input(kBlock, 1.0f);
  std::vector<float> output(kBlock, 0.0f);
  dsp::detail::dry_passthrough(input, output, {0.25f, 0.75f});
  CHECK(std::abs(output[0] - 0.25f) < 1e-6f);
  CHECK(std::abs(output[kBlock - 1] - (0.25f + 0.5f * 1023.0f / 1024.0f)) < 1e-6f);
}

// dsp.rs `unsupported_modes_output_silence_and_publish_completion`.
TEST(dsp_unsupported_modes_are_silent) {
  alignas(16) static char memory[16];
  dsp::Dsp* connection = nullptr;
  REQUIRE(dsp::XDspConnectWithMaximumStreamLimit(&memory, 0x10000, 1, 4, 2, &connection) == kOk);
  const std::vector<float> dummy_ir(kN, 1.0f);
  struct Case {
    u32 kind, frames, channels;
    bool with_ir;
  };
  for (const Case c : {Case{dsp::kConvolution, 0x400, 2, false}, Case{dsp::kConvolution, 0x200, 1, true},
                       Case{2, 0x400, 1, false}}) {
    const dsp::StreamDesc desc =
        conv_desc(c.with_ir ? std::span<const float>(dummy_ir) : std::span<const float>(), c.kind, c.frames, c.channels);
    const dsp::Status* status = nullptr;
    dsp::Stream* stream = nullptr;
    REQUIRE(dsp::XDspActivate(connection, &desc, &status, &stream) == kOk);
    const usize samples = static_cast<usize>(c.frames) * c.channels;
    const std::vector<float> input(samples, 1.0f);
    std::vector<float> output(samples + 16, 1.0f);
    dsp::Command cmd{};
    cmd.gains[0] = cmd.gains[1] = 1.0f;
    cmd.input = input.data();
    cmd.output = output.data();
    u32 ticket = 0;
    CHECK(dsp::XDspSubmitCommand(stream, &cmd, &ticket) == kOk);
    CHECK(ticket == 1);
    bool silent = true;
    for (usize i = 0; i < samples; ++i) silent = silent && output[i] == 0.0f;
    bool untouched = true;
    for (usize i = samples; i < output.size(); ++i) untouched = untouched && output[i] == 1.0f;
    CHECK(silent);
    CHECK(untouched);
    CHECK(status->submitted == 1);
    CHECK(status->completed == 1);
    CHECK(status->result == kOk);
    CHECK(dsp::XDspDeactivate(stream) == kOk);
  }
  CHECK(dsp::XDspDisconnect(connection) == kOk);
}

TEST(dsp_stream_descriptions) {
  using dsp::detail::valid;
  dsp::StreamDesc d{};
  d.kind = dsp::kConvolution;
  d.frames = 0x400;
  d.channels = 1;
  CHECK(valid(d));
  d.frames = 0x200;
  CHECK(valid(d));
  d.frames = 0x800;
  CHECK(!valid(d));
  d.frames = 0x400;
  d.channels = 2;
  CHECK(valid(d));
  d.channels = 3;
  CHECK(!valid(d));
  d.channels = 1;
  d.options = dsp::kNotForConvolution;
  CHECK(!valid(d));
  d.options = 2;  // needs stereo
  CHECK(!valid(d));
  d.channels = 2;
  CHECK(valid(d));
  // Other transforms: mono, three block sizes.
  dsp::StreamDesc o{};
  o.kind = 2;
  o.frames = 0x800;
  o.channels = 1;
  CHECK(valid(o));
  o.options = dsp::kNotForConvolution;
  CHECK(valid(o));
  o.options = 8;
  CHECK(!valid(o));
  o.options = 0;
  o.channels = 2;
  CHECK(!valid(o));
  o.channels = 1;
  o.frames = 0x100;
  CHECK(!valid(o));
}

TEST(dsp_commands_and_status) {
  int memory = 0;
  dsp::Dsp* connection = nullptr;
  CHECK(dsp::XDspConnectWithMaximumStreamLimit(nullptr, 0x10000, 1, 2, 1, &connection) == kInvalidArg);
  CHECK(dsp::XDspConnectWithMaximumStreamLimit(&memory, 0xFFFF, 1, 2, 1, &connection) == kInvalidArg);
  CHECK(dsp::XDspConnectWithMaximumStreamLimit(&memory, 0x10000, 0x81, 2, 1, &connection) == kInvalidArg);
  CHECK(dsp::XDspConnectWithMaximumStreamLimit(&memory, 0x10000, 1, 0x101, 1, &connection) == kInvalidArg);
  CHECK(dsp::XDspConnectWithMaximumStreamLimit(&memory, 0x10000, 1, 2, 3, &connection) == kInvalidArg);
  CHECK(dsp::XDspConnectWithMaximumStreamLimit(&memory, 0x10000, 1, 2, 1, nullptr) == dsp::kPointer);
  REQUIRE(dsp::XDspConnectWithMaximumStreamLimit(&memory, 0x10000, 1, 2, 1, &connection) == kOk);
  REQUIRE(connection != nullptr);

  // A stream that is not computed: its output is silence.
  dsp::StreamDesc other{};
  other.kind = 2;
  other.frames = 0x800;
  other.channels = 1;
  const dsp::Status* status = nullptr;
  dsp::Stream* silent = nullptr;
  CHECK(dsp::XDspActivate(connection, &other, nullptr, &silent) == dsp::kPointer);
  CHECK(dsp::XDspActivate(nullptr, &other, &status, &silent) == kInvalidArg);
  REQUIRE(dsp::XDspActivate(connection, &other, &status, &silent) == kOk);
  REQUIRE(status != nullptr);
  CHECK(status->submitted == 0 && status->completed == 0 && status->result == kOk);
  std::vector<float> in(0x800, 1.0f);
  std::vector<float> out(0x800, 1.0f);
  dsp::Command command{};
  command.gains[0] = 1.0f;
  command.gains[1] = 1.0f;
  command.input = in.data();
  command.output = out.data();
  u32 ticket = 0;
  CHECK(dsp::XDspSubmitCommand(nullptr, &command, &ticket) == kInvalidArg);
  CHECK(dsp::XDspSubmitCommand(silent, nullptr, &ticket) == kInvalidArg);
  REQUIRE(dsp::XDspSubmitCommand(silent, &command, &ticket) == kOk);
  CHECK(ticket == 1);
  CHECK(status->submitted == 1 && status->completed == 1 && status->result == kOk);
  bool zeros = true;
  for (const float v : out) zeros = zeros && v == 0.0f;
  CHECK(zeros);
  CHECK(dsp::XDspSubmitCommand(silent, &command, nullptr) == kOk);
  CHECK(status->completed == 2);

  // A mono 1024-frame convolution is computed, exactly as the convolver does.
  Lcg rng{777};
  std::vector<float> ir(kN);
  for (float& v : ir) v = rng.next();
  std::vector<float> x(kBlock);
  for (float& v : x) v = rng.next();
  dsp::StreamDesc reverb{};
  reverb.kind = dsp::kConvolution;
  reverb.frames = 0x400;
  reverb.channels = 1;
  reverb.ir_floats = static_cast<u32>(ir.size());
  reverb.ir = ir.data();
  const dsp::Status* reverb_status = nullptr;
  dsp::Stream* wet = nullptr;
  REQUIRE(dsp::XDspActivate(connection, &reverb, &reverb_status, &wet) == kOk);
  std::vector<float> wet_out(kBlock, 0.0f);
  command.gains[0] = 0.25f;
  command.gains[1] = 0.75f;
  command.input = x.data();
  command.output = wet_out.data();
  REQUIRE(dsp::XDspSubmitCommand(wet, &command, &ticket) == kOk);
  CHECK(ticket == 1);
  // The worker may be enabled in the environment. Wait before reading its output.
  if (!dsp_done(reverb_status, ticket)) {
    CHECK(false);
    CHECK(dsp::XDspDeactivate(wet) == kOk);
    CHECK(dsp::XDspDeactivate(silent) == kOk);
    CHECK(dsp::XDspDisconnect(connection) == kOk);
    return;
  }
  CHECK(reverb_status->submitted == 1 && dsp::detail::load_completed(*reverb_status) == 1);
  auto direct = dsp::convolution::ConvolutionState::from_desc(reverb);
  REQUIRE(direct.has_value());
  std::vector<float> want(kBlock, 0.0f);
  direct->process(x, want, {0.25f, 0.75f});
  CHECK(std::memcmp(wet_out.data(), want.data(), kBlock * sizeof(float)) == 0);

  // The connection's stream limit (2) is reached.
  const dsp::Status* third_status = nullptr;
  dsp::Stream* third = nullptr;
  CHECK(dsp::XDspActivate(connection, &other, &third_status, &third) == dsp::kOutOfMemory);
  CHECK(dsp::XDspDeactivate(nullptr) == kInvalidArg);
  CHECK(dsp::XDspDeactivate(silent) == kOk);
  REQUIRE(dsp::XDspActivate(connection, &other, &third_status, &third) == kOk);
  CHECK(dsp::XDspDeactivate(third) == kOk);
  CHECK(dsp::XDspDeactivate(wet) == kOk);
  CHECK(dsp::XDspDisconnect(nullptr) == kInvalidArg);
  CHECK(dsp::XDspDisconnect(connection) == kOk);
}

// audio.

TEST(audio_device_address_ranges) {
  audio::detail::ApuRanges r;
  const auto a = r.take(0x100, 0x100);
  REQUIRE(a.has_value());
  CHECK(*a == audio::kApuBase);
  CHECK(r.created);
  const auto b = r.take(0x10, 4);
  REQUIRE(b.has_value());
  CHECK(*b == 0x10100);
  // Alignment leaves a gap, which stays free.
  const auto c = r.take(1, 0x1000);
  REQUIRE(c.has_value());
  CHECK(*c == 0x11000);
  CHECK(r.free.size() == 2);
  CHECK(r.free.count(0x10110) == 1 && r.free[0x10110] == 0x11000);
  // First fit: a small block goes into the gap.
  const auto d = r.take(8, 8);
  REQUIRE(d.has_value());
  CHECK(*d == 0x10110);
  r.give_back(0x10110, 0x10118);
  CHECK(r.free.size() == 2);
  CHECK(r.free[0x10110] == 0x11000);
  // Freed ranges merge with both neighbours.
  r.give_back(0x10000, 0x10100);
  CHECK(r.free.size() == 3);
  r.give_back(0x10100, 0x10110);
  CHECK(r.free.size() == 2);
  CHECK(r.free.count(0x10000) == 1 && r.free[0x10000] == 0x11000);
  r.give_back(0x11000, 0x11001);
  CHECK(r.free.size() == 1);
  CHECK(r.free[0x10000] == 0xFFFFFFFFu);
  // No range can hold it; an emptied heap is not refilled.
  CHECK(!r.take(0xFFFFFFFFu, 4).has_value());
  CHECK(!r.take(4, 0).has_value());
  audio::detail::ApuRanges used;
  used.created = true;
  CHECK(!used.take(4, 4).has_value());
}

TEST(audio_context_fields) {
  u32 words[16] = {};
  const audio::detail::Context c(words);
  c.set_field(0, 22, 5, 17);
  c.set_field(0, 27, 5, 31);
  c.set_field(0, 12, 8, 255);
  CHECK(words[0] == ((17u << 22) | (31u << 27) | (255u << 12)));
  CHECK(c.field(0, 22, 5) == 17);
  CHECK(c.field(0, 27, 5) == 31);
  CHECK(c.field(0, 0, 12) == 0);
  // A value wider than the field is cut to it and leaves the neighbours.
  c.set_field(0, 22, 5, 0x3F);
  CHECK(c.field(0, 22, 5) == 31);
  CHECK(c.field(0, 27, 5) == 31);
  CHECK(c.field(0, 20, 2) == 0);
  c.set_field(0, 27, 5, 0);
  CHECK(c.field(0, 22, 5) == 31);
  CHECK(c.channels() == 1);
  c.set_field(1, 29, 1, 1);
  CHECK(c.channels() == 2);
  c.set(2, 0xFFFFFFFFu);
  c.set_field(2, 26, 6, 0);
  CHECK(c.get(2) == 0x03FFFFFFu);
  c.set_field(2, 0, 26, 12345);
  CHECK(c.field(2, 0, 26) == 12345);
}

TEST(audio_heap_exports) {
  void* p = nullptr;
  u32 apu = 0;
  CHECK(audio::ApuAlloc(nullptr, &apu, 16, 16, 0) == kInvalidArg);
  CHECK(audio::ApuAlloc(&p, &apu, 0, 16, 0) == kInvalidArg);
  CHECK(audio::ApuAlloc(&p, &apu, 16, 2, 0) == kInvalidArg);
  CHECK(audio::ApuAlloc(&p, &apu, 16, 24, 0) == kInvalidArg);
  REQUIRE(audio::ApuAlloc(&p, &apu, 100, 64, 0) == kOk);
  REQUIRE(p != nullptr);
  CHECK(apu >= audio::kApuBase);
  CHECK(apu % 64 == 0);
  u8* bytes = static_cast<u8*>(p);
  bool zeroed = true;
  for (usize i = 0; i < 100; ++i) zeroed = zeroed && bytes[i] == 0;
  CHECK(zeroed);
  CHECK(audio::ApuMapVirtualAddress(p) == apu);
  CHECK(audio::ApuMapVirtualAddress(bytes + 99) == apu + 99);
  CHECK(audio::ApuMapVirtualAddress(bytes + 100) == 0);
  CHECK(audio::ApuMapApuAddress(apu) == p);
  CHECK(audio::ApuMapApuAddress(apu + 5) == bytes + 5);
  CHECK(audio::ApuMapApuAddress(apu + 100) == nullptr);
  CHECK(audio::ApuMapApuAddress(1) == nullptr);
  CHECK(audio::ApuIsVirtualAddressValid(p, 64));
  CHECK(audio::ApuIsVirtualAddressValid(p, 0));
  CHECK(!audio::ApuIsVirtualAddressValid(bytes + 1, 64));
  CHECK(audio::ApuIsVirtualAddressValid(bytes + 1, 0));
  u8 elsewhere = 0;
  CHECK(!audio::ApuIsVirtualAddressValid(&elsewhere, 0));
  // The heap exists once something was allocated from it.
  CHECK(audio::ApuCreateHeap(0, 0) == kInvalidArg);
  CHECK(audio::ApuCreateHeap(1, 1) == audio::kAlreadyAllocated);
  // The optional device address may be left out.
  void* q = nullptr;
  REQUIRE(audio::ApuAlloc(&q, nullptr, 8, 4, 0) == kOk);
  CHECK(audio::ApuMapVirtualAddress(q) != 0);
  audio::ApuFree(q);
  audio::ApuFree(p);
  CHECK(audio::ApuMapVirtualAddress(p) == 0);
  audio::ApuFree(&elsewhere);  // not ours: ignored
}

TEST(audio_coprocessor_messages) {
  CHECK(audio::AcpHalCreate(nullptr) == kInvalidArg);
  audio::Acp* acp = nullptr;
  REQUIRE(audio::AcpHalCreate(&acp) == kOk);
  REQUIRE(acp != nullptr);
  // As title code calls it: the object's first word is the method table.
  const audio::detail::AcpMethods* m = *reinterpret_cast<const audio::detail::AcpMethods* const*>(acp);
  CHECK(m->disconnect(acp) == audio::kFail);
  CHECK(m->connect(acp, 0, 4) == kInvalidArg);
  REQUIRE(m->connect(acp, 8, 2) == kOk);
  CHECK(m->message_count(acp) == 0);
  audio::Message message{};
  CHECK(!m->pop_message(acp, &message));

  // Nothing is registered yet: an acknowledged command posts nothing.
  CHECK(m->submit(acp, 40, 1, 0, nullptr, 0) == kOk);
  CHECK(m->message_count(acp) == 0);

  const u32 kinds = audio::detail::kFlowgraphCompleted | audio::detail::kCommandCompleted |
                    audio::detail::kDisconnected;
  CHECK(m->submit(acp, audio::detail::kRegisterMessages, 0, 0, &kinds, 0) == kOk);
  CHECK(m->message_count(acp) == 0);

  // A command with an id is acknowledged: command, id, frame.
  CHECK(m->submit(acp, 40, 7, 0, nullptr, 0) == kOk);
  // A flowgraph completes unprocessed.
  const u32 flowgraph[2] = {0, 0x55};
  CHECK(m->submit(acp, audio::detail::kLoadFlowgraph, 0, 0, flowgraph, 0) == kOk);
  CHECK(m->message_count(acp) == 2);
  // The queue (2) is full: this acknowledgement is dropped and counted.
  CHECK(m->submit(acp, 41, 8, 0, nullptr, 0) == kOk);
  CHECK(m->message_count(acp) == 2);

  REQUIRE(m->pop_message(acp, &message));
  CHECK(message.kind == audio::detail::kCommandCompleted);
  CHECK(message.dropped == 0);
  u32 command = 0;
  u64 id = 0;
  std::memcpy(&command, message.data, 4);
  std::memcpy(&id, message.data + 4, 8);
  CHECK(command == 40);
  CHECK(id == 7);
  REQUIRE(m->pop_message(acp, &message));
  CHECK(message.kind == audio::detail::kFlowgraphCompleted);
  std::memcpy(&command, message.data, 4);
  CHECK(command == 0x55);
  CHECK(m->pop_message(acp, nullptr) == false);

  // The next message that fits says one was lost; the notification word of
  // a command is set in title memory.
  void* word = nullptr;
  u32 word_apu = 0;
  REQUIRE(audio::ApuAlloc(&word, &word_apu, 4, 4, 0) == kOk);
  CHECK(m->submit(acp, 42, 9, 0, nullptr, word_apu) == kOk);
  u32 notified = 0;
  std::memcpy(&notified, word, 4);
  CHECK(notified == 1);
  audio::ApuFree(word);
  REQUIRE(m->pop_message(acp, &message));
  CHECK(message.kind == audio::detail::kCommandCompleted);
  CHECK(message.dropped == 1);

  // Unregistered kinds are no longer posted.
  const u32 completed = audio::detail::kCommandCompleted;
  CHECK(m->submit(acp, audio::detail::kUnregisterMessages, 0, 0, &completed, 0) == kOk);
  CHECK(m->submit(acp, 43, 10, 0, nullptr, 0) == kOk);
  CHECK(m->message_count(acp) == 0);

  CHECK(m->disconnect(acp) == kOk);
  REQUIRE(m->pop_message(acp, &message));
  CHECK(message.kind == audio::detail::kDisconnected);
  CHECK(m->disconnect(acp) == audio::kFail);
  m->release(acp);
}

TEST(audio_xma_new_work_is_seen_between_complete_rounds) {
  std::vector<u32> busy{0, 2};
  std::vector<u32> order;
  std::atomic<bool> dirty{false};
  // Voice 0 remains writable. Voice 1 is enabled after the initial scan.
  // Voice 2 still gets its turn before the scan restarts.
  u32 remaining[] = {4, 0, 1};
  const auto step = [&](u32 index, bool first) {
    if (remaining[index] == 0) return false;
    --remaining[index];
    order.push_back(index);
    if (order.size() == 1) {
      remaining[1] = 1;
      dirty.store(true, std::memory_order_release);
    }
    if (index == 1 || index == 2) CHECK(first);
    return true;
  };
  audio::detail::pump_xma_rounds(busy, &dirty, step);
  CHECK((order == std::vector<u32>{0, 2}));
  CHECK(dirty.load() && remaining[0] == 3);

  // The worker acknowledges the command and scans all enabled slots again.
  dirty.store(false);
  busy = {0, 1, 2};
  audio::detail::pump_xma_rounds(busy, &dirty, step);
  CHECK((order == std::vector<u32>{0, 2, 0, 1, 0, 0}));
  CHECK(busy.empty());
}

TEST(audio_xma_notices_pending_work_without_skipping_the_first_round) {
  std::vector<u32> busy{0, 1};
  const std::atomic<bool> dirty{true};
  u32 visits = 0;
  audio::detail::pump_xma_rounds(busy, &dirty, [&](u32, bool first) {
    ++visits;
    return first;
  });
  CHECK(visits == 2 && dirty.load());
}

TEST(audio_xma_packet_header) {
  // 32 bits, MSB first: frames (6), first frame bit (15), metadata (3),
  // packets to skip (8).
  std::vector<u8> data(xma::kPacketBytes, 0);
  const u32 header = (3u << 26) | (0x1234u << 11) | (5u << 8) | 9u;
  data[0] = static_cast<u8>(header >> 24);
  data[1] = static_cast<u8>(header >> 16);
  data[2] = static_cast<u8>(header >> 8);
  data[3] = static_cast<u8>(header);
  const auto p = xma::packet(data, 0);
  REQUIRE(p.has_value());
  CHECK(p->frames == 3);
  CHECK(p->first_frame_bit == 0x1234);
  CHECK(p->skip == 9);
  // No second packet in the buffer, and none in an empty one.
  CHECK(!xma::packet(data, 1).has_value());
  CHECK(!xma::packet({}, 0).has_value());
}

TEST(audio_xma_context_without_input) {
  CHECK(audio::AcpHalAllocateShapeContexts(nullptr) == kInvalidArg);
  audio::ShapeContexts shape{};
  shape.counts[0] = 1;
  shape.counts[4] = 2;
  REQUIRE(audio::AcpHalAllocateShapeContexts(&shape) == kOk);
  CHECK(shape.arrays[0] != nullptr && shape.apu[0] != 0);
  CHECK(shape.arrays[1] == nullptr && shape.apu[1] == 0);
  REQUIRE(shape.arrays[4] != nullptr);
  CHECK(audio::ApuMapVirtualAddress(shape.arrays[4]) == shape.apu[4]);
  audio::ShapeContexts again{};
  CHECK(audio::AcpHalAllocateShapeContexts(&again) == audio::kFail);

  audio::Acp* acp = nullptr;
  REQUIRE(audio::AcpHalCreate(&acp) == kOk);
  const audio::detail::AcpMethods* m = *reinterpret_cast<const audio::detail::AcpMethods* const*>(acp);
  REQUIRE(m->connect(acp, 8, 8) == kOk);

  // Context 1: a four-block output ring, writable, and no valid input.
  void* ring = nullptr;
  u32 ring_apu = 0;
  REQUIRE(audio::ApuAlloc(&ring, &ring_apu, 4 * 256, 256, 0) == kOk);
  const audio::detail::Context context(static_cast<u32*>(shape.arrays[4]) + 16);
  context.set(0, 4u << 22);
  context.set(1, 1u << 31);
  context.set(7, ring_apu);
  context.set(2, 0x3Fu << 26);  // stale error bits, cleared by enabling

  const u32 index = 1;
  REQUIRE(m->submit(acp, audio::detail::kEnableXma, 0, 0, &index, 0) == kOk);
  // The decoder thread finds the input used up: error, status "input
  // invalid", and no block written.
  bool ended = false;
  for (int i = 0; i < 1000 && !ended; ++i) {
    ended = context.field(2, 31, 1) == 1;
    if (!ended) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  CHECK(ended);
  CHECK(context.field(2, 26, 5) == audio::detail::kInputInvalid);
  CHECK(context.field(0, 27, 5) == 0);
  CHECK(context.field(1, 31, 1) == 1);

  // The read command moves the title's read block round the ring.
  const u32 advance[2] = {1, 6};
  CHECK(m->submit(acp, audio::detail::kAdvanceXmaRead, 0, 0, advance, 0) == kOk);
  CHECK(context.field(9, 0, 5) == 2);
  CHECK(context.field(1, 31, 1) == 1);
  // An index outside the array is ignored.
  const u32 outside = 99;
  CHECK(m->submit(acp, audio::detail::kEnableXma, 0, 0, &outside, 0) == kOk);
  // The mask forms reach the same contexts.
  const u32 mask = 0b11;
  CHECK(m->submit(acp, audio::detail::kDisableXmas, 0, 0, &mask, 0) == kOk);
  CHECK(m->submit(acp, audio::detail::kDisableXma, 0, 0, &index, 0) == kOk);

  m->release(acp);
  CHECK(audio::AcpHalReleaseShapeContexts() == kOk);
  CHECK(audio::AcpHalReleaseShapeContexts() == audio::kFail);
  CHECK(audio::ApuMapVirtualAddress(shape.arrays[4]) == 0);
  audio::ApuFree(ring);
}

// audio.rs `heap_range_check_rejects_overflow_and_out_of_bounds`,
// `audio_lock_is_off_until_asked`, `each_unprocessed_audio_flowgraph_is_reported_once`.
TEST(audio_small_rules) {
  using audio::detail::env_switch_on_value;
  using audio::detail::heap_range_fits;
  CHECK(heap_range_fits(16, 8, 8));
  CHECK(heap_range_fits(16, 16, 0));
  CHECK(!heap_range_fits(16, 8, 9));
  CHECK(!heap_range_fits(16, ~usize{0} - 7, 16));

  CHECK(!env_switch_on_value(std::nullopt));
  CHECK(!env_switch_on_value(""));
  CHECK(!env_switch_on_value("0"));
  CHECK(!env_switch_on_value(" off "));
  CHECK(!env_switch_on_value("False"));
  CHECK(env_switch_on_value("1"));
  CHECK(env_switch_on_value("on"));
  CHECK(env_switch_on_value("TRUE"));

  std::set<u32> seen;
  CHECK(audio::detail::should_report_flowgraph(seen, 0x1234));
  CHECK(!audio::detail::should_report_flowgraph(seen, 0x1234));
  CHECK(audio::detail::should_report_flowgraph(seen, 0x1235));

  // A decoder thread that did start is one to wake.
  CHECK(audio::detail::decoder_thread(true));
}

// audio.rs `the_coprocessor_table_has_room_after_its_last_method`.
TEST(audio_coprocessor_table_has_spare_entries) {
  audio::Acp* acp = nullptr;
  REQUIRE(audio::AcpHalCreate(&acp) == kOk);
  const audio::detail::AcpMethods* m = *reinterpret_cast<const audio::detail::AcpMethods* const*>(acp);
  using Spare = audio::Hresult (*)(audio::Acp*);
  const Spare* table = reinterpret_cast<const Spare*>(m);
  std::vector<Spare> seen;
  for (usize index = 6; index < 6 + 8; ++index) {
    const Spare entry = table[index];
    REQUIRE(entry != nullptr);
    CHECK(std::find(seen.begin(), seen.end(), entry) == seen.end());
    seen.push_back(entry);
    CHECK(entry(nullptr) == audio::kNotImpl);
  }
  m->release(acp);
}

// audio.rs `heap_state_counts_each_heap`. (Other tests share the heap.)
TEST(audio_heap_state_counts_each_heap) {
  void* p = nullptr;
  REQUIRE(audio::ApuAlloc(&p, nullptr, 100, 64, audio::kAllocNonCached) == kOk);
  audio::ApuHeapState before{};
  REQUIRE(audio::ApuHeapGetState(&before, audio::kAllocNonCached) == kOk);
  CHECK(before.allocations >= 1 && before.bytes_allocated >= 100);
  // The heap was made by an allocation, with no sizes: nothing is free.
  CHECK(before.bytes_free == 0 && before.largest_free_block == 0);
  audio::ApuHeapState cached{};
  REQUIRE(audio::ApuHeapGetState(&cached, audio::kAllocCached) == kOk);
  void* q = nullptr;
  REQUIRE(audio::ApuAlloc(&q, nullptr, 1000, 16, audio::kAllocCached) == kOk);
  audio::ApuHeapState after{};
  REQUIRE(audio::ApuHeapGetState(&after, audio::kAllocCached) == kOk);
  CHECK(after.allocations == cached.allocations + 1 && after.bytes_allocated == cached.bytes_allocated + 1000);
  REQUIRE(audio::ApuHeapGetState(&after, audio::kAllocNonCached) == kOk);
  CHECK(after == before);
  CHECK(audio::ApuHeapGetState(&after, 3) == kInvalidArg);
  CHECK(audio::ApuHeapGetState(&after, 0) == kInvalidArg);
  CHECK(audio::ApuHeapGetState(nullptr, audio::kAllocCached) == kInvalidArg);
  audio::ApuFree(q);
  audio::ApuFree(p);
  REQUIRE(audio::ApuHeapGetState(&after, audio::kAllocNonCached) == kOk);
  CHECK(after.allocations == before.allocations - 1);
}

namespace {

// audio.rs `silent_stream`: two packets of three silent mono frames each, a
// fixed one-subframe layout, no transmitted coefficients.
std::vector<u8> silent_stream() {
  std::vector<u8> data(2 * xma::kPacketBytes, 0xff);
  const auto put = [&](usize at, u32 value, usize width) {
    for (usize i = 0; i < width; ++i) {
      const usize p = at + i;
      const u8 bit = static_cast<u8>((value >> (width - 1 - i)) & 1);
      data[p / 8] = static_cast<u8>((data[p / 8] & ~(0x80u >> (p % 8))) | (bit << (7 - p % 8)));
    }
  };
  for (usize packet = 0; packet < 2; ++packet) {
    const usize base = packet * xma::kPacketBytes * 8;
    put(base, 3u << 26, 32);
    for (usize frame = 0; frame < 3; ++frame) {
      const usize at = base + 32 + frame * 31;
      put(at, 31, 15);                 // length
      put(at + 15, 0b10, 2);           // fixed layout, one 512-sample subframe
      put(at + 17, 0, 8 + 1 + 3 + 2);  // gain, no trim, empty subframe
    }
  }
  return data;
}

// What the XMA tests share: four contexts, the silent stream as an input, an
// output ring of `ring_bytes` filled with 0x55, and a connected coprocessor.
struct XmaRig {
  audio::ShapeContexts shape{};
  void* input = nullptr;
  u32 input_apu = 0;
  u8* output = nullptr;
  u32 output_apu = 0;
  usize ring_bytes;
  audio::Acp* acp = nullptr;
  const audio::detail::AcpMethods* m = nullptr;
  bool ok = false;

  explicit XmaRig(usize ring) : ring_bytes(ring) {
    shape.counts[4] = 4;
    if (audio::AcpHalAllocateShapeContexts(&shape) != kOk) return;
    if (audio::ApuAlloc(&input, &input_apu, 0x1000, 0x800, 1) != kOk) return;
    const std::vector<u8> stream = silent_stream();
    std::memcpy(input, stream.data(), stream.size());
    void* out = nullptr;
    if (audio::ApuAlloc(&out, &output_apu, static_cast<u32>(ring_bytes), 0x100, 2) != kOk) return;
    output = static_cast<u8*>(out);
    std::memset(output, 0x55, ring_bytes);
    if (audio::AcpHalCreate(&acp) != kOk) return;
    m = *reinterpret_cast<const audio::detail::AcpMethods* const*>(acp);
    ok = m->connect(acp, 0x1000, 0x1000) == kOk;
  }
  ~XmaRig() {
    if (acp != nullptr) m->release(acp);
    audio::ApuFree(input);
    audio::ApuFree(output);
    (void)audio::AcpHalReleaseShapeContexts();
  }

  [[nodiscard]] audio::detail::Context context(u32 index) const {
    return audio::detail::Context(static_cast<u32*>(shape.arrays[4]) + 16 * index);
  }
  void submit(u32 command, std::initializer_list<u32> words) const {
    CHECK(m->submit(acp, command, 0xf1, UINT32_MAX, words.begin(), 0) == kOk);
  }
  [[nodiscard]] bool bytes_are(usize from, usize to, u8 value) const {
    for (usize i = from; i < to; ++i) {
      if (output[i] != value) return false;
    }
    return true;
  }
};

}  // namespace

// audio.rs `xma_contexts_decode_into_their_output_rings`.
TEST(audio_xma_contexts_decode_into_their_output_rings) {
  XmaRig rig(0x400);
  REQUIRE(rig.ok);
  const audio::detail::Context context = rig.context(1);
  // As the title sets one up: two packets, input 0 valid, a ring of four
  // blocks, writable, 48 kHz mono, reading from the first frame.
  context.set(0, 2u | 1u << 20 | 4u << 22);
  context.set(1, 1u << 31 | 3u << 27);
  context.set(2, 32);
  context.set(5, rig.input_apu);
  context.set(7, rig.output_apu);
  rig.submit(audio::detail::kEnableXma, {1});
  audio::detail::pump_once();
  // Full: all four blocks written (silence), the write block wrapped onto
  // the read block, and the ring no longer writable.
  CHECK(context.field(0, 27, 5) == 0);
  CHECK(context.field(1, 31, 1) == 0);
  CHECK(rig.bytes_are(0, 0x400, 0));

  // Read four blocks at a time until the input has run out and the ring
  // keeps room (the decoding thread may fill it too).
  for (int i = 0; i < 20; ++i) {
    rig.submit(audio::detail::kAdvanceXmaRead, {1, 4});
    audio::detail::pump_once();
    if (context.field(2, 31, 1) == 1 && context.field(1, 31, 1) == 1) break;
  }
  // Six frames and the flushed tail: 3,328 samples, 26 blocks.
  CHECK(audio::detail::produced(1) == std::optional<usize>(26 * audio::detail::kSamplesPerBlock));
  CHECK(context.field(0, 20, 2) == 0);
  CHECK(context.field(2, 26, 5) == audio::detail::kInputInvalid);

  // A count near the largest wraps the read block like any other (3 +
  // 0xffffffff blocks on a ring of four is block 2).
  context.set_field(9, 0, 5, 3);
  rig.submit(audio::detail::kAdvanceXmaRead, {1, UINT32_MAX});
  CHECK(context.field(9, 0, 5) == 2);

  // The other input refilled without disabling the voice: the next block
  // sees the new valid bit and packet count, and the marks of the input
  // having run out are cleared.
  context.set(6, rig.input_apu);
  context.set_field(1, 0, 12, 2);
  context.set_field(0, 21, 1, 1);
  audio::detail::pump_once();
  const auto refilled = audio::detail::produced(1);
  CHECK(refilled.has_value() && *refilled > 26 * audio::detail::kSamplesPerBlock);
  CHECK(context.field(4, 31, 1) == 1);
  CHECK(context.field(2, 26, 6) == 0);

  rig.submit(audio::detail::kDisableXma, {1});
  CHECK(!audio::detail::produced(1).has_value());
}

TEST(audio_xma_queued_input_stays_ahead_of_a_refill) {
  for (const u32 first : {0u, 1u}) {
    XmaRig rig(4 * audio::detail::kBlockBytes);
    REQUIRE(rig.ok);
    const auto context = rig.context(1);
    const u32 other = 1u - first;
    // One packet in each input. Its last mono frame fills the ring exactly.
    context.set(0, 1u | 3u << 20 | 4u << 22);
    context.set(1, 1u | 3u << 27 | 1u << 31);
    context.set(2, 94);
    context.set(4, first << 31);
    context.set(5, rig.input_apu);
    context.set(6, rig.input_apu + static_cast<u32>(xma::kPacketBytes));
    context.set(7, rig.output_apu);
    rig.submit(audio::detail::kEnableXma, {1});
    audio::detail::pump_once();
    // Freeze the shared words while refilling, with no concurrent snapshot
    // by the background decoder. The input order must survive in the context.
    rig.submit(audio::detail::kDisableXma, {1});
    CHECK(context.field(1, 31, 1) == 0);
    CHECK(context.field(0, 20, 2) == (1u << other));
    CHECK(context.field(4, 31, 1) == other);
    CHECK(context.field(2, 0, 26) == 0);

    context.set_field(0, 20 + first, 1, 1);
    rig.submit(audio::detail::kEnableXma, {1});
    rig.submit(audio::detail::kAdvanceXmaRead, {1, 4});
    audio::detail::pump_once();
    rig.submit(audio::detail::kDisableXma, {1});
    CHECK(context.field(1, 31, 1) == 0);
    CHECK(context.field(0, 20, 2) == 3);
    CHECK(context.field(4, 31, 1) == other);
    CHECK(context.field(2, 0, 26) == 63);  // first frame of the queued packet
  }
}

// audio.rs `xma_read_blocks_past_the_ring_end_wrap` and
// `xma_write_blocks_past_the_ring_end_wrap`: a block number past the end of
// a ring of four (6) is block 2 of it.
TEST(audio_xma_ring_blocks_past_the_end_wrap) {
  {
    XmaRig rig(0x400);
    REQUIRE(rig.ok);
    const audio::detail::Context context = rig.context(1);
    // Looping forever from the first frame to the last, and read block 6.
    context.set(0, 2u | 255u << 12 | 1u << 20 | 4u << 22);
    context.set(1, 1u << 31 | 3u << 27);
    context.set(2, 32);
    context.set(3, 32);
    context.set(4, static_cast<u32>(xma::kPacketBytes * 8 + 32 + 2 * 31));
    context.set(5, rig.input_apu);
    context.set(7, rig.output_apu);
    context.set(9, 6);
    rig.submit(audio::detail::kEnableXma, {1});
    audio::detail::pump_once();
    // Blocks 0 and 1 written (silence), 2 and 3 left for the title.
    CHECK(context.field(0, 27, 5) == 2);
    CHECK(context.field(1, 31, 1) == 0);
    CHECK(rig.bytes_are(0, 0x200, 0));
    CHECK(rig.bytes_are(0x200, 0x400, 0x55));
    rig.submit(audio::detail::kDisableXma, {1});
  }
  {
    XmaRig rig(0x800);
    REQUIRE(rig.ok);
    const audio::detail::Context context = rig.context(1);
    // The same, with write block 6 and read block 1.
    context.set(0, 2u | 255u << 12 | 1u << 20 | 4u << 22 | 6u << 27);
    context.set(1, 1u << 31 | 3u << 27);
    context.set(2, 32);
    context.set(3, 32);
    context.set(4, static_cast<u32>(xma::kPacketBytes * 8 + 32 + 2 * 31));
    context.set(5, rig.input_apu);
    context.set(7, rig.output_apu);
    context.set(9, 1);
    rig.submit(audio::detail::kEnableXma, {1});
    audio::detail::pump_once();
    // Blocks 2, 3 and 0 written (silence), 1 left for the title, and
    // nothing past the ring.
    CHECK(context.field(0, 27, 5) == 1);
    CHECK(context.field(1, 31, 1) == 0);
    CHECK(rig.bytes_are(0x400, 0x800, 0x55));
    CHECK(rig.bytes_are(0, 0x100, 0));
    CHECK(rig.bytes_are(0x100, 0x200, 0x55));
    CHECK(rig.bytes_are(0x200, 0x400, 0));
    rig.submit(audio::detail::kDisableXma, {1});
  }
}

TEST(audio_xma_frame_across_two_valid_inputs) {
  constexpr usize kBits = xma::kPacketBytes * 8;
  // The same 31-bit silent mono frame as silent_stream, MSB first.
  constexpr u32 kSilent = (31u << 16) | (0b10u << 14);
  for (const u32 first : {0u, 1u}) {
    // Split the frame after its length, then inside the length itself.
    const u32 prefix = first == 0 ? 16u : 8u;
    const u32 tail = 31u - prefix;
    const usize start = kBits - prefix;
    for (const bool matches : {true, false}) {
      XmaRig rig(12 * audio::detail::kBlockBytes);
      REQUIRE(rig.ok);
      std::vector<u8> data(2 * xma::kPacketBytes, 0xff);
      const auto put = [&](usize at, u32 value, usize width) {
        for (usize i = 0; i < width; ++i) {
          const usize p = at + i;
          const u8 bit = static_cast<u8>((value >> (width - 1 - i)) & 1u);
          data[p / 8] = static_cast<u8>((data[p / 8] & ~(0x80u >> (p % 8))) | (bit << (7 - p % 8)));
        }
      };
      // A mismatched continuation must leave the next independent frame intact.
      const u32 offset = tail + (matches ? 0u : 1u);
      put(0, 1u << 26 | static_cast<u32>(start - 32) << 11, 32);
      put(kBits, 1u << 26 | offset << 11, 32);
      put(start, kSilent >> tail, prefix);
      put(kBits + 32, kSilent, tail);
      put(kBits + 32 + offset, kSilent, 31);
      if (matches) {
        const auto frame = xma::read_frame(data, start);
        REQUIRE(frame && frame->next == kBits + 32 + offset);
        xma::Decoder decoder(1, 48'000);
        std::vector<i16> pcm;
        const auto decoded = decoder.decode(frame->data, frame->bits, pcm);
        REQUIRE(decoded);
      }
      // Reverse physical order so the second packet must come from the
      // alternate input address, even though the heap allocation is shared.
      auto* const base = static_cast<u8*>(rig.input);
      std::memcpy(base + xma::kPacketBytes, data.data(), xma::kPacketBytes);
      std::memcpy(base, data.data() + xma::kPacketBytes, xma::kPacketBytes);
      const auto context = rig.context(1);
      context.set(0, 1u | 3u << 20 | 12u << 22);
      context.set(1, 1u | 3u << 27 | 1u << 31);
      context.set(4, first << 31);
      context.set(5 + first, rig.input_apu + static_cast<u32>(xma::kPacketBytes));
      context.set(6 - first, rig.input_apu);
      context.set(7, rig.output_apu);
      rig.submit(audio::detail::kEnableXma, {1});
      audio::detail::pump_once();
      // One or two complete frames and exactly one overlap tail.
      const usize samples = (matches ? 2u : 1u) * xma::kFrameSamples + xma::kFrameSamples / 2;
      CHECK(audio::detail::produced(1) == samples);
      rig.submit(audio::detail::kDisableXma, {1});
      CHECK(context.field(0, 20, 2) == 0);
      CHECK(context.field(2, 26, 5) == audio::detail::kInputInvalid);
      CHECK(rig.bytes_are(0, samples * 2, 0));
      CHECK(rig.bytes_are(samples * 2, rig.ring_bytes, 0x55));
    }
  }
}

// audio.rs `consecutive_contexts_go_on_through_the_overlap_buffer` and
// `releasing_the_contexts_drops_the_carries`, through the commands: a
// context with an overlap buffer keeps its carry there when its input runs
// out, instead of flushing it; the next context of the voice goes on from
// it, once.
TEST(audio_xma_overlap_buffer_carries_a_voice) {
  const usize kRing = 31 * 0x100;
  {
    XmaRig rig(kRing);
    REQUIRE(rig.ok);
    // A small buffer in a block of its own, smaller than the whole carry.
    void* overlap = nullptr;
    u32 overlap_apu = 0;
    REQUIRE(audio::ApuAlloc(&overlap, &overlap_apu, 0x100, 0x80, 2) == kOk);
    u8* const kept = static_cast<u8*>(overlap);
    std::memset(kept, 0x55, 0x100);
    const usize carries_before = audio::detail::carries_kept();

    const audio::detail::Context first = rig.context(0);
    const auto set_up_first = [&] {
      // Two packets, input 0 valid, a ring of 31 blocks, 48 kHz mono, an
      // overlap buffer.
      for (usize w = 0; w < 16; ++w) first.set(w, 0);
      first.set(0, 2u | 1u << 20 | 31u << 22);
      first.set(1, 1u << 31 | 3u << 27);
      first.set(2, 32);
      first.set(5, rig.input_apu);
      first.set(7, rig.output_apu);
      first.set(8, overlap_apu);
    };
    set_up_first();
    rig.submit(audio::detail::kEnableXma, {0});
    audio::detail::pump_once();
    CHECK(first.field(2, 31, 1) == 1);
    // Six frames, and no tail: it went to the buffer.
    CHECK(audio::detail::produced(0) == std::optional<usize>(6 * xma::kFrameSamples));
    CHECK(std::memcmp(kept, audio::detail::kCarryTag, 4) == 0 && kept[4] == 1);
    bool past_untouched = true;
    for (usize i = audio::detail::kCarryMarkBytes; i < 0x100; ++i) past_untouched = past_untouched && kept[i] == 0x55;
    CHECK(past_untouched);
    CHECK(audio::detail::carries_kept() == carries_before + 1);
    rig.submit(audio::detail::kDisableXma, {0});

    // A context of other channels does not take it.
    const audio::detail::Context next = rig.context(1);
    const auto set_up_next = [&](u32 buffer_apu, bool stereo) {
      for (usize w = 0; w < 16; ++w) next.set(w, 0);
      next.set(1, 3u << 27 | (stereo ? 1u << 29 : 0u));
      next.set(8, buffer_apu);
    };
    set_up_next(overlap_apu, true);
    rig.submit(audio::detail::kEnableXma, {1});
    CHECK(audio::detail::carries_kept() == carries_before + 1);
    CHECK(std::memcmp(kept, audio::detail::kCarryTag, 4) == 0);
    rig.submit(audio::detail::kDisableXma, {1});
    // The next context of the voice, given the same buffer, goes on from
    // it; once: the marker is cleared and the carry gone.
    set_up_next(overlap_apu, false);
    rig.submit(audio::detail::kEnableXma, {1});
    CHECK(audio::detail::carries_kept() == carries_before);
    const u8 cleared[4] = {0, 0, 0, 0};
    CHECK(std::memcmp(kept, cleared, 4) == 0);
    rig.submit(audio::detail::kDisableXma, {1});

    // A title that copies the buffer's bytes to another buffer: the marker
    // goes with them, and the carry with it.
    set_up_first();
    std::memset(rig.output, 0x55, kRing);
    rig.submit(audio::detail::kEnableXma, {0});
    audio::detail::pump_once();
    rig.submit(audio::detail::kDisableXma, {0});
    CHECK(audio::detail::carries_kept() == carries_before + 1);
    void* copy = nullptr;
    u32 copy_apu = 0;
    REQUIRE(audio::ApuAlloc(&copy, &copy_apu, 0x100, 0x80, 2) == kOk);
    std::memcpy(copy, overlap, 0x100);
    set_up_next(copy_apu, false);
    rig.submit(audio::detail::kEnableXma, {1});
    CHECK(audio::detail::carries_kept() == carries_before);
    rig.submit(audio::detail::kDisableXma, {1});

    // Releasing the contexts (the rig's end) drops every kept carry.
    set_up_first();
    rig.submit(audio::detail::kEnableXma, {0});
    audio::detail::pump_once();
    rig.submit(audio::detail::kDisableXma, {0});
    CHECK(audio::detail::carries_kept() == carries_before + 1);
    audio::ApuFree(copy);
    audio::ApuFree(overlap);
  }
  CHECK(audio::detail::carries_kept() == 0);
}

// audio.rs `a_loop_skips_subframes_of_its_first_frame`, by the samples that
// reach the ring: a loop over the first two frames, which ends after the
// second frame's second subframe and starts two subframes into the first.
TEST(audio_xma_loop_skips_subframes_of_its_first_frame) {
  XmaRig rig(31 * 0x100);
  REQUIRE(rig.ok);
  const audio::detail::Context context = rig.context(2);
  // Frames start at bits 32, 63 and 94 of each packet. Two packets, one
  // loop, input 0 valid, a ring of 31 blocks; 48 kHz mono.
  const u32 end_subframe = 1, skip_subframes = 2;
  context.set(0, 2u | 1u << 12 | 1u << 20 | 31u << 22);
  context.set(1, 1u << 31 | 3u << 27 | end_subframe << 12 | skip_subframes << 17);
  context.set(2, 32);
  context.set(3, 32);
  context.set(4, 63);
  context.set(5, rig.input_apu);
  context.set(7, rig.output_apu);
  rig.submit(audio::detail::kEnableXma, {2});
  audio::detail::pump_once();
  CHECK(context.field(2, 31, 1) == 1);
  CHECK(context.field(0, 12, 8) == 0);
  // The first frame whole (4 subframes), the loop's last frame cut after
  // two, the loop's first frame again without its first two, then both
  // whole, the third, the second packet's three, and the flushed tail of
  // half a frame: 4 + 2 + 2 + 4 + 4 + 12 subframes and two more.
  CHECK(audio::detail::produced(2) == std::optional<usize>(30 * xma::kSubframeSamples));
  rig.submit(audio::detail::kDisableXma, {2});
}

TEST(audio_module_table) {
  const auto m = audio::module();
  CHECK(m.name == "audio");
  CHECK(m.serves("acphal.dll"));
  CHECK(m.exports.size() == 10);
  const auto d = dsp::module();
  CHECK(d.name == "dsp");
  CHECK(d.serves("chad.dll"));
  CHECK(d.exports.size() == 5);
}

// ---- dsp on a worker (LARP_AUDIO_DECODE_THREAD, larp/hle/perf_switch.h)

#include <windows.h>

#include <thread>

#include "larp/hle/perf_switch.h"

namespace {

struct DspWorker {
  explicit DspWorker(bool on) { larp::hle::perfsw::audio_decode_thread.force(on); }
  ~DspWorker() { larp::hle::perfsw::audio_decode_thread.force(std::nullopt); }
};

bool dsp_done(const dsp::Status* status, u32 ticket) {
  for (int k = 0; k < 200'000; ++k) {
    if (dsp::detail::load_completed(*status) == ticket) return true;
    if (k > 100) Sleep(0);
  }
  return false;
}

// One session on either path: `streams` convolution streams of different
// responses, `blocks` blocks each, every stream's input reused in place and
// its output a buffer of its own (as the title's), read once completed.
std::vector<float> dsp_session(bool worker, u32 streams, u32 blocks, bool* on_worker) {
  const DspWorker w(worker);
  std::vector<float> all;
  alignas(64) static char memory[0x10000];
  dsp::Dsp* connection = nullptr;
  if (!(dsp::XDspConnectWithMaximumStreamLimit(memory, 0x10000, 1, streams, 2, &connection) == 0)) {
    CHECK(false);
    return all;
  }
  *on_worker = dsp::detail::on_worker(connection);
  struct One {
    std::vector<float> ir, in, out;
    const dsp::Status* status = nullptr;
    dsp::Stream* stream = nullptr;
  };
  std::vector<One> s(streams);
  u32 seed = 99;
  const auto next = [&] {
    seed = seed * 1'664'525u + 1'013'904'223u;
    return static_cast<float>(static_cast<i32>(seed >> 8) % 10'000) / 10'000.0f;
  };
  for (u32 i = 0; i < streams; ++i) {
    s[i].ir.resize(kN * (1 + i % 3));
    for (float& x : s[i].ir) x = next() * 0.01f;
    s[i].in.resize(dsp::kBlockSize);
    s[i].out.assign(dsp::kBlockSize, 7.0f);
    const dsp::StreamDesc desc = conv_desc(s[i].ir);
    if (!(dsp::XDspActivate(connection, &desc, &s[i].status, &s[i].stream) == 0)) {
    CHECK(false);
    return all;
  }
  }
  for (u32 b = 0; b < blocks; ++b) {
    std::vector<u32> tickets(streams);
    for (u32 i = 0; i < streams; ++i) {
      for (float& x : s[i].in) x = next();
      dsp::Command command{};
      command.gains[0] = 0.25f + 0.05f * static_cast<float>(b % 7);
      command.gains[1] = 0.25f + 0.05f * static_cast<float>((b + 1) % 7);
      command.input = s[i].in.data();
      command.output = b % 5 == 4 ? s[i].in.data() : s[i].out.data();  // now and then in place
      CHECK(dsp::XDspSubmitCommand(s[i].stream, &command, &tickets[i]) == 0);
      CHECK(tickets[i] == b + 1);
      // The input is the title's again at once: the block must not read it later.
      if (command.output != s[i].in.data()) std::fill(s[i].in.begin(), s[i].in.end(), -3.0f);
    }
    for (u32 i = 0; i < streams; ++i) {
      if (!(dsp_done(s[i].status, tickets[i]))) {
    CHECK(false);
    return all;
  }
      CHECK(s[i].status->result == 0);
      const std::vector<float>& from = b % 5 == 4 ? s[i].in : s[i].out;
      all.insert(all.end(), from.begin(), from.end());
    }
  }
  for (One& one : s) CHECK(dsp::XDspDeactivate(one.stream) == 0);
  CHECK(dsp::XDspDisconnect(connection) == 0);
  return all;
}

}  // namespace

// The oracle: a connection's convolutions on its worker give the inline
// path's samples bit for bit.
TEST(dsp_worker_gives_the_inline_path_s_samples_bit_for_bit) {
  bool inline_on_worker = true;
  bool worker_on_worker = false;
  const std::vector<float> inline_path = dsp_session(false, 5, 60, &inline_on_worker);
  const std::vector<float> worker_path = dsp_session(true, 5, 60, &worker_on_worker);
  CHECK(!inline_on_worker);
  CHECK(worker_on_worker);
  REQUIRE(inline_path.size() == worker_path.size());
  CHECK(inline_path.size() == usize{5} * 60 * dsp::kBlockSize);
  CHECK(std::memcmp(inline_path.data(), worker_path.data(), inline_path.size() * sizeof(float)) == 0);
  // And the samples are a reverb's, not silence.
  double energy = 0.0;
  for (const float x : inline_path) energy += static_cast<double>(x) * x;
  CHECK(energy > 1.0);
}

TEST(dsp_worker_preserves_tickets_for_empty_and_silent_blocks) {
  const DspWorker worker(true);
  alignas(64) static char memory[0x10000];
  dsp::Dsp* connection = nullptr;
  const auto connected = dsp::XDspConnectWithMaximumStreamLimit(memory, 0x10000, 1, 1, 1, &connection);
  REQUIRE(connected == kOk);
  const std::unique_ptr<dsp::Dsp, decltype(&dsp::XDspDisconnect)> owner(connection, &dsp::XDspDisconnect);
  REQUIRE(dsp::detail::on_worker(connection));
  std::vector<float> ir(kN, 0.01f), out(kBlock), other(kBlock);
  const dsp::StreamDesc desc = conv_desc(ir);
  const dsp::Status* status = nullptr;
  dsp::Stream* stream = nullptr;
  const auto activated = dsp::XDspActivate(connection, &desc, &status, &stream);
  REQUIRE(activated == kOk);
  const std::unique_ptr<dsp::Stream, decltype(&dsp::XDspDeactivate)> active(stream, &dsp::XDspDeactivate);
  CHECK(dsp::detail::load_completed(*status) == 0);
  for (u32 pair = 0; pair < 64; ++pair) {
    std::fill(out.begin(), out.end(), 1.0f);
    dsp::Command command{};
    CHECK(dsp::XDspSubmitCommand(stream, &command, nullptr) == kOk);
    CHECK(status->submitted == 2 * pair + 1);
    command.output = out.data();
    u32 ticket = 0;
    CHECK(dsp::XDspSubmitCommand(stream, &command, &ticket) == kOk);
    CHECK(ticket == 2 * pair + 2);
    const bool done = dsp_done(status, ticket);
    REQUIRE(done);
    CHECK(status->submitted == ticket && dsp::detail::load_completed(*status) == ticket && status->result == kOk);
    CHECK(std::all_of(out.begin(), out.end(), [](float x) { return x == 0.0f; }));
  }

  // Waiting on the second ticket must publish both buffers, including the earlier job.
  std::fill(out.begin(), out.end(), 1.0f);
  std::fill(other.begin(), other.end(), -1.0f);
  dsp::Command silent{};
  silent.output = out.data();
  const auto first = dsp::XDspSubmitCommand(stream, &silent, nullptr);
  REQUIRE(first == kOk);
  silent.output = other.data();
  u32 last = 0;
  const auto second = dsp::XDspSubmitCommand(stream, &silent, &last);
  REQUIRE(second == kOk);
  const bool finished = dsp_done(status, last);
  REQUIRE(finished);
  CHECK(last == 130 && status->result == kOk);
  CHECK(std::all_of(out.begin(), out.end(), [](float x) { return x == 0.0f; }));
  CHECK(std::all_of(other.begin(), other.end(), [](float x) { return x == 0.0f; }));
}

// A title that runs ahead (blocks submitted without waiting) is held at the
// bound and loses nothing; a deactivated stream's buffer is not written
// after XDspDeactivate returns.
TEST(dsp_worker_bounds_a_burst_and_writes_nothing_after_deactivation) {
  const DspWorker w(true);
  alignas(64) static char memory[0x10000];
  dsp::Dsp* connection = nullptr;
  REQUIRE(dsp::XDspConnectWithMaximumStreamLimit(memory, 0x10000, 1, 2, 2, &connection) == 0);
  REQUIRE(dsp::detail::on_worker(connection));
  std::vector<float> ir(kN * 3, 0.001f);
  const dsp::StreamDesc desc = conv_desc(ir);
  const dsp::Status* status = nullptr;
  dsp::Stream* stream = nullptr;
  REQUIRE(dsp::XDspActivate(connection, &desc, &status, &stream) == 0);
  std::vector<float> in(dsp::kBlockSize, 0.5f), out(dsp::kBlockSize, 0.0f);
  dsp::Command command{};
  command.gains[0] = command.gains[1] = 1.0f;
  command.input = in.data();
  command.output = out.data();
  // Drain the shared figures first: the count below is this burst's, not
  // whatever an earlier test left in the counter.
  (void)dsp::detail::take_figures();
  u32 ticket = 0;
  for (u32 b = 0; b < 200; ++b) CHECK(dsp::XDspSubmitCommand(stream, &command, &ticket) == 0);
  CHECK(ticket == 200);
  CHECK(status->submitted == 200);
  REQUIRE(dsp_done(status, 200));
  CHECK(status->result == 0);
  // More blocks, and the stream goes away under them.
  for (u32 b = 0; b < 2; ++b) CHECK(dsp::XDspSubmitCommand(stream, &command, &ticket) == 0);
  CHECK(dsp::XDspDeactivate(stream) == 0);
  std::fill(out.begin(), out.end(), 123.0f);
  Sleep(30);
  bool untouched = true;
  for (const float x : out) untouched = untouched && x == 123.0f;
  CHECK(untouched);
  // A stream activated after it works as the first did.
  REQUIRE(dsp::XDspActivate(connection, &desc, &status, &stream) == 0);
  CHECK(dsp::XDspSubmitCommand(stream, &command, &ticket) == 0);
  CHECK(ticket == 1);
  REQUIRE(dsp_done(status, 1));
  CHECK(dsp::XDspDeactivate(stream) == 0);
  // Counters are updated after completion, even for a deactivated stream.
  // Join the worker before checking the exact count for this single run.
  CHECK(dsp::XDspDisconnect(connection) == 0);
  const dsp::detail::Figures figures = dsp::detail::take_figures();
  CHECK(figures.worker_blocks == 203);
  CHECK(figures.caller_over <= figures.calls);
  CHECK(figures.worker_over <= figures.queue_to_end_over);
  CHECK(figures.wait_over <= figures.queue_to_end_over);
  CHECK(figures.queue_to_end_over <= figures.worker_blocks);
  const auto cleared = dsp::detail::take_figures();
  CHECK(cleared.caller_over == 0 && cleared.worker_over == 0);
  CHECK(cleared.wait_over == 0 && cleared.queue_to_end_over == 0);
}

// Upstream #5534 (audio.rs `step_output_address_rejects_u32_overflow_wraparound`,
// `write_notification_rejects_unaligned_and_tail_out_of_bounds`), and the
// block memory a decoder pass holds outliving `ApuFree`.
TEST(audio_heap_slices_hold_and_writes_are_bounded) {
  using audio::detail::kBlockBytes;
  using audio::detail::step_output_address;
  CHECK(step_output_address(0x1'0000, 0) == std::optional<u32>(0x1'0000));
  CHECK(step_output_address(0x1'0000, 3) == std::optional<u32>(static_cast<u32>(0x1'0000 + 3 * kBlockBytes)));
  // These wrapped around to a low address before.
  CHECK(!step_output_address(0xFFFF'FE00, 2));
  CHECK(!step_output_address(0xFFFF'FF00, 1));

  void* p = nullptr;
  u32 apu = 0;
  REQUIRE(audio::ApuAlloc(&p, &apu, 10, 16, 0) == kOk);
  const u8* bytes = static_cast<const u8*>(p);
  const auto all_zero = [&] {
    bool zero = true;
    for (usize i = 0; i < 10; ++i) zero = zero && bytes[i] == 0;
    return zero;
  };
  CHECK(!audio::detail::write_notification(0));
  CHECK(!audio::detail::write_notification(apu + 1));
  // apu + 8 .. apu + 12 runs 2 bytes past a 10-byte block.
  CHECK(!audio::detail::write_notification(apu + 8));
  CHECK(all_zero());
  CHECK(audio::detail::write_notification(apu + 4));
  u32 word = 0;
  std::memcpy(&word, bytes + 4, 4);
  CHECK(word == 1);

  // A held slice keeps the block's memory past ApuFree; the device range
  // is free at once.
  auto hold = audio::detail::heap_hold(apu + 4, sizeof(word));
  const std::weak_ptr<void> owner = hold;
  CHECK(hold.get() == bytes + 4);
  audio::ApuFree(p);
  REQUIRE(hold != nullptr);
  CHECK(audio::ApuMapApuAddress(apu) == nullptr);
  CHECK(audio::detail::heap_hold(apu, 4) == nullptr);
  CHECK(!owner.expired());
  word = 0;
  std::memcpy(&word, hold.get(), sizeof(word));
  CHECK(word == 1);
  hold.reset();
  CHECK(owner.expired());
}

// convolution.rs `non_finite_input_is_silence` (upstream #5132): a NaN or an
// infinity in the input is silence, not NaN in every later output sample.
TEST(dsp_convolver_non_finite_input_is_silence) {
  // Two partitions of the delay response: a NaN in the ring would reach the
  // next block's output through the second one too.
  std::vector<float> ir(2 * kN, 0.0f);
  for (usize b = 0; b < kBlock; ++b) {
    ir[2 * b] = (b % 2 == 0) ? 1.0f : -1.0f;
    ir[kN + 2 * b] = -0.5f * ir[2 * b];
  }
  auto c = dsp::convolution::ConvolutionState::from_desc(conv_desc(ir));
  REQUIRE(c.has_value());
  std::vector<float> in(kBlock, 0.0f);
  // Equal neighbors cancel in the omitted Nyquist bin.
  in[4] = in[5] = 1.0f;
  in[6] = std::numeric_limits<float>::quiet_NaN();
  in[7] = std::numeric_limits<float>::infinity();
  in[8] = -std::numeric_limits<float>::infinity();
  std::vector<float> out(kBlock, 9.0f);
  const std::vector<float> quiet(kBlock, 0.0f);
  for (int block = 0; block < 3; ++block) {
    c->process(block == 0 ? in : quiet, out, {1.0f, 1.0f});
    const float delayed = block == 0 ? 2.0f : (block == 1 ? -1.0f : 0.0f);
    bool matches = true;
    for (usize i = 0; i < kBlock; ++i) {
      const float want = (i == 4 || i == 5) ? delayed : 0.0f;
      if (!std::isfinite(out[i]) || std::abs(out[i] - want) >= 1e-3f) matches = false;
    }
    CHECK(matches);
  }
}

// net.rs `blocked_name_lookups_clear_the_result` and
// `blocked_name_space_queries_clear_the_handle` (upstream #5128): a blocked
// lookup leaves no stale result for a caller that frees it on any return.
TEST(net_blocked_lookups_clear_the_result) {
  int stale = 0;
  void* result = &stale;
  CHECK(net::getaddrinfo("blocked.example", nullptr, nullptr, &result) == net::kHostNotFound);
  CHECK(result == nullptr);
  result = &stale;
  CHECK(net::GetAddrInfoW(L"blocked.example", nullptr, nullptr, &result) == net::kHostNotFound);
  CHECK(result == nullptr);
  result = &stale;
  CHECK(net::GetAddrInfoExA("blocked.example", nullptr, 0, nullptr, nullptr, &result, nullptr, nullptr, nullptr,
                            nullptr) == net::kHostNotFound);
  CHECK(result == nullptr);
  result = &stale;
  CHECK(net::GetAddrInfoExW(L"blocked.example", nullptr, 0, nullptr, nullptr, &result, nullptr, nullptr, nullptr,
                            nullptr) == net::kHostNotFound);
  CHECK(result == nullptr);
  // A null result pointer is not written.
  CHECK(net::getaddrinfo("blocked.example", nullptr, nullptr, nullptr) == net::kHostNotFound);
  net::Handle lookup = &stale;
  CHECK(net::WSALookupServiceBeginA(nullptr, 0, &lookup) == net::kSocketError);
  CHECK(lookup == nullptr);
  lookup = &stale;
  CHECK(net::WSALookupServiceBeginW(nullptr, 0, &lookup) == net::kSocketError);
  CHECK(lookup == nullptr);
  CHECK(net::WSALookupServiceBeginA(nullptr, 0, nullptr) == net::kSocketError);
}
