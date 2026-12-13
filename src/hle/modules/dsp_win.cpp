// See larp/hle/modules/dsp.h.
#include "larp/hle/modules/dsp.h"

#include <windows.h>

#include <atomic>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>
#include <numbers>
#include <string>
#include <thread>
#include <utility>

#include "larp/core/containers/spsc_ring.h"
#include "larp/core/log.h"
#include "larp/hle/modules/xasync.h"
#include "larp/hle/perf_switch.h"
#include "larp/hle/worker.h"

// The sums below are computed as written (no fused multiply-add), like the
// Rust.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif

namespace larp::hle::dsp {

using xasync::kInvalidArg;
using xgameruntime::kOk;

namespace {

// Test binary32 before arithmetic, preserving every finite bit pattern.
constexpr float finite_or_zero(float value) noexcept {
  constexpr u32 kExponent = 0x7F80'0000u;
  const u32 bits = std::bit_cast<u32>(value);
  return std::bit_cast<float>((bits & kExponent) == kExponent ? 0u : bits);
}

}  // namespace

namespace fft {

const FftPlan& fft_plan() {
  // Never destroyed: title threads may still mix while the process ends.
  static const FftPlan* const plan = [] {
    auto* p = new FftPlan;
    for (usize q = 0; q < kCfftHalf; ++q) {
      u16 r = 0;
      for (u32 b = 0; b < kCfftLog2 - 1; ++b) {
        if ((q >> b) & 1u) r = static_cast<u16>(r | (1u << (kCfftLog2 - 2 - b)));
      }
      p->bit_rev_9[q] = r;
    }
    usize pair_idx = 0;
    for (usize i = 0; i < kCfftSize; ++i) {
      usize j = 0;
      for (u32 b = 0; b < kCfftLog2; ++b) {
        if ((i >> b) & 1u) j |= usize{1} << (kCfftLog2 - 1 - b);
      }
      if (i < j) {
        p->swap_pairs[pair_idx] = {static_cast<u16>(i), static_cast<u16>(j)};
        pair_idx += 1;
      }
    }
    LARP_ASSERT(pair_idx == kSwapPairCount);
    for (u32 stage = 2; stage < kCfftLog2; ++stage) {
      const usize half = usize{1} << stage;
      const double len = static_cast<double>(half << 1);
      for (usize k = 0; k < half; ++k) {
        const double angle = 2.0 * std::numbers::pi * static_cast<double>(k) / len;
        const float c = static_cast<float>(std::cos(angle));
        const float s = static_cast<float>(std::sin(angle));
        p->fwd_twiddles.re[half + k] = c;
        p->fwd_twiddles.im[half + k] = -s;
        p->inv_twiddles.re[half + k] = c;
        p->inv_twiddles.im[half + k] = s;
      }
    }
    for (usize k = 0; k < kCfftHalf; ++k) {
      const double angle = std::numbers::pi * static_cast<double>(k) / static_cast<double>(kCfftSize);
      p->r2c_re[k] = static_cast<float>(-std::sin(angle));
      p->r2c_im[k] = static_cast<float>(-std::cos(angle));
    }
    return p;
  }();
  return *plan;
}

void pack_zero_padded_input(std::span<const float, kBlockSize> input, Spectrum& dst, const FftPlan& plan) {
  // A non-finite sample would poison the convolution history (upstream #5132).
  // Clear it while packing, before the first FFT operation.
  for (usize q = 0; q < kCfftHalf; ++q) {
    const usize j = plan.bit_rev_9[q];
    const float even = finite_or_zero(input[2 * j]);
    const float odd = finite_or_zero(input[2 * j + 1]);
    dst.re[2 * q] = even;
    dst.re[2 * q + 1] = even;
    dst.im[2 * q] = odd;
    dst.im[2 * q + 1] = odd;
  }
}

void bit_reverse_swap(Spectrum& buf, const FftPlan& plan) {
  for (const auto& pair : plan.swap_pairs) {
    std::swap(buf.re[pair[0]], buf.re[pair[1]]);
    std::swap(buf.im[pair[0]], buf.im[pair[1]]);
  }
}

void fft1024(Spectrum& buf, const FftPlan& plan, bool inverse, bool skip_stage0) {
  float* const re = buf.re.data();
  float* const im = buf.im.data();
  if (!skip_stage0) {
    for (usize i = 0; i < kCfftSize; i += 2) {
      const float ur = re[i];
      const float tr = re[i + 1];
      const float ui = im[i];
      const float ti = im[i + 1];
      re[i] = ur + tr;
      im[i] = ui + ti;
      re[i + 1] = ur - tr;
      im[i + 1] = ui - ti;
    }
  }

  // Stage 1: half = 2, twiddles = [1, -+i].
  for (usize i = 0; i < kCfftSize; i += 4) {
    const float u0r = re[i];
    const float u0i = im[i];
    const float t0r = re[i + 2];
    const float t0i = im[i + 2];
    re[i] = u0r + t0r;
    im[i] = u0i + t0i;
    re[i + 2] = u0r - t0r;
    im[i + 2] = u0i - t0i;

    const float u1r = re[i + 1];
    const float u1i = im[i + 1];
    const float v1r = re[i + 3];
    const float v1i = im[i + 3];
    const float t1r = inverse ? -v1i : v1i;
    const float t1i = inverse ? v1r : -v1r;
    re[i + 1] = u1r + t1r;
    im[i + 1] = u1i + t1i;
    re[i + 3] = u1r - t1r;
    im[i + 3] = u1i - t1i;
  }

  const Spectrum& tw = inverse ? plan.inv_twiddles : plan.fwd_twiddles;
  for (u32 stage = 2; stage < kCfftLog2; ++stage) {
    const usize half = usize{1} << stage;
    const usize step = half << 1;
    const float* const wr = tw.re.data() + half;
    const float* const wi = tw.im.data() + half;
    for (usize start = 0; start < kCfftSize; start += step) {
      float* const ur = re + start;
      float* const ui = im + start;
      float* const vr = ur + half;
      float* const vi = ui + half;
      for (usize k = 0; k < half; ++k) {
        const float ar = ur[k];
        const float ai = ui[k];
        const float br = vr[k];
        const float bi = vi[k];
        const float cr = wr[k];
        const float ci = wi[k];
        const float tr = br * cr - bi * ci;
        const float ti = br * ci + bi * cr;
        ur[k] = ar + tr;
        ui[k] = ai + ti;
        vr[k] = ar - tr;
        vi[k] = ai - ti;
      }
    }
  }
}

void r2c_unpack(const Spectrum& src, Spectrum& dst, const FftPlan& plan) {
  dst.re[0] = src.re[0] + src.im[0];
  dst.im[0] = 0.0f;
  dst.re[kCfftHalf] = src.re[kCfftHalf];
  dst.im[kCfftHalf] = -src.im[kCfftHalf];
  for (usize k = 1; k < kCfftHalf; ++k) {
    const usize nk = kCfftSize - k;
    const float ar = src.re[k];
    const float ai = src.im[k];
    const float br = src.re[nk];
    const float bi = src.im[nk];
    const float er = 0.5f * (ar + br);
    const float ei = 0.5f * (ai - bi);
    const float dr = 0.5f * (ar - br);
    const float di = 0.5f * (ai + bi);
    const float tr = plan.r2c_re[k];
    const float ti = plan.r2c_im[k];
    const float pr = tr * dr - ti * di;
    const float pi = tr * di + ti * dr;
    dst.re[k] = er + pr;
    dst.im[k] = ei + pi;
    dst.re[nk] = er - pr;
    dst.im[nk] = pi - ei;
  }
}

void c2r_pack(Spectrum& buf, const FftPlan& plan) {
  buf.im[0] = buf.re[0];
  buf.re[kCfftHalf] *= 2.0f;
  buf.im[kCfftHalf] *= -2.0f;
  for (usize k = 1; k < kCfftHalf; ++k) {
    const usize nk = kCfftSize - k;
    const float ar = buf.re[k];
    const float ai = buf.im[k];
    const float br = buf.re[nk];
    const float bi = buf.im[nk];
    const float er = ar + br;
    const float ei = ai - bi;
    const float dr = ar - br;
    const float di = ai + bi;
    const float tr = plan.r2c_re[k];
    const float ti = plan.r2c_im[k];
    const float pr = tr * dr + ti * di;
    const float pi = tr * di - ti * dr;
    buf.re[k] = er + pr;
    buf.im[k] = ei + pi;
    buf.re[nk] = er - pr;
    buf.im[nk] = pi - ei;
  }
}

}  // namespace fft

namespace convolution {

namespace {

using fft::kCfftHalf;
using fft::kFftSize;
using fft::kHalfBins;
using fft::kIfftScale;
using fft::Spectrum;

// The first word of a trailing partition that is not response.
constexpr u32 kIrSentinel = 0xFFFFACE1u;

// The ring index `delay` partitions behind `head` (0 <= delay < len).
usize ring_slot(usize head, usize len, usize delay) noexcept {
  return head >= delay ? head - delay : head + len - delay;
}

usize ring_next(usize head, usize len) noexcept { return head + 1 == len ? 0 : head + 1; }

}  // namespace

std::optional<ConvolutionState> ConvolutionState::from_desc(const StreamDesc& desc) {
  const u32 kind = desc.kind;
  const u32 frames = desc.frames;
  const u32 channels = desc.channels;
  const u32 ir_floats = desc.ir_floats;
  const float* const ir = desc.ir;
  if (kind != kConvolution || channels != 1 || frames != kBlockSize || ir == nullptr) return std::nullopt;
  usize num_partitions = static_cast<usize>(ir_floats) / kFftSize;
  if (num_partitions == 0) return std::nullopt;
  // num_partitions * kFftSize floats of the title's, per StreamDesc.
  if (std::bit_cast<u32>(ir[(num_partitions - 1) * kFftSize]) == kIrSentinel) num_partitions -= 1;
  if (num_partitions == 0) return std::nullopt;
  ConvolutionState c;
  c.ir_partitions_.resize(num_partitions);
  for (usize p = 0; p < num_partitions; ++p) {
    const float* const part = ir + p * kFftSize;
    Spectrum& spec = c.ir_partitions_[p];
    for (usize b = 0; b < kHalfBins; ++b) {
      // A bad coefficient would affect every block. The trailing marker
      // was identified by its raw bits before this copy.
      spec.re[b] = finite_or_zero(part[2 * b]);
      spec.im[b] = finite_or_zero(part[2 * b + 1]);
    }
  }
  c.num_partitions_ = num_partitions;
  c.ring_.resize(num_partitions);
  c.ring_head_ = 0;
  c.fft_buf_ = std::make_unique<Spectrum>();
  return c;
}

void ConvolutionState::process(std::span<const float> input, std::span<float> output, std::array<float, 2> gains) {
  LARP_ASSERT(input.size() >= kBlockSize && output.size() >= kBlockSize);
  const fft::FftPlan& plan = fft::fft_plan();
  Spectrum& buf = *fft_buf_;
  fft::pack_zero_padded_input(input.first<kBlockSize>(), buf, plan);
  fft::fft1024(buf, plan, false, true);
  fft::r2c_unpack(buf, ring_[ring_head_], plan);

  const usize n = num_partitions_;
  const usize head = ring_head_;
  {
    const Spectrum& x0 = ring_[head];
    const Spectrum& h0 = ir_partitions_[0];
    for (usize b = 0; b < kHalfBins; ++b) {
      buf.re[b] = x0.re[b] * h0.re[b] - x0.im[b] * h0.im[b];
      buf.im[b] = x0.re[b] * h0.im[b] + x0.im[b] * h0.re[b];
    }
  }
  for (usize k = 1; k < n; ++k) {
    const Spectrum& x_part = ring_[ring_slot(head, n, k)];
    const Spectrum& ir_part = ir_partitions_[k];
    for (usize b = 0; b < kHalfBins; ++b) {
      buf.re[b] += x_part.re[b] * ir_part.re[b] - x_part.im[b] * ir_part.im[b];
      buf.im[b] += x_part.re[b] * ir_part.im[b] + x_part.im[b] * ir_part.re[b];
    }
  }
  ring_head_ = ring_next(head, n);

  fft::c2r_pack(buf, plan);
  fft::bit_reverse_swap(buf, plan);
  fft::fft1024(buf, plan, true, false);

  const float gain_start = finite_or_zero(gains[0]);
  const float gain_step = (finite_or_zero(gains[1]) - gain_start) / static_cast<float>(kBlockSize);
  for (usize j = 0; j < kCfftHalf; ++j) {
    const usize i0 = 2 * j;
    const usize i1 = i0 + 1;
    const float g0 = gain_start + gain_step * static_cast<float>(i0);
    const float g1 = gain_start + gain_step * static_cast<float>(i1);
    output[i0] = buf.re[kCfftHalf + j] * kIfftScale * g0;
    output[i1] = buf.im[kCfftHalf + j] * kIfftScale * g1;
  }
}

}  // namespace convolution

namespace {

constexpr Hresult kFail = static_cast<Hresult>(0x80004005u);  // E_FAIL

// Blocks of one stream a worker may hold at a time (queued or running). The
// title submits a block a stream every 21.3 ms and reads its result a block
// later, so one is the steady state and two is a title running ahead; a
// third waits in XDspSubmitCommand until the worker has caught up, which
// bounds the queue and its memory whatever the title does.
constexpr u32 kInFlight = 2;

// What a queued block does when its turn comes.
enum class JobKind : u8 { Convolve, Silence, Nothing };

// One block for a worker: the stream, its ticket, where the result goes, and
// the input's samples themselves (the title reuses its buffer, and convolves
// in place).
struct Job {
  Stream* stream;
  float* output;
  u64 at;
  u32 ticket;
  JobKind kind;
  float gains[2];
  float input[kBlockSize];
};

// What the calls and the worker cost since the figures were last taken.
struct Figures {
  // XDspSubmitCommand, on the caller's thread: the title's mixer.
  Spent caller;
  // A block on a connection's worker, and from queued to started.
  Spent worker;
  Spent waited;
  OverQuantum queue_to_end;
  // XDspSubmitCommand waited for the worker (a stream's blocks at the bound).
  std::atomic<u64> held{0};
  std::atomic<u64> said{0};
};
Figures g_figures;

void say_figures() {
  const u64 now = thread::ticks();
  u64 last = g_figures.said.load(std::memory_order_relaxed);
  if (last == 0) {
    g_figures.said.compare_exchange_strong(last, now, std::memory_order_relaxed);
    return;
  }
  // A different connection can publish a newer timestamp after we read now.
  if (now <= last) return;
  const double seconds = thread::ticks_to_ns(now - last) / 1e9;
  if (seconds < 60.0 || !g_figures.said.compare_exchange_strong(last, now, std::memory_order_relaxed)) return;
  const Spent::Taken caller = g_figures.caller.take();
  const Spent::Taken worker = g_figures.worker.take();
  const Spent::Taken waited = g_figures.waited.take();
  const u64 held = g_figures.held.exchange(0, std::memory_order_relaxed);
  const u64 queue_to_end_over = g_figures.queue_to_end.take();
  // Keep the periodic report off the file and stderr locks. One extra
  // byte lets the queue detect overflow instead of accepting a partial line.
  static LogSite site{"dsp", "", Level::Info, 0, 0};
  char text[kMaxQueuedText + 1];
  const auto line = std::format_to_n(
      text, sizeof text,
      "audio DSP: {:.0f} s: {} blocks; on the caller's thread {:.2f} ms a second (longest call {:.0f} "
      "us); on the worker {:.2f} ms a second over {} blocks (longest {:.0f} us), queued {:.0f} us "
      "before starting on average (longest {:.0f} us); a submit waited for the worker {} times"
      " | >256 frames at 48kHz caller={} queue={} worker={} queue_to_end={}",
      seconds, caller.count, caller.ms() / seconds, caller.longest_us(), worker.ms() / seconds,
      worker.count, worker.longest_us(), waited.mean_us(), waited.longest_us(), held,
      caller.over, waited.over, worker.over, queue_to_end_over);
  log_queued_text(site, std::string_view(text, line.out));
}

}  // namespace

// The worker path (LARP_AUDIO_DECODE_THREAD): a connection's convolution
// blocks run on one thread of ours.
//
// Why: XDspSubmitCommand convolved before it returned, on the title's mixer
// thread (5.33 ms a quantum). Upstream measured 128 ms of every second there
// (195 at worst, up to 3.2 ms in one call) at 250 to 705 blocks a second,
// and 1.9 ms a second with the work moved (larp #2791, #3858). The console's
// own DSP is hardware beside the CPU and the interface is asynchronous
// already: a stream's owner reads `Status::completed` a block later.
//
// How, and what upstream's reviewers asked for:
// - One worker a connection and one queue (a single-producer single-consumer
//   ring made at connect, its slots holding the input's samples): a submit
//   copies one block and allocates nothing; a stream's blocks run in the
//   order they were submitted, with no ticket to lose.
// - The queue is bounded (kInFlight blocks a stream, so max_streams x
//   kInFlight slots), and there is no pool of spare buffers to grow.
// - The result is computed into the worker's own block and copied to the
//   title's buffer under the stream's `out_mu`, only while the stream is not
//   deactivated: XDspDeactivate sets that under the same lock, so nothing is
//   written to the title's memory after it returns.
// - XDspDeactivate waits for the stream's queued blocks (they are dropped
//   unrun once it is deactivated, so this is at most the block in hand) and
//   gives up after 5 s, leaving the stream allocated instead of freeing it
//   under the worker.
// - A block that throws still completes (E_FAIL, silence).
// The convolution itself is the inline path's (ConvolutionState::process on
// the same input samples in the same order), so the two give the same
// samples: the unit tests run both and compare bit for bit.
struct Async {
  explicit Async(usize slots) : jobs(slots) {}
  SpscRing<Job> jobs;
  // Callers of XDspSubmitCommand among themselves; the worker never takes it.
  std::mutex submit_mu;
  Doorbell bell;
  // Moves when the worker has finished a block: what a submit at the bound
  // and XDspDeactivate wait on.
  std::atomic<u32> progress{0};
  std::atomic<bool> stop{false};
  std::thread thread;
  // Allocate the worker's output with the queue, inside the connection's
  // fallback to inline processing if memory runs out.
  alignas(64) std::array<float, kBlockSize> output{};
};

struct Dsp {
  u32 max_streams = 0;
  std::mutex lock;
  u32 active = 0;
  // The worker path; none: blocks are convolved in the call.
  std::unique_ptr<Async> async;
};

struct Stream {
  Dsp* dsp = nullptr;
  u32 frames = 0;
  u32 channels = 0;
  // The stream is on the heap and never moves, so the title's pointer to
  // this stays good until deactivation.
  Status status{};
  // A mono convolution of 1024-frame blocks, computed here; none for every
  // other stream, whose output is silence.
  std::optional<convolution::ConvolutionState> convolution;
  // The worker path: blocks queued or running; and whether the stream is
  // deactivated, with the lock a result is written under.
  std::atomic<u32> in_flight{0};
  std::mutex out_mu;
  bool deactivated = false;
};

namespace {

void work(Dsp* dsp);  // below: a connection's worker

// Whether the CPU convolution reverb is on. Read once, so the command path
// does not ask the process environment for every block.
bool reverb_enabled() {
  static const bool enabled = [] {
    const char* const value = std::getenv("LARP_DSP_REVERB");
    const bool on =
        detail::reverb_enabled_value(value != nullptr ? std::optional<std::string_view>(value) : std::nullopt);
    if (!on) LARP_LOG(Info, "dsp", "audio DSP: CPU convolution reverb disabled; passing dry input through");
    return on;
  }();
  return enabled;
}

}  // namespace

namespace detail {

bool valid(const StreamDesc& desc) noexcept {
  const u32 kind = desc.kind;
  const u32 options = desc.options;
  const u32 frames = desc.frames;
  const u32 channels = desc.channels;
  bool shape = false;
  if (kind == kConvolution) {
    shape = channels >= 1 && channels <= 2 && (frames == 0x200 || frames == 0x400) &&
            (options & kNotForConvolution) == 0;
  } else {
    shape = channels == 1 && (frames == 0x200 || frames == 0x400 || frames == 0x800);
  }
  return shape && ((options & kStereoOptions) == 0 || channels == 2);
}

bool reverb_enabled_value(std::optional<std::string_view> value) noexcept {
  if (!value.has_value()) return true;
  // As str::trim and to_ascii_lowercase.
  std::string_view v = *value;
  const auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
  while (!v.empty() && space(v.front())) v.remove_prefix(1);
  while (!v.empty() && space(v.back())) v.remove_suffix(1);
  std::string lower(v);
  for (char& c : lower) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return !(lower == "0" || lower == "off" || lower == "false" || lower == "no");
}

void dry_passthrough(std::span<const float> input, std::span<float> output, std::array<float, 2> gains) {
  const float gain_start = finite_or_zero(gains[0]);
  const float gain_step = (finite_or_zero(gains[1]) - gain_start) / static_cast<float>(kBlockSize);
  for (usize i = 0; i < kBlockSize; ++i)
    output[i] = finite_or_zero(input[i]) * (gain_start + gain_step * static_cast<float>(i));
}

}  // namespace detail

Hresult XDspConnectWithMaximumStreamLimit(void* base, u32 base_length, u32 ir_seconds, u32 max_streams,
                                          u32 max_channels, Dsp** out) {
  if (base == nullptr || base_length < 0x10000 || base_length > 0x1F400000 || ir_seconds > 0x80 ||
      max_streams > 0x100 || max_channels > 2) {
    return kInvalidArg;
  }
  if (out == nullptr) return kPointer;
  LARP_LOG(Debug, "dsp", "audio DSP: connected", log_arg("base_length", base_length),
           log_arg("ir_seconds", ir_seconds), log_arg("max_streams", max_streams),
           log_arg("max_channels", max_channels));
  auto* dsp = new Dsp;
  dsp->max_streams = max_streams;
  if (perfsw::audio_decode_thread.on() && max_streams > 0) {
    // The queue and the worker; without them (no memory, no thread) the
    // connection is the inline one.
    try {
      dsp->async = std::make_unique<Async>(usize{max_streams} * kInFlight);
      dsp->async->thread = std::thread(work, dsp);
    } catch (...) {
      dsp->async.reset();
      LARP_LOG(Warn, "dsp",
               "audio DSP: no worker for this connection (LARP_AUDIO_DECODE_THREAD); its blocks are convolved in "
               "the title's calls");
    }
  }
  LARP_LOG(Info, "dsp", "audio DSP: where a connection's convolutions run", log_arg("worker", dsp->async != nullptr));
  *out = dsp;
  return kOk;
}

namespace {

// Keep the ABI word in place. Pair with detail::load_completed in C++ consumers.
void complete(Status& status, u32 ticket, Hresult result) noexcept {
  *static_cast<volatile Hresult*>(&status.result) = result;
  std::atomic_ref<u32>(status.completed).store(ticket, std::memory_order_release);
}

// The connection's worker: each queued block in turn.
void work(Dsp* dsp) {
  thread::set_name("larp dsp");
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
  Async& async = *dsp->async;
  const auto run = [&](const Job& job) {
    const u64 start = thread::ticks();
    g_figures.waited.add(start - job.at);
    Stream& stream = *job.stream;
    Hresult result = kOk;
    bool computed = false;
    bool gone;
    {
      const std::lock_guard guard(stream.out_mu);
      gone = stream.deactivated;
    }
    // A deactivated stream's blocks are dropped unrun: nobody reads them.
    if (!gone && job.kind == JobKind::Convolve) {
      try {
        stream.convolution->process(std::span<const float>(job.input, kBlockSize), std::span<float>(async.output),
                                    {job.gains[0], job.gains[1]});
        computed = true;
      } catch (...) {
        result = kFail;
        LARP_LOG_ONCE(Error, "dsp", "audio DSP: a block failed on the worker; it completes with E_FAIL and silence");
      }
    }
    {
      const std::lock_guard guard(stream.out_mu);
      if (!stream.deactivated) {
        if (job.kind == JobKind::Convolve) {
          if (computed)
            std::memcpy(job.output, async.output.data(), kBlockSize * sizeof(float));
          else
            std::memset(job.output, 0, kBlockSize * sizeof(float));
        } else if (job.kind == JobKind::Silence) {
          std::memset(job.output, 0, static_cast<usize>(stream.frames * stream.channels) * sizeof(float));
        }
        complete(stream.status, job.ticket, result);
      }
    }
    // The last touch of the stream: XDspDeactivate may free it from here on.
    stream.in_flight.fetch_sub(1, std::memory_order_acq_rel);
    async.progress.fetch_add(1, std::memory_order_acq_rel);
    thread::wake_all(async.progress);
    const u64 end = thread::ticks();
    g_figures.worker.add(end - start);
    g_figures.queue_to_end.add(end - job.at);
  };
  for (;;) {
    bool ran = false;
    while (const std::optional<Job> job = async.jobs.pop()) {
      run(*job);
      ran = true;
    }
    if (ran) say_figures();
    const u32 seen = async.bell.about_to_sleep();
    if (const std::optional<Job> job = async.jobs.pop()) {
      async.bell.awake();
      run(*job);
      continue;
    }
    if (async.stop.load(std::memory_order_acquire)) {
      async.bell.awake();
      return;
    }
    async.bell.sleep(seen, 50);
  }
}

// Waits for the worker to finish a block, at most `ms`.
void wait_for_progress(Async& async, u32 seen, u32 ms) noexcept { thread::wait_on(async.progress, seen, ms); }

// XDspSubmitCommand for a convolution stream on the worker path.
Hresult submit_to_worker(Stream* stream, const Command* command, u32* ticket) {
  Async& async = *stream->dsp->async;
  const std::lock_guard lock(async.submit_mu);
  Job job{};
  job.stream = stream;
  job.output = command->output;
  job.gains[0] = command->gains[0];
  job.gains[1] = command->gains[1];
  if (command->output == nullptr) {
    job.kind = JobKind::Nothing;
  } else if (command->input != nullptr) {
    job.kind = JobKind::Convolve;
    // One block of the title's, per the command.
    std::memcpy(job.input, command->input, sizeof(job.input));
  } else {
    job.kind = JobKind::Silence;
  }
  Status& status = stream->status;
  const u32 next = status.submitted + 1;
  job.ticket = next;
  // At the bound the caller waits for the worker, which is running this
  // stream's earlier blocks or other streams' before them.
  bool held = false;
  bool reserved = false;
  for (;;) {
    const u32 seen = async.progress.load(std::memory_order_acquire);
    if (!reserved && stream->in_flight.load(std::memory_order_acquire) < kInFlight) {
      stream->in_flight.fetch_add(1, std::memory_order_acq_rel);
      // An awake worker can finish the moment push publishes the queue tail.
      // Publish the submitted ticket first and keep the reservation on retry.
      *static_cast<volatile u32*>(&status.submitted) = next;
      reserved = true;
    }
    if (reserved) {
      job.at = thread::ticks();
      if (async.jobs.push(job)) break;
    }
    if (!std::exchange(held, true)) g_figures.held.fetch_add(1, std::memory_order_relaxed);
    wait_for_progress(async, seen, 1);
  }
  if (ticket != nullptr) *ticket = next;
  async.bell.ring();
  return kOk;
}

}  // namespace

Hresult XDspDisconnect(Dsp* dsp) {
  if (dsp == nullptr) return kInvalidArg;
  // Made by XDspConnectWithMaximumStreamLimit; disconnected once, after its
  // streams.
  if (dsp->async != nullptr) {
    dsp->async->stop.store(true, std::memory_order_release);
    dsp->async->bell.ring();
    if (dsp->async->thread.joinable()) dsp->async->thread.join();
  }
  delete dsp;
  return kOk;
}

Hresult XDspActivate(Dsp* dsp, const StreamDesc* desc, const Status** status, Stream** stream) {
  if (status == nullptr || stream == nullptr) return kPointer;
  if (dsp == nullptr || desc == nullptr) return kInvalidArg;
  if (!detail::valid(*desc)) return kInvalidArg;
  const u32 kind = desc->kind;
  const u32 options = desc->options;
  const u32 frames = desc->frames;
  const u32 channels = desc->channels;
  LARP_LOG(Trace, "dsp", "audio DSP stream: activated", log_arg("kind", kind), log_arg("options", options),
           log_arg("frames", frames), log_arg("channels", channels));
  {
    const std::lock_guard guard(dsp->lock);
    if (dsp->active >= dsp->max_streams) return kOutOfMemory;
    dsp->active += 1;
  }
  auto* made = new Stream;
  made->dsp = dsp;
  made->frames = frames;
  made->channels = channels;
  made->status = Status{0, 0, 0, kOk};
  made->convolution = convolution::ConvolutionState::from_desc(*desc);
  *status = &made->status;
  *stream = made;
  return kOk;
}

Hresult XDspDeactivate(Stream* stream) {
  if (stream == nullptr) return kInvalidArg;
  // Made by XDspActivate; deactivated once. The connection outlives its
  // streams.
  Dsp* dsp = stream->dsp;
  bool free_it = true;
  if (dsp->async != nullptr) {
    Async& async = *dsp->async;
    {
      // From here the worker writes nothing more of this stream's to the
      // title's memory or its status block.
      const std::lock_guard guard(stream->out_mu);
      stream->deactivated = true;
    }
    // Its queued blocks are dropped as the worker reaches them; the block
    // in hand finishes. Bounded: a stream freed under the worker is worse
    // than one left allocated.
    const u64 until = thread::now_ns() + u64{5'000'000'000};
    for (;;) {
      const u32 seen = async.progress.load(std::memory_order_acquire);
      if (stream->in_flight.load(std::memory_order_acquire) == 0) break;
      if (thread::now_ns() > until) {
        free_it = false;
        LARP_LOG(Error, "dsp",
                 "audio DSP stream: its blocks were still with the worker 5 s after deactivation; the stream is "
                 "left allocated");
        break;
      }
      wait_for_progress(async, seen, 1);
    }
  }
  if (free_it) delete stream;
  const std::lock_guard guard(dsp->lock);
  dsp->active -= 1;
  return kOk;
}

Hresult XDspSubmitCommand(Stream* stream, const Command* command, u32* ticket) {
  if (stream == nullptr || command == nullptr) return kInvalidArg;
  // The caller's time in here is the figure the worker path is for.
  const SpentScope spent(g_figures.caller);
  // A convolution stream's blocks all go to the worker where there is one
  // (also the ones with nothing to convolve, to keep their order); a stream
  // with nothing to compute, and the dry path, stay here: they cost a copy.
  if (stream->dsp->async != nullptr && stream->convolution.has_value() && reverb_enabled())
    return submit_to_worker(stream, command, ticket);
  if (command->output != nullptr) {
    if (stream->convolution.has_value() && command->input != nullptr) {
      // A mono 1024-sample convolution stream: the title gives one block of
      // input and one of output.
      const std::span<const float> input(command->input, kBlockSize);
      const std::span<float> output(command->output, kBlockSize);
      const std::array<float, 2> gains{command->gains[0], command->gains[1]};
      if (reverb_enabled()) {
        stream->convolution->process(input, output, gains);
      } else {
        detail::dry_passthrough(input, output, gains);
      }
    } else {
      const usize samples = static_cast<usize>(stream->frames * stream->channels);
      // The title's output buffer holds one block of the stream.
      std::memset(command->output, 0, samples * sizeof(float));
    }
  }
  Status& status = stream->status;
  const u32 next = status.submitted + 1;
  // Publish the submitted ticket before completion on the inline path too.
  *static_cast<volatile u32*>(&status.submitted) = next;
  complete(status, next, kOk);
  if (ticket != nullptr) *ticket = next;
  // An installed worker may have no jobs when all the streams run inline.
  say_figures();
  return kOk;
}

namespace detail {

Figures take_figures() noexcept {
  // Explicit collection by a test or benchmark starts a new reporting
  // interval. An old minute deadline must not consume a fresh burst.
  g_figures.said.store(thread::ticks(), std::memory_order_relaxed);
  const Spent::Taken caller = g_figures.caller.take();
  const Spent::Taken worker = g_figures.worker.take();
  const Spent::Taken waited = g_figures.waited.take();
  Figures f;
  f.calls = caller.count;
  f.caller_ms = caller.ms();
  f.caller_longest_us = caller.longest_us();
  f.worker_blocks = worker.count;
  f.worker_ms = worker.ms();
  f.worker_longest_us = worker.longest_us();
  f.wait_mean_us = waited.mean_us();
  f.wait_longest_us = waited.longest_us();
  f.caller_over = caller.over;
  f.wait_over = waited.over;
  f.worker_over = worker.over;
  f.queue_to_end_over = g_figures.queue_to_end.take();
  f.held = g_figures.held.exchange(0, std::memory_order_relaxed);
  return f;
}

bool on_worker(const Dsp* dsp) noexcept { return dsp != nullptr && dsp->async != nullptr; }

}  // namespace detail

namespace {
constexpr std::string_view kDlls[] = {"chad.dll"};
}  // namespace

HleModule module() {
  HleModule m;
  m.name = "dsp";
  m.dlls = kDlls;
  m.exports = {
      LARP_HLE_EXPORT(XDspConnectWithMaximumStreamLimit),
      LARP_HLE_EXPORT(XDspDisconnect),
      LARP_HLE_EXPORT(XDspActivate),
      LARP_HLE_EXPORT(XDspDeactivate),
      LARP_HLE_EXPORT(XDspSubmitCommand),
  };
  // Read, and said in the log, where the start registers the modules.
  (void)perfsw::audio_decode_thread.on();
  return m;
}

}  // namespace larp::hle::dsp
