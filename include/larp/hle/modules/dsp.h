// The console's audio DSP (`chad.dll`): streams that convolve blocks of
// float samples with an impulse response (reverb), or run other block
// transforms, on a coprocessor (port of larp-hle modules/dsp.rs).
//
// A title connects once with a memory block for the DSP, activates streams,
// and submits one command per block (gains, an input and an output buffer).
// Activation hands back a status block whose second word is the ticket of
// the last completed command and whose fourth is its result; the title
// checks it one block later and treats a late command as an overrun.
// A worker may complete a command after submission returns. Its submitted
// ticket is visible before the worker publishes completion.
//
// Mono 1024-sample convolution streams are computed on the CPU with a
// partitioned frequency-domain convolution (`convolution`, dsp/convolution.rs)
// over a 1024-point complex transform that stands for the 2048-point real one
// (`fft`, dsp/fft.rs). The impulse response is the title's wave asset as
// stored: 2048-float partitions of interleaved complex bins (a last partition
// starting with the word 0xFFFFACE1 is a marker, not response). Unsupported
// stream kinds, channel counts or block sizes output silence.
// `LARP_DSP_REVERB=0|off|false|no` passes the dry input through instead
// (with the command's gain ramp).
//
// Synced to the released source (06c7b857).
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/hle/modules/xgameruntime.h"
#include "larp/hle/registry.h"

namespace larp::hle::dsp {

using xgameruntime::Hresult;

inline constexpr Hresult kPointer = static_cast<Hresult>(0x80004003u);      // E_POINTER
inline constexpr Hresult kOutOfMemory = static_cast<Hresult>(0x8007000Eu);  // E_OUTOFMEMORY

inline constexpr u32 kConvolution = 1;
// Option bits that need a stereo stream, and one convolution refuses.
inline constexpr u32 kStereoOptions = 2 | 8;
inline constexpr u32 kNotForConvolution = 4;

// A connection and a stream, as the title holds them (opaque).
struct Dsp;
struct Stream;

// What activation describes.
#pragma pack(push, 1)
struct StreamDesc {
  u32 kind;
  u32 options;
  u32 frames;
  u32 channels;
  u32 ir_floats;
  const float* ir;
};
#pragma pack(pop)
static_assert(sizeof(StreamDesc) == 28);

// The status block a stream's owner polls.
struct Status {
  u32 submitted;
  u32 completed;
  u32 reserved;
  Hresult result;
};
static_assert(sizeof(Status) == 16);
static_assert(offsetof(Status, completed) == 4);
static_assert(alignof(u32) >= std::atomic_ref<u32>::required_alignment);
static_assert(std::atomic_ref<u32>::is_always_lock_free);

// One block of work.
struct Command {
  float gains[2];
  const float* input;
  float* output;
  u64 reserved;
};
static_assert(sizeof(Command) == 32);

// Frames in one block of a computed stream.
inline constexpr usize kBlockSize = 1024;

// The transforms (dsp/fft.rs): 2048-point real-to-complex and
// complex-to-real, built on a 1024-point radix-2 decimation-in-time complex
// FFT over split arrays.
namespace fft {

inline constexpr usize kFftSize = 2048;
inline constexpr usize kHalfBins = kFftSize / 2;
inline constexpr usize kCfftSize = kFftSize / 2;
inline constexpr usize kCfftHalf = kCfftSize / 2;
inline constexpr u32 kCfftLog2 = 10;
inline constexpr float kIfftScale = 2.0f / static_cast<float>(kFftSize);
inline constexpr usize kSwapPairCount = (kCfftSize - (usize{1} << (kCfftLog2 / 2))) / 2;
static_assert((usize{1} << kCfftLog2) == kCfftSize && kHalfBins == kCfftSize && kBlockSize == kCfftSize);

// `kHalfBins` complex frequency bins, also the working buffer of the
// 1024-point complex FFT.
struct alignas(32) Spectrum {
  std::array<float, kHalfBins> re{};
  std::array<float, kHalfBins> im{};
};

struct FftPlan {
  std::array<u16, kCfftHalf> bit_rev_9{};
  std::array<std::array<u16, 2>, kSwapPairCount> swap_pairs{};
  // Entries half..2*half hold W_{2*half}^k for stages 2..kCfftLog2.
  Spectrum fwd_twiddles;
  Spectrum inv_twiddles;
  // T_k = -i * W_{kFftSize}^k for k in 0..kCfftHalf.
  std::array<float, kCfftHalf> r2c_re{};
  std::array<float, kCfftHalf> r2c_im{};
};

[[nodiscard]] const FftPlan& fft_plan();

// Packs kBlockSize real samples (followed by as many implicit zeros) into
// z[j] = x[2j] + i*x[2j+1] in bit-reversed order, with stage 0's butterflies
// already applied.
void pack_zero_padded_input(std::span<const float, kBlockSize> input, Spectrum& dst, const FftPlan& plan);
void bit_reverse_swap(Spectrum& buf, const FftPlan& plan);
// In place, unnormalized, on a bit-reversed buffer. `skip_stage0`: the caller
// folded stage 0 into the packing.
void fft1024(Spectrum& buf, const FftPlan& plan, bool inverse, bool skip_stage0);
// The 1024-point complex DFT of z into bins 0..kHalfBins of the 2048-point
// real DFT (Nyquist left out, as the title's partitions).
void r2c_unpack(const Spectrum& src, Spectrum& dst, const FftPlan& plan);
// Conjugate-symmetric bins 0..kHalfBins in place into 2*Z[k], for the
// inverse to give 2*x[2n] in re and 2*x[2n+1] in im.
void c2r_pack(Spectrum& buf, const FftPlan& plan);

}  // namespace fft

// Partitioned overlap-save frequency-domain convolution of mono 1024-sample
// streams (dsp/convolution.rs).
namespace convolution {

class ConvolutionState {
 public:
  // Reads (copies) the title's impulse response; none unless the stream is a
  // mono 1024-frame convolution with at least one whole partition of
  // response.
  [[nodiscard]] static std::optional<ConvolutionState> from_desc(const StreamDesc& desc);

  // One block: `output` gets the convolution's newest 1024 samples, scaled
  // by the gain ramping from gains[0] to gains[1]. Both spans hold at least
  // kBlockSize samples.
  void process(std::span<const float> input, std::span<float> output, std::array<float, 2> gains);

  [[nodiscard]] usize num_partitions() const noexcept { return num_partitions_; }

 private:
  ConvolutionState() = default;

  std::vector<fft::Spectrum> ir_partitions_;
  usize num_partitions_ = 0;
  // The last `num_partitions_` input spectra, the newest at `ring_head_`.
  std::vector<fft::Spectrum> ring_;
  usize ring_head_ = 0;
  std::unique_ptr<fft::Spectrum> fft_buf_;
};

}  // namespace convolution

namespace detail {
// C++ readers acquire the ticket before inspecting the result or the output samples.
// The owner exposes a const view of a writable stream status block.
[[nodiscard]] inline u32 load_completed(const Status& status) noexcept {
  return std::atomic_ref<u32>(const_cast<u32&>(status.completed)).load(std::memory_order_acquire);
}

// Whether a stream description is one the DSP accepts.
[[nodiscard]] bool valid(const StreamDesc& desc) noexcept;
// Whether a value of LARP_DSP_REVERB (none: unset) leaves the CPU
// convolution on: everything but 0, off, false and no (trimmed, any case).
[[nodiscard]] bool reverb_enabled_value(std::optional<std::string_view> value) noexcept;
// The dry input in place of the convolution, with the command's gain ramp.
void dry_passthrough(std::span<const float> input, std::span<float> output, std::array<float, 2> gains);

// What XDspSubmitCommand cost its callers and what the workers did (with
// LARP_AUDIO_DECODE_THREAD=1, larp/hle/perf_switch.h: a connection's
// convolutions run on a thread of its own, and `Status::completed` moves
// when a block is done), since this was last asked. Process-wide; the log
// has the same once a minute.
struct Figures {
  u64 calls = 0;
  double caller_ms = 0;
  double caller_longest_us = 0;
  u64 worker_blocks = 0;
  double worker_ms = 0;
  double worker_longest_us = 0;
  double wait_mean_us = 0;
  double wait_longest_us = 0;
  // Submits that waited for the worker (a stream at its bound of blocks).
  u64 held = 0;
  // Durations over 256 frames at 48 kHz. These counts overlap. Queue to end
  // includes the worker's signal or wake and any skipped jobs during shutdown.
  u64 caller_over = 0;
  u64 wait_over = 0;
  u64 worker_over = 0;
  u64 queue_to_end_over = 0;
};
[[nodiscard]] Figures take_figures() noexcept;
// Whether the connection's convolutions run on a worker (tests).
[[nodiscard]] bool on_worker(const Dsp* dsp) noexcept;
}  // namespace detail

Hresult XDspConnectWithMaximumStreamLimit(void* base, u32 base_length, u32 ir_seconds, u32 max_streams,
                                          u32 max_channels, Dsp** out);
Hresult XDspDisconnect(Dsp* dsp);
Hresult XDspActivate(Dsp* dsp, const StreamDesc* desc, const Status** status, Stream** stream);
Hresult XDspDeactivate(Stream* stream);
// Processes one block and publishes completion: a mono 1024-sample
// convolution runs on the CPU; unsupported modes write silence.
Hresult XDspSubmitCommand(Stream* stream, const Command* command, u32* ticket);

[[nodiscard]] HleModule module();

}  // namespace larp::hle::dsp
