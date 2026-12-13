// Native equivalents of the boundary checks in the optional Opus wrapper.
#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>

#include "../../../apps/larp/native_runtime.h"
#include "check.h"

namespace {
using namespace larp;
namespace rt = app::native;

constexpr usize frames = 960;
constexpr std::array<u8, 3> silence{0xf8, 0xff, 0xfe};
constexpr float guard = 17.0f;

TEST(native_opus_rejects_invalid_arguments_without_touching_the_output) {
  std::array<f32, frames * 2> samples;
  samples.fill(guard);
  CHECK(!rt::opus_reset(nullptr));
  rt::opus_free(nullptr);
  CHECK(rt::opus_decode(nullptr, silence.data(), silence.size(), samples.data(), frames) == -1);
  CHECK(rt::opus_new(0) == nullptr && rt::opus_new(3) == nullptr);
  void* decoder = rt::opus_new(2);
  REQUIRE(decoder != nullptr);
  constexpr usize oversized = static_cast<usize>(INT_MAX) + 1;
  CHECK(rt::opus_decode(decoder, nullptr, 1, samples.data(), frames) == -1);
  CHECK(rt::opus_decode(decoder, silence.data(), silence.size(), nullptr, frames) == -1);
  CHECK(rt::opus_decode(decoder, silence.data(), silence.size(), samples.data(), 0) == -1);
  CHECK(rt::opus_decode(decoder, silence.data(), oversized, samples.data(), frames) == -1);
  CHECK(rt::opus_decode(decoder, silence.data(), silence.size(), samples.data(), oversized) == -1);
  CHECK(std::all_of(samples.begin(), samples.end(), [](f32 v) { return v == guard; }));
  CHECK(rt::opus_decode(decoder, silence.data(), silence.size(), samples.data(), frames) == 960);
  rt::opus_free(decoder);
}

TEST(native_opus_valid_packets_and_loss_use_the_requested_channel_count) {
  for (const u32 channels : {1u, 2u}) {
    void* decoder = rt::opus_new(channels);
    REQUIRE(decoder != nullptr);
    std::array<f32, frames * 2 + 2> samples;
    for (const bool loss : {false, true}) {
      samples.fill(guard);
      const auto count = rt::opus_decode(decoder, loss ? nullptr : silence.data(), loss ? 0 : silence.size(),
                                         samples.data() + 1, frames);
      CHECK(count == 960);
      CHECK(samples.front() == guard);
      const auto end = samples.begin() + 1 + frames * channels;
      CHECK(std::none_of(samples.begin() + 1, end, [](f32 v) { return v == guard; }));
      CHECK(std::all_of(end, samples.end(), [](f32 v) { return v == guard; }));
    }
    CHECK(rt::opus_reset(decoder));
    rt::opus_free(decoder);
  }
}
}  // namespace
