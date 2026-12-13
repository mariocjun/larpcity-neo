// What a `larp` built with the C++ GPU layer alone (LARP_CPP_GPU without LARP_RUST_GPU: no Rust library) takes in
// place of the Rust library's runtime functions (larp/ffi/gpu_rust_runtime.h):
// - the XMem default heap: mimalloc 3.3.2 (third_party/mimalloc), the release's allocator, as heap.rs gives it
//   (LARP_SYSTEM_HEAP set to anything but empty or 0: the system heap; read once);
// - the Opus decoder of xapu.dll: libopus 1.5.2 (third_party/opus), as opus.rs's four functions (48 kHz, 1 or 2
//   channels, float output; -1 for a packet that does not decode).
#pragma once

#include <cstddef>

#include "larp/core/base.h"

namespace larp::app::native {

// 1 mimalloc, 2 the system heap (heap.rs's MIMALLOC / SYSTEM).
[[nodiscard]] u8 heap() noexcept;
// `size` > 0, `align` a power of two; not zeroed; null on failure. Freed with the size and alignment it was asked
// with (null allowed).
[[nodiscard]] void* alloc(std::size_t size, std::size_t align) noexcept;
void free(void* block, std::size_t size, std::size_t align) noexcept;

[[nodiscard]] void* opus_new(u32 channels) noexcept;
void opus_free(void* decoder) noexcept;
[[nodiscard]] bool opus_reset(void* decoder) noexcept;
// Pass an empty packet for concealment. Otherwise packet names len bytes.
// pcm must have space for max_frames interleaved frames. Invalid inputs return -1.
[[nodiscard]] i32 opus_decode(void* decoder, const u8* packet, std::size_t len, f32* pcm,
                              std::size_t max_frames) noexcept;

namespace detail {
// heap.rs system_asked: the value, spaces and tabs trimmed, is neither empty nor "0".
[[nodiscard]] bool system_asked(const wchar_t* value, std::size_t len) noexcept;
}  // namespace detail

}  // namespace larp::app::native
