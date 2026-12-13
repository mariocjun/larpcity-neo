#include "native_runtime.h"

#include <malloc.h>

#include <atomic>
#include <climits>

#include <windows.h>

#include "mimalloc.h"
#include "opus.h"

namespace larp::app::native {

namespace {

constexpr u8 kUnknown = 0;
constexpr u8 kMimalloc = 1;
constexpr u8 kSystem = 2;
std::atomic<u8> g_which{kUnknown};

u8 which() noexcept {
  u8 w = g_which.load(std::memory_order_relaxed);
  if (w != kUnknown) return w;
  wchar_t value[16] = {};
  const DWORD n = GetEnvironmentVariableW(L"LARP_SYSTEM_HEAP", value, 16);
  if (n == 0) {
    w = kMimalloc;
  } else if (n >= 16 || detail::system_asked(value, n)) {
    w = kSystem;
  } else {
    w = kMimalloc;
  }
  g_which.store(w, std::memory_order_relaxed);
  return w;
}

}  // namespace

namespace detail {

bool system_asked(const wchar_t* value, std::size_t len) noexcept {
  std::size_t from = 0;
  while (from < len && (value[from] == L' ' || value[from] == L'\t')) ++from;
  std::size_t to = len;
  while (to > from && (value[to - 1] == L' ' || value[to - 1] == L'\t')) --to;
  return to > from && !(to - from == 1 && value[from] == L'0');
}

}  // namespace detail

u8 heap() noexcept { return which(); }

void* alloc(std::size_t size, std::size_t align) noexcept {
  if (which() == kMimalloc) return mi_malloc_aligned(size, align);
  return _aligned_malloc(size, align);
}

void free(void* block, std::size_t, std::size_t) noexcept {
  if (block == nullptr) return;
  if (which() == kMimalloc) {
    mi_free(block);
  } else {
    _aligned_free(block);
  }
}

void* opus_new(u32 channels) noexcept {
  if (channels != 1 && channels != 2) return nullptr;
  int error = OPUS_OK;
  OpusDecoder* const d = opus_decoder_create(48000, static_cast<int>(channels), &error);
  if (error != OPUS_OK) {
    if (d != nullptr) opus_decoder_destroy(d);
    return nullptr;
  }
  return d;
}

void opus_free(void* decoder) noexcept {
  if (decoder != nullptr) opus_decoder_destroy(static_cast<OpusDecoder*>(decoder));
}

bool opus_reset(void* decoder) noexcept {
  return decoder != nullptr && opus_decoder_ctl(static_cast<OpusDecoder*>(decoder), OPUS_RESET_STATE) == OPUS_OK;
}

i32 opus_decode(void* decoder, const u8* packet, std::size_t len, f32* pcm, std::size_t max_frames) noexcept {
  // A null packet only means packet loss when its length is zero.
  if (decoder == nullptr || pcm == nullptr || max_frames == 0 || (len != 0 && packet == nullptr)) return -1;
  if (len > static_cast<std::size_t>(INT_MAX) || max_frames > static_cast<std::size_t>(INT_MAX)) return -1;
  // An empty packet is libopus's packet loss (data null); opus-pure's decode of one is the same concealment.
  const int frames = opus_decode_float(static_cast<OpusDecoder*>(decoder), len == 0 ? nullptr : packet,
                                       static_cast<opus_int32>(len), pcm, static_cast<int>(max_frames), 0);
  return frames < 0 ? -1 : frames;
}

}  // namespace larp::app::native
