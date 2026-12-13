// See larp/hle/modules/audio.h.
//
// Process-wide state here is allocated once and never destroyed: the decoder
// thread and the title's threads may still use it while the process ends.
//
// Log records carry at most six arguments of at most 96 characters, so where
// the Rust logs more fields, related ones share a text argument (`k=v ...`).
#include "larp/hle/modules/audio.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <expected>
#include <format>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <span>
#include <string>
#include <vector>

#include <windows.h>

#include "larp/core/log.h"
#include "larp/core/platform.h"
#include "larp/formats/xma.h"
#include "larp/hle/gpu_hooks.h"
#include "larp/hle/modules/xasync.h"
#include "larp/hle/sound_class.h"

namespace larp::hle::audio {

using xasync::kInvalidArg;
using xgameruntime::kOk;

namespace {

using Clock = std::chrono::steady_clock;

u64 elapsed_us(Clock::time_point since) {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - since).count());
}

u64 elapsed_ms(Clock::time_point since) {
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - since).count());
}

// `Some(n)` or `None`, as the Rust shows it.
std::string shown(const std::optional<u64>& v) { return v ? std::format("Some({})", *v) : std::string("None"); }

// As str::trim for the ASCII a switch holds.
std::string_view trimmed(std::string_view v) noexcept {
  const auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
  while (!v.empty() && space(v.front())) v.remove_prefix(1);
  while (!v.empty() && space(v.back())) v.remove_suffix(1);
  return v;
}

bool equals_ignore_ascii_case(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (usize i = 0; i < a.size(); ++i) {
    const char x = a[i] >= 'A' && a[i] <= 'Z' ? static_cast<char>(a[i] - 'A' + 'a') : a[i];
    if (x != b[i]) return false;
  }
  return true;
}

// An opt-in `LARP_*` switch: set (`1`, `on`, `true`) means on; unset, `0`,
// `off` or `false` means off.
bool env_switch_on(const char* name) {
  const char* const value = std::getenv(name);
  return detail::env_switch_on_value(value != nullptr ? std::optional<std::string_view>(value) : std::nullopt);
}

// The APU heap.

// The host memory of one heap block. Shared, so a decoder pass or a
// submit still using bytes of a block keeps them allocated when the title
// frees the block on another thread (upstream #5534): freed with the last
// holder.
struct Backing {
  u8* ptr = nullptr;
  // What was allocated on the host (the Rust's layout).
  usize alloc_size;
  usize alloc_align;
  // Held in the process's working set (`LARP_AUDIO_LOCK`).
  bool locked = false;

  Backing(usize size, usize align) noexcept : alloc_size(size), alloc_align(align) {}
  Backing(const Backing&) = delete;
  Backing& operator=(const Backing&) = delete;
  ~Backing();
};

struct Block {
  usize size;
  u32 apu;
  std::shared_ptr<Backing> backing;
  // From the non-cached heap (`APU_ALLOC_NONCACHED`).
  bool non_cached;
};

// Bytes of a live heap block, kept allocated while this lives.
struct HeapSlice {
  std::shared_ptr<Backing> hold;
  std::span<u8> bytes;
};

struct Heap {
  std::mutex lock;
  // By host address.
  std::map<usize, Block> blocks;
  // Host address by device address.
  std::map<u32, usize> by_apu;
  detail::ApuRanges ranges;
  // The cached and non-cached sizes `ApuCreateHeap` was given (0 for a heap
  // made by the first allocation).
  u32 sizes[2] = {0, 0};
};

Heap& heap() {
  static Heap* const h = new Heap;
  return *h;
}

struct Allocation {
  u8* ptr;
  u32 apu;
};

// Why the APU heap could not give a block.
struct HeapRefusal {
  // No free device-address range fits the request (else: the host allocator
  // returned null for the block).
  bool no_device_range;
  usize size;
  usize align;
  usize len_bytes;

  // Reports the refusal. Called with no lock held.
  void report() const {
    if (no_device_range) {
      LARP_LOG(Warn, "audio", "no free APU device-address range fits the request", log_arg("size", size),
               log_arg("align", align));
    } else {
      LARP_LOG(Warn, "audio", "host allocator refused APU heap allocation", log_arg("len_bytes", len_bytes));
    }
  }
};

// Whether APU heap blocks stay in the process's working set
// (`LARP_AUDIO_LOCK=1`: yes). The title's XMA input and rings live on this
// heap; when a long session has paged most of our committed memory out, a
// burst of new voices waits on those pages and the mixer misses its
// deadline, which is heard as crackle. Locking the heap keeps those pages
// resident. Off until asked; at most 1 GiB is locked.
bool audio_lock() {
  static const bool on = env_switch_on("LARP_AUDIO_LOCK");
  return on;
}

// Locked APU heap bytes so far (`LARP_AUDIO_LOCK`).
std::atomic<usize> g_audio_locked{0};
constexpr usize kAudioLockCap = usize{1} << 30;

usize saturating_add(usize a, usize b) noexcept { return a > ~usize{0} - b ? ~usize{0} : a + b; }
usize saturating_mul2(usize a) noexcept { return a > ~usize{0} / 2 ? ~usize{0} : a * 2; }

// Holds a newly allocated APU heap block in the working set; false if the
// switch is off, the cap is full, or Windows refused.
bool lock_audio_pages(u8* ptr, usize size) {
  if (!audio_lock() || size == 0) return false;
  const usize held = g_audio_locked.load(std::memory_order_relaxed);
  if (saturating_add(held, size) > kAudioLockCap) {
    LARP_LOG(Warn, "audio", "audio heap block not locked: 1 GiB cap", log_arg("size", size), log_arg("held", held));
    return false;
  }
  // Grow the working-set quota so VirtualLock can keep these pages.
  const HANDLE process = ::GetCurrentProcess();
  SIZE_T min = 0;
  SIZE_T max = 0;
  if (::GetProcessWorkingSetSize(process, &min, &max) != 0) {
    const usize need = std::max<usize>(saturating_mul2(size), usize{64} << 20);
    const usize new_min = saturating_add(min, need);
    const usize new_max = saturating_add(std::max<usize>(max, new_min), need);
    // This process; the sizes are the current quota plus the block.
    ::SetProcessWorkingSetSize(process, new_min, new_max);
  }
  // A heap block we just allocated, of `size` bytes.
  const bool ok = ::VirtualLock(ptr, size) != 0;
  if (ok) {
    g_audio_locked.fetch_add(size, std::memory_order_relaxed);
    if (size >= (usize{1} << 20)) {
      LARP_LOG(Info, "audio", "audio heap kept in the working set (LARP_AUDIO_LOCK)", log_arg("mb", size >> 20));
    }
  } else {
    LARP_LOG(Warn, "audio", "VirtualLock of an audio heap block was refused", log_arg("size", size));
  }
  return ok;
}

void unlock_audio_pages(u8* ptr, usize size) {
  // A block `lock_audio_pages` held with VirtualLock.
  ::VirtualUnlock(ptr, size);
  g_audio_locked.fetch_sub(size, std::memory_order_relaxed);
}

// Zeroed host memory and its device address.
std::expected<Allocation, HeapRefusal> heap_alloc(usize size, usize align, bool non_cached) {
  const usize alloc_size = std::max<usize>(size, 1);
  const usize alloc_align = std::max<usize>(align, 16);
  const HeapRefusal no_range{true, size, align, 0};
  u8* ptr = nullptr;
  u32 apu = 0;
  {
    Heap& h = heap();
    const std::lock_guard guard(h.lock);
    // The Rust's layout: a power-of-two alignment, a size that rounds up
    // without overflow.
    if (!is_pow2(alloc_align) || alloc_size > static_cast<usize>(PTRDIFF_MAX) - (alloc_align - 1)) {
      return std::unexpected(no_range);
    }
    if (alloc_size > UINT32_MAX) return std::unexpected(no_range);
    // Allocate the shared owner before reserving a device address or pinning
    // any pages. Failure here must leave the heap as it was.
    std::shared_ptr<Backing> backing;
    try {
      backing = std::make_shared<Backing>(alloc_size, alloc_align);
    } catch (const std::bad_alloc&) {
      return std::unexpected(HeapRefusal{false, size, align, alloc_size});
    }
    const auto taken = h.ranges.take(static_cast<u32>(alloc_size), static_cast<u32>(align));
    if (!taken) return std::unexpected(no_range);
    apu = *taken;
    ptr = static_cast<u8*>(::operator new(alloc_size, std::align_val_t{alloc_align}, std::nothrow));
    if (ptr == nullptr) {
      h.ranges.give_back(apu, apu + static_cast<u32>(alloc_size));
      return std::unexpected(HeapRefusal{false, size, align, alloc_size});
    }
    backing->ptr = ptr;
    std::memset(ptr, 0, alloc_size);
    backing->locked = lock_audio_pages(ptr, alloc_size);
    h.blocks.insert_or_assign(reinterpret_cast<usize>(ptr), Block{size, apu, std::move(backing), non_cached});
    h.by_apu.insert_or_assign(apu, reinterpret_cast<usize>(ptr));
  }
  // The big ones are named in the log: they are the title's audio memory
  // given out of our allocator, which the memory line counts as ours.
  if (size >= (usize{32} << 20)) {
    LARP_LOG(Info, "audio", "audio memory for the title from our allocator", log_arg("mb", size >> 20),
             log_arg("at", static_cast<const void*>(ptr)));
  }
  return Allocation{ptr, apu};
}

Backing::~Backing() {
  if (ptr == nullptr) return;
  if (locked) unlock_audio_pages(ptr, alloc_size);
  // Allocated by heap_alloc with this alignment.
  ::operator delete(ptr, std::align_val_t{alloc_align});
}

void heap_free(u8* ptr) {
  std::shared_ptr<Backing> backing;
  {
    Heap& h = heap();
    const std::lock_guard guard(h.lock);
    const auto it = h.blocks.find(reinterpret_cast<usize>(ptr));
    if (it == h.blocks.end()) return;
    const Block& block = it->second;
    backing = block.backing;
    h.by_apu.erase(block.apu);
    h.ranges.give_back(block.apu, block.apu + static_cast<u32>(backing->alloc_size));
    h.blocks.erase(it);
  }
  // Outside the heap lock; the memory goes once no slice of it is in use.
  backing.reset();
}

// The device address of any byte of a heap block, 0 elsewhere.
u32 heap_map(usize ptr) {
  Heap& h = heap();
  const std::lock_guard guard(h.lock);
  auto it = h.blocks.upper_bound(ptr);
  if (it == h.blocks.begin()) return 0;
  --it;
  const usize start = it->first;
  const Block& block = it->second;
  if (ptr < start + std::max<usize>(block.size, 1)) return block.apu + static_cast<u32>(ptr - start);
  return 0;
}

// The host address of a device address, if a heap block holds it.
u8* heap_unmap(u32 apu) {
  Heap& h = heap();
  const std::lock_guard guard(h.lock);
  auto it = h.by_apu.upper_bound(apu);
  if (it == h.by_apu.begin()) return nullptr;
  --it;
  const u32 start = it->first;
  const usize host = it->second;
  const Block& block = h.blocks.at(host);
  const u64 end = std::min<u64>(u64{start} + static_cast<u32>(std::max<usize>(block.size, 1)), UINT32_MAX);
  if (apu < end) return reinterpret_cast<u8*>(host + (apu - start));
  return nullptr;
}

// `len` bytes of title memory at a device address, if one heap block holds
// them all. Inside a live heap block, which the title and the audio hardware
// share like on the console; the slice keeps the block's memory allocated.
std::optional<HeapSlice> heap_bytes(u32 apu, usize len) {
  Heap& h = heap();
  const std::lock_guard guard(h.lock);
  auto it = h.by_apu.upper_bound(apu);
  if (it == h.by_apu.begin()) return std::nullopt;
  --it;
  const usize offset = apu - it->first;
  const usize host = it->second;
  const Block& block = h.blocks.at(host);
  if (detail::heap_range_fits(block.size, offset, len)) {
    return HeapSlice{block.backing, std::span<u8>(block.backing->ptr + offset, len)};
  }
  return std::nullopt;
}

// SHAPE context arrays.

// Bytes per context: rate conversion, DMA and XMA as fmod clears them; the
// others (not seen yet) get a generous upper bound.
constexpr usize kContextBytes[6] = {32, 256, 256, 16, 64, 256};

struct Contexts {
  std::mutex lock;
  std::optional<std::array<usize, 6>> allocated;
};

Contexts& contexts_state() {
  static Contexts* const c = new Contexts;
  return *c;
}

// The XMA decoder.
//
// An XMA context (16 words in the shared context array) names up to two
// input buffers of 2 KiB packets, a ring of 256-byte output blocks the
// hardware fills with 16-bit PCM, and the read offset the title advances by
// command. Words and bit fields, as titles write them:
// 0: input 0 size in packets (0-11), loop count (12-19, 255 forever), valid
//    inputs (20-21), output size in blocks (22-26), write block (27-31,
//    hardware);
// 1: input 1 size (0-11), loop end subframe (12-13), loop start subframes
//    to skip (17-19), subframes to skip at the start (24-26), sample rate
//    (27-28: 24, 32, 44.1, 48 kHz), stereo (29), output writable (31);
// 2: read position in bits (0-25), error status (26-30), error (31);
// 3: loop start in bits (0-25); 4: loop end in bits (0-25), current input
//    (31); 5, 6: input addresses; 7: output address; 8: overlap buffer;
//    9: read block (0-4).
// Titles read back only the write block, "writable" and the read block, and
// take whatever lies between read and write.
//
// The overlap buffer (word 8) is how one voice's consecutive contexts go on
// from each other: the title copies it from one to the next. A context with
// one keeps what its decoder carries when its input runs out, instead of
// flushing it into the output; a context enabled with one written so goes
// on from it, so the seam is not decoded from a cold state.
//
// The title sizes the buffer for the hardware's own state, which need not
// hold our decoder's carry (half a frame per channel, about 1 KiB stereo):
// writing it all could run past the buffer into the title's memory, or not
// fit the buffer's heap block and be lost. So the carry itself stays with
// us, and the buffer holds only a small marker naming it
// (`kCarryMarkBytes`): whether the title passes the buffer's address on or
// copies its bytes, the marker reaches the next context.
//
// shortcut: a voice that ends on a context with an overlap buffer loses its
// last half frame (5 ms at 48 kHz), which the next context would have added
// to.
//
// Locks (the Rust's `Slot`). The mixer's read command must not wait for
// decoding: it only takes `ring`, held only for live context snapshots and
// masked word updates. Every access of ours to the shared context words
// uses it; volatile alone does not synchronize a read with the mixer's
// writes. Decoding uses a local snapshot. A decoder pass takes `voice` for
// one block before moving to the next context, so an empty voice gets a
// turn before another is filled. When both locks are needed, `voice` is
// taken before `ring`.

using detail::Context;
using detail::ContextWords;
using detail::kBlockBytes;
using detail::kCarryMarkBytes;
using detail::kSamplesPerBlock;

// The carries named by overlap-buffer markers, by key; keys only grow, so
// the first is the oldest.
struct Carries {
  std::mutex lock;
  u64 next = 1;
  std::map<u64, xma::Carry> kept;
};

Carries& carries() {
  static Carries* const c = new Carries;
  return *c;
}

// The key a marker names, if `bytes` hold one for `channels`.
std::optional<u64> carry_mark(std::span<const u8> bytes, usize channels) {
  if (std::memcmp(bytes.data(), detail::kCarryTag, 4) != 0 || usize{bytes[4]} != channels) return std::nullopt;
  u64 key = 0;
  for (usize i = 0; i < 8; ++i) key |= u64{bytes[8 + i]} << (8 * i);
  return key;
}

// Keeps what `decoder` carries for the context's overlap buffer: whether it
// was kept (there is a buffer, in the heap, with room for the marker).
bool save_carry(const ContextWords& context, const xma::Decoder& decoder) {
  const u32 address = context.get(8);
  const usize channels = decoder.channels();
  if (address == 0) return false;
  const auto out = heap_bytes(address, kCarryMarkBytes);
  if (!out) return false;
  Carries& c = carries();
  const std::lock_guard guard(c.lock);
  // A marker already there names a carry nobody went on from: replaced.
  if (const auto old = carry_mark(out->bytes, channels)) c.kept.erase(*old);
  const u64 key = c.next;
  c.next += 1;
  c.kept.insert_or_assign(key, decoder.carry());
  while (c.kept.size() > detail::kCarriesKept) c.kept.erase(c.kept.begin());
  u8* const bytes = out->bytes.data();
  std::memcpy(bytes, detail::kCarryTag, 4);
  bytes[4] = static_cast<u8>(channels);
  bytes[5] = bytes[6] = bytes[7] = 0;
  for (usize i = 0; i < 8; ++i) bytes[8 + i] = static_cast<u8>((key >> (8 * i)) & 0xff);
  return true;
}

// The carry the context's overlap buffer names, if a context of the same
// channels kept one there; the marker is cleared and the carry dropped
// from the kept ones, so a buffer is gone on from once.
std::optional<xma::Carry> take_carry(const ContextWords& context, usize channels) {
  const u32 address = context.get(8);
  if (address == 0) return std::nullopt;
  const auto bytes = heap_bytes(address, kCarryMarkBytes);
  if (!bytes) return std::nullopt;
  const auto key = carry_mark(bytes->bytes, channels);
  if (!key) return std::nullopt;
  std::memset(bytes->bytes.data(), 0, 4);
  Carries& c = carries();
  const std::lock_guard guard(c.lock);
  const auto it = c.kept.find(*key);
  if (it == c.kept.end()) return std::nullopt;
  xma::Carry carry = std::move(it->second);
  c.kept.erase(it);
  return carry;
}

// What a voice did, for the debug log when it is disabled.
struct Trace {
  Clock::time_point since;
  // Samples per channel written to the ring.
  usize produced = 0;
  u32 frames = 0;
  u32 bad_frames = 0;
  // The loudest sample written.
  i16 peak = 0;
  // Milliseconds after enabling when the input ran out.
  std::optional<u64> ended_ms;
};

struct Voice {
  std::optional<xma::Decoder> decoder;
  std::deque<i16> pcm;
  // Buffers kept across decoded frames and flushes.
  std::vector<i16> scratch;
  std::vector<u8> frame_buf;
  // Samples per channel still to drop (start or loop subframe skips).
  usize skip = 0;
  bool ended = false;
  Trace trace;
};

constexpr u8 kSlotInactive = 0;
constexpr u8 kSlotActive = 1;
constexpr u8 kSlotDrained = 2;

// Counts read commands independently of the decoder's state.
struct Taken {
  usize blocks = 0;
  u32 takes = 0;
  u32 partial_takes = 0;
};

// A context's state on our side, under its two locks (the text above).
struct Slot {
  std::mutex voice_lock;
  // Set while the context is enabled.
  std::optional<Voice> voice;
  std::mutex ring_lock;
  Taken taken;
  // kSlotInactive / kSlotActive / kSlotDrained, so that a pass skips idle
  // slots without locking `voice`.
  std::atomic<u8> state{kSlotInactive};
};

// Decoding from a private snapshot without holding `ring`. Changes to the
// cursor, error and input state are applied at once, but only their bit
// fields are merged into the live words, under the short ring lock: a whole
// stale snapshot is never written back over the mixer's updates.
struct DecoderContext {
  Context live;
  ContextWords words;
  std::mutex& ring;

  DecoderContext(Context context, std::mutex& ring_lock) : live(context), ring(ring_lock) {
    const std::lock_guard guard(ring);
    words = live.snapshot();
  }

  [[nodiscard]] u32 get(usize word) const noexcept { return words.get(word); }
  [[nodiscard]] u32 field(usize word, u32 shift, u32 bits) const noexcept { return words.field(word, shift, bits); }
  [[nodiscard]] usize channels() const noexcept { return words.channels(); }
  [[nodiscard]] u32 rate() const noexcept { return words.rate(); }

  void set_field(usize word, u32 shift, u32 bits, u32 value) {
    words.set_field(word, shift, bits, value);
    const std::lock_guard guard(ring);
    // Word 0 is shared too: the mixer reads its ring-size field while
    // decoding changes its input-valid bits or loop count.
    live.set_field(word, shift, bits, value);
  }

  // The title can refill an input as soon as its valid bit clears. The
  // last frame can keep the ring full until then, so choose the queued
  // input now, before a refill makes both inputs valid again.
  void finish_input(u32 current) {
    const u32 other = 1u - current;
    if (field(0, 20 + other, 1) != 0) set_field(4, 31, 1, other);
    set_field(2, 0, 26, 0);
    set_field(0, 20 + current, 1, 0);
  }
};

void wake_decoder();
bool step(Context context, Voice& voice, std::mutex& ring);

struct Xma {
  // Host address of the context array.
  usize array = 0;
  // One entry per context, with separate decoding and ring locks.
  std::unique_ptr<Slot[]> slots;
  usize count = 0;

  [[nodiscard]] std::optional<Context> context(u32 index) const {
    if (index < count && array != 0) return Context(reinterpret_cast<u32*>(array + usize{index} * 64));
    return std::nullopt;
  }

  void enable(u32 index) const;
  void disable(u32 index) const;
  void advance_read(u32 index, u32 blocks) const;
  void pump(std::vector<u32>& busy, const std::atomic<bool>* dirty) const;
};

// Written only when the context arrays are allocated or released.
struct XmaState {
  std::shared_mutex lock;
  Xma xma;
};

XmaState& xma_state() {
  static XmaState* const s = new XmaState;
  return *s;
}

void Xma::enable(u32 index) const {
  const auto context = this->context(index);
  if (!context) return;
  Slot& slot = slots[index];
  std::unique_lock guard(slot.voice_lock);
  ContextWords words;
  {
    const std::lock_guard ring(slot.ring_lock);
    context->set_field(2, 26, 6, 0);
    slot.taken = Taken{};
    words = context->snapshot();
  }
  {
    // The ten words, space separated, so they fit one text argument.
    char text[96];
    usize at = 0;
    for (usize w = 0; w < 10; ++w) {
      at += static_cast<usize>(std::snprintf(text + at, sizeof text - at, w == 0 ? "%08x" : " %08x", words.get(w)));
    }
    LARP_LOG(Debug, "audio", "XMA voice enabled", log_arg("index", index),
             log_arg("words", std::string_view(text, at)));
  }
  const usize channels = words.channels();
  Voice& voice = slot.voice.emplace();
  // Going on from the context before it, if that one kept its carry.
  if (const auto carry = take_carry(words, channels)) {
    voice.decoder.emplace(channels, words.rate());
    if (voice.decoder->resume(*carry)) {
      LARP_LOG(Debug, "audio", "XMA voice goes on from its overlap buffer", log_arg("index", index));
    } else {
      voice.decoder.reset();
    }
  }
  voice.scratch.reserve(xma::kFrameSamples * channels);
  voice.frame_buf.reserve(xma::kPacketBytes);
  voice.skip = static_cast<usize>(words.field(1, 24, 3)) * xma::kSubframeSamples;
  voice.trace.since = Clock::now();
  slot.state.store(kSlotActive, std::memory_order_release);
  guard.unlock();
  wake_decoder();
}

void Xma::disable(u32 index) const {
  const auto context = this->context(index);
  if (!context) return;
  Slot& slot = slots[index];
  bool had_voice = false;
  Trace t;
  Taken taken;
  ContextWords words;
  {
    const std::lock_guard guard(slot.voice_lock);
    const std::lock_guard ring(slot.ring_lock);
    slot.state.store(kSlotInactive, std::memory_order_release);
    if (slot.voice) {
      had_voice = true;
      t = slot.voice->trace;
      slot.voice.reset();
    }
    taken = slot.taken;
    words = context->snapshot();
  }
  if (!had_voice) return;
  const std::string taking = std::format("taken={} takes={} partial_takes={}",
                                         taken.blocks * kSamplesPerBlock / words.channels(), taken.takes,
                                         taken.partial_takes);
  const std::string decoding = std::format("frames={} bad_frames={} peak={} input_ended_ms={}", t.frames,
                                           t.bad_frames, t.peak, shown(t.ended_ms));
  const std::string input = std::format("read_bit={} input_bits={}", words.field(2, 0, 26),
                                        words.field(0, 0, 12) * static_cast<u32>(xma::kPacketBytes) * 8);
  LARP_LOG(Debug, "audio", "XMA voice disabled", log_arg("index", index), log_arg("ms", elapsed_ms(t.since)),
           log_arg("produced", t.produced), log_arg("taking", taking), log_arg("decoding", decoding),
           log_arg("input", input));
}

// Moves the title's read block on, which frees output space.
void Xma::advance_read(u32 index, u32 blocks) const {
  const auto context = this->context(index);
  if (!context) return;
  Slot& slot = slots[index];
  {
    // Only short context snapshots and updates share this lock. The decoder
    // never holds it over decoding or copying output samples.
    const std::lock_guard guard(slot.ring_lock);
    const u32 size = std::max<u32>(context->field(0, 22, 5), 1);
    // The count is the title's: reduced first, so the sum stays small.
    const u32 read = (context->field(9, 0, 5) + blocks % size) % size;
    context->set_field(9, 0, 5, read);
    if (blocks > 0) context->set_field(1, 31, 1, 1);
    slot.taken.blocks += blocks;
    slot.taken.takes += 1;
    slot.taken.partial_takes += blocks < size ? 1u : 0u;
  }
  wake_decoder();
}

// Fills enabled contexts one block per round, releasing the voice's lock
// between blocks. `busy` is the caller's list, kept between passes for its
// memory.
void Xma::pump(std::vector<u32>& busy, const std::atomic<bool>* dirty) const {
  if (array == 0) return;
  const auto start = Clock::now();
  busy.clear();
  for (u32 i = 0; i < count; ++i) {
    if (slots[i].state.load(std::memory_order_acquire) != kSlotInactive) busy.push_back(i);
  }
  u32 active = 0;
  detail::pump_xma_rounds(busy, dirty, [&](u32 index, bool first) {
    const auto context = this->context(index);
    if (!context) return false;
    Slot& slot = slots[index];
    const u8 state = slot.state.load(std::memory_order_acquire);
    if (state == kSlotInactive) return false;
    if (state == kSlotDrained) {
      // Nothing to do until the title gives it a valid input again.
      const std::lock_guard ring(slot.ring_lock);
      if (context->field(0, 20, 2) == 0) return false;
    }
    const std::lock_guard guard(slot.voice_lock);
    if (!slot.voice) return false;
    Voice& voice = *slot.voice;
    active += first ? 1u : 0u;
    const bool more = step(*context, voice, slot.ring_lock);
    slot.state.store(voice.ended && voice.pcm.empty() ? kSlotDrained : kSlotActive, std::memory_order_release);
    return more;
  });
  const u64 took_ms = elapsed_us(start) / 1000;
  if (took_ms >= 4) {
    LARP_LOG(Debug, "audio", "slow XMA decoding pass", log_arg("active", active), log_arg("ms", took_ms));
  }
}

i16 saturating_abs(i16 v) { return v == INT16_MIN ? INT16_MAX : static_cast<i16>(v < 0 ? -v : v); }

// A frame can start in the last packet of one input and finish in the
// first packet of the other. Only retry a failed read when both inputs
// are valid and the second header accounts for the missing bits exactly.
std::optional<xma::FrameMeta> read_split_frame(const ContextWords& words, u32 current, std::span<const u8> data,
                                               usize at, std::vector<u8>& out) {
  constexpr usize kPacketBits = xma::kPacketBytes * 8;
  const u32 other = 1u - current;
  const u32 packets = words.field(other, 0, 12);
  if (words.field(0, 20 + other, 1) == 0 || packets == 0) return std::nullopt;
  if (at / kPacketBits + 1 != data.size() / xma::kPacketBytes) return std::nullopt;
  const auto last = data.last(xma::kPacketBytes);
  const auto header = xma::packet(last, 0);
  const usize start = at % kPacketBits;
  if (!header || header->skip != 0 || header->frames == 0 || start < 32u + header->first_frame_bit)
    return std::nullopt;

  const auto next = heap_bytes(words.get(5 + other) & ~0x7ffu, usize{packets} * xma::kPacketBytes);
  if (!next) return std::nullopt;
  const auto head = xma::packet(next->bytes, 0);
  if (!head || head->frames == 0 || head->first_frame_bit == 0 || 32u + head->first_frame_bit >= kPacketBits)
    return std::nullopt;

  // Both heap slices remain live. Bound the copy to two packets regardless
  // of the input sizes, and use the usual reader even for a split length.
  std::array<u8, 2 * xma::kPacketBytes> joined;
  std::memcpy(joined.data(), last.data(), xma::kPacketBytes);
  std::memcpy(joined.data() + xma::kPacketBytes, next->bytes.data(), xma::kPacketBytes);
  const auto frame = xma::read_frame_into(joined, start, out);
  if (!frame || frame->bits != kPacketBits - start + head->first_frame_bit ||
      frame->next != kPacketBits + 32 + head->first_frame_bit)
    return std::nullopt;
  // Keep loop positions relative to the current input. Its successor will
  // begin at its own first_frame_bit, after the bits just decoded here.
  return xma::FrameMeta{frame->bits, at, std::nullopt};
}

// Decodes the next frame of the current input into `voice.pcm`; false when
// there is nothing left to decode.
bool decode(DecoderContext& context, Voice& voice) {
  const u32 valid = context.field(0, 20, 2);
  if (voice.ended) {
    // The title can refill either input while the context stays enabled.
    // The previous tail was flushed once; the ring stays idle until a valid
    // buffer is published. The decoder resets its overlap when flushed.
    if (valid == 0) return false;
    voice.ended = false;
    if (context.field(2, 26, 5) == detail::kInputInvalid) context.set_field(2, 26, 6, 0);
  }
  const usize channels = context.channels();
  u32 current = context.field(4, 31, 1);
  if ((valid & (1u << current)) == 0) {
    if ((valid & (1u << (1 - current))) == 0) {
      // Out of input: what the decoder carries goes to the overlap buffer
      // for the context after this one (the decoder keeps it too, should
      // the title refill this one); without a buffer, the overlap tail,
      // then nothing.
      if (voice.decoder && !save_carry(context.words, *voice.decoder)) {
        voice.scratch.clear();
        voice.decoder->flush(voice.scratch);
        voice.pcm.insert(voice.pcm.end(), voice.scratch.begin(), voice.scratch.end());
      }
      voice.ended = true;
      voice.trace.ended_ms = elapsed_ms(voice.trace.since);
      context.set_field(2, 26, 5, detail::kInputInvalid);
      context.set_field(2, 31, 1, 1);
      return !voice.pcm.empty();
    }
    current = 1 - current;
    context.set_field(4, 31, 1, current);
    context.set_field(2, 0, 26, 0);
  }
  const u32 address = current == 0 ? context.get(5) : context.get(6);
  const u32 packets = current == 0 ? context.field(0, 0, 12) : context.field(1, 0, 12);
  const auto data = heap_bytes(address & ~0x7ffu, static_cast<usize>(packets) * xma::kPacketBytes);
  if (!data) {
    context.finish_input(current);
    return true;
  }
  usize at = context.field(2, 0, 26);
  if (at < 32) {
    const auto head = xma::packet(data->bytes, 0);
    at = 32 + (head ? static_cast<usize>(head->first_frame_bit) : 0);
  }
  auto frame = xma::read_frame_into(data->bytes, at, voice.frame_buf);
  if (!frame) frame = read_split_frame(context.words, current, data->bytes, at, voice.frame_buf);
  if (!frame) {
    // This input is used up.
    context.finish_input(current);
    return true;
  }
  if (!voice.decoder) voice.decoder.emplace(channels, context.rate());
  voice.scratch.clear();
  voice.trace.frames += 1;
  if (const auto r = voice.decoder->decode(voice.frame_buf, frame->bits, voice.scratch); !r) {
    voice.trace.bad_frames += 1;
    if (voice.trace.bad_frames <= 2) {
      std::string head = "[";
      for (usize i = 0; i < std::min<usize>(voice.frame_buf.size(), 8); ++i) {
        if (i != 0) head += ", ";
        head += std::to_string(static_cast<u32>(voice.frame_buf[i]));
      }
      head += "]";
      LARP_LOG(Debug, "audio", "XMA frame did not decode", log_arg("at", at), log_arg("bits", frame->bits),
               log_arg("head", head), log_arg("e", errc_text(r.error().code)));
    }
  }
  usize next = frame->next.value_or(0);
  const u32 loops = context.field(0, 12, 8);
  const usize loop_end = context.field(4, 0, 26);
  const bool ends_loop =
      loop_end != 0 &&
      (frame->start == loop_end || (frame->start < loop_end && (!frame->next || loop_end < *frame->next)));
  const bool looping = loops > 0 && ends_loop;
  if (looping) {
    const usize keep = (static_cast<usize>(context.field(1, 12, 2)) + 1) * xma::kSubframeSamples * channels;
    if (voice.scratch.size() > keep) voice.scratch.resize(keep);
    next = context.field(3, 0, 26);
    if (loops != 255) context.set_field(0, 12, 8, loops - 1);
  }
  // What is still to skip is this frame's (the stream's first, or a loop's
  // first when it is its last too).
  const usize skip = std::min(voice.skip * channels, voice.scratch.size());
  voice.skip -= skip / channels;
  voice.pcm.insert(voice.pcm.end(), voice.scratch.begin() + static_cast<std::ptrdiff_t>(skip), voice.scratch.end());
  if (looping) {
    // The loop's own skip is of its first frame, decoded next: not of this
    // one, its last.
    voice.skip = static_cast<usize>(context.field(1, 17, 3)) * xma::kSubframeSamples;
  }
  if (next == 0) {
    context.finish_input(current);
  } else {
    context.set_field(2, 0, 26, static_cast<u32>(next));
  }
  return true;
}

// Rechecks the live read position. A mixer read during decoding may have
// freed room, so using the snapshot here could lose that update.
void publish(Context context, u32 size, u32 write, std::mutex& ring) {
  const std::lock_guard guard(ring);
  context.set_field(0, 27, 5, write);
  // A read block past the ring's end wraps: it must not leave a looping
  // stream filling forever.
  if (write == context.field(9, 0, 5) % size) context.set_field(1, 31, 1, 0);
}

// Decodes and publishes at most one output block. The mixer can advance its
// read position throughout decoding; the shared words are read from a
// snapshot.
bool step(Context context, Voice& voice, std::mutex& ring) {
  DecoderContext decoding(context, ring);
  const u32 size = decoding.field(0, 22, 5);
  if (size == 0 || decoding.field(1, 31, 1) == 0) return false;
  // Whole blocks are published; the bounded count of steps guards against
  // skipped frames, input boundaries and malformed looping streams.
  for (int i = 0; i < 8; ++i) {
    if (voice.pcm.size() >= kSamplesPerBlock || !decode(decoding, voice)) break;
  }
  if (voice.pcm.empty() || (voice.pcm.size() < kSamplesPerBlock && !voice.ended)) return false;
  // A write block past the ring's end wraps. Only the decoder moves this
  // write position; the samples are in place before the ring lock is taken.
  const u32 write = decoding.field(0, 27, 5) % size;
  // An address past 4 GiB names no heap block (it used to wrap to a low one).
  const auto address = detail::step_output_address(decoding.get(7), write);
  if (!address) return false;
  const auto out = heap_bytes(*address, kBlockBytes);
  if (!out) return false;
  const usize take = std::min(voice.pcm.size(), kSamplesPerBlock);
  i16 peak = voice.trace.peak;
  for (usize i = 0; i < take; ++i) {
    const i16 sample = voice.pcm[i];
    peak = std::max(peak, saturating_abs(sample));
    const u16 bits = static_cast<u16>(sample);
    out->bytes[2 * i] = static_cast<u8>(bits & 0xff);
    out->bytes[2 * i + 1] = static_cast<u8>(bits >> 8);
  }
  if (take < kSamplesPerBlock) std::memset(out->bytes.data() + 2 * take, 0, 2 * (kSamplesPerBlock - take));
  voice.trace.peak = peak;
  voice.pcm.erase(voice.pcm.begin(), voice.pcm.begin() + static_cast<std::ptrdiff_t>(take));
  voice.trace.produced += kSamplesPerBlock / decoding.channels();
  publish(context, size, (write + 1) % size, ring);
  return true;
}

// The decoder thread's wake token (Rust's park/unpark), and what the two
// sides tell each other: commands came since the pass began (`dirty`), the
// thread is about to wait or waiting (`parked`).
std::atomic<u32> g_wake{0};
std::atomic<bool> g_parked{false};
std::atomic<bool> g_dirty{false};
// `LARP_XMA_PRIORITY`, read when the thread is started.
int g_decoder_priority = 1;

DWORD WINAPI decoder_main(void*) {
  thread::set_name("larp XMA decoder");
  // This thread's own priority.
  if (g_decoder_priority != 0) ::SetThreadPriority(::GetCurrentThread(), g_decoder_priority);
  // After its priority, so the class keeps it (LARP_SOUND_THREADS).
  sound_class::join("the XMA decoder");
  std::vector<u32> busy;
  for (;;) {
    g_dirty.store(false, std::memory_order_seq_cst);
    {
      XmaState& state = xma_state();
      const std::shared_lock guard(state.lock);
      state.xma.pump(busy, &g_dirty);
    }
    if (g_dirty.load(std::memory_order_acquire)) continue;
    g_parked.store(true, std::memory_order_seq_cst);
    if (!g_dirty.load(std::memory_order_seq_cst)) {
      // A 256-byte output block lasts 2.7 ms at 48 kHz mono.
      if (g_wake.exchange(0) == 0) {
        thread::wait_on(g_wake, 0, 2);
        g_wake.store(0);
      }
    }
    g_parked.store(false, std::memory_order_release);
  }
}

// Starts the decoding thread on the first enabled voice, and has it fill
// rings now: a voice just enabled or read from. The thread runs at
// `LARP_XMA_PRIORITY=<-2..2>` (not given: above normal). The GPU layer's
// helper and submission threads run above normal too, and on a CPU of 8
// cores their ten-odd threads starved the decoder: a voice's output ring
// ran dry under a submission's load and the audio lagged and stuttered. At
// the helpers' level it takes its turn again; a user of many cores who
// rather keeps the decoder out of the way of everything sets 0. If the
// thread does not start, the log says so and there is nothing to wake.
void wake_decoder() {
  static const bool started = [] {
    int priority = 1;
    if (const char* const value = std::getenv("LARP_XMA_PRIORITY")) {
      // As `str::parse::<i32>` of the trimmed value: an optional sign, then
      // digits only.
      std::string_view text = trimmed(value);
      if (text.starts_with('+')) text.remove_prefix(1);
      int parsed = 0;
      const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), parsed);
      if (ec == std::errc() && end == text.data() + text.size() && !text.empty() && text != "-") {
        priority = std::clamp(parsed, -2, 2);
      }
    }
    LARP_LOG(Info, "audio", "XMA decoder: thread (LARP_XMA_PRIORITY)", log_arg("priority", priority));
    g_decoder_priority = priority;
    const HANDLE h = ::CreateThread(nullptr, 0, &decoder_main, nullptr, 0, nullptr);
    if (h != nullptr) ::CloseHandle(h);
    return detail::decoder_thread(h != nullptr);
  }();
  if (!started) return;
  g_dirty.store(true, std::memory_order_seq_cst);
  if (g_parked.load(std::memory_order_seq_cst) && g_parked.exchange(false, std::memory_order_acq_rel)) {
    g_wake.store(1);
    thread::wake_one(g_wake);
  }
}

// A command's data: u32 fields, wherever the title put them.
struct Words {
  const void* data;

  std::optional<u32> operator()(usize at) const {
    if (data == nullptr) return std::nullopt;
    u32 v = 0;
    std::memcpy(&v, static_cast<const u8*>(data) + at * 4, sizeof v);
    return v;
  }
};

// Runs an XMA command; false for one this does not know.
bool xma_command(u32 command, const Words& word) {
  XmaState& state = xma_state();
  const std::shared_lock guard(state.lock);
  const Xma& x = state.xma;
  switch (command) {
    case detail::kEnableXma:
      x.enable(word(0).value_or(UINT32_MAX));
      break;
    case detail::kDisableXma:
      x.disable(word(0).value_or(UINT32_MAX));
      break;
    case detail::kEnableXmas:
    case detail::kDisableXmas:
      for (u32 i = 0; i < x.count; ++i) {
        if ((word(i / 32).value_or(0) & (1u << (i % 32))) != 0) {
          if (command == detail::kEnableXmas) {
            x.enable(i);
          } else {
            x.disable(i);
          }
        }
      }
      break;
    case detail::kAdvanceXmaRead:
      // The thread that advances a read is the title's mixer (LARP_SOUND_THREADS; once a thread).
      sound_class::join("the title's mixer thread");
      x.advance_read(word(0).value_or(UINT32_MAX), word(1).value_or(0));
      break;
    default:
      return false;
  }
  return true;
}

// The audio coprocessor.

// Flowgraphs the title asked us to load. The requests are acknowledged but
// the SHAPE graph is not run; each id is reported once, so that silent
// voices can be tied to the missing processing without flooding the log.
struct SeenFlowgraphs {
  std::mutex lock;
  std::set<u32> seen;
};

SeenFlowgraphs& seen_flowgraphs() {
  static SeenFlowgraphs* const s = new SeenFlowgraphs;
  return *s;
}

// Audio frames of 128 samples at 48 kHz.
constexpr u64 kFramesPerSecond = 375;

struct State {
  bool connected = false;
  // Message kinds the title registered for.
  u32 mask = 0;
  std::deque<Message> messages;
  // Queue size given to `connect`.
  usize capacity = 0;
  // Messages lost to a full queue since the last one queued.
  u32 dropped = 0;
  Clock::time_point since;

  [[nodiscard]] u64 usec() const { return elapsed_us(since); }
  [[nodiscard]] u32 frame() const { return static_cast<u32>(usec() * kFramesPerSecond / 1'000'000); }

  // Queues a registered message; a full queue drops it and counts it in the
  // next one that fits.
  void post(u32 kind, std::span<const u8> data) {
    if ((mask & kind) == 0) return;
    if (messages.size() >= capacity) {
      if (dropped != UINT32_MAX) dropped += 1;
      LARP_LOG(Debug, "audio", "coprocessor message dropped", log_arg("kind", kind), log_arg("dropped", dropped));
      return;
    }
    Message message{};
    message.kind = kind;
    message.dropped = dropped;
    dropped = 0;
    message.usec = static_cast<u32>(usec());
    std::memcpy(message.data, data.data(), data.size());
    messages.push_back(message);
  }
};

void put_le(u8* at, u64 value, usize bytes) {
  for (usize i = 0; i < bytes; ++i) at[i] = static_cast<u8>((value >> (8 * i)) & 0xff);
}

}  // namespace

// The interface object: its method table, then our state. Title code calls
// methods on the object `AcpHalCreate` made, which lives until `release`.
struct Acp {
  const detail::AcpMethods* vtable;
  std::mutex lock;
  State state;
};

namespace {

Hresult acp_connect(Acp* self, u32 commands, u32 messages) {
  if (commands == 0) return kInvalidArg;
  const std::lock_guard guard(self->lock);
  self->state.connected = true;
  self->state.capacity = messages;
  return kOk;
}

Hresult acp_disconnect(Acp* self) {
  const std::lock_guard guard(self->lock);
  if (!self->state.connected) return kFail;
  self->state.post(detail::kDisconnected, {});
  self->state.connected = false;
  return kOk;
}

// Done at once: message registrations take effect, a flowgraph completes
// unprocessed, a command with an id is acknowledged, and its notification
// word is set.
Hresult acp_submit(Acp* self, u32 command, u64 id, u32 /*frame*/, const void* data, u32 notification) {
  static std::atomic<u64> seen{0};
  if (command < 64) {
    const u64 bit = u64{1} << command;
    if ((seen.load(std::memory_order_relaxed) & bit) == 0 &&
        (seen.fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
      LARP_LOG(Info, "audio", "first coprocessor command of this kind", log_arg("command", command));
    }
  }
  const std::lock_guard guard(self->lock);
  State& state = self->state;
  // The command's data starts with these u32 fields.
  const Words word{data};
  switch (command) {
    case detail::kRegisterMessages:
      state.mask |= word(0).value_or(0);
      break;
    case detail::kUnregisterMessages:
      state.mask &= ~word(0).value_or(0);
      break;
    case detail::kLoadFlowgraph: {
      const u32 flowgraph = word(1).value_or(0);
      bool report = false;
      {
        SeenFlowgraphs& s = seen_flowgraphs();
        const std::lock_guard seen_guard(s.lock);
        report = detail::should_report_flowgraph(s.seen, flowgraph);
      }
      if (report) {
        LARP_LOG(Warn, "audio",
                 "audio flowgraph acknowledged without processing (SHAPE graph execution is not emulated)",
                 log_arg("flowgraph", flowgraph));
      }
      u8 bytes[4];
      put_le(bytes, flowgraph, 4);
      state.post(detail::kFlowgraphCompleted, bytes);
      break;
    }
    default:
      // shortcut: context updates and the other SHAPE units' commands are
      // acknowledged but not carried out; add them when a title sends them
      // (each kind is logged once above).
      (void)xma_command(command, word);
      break;
  }
  if (id != 0) {
    u8 done[16] = {};
    put_le(done, command, 4);
    put_le(done + 4, id, 8);
    put_le(done + 12, state.frame(), 4);
    state.post(detail::kCommandCompleted, done);
  }
  detail::write_notification(notification);
  return kOk;
}

bool acp_pop_message(Acp* self, Message* out) {
  Message message;
  {
    const std::lock_guard guard(self->lock);
    if (self->state.messages.empty()) return false;
    message = self->state.messages.front();
    self->state.messages.pop_front();
  }
  // The title passes room for one message.
  if (out != nullptr) std::memcpy(out, &message, sizeof message);
  return true;
}

u32 acp_message_count(Acp* self) {
  const std::lock_guard guard(self->lock);
  return static_cast<u32>(self->state.messages.size());
}

void acp_release(Acp* self) {
  // Made by `AcpHalCreate`; released once.
  delete self;
}

// Past the methods we know: a newer title's.
template <u32 Slot>
Hresult acp_beyond(Acp* /*self*/) {
  const std::string slot = std::format("{:#x}", Slot);
  LARP_LOG(Warn, "audio", "audio coprocessor method not implemented", log_arg("slot", slot));
  return kNotImpl;
}

constexpr detail::AcpMethods kAcpMethods{
    &acp_connect,
    &acp_disconnect,
    &acp_submit,
    &acp_pop_message,
    &acp_message_count,
    &acp_release,
    {&acp_beyond<0x30>, &acp_beyond<0x38>, &acp_beyond<0x40>, &acp_beyond<0x48>, &acp_beyond<0x50>,
     &acp_beyond<0x58>, &acp_beyond<0x60>, &acp_beyond<0x68>},
};

#if defined(LARP_DIAGNOSTICS)
LogSite& probe_site() {
  static LogSite site{"audio", "Sleep(1): took", Level::Trace, 20, 0};
  return site;
}

DWORD WINAPI probe_main(void*) {
  thread::set_name("larp timing probe");
  for (;;) {
    ::Sleep(1000);
    const auto at = Clock::now();
    ::Sleep(1);
    const float ms = static_cast<float>(elapsed_us(at)) / 1000.0f;
    if (log_pass(probe_site())) {
      const LogArg args[] = {log_arg("ms", ms)};
      log_emit(probe_site(), args);
    }
  }
}
#endif

constexpr std::string_view kDlls[] = {"acphal.dll"};

}  // namespace

namespace detail {

bool env_switch_on_value(std::optional<std::string_view> value) noexcept {
  if (!value) return false;
  const std::string_view v = trimmed(*value);
  return !v.empty() && v != "0" && !equals_ignore_ascii_case(v, "off") && !equals_ignore_ascii_case(v, "false");
}

bool should_report_flowgraph(std::set<u32>& seen, u32 flowgraph) { return seen.insert(flowgraph).second; }

bool write_notification(u32 notification) {
  if (notification == 0 || notification % 4 != 0) return false;
  // All four bytes in one live block, kept allocated across the store.
  const auto word = heap_bytes(notification, sizeof(u32));
  if (!word) return false;
  // Block bases are 16-byte aligned and the address 4-byte, so the u32 is
  // aligned; the title reads it as volatile.
  std::atomic_ref<u32>(*reinterpret_cast<u32*>(word->bytes.data())).store(1, std::memory_order_release);
  return true;
}

std::shared_ptr<void> heap_hold(u32 apu, usize len) {
  auto slice = heap_bytes(apu, len);
  if (!slice) return {};
  return std::shared_ptr<void>(std::move(slice->hold), slice->bytes.data());
}

std::optional<u32> ApuRanges::take(u32 size, u32 align) {
  if (free.empty() && !created) free.emplace(kApuBase, UINT32_MAX);
  created = true;
  if (align == 0) return std::nullopt;
  for (auto it = free.begin(); it != free.end(); ++it) {
    const u64 start = it->first;
    const u64 end = it->second;
    const u64 apu = (start + align - 1) / align * align;
    if (apu > UINT32_MAX || apu + size > UINT32_MAX || apu + size > end) continue;
    free.erase(it);
    if (start < apu) free.insert_or_assign(static_cast<u32>(start), static_cast<u32>(apu));
    if (apu + size < end) free.insert_or_assign(static_cast<u32>(apu + size), static_cast<u32>(end));
    return static_cast<u32>(apu);
  }
  return std::nullopt;
}

void ApuRanges::give_back(u32 start, u32 end) {
  const auto at = free.lower_bound(start);
  if (at != free.begin()) {
    const auto before = std::prev(at);
    if (before->second == start) {
      start = before->first;
      free.erase(before);
    }
  }
  if (const auto after = free.find(end); after != free.end()) {
    end = after->second;
    free.erase(after);
  }
  free.insert_or_assign(start, end);
}

void pump_once() {
  std::vector<u32> busy;
  XmaState& state = xma_state();
  const std::shared_lock guard(state.lock);
  state.xma.pump(busy, nullptr);
}

std::optional<usize> produced(u32 index) {
  XmaState& state = xma_state();
  const std::shared_lock guard(state.lock);
  if (index >= state.xma.count) return std::nullopt;
  Slot& slot = state.xma.slots[index];
  const std::lock_guard voice(slot.voice_lock);
  if (!slot.voice) return std::nullopt;
  return slot.voice->trace.produced;
}

usize carries_kept() {
  Carries& c = carries();
  const std::lock_guard guard(c.lock);
  return c.kept.size();
}

bool decoder_thread(bool spawned) {
  if (!spawned) LARP_LOG(Error, "audio", "XMA decoder thread did not start: XMA voices stay silent");
  return spawned;
}

}  // namespace detail

#if defined(LARP_DIAGNOSTICS)
void timing_probe() {
  // Only with the trace log on.
  if (!log_pass(probe_site())) return;
  const HANDLE h = ::CreateThread(nullptr, 0, &probe_main, nullptr, 0, nullptr);
  if (h != nullptr) ::CloseHandle(h);
}
#endif

// shortcut: the cached and non-cached sizes are not enforced as limits;
// enforce them if a title relies on running out.
Hresult ApuCreateHeap(u32 cached, u32 non_cached) {
  if (cached == 0) return kInvalidArg;
  Heap& h = heap();
  const std::lock_guard guard(h.lock);
  if (h.ranges.created) return kAlreadyAllocated;
  h.ranges.created = true;
  h.sizes[0] = cached;
  h.sizes[1] = non_cached;
  h.ranges.free.insert_or_assign(kApuBase, UINT32_MAX);
  return kOk;
}

void* ApuMapApuAddress(u32 apu) { return heap_unmap(apu); }

Hresult ApuAlloc(void** out, u32* apu, u32 size, u32 align, u32 flags) {
  if (out == nullptr || size == 0 || align < 4 || !is_pow2(align)) return kInvalidArg;
  const auto made = heap_alloc(size, align, (flags & kAllocNonCached) != 0);
  if (!made) {
    made.error().report();
    return kOutOfMemory;
  }
  *out = made->ptr;
  if (apu != nullptr) *apu = made->apu;
  return kOk;
}

Hresult ApuHeapGetState(ApuHeapState* state, u32 flags) {
  bool non_cached = false;
  switch (flags) {
    case kAllocCached:
      break;
    case kAllocNonCached:
      non_cached = true;
      break;
    default:
      return kInvalidArg;
  }
  if (state == nullptr) return kInvalidArg;
  Heap& h = heap();
  const std::lock_guard guard(h.lock);
  if (!h.ranges.created) return kNotAllocated;
  const auto saturating = [](u32 a, usize b) {
    return static_cast<u32>(std::min<u64>(u64{a} + static_cast<u32>(b), UINT32_MAX));
  };
  ApuHeapState s;
  u64 used = 0;
  for (const auto& [host, block] : h.blocks) {
    if (block.non_cached != non_cached) continue;
    s.allocations += 1;
    s.bytes_allocated = saturating(s.bytes_allocated, block.size);
    s.bytes_lost = saturating(s.bytes_lost, block.backing->alloc_size - block.size);
    used += block.backing->alloc_size;
  }
  const u64 total = h.sizes[non_cached ? 1 : 0];
  s.bytes_free = static_cast<u32>(total > used ? total - used : 0);
  s.largest_free_block = s.bytes_free;
  *state = s;
  return kOk;
}

void ApuFree(void* ptr) { heap_free(static_cast<u8*>(ptr)); }

u32 ApuMapVirtualAddress(const void* ptr) { return heap_map(reinterpret_cast<usize>(ptr)); }

bool ApuIsVirtualAddressValid(const void* ptr, u32 align) {
  const u32 apu = heap_map(reinterpret_cast<usize>(ptr));
  return apu != 0 && (align == 0 || apu % align == 0);
}

Hresult AcpHalAllocateShapeContexts(ShapeContexts* contexts) {
  if (contexts == nullptr) return kInvalidArg;
  Contexts& state = contexts_state();
  std::unique_lock guard(state.lock);
  if (state.allocated) return kFail;
  // The title passes its request; packed fields are copied out.
  u32 counts[6];
  std::memcpy(counts, contexts->counts, sizeof counts);
  void* arrays[6] = {};
  u32 addresses[6] = {};
  for (usize i = 0; i < 6; ++i) {
    if (counts[i] == 0) continue;
    const auto made = heap_alloc(static_cast<usize>(counts[i]) * kContextBytes[i], 256, false);
    if (!made) {
      for (void* p : arrays) heap_free(static_cast<u8*>(p));
      guard.unlock();
      made.error().report();
      return kOutOfMemory;
    }
    arrays[i] = made->ptr;
    addresses[i] = made->apu;
  }
  std::memcpy(contexts->arrays, arrays, sizeof arrays);
  std::memcpy(contexts->apu, addresses, sizeof addresses);
  std::array<usize, 6> kept{};
  for (usize i = 0; i < 6; ++i) kept[i] = reinterpret_cast<usize>(arrays[i]);
  state.allocated = kept;
  XmaState& xs = xma_state();
  const std::unique_lock write(xs.lock);
  xs.xma.array = kept[4];
  xs.xma.slots = std::make_unique<Slot[]>(counts[4]);
  xs.xma.count = counts[4];
  return kOk;
}

Hresult AcpHalReleaseShapeContexts() {
  Contexts& state = contexts_state();
  const std::lock_guard guard(state.lock);
  if (!state.allocated) return kFail;
  const std::array<usize, 6> arrays = *state.allocated;
  state.allocated.reset();
  {
    XmaState& xs = xma_state();
    const std::unique_lock write(xs.lock);
    xs.xma.array = 0;
    xs.xma.slots.reset();
    xs.xma.count = 0;
  }
  {
    Carries& c = carries();
    const std::lock_guard carries_guard(c.lock);
    c.kept.clear();
  }
  {
    SeenFlowgraphs& s = seen_flowgraphs();
    const std::lock_guard seen_guard(s.lock);
    s.seen.clear();
  }
  for (const usize p : arrays) heap_free(reinterpret_cast<u8*>(p));
  return kOk;
}

Hresult AcpHalCreate(Acp** out) {
  if (out == nullptr) return kInvalidArg;
  auto* acp = new Acp;
  acp->vtable = &kAcpMethods;
  acp->state.since = Clock::now();
  *out = acp;
  return kOk;
}

HleModule module() {
  HleModule m;
  m.name = "audio";
  m.dlls = kDlls;
  m.exports = {
      LARP_HLE_EXPORT(AcpHalAllocateShapeContexts),
      LARP_HLE_EXPORT(AcpHalReleaseShapeContexts),
      LARP_HLE_EXPORT(AcpHalCreate),
      LARP_HLE_EXPORT(ApuAlloc),
      LARP_HLE_EXPORT(ApuCreateHeap),
      LARP_HLE_EXPORT(ApuFree),
      LARP_HLE_EXPORT(ApuHeapGetState),
      LARP_HLE_EXPORT(ApuIsVirtualAddressValid),
      LARP_HLE_EXPORT(ApuMapApuAddress),
      LARP_HLE_EXPORT(ApuMapVirtualAddress),
  };
  return m;
}

}  // namespace larp::hle::audio
