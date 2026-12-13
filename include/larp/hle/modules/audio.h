// The console's audio hardware (`AcpHal.dll`) (port of larp-hle
// modules/audio.rs):
//
// * the APU heap: host memory with 32-bit device addresses;
// * SHAPE context arrays allocated from it;
// * the audio coprocessor's command and message queues, where every command
//   completes at once and is acknowledged as the hardware would;
// * the XMA decoder: enabled XMA contexts are decoded on a thread of ours
//   into their output rings, like the hardware does.
//
// SHAPE's other units (rate conversion, EQ, filters, mixing through
// flowgraphs) are not emulated, so voices that need them stay silent. Mixed
// audio leaves through the host's WASAPI, which titles and middleware reach
// through COM like on PC. fmod's console build sets up the coprocessor
// inside `System_Create` and waits there for its first command to be
// acknowledged; the title uses only XMA contexts.
//
// Synced to the released source (06c7b857): the heap's state and its
// optional hold in the working set, the decoder's scheduling (slot states,
// context snapshots, publication against the live read block), overlap
// buffers carrying a voice from one context to the next, input refilled
// while a context stays enabled, the decoder thread's priority, the
// coprocessor table's spare entries.
//
// The Rust's `diagnostics` feature is LARP_DIAGNOSTICS here; its
// LARP_XMA_DUMP and LARP_VOICE_LOG helpers are not ported.
#pragma once

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/hle/modules/xgameruntime.h"
#include "larp/hle/registry.h"

namespace larp::hle::audio {

using xgameruntime::Hresult;

inline constexpr Hresult kFail = static_cast<Hresult>(0x80004005u);         // E_FAIL
inline constexpr Hresult kOutOfMemory = static_cast<Hresult>(0x8007000Eu);  // E_OUTOFMEMORY
inline constexpr Hresult kNotImpl = static_cast<Hresult>(0x80004001u);      // E_NOTIMPL
// ApuCreateHeap after the heap exists.
inline constexpr Hresult kAlreadyAllocated = static_cast<Hresult>(0x8ACA0001u);
// ApuHeapGetState before it does.
inline constexpr Hresult kNotAllocated = static_cast<Hresult>(0x8ACA0002u);

// `ApuAlloc` flags and `ApuHeapGetState` heaps (`APU_ALLOC_CACHED`,
// `APU_ALLOC_NONCACHED`).
inline constexpr u32 kAllocCached = 1;
inline constexpr u32 kAllocNonCached = 2;

// `ApuHeapState`.
struct ApuHeapState {
  u32 bytes_free = 0;
  u32 bytes_allocated = 0;
  u32 bytes_lost = 0;
  u32 largest_free_block = 0;
  u32 allocations = 0;

  friend bool operator==(const ApuHeapState&, const ApuHeapState&) = default;
};
static_assert(sizeof(ApuHeapState) == 20);

// Device addresses start above 0, which means "none" to titles.
inline constexpr u32 kApuBase = 0x00010000;

// The coprocessor's interface object: its method table, then our state.
struct Acp;

#pragma pack(push, 1)
// Six counts (rate conversion, EQ/compression, filter/volume, DMA, XMA,
// PCM), then the six arrays and their device addresses.
struct ShapeContexts {
  u32 counts[6];
  void* arrays[6];
  u32 apu[6];
};
// A coprocessor message as the title pops it.
struct Message {
  u32 kind;
  u32 dropped;
  u32 usec;
  u8 data[16];
};
#pragma pack(pop)
static_assert(sizeof(ShapeContexts) == 96);
static_assert(sizeof(Message) == 28);

namespace detail {

// Commands.
inline constexpr u32 kLoadFlowgraph = 1;
inline constexpr u32 kRegisterMessages = 2;
inline constexpr u32 kUnregisterMessages = 3;
inline constexpr u32 kEnableXma = 5;
inline constexpr u32 kEnableXmas = 6;
inline constexpr u32 kDisableXma = 7;
inline constexpr u32 kDisableXmas = 8;
inline constexpr u32 kAdvanceXmaRead = 18;

// Message kinds.
inline constexpr u32 kFlowgraphCompleted = 0x02;
inline constexpr u32 kCommandCompleted = 0x10;
inline constexpr u32 kDisconnected = 0x80;

inline constexpr usize kBlockBytes = 256;
inline constexpr usize kSamplesPerBlock = kBlockBytes / 2;
// Error status: the input ran out.
inline constexpr u32 kInputInvalid = 4;

// The marker in an overlap buffer: a tag, the channel count, three bytes
// unused, then the key of the carry we keep for it.
inline constexpr u8 kCarryTag[4] = {'V', 'X', 'O', '2'};
inline constexpr usize kCarryMarkBytes = 16;
// Carries kept at most; past this the oldest go (a voice that never went on
// from its buffer).
inline constexpr usize kCarriesKept = 1024;

// Whether `len` bytes at `offset` lie inside a block of `size` bytes.
[[nodiscard]] constexpr bool heap_range_fits(usize size, usize offset, usize len) noexcept {
  return len <= ~usize{0} - offset && offset + len <= size;
}

// The device address of output block `write` of a ring at `base`; none past
// 4 GiB, where the sum used to wrap to a low address (upstream #5534).
[[nodiscard]] constexpr std::optional<u32> step_output_address(u32 base, u32 write) noexcept {
  const u64 address = u64{base} + u64{write} * kBlockBytes;
  if (address > UINT32_MAX) return std::nullopt;
  return static_cast<u32>(address);
}

// Writes the completion word 1 at `notification` when it is non-zero,
// 4-byte aligned and all four bytes lie in one live heap block.
bool write_notification(u32 notification);

// For tests. Points to the requested bytes and keeps their heap block alive,
// as a decoder pass does. Empty if no live block holds the whole range.
[[nodiscard]] std::shared_ptr<void> heap_hold(u32 apu, usize len);

// Whether an opt-in `LARP_*` switch, given as the environment returns it
// (none: unset), is on: set to anything but nothing, 0, off or false.
[[nodiscard]] bool env_switch_on_value(std::optional<std::string_view> value) noexcept;

// Whether a flowgraph is reported: the first time its id is seen.
[[nodiscard]] bool should_report_flowgraph(std::set<u32>& seen, u32 flowgraph);

// The heap's device address ranges.
struct ApuRanges {
  // Free ranges, start to end, merged with neighbours.
  std::map<u32, u32> free;
  // Set by `ApuCreateHeap` or the first allocation: the heap exists.
  bool created = false;

  // First fit in the free ranges.
  [[nodiscard]] std::optional<u32> take(u32 size, u32 align);
  void give_back(u32 start, u32 end);
};

// A worker's private view of a context's shared words, taken under the
// slot's ring lock. Different fields of a word are still one memory
// location: the mixer's writable-bit update conflicts with an unguarded
// format read.
struct ContextWords {
  std::array<u32, 16> words{};

  [[nodiscard]] u32 get(usize word) const noexcept { return words[word]; }
  [[nodiscard]] u32 field(usize word, u32 shift, u32 bits) const noexcept {
    return (get(word) >> shift) & ((1u << bits) - 1);
  }
  void set_field(usize word, u32 shift, u32 bits, u32 value) noexcept {
    const u32 mask = ((1u << bits) - 1) << shift;
    words[word] = (get(word) & ~mask) | ((value << shift) & mask);
  }
  [[nodiscard]] usize channels() const noexcept { return 1 + static_cast<usize>(field(1, 29, 1)); }
  [[nodiscard]] u32 rate() const noexcept {
    constexpr u32 kRates[4] = {24'000, 32'000, 44'100, 48'000};
    return kRates[field(1, 27, 2)];
  }
};

// An XMA context's words in title memory (16 words; see the .cpp for the
// fields). The title reads and writes them concurrently, like the
// hardware's; our side reads and writes them under the slot's ring lock.
class Context {
 public:
  explicit Context(u32* words) noexcept : words_(words) {}

  [[nodiscard]] u32 get(usize word) const noexcept { return static_cast<const volatile u32*>(words_)[word]; }
  void set(usize word, u32 value) const noexcept { static_cast<volatile u32*>(words_)[word] = value; }
  [[nodiscard]] u32 field(usize word, u32 shift, u32 bits) const noexcept {
    return (get(word) >> shift) & ((1u << bits) - 1);
  }
  void set_field(usize word, u32 shift, u32 bits, u32 value) const noexcept {
    const u32 mask = ((1u << bits) - 1) << shift;
    set(word, (get(word) & ~mask) | ((value << shift) & mask));
  }
  [[nodiscard]] usize channels() const noexcept { return 1 + static_cast<usize>(field(1, 29, 1)); }
  // All sixteen words; the caller holds the slot's ring lock.
  [[nodiscard]] ContextWords snapshot() const noexcept {
    ContextWords out;
    for (usize w = 0; w < 16; ++w) out.words[w] = get(w);
    return out;
  }

 private:
  u32* words_;
};

// The interface object's method table, as title code calls it.
struct AcpMethods {
  Hresult (*connect)(Acp* self, u32 commands, u32 messages);
  Hresult (*disconnect)(Acp* self);
  Hresult (*submit)(Acp* self, u32 command, u64 id, u32 frame, const void* data, u32 notification);
  bool (*pop_message)(Acp* self, Message* out);
  u32 (*message_count)(Acp* self);
  void (*release)(Acp* self);
  // So that a method a newer title adds logs (and answers E_NOTIMPL)
  // instead of jumping into whatever follows the table.
  Hresult (*spare[8])(Acp* self);
};
static_assert(sizeof(AcpMethods) == (6 + 8) * 8);

// Each round offers one block to every remaining voice. A mixer that
// continuously frees a ring can keep this list busy indefinitely. Finish
// the round, then let the worker rebuild the list for a new enable or read.
// Leave the flag set for the worker to recheck before sleeping.
template <class Step>
void pump_xma_rounds(std::vector<u32>& busy, const std::atomic<bool>* dirty, Step&& step) {
  bool first = true;
  while (!busy.empty()) {
    usize kept = 0;
    for (const u32 index : busy) {
      if (step(index, first)) busy[kept++] = index;
    }
    busy.resize(kept);
    if (dirty && dirty->load(std::memory_order_acquire)) break;
    first = false;
  }
}

// For tests. One decoding pass on the calling thread (the decoder thread
// runs them too): every enabled context's ring filled as far as it has room.
void pump_once();
// Samples per channel written to context `index`'s ring since it was
// enabled; none while it is not.
[[nodiscard]] std::optional<usize> produced(u32 index);
// Carries kept for overlap buffers.
[[nodiscard]] usize carries_kept();
// Whether the decoder thread started; one that did not is logged, and
// nothing takes its place.
[[nodiscard]] bool decoder_thread(bool spawned);

}  // namespace detail

#if defined(LARP_DIAGNOSTICS)
// With this module's trace log: logs once a second what a `Sleep(1)` takes
// in this process (the title's millisecond waits get the same).
void timing_probe();
#endif

// Sizes the heap once, before anything is allocated from it. The console
// reserves both parts up front; we allocate per block, so the sizes only
// decide whether the call is valid.
Hresult ApuCreateHeap(u32 cached, u32 non_cached);
// The host address of a device address, null outside the heap.
void* ApuMapApuAddress(u32 apu);
Hresult ApuAlloc(void** out, u32* apu, u32 size, u32 align, u32 flags);
// What the title allocated from the cached (1) or non-cached (2) heap; free
// is what is left of the size it created the heap with (nothing for a heap
// made by the first allocation), lost what blocks were rounded up by.
// shortcut: blocks are separate host allocations, so the free space is one
// block, as large as all of it.
Hresult ApuHeapGetState(ApuHeapState* state, u32 flags);
void ApuFree(void* ptr);
// The device address of any byte of a heap block, 0 elsewhere.
u32 ApuMapVirtualAddress(const void* ptr);
bool ApuIsVirtualAddressValid(const void* ptr, u32 align);

Hresult AcpHalAllocateShapeContexts(ShapeContexts* contexts);
Hresult AcpHalReleaseShapeContexts();
Hresult AcpHalCreate(Acp** out);

[[nodiscard]] HleModule module();

}  // namespace larp::hle::audio
