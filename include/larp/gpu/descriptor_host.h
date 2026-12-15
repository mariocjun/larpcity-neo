// Host descriptor heaps behind the title's shader-visible heaps (port of
// larp-gpu descriptor/host.rs; decision 0007, step 3). A view heap holds the
// title's slots in the title's order (slot `i` made from what the title wrote
// at slot `i`, when it writes it: view creation and descriptor copies), for
// the indices shaders compute into the heap; then the slots of the lists a
// draw's view tables are read through: a null slot, the single slots lists
// and root views take, and the staged views (descriptor/stage.rs). A sampler
// heap holds the title's samplers in the title's order, made again when a
// draw reads one through a table and finds the slot changed.
//
// What it asks of parts not ported yet (the host device and its buffers,
// heapfeed, byteviews, shadow, rt, texevents, formatviews, stage,
// shader_replace) goes through HostHooks; with no device there is no host
// heap.
//
// Not ported: what the Rust builds only with its `diagnostics` feature
// (drawstat, nullviews, the slot descriptions and pick keys, the loop
// report's slot, the device-write counts), and Tracy's zones.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "larp/gpu/descriptor.h"
#include "larp/gpu/resource.h"

struct ID3D12Device;
struct ID3D12DescriptorHeap;
struct ID3D12Resource;
struct D3D12_SHADER_RESOURCE_VIEW_DESC;
struct D3D12_UNORDERED_ACCESS_VIEW_DESC;

namespace larp::gpu::descriptor::host {

// The host's limit for shader-visible view heaps on resource binding tiers 1
// and 2; tier 3 hardware may take more.
inline constexpr u32 kPortableViews = 1'000'000;
// The size of every host view heap on a host that takes more than
// kPortableViews (AMD): the title's heap (a little over 1,000,000 views in
// the retail game) plus the lists' slots fits, and the last slot is the null
// slot every view index at or past it reads.
inline constexpr u32 kUncappedViews = u32{1} << 21;
// The dynamic slots of a view heap: single slots a list takes for a constant
// view or a view that is not staged, the views of the scratch chunks that
// hold lists, the root UAVs' one-view tables and the runs of title memory's
// copies. A list holds the slots it took until its submissions have run, or
// it is reset or released.
inline constexpr u32 kSingles = u32{1} << 17;
// The slots of the view heap made first that hold the staged views, past the
// single slots.
inline constexpr u32 kStaged = u32{1} << 18;
// The most samplers a host sampler heap takes, and what shaders clamp a
// computed sampler index to.
inline constexpr u32 kSamplers = 2048;
// larp_shader::emit::SLOT_STRIDES_COUNT and CONSTANTS_REACH.
inline constexpr u32 kSlotStridesCount = u32{1} << 21;
inline constexpr u64 kConstantsReach = 0x7fff'0000;
// larp_shader::emit's bits of a dword of the table of strides: the stride,
// and above it that the view is a typed buffer view of an integer format
// (VIEW_INTEGER: its 16-bit typed accesses move the channels' low 16 bits),
// and of a signed one (VIEW_SIGNED).
inline constexpr u32 kViewStrideBits = (u32{1} << 30) - 1;
inline constexpr u32 kViewInteger = u32{1} << 31;
inline constexpr u32 kViewSigned = u32{1} << 30;
// larp_shader::emit::SHIFT_STRUCTURE: the shift of a host slot that shows a
// structure, the mark the programs that pick one from the heap trace only a
// slot with.
inline constexpr u32 kShiftStructure = 0x80;

// A host object held by reference (a COM pointer of ours).
class Kept {
 public:
  Kept() noexcept = default;
  // Takes a reference of its own.
  explicit Kept(ID3D12Resource* resource) noexcept;
  // Takes the caller's reference.
  [[nodiscard]] static Kept adopt(ID3D12Resource* resource) noexcept {
    Kept k;
    k.resource_ = resource;
    return k;
  }
  Kept(const Kept& other) noexcept : Kept(other.resource_) {}
  Kept(Kept&& other) noexcept : resource_(std::exchange(other.resource_, nullptr)) {}
  Kept& operator=(Kept other) noexcept {
    std::swap(resource_, other.resource_);
    return *this;
  }
  ~Kept();
  [[nodiscard]] ID3D12Resource* get() const noexcept { return resource_; }
  // Gives the reference to the caller.
  [[nodiscard]] ID3D12Resource* release() noexcept { return std::exchange(resource_, nullptr); }
  explicit operator bool() const noexcept { return resource_ != nullptr; }

 private:
  ID3D12Resource* resource_ = nullptr;
};

// A host copy of title buffer memory (shadow.rs's Shadow, held as its Arc).
using Shadow = std::shared_ptr<const void>;

// What the registry of placed textures has for a record, taken
// (texevents.rs's Found::take, with its Hosted's texture for a slot).
struct EventFound {
  // A miss (no entry, another description, no memory, a creation): false.
  bool found = false;
  // The entry (Arc<Hosted>), which holds `texture`.
  std::shared_ptr<void> hosted;
  // Hosted::texture(Maker::Slot): borrowed while `hosted` lives; null: the
  // host had no memory for it.
  ID3D12Resource* texture = nullptr;
  // The view's words, its levels moved to those the entry holds.
  std::array<u32, 10> words{};
};
// What texevents::hold decided for a making of a registry record.
struct Hold {
  // The slot keeps showing what it shows.
  bool keep = false;
  // Else the slot is made from the record now, of what the registry had for
  // it when that was decided (`found`, taken by `texevents_found_take`);
  // with a texture of the registry to show, counted once it is made
  // (`making`, null: none; `texevents_slot_made`).
  std::shared_ptr<void> making;
  std::shared_ptr<void> found;
};

// formatviews::N, the counters this module moves.
enum class FormatCount : u8 { OtherFamily, Views, LeftShape, LeftNotCastable };

// A view heap's table of raw view shifts: the dwords shaders read, mapped,
// and what each of them holds, in memory of ours.
//
// The mapping is write-combined (the card's memory over the bus, or an
// upload buffer). A store to it stays in the processor's write-combining
// buffer, and the next locked instruction waits until that buffer has gone
// out: the unlock of the lock its maker holds, at every view made. So a
// dword is stored only when its slot's shift changes, and the table is never
// read back.
class Shifts {
 public:
  // The mapping holds kSlotStridesCount zeroed dwords. Null keeps just the CPU mirror.
  Shifts(u32* card, Kept buffer);
  Shifts(const Shifts&) = delete;
  Shifts& operator=(const Shifts&) = delete;

 private:
  friend class HostHeap;
  friend void write_shift(const Shifts* shifts, u32 index, u32 shift) noexcept;
  // A stage region may retain this mapping after the host heap is gone.
  Kept buffer_;
  u32* card_;
  // The shift each dword holds (0, 4, 8 or 12).
  std::unique_ptr<std::atomic<u8>[]> held_;
};
// Host slot `index` of the heap whose table is `shifts` (null: no table)
// holds a view that begins `shift` bytes early. By the slot's one maker at a
// time.
void write_shift(const Shifts* shifts, u32 index, u32 shift) noexcept;

// Each is named for the Rust function it stands for; null: the part is not
// there. A resource handed out is a reference of the caller's unless said
// borrowed.
struct HostHooks {
  // --- host.rs ---
  ID3D12Device* (*device)() = nullptr;  // host::host()'s device, borrowed; null: no host
  void (*log_video_memory)(const char* what) = nullptr;
  // Host::card_mapped_buffer(Pool::Bind, bytes) and Host::upload_buffer(Pool::Bind, bytes):
  // the buffer and its mapping.
  bool (*card_mapped_buffer)(u64 bytes, ID3D12Resource** buffer, u8** data) = nullptr;
  bool (*upload_buffer)(u64 bytes, ID3D12Resource** buffer, u8** data) = nullptr;
  void (*name)(ID3D12Resource* object, const char* what) = nullptr;  // host::name
  // host::retire: takes the reference, let go once no running submission may
  // read the object (null: at once).
  void (*retire)(ID3D12Resource* object) = nullptr;
  // --- heapfeed.rs ---
  bool (*heapfeed_card_buffer)(ID3D12Resource** buffer, u64* from, u64* len) = nullptr;
  bool (*heapfeed_copy_holding)(u64 base, u64 width) = nullptr;  // copy_holding(..).is_some()
  Shadow (*heapfeed_copy)(u64 at, u64 len) = nullptr;            // copy_holding(..): the fed heap's copy
  bool (*heapfeed_holds)(u64 at, u64 len) = nullptr;
  // --- byteviews.rs: false on refusal (do not use the old descriptor); null: by element ---
  bool (*byteviews_srv)(ID3D12Device* device, ID3D12Resource* buffer, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                        u64 bytes, usize at) = nullptr;
  // --- shadow.rs ---
  Shadow (*shadow_found)(u64 address, u64 len) = nullptr;  // shadow::found
  Shadow (*shadow_find)(u64 address, u64 len) = nullptr;   // shadow::find
  u64 (*shadow_offset)(const void* shadow, u64 address) = nullptr;
  u64 (*shadow_gpu)(const void* shadow, u64 address) = nullptr;
  ID3D12Resource* (*shadow_buffer)(const void* shadow) = nullptr;  // borrowed
  void (*shadow_host_shape)(const void* shadow, u64* width, u32* flags) = nullptr;
  // Shadow::on_element(address, element): the buffer on the element's grid, the offset and its bytes.
  bool (*shadow_on_element)(const void* shadow, u64 address, u64 element, ID3D12Resource** grid, u64* at,
                            u64* bytes) = nullptr;
  bool (*shadow_has_grids)(const void* shadow) = nullptr;
  u64 (*shadow_view_extent)(u64 base, u64 width, u64 read_end) = nullptr;  // null: `width`
  void (*shadow_used_again)(const void* shadow) = nullptr;                 // Shadow::used_again
  // --- rt.rs: show(handle, title, cpu): the host top level, or null ---
  ID3D12Resource* (*rt_show)(u64 handle, u64 title, usize at) = nullptr;
  // --- texevents.rs (takes: DescriptorHooks') ---
  bool (*texevents_linger_over)(u64 handle) = nullptr;  // null: true
  bool (*texevents_freed_held)(u64 handle, const View* view, bool for_draw) = nullptr;
  void (*texevents_not_shown)(u64 handle) = nullptr;
  void (*texevents_not_held)(u64 handle) = nullptr;
  void (*texevents_record_as_made)(u64 handle) = nullptr;
  void (*texevents_unshown)(u64 handle) = nullptr;
  Hold (*texevents_hold)(u64 handle, u64 key, const View& view, bool for_draw) = nullptr;
  EventFound (*texevents_found_take)(const std::shared_ptr<void>& found) = nullptr;
  void (*texevents_slot_made)(const std::shared_ptr<void>& making) = nullptr;
  EventFound (*texevents_lookup)(const View& view) = nullptr;
  bool (*texevents_object_told)(This object) = nullptr;
  // --- formatviews.rs ---
  void (*formatviews_add)(FormatCount n, u64 by) = nullptr;
  // --- descriptor/stage.rs: use_region(heap, cpu, step, first, count, shifts) ---
  void (*stage_use_region)(ID3D12DescriptorHeap* heap, usize cpu, u32 step, u32 first, u32 count,
                           const std::shared_ptr<Shifts>& shifts) = nullptr;
  u64 (*stage_seq)() = nullptr;  // stage::seq (null: 0)
  // --- shader_replace.rs: active replacements that cannot be used with the
  // wide descriptor heap (null: none) ---
  usize (*shader_replace_missing_wide_variants)() = nullptr;
};
void set_host_hooks(const HostHooks& hooks) noexcept;
[[nodiscard]] const HostHooks& host_hooks() noexcept;

// Whether `view` is of a texture the title may fill itself: a texture it
// placed in memory, or a texture object.
[[nodiscard]] bool is_texture_view(const View& view);
// Whether the host device is gone, and why (the first time it is asked after
// that): for passes that make many views, to name the one that did it.
[[nodiscard]] std::optional<std::string> device_removed();
// For device-removed reports: where host GPU address `va` lies against the
// host descriptor heaps.
[[nodiscard]] std::string near_heaps(u64 va);
// Picks, once, the null slot at the end of every host view heap and tells the
// translator now instead of when the title's heap is made. Called before a
// shader is translated and before a view heap is made.
void probe_view_limit();

// Buffer views left null because the host would refuse them, since the start.
inline constinit std::atomic<u64> g_refused_views{0};
// Writes of title view-heap slots with a placed texture view and with a view
// of a texture object, since the start.
inline constinit std::atomic<u64> g_placed_texture_slots{0};
inline constinit std::atomic<u64> g_object_texture_slots{0};
// Slots of a view heap the title gave back to its pool, and those of them
// that held a buffer view, since the last frame-rate line.
inline constinit std::array<std::atomic<u64>, 2> g_freed_slots{};

// ---- Pure parts ----

// An untyped buffer view (`first`, `count` elements of `element` bytes,
// `offset` bytes into its host copy) as a raw view: its first dword, its
// dwords, and the bytes (0, 4, 8 or 12) by which it begins before the view's
// own. None where the bytes do not start on 4 or are not whole dwords.
struct RawWindow {
  u64 first;
  u32 dwords;
  u32 shift;
  friend constexpr bool operator==(const RawWindow&, const RawWindow&) = default;
};
[[nodiscard]] std::optional<RawWindow> raw_window(u64 offset, u64 first, u32 count, u32 element) noexcept;
// Size, alignment and layout of the view. A typed view also needs buffer_support_ok.
[[nodiscard]] bool buffer_view_ok(u32 format, u64 first, u32 count, u32 stride, bool raw, u64 width) noexcept;
// A typed SRV needs buffer support. For typed UAVs the Windows runtime also requires typed UAV support.
// On vkd3d-proton the latter bit describes storage images, not storage texel buffers.
[[nodiscard]] bool buffer_support_ok(u32 support, bool uav, bool wine) noexcept;
// How many of `count` elements of `element` bytes from `first` on lie in
// `width` bytes; a view with no element inside keeps its count.
[[nodiscard]] u32 elements_inside(u64 first, u32 count, u64 element, u64 width) noexcept;
// The bytes of the host's constant buffer view for a title's of `size`:
// whole 256s, and at most the 64 KiB a shader can index.
[[nodiscard]] u32 constant_bytes(u32 size) noexcept;
// The typed format a typed shader view of a typeless format of 32-bit
// channels is made in: its float one.
[[nodiscard]] std::optional<u32> typeless_as_float(u32 format) noexcept;
// The title memory a buffer shader or unordered access view reads: its
// address and length.
[[nodiscard]] std::optional<std::pair<u64, u64>> buffer_range(const View& view);
// The title memory the host slot of buffer view `view` is made on (address,
// bytes): the whole buffer the view is of.
[[nodiscard]] std::optional<std::pair<u64, u64>> buffer_extent(const View& view);
// A view's description as dwords.
template <class T>
[[nodiscard]] std::array<u32, 10> view_words(const T& desc) noexcept {
  std::array<u32, 10> words{};
  std::memcpy(words.data(), &desc, sizeof(T) < 40 ? sizeof(T) : 40);
  return words;
}
// Whether the mips and slices a view names are ones `texture` has. `words`
// is the view's description in the host's layout, `at` the dword its union
// starts on (4 for a shader view, 2 for an unordered access view).
[[nodiscard]] bool in_texture(ID3D12Resource* texture, const std::array<u32, 10>& words, usize at, bool unordered);

// The host copy buffer view `view` reads, and the title range (address,
// bytes) it reads there, with the range it was found by and the title memory
// [start, end) whose host copies decide the answer.
struct BufferCopy {
  Shadow shadow;
  u64 address = 0;
  u64 len = 0;
  std::pair<u64, u64> by{};
};
struct Watched {
  std::optional<BufferCopy> copy;
  std::pair<u64, u64> watch{};
};
[[nodiscard]] std::optional<Watched> buffer_copy_watched(const View& view);
[[nodiscard]] std::optional<BufferCopy> buffer_copy_by(const View& view);

// Why a placed shader view of a buffer has no fed bytes.
enum class NotFed : u8 { Typed, Outside };
// The bytes the view `resource`, `desc` reads (a placed shader view of a
// buffer), their address and length, if the title describes it as raw or
// structured and its buffer and they lie in the graphics heap fed in the
// card's memory.
[[nodiscard]] std::expected<std::pair<u64, u32>, NotFed> fed_bytes(const std::array<u32, 14>& resource,
                                                                  const std::array<u32, 16>& desc);

// ---- The per-list memo of host copies (LARP_COPY_MEMO) ----

// Whether `raw`, LARP_COPY_MEMO's value (none: unset), turns the memo on: 1,
// on, true or yes, in any case, spaces around it aside.
[[nodiscard]] bool parse_copy_memo(std::optional<std::string_view> raw) noexcept;
// Whether opt-in per-list thread-local buffer copy memoization
// (find_in_list) is enabled (LARP_COPY_MEMO, default off).
[[nodiscard]] bool copy_memo();

// Slots in a thread's per-list shadow lookup memo (CopyMemo).
inline constexpr usize kListMemoSlots = 64;

// Direct-mapped per-list shadow lookup cache invalidated whenever the active
// list, shadow stage sequence (stage::seq), or frame counter (frame::current)
// advances.
//
// Stores weak pointers rather than shared ones so thread-local slots never
// raise a copy's use count above its owners' or pin idle streaming windows
// across threads when a command list is closed or reset on another thread.
template <class T>
class CopyMemo {
 public:
  void clear() {
    if (filled_ > 0) {
      for (auto& slot : slots_) slot.reset();
      filled_ = 0;
    }
    list_ = 0;
  }
  void clear_for(usize list) {
    if (list == 0 || list_ == list) clear();
  }
  [[nodiscard]] static usize slot_index(u64 address, u64 len) noexcept {
    const u64 h = (address ^ (address >> 17) ^ std::rotl(len, 29)) * 0x9E37'79B9'7F4A'7C15ull;
    return static_cast<usize>(h >> 58) % kListMemoSlots;
  }
  [[nodiscard]] usize filled() const noexcept { return filled_; }

  // The copy of [address, address + len) for `list` at stage sequence
  // `seq_before` and frame `frame_before`: the one kept, told to `on_hit`, if
  // it is still alive and neither moved since; else `lookup`'s, kept if
  // neither moved while it ran.
  template <class ReadSeq, class ReadFrame, class OnHit, class Lookup>
  std::shared_ptr<T> get_or_insert_with(usize list, u64 seq_before, u64 frame_before, u64 address, u64 len,
                                        ReadSeq&& read_seq, ReadFrame&& read_frame, OnHit&& on_hit,
                                        Lookup&& lookup) {
    if (list_ != list || seq_ != seq_before || frame_ != frame_before) {
      clear();
      list_ = list;
      seq_ = seq_before;
      frame_ = frame_before;
    }
    if (slots_.empty()) slots_.resize(kListMemoSlots);
    const usize i = slot_index(address, len);
    if (slots_[i] && slots_[i]->address == address && slots_[i]->len == len) {
      if (std::shared_ptr<T> found = slots_[i]->copy.lock()) {
        // Re-validate stage sequence and frame after taking the reference: a
        // concurrent stage change between the initial sequence read and the
        // hit can leave the old copy alive via another list, so the weak
        // pointer's lock alone cannot prove freshness.
        if (read_seq() == seq_before && read_frame() == frame_before) {
          on_hit(found);
          return found;
        }
        clear_for(list);
        found.reset();
        return lookup(address, len);
      }
      // The cached target was evicted: clear the dead weak entry and fall
      // through to a fresh lookup.
      slots_[i].reset();
      --filled_;
    }
    std::shared_ptr<T> found = lookup(address, len);
    if (found == nullptr) return nullptr;
    // Only populate the cache if neither the stage sequence nor the frame
    // advanced while `lookup` ran; otherwise discard stale entries for this
    // list without caching a potentially superseded mapping.
    if (read_seq() == seq_before && read_frame() == frame_before) {
      if (!slots_[i]) ++filled_;
      slots_[i] = Entry{address, len, found};
    } else {
      clear_for(list);
    }
    return found;
  }

 private:
  struct Entry {
    u64 address;
    u64 len;
    std::weak_ptr<T> copy;
  };
  usize list_ = 0;
  u64 seq_ = 0;
  u64 frame_ = 0;
  std::vector<std::optional<Entry>> slots_;
  usize filled_ = 0;
};

// Restores the list a thread's lookups are scoped to when a bind scope
// exits. Holds nothing when LARP_COPY_MEMO is off, so neither entry nor exit
// touches the thread's state.
class MemoScope {
 public:
  ~MemoScope();
  MemoScope(const MemoScope&) = delete;
  MemoScope& operator=(const MemoScope&) = delete;

 private:
  friend MemoScope memo_scope(usize list);
  friend MemoScope memo_scope_with(usize list, bool enabled);
  explicit MemoScope(std::optional<usize> previous) noexcept : previous_(previous) {}
  std::optional<usize> previous_;
};
// Scopes find_in_list lookups on this thread to `list` (the address of the
// host list whose draw or dispatch the thread is binding) until the scope
// goes. A scope that does nothing when LARP_COPY_MEMO is off.
[[nodiscard]] MemoScope memo_scope(usize list);
[[nodiscard]] MemoScope memo_scope_with(usize list, bool enabled);
// The list this thread's lookups are scoped to (0: outside a bind scope).
[[nodiscard]] usize memo_list() noexcept;
// Clears this thread's memo if it holds entries for `list` (or whatever it
// holds when `list` is 0).
void clear_list_memo(usize list);
// Looks up a title-memory shadow copy via the fed-heap fast path and this
// thread's per-list weak memo while inside memo_scope and LARP_COPY_MEMO=1;
// falls back directly to shadow::find when it is off (default) or outside a
// bind scope.
[[nodiscard]] Shadow find_in_list(u64 address, u64 len);

// ---- Dynamic slots given back ----

// Marks the dynamic slots `at..at + n` of `taken` (`dynamic` of them; from
// `base` on among the `kept_count` kept slots) free and returns what they
// kept, for the caller to retire; `given` is told, under `next_mu`, how many
// of them were taken. `take(index)` empties kept slot `index` under that
// slot's lock and returns what it held (a T that is false for nothing).
//
// A list's slots keep nothing (the list holds what they show): what another
// user of the slots kept goes here, not when the slot is next written. It is
// taken while the slots still read taken and `next_mu` is held: once they
// read free, another taker may get them and keep its own resources there,
// which a later take here would retire from under it. Only slots that were
// taken are emptied.
template <class T, class Take, class Given>
std::vector<T> give_back(std::mutex& next_mu, std::vector<bool>& taken, usize kept_count, u32 base, u32 dynamic,
                         u32 at, u32 n, Take&& take, Given&& given) {
  std::vector<T> old;
  std::lock_guard lock(next_mu);
  const usize end = std::min<u64>(u64{at} + u64{n}, dynamic);
  if (usize{at} > end || end > taken.size()) return old;
  u32 count = 0;
  for (usize i = at; i < end; ++i) {
    if (!taken[i]) continue;
    ++count;
    const usize index = usize{base} + i;
    if (index < kept_count)
      if (T resource = take(index)) old.push_back(std::move(resource));
    taken[i] = false;
  }
  given(count);
  return old;
}

// ---- The locks over a heap's made slots ----

// Which of a heap's locks is over each slot's record of what it was made
// from. LARP_DESCRIPTOR_STRIPES selects the mapping once per heap: the
// default keeps 64 locks by the slot's low bits; modes 1 and 2 hash the slot
// into at most 1024 and 16384 cache-line-sized locks (64 KiB and 1 MiB per
// large heap). The mapping is fixed for the heap's whole life: every reader,
// writer, eviction check and try-lock must choose the same stripe.
class Stripes {
 public:
  constexpr Stripes(usize count, u8 mode) noexcept {
    const u32 cap = mode == 1 ? 10 : mode == 2 ? 14 : 6;
    const usize capped = count < (usize{1} << cap) ? count : usize{1} << cap;
    const u32 log = static_cast<u32>(std::countr_zero(std::bit_ceil(capped)));
    bits_ = log < 6 ? 6 : log > cap ? cap : log;
    hash_ = cap != 6;
  }
  [[nodiscard]] constexpr usize len() const noexcept { return usize{1} << bits_; }
  [[nodiscard]] constexpr usize at(u32 index) const noexcept {
    return hash_ ? static_cast<usize>((index * 0x9e37'79b1u) >> (32 - bits_)) : usize{index} & 63;
  }

 private:
  u32 bits_ = 6;
  bool hash_ = false;
};

// ---- What a null slot is ----

// The null descriptor kind resident in a title slot: 0, non-null or a
// texture-specific null; then a null constant view, a null buffer shader
// view, a null typed unordered buffer view of unsigned channels, the default
// null 2D shader view, a null raw unordered buffer view, a null typed
// unordered buffer view of float channels.
inline constexpr u8 kNullKindOther = 0, kNullKindCbv = 1, kNullKindBufSrv = 2, kNullKindBufUav = 3,
                    kNullKindDefaultSrv = 4, kNullKindBufUavRaw = 5, kNullKindBufUavFloat = 6;
[[nodiscard]] u8 null_kind_for(const View& view);
// The null kind of a null unordered buffer view: a raw one, a typed one of
// float channels and a typed one of unsigned channels are different nulls.
[[nodiscard]] u8 null_kind_buf_uav(const View& view);

// How a shader takes the channels of a view's format.
enum class Channels : u8 {
  Float,     // float and normalized formats (FLOAT, UNORM, SNORM, sRGB)
  Unsigned,  // UINT
  Signed,    // SINT
};
// The channel class of a view in the title's `format`. Depth formats are read
// as their colour formats and a typeless format as floats; a stencil plane is
// unsigned. None for no format, and for block-compressed, video and other
// formats no unordered or buffer view has.
[[nodiscard]] std::optional<Channels> channels(u32 format) noexcept;
// Bytes per element of a buffer view, as the console's descriptor holds them
// for indexed reads (structured: the stride; raw: 1, the index is the byte;
// typed: the format's); none if `view` is not a buffer view.
[[nodiscard]] std::optional<u32> view_stride(const View& view);
// What else the table of strides says of a typed buffer view of an integer
// format (kViewInteger, kViewSigned), OR'ed into the stride; 0 for any other view.
[[nodiscard]] u32 view_kind(const View& view);
// The format the title names for unordered view `view`: its description's,
// or the resource description's for a placed view that names none.
[[nodiscard]] std::optional<u32> unordered_format(const View& view);
// The descriptions of the null views, as dwords (view_words): the null
// unordered buffer view standing for `view` (raw unless `view` is typed; a
// typed one in R32_FLOAT where its format's channels are float or
// normalized, else R32_UINT); the null unordered texture view of the title's
// view dimension (2D if it names none) with the channel class of its
// `format`; the null 2D shader view; the null raw buffer shader view; the
// null texture shader view like the title's `words` (none if they name no
// texture dimension).
[[nodiscard]] std::array<u32, 10> null_uav_buffer_words(const View& view);
[[nodiscard]] std::array<u32, 10> null_uav_words(std::optional<u32> dimension, std::optional<u32> format) noexcept;
[[nodiscard]] std::array<u32, 10> null_view_words() noexcept;
[[nodiscard]] std::array<u32, 10> null_buffer_view_words() noexcept;
[[nodiscard]] std::optional<std::array<u32, 10>> null_like_words(const std::array<u32, 10>& words) noexcept;
// A sampler's record in a heap of views: the title's view heap lies in its
// frame allocator memory, so a slot can hold a sampler record left from
// earlier use. D3D12 allows CreateSampler only in a sampler heap; on AMD (RX
// 9070 XT) it writes over a CPU descriptor entry in a GPU-invisible heap, and
// the later copy faults. A sampler is never read through a view-heap slot, so
// it gets a null view there instead. Counted and told (`place`: where).
[[nodiscard]] bool sampler_in_views(const View& view, const char* place);

// What a slot made by `make` shows: the host resource it views, if any, and
// for a raw buffer view the bytes by which it begins before the title's view.
struct MadeView {
  Kept kept;
  u32 shift = 0;
  // An explicit view's matching null, captured while the descriptor is known.
  u8 release_kind = kNullKindOther;
};
// Makes the host descriptor for `view` at `at` (a CPU descriptor handle);
// none if it cannot. Staging can ask for the exact buffer copy used to
// make the descriptor. The output stays empty for other views.
[[nodiscard]] std::optional<MadeView> make(const View& view, usize at, BufferCopy* owner = nullptr);
// A null view of the kind `view` is, for a slot whose view the host cannot
// make. Writes to it are dropped, reads give zeros.
void null_for(const View& view, usize at);
// null_for, for a staging slot whose view ended (upstream larp #5145): the
// title object `view` names may be freed already, so whether it is a buffer is
// asked of `resource`, the host resource the slot still holds.
void null_for_retired(const View& view, usize at, ID3D12Resource* resource);
// A view that reads zeros, for slots whose view the host cannot make.
void null_view(usize at);

// A shader view of a texture the title placed in memory itself, as a view of
// the resource made for that memory (on first use); one in another format,
// of the memory of a texture the host writes, that the pair table casts, as
// a view of that texture.
[[nodiscard]] std::optional<View> placed_texture(const View& view);

// A texture view's host side, as a use asks for it.
struct TextureSide {
  // A view the title placed in another format that is a view of the texture
  // the host writes there.
  bool cast = false;
  // The texture's host copy.
  std::shared_ptr<resource::HostTexture> copy;
  // Of an unordered view of a depth texture: its colour twin.
  std::shared_ptr<resource::Twin> twin;
  // Of a shader view of a texture made for a placed view: the texture the
  // host writes in the same memory, whose texels it shows.
  std::optional<usize> alias;

  // Of `view`, a view as placed_texture leaves it (`placed`: one it gave):
  // the host copy is made if it is not yet. Empty for a view of neither kind.
  [[nodiscard]] static TextureSide of(const View& view, bool placed);
};
// What a use of a texture view finds the view to be: the view a placed one
// stands for, and that view's texture on the host.
struct TextureUse {
  std::optional<View> placed;
  TextureSide side;
};
// None for a view of a buffer and of nothing.
[[nodiscard]] std::optional<TextureUse> texture_use(const View& view);

// ---- The host heap ----

class HostHeap {
 public:
  // None with no host, or where the host makes no heap.
  [[nodiscard]] static std::unique_ptr<HostHeap> make(bool sampler, u32 count);
  ~HostHeap();
  HostHeap(const HostHeap&) = delete;
  HostHeap& operator=(const HostHeap&) = delete;

  [[nodiscard]] ID3D12DescriptorHeap* heap() const noexcept { return heap_; }
  // `n` consecutive free dynamic slots (view heaps only), taken until
  // `release`: the first's index.
  [[nodiscard]] std::optional<u32> dynamic(u32 n) const;
  // Where the `size` bytes at title address `address` lie in the heap view,
  // in units of 16 bytes, if they lie in it on 16 bytes.
  [[nodiscard]] std::optional<u32> heap_view(u64 address, u32 size, bool constants = false) const;
  // The null slot that ends the title's slots in a view heap.
  [[nodiscard]] u32 title_null() const noexcept { return dynamic_base_ - 1; }
  // The title slots this heap has host slots for.
  [[nodiscard]] u32 count() const noexcept { return count_; }
  // The GPU addresses of the tables of element strides by title slot and of
  // raw view shifts by host slot (view heaps), and their buffers (borrowed).
  [[nodiscard]] std::optional<u64> strides_gpu() const noexcept;
  [[nodiscard]] std::optional<u64> shifts_gpu() const noexcept;
  [[nodiscard]] ID3D12Resource* strides_buffer() const noexcept { return strides_.get(); }
  [[nodiscard]] ID3D12Resource* shifts_buffer() const noexcept { return shifts_ ? shifts_->buffer_.get() : nullptr; }
  // Host slot `index` now holds a view that begins `shift` bytes before the
  // console's view it was made from.
  void set_shift(u32 index, u32 shift) const noexcept;
  // Only for the final slot of a list entry held through submission.
  // Read its CPU mirror, never the write-combined upload allocation.
  [[nodiscard]] u8 held_shift(u32 index) const noexcept {
    if (!shifts_ || index >= kSlotStridesCount) return 0;
    return shifts_->held_[index].load(std::memory_order_relaxed);
  }
  // Makes host slot `index` (title slot `handle`) null again if it shows
  // `texture`, at the end of its linger. True if it did.
  bool unmake_shown(u32 index, u64 handle, ID3D12Resource* texture) const;
  // Whether title slot `index` holds a host resource for what it shows.
  [[nodiscard]] bool keeps(u32 index) const;
  // Runs `f`, a write of the record of title slot `index`, under the lock
  // every making of that slot holds over its read of the record and its
  // judgement.
  void apart(u32 index, void (*f)(void* context), void* context) const;
  // The title slots that hold buffer views.
  [[nodiscard]] std::vector<u32> buffer_slots() const;
  // The title slots whose buffer view was written, or went, since the last call.
  [[nodiscard]] std::vector<u32> buffer_changes() const;
  // The title gave title slot `index` back to its view pool.
  void buffer_slot_freed(u32 index) const;
  // Gives back `n` dynamic slots from `first` (an index `dynamic` returned).
  void release(u32 first, u32 n) const;
  // Makes slot `index` read nothing: a null view, or a plain sampler.
  void make_null(u32 index) const;
  // Makes slot `index` (a single slot of a list) from `view`, a null view if
  // the host cannot: the host resource it shows, for the list to hold.
  [[nodiscard]] Kept make_held(u32 index, const View& view) const;
  // Makes slot `index` (as make_held) a null view of the kind `view` is.
  void make_null_for(u32 index, const View& view) const;
  // Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes of
  // `buffer` from byte `offset` (a multiple of 16). False if unavailable or replaced by zeros.
  bool raw_at(u32 index, ID3D12Resource* buffer, u64 offset, u64 len) const;
  void null_raw_at(u32 index) const;
  // The same as raw unordered access views.
  void raw_uav_at(u32 index, ID3D12Resource* buffer, u64 offset, u64 len) const;
  void null_raw_uav_at(u32 index) const;
  // The shader-visible and the CPU handle of slot `index`.
  [[nodiscard]] u64 gpu_handle(u32 index) const noexcept { return gpu_ + u64{index} * u64{step_}; }
  [[nodiscard]] usize cpu(u32 index) const noexcept { return cpu_ + usize{index} * usize{step_}; }
  // Makes host slot `index` from the record the title has at `handle` again,
  // changed or not, as `by` makes it.
  void remake(u32 index, u64 handle, By by) const;
  // Makes host slot `index` from the record the title has at `handle` if it
  // changed since, and returns the view recorded there. Buffer views are
  // made only for draws, which also copy their data.
  std::optional<View> mirror_by(u32 index, u64 handle, By by) const;
  std::optional<View> mirror(u32 index, u64 handle, bool for_draw) const {
    return mirror_by(index, handle, for_draw ? By::Draw : By::Write);
  }

 private:
  struct Slot;
  HostHeap() = default;
  void fill_null(i32 kind, u32 total) const;
  void unmake(u32 index) const;
  void remember_dynamic(u32 index, u8 kind) const noexcept;
  [[nodiscard]] std::mutex& made_lock(u32 index) const noexcept;
  void note_buffer(u32 index, const View* view, bool mark_changed = true) const;
  [[nodiscard]] bool held_by_lists(u32 index) const noexcept { return index >= count_; }
  void keep(u32 index, Kept resource) const;
  void keep_shown(u32 index, ID3D12Resource* resource) const;
  std::optional<View> make_from(u32 index, u64 handle, By by, bool again) const;

  ID3D12DescriptorHeap* heap_ = nullptr;
  usize cpu_ = 0;
  // The heap's first shader-visible handle.
  u64 gpu_ = 0;
  u32 step_ = 0;
  // Slots mirroring the title's.
  u32 count_ = 0;
  // Dynamic slots from `dynamic_base_` on: kSingles in view heaps, none in sampler heaps.
  u32 dynamic_ = 0;
  // The first dynamic slot: the slot after the null slot that ends the title's.
  u32 dynamic_base_ = 0;
  bool sampler_ = false;
  // View heaps: the title memory the raw view at the first dynamic slot
  // shows, its first address and its end (both 0: no view), and under the
  // lock whether its making was tried.
  mutable std::array<std::atomic<u64>, 2> heap_view_{};
  mutable std::mutex heap_view_mu_;
  mutable bool heap_view_tried_ = false;
  mutable u32 heap_page_count_ = 0;  // Published with heap_view_[1].
  // The record (view index and generation) each slot was last made from,
  // each under the lock its slot maps to (`stripes_`), so the recording
  // threads do not all wait on one lock. A slot's lock is held by every
  // making of it from the read of the record to the end of its judgement.
  struct MadeStripe;
  Stripes stripes_{0, 0};
  std::unique_ptr<MadeStripe[]> made_locks_;
  std::unique_ptr<std::atomic<u64>[]> made_;
  // Per slot, the null descriptor kind it holds (under the same lock), so
  // buffer views written again and again skip making the same null again.
  // The tail [count_, count_ + dynamic_) records the null kind to restore on
  // release. No title pointers, descriptor copies or extra allocations per slot.
  std::unique_ptr<std::atomic<u8>[]> null_kind_;
  // The host resource each slot views, held while the slot does: shaders
  // index heaps directly, so a slot the title has not rewritten since it
  // released the resource may still be read, and a freed host resource read
  // there is a GPU page fault (the console reads stale memory).
  Slot* kept_ = nullptr;
  u32 kept_count_ = 0;
  // Where the search for free dynamic slots starts, and which are taken (by
  // lists not yet reset).
  mutable std::mutex next_mu_;
  mutable u32 next_ = 0;
  mutable std::vector<bool> taken_;
  // How many dynamic slots are free (changed under `next_mu_`).
  mutable std::atomic<u32> free_{0};
  // The shortest run that found no free slots since slots were last given
  // back (changed under `next_mu_`; the largest u32: none).
  mutable std::atomic<u32> too_long_{~u32{0}};
  // View heaps: the bytes per element of the buffer view at each title slot:
  // a buffer of kSlotStridesCount dwords, its GPU address and its mapping.
  Kept strides_;
  u64 strides_gpu_ = 0;
  u32* strides_data_ = nullptr;
  // What the table of strides holds, in memory of ours, so a write of what
  // is there already does not touch the write-combined mapping.
  std::unique_ptr<std::atomic<u32>[]> strides_held_;
  u32 strides_held_count_ = 0;
  // View heaps: the bytes by which the raw buffer view at each host slot
  // begins before the console's view it was made from.
  u64 shifts_gpu_ = 0;
  std::shared_ptr<Shifts> shifts_;
  // Title slots holding buffer views, and of those and of the slots that
  // left the set the ones written since buffer_changes last took them.
  mutable std::mutex buffers_mu_;
  mutable std::set<u32> buffers_;
  // A bit per slot, set while the slot is in `buffers_`, read with no lock:
  // views that are no buffer views skip the locks of `buffers_` and `changed_`.
  std::unique_ptr<std::atomic<u64>[]> is_buffer_;
  mutable std::mutex changed_mu_;
  mutable std::unordered_set<u32> changed_;
};

// HostSide over HostHeap: what descriptor.h's heaps reach their host heap by.
[[nodiscard]] HostSide side() noexcept;
// Makes that the host side in use.
void install() noexcept;

namespace detail {
// Tests: the UAV null reconstructed from a dynamic slot's release kind.
[[nodiscard]] std::optional<std::array<u32, 10>> released_uav_words(const std::array<u32, 10>& desc);
// Tests: the limit is probed again, and the heaps' ranges forgotten.
void reset() noexcept;
}  // namespace detail

}  // namespace larp::gpu::descriptor::host
