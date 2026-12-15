// Descriptor heaps: zeroed memory, with handles that are plain addresses (CPU
// and GPU alike, as on the console). Port of larp-gpu descriptor.rs; how a
// record names its view is gpu/descriptor_record.h.
//
// Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
// image and sampler descriptors, so a title that copies descriptors itself
// moves whole ones. Render target and depth views are ours alone; 128 bytes
// leaves room for whatever stride a title assumes.
//
// Shader-visible view and sampler heaps get a host heap with the same
// descriptor order when a draw first uses them; the host heap
// (descriptor/host.rs) is reached through HostSide, and what the module asks
// of parts not ported yet (texevents, mips' view writer, tablefill, the
// shader translator's view limits) through DescriptorHooks.
//
// Not ported: what the Rust builds only with its `diagnostics` feature (the
// counts and lines of the report, `named`, `views_kept`), and Tracy's zones.
#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <compare>
#include <optional>
#include <span>
#include <variant>
#include <vector>

#include "larp/gpu/descriptor_record.h"
#include "larp/gpu/object.h"
#include "larp/gpu/pageable.h"

struct ID3D12Resource;

namespace larp::gpu::descriptor {

using object::Hresult;
using object::Iid;
using object::This;

inline constexpr std::array<Iid, 4> kHeapIids = {
    object::guid(0x8efb471d, 0x616c, 0x4f49, {0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51}),
    kPageableIids[0],
    kPageableIids[1],
    kPageableIids[2],
};

// Heap types, and the flag of a heap shaders read.
inline constexpr u32 kViews = 0, kSamplers = 1, kTargets = 2, kDepth = 3;
inline constexpr u32 kShaderVisible = 1;

struct HeapDesc {
  u32 kind;
  u32 count;
  u32 flags;
  u32 nodes;
};
// Newer titles pass the description followed by memory of their own for the
// descriptors: an address and its size in bytes, or a null address to have
// the heap allocate (inferred from the title's call sites; older titles pass
// the plain description).
struct Placement {
  u64 address;
  u64 size;
};

// Bytes per descriptor, by heap type (views, samplers, render targets, depth).
[[nodiscard]] constexpr std::optional<u32> increment(u32 kind) noexcept {
  constexpr u32 kSizes[4] = {32, 16, 128, 128};
  return kind < 4 ? std::optional<u32>(kSizes[kind]) : std::nullopt;
}

// ---- Views ----

// A shader view or sampler as the title described it (descriptions in the
// host's layout, kept as words), for the host to build its own from.
// Constant buffer: GPU address and size.
struct Constant {
  u64 address = 0;
  u32 size = 0;
  friend auto operator<=>(const Constant&, const Constant&) = default;
};
// Shader resource: resource, description (none: the resource's own).
struct Shader {
  usize resource = 0;
  std::optional<std::array<u32, 10>> desc;
  friend auto operator<=>(const Shader&, const Shader&) = default;
};
// Unordered access: resource, counter resource, description.
struct Unordered {
  usize resource = 0;
  usize counter = 0;
  std::optional<std::array<u32, 10>> desc;
  friend auto operator<=>(const Unordered&, const Unordered&) = default;
};
struct Sampler {
  std::array<u32, 13> desc{};
  friend auto operator<=>(const Sampler&, const Sampler&) = default;
};
// The console's own sampler description: flags, filters per axis, addressing,
// LOD and anisotropy settings, border color, then console-only tuning words.
struct ConsoleSampler {
  std::array<u32, 27> desc{};
  friend auto operator<=>(const ConsoleSampler&, const ConsoleSampler&) = default;
};
// A view of memory without a resource object: whether it is unordered access,
// the resource description, then the view's (the plain one followed by the
// memory address and console fields).
struct Placed {
  bool unordered = false;
  std::array<u32, 14> resource{};
  std::array<u32, 16> desc{};
  friend auto operator<=>(const Placed&, const Placed&) = default;
};
using View = std::variant<Constant, Shader, Unordered, Sampler, ConsoleSampler, Placed>;

// Whether the view reads buffer memory (constant buffers, buffer views of
// resources or of memory): such views get host slots only for draws. So does
// an unordered-access view of a texture the title placed, which gets no host
// view on any path.
[[nodiscard]] bool is_buffer(const View& view);
// The resource objects the view names (0: none).
[[nodiscard]] std::array<usize, 2> resources(const View& view) noexcept;
// The title address of the top level a structure view (a shader view of
// dimension 11) names: description words 4 and 5.
[[nodiscard]] std::optional<u64> structure_address(const View& view) noexcept;

// mips.rs's handle codec, as far as a record needs it: a mip handle has bit
// 62 set, and a record carries its low 40 bits (index 24, generation 16).
inline constexpr u64 kMipHandle = u64{1} << 62;
inline constexpr u32 kMipRecordBits = 40;
static_assert(kMipRecordBits == kPlacedAddressBits);
[[nodiscard]] constexpr bool mip_is_handle(u64 value) noexcept { return (value & kMipHandle) != 0; }
[[nodiscard]] constexpr u64 mip_to_record(u64 value) noexcept {
  constexpr u64 kRecordMask = (u64{1} << kMipRecordBits) - 1;
  const bool handle = mip_is_handle(value) && (value & ~(kMipHandle | kRecordMask)) == 0;
  return handle ? value & kRecordMask : value & ((u64{1} << 24) - 1);
}
[[nodiscard]] constexpr u64 mip_from_record(u64 bits) noexcept {
  return kMipHandle | (bits & ((u64{1} << kMipRecordBits) - 1));
}

// ---- The host side ----

namespace host {
// The host heap behind a shader-visible heap of the title's (descriptor/host.rs).
class HostHeap;
// Who makes a title slot's host slot.
enum class By : u8 {
  Write,     // the title's write of the slot's record, on the thread that writes
  Draw,      // a draw that reads the slot through a table, or a pass for one
  Drain,     // a submission's drain, after the fills it sends ahead of its lists
  HeapPass,  // draw::heap_buffers' pass, which already drains buffer_changes
};
}  // namespace host

// What the heaps and records ask of a host heap: HostHeap's methods, by name.
// Null `make`: no host heap is made (as with no host device).
struct HostSide {
  host::HostHeap* (*make)(bool sampler, u32 count) = nullptr;  // HostHeap::new (null: none)
  void (*drop)(host::HostHeap* heap) = nullptr;
  void (*mirror_by)(const host::HostHeap* heap, u32 index, u64 handle, host::By by) = nullptr;
  void (*remake)(const host::HostHeap* heap, u32 index, u64 handle, host::By by) = nullptr;
  bool (*unmake_shown)(const host::HostHeap* heap, u32 index, u64 handle, ID3D12Resource* texture) = nullptr;
  bool (*keeps)(const host::HostHeap* heap, u32 index) = nullptr;
  void (*release)(const host::HostHeap* heap, u32 first, u32 n) = nullptr;
  void (*buffer_slot_freed)(const host::HostHeap* heap, u32 index) = nullptr;
  // HostHeap::apart: runs f(context) under the lock every making of slot
  // `index` holds.
  void (*apart)(const host::HostHeap* heap, u32 index, void (*f)(void* context), void* context) = nullptr;
};
// Set at start-up or by tests, with no heap alive that has a host heap.
void set_host_side(const HostSide& side) noexcept;
[[nodiscard]] const HostSide& host_side() noexcept;

// Each is named for the Rust function it stands for; null: the part is not there.
struct DescriptorHooks {
  // texevents.rs
  void (*texevents_slot_freed)(u64 handle) = nullptr;
  bool (*texevents_takes)(const View& view) = nullptr;
  void (*texevents_placed)(const View& view) = nullptr;
  void (*texevents_left)(const View& view) = nullptr;
  void (*texevents_slot_writing)(u64 handle, u64 key) = nullptr;
  void (*texevents_slot_written)(u64 handle) = nullptr;
  // mips.rs: view_of(resource, desc, slot, via_device)
  void (*mips_view_of)(const std::array<u32, 14>& resource, const std::array<u32, 16>& desc, u64 slot,
                       bool via_device) = nullptr;
  // tablefill.rs
  void (*tablefill_written)(u64 dst, u64 len) = nullptr;
  // descriptor/stage.rs: carry (null: five zero words) and forgot.
  std::array<u32, 5> (*stage_carry)(const View& view, u32 i, u32 generation) = nullptr;
  void (*stage_forgot)(u32 i, u32 generation) = nullptr;
  // draw.rs and memory.rs: forget_heap(host), their caches keyed by a host
  // heap's address, told as the title heap that has it is dropped.
  void (*draw_forget_heap)(const host::HostHeap* heap) = nullptr;
  void (*memory_forget_heap)(const host::HostHeap* heap) = nullptr;
  // larp_shader::emit's view limits (null: kept here).
  void (*emit_set_view_heap_limit)(u32 null_slot) = nullptr;
  u32 (*emit_view_heap_limit)() = nullptr;
  void (*emit_set_view_title_limit)(u32 null_slot) = nullptr;
  u32 (*emit_view_title_limit)() = nullptr;
};
void set_descriptor_hooks(const DescriptorHooks& hooks) noexcept;
[[nodiscard]] const DescriptorHooks& descriptor_hooks() noexcept;

// The translator's two clamps (larp_shader::emit::view_heap_limit and
// view_title_limit), through the hooks, or kept here with none.
void set_view_heap_limit(u32 null_slot) noexcept;
[[nodiscard]] u32 view_heap_limit() noexcept;
void set_view_title_limit(u32 null_slot) noexcept;
[[nodiscard]] u32 view_title_limit() noexcept;
// Where the title's slots end in a host view heap of `size` slots whose last
// one is null (descriptor/host.rs's title_end).
[[nodiscard]] u32 title_end(u32 size) noexcept;
// Offline translation as on a host whose view heap ends in the null slot
// `null_slot`: the translator gets the two clamps the game sets from its heap.
void translate_as_host(u32 null_slot) noexcept;

// ---- Heaps ----

class Heap;
[[nodiscard]] const Heap& heap_of(This self) noexcept;
// Whether this is a sampler heap.
[[nodiscard]] bool samplers(const Heap& heap) noexcept;
// The first descriptor: in the heap's memory, or in the title's own.
[[nodiscard]] u64 start_of(const Heap& heap) noexcept;
// The host heap, made on first use from what the title wrote so far. Made
// late because a host view heap the size of the title's costs over 100 MB of
// commit, which its boot needs for its page pool.
[[nodiscard]] const host::HostHeap* host_heap(const Heap& heap);
// The handle of descriptor `index` of this heap.
[[nodiscard]] std::optional<u64> handle_of(const Heap& heap, u32 index) noexcept;
// The descriptor index of `handle` in this heap, if it lies in it.
[[nodiscard]] std::optional<u32> index_of(const Heap& heap, u64 handle) noexcept;
// The handle past this heap's last descriptor (its start for a kind with no step).
[[nodiscard]] u64 end_of(const Heap& heap) noexcept;

// Device methods.
Hresult create_heap(This device, const HeapDesc* desc, const Iid* iid, This* out);
u32 increment_size(This device, u32 kind);
void create_rtv(This device, This resource, const std::array<u32, 6>* desc, u64 handle);
void create_dsv(This device, This resource, const std::array<u32, 6>* desc, u64 handle);
void create_cbv(This device, const std::array<u32, 4>* desc, u64 handle);
void create_srv(This device, This resource, const std::array<u32, 10>* desc, u64 handle);
void create_uav(This device, This resource, This counter, const std::array<u32, 10>* desc, u64 handle);
// Device methods 0x230 and 0x238: shader resource and unordered access views
// of memory the title placed itself, (resource desc, view desc, handle).
void create_placed_srv(This device, const std::array<u32, 14>* resource, const std::array<u32, 16>* desc, u64 handle);
void create_placed_uav(This device, const std::array<u32, 14>* resource, const std::array<u32, 16>* desc, u64 handle);
void create_sampler(This device, const std::array<u32, 13>* desc, u64 handle);
void create_sampler_x(This device, const std::array<u32, 27>* desc, u64 handle);  // 0x1e8
// `count` descriptors of `kind` from `src` to `dst`.
void copy_simple(This device, u32 count, u64 dst, u64 src, u32 kind);
// Ranges of descriptors (start and count each) gathered from the sources and
// scattered to the destinations, in order.
void copy(This device, u32 dst_ranges, const u64* dst_starts, const u32* dst_sizes, u32 src_ranges,
          const u64* src_starts, const u32* src_sizes, u32 kind);

// ---- Render target and depth views ----

// What our render target views hold: the resource and the view description,
// turned into a host view when a command uses them.
struct RtvRecord {
  u32 tag;
  u32 described;
  This resource;
  std::array<u32, 6> desc;

  // The description words for a host view (D3D12_RENDER_TARGET_VIEW_DESC's
  // layout, 24 bytes), the format as the host has it. Without a description,
  // a typeless host copy gets a 2D view in the title's format, which the host
  // needs spelled out; none: the host's own.
  [[nodiscard]] std::optional<std::array<u32, 6>> target_words() const;
  // The same for a depth view (D3D12_DEPTH_STENCIL_VIEW_DESC's layout).
  [[nodiscard]] std::optional<std::array<u32, 6>> depth_words() const;
};
static_assert(sizeof(RtvRecord) <= 112);
// The view recorded at `handle`, if one is.
[[nodiscard]] std::optional<RtvRecord> rtv_record(u64 handle) noexcept;
// The depth view recorded at `handle`, if one is.
[[nodiscard]] std::optional<RtvRecord> dsv_record(u64 handle) noexcept;

// ---- Records of views ----

inline constexpr u32 kViewTag = 0x4549'5676;  // "vVIE"

// The view recorded at `handle`, if one is (and its resource is alive).
[[nodiscard]] std::optional<View> view(u64 handle);
// The view the record words `i` and `generation` name: the one they hold
// whole, or the view of entry `i` if `generation` is still its own.
[[nodiscard]] std::optional<View> view_at(u32 i, u32 generation);
// The table entry the record at `handle` names, if it names one: a view of a
// resource object, which that resource's release ends (forget).
[[nodiscard]] std::optional<u32> entry_at(u64 handle);
// The address in the record words, if they name a view of placed memory whole.
[[nodiscard]] std::optional<u64> placed_address(u32 i, u32 generation) noexcept;

// A view's record as it lies in its 32-byte slot: the words `i` and
// `generation`, and the five after them (stage.rs's carry; zero for a view
// that carries nothing). The title's table fill and its device calls copy a
// slot's 32 bytes whole; bytes 12 to 32 are the layer's alone.
struct Record {
  u32 i;
  u32 generation;
  std::array<u32, 5> carried;
};
// The record at `handle` (a slot of a view heap), if it names a view that is
// no constant buffer view: what a staged view is found by.
[[nodiscard]] std::optional<Record> staged_record(u64 handle);
[[nodiscard]] inline std::optional<Record> staged_record_from(std::span<const u32, 8> words) noexcept {
  if (words[0] != kViewTag || kind_of(words[2]) == kConstant) return std::nullopt;
  return Record{words[1], words[2], {words[3], words[4], words[5], words[6], words[7]}};
}
[[nodiscard]] std::array<u64, 4> capture_slot(u64 handle) noexcept;
[[nodiscard]] std::optional<View> view_from(std::span<const u32, 8> words);

// Draw lists keep each record as four 64-bit words for comparison.
[[nodiscard]] inline std::array<u32, 8> record_words(const std::array<u64, 4>& record) noexcept {
  return std::bit_cast<std::array<u32, 8>>(record);
}

// A write of the record at a handle under way: readers of its stripe read
// again until the guard goes. Holds no lock; nothing is to be waited for
// while one is held.
class Writing {
 public:
  explicit Writing(u64 handle) noexcept;
  ~Writing();
  Writing(const Writing&) = delete;
  Writing& operator=(const Writing&) = delete;

 private:
  std::atomic<u64>* stripe_;
};
// The first `n` words (at most 8) of the record at `handle` (3: tag, index,
// generation; 8: a view's whole record), never parts of two writes.
void read_record(u64 handle, std::span<u32> words) noexcept;

// The record of `view`, a view of a mip handle (mips.rs), written at the
// title slot `handle`, as a texture event's.
void write_mip_view(u64 handle, const View& view);

// ---- Slots and host slots ----

// Makes the host slot for the record at `handle` now, inside a submission's
// drain, or as slotfree gives a freed slot back to the title's pool.
void mirror_now(u64 handle);
// The title is about to give the view slot at `handle` back to its pool of
// single views: what the slot showed of the texture registry is over.
void view_slot_freeing(u64 handle);
// The title gave the view slot at `handle` back to its pool, and the first
// word of the slot's record was cleared for it: what keeps what a slot
// holding a buffer view reads is told the slot changed.
void view_slot_freed(u64 handle);
// slotfree is about to give the view slot at `handle` back to the title's
// pool: a host slot that still holds a host resource is made from its record,
// which names no view (null), and lets the resource go.
void view_slot_returning(u64 handle);
// Makes the host slot for the record at `handle` again, whatever it was made from.
void remake(u64 handle, host::By by);
// The title address of the top level that the structure view at `handle`
// names, if a shader-visible heap holds one there.
[[nodiscard]] std::optional<u64> structure_view_at(u64 handle);
// Makes the host slot behind `handle` null if it shows `texture`, a texture
// whose memory the title released, at the end of the slot's linger. True if it did.
bool unmake_shown(u64 handle, ID3D12Resource* texture);
// A list can outlive both the heap and a reallocation at the same address.
// Cache and release its dynamic slots by this identity, never by address.
[[nodiscard]] usize heap_key(const Heap& heap) noexcept;
void release_dynamic(usize key, u32 first, u32 n);

// ---- Slots waiting for a texture's host copy ----

// A slot made inside a submission's drain holds a view of `resource`, a
// texture the title fills and has stated written, which has no host copy: the
// next submission makes the copy, then the slot.
void stated_late(usize resource);
// Whether slots wait for the host copy of texture `resource`.
[[nodiscard]] bool waits(usize resource);
// Title texture `resource` was given its host copy (called under that
// texture's own lock: nothing else is locked here).
void texture_made(usize resource);
// The slot at `handle` was written with a view of texture `resource`, which
// has no host copy: it waits for one.
void wait_for(usize resource, u64 handle);
// The texture object `view` is of, if that texture has no host copy yet.
[[nodiscard]] std::optional<usize> waiting_texture(const View& view);
// Makes the host slots that waited for a texture's host copy, for the
// textures made since the last call. Called before a submission runs.
void make_waiting();
// The title released `resource`: the views naming it go stale.
void forget(usize resource);
// How many table entries releases have ended so far.
[[nodiscard]] u64 ended_count() noexcept;
// The table entries whose views releases ended with counts in (after, upto];
// none if the log no longer has them all.
[[nodiscard]] std::optional<std::vector<u32>> ended_in(u64 after, u64 upto);

// Puts the module into ResourceHooks (texture_made, waits, forget) and
// ListHooks (the target and depth records).
void install() noexcept;

namespace detail {
// The shader-visible heap holding `handle`, and the descriptor's index.
struct Slot {
  const Heap* heap;
  u32 index;
};
[[nodiscard]] std::optional<Slot> shader_slot(u64 handle) noexcept;
// Tests: forgets every view, waiting slot and ended entry (no heap alive).
void reset() noexcept;
// Tests: the record words of `view` as a table entry, keeping at most `cap`
// entries of views without a resource (0: all).
[[nodiscard]] Words entry_kept(const View& view, usize cap);
}  // namespace detail

}  // namespace larp::gpu::descriptor
