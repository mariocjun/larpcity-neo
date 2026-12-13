// Textures driven by the title's events: placed views, and texture objects
// the title fills (port of larp-gpu texevents.rs, in parts).
//
// A texture the title places in memory and views with device method 0x230
// changes only at an event of the title's: the view's creation, its rewrite
// with another first level, and the release of its memory. The registry of
// those textures, their uploads, the holds of slots and the objects the title
// fills are texevents.rs's; this header has, so far, the part with no host
// and no registry:
//
// - the shape of a texture of one description from one first level (how its
//   levels go from title memory to the host: `Shape`, `shape`, `handle_shape`,
//   texevents.rs's make_shape and runs), without the host's footprints;
// - `takes`: whether a view is the registry's;
// - the comparisons a slot's hold is decided by (`same_texture`,
//   `same_but_place`) and the move of a view's levels to a host texture that
//   starts at another level (`from_level`);
// - the runs of several textures at one address as one list, their hash, and
//   the size classes of the report.
//
// and the registry with what hangs on it: the host textures (`Hosted`), the
// entries by address (`placed`, `lookup`, the releases, a mip handle's
// entries), what each title slot shows and the holds of slots (`hold`, `due`,
// `linger`, the freed slots), and the uploads with their queue and the drain's
// `take`. The release is built without the `diagnostics` feature: its counts,
// the check and the doubts are not here.
//
// Then the texture objects the title fills: an object's memory goes to its
// host copy at the title's statements (an unmap of a lock that may write, a
// video plane written back, the making of a host copy the title stated
// before), queued for the drain as `ObjectUpload`s.
//
// The report (diagnostics builds' lines) is not here.
#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/formats/texture.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/object.h"
#include "larp/gpu/resource.h"

struct ID3D12Device;
struct ID3D12Resource;

namespace larp::gpu::texevents {

// The most upload bytes that wait for a submission; past it an event's bytes
// are read and detiled at the drain instead.
inline constexpr u64 kBound = u64{256} << 20;
// Upload memory is cut from buffers of this size; a request over kOwnUpload
// gets a buffer of its own.
inline constexpr u64 kArena = u64{32} << 20;
inline constexpr u64 kOwnUpload = u64{8} << 20;
// D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT.
inline constexpr u64 kPlacement = 512;
// The host's shader-read state for textures (pixel and non-pixel shader
// resource).
inline constexpr u32 kShaderRead = 0x80 | 0x40;

// How an event found the registry: no entry at its address, the same
// description with another first level, another description, the same
// description and first level; and the kind of a host texture made for a
// mip handle in the registry's counts (no event's kind is kAgain).
inline constexpr usize kNew = 0, kLevels = 1, kOther = 2, kAgain = 3, kMipHandle = 3;

// D3D12_PLACED_SUBRESOURCE_FOOTPRINT, in its layout.
struct PlacedFootprint {
  u64 offset = 0;
  u32 format = 0;
  u32 width = 0;
  u32 height = 0;
  u32 depth = 0;
  u32 row_pitch = 0;
};

// A counted reference to a host resource (null: none).
class ResourceRef {
 public:
  ResourceRef() noexcept = default;
  // Takes the caller's reference.
  static ResourceRef adopt(ID3D12Resource* resource) noexcept;
  // A reference of its own to a borrowed resource.
  static ResourceRef share(ID3D12Resource* resource) noexcept;
  ResourceRef(const ResourceRef& other) noexcept;
  ResourceRef(ResourceRef&& other) noexcept : p_(other.p_) { other.p_ = nullptr; }
  ResourceRef& operator=(ResourceRef other) noexcept {
    std::swap(p_, other.p_);
    return *this;
  }
  ~ResourceRef();
  [[nodiscard]] ID3D12Resource* get() const noexcept { return p_; }
  // Hands the reference to the caller.
  [[nodiscard]] ID3D12Resource* take() noexcept {
    ID3D12Resource* const p = p_;
    p_ = nullptr;
    return p;
  }
  explicit operator bool() const noexcept { return p_ != nullptr; }

 private:
  ID3D12Resource* p_ = nullptr;
};

namespace detail {
// One host subresource of an upload (texture.rs's Part): the title's level
// and slice, where it goes in the upload memory, and its rows.
struct Part {
  u32 mip = 0;
  u32 slice = 0;
  PlacedFootprint footprint;
  u32 rows = 0;
};
// Where the levels a shape uploads go: the parts, the host subresource of
// each, and the bytes of upload memory they take together.
struct Footprints {
  std::vector<Part> parts;
  std::vector<u32> subresources;
  u64 total = 0;
};
struct FootprintsCell {
  std::once_flag once;
  std::atomic<bool> asked{false};
  std::optional<Footprints> value;
};
}  // namespace detail

// How the levels of a texture of one description, from one first level, go
// from title memory to the host.
struct Shape {
  // The console layout of the full description, plane 0.
  tex::Layout layout;
  // The title level that is the host texture's level 0.
  u32 base = 0;
  // The first title level uploaded: the view's first level, or 0 where the
  // layout does not put the levels from it at the start.
  u32 held = 0;
  // The host texture's levels.
  u32 levels = 0;
  // The bytes from the address that hold the uploaded levels: what the
  // detiling is handed.
  usize size = 0;
  // The pieces of those bytes read from title memory, (offset, length): one
  // run from 0. The rest of the `size` bytes is not read.
  std::vector<std::pair<u64, u64>> runs;
  // The bytes of the levels shown: the entry's range.
  u64 len = 0;
  // The host texture's description (the title's from `base` on).
  resource::Words desc{};
  // Where each level goes in an upload, worked out at the first ask
  // (Shape::footprints in the Rust).
  std::shared_ptr<detail::FootprintsCell> footprints_cell;

  // Whether the levels it shows, at `start`, meet [from, to).
  [[nodiscard]] bool meets(u64 start, u64 from, u64 to) const noexcept;
  // The footprints of the levels uploaded, in a host texture of description
  // `host` (D3D12_RESOURCE_DESC's layout); null: no host.
  [[nodiscard]] const detail::Footprints* footprints(const resource::ResourceDesc& host) const;
  // The footprints if they were worked out.
  [[nodiscard]] const detail::Footprints* footprints_made() const noexcept;
};

// Who needed a registry texture first and so made it.
enum class Maker : u8 { Thread = 0, Drain = 1, Slot = 2 };

// A host texture of the registry. The event that makes it only describes it;
// the texture itself is made by the first that needs it (texture()): the
// texture thread before it reads the bytes, the drain that sends the upload,
// or a bind or copy that makes a slot showing it.
class Hosted {
 public:
  // For the levels of a mip handle's `shape` (mips.rs): described, not made
  // yet. Null: the description is no texture's, or there is no host.
  [[nodiscard]] static std::shared_ptr<Hosted> for_handle(const Shape& shape);
  // For a loaded handle's texture: as for_handle, resting in the shader-read
  // and copy-source states together.
  [[nodiscard]] static std::shared_ptr<Hosted> for_loaded(const Shape& shape);
  // (The registry's own: `kind` is the event's, or kMipHandle.)
  [[nodiscard]] static std::shared_ptr<Hosted> make(const Shape& shape, usize kind);
  ~Hosted();
  Hosted(const Hosted&) = delete;
  Hosted& operator=(const Hosted&) = delete;

  // The state each drain leaves it in.
  [[nodiscard]] u32 rest() const noexcept { return rest_; }
  // The host's description of it (D3D12_RESOURCE_DESC's layout).
  [[nodiscard]] const resource::ResourceDesc& desc() const noexcept { return desc_; }
  // A drain moved it to the shader-read state, ahead of a submission that is
  // not yet the one readers may rely on.
  void drained() noexcept { ready_.store(true, std::memory_order_relaxed); }
  // The texture (borrowed), made now if none needed it before. Null: the
  // host had no memory for it, and has none at any later ask.
  [[nodiscard]] ID3D12Resource* texture(Maker by);
  // The texture if it was made, and its bytes on the card.
  [[nodiscard]] ID3D12Resource* made() const noexcept;
  [[nodiscard]] std::optional<u64> bytes() const noexcept;
  // The host had no memory for it (it never will).
  [[nodiscard]] bool unmade() const noexcept { return state_.load(std::memory_order_acquire) == 1; }
  // Whether it has had a drain (it is in the shader-read state).
  [[nodiscard]] bool ready() const noexcept { return ready_.load(std::memory_order_relaxed); }
  // Its drain is recorded: its copy went ahead of submission `number`'s
  // lists (the first such number is kept).
  void set_sent(u64 number) noexcept;

  // --- the registry's ---
  // An entry of the registry holds it from now on; an entry that held it
  // left (it has left with the last).
  void enter() noexcept;
  void leave() noexcept;
  [[nodiscard]] bool has_left() const noexcept { return left_.load(std::memory_order_relaxed); }
  [[nodiscard]] u64 sent() const noexcept { return sent_.load(std::memory_order_relaxed); }
  // Whether every list that runs after a write of a slot now is ordered
  // after its first copy.
  [[nodiscard]] bool copied_before_any_reader() const noexcept;
  // Pool heap identifier (texheap::heap_of) once made; 0: own heap or unmade.
  [[nodiscard]] u64 heap() const noexcept { return heap_.load(std::memory_order_relaxed); }
  // First drain copy is behind every list and no further copies into it wait.
  [[nodiscard]] bool settled() const noexcept {
    return copied_before_any_reader() && queued.load(std::memory_order_relaxed) == 0;
  }
  // Relocated copy placed in a denser pool heap (`texture` in COPY_DEST, `bytes`
  // on card): same description and resting state, already made.
  [[nodiscard]] std::shared_ptr<Hosted> moved(ID3D12Resource* texture, u64 bytes) const;
  // Copies into it queued and not drained yet.
  std::atomic<u32> queued{0};

 private:
  Hosted() = default;
  resource::ResourceDesc desc_{};
  resource::Words title_{};
  std::once_flag once_;
  // 0: not asked; 1: the host had no memory; 2: made.
  std::atomic<u32> state_{0};
  ID3D12Resource* texture_ = nullptr;
  u64 bytes_ = 0;
  usize kind_ = 0;
  std::atomic<bool> ready_{false};
  std::atomic<u64> sent_{0};
  std::atomic<bool> left_{false};
  std::atomic<u32> entries_{0};
  u32 rest_ = kShaderRead;
  std::atomic<u64> heap_{0};
};

// Why a view has no texture of the registry.
enum class Miss : u8 {
  // No entry at its address.
  NoEntry,
  // Another description at its address, or no placed texture view.
  Other,
  // The view names no memory (address 0).
  NoMemory,
  // A mip handle with no texture yet: its creation view.
  Creation,
};

// What lookup found: the host texture and the view's words for it, or why
// there is none.
struct Found {
  std::shared_ptr<Hosted> hosted;
  std::array<u32, 10> words{};
  Miss miss = Miss::Other;
  [[nodiscard]] bool ok() const noexcept { return hosted != nullptr; }
};

// What the slot showed when it was made (Making's class).
inline constexpr usize kShowedSame = 0, kShowedNothing = 1, kShowedCopied = 2, kShowedOther = 3, kShowedInPlace = 4,
                       kShowedMoved = 5;

// A slot about to be made: what it showed, and whether a list sent before
// the new texture's copy can read it (true: none is running).
struct Making {
  usize showed = 0;
  std::optional<bool> early;
};

// What hold decides: the host slot keeps what it shows, or is made of
// `found` (`making`: none where the record has no texture of the registry).
struct Hold {
  bool keep = false;
  std::optional<Making> making;
  Found found;
};

// A piece of upload memory: the buffer, the offset in it and its mapping.
struct Cut {
  ResourceRef buffer;
  u64 offset = 0;
  u8* data = nullptr;
};

// One upload of a drain: the texture, and where its levels' bytes are (none:
// not read, dropped, or not detiled).
struct Upload {
  std::shared_ptr<Hosted> hosted;
  // The upload buffer (borrowed), or null.
  [[nodiscard]] ID3D12Resource* buffer() const noexcept { return from.get(); }
  // The copies: each host subresource and its footprint in the buffer.
  [[nodiscard]] std::optional<std::vector<std::pair<u32, PlacedFootprint>>> copies() const;

  ResourceRef from;
  u64 offset = 0;
  std::shared_ptr<const Shape> shape;
};

// What a submission's drain takes: the slots to unbind with the textures
// they showed, the uploads in event order, and the title slots to make.
struct Drained {
  std::vector<std::pair<u64, std::shared_ptr<Hosted>>> unbind;
  std::vector<Upload> uploads;
  std::vector<u64> mirrors;
};

// ---- Events ----

// The title wrote `view` (device 0x230): its texture enters the registry, at
// the levels the view shows, and its bytes are queued for the next drain.
void placed(const descriptor::View& view);
// The title slot at `handle` is being written by a texture event with the
// record `key`; it was written: the drain makes its host slot.
void slot_writing(u64 handle, u64 key);
void slot_written(u64 handle);
// A view the registry does not take was written (counted only).
void left(const descriptor::View& view);
// The title released [start, start + len); its memory was unmapped.
void released(usize start, usize len);
void unmapped(usize at, usize len);
// The layer wrote [at, at + len) of title memory itself: the entries there
// are uploaded again.
void ours(usize at, usize len);

// ---- Lookups and slots ----

// The textures the title placed in [base, base + len), for the line of the allocator whose arena that is: how
// many, the bytes their levels take there, and the bytes of the 4 KiB pages that lie wholly inside them, textures
// that touch taken as one run.
struct PlacedIn {
  u64 textures = 0, bytes = 0, pages = 0;
};
[[nodiscard]] PlacedIn placed_in(u64 base, u64 len);

// Whether the texture `view` shows has had a drain; none: no entry for it.
[[nodiscard]] std::optional<bool> peek_ready(const descriptor::View& view);
[[nodiscard]] Found lookup(const descriptor::View& view);
// The title slot at `handle` was not made of the texture hold judged; it
// shows no texture of the registry (and is not held); it is not held.
void unshown(u64 handle);
void not_shown(u64 handle);
void not_held(u64 handle);
// A slot was made as hold said (counted only).
void slot_made(const Making& making);
// Whether the host slot of the title slot at `handle`, about to be made from
// the record `key` naming `view`, keeps showing what it shows instead.
[[nodiscard]] Hold hold(u64 handle, u64 key, const descriptor::View& view, bool for_draw);
// The held slots whose texture's copy now runs before every list that can
// read them, or whose texture left the registry, marked due.
[[nodiscard]] std::vector<u64> due();
// The slot at `handle` shows `hosted`, whose memory the title released, until
// submission `number` has finished; those whose time is over at `finished`.
void linger(u64 handle, std::shared_ptr<Hosted> hosted, u64 number);
[[nodiscard]] std::vector<std::pair<u64, std::shared_ptr<Hosted>>> lingered(u64 finished);
[[nodiscard]] bool linger_over(u64 handle);
void record_as_made(u64 handle);
void tried(u64 handle);
void flips_took(u64 us);
// The title freed the view slot at `handle`; the slot goes back to the
// title's pool; whether the freed slot keeps what it showed.
void slot_freed(u64 handle);
void slot_returning(u64 handle);
[[nodiscard]] bool freed_held(u64 handle, const descriptor::View* view, bool for_draw);
// A slot was made null (counted only).
void nulled();

// ---- Mip handles (mips.rs) ----

void handle_released(u64 handle);
// The handle's texture is `hosted` from now on (behind the entry while no
// drain has sent it); a drain sent its copies.
void handle_shows(u64 handle, const resource::Words& key, u32 first, std::shared_ptr<const Shape> shape,
                  std::shared_ptr<Hosted> hosted);
void handle_sent(u64 handle, const std::shared_ptr<Hosted>& hosted);
// The title slots whose host slot shows the texture at `address`.
[[nodiscard]] std::vector<u64> slots_showing(u64 address);

// ---- Texture objects the title fills ----

// An upload of a texture object's memory into its host copy: the copies are
// each host subresource and its footprint in the buffer.
struct ObjectUpload {
  std::shared_ptr<resource::HostTexture> host;
  ResourceRef buffer;
  std::vector<std::pair<u32, PlacedFootprint>> copies;
};

// The lock mode of the unlock the calling thread is in (the title's lock
// call, the hle's): none outside one. Mode 1 is a read lock.
void unlocking(std::optional<u8> mode);
// resource.rs's events of a texture object.
void object_created(object::This resource, resource::Creation kind);
void object_released(object::This resource);
void object_mapped(object::This resource);
void object_unmapped(object::This resource);
// Its host copy was made: filled now if the title stated its memory before.
void object_made(object::This resource, const std::shared_ptr<resource::HostTexture>& host);
// Whether the title stated the object's memory (its host copy is made at
// the statement, not at a use).
[[nodiscard]] bool object_told(object::This resource);
// The video player wrote planes back: `planes` are (plane, address in the
// player's window), `bound` gives the address the title's textures are at
// (streamed.rs's Windows::bound).
void video_written(const std::function<usize(usize)>& bound, usize player, u32 set,
                   std::span<const std::pair<u32, usize>> planes);
// Why a video write-back was skipped (counted only).
enum class VideoSkip : u8 { NoTextures, NotPlaying, SetIndex };
void video_skipped(VideoSkip why);
// The object uploads that wait for a submission.
[[nodiscard]] std::vector<ObjectUpload> take_objects();

// Fills the hooks of the modules that call into this one: ResourceHooks'
// texevents_object_*, DescriptorHooks' texevents_* and the host slots'
// HostHooks' texevents_*.
void install();

// ---- The drain ----

// `len` bytes of the queue's upload memory.
[[nodiscard]] std::optional<Cut> upload_memory(u64 len);
// What waits for a submission; none: nothing.
[[nodiscard]] std::optional<Drained> take();
[[nodiscard]] constexpr u32 shader_read() noexcept { return kShaderRead; }

// Whether `view` is the registry's: a shader view of a texture placed in
// memory where no texture object lies, or of a mip handle.
[[nodiscard]] bool takes(const descriptor::View& view);

// The shape of a texture of description `key` whose view shows the levels
// from `first` on, kept by key, first level and whether the texture is a mip
// handle's; null: the layout library does not know the description.
[[nodiscard]] std::shared_ptr<const Shape> shape(const resource::Words& key, u32 first, bool handle);
// The shape of a mip handle's texture of description `key` that holds the
// levels from `first` on.
[[nodiscard]] std::shared_ptr<const Shape> handle_shape(const resource::Words& key, u32 first);

struct TexeventsHooks {
  // host::host()'s device, borrowed (null: no host).
  ID3D12Device* (*host_device)() = nullptr;
  // host::retire: takes the reference, let go once no running submission may
  // read the texture (null: at once).
  void (*host_retire)(ID3D12Resource* texture) = nullptr;
  // host::finished and host::started: the submissions (null: 0).
  u64 (*host_finished)() = nullptr;
  u64 (*host_started)() = nullptr;
  // Host::upload_buffer(Pool::Upload, bytes): the buffer (a reference of the
  // caller's) and its mapping.
  bool (*host_upload_buffer)(u64 bytes, ID3D12Resource** buffer, u8** data) = nullptr;
  void (*host_name)(ID3D12Resource* object, const char* what) = nullptr;
  // host::frame_thread, on the texture thread as it starts.
  void (*host_frame_thread)() = nullptr;
  // host::read_title: `len` bytes of title memory into `to`; false: not all
  // of them can be read (null: none can).
  bool (*host_read_title)(const u8* from, u8* to, usize len) = nullptr;
  // host::copy_mapped(to, from, len, false): the pages that are there.
  void (*host_copy_mapped)(u8* to, const u8* from, usize len) = nullptr;
  // streamed::alias: the other address of the memory at `at` (0: none).
  usize (*streamed_alias)(usize at) = nullptr;
};
void set_texevents_hooks(const TexeventsHooks& hooks) noexcept;
[[nodiscard]] const TexeventsHooks& texevents_hooks() noexcept;

namespace detail {

// The address a placed view's description names (words 10 and 11).
[[nodiscard]] constexpr u64 address(const std::array<u32, 16>& desc) noexcept {
  return u64{desc[10]} | u64{desc[11]} << 32;
}

// The pieces of a texture's memory laid out as `layout` that hold its levels
// from `first` on, (offset, length), smallest level first in each slice: one
// run from 0 for one slice, one run per slice for several. None where the
// layout's slices are not the title's (3D, thick blocks, several samples)
// and `first` is not 0.
[[nodiscard]] std::optional<std::vector<std::pair<u64, u64>>> runs(const tex::Layout& layout, u32 first);

// Several textures' runs at one address as one list: sorted, joined where
// they meet.
[[nodiscard]] std::vector<std::pair<u64, u64>> union_runs(std::vector<std::pair<u64, u64>> all);

// The BLAKE3 of the runs of `bytes`: of all of them as one when they are a
// single run from 0.
[[nodiscard]] std::array<u8, 32> hash_runs(std::span<const u8> bytes, std::span<const std::pair<u64, u64>> runs);

// The bytes of the 4 KiB pages that lie wholly inside [start, end)
// (placed_in's count for a run of textures).
[[nodiscard]] constexpr u64 whole_pages(u64 start, u64 end) noexcept {
  const u64 last = end & ~u64{0xFFF}, first = (start + 0xFFF) & ~u64{0xFFF};
  return last > first ? last - first : 0;
}

// The bounds of the report's size classes, in bytes, and the class a texture
// of `bytes` is in.
inline constexpr std::array<u64, 7> kSizes = {u64{16} << 10, u64{32} << 10, u64{64} << 10, u64{128} << 10,
                                              u64{256} << 10, u64{1} << 20,  u64{4} << 20};
[[nodiscard]] constexpr usize size_class(u64 bytes) noexcept {
  for (usize i = 0; i < kSizes.size(); ++i)
    if (bytes <= kSizes[i]) return i;
  return kSizes.size();
}

// Whether the host takes block-compressed textures whose top level is no
// multiple of the block (asked once).
[[nodiscard]] bool unaligned_blocks();

// What make_shape decides from the layout alone: the host texture's level 0,
// the first level uploaded, and the bytes from the address that hold the
// uploaded levels. None: a layout whose levels cannot be read (an XOR
// swizzle, no levels).
struct Held {
  u32 base = 0;
  u32 held = 0;
  u64 size = 0;
  friend constexpr bool operator==(const Held&, const Held&) = default;
};
[[nodiscard]] std::optional<Held> held_levels(const tex::Layout& layout, u32 first, bool handle,
                                              bool unaligned_blocks);
// The shape of a texture of description `key` whose view shows the levels
// from `first` on.
[[nodiscard]] std::optional<Shape> make_shape(const resource::Words& key, u32 first, bool handle);

// The footprints of the subresources of a host texture of description `d`
// that hold the levels from `first` on (of the host texture; `base`: the
// title level that is its level 0). None: no host.
[[nodiscard]] std::optional<Footprints> footprints(const resource::ResourceDesc& d, u32 first, u32 base);
// texture.rs's detile_into: every part of `tiled` (laid out as `layout`)
// into the upload memory at `data`, in rows; false: a part was not detiled.
bool detile_into(const tex::Layout& layout, std::span<const u8> tiled, u8* data, std::span<const Part> parts);
// What the registry holds now: entries, entries waiting behind a handle's,
// slots shown, slots held, slots lingering, freed slots that keep a texture.
struct Sizes {
  usize entries = 0, waiting = 0, shown = 0, held = 0, lingering = 0, freed = 0, uploads = 0;
};
[[nodiscard]] Sizes sizes();
// placed_in's figures of textures `placed` (the address and the bytes of each), in the order of their addresses.
[[nodiscard]] PlacedIn placed_sums(std::span<const std::pair<u64, u64>> placed);
// Tests: everything the registry and the queue hold, forgotten.
void reset();
// `size` bytes at `address` with the `runs` of them read from title memory:
// the calling thread's buffer, as it is until the thread's next read.
[[nodiscard]] std::span<const u8> title_runs(u64 address, usize size, std::span<const std::pair<u64, u64>> runs);
// An object upload for the next drain.
void push_object(ObjectUpload upload);
// What the objects part holds: addresses stated or filled, objects with a
// layout kept, objects mapped.
struct ObjectSizes {
  usize filled = 0, fed = 0, open = 0;
};
[[nodiscard]] ObjectSizes object_sizes();
void reset_objects();

// Moves a texture view's levels (description words) to a host texture whose
// level 0 is the title's level `base`, which has `levels` levels and was
// filled from title level `held` on: the most detailed level and the level
// count, clamped to the levels filled, and the minimum level clamp. False
// for a view that is not of a texture.
bool from_level(std::array<u32, 10>& w, u32 base, u32 held, u32 levels) noexcept;

// Whether a slot's view `old` (its resource description key and view words)
// is `fresh` but for its address: the same description and view (dimension,
// format, slices, first level).
[[nodiscard]] bool same_but_place(const resource::Words& old_key, const std::array<u32, 10>& old,
                                  const resource::Words& new_key, const std::array<u32, 16>& fresh) noexcept;
// Whether a slot's view `old` and the view `fresh` are of the same texture at
// other levels: the same description at another first level, or
// descriptions that differ by a shift of their size and levels.
[[nodiscard]] bool same_texture(const resource::Words& old_key, const std::array<u32, 10>& old,
                                const resource::Words& new_key, const std::array<u32, 16>& fresh) noexcept;

}  // namespace detail

}  // namespace larp::gpu::texevents
