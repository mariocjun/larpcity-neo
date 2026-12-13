// Streamed mip levels held on the card only, under handles (port of larp-gpu
// mips.rs at 06c7b857).
//
// The title's mip streaming kept the address of a range of its memory in a
// texture's memory field and read the levels' bytes into that range. Its
// functions that did so are replaced whole in the front end and ask this
// module for a handle where they asked the pager for a range: the levels'
// bytes pass through a buffer of this module's for the time of their read,
// are detiled into upload memory and copied into a host texture, and the
// title's views of the texture are host views of the handle's texture.
//
// - Handles: bit 62, a generation of 16 bits and an index of 24 (descriptor.h
//   has the codec a view's record needs). An index goes back to the end of a
//   queue at its handle's release and its generation moves on (never to 0).
// - Changes: a handle's level set changes only through a change (the
//   hand-out's, or one set_levels opens), each with a host texture of its
//   own. A read of the change gets a buffer; when all its bytes have landed
//   the levels whose bytes lie whole in it are detiled and their uploads
//   queued. Changes of a handle complete in the order they were opened: the
//   levels kept are copied on the card from the texture shown, and the
//   change's texture becomes the handle's (texevents' handle_shows).
// - Kept textures: every complete mip texture is indexed by its content's
//   name (file path hash, index in the file, first level); one whose users
//   are gone is kept, and a change opened for a name found there reads
//   nothing. The kept side is dropped least recently kept first by the card's
//   budget.
// - Loaded handles: a loaded texture's, from its place to its release; its
//   bytes are detiled at the hand-out and it never changes its level set.
//
// One lock over the handles and their buffers, taken before the registry's
// and the queue's, never under either. The detiling runs with no lock.
//
// Not ported: what only the Rust's `diagnostics` feature builds (the
// per-frame counts and their lines, LARP_KEPT_CHECK's second read and its
// hashes); the release has neither.
//
// What mips.rs takes from parts not ported yet (host's read-back, cardmem,
// texheap, finals) goes through MipsHooks; the device, the submissions and
// the upload memory are texevents'.
#pragma once

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/formats/texture.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/texevents.h"

struct ID3D12Resource;

namespace larp::gpu::mips {

// The bit every handle has set and no address has.
inline constexpr u64 kHandle = u64{1} << 62;
[[nodiscard]] constexpr bool is_handle(u64 value) noexcept { return (value & kHandle) != 0; }

// What a handle stands for.
enum class Kind : u8 {
  // A level set read whole into a range of its own: the levels from `first`
  // on, laid out from offset 0.
  Whole,
  // A texture's in-place memory: every level at its place in the full
  // layout, per slice, of which the levels from `first` on are resident.
  InPlace,
};

// A mip texture's content but its first level: the hash of its mip file's
// path and the texinfo's index in that file.
struct Content {
  u32 path = 0;
  u32 index = 0;
  friend constexpr bool operator==(const Content&, const Content&) = default;
};

// A range the title asks for.
struct Range {
  Kind kind = Kind::Whole;
  // The title's texinfo (its address: a name for the log).
  usize texinfo = 0;
  // The class's key.
  u64 cls = 0;
  // The console description of the class's full texture.
  resource::Words desc{};
  // The first title level the range will hold when its reads have landed.
  u32 first = 0;
  // The bytes the title asked its allocator for.
  u64 size = 0;
  // The title's CPU reads this texture's finest level (cpu_image).
  bool cpu_read = false;
  // A whole range whose bytes are the image of the description shifted to
  // start at `first`, not a prefix of the full description's image.
  bool shifted = false;
  // What names its content but the first level; none where the front end
  // found no file record for the texinfo.
  std::optional<Content> content;
};

// A handle for `range`, with a host texture of its levels being filled: the
// change is open until issued(). Never 0.
[[nodiscard]] u64 hand_out(const Range& range);
// The in-place handle's level set becomes the levels from `first` on.
void set_levels(u64 handle, u32 first);
// Whether the front end makes the storage reads of the handle's open change:
// not for one whose texture was found in the store.
[[nodiscard]] bool wants_reads(u64 handle);
// The front end made no read of `len` bytes for a change answered from the
// store (counted in diagnostics builds only).
inline void not_read(u64 /*len*/) noexcept {}
// The destination of one read of the handle's open change: real memory of
// `len` bytes, for the bytes the title's memory held from `offset` on. Never
// null.
[[nodiscard]] u8* read_into(u64 handle, u64 offset, u64 len);
// Every read of the handle's open change has been asked for.
void issued(u64 handle);
// Whether a read into the handle is still to land.
[[nodiscard]] bool reads_pending(u64 handle);
// The handle is the title's no longer.
void release(u64 handle);

// The title's view write for a texture whose memory field is a handle.
void view(const std::array<u32, 14>* resource, const std::array<u32, 16>* desc, u64 slot);
void view_of(const std::array<u32, 14>& resource, const std::array<u32, 16>& desc, u64 slot, bool via_device);

namespace detail {
struct Memory;
}

// What a storage request whose destination lies in a transient buffer holds,
// from its enqueue to its end: the buffer's memory, and the bytes of it the
// request writes.
struct Hold {
  std::shared_ptr<detail::Memory> memory;
  usize from = 0;
  usize len = 0;
  // Where the request writes.
  [[nodiscard]] u8* data() const noexcept;
};

// Where a storage request's destination [at, at + len) lies.
struct Destination {
  enum class Kind : u8 {
    Title,    // in title memory
    Buffer,   // inside a transient buffer, in the memory the hold keeps
    Refused,  // at a handle, or partly inside a buffer: no memory to write
  } kind = Kind::Title;
  Hold hold;
};
[[nodiscard]] Destination destination(usize at, usize len);
// A storage request into `into` ended, `ok` or failed.
void landed(Destination into, bool ok);

// What a drain puts on the queue for the handles, in the order queued.
struct Op {
  enum class Kind : u8 {
    // Detiled levels into a change's texture: per subresource, the footprint
    // of its bytes in `buffer`.
    Upload,
    // Levels a change keeps, from the texture the handle showed into the
    // change's: (source subresource, destination subresource).
    Copy,
    // `into` is the handle's texture from now on.
    Shows,
  } kind = Kind::Shows;
  std::shared_ptr<texevents::Hosted> into;
  std::shared_ptr<texevents::Hosted> from;
  texevents::ResourceRef buffer;
  std::vector<std::pair<u32, texevents::PlacedFootprint>> copies;
  std::vector<std::pair<u32, u32>> subresources;
  u64 handle = 0;
};
// What waits for the submission about to start, in order.
[[nodiscard]] std::vector<Op> take();

// A plain image of a texture's level: tight rows (of blocks for a
// block-compressed format), slices in order.
struct CpuImage {
  std::shared_ptr<const std::vector<u8>> bytes;
  u32 width = 0;
  u32 height = 0;
  u32 depth = 0;
  u32 row_bytes = 0;
  u32 rows = 0;
};
// The plain image of level 0 kept for a handle handed out with cpu_read.
[[nodiscard]] std::optional<CpuImage> cpu_image(u64 handle);

// The bytes of the kept textures.
[[nodiscard]] u64 kept_bytes();
// The store's look at the card's memory once a submission.
void submission();
// Streamed heap compaction counters since start: {moved, moved_bytes, kept_dropped, refused}.
[[nodiscard]] std::array<u64, 4> compacted() noexcept;

// A loaded texture at its place.
struct Loaded {
  // The title's texture object (its address: a name for the log).
  usize texture = 0;
  resource::Words desc{};
  // The texture's bytes in title memory, whole there, and their size.
  usize memory = 0;
  u64 size = 0;
  // Maximum prefix the title's CPU row reader can address for this width.
  usize row_prefix_len = 0;
};
// A handle for loaded texture `l`, its texture complete at once. Never 0.
[[nodiscard]] u64 hand_out_loaded(const Loaded& l);
[[nodiscard]] bool is_loaded(u64 handle);
// Whether the texture's memory field names loaded handle `handle`.
void field_names(u64 handle, bool names);
// An object of description `words` in initial layout `layout` asked for at
// `handle` (resource.h's AtHandle; a Loaded answer's texture is a reference
// of the caller's).
[[nodiscard]] resource::AtHandle object_asked(u64 handle, const resource::Words& words, u32 layout);
void object_gone(u64 handle);
void object_mapped(u64 handle);
// A texture view or object of the title's at `address` in the streaming
// arena; at the end of a place on this thread, with its chunks.
void arena_texture(u64 address, bool is_view, const resource::Words& desc);
void placed_arena_textures(std::span<const std::pair<usize, usize>> chunks);
// The drain sent the uploads queued ahead of `handle`'s exchange.
void sent(u64 handle);
// A reader's plain image of title level `level` of loaded handle `handle`.
[[nodiscard]] std::optional<CpuImage> level_image(u64 handle, u32 level);
[[nodiscard]] std::shared_ptr<const std::vector<u8>> placed_row_prefix(u64 handle, usize len);
// The first `len` bytes of loaded handle `handle`'s memory as the title
// placed them, rebuilt from the levels' images.
[[nodiscard]] std::optional<std::vector<u8>> memory_start(u64 handle, usize len);
// At the end of a place on this thread: the 4 KiB pages of the streaming
// arena wholly inside the loaded textures handed out on this thread since
// its last place, as [from, to).
[[nodiscard]] std::vector<std::pair<usize, usize>> placed_pages(std::span<const std::pair<usize, usize>> chunks);
void given_up(u64 discarded, u64 reset, u64 refused);
[[nodiscard]] u64 given_up_bytes() noexcept;
// (Counted in diagnostics builds only.)
inline void remade(u64 /*n*/) noexcept {}
// The periodic line: the premises found wrong, when their count changed.
void line(f64 frames);

// Fills the mips entries of the resource and descriptor hook tables.
void install();

// The card's memory as cardmem has it.
struct CardFigures {
  u64 used = 0;
  // Figures::target() and Figures::reserve().
  u64 target = 0;
  u64 reserve = 0;
};

struct MipsHooks {
  // Only the installed renderer can start background texture creation.
  bool (*host_can_premake)() = nullptr;
  // Host::read_now: the subresources `parts` of `texture` copied on the card
  // into a read-back buffer of `total` bytes, waited for; false: not read.
  bool (*host_read_now)(ID3D12Resource* texture, std::span<const std::pair<u32, texevents::PlacedFootprint>> parts,
                        u64 total, std::vector<u8>* out) = nullptr;
  // cardmem::figures (null or false: no budget reported).
  bool (*cardmem_figures)(CardFigures* out) = nullptr;
  // cardmem's counts of a kept texture dropped.
  void (*cardmem_kept_dropped)(u64 bytes) = nullptr;
  // texheap::bytes: the heaps' bytes and those taken (null or false: none).
  bool (*texheap_bytes)(u64* heaps, u64* taken) = nullptr;
  // finals::in_class(Class::Streamed, address).
  bool (*finals_in_streamed)(usize address) = nullptr;
  // pager::in_arena.
  bool (*pager_in_arena)(usize at, usize len) = nullptr;
};
void set_mips_hooks(const MipsHooks& hooks) noexcept;
[[nodiscard]] const MipsHooks& mips_hooks() noexcept;

namespace detail {

// The premises (mips.rs's constants, in its order).
inline constexpr usize kUnknown = 0, kStale = 1, kOtherDesc = 2, kOutside = 3, kUnlanded = 4, kPlace = 5, kNoChange = 6,
                       kOtherKind = 7, kLayout = 8, kMapped = 9, kArena = 10, kReadObject = 11, kNotRead = 12,
                       kNotGiven = 13, kKeptUnnamed = 14, kKeptOtherDesc = 15, kKeptRead = 16, kKeptDifferent = 17,
                       kKeptNoBudget = 18, kPremises = 19;
// How often premise `kind` was found wrong since the start (or reset()).
[[nodiscard]] u64 wrong(usize kind) noexcept;

// Adds [from, to) to `landed` (disjoint ranges, start to end), joined with
// those it meets or touches: the bytes it adds to those covered, and whether
// it meets bytes already landed.
[[nodiscard]] std::pair<usize, bool> cover(std::map<usize, usize>& landed, usize from, usize to);
// An explicit launch limit takes precedence over the target-based ceiling.
[[nodiscard]] u64 kept_limit(std::optional<u64> target, std::optional<u64> cap) noexcept;
// LARP_KEPT_MIPS_MB's value, in bytes.
[[nodiscard]] std::optional<u64> parse_kept_cap(std::optional<std::string_view> value) noexcept;
// The description `key` shifted to start at level `first`, as the title
// shifts it.
[[nodiscard]] resource::Words shifted_key(const resource::Words& key, u32 first) noexcept;
// Where the layout puts level `level` of slice `slice` in the range's image:
// [start, end).
[[nodiscard]] std::pair<u64, u64> place(const tex::Layout& layout, u32 level, u32 slice) noexcept;
// `layout` with the levels `pieces` names of slice `slice` placed where they
// lie in a buffer that holds the range's image from `offset`, `len` bytes.
[[nodiscard]] tex::Layout relocated(const tex::Layout& layout, u32 slice, u64 offset, u64 len,
                                    std::span<const std::pair<u32, u32>> pieces, u32 shift);
// The (level, slice) pieces of the levels `fresh` whose bytes lie whole in a
// buffer holding the image of `layout` (whose level 0 is title level
// `shift`) from `offset`, `len` bytes; `misplaced`: a level lies partly in
// it, none lies whole, or the layout cannot be cut (`whole`: the buffer holds
// the whole image).
struct Pieces {
  std::vector<std::pair<u32, u32>> pieces;
  bool whole = false;
  bool misplaced = false;
};
[[nodiscard]] Pieces pieces_in(const tex::Layout& layout, u32 shift, std::pair<u32, u32> fresh, u64 offset, u64 len);

// What there is now: handles that live, buffers waiting for bytes, textures
// of the store and those of them kept.
struct Sizes {
  usize handles = 0;
  usize buffers = 0;
  usize stored = 0;
  usize kept = 0;
};
[[nodiscard]] Sizes sizes();
// Tests: everything let go, the queue and the premises' counts with it.
void reset();

inline constexpr u64 kCompactGuardSettleFrames = 6;
inline constexpr u64 kCompactGuardFutileBytes = u64{64} << 20;
inline constexpr u32 kCompactGuardRefusedPasses = 6;
inline constexpr u64 kCompactGuardCooldownFrames = 300;

// Pure futility-cooldown state machine guarding streamed texture compaction
// against futile GPU copy churn when non-streamed pools hold the card over target.
struct CompactGuard {
  u64 window_pooled = 0;
  u64 window_frame = 0;
  u64 futile_bytes = 0;
  u32 refused_passes = 0;
  u64 cooldown_until = 0;
  u64 cooldown_free = 0;

  constexpr void reset_window(u64 frame, u64 pooled) noexcept {
    window_pooled = pooled;
    window_frame = frame;
    futile_bytes = 0;
    refused_passes = 0;
  }

  [[nodiscard]] constexpr bool may_run(u64 frame, u64 pooled, u64 taken, u64 block) noexcept {
    const u64 free_bytes = pooled > taken ? pooled - taken : 0;
    if (frame < cooldown_until) {
      const bool shrunk = window_pooled != 0 && pooled < window_pooled;
      const u64 two_blocks = block > (~u64{0} >> 1) ? ~u64{0} : block * 2;
      const u64 surge_cap = cooldown_free > ~u64{0} - two_blocks ? ~u64{0} : cooldown_free + two_blocks;
      const bool free_surge = block != 0 && free_bytes >= surge_cap;
      if (shrunk || free_surge) {
        cooldown_until = 0;
        reset_window(frame, pooled);
        return true;
      }
      return false;
    }
    if (cooldown_until != 0) {
      cooldown_until = 0;
      window_pooled = 0;
      futile_bytes = 0;
      refused_passes = 0;
    } else if (window_pooled != 0 && pooled < window_pooled) {
      reset_window(frame, pooled);
    }
    return true;
  }

  constexpr bool observe_pass(u64 frame, u64 pooled, u64 taken, u64 moved, u64 moved_bytes, u32 refused) noexcept {
    if (moved == 0 && refused == 0) {
      if (window_pooled != 0 && pooled < window_pooled) reset_window(frame, pooled);
      return false;
    }
    if (window_pooled == 0 || pooled != window_pooled) {
      window_pooled = pooled;
      window_frame = frame;
      futile_bytes = moved_bytes;
      refused_passes = (moved == 0 && refused > 0) ? 1u : 0u;
      return false;
    }
    futile_bytes = futile_bytes > ~u64{0} - moved_bytes ? ~u64{0} : futile_bytes + moved_bytes;
    refused_passes = (moved == 0 && refused > 0) ? (refused_passes < ~u32{0} ? refused_passes + 1 : ~u32{0}) : 0;
    const bool settled = frame >= window_frame && (frame - window_frame) >= kCompactGuardSettleFrames;
    if (settled && (futile_bytes >= kCompactGuardFutileBytes || refused_passes >= kCompactGuardRefusedPasses)) {
      cooldown_until = frame > ~u64{0} - kCompactGuardCooldownFrames ? ~u64{0} : frame + kCompactGuardCooldownFrames;
      cooldown_free = pooled > taken ? pooled - taken : 0;
      return true;
    }
    return false;
  }
};

}  // namespace detail

}  // namespace larp::gpu::mips
