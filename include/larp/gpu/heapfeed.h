// The title's graphics heap as one buffer in the card's memory, fed from
// title memory at the moments the title states a range of it written
// (heapfeed.rs).
//
// Title memory stays what the title reads and writes. The heap's title
// buffer (the title's resource over its transient pool, frame heaps and
// pools) gets one buffer in the card's memory, which shaders bind and which
// is the layer's only copy of it (shadow, the fed heap). Its whole range
// goes up once when it is made (fill). After that the title-side hooks call
// written with each range the title announces: the bytes are taken from
// title memory into upload memory at once, on the caller's thread, and a
// copy of them into the card buffer is queued. Ahead of every host
// submission the copies queued so far go to the copy queue (host,
// Host::copy_send), and the submission's queue waits for them
// (Host::behind_copies); between submissions the copy feeder sends them
// sooner (host_sends.h's feed_copies), the same bytes since they were taken
// at the announcement. Nothing comes back from the card and nothing is
// compared: the card's own writes live in the card buffer alone, and the
// ranges the card alone writes (the title's frame heaps 4 and 5, cards_own)
// are never a copy's destination.
//
// The feed knows nothing of the title's structures: the hooks turn the
// title's calls into byte ranges.
//
// The feed's lock protects what the feed holds; upload memory is made with
// no lock held, since every submission takes the lock, and the range it was
// made for is worked out again under the lock before it is cut.
//
// Not ported: what only the release's `diagnostics` feature builds (the
// check of LARP_HEAP_CHECK=1 with its model, its reads and the ranges it
// follows, and its report). host.rs, the fed copy of shadow.rs,
// titleviews.rs, safecopy.rs and cardzones.rs are reached through
// HeapfeedHooks until they are ported.
#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/staging.h"

namespace larp::gpu::heapfeed {

using descriptor::host::Kept;
using descriptor::host::Shadow;

// What the title's announcement was (for the counts only).
enum class Event : usize {
  WriteBack = 0,     // a cache write-back of cached heap memory
  Flip,              // the frame heaps' flip: what was allocated after the write-back job
  TransientRelease,  // a transient page released
  TransientKick,     // a kept transient page at a kick, up to its cursor
  TransientRetired,  // a transient page its context retired and still holds, at the enqueue of lists that read it
  Material,          // the material constants pool
  RecordPool,        // the record pool
  InstanceLists,     // the instance lists a view's finish job fills (frame heap 5)
  Layer,             // a write of the layer's own into title memory (layer_wrote)
};
// How many Events there are.
inline constexpr usize kEvents = 9;

// The title-side hooks are all in: announcements will come. Without this
// the heap is not fed.
void hooked() noexcept;
// Whether the heap is fed here (or is to be, once its title buffer is asked
// for): otherwise a hook has nothing to tell.
[[nodiscard]] bool on() noexcept;
// A title buffer [start, start + len) of the graphics heap is asked for a
// copy (shadow): whether the heap is fed. Says once why not.
[[nodiscard]] bool feeding(u64 start, u64 len);
// The heap is not fed from now on, for `why`: each title buffer in it has a
// host copy of its own, as other title memory (said once).
void refused(u64 start, u64 len, std::string_view why);
// Whether the card buffer is made (fill).
[[nodiscard]] bool made() noexcept;
// A title buffer [start, start + len) of the graphics heap that the fed
// heap does not hold has a host copy of its own beside it (said once).
void beside(u64 start, u64 len);

// A named part of the heap's title memory, [from, to), for the check's
// report (regions).
struct Region {
  const char* name = "";
  usize from = 0;
  usize to = 0;
};

// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut
// from arena `arena`, staging::Piece), to offset `at` of the card buffer.
struct Queued {
  Kept buffer;
  u64 offset = 0;
  std::optional<usize> arena;
  u64 at = 0;
  u64 len = 0;
  // Number of staging arena cuts coalesced into this copy, so
  // Staging::taken decrements `waiting` once per cut.
  u32 pieces = 1;
};

// The title's transient pool is [from, to) of title memory: the check
// leaves it out.
void transient_pool(usize from, usize to) noexcept;
// Idle spare upload arenas go back (not while the feed's lock is held
// elsewhere).
void trim_uploads(u64 finished, u64 now);

// The fed heap `shadow` (Shadow::fed, of title memory [start, start + len),
// its card buffer `buffer`) is made: it is registered, and its whole range
// goes up from title memory, under the feed's lock (an announcement is then
// either before it, and inside it, or after it, and queued). Its upload
// memory is made first with no lock held; the lock is then taken again, and
// if another fill came first what was made is dropped with the lock let go.
// False if no upload memory could be had for it (the heap is then not fed),
// or if another fill came first.
[[nodiscard]] bool fill(const Shadow& shadow, u64 start, u64 len, ID3D12Resource* buffer);
// The fed heap, if it holds title memory [start, start + len): another
// title buffer inside the heap's shares its copy. Takes no lock.
[[nodiscard]] Shadow holding(u64 start, u64 len);
// Whether title memory [at, at + len) lies in the fed heap (two loads).
[[nodiscard]] bool holds(u64 at, u64 len) noexcept;
// The fed heap's copy, if title memory [at, at + len) lies in the fed heap
// (null: not). It is made once and never let go (the feed holds it for the
// run), so what is made on its buffer or answers with it needs no count of
// its own.
[[nodiscard]] const Shadow* copy_holding(u64 at, u64 len) noexcept;
// The card buffer, with the title range it is of (start, bytes), once it is
// made. Takes no lock.
struct CardBuffer {
  Kept buffer;
  u64 start = 0;
  u64 len = 0;
};
[[nodiscard]] std::optional<CardBuffer> card_buffer();

// These bytes of title memory, [address, address + len), are final now
// (`event`: what the title's announcement was). Cut to the heap's range:
// their copy into the card buffer is queued, with the bytes as they are
// now, ahead of the next host submission; what lies in the card's own
// ranges (cards_own) is refused (counted). Before the card buffer is made
// they are dropped (counted): its first fill carries them. Called from any
// title thread.
//
// Where a range needs upload memory not yet made, the feed's lock is let go
// while it is made and the announcement goes on from that range with the
// lock taken again, the ranges worked out again with the card's own ranges
// as they are then. Each range's bytes are taken and its copy queued in one
// section of the lock, so a later copy of the same bytes holds later bytes.
void written(usize address, usize len, Event event);
// The layer itself wrote title memory [at, at + len) on the CPU: what of it
// lies in the fed heap goes up to the card buffer as an announcement does,
// since title memory is the truth of every byte the CPU writes there.
void layer_wrote(usize at, usize len);
// The set of title address ranges [from, to) the card alone writes (the
// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
// there is refused. The hooks tell it at each frame flip.
void cards_own(std::span<const std::pair<usize, usize>> ranges);
// The heap's named parts are now `named`: for the check's report alone,
// which this build has none of.
void regions(std::span<const Region> named) noexcept;
// The title's frame heaps flipped: for the check alone.
void flipped() noexcept;

// For the frame line, when the heap is fed: per frame, the copies queued
// and their megabytes by Event, the ranges refused and dropped, and the
// microseconds announcements held the feed's lock.
void line(f64 frames);

// Whether copies wait for a submission (send).
[[nodiscard]] bool queued() noexcept;
// Drains queued fed-heap copies for submission `number` so Host::submit can
// batch them with its other copies in one copy_send call: the copies and
// the card buffer.
[[nodiscard]] std::optional<std::pair<std::vector<Queued>, Kept>> take_for_send(u64 number);
// take_for_send of the first `most` copies queued (at least one), in the
// order queued: the rest stay queued (queued() still true), ahead of what is
// queued after, for whichever send comes next. For the copy feeder, which
// holds the submission lock while it sends (host_sends.h's feed_copies).
[[nodiscard]] std::optional<std::pair<std::vector<Queued>, Kept>> take_for_send(u64 number, usize most);
// Ahead of host submission `number`'s lists: every copy queued so far goes
// to the copy queue (Host::copy_send), in the order queued, the staging
// pieces taken by `number`. The submission's queue goes behind them where
// its lists are sent (Host::behind_copies).
void send(u64 number);

struct HeapfeedHooks {
  // titleviews::shown(at, len) (null: false).
  bool (*titleviews_shown)(usize at, usize len) = nullptr;
  // safecopy::copy_known(src, dst, len) (null: false, the read goes on to
  // host_read_title).
  bool (*safecopy_copy_known)(const u8* src, u8* dst, usize len) = nullptr;
  // host::read_title(src, into) (null: false, the bytes are zeros).
  bool (*host_read_title)(const u8* src, u8* into, usize len) = nullptr;
  // cardzones::times (null: false).
  bool (*cardzones_times)() = nullptr;
  // Host::copy_send_refs(number, copies): each of `copies` as a copy of
  // class CopyClass::Heap from its `buffer` at `offset` to `to` at `at`.
  void (*host_copy_send)(u64 number, ID3D12Resource* to, std::span<const Queued> copies) = nullptr;
  // host::retire: takes the reference (null: let go at once).
  void (*host_retire)(ID3D12Resource* buffer) = nullptr;
};
void set_heapfeed_hooks(const HeapfeedHooks& hooks) noexcept;
[[nodiscard]] HeapfeedHooks heapfeed_hooks() noexcept;

// Fills the heapfeed entries other modules' tables wait for: HostHooks'
// heapfeed_card_buffer, heapfeed_copy_holding, heapfeed_copy and
// heapfeed_holds, ListHooks' heapfeed_holds and QueueHooks'
// heapfeed_layer_wrote.
void install();

// Opt-in Neo switch LARP_NEO_HEAP_COALESCE=1 (also honoring LARP_HEAP_COALESCE=1,
// default off; Neo patch 0206 / upstream #936).
[[nodiscard]] bool coalesce_enabled();

namespace detail {

inline constexpr usize kSmallMax = 4096;
inline constexpr u64 kCoalesceGap = 512;
inline constexpr usize kScratchCap = usize{4} << 20;
inline constexpr usize kMaxPendingWrites = 8192;
inline constexpr u64 kMaxSpanBytes = u64{256} << 10;
inline constexpr u64 kMaxBridgedGapBytes = u64{512} << 10;

struct SmallWrite {
  u64 at = 0;
  u32 scratch_off = 0;
  u32 len = 0;
  friend constexpr bool operator==(const SmallWrite&, const SmallWrite&) = default;
};

struct CoalescedBlock {
  u64 start = 0;
  u64 end = 0;
  usize first = 0;
  usize count = 0;
  bool has_overlap = false;
  friend constexpr bool operator==(const CoalescedBlock&, const CoalescedBlock&) = default;
};

[[nodiscard]] constexpr bool pending_over_cap(usize pending, usize scratch, usize next) noexcept {
  return pending >= kMaxPendingWrites || scratch > kScratchCap || next > kScratchCap - scratch;
}

[[nodiscard]] bool intersects_sorted(usize from, usize to, std::span<const std::pair<usize, usize>> skip) noexcept;

void coalesce_spans_into(std::span<SmallWrite> writes, usize heap_start,
                         std::span<const std::pair<usize, usize>> cards_own, u64 max_gap, u64 max_span,
                         u64 max_total_gap, std::vector<CoalescedBlock>& out);

template <typename ReadGap>
void assemble_block(u64 span_start, u64 span_end, std::span<SmallWrite> group, std::span<const u8> scratch,
                    std::vector<u8>& out, ReadGap&& read_gap) {
  const usize block_len = static_cast<usize>(span_end - span_start);
  out.assign(block_len, 0);
  if (group.size() > 1 &&
      !std::ranges::is_sorted(group, [](const SmallWrite& a, const SmallWrite& b) { return a.at < b.at; })) {
    std::ranges::sort(group, [](const SmallWrite& a, const SmallWrite& b) {
      return a.at != b.at ? a.at < b.at : a.scratch_off < b.scratch_off;
    });
  }
  u64 cursor = span_start;
  for (const SmallWrite& w : group) {
    const u64 a = std::max(w.at, span_start);
    const u64 b = std::min(w.at + u64{w.len}, span_end);
    if (a >= b) continue;
    if (a > cursor) {
      const usize gap_len = static_cast<usize>(a - cursor);
      const usize dst_off = static_cast<usize>(cursor - span_start);
      read_gap(cursor, std::span<u8>(out.data() + dst_off, gap_len));
    }
    if (b > cursor) cursor = b;
  }
  if (cursor < span_end) {
    const usize gap_len = static_cast<usize>(span_end - cursor);
    const usize dst_off = static_cast<usize>(cursor - span_start);
    read_gap(cursor, std::span<u8>(out.data() + dst_off, gap_len));
  }
  if (group.size() > 1) {
    std::ranges::sort(group, [](const SmallWrite& a, const SmallWrite& b) { return a.scratch_off < b.scratch_off; });
  }
  for (const SmallWrite& w : group) {
    const u64 a = std::max(w.at, span_start);
    const u64 b = std::min(w.at + u64{w.len}, span_end);
    if (a >= b) continue;
    const usize dst_off = static_cast<usize>(a - span_start);
    const usize trim = static_cast<usize>(a - w.at);
    const usize len = static_cast<usize>(b - a);
    const usize src_off = usize{w.scratch_off} + trim;
    std::memcpy(out.data() + dst_off, scratch.data() + src_off, len);
  }
}

void compact_pending_writes(std::span<SmallWrite> pending, std::vector<u8>& scratch);

[[nodiscard]] bool pending_conflicts(std::span<const SmallWrite> pending, u64 min_at, u64 max_end, u64 rel_from,
                                     u64 rel_to, u64 pad) noexcept;

// Z3-verified clipped retention on partial staging OOM retry: drops completely
// flushed earlier groups (< first_unflushed) and clips any straddling writes in
// the active split overlap group to `>= clip_start` so already-flushed prefix
// windows are never re-uploaded.
void clip_unflushed_writes(std::vector<SmallWrite>& writes, usize first_unflushed, u64 clip_start,
                           usize clip_group_count);

inline constexpr usize kCounts = 2 * kEvents + 6;
inline constexpr usize kRefused = 2 * kEvents;
inline constexpr usize kDropped = 2 * kEvents + 2;
inline constexpr usize kFaulted = 2 * kEvents + 4;
inline constexpr usize kHeldUs = 2 * kEvents + 5;
inline constexpr u64 kLieNear = 64;
inline constexpr u64 kLieClose = 4096;

// Whether a consecutive queued copy (arena, offset, at, len) from the same
// staging arena buffer can be coalesced into the previous entry without
// introducing any gap: the merged length.
[[nodiscard]] constexpr std::optional<u64> can_coalesce_span(std::optional<usize> prev_arena, u64 prev_offset, u64 prev_at,
                                                             u64 prev_len, u32 prev_pieces, std::optional<usize> arena,
                                                             u64 offset, u64 at, u64 len) noexcept {
  constexpr u64 kMost = ~u64{0};
  const auto sum_is = [](u64 a, u64 b, u64 want) { return a <= kMost - b && a + b == want; };
  if (arena.has_value() && prev_arena == arena && sum_is(prev_offset, prev_len, offset) && sum_is(prev_at, prev_len, at) &&
      prev_pieces < ~u32{0} && prev_len <= kMost - len)
    return prev_len + len;
  return std::nullopt;
}

inline constexpr usize kOutsideInline = 4;
// Stack-first storage for the disjoint pieces outside returns. cards_own
// holds only frame heaps 4 and 5 (typically 2-4 ranges), so announcements
// never allocate under the feed's lock.
struct OutsidePieces {
  std::array<std::pair<usize, usize>, kOutsideInline> first{};
  usize first_len = 0;
  std::vector<std::pair<usize, usize>> spilled;

  void push(std::pair<usize, usize> piece) {
    if (first_len < kOutsideInline)
      first[first_len++] = piece;
    else
      spilled.push_back(piece);
  }
  [[nodiscard]] usize size() const noexcept { return first_len + spilled.size(); }
  [[nodiscard]] std::pair<usize, usize> operator[](usize i) const noexcept {
    return i < first_len ? first[i] : spilled[i - first_len];
  }
};
// [from, to) without the ranges in `skip` (sorted and apart), in order.
[[nodiscard]] OutsidePieces outside(usize from, usize to, std::span<const std::pair<usize, usize>> skip);
// cards_own's ranges: the empty ones left out, sorted, those that touch or
// overlap joined.
[[nodiscard]] std::vector<std::pair<usize, usize>> joined(std::span<const std::pair<usize, usize>> ranges);
// How the copies of one send lie in the card buffer, for what fewer and
// larger copies could be: sends (1), copies; of the copies, sorted by where
// they go and each held against the furthest byte those before it reach,
// those that begin before it, at it (and of these, those whose upload piece
// also begins where that copy's ends), within kLieNear bytes behind it and
// those bytes, within kLieClose and those bytes, and further.
[[nodiscard]] std::array<u64, 10> lie(std::span<const Queued> queued);
// line's words for the counts `c` over `frames` frames.
[[nodiscard]] std::string line_text(const std::array<u64, kCounts>& c, f64 frames);
// The words behind line for lie's sums `c` over `frames` frames; none where
// no send was counted.
[[nodiscard]] std::optional<std::string> lie_text(const std::array<u64, 10>& c, f64 frames);
// The counts since the last line, not taken.
[[nodiscard]] std::array<u64, kCounts> counts() noexcept;
// Upload buffers made for the feed since the start: arenas, buffers of
// their own; and their bytes.
[[nodiscard]] std::array<u64, 4> uploads() noexcept;
// For the tests: the feed as at the start (what it holds is let go).
void reset();

}  // namespace detail
}  // namespace larp::gpu::heapfeed
