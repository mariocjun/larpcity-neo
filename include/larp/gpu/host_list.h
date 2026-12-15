// host.rs's HostList (gpu-host-8a; host.rs 3369-3513, 3528-3572, 12049-12331, 12516-12600, 13221-13226,
// 13311-13314): a host command list with what it keeps of the title textures its commands name (uses, stated,
// layouts_submitted, layout_now; the layer's own textures moved out of their resting state and back, own_use and
// own_back), the depth textures' twins it holds and copies (holds_twin, twin_in, twin_out, pass_state_left), and its
// marks (mark/repeat, hudless, title, noted_barrier, untouched, skippable_after_steps, used_pipeline, id,
// uses_key, refresh_key, texture_writes). The list's command list is called only through `HostListCalls`, as is
// every module outside this file, so the decisions run on stand-ins in tests and the refdiff.
//
// gpu-host-8b (host.rs 11909-12046, 12336-12384, 12429-12514, 1124): the list's closing, resetting, opening and
// release on its allocators' leases (close, reset, open, release, released, open_side, closed_side, clear), its
// prelude of the fills done on the card, the markers it notes (note_program, marker, pix_set_marker,
// pix_begin_event, pix_end_event) and host.rs's fresh_id.
//
// gpu-host-9a (host_scratch.h, host_scratch.cpp): its scratch memory, uploads, indirect budget and indirect
// scratch (upload, scratch, scratch_view, scratch_kept, budget, card_budget_out, indirect_scratch, indirect_slot)
// and the part of its Deferred those use.
//
// The list's making is host_lists.h's (Host::new_list, gpu-host-15a): such a list owns `list` and `list7`.
#pragma once

#include "larp/gpu/async_lane.h"

#include <array>
#include <atomic>
#include <expected>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/containers/flat_map.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_buffers.h"
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_scratch.h"
#include "larp/gpu/owner_mutex.h"
#include "larp/gpu/query_record.h"
#include "larp/gpu/list.h"
#include "larp/gpu/resource.h"

struct ID3D12GraphicsCommandList;
struct ID3D12GraphicsCommandList7;
struct ID3D12Resource;
struct D3D12_RESOURCE_BARRIER;

namespace larp::gpu::shadow {
struct Shadow;
}  // namespace larp::gpu::shadow

namespace larp::gpu::list {

// What a list does with a title texture (HostList::named).
struct Named {
  // Held until the list is reset.
  std::shared_ptr<resource::HostTexture> copy;
  // The list's last use of it (HostList::uses): the legacy state of a use that writes it, host::TEXTURE_READ for
  // any that reads it, 0 with none yet; and the states of the uses since that last changed, together.
  u32 last = 0;
  u32 seen = 0;
  // A command of the list writes it, or a barrier of the title's in the list takes it to a layout the title writes
  // it in.
  bool write = false;
};

// A barrier entry of the title's for the list's submission: host copy, subresource range, host layout.
struct Stated {
  std::shared_ptr<resource::HostTexture> copy;
  std::array<u32, 6> sub;
  u32 layout;
};

// An allocator's lease a list holds for a recording (allocators::Lease; a stand-in's in tests and the refdiff):
// destroyed, it gives the allocator back.
struct HeldLease {
  HeldLease() = default;
  HeldLease(const HeldLease&) = delete;
  HeldLease& operator=(const HeldLease&) = delete;
  virtual ~HeldLease() = default;
  // The recording was closed: the allocator may take another list.
  virtual void closed() noexcept = 0;
};

// The places in HostList::leases: the list's own recording, its prelude's, its list behind's.
inline constexpr usize kLeaseList = 0;
inline constexpr usize kLeasePrelude = 1;
inline constexpr usize kLeaseBehind = 2;
// How many copies HostList::held_lately keeps (HELD_LATELY).
inline constexpr usize kHeldLately = 8;

// A fill of a submission done on the card, in the list's prelude (fill_late): the scratch chunk (borrowed: the
// list's scratch holds it) and the offset in it, the host copy and the offset in its buffer, the bytes.
struct CardFill {
  ID3D12Resource* chunk = nullptr;
  u64 at = 0;
  std::shared_ptr<shadow::Shadow> copy;
  u64 from = 0;
  u64 len = 0;
};

// What a submission's preludes move (by host copy) and the host copies their fills on the card read (by pointer).
struct PreludeNotes {
  std::vector<usize> moves;
  std::vector<usize> read;
};

// The text of a marker a list recorded, with the host GPU range a copy reads (address, bytes).
using Note = std::pair<std::string, std::optional<std::pair<u64, u64>>>;

// Memory of the list's scratch (HostList::scratch_view, scratch): the buffer it is in (lent, not counted: the list
// holds it until it is reset or released, never while a recording call holds the list; a caller that keeps it
// past its call takes a reference of its own) and the offset there (scratch: none), its host GPU address and
// where the CPU writes it.
struct ScratchPlace {
  ID3D12Resource* buffer = nullptr;
  u64 offset = 0;
  u64 gpu = 0;
  u8* data = nullptr;
};

struct HostList {
  // The host command list and the same as ID3D12GraphicsCommandList7: references the list holds where
  // owns_list (Host::new_list, host_lists.h), released first at its end (the Rust's field order); else borrowed.
  mutable ID3D12GraphicsCommandList* list = nullptr;
  mutable ID3D12GraphicsCommandList7* list7 = nullptr;
  mutable std::shared_ptr<async_lane::Recording> recording;

  bool owns_list = false;

  HostList() = default;
  // The Deferred's uploads, the scratch's chunks given back, the prelude's list released, the leases given back in
  // order, then the budget's buffers and the indirect scratch released (the Rust's drop order).
  ~HostList();
  HostList(const HostList&) = delete;
  HostList& operator=(const HostList&) = delete;

  // A command of the title's about to be recorded uses title texture `resource`, host copy `copy`, in a way that
  // needs legacy state `wanted`: noted that the list names it and whether it writes it, and a write for the copy
  // back; a texture of the layer's own is moved for the use. Whether the use is another than the list's last of it.
  bool uses(object::This resource, const std::shared_ptr<resource::HostTexture>& copy, u32 wanted) const;
  // How often a texture the list names went from another use to one that writes it.
  [[nodiscard]] u64 texture_writes() const noexcept;
  // (id, how often the last use of a texture it names changed).
  [[nodiscard]] std::pair<u64, u64> uses_key() const noexcept;
  // A barrier of the title's leaves the subresources `sub` of `copy` in host layout `layout` (`written`: the title
  // writes it there): kept for the submission, the texture named.
  void stated(const std::shared_ptr<resource::HostTexture>& copy, const std::array<u32, 6>& sub, u32 layout,
              bool written) const;
  // The list is submitted in the title's order: its textures are in the layouts its barriers leave them in.
  void layouts_submitted() const;
  // The host layout of a texture of one subresource at this point of the recording (none for any other).
  [[nodiscard]] std::optional<u32> layout_now(const resource::HostTexture& copy) const;
  // Before the close: every texture of the layer's own the list has out of its resting state goes back to it.
  void own_back() const;
  // The list's commands name a depth texture's twin: held until the list is reset.
  void holds_twin(const std::shared_ptr<resource::Twin>& twin) const;
  // Behind a barrier of the title's taking `sub` of depth texture `depth` into unordered access: its twin is given
  // what the texture holds.
  void twin_in(const std::shared_ptr<resource::HostTexture>& depth, const std::shared_ptr<resource::Twin>& twin,
               const std::array<u32, 6>& sub) const;
  // Ahead of one taking it out: the texture is given what shaders wrote to its twin (a depth plane's by a pass).
  void twin_out(const std::shared_ptr<resource::HostTexture>& depth, const std::shared_ptr<resource::Twin>& twin,
                const std::array<u32, 6>& sub) const;
  // Whether the list holds the plane pass's state (taken: asked once).
  [[nodiscard]] bool pass_state_left() const noexcept;
  // A submission takes this host list for a title list holding `repeat`; what it was told.
  void mark(Repeat repeat) const noexcept;
  [[nodiscard]] Repeat repeat() const noexcept;
  // The hudless copy the list recorded (0: none); taken at its submission.
  void mark_hudless(u64 id) const noexcept;
  [[nodiscard]] u64 hudless() const noexcept;
  u64 take_hudless() const noexcept;
  // A title list's (crate::list), not one of the layer's own.
  void mark_title() noexcept { title_ = true; }
  [[nodiscard]] bool is_title() const noexcept { return title_; }
  // A buffer or global barrier was recorded on the list.
  void noted_barrier() const noexcept;
  // The list recorded a ray-tracing traversal read (rt::structure, rt::heap_structures), or a write of
  // acceleration structures or the positions' pool (rt::copied, rt-7's builds): submissions on the other queue
  // are ordered against it (Touch, upstream larp #5507). Both mark the list dirty.
  void note_rt_read() const noexcept;
  void note_rt_write() const noexcept;
  // Nothing recorded since the list was opened does any work.
  [[nodiscard]] bool untouched() const;
  // untouched's names, and no buffer or global barrier or occlusion query either: the list may be left out.
  [[nodiscard]] bool skippable_after_steps() const;
  // A pipeline the list binds, for reports of slow submissions.
  void used_pipeline(std::string_view name) const;
  // Ordered snapshot for slow submissions and removal reports.
  [[nodiscard]] std::set<std::string, std::less<>> pipeline_names() const;
  // The list's number since its last reset; (it, the refreshes' epoch).
  [[nodiscard]] u64 id() const noexcept { return id_.load(std::memory_order_relaxed); }
  [[nodiscard]] std::pair<u64, u64> refresh_key() const noexcept {
    return {id(), refresh_epoch_.load(std::memory_order_relaxed)};
  }

  // ---- opening, closing, release (gpu-host-8b) ----
  // Closes the list: its queries and card budget closed out, the fills held for the close run, the layer's own
  // textures back at rest, its zones closed and its open PIX events ended; a list that does not close is the
  // layer's failure (host::fail). Its recording's allocator may take another list then.
  void close() const;
  // Opens the list for recording on one of this thread's allocators with nothing of its last recording kept
  // (cleared unless LARP_OPT_LIST_REUSE finds it clean). Only after its last submission finished, closed.
  void reset() const;
  // reset for a list given back or with nothing recorded since: opened, holding nothing it held.
  void open() const;
  // After its last submission finished, closed: what it kept goes and its recordings give their allocators back;
  // it holds nothing to run until opened again.
  void release() const;
  // Given back and not opened since: it is not to be run.
  [[nodiscard]] bool released() const;
  // At submission: the list that runs just before this one with the fills done on the card, if it has any
  // (borrowed: the list holds it); what it reads goes into `noted`.
  ID3D12GraphicsCommandList* prelude(PreludeNotes& noted) const;
  // For copyback: records the list that runs behind the submission this list ends (`record` fills it) and returns
  // it closed (borrowed: the list holds it); null: no list (Host::prelude_list gave none) or it did not record.
  ID3D12GraphicsCommandList* record_behind(const std::function<void(ID3D12GraphicsCommandList*)>& record) const;
  // With device-removed data on: notes the program the title's draw or dispatch about to be recorded runs
  // (what(context): its kind and the pipeline's name), a marker whose text the list keeps.
  void note_program(std::string (*what)(const void* context), const void* context) const;
  // A title's PIX SetMarker / BeginEvent of `name` (UTF-16, NULs left out, at most 1,024 units); with
  // device-removed data on the marker is noted as "pix: name". EndEvent only where one of the list's is open.
  void pix_set_marker(std::string_view name) const;
  void pix_begin_event(std::string_view name) const;
  void pix_end_event() const;
  // PIX BeginEvents open on the list.
  [[nodiscard]] u32 pix_depth() const noexcept { return pix_depth_.load(std::memory_order_relaxed); }

  // ---- scratch, uploads, budget (gpu-host-9a, host_scratch.cpp) ----
  // A mapped upload buffer of `size` bytes alive until the list is reset (the caller's reference; nullopt: none).
  [[nodiscard]] std::optional<std::pair<ID3D12Resource*, u8*>> upload(u64 size) const;
  // `len` bytes of upload memory (256-byte aligned) until the list is reset: the host GPU address and the CPU
  // pointer (nullopt: no host, or none could be made).
  [[nodiscard]] std::optional<std::pair<u64, u8*>> scratch(u64 len) const;
  // As scratch, with the buffer they are in (lent) and their offset there.
  [[nodiscard]] std::optional<ScratchPlace> scratch_view(u64 len) const;
  // Raw table words only. Other views and constant buffers keep 256-byte alignment.
  [[nodiscard]] std::optional<ScratchPlace> scratch_table(u64 len) const;
  // The bytes of scratch chunks the list holds now (after a reset: none).
  [[nodiscard]] u64 scratch_kept() const;
  // Clear's part: the scratch emptied, its chunks given back (HostListCalls::scratch_reset's real one).
  void scratch_reset() const;

  // ---- the Deferred (gpu-host-9b1, host_defer.cpp) ----
  // At the submission: `len` bytes copied from `src` to `dst` (title memory; the refreshes so far end).
  void defer_copy(u8* dst, const u8* src, usize len, StepFrom from) const;
  // A range of host copy `copy` brought up to date at the submission, once until a title copy intervenes;
  // exact: copied whole, apart from a plain refresh of the range; gpu_write: shaders write it, copied back.
  void defer_refresh(const std::shared_ptr<shadow::Shadow>& copy, usize address, usize len, u32 ask) const;
  void defer_exact(const std::shared_ptr<shadow::Shadow>& copy, usize address, usize len, u32 ask) const;
  void defer_gpu_write(const std::shared_ptr<shadow::Shadow>& copy, usize address, usize len) const;
  // A read back once the list has run: `buffer` (a reference handed over) to `dst`; the bytes of a row, the rows,
  // the title's pitch.
  void defer_read_back(ID3D12Resource* buffer, u8* dst, std::array<usize, 3> rows) const;
  // The first host texture written per title resource key since reset.
  [[nodiscard]] std::vector<std::pair<usize, std::shared_ptr<resource::HostTexture>>> wrote() const;
  // Copyback needs every distinct live source to match the registered footprint.
  [[nodiscard]] std::vector<std::pair<usize, std::shared_ptr<resource::HostTexture>>> wrote_for_copyback() const;
  void note_wrote(usize resource, const std::shared_ptr<resource::HostTexture>& copy) const;
  // Stores `what` (`bytes` of it) at `dst` once the list has run.
  void defer_write(u8* dst, queue::Written what, usize bytes) const;
  // The list ends at a bottom-of-pipe value write a queue may wait for; whether that was said since the reset.
  void end_at_write() const;
  [[nodiscard]] bool ends_at_write() const;
  // A buffer object used while a write lock on it is open, each once (whether this was the first); taken at the
  // submission.
  bool note_open_use(const std::shared_ptr<bufobj::Object>& object) const;
  [[nodiscard]] std::vector<std::shared_ptr<bufobj::Object>> take_open_uses() const;
  // Holds host copy `copy` until the reset, once: whether this was the list's first hold of it.
  bool hold_copy(const std::shared_ptr<shadow::Shadow>& copy) const;
  // Holds each non-null copy in `copies` until the reset under one deferred_mu lock and one reserve.
  void hold_copies(std::span<const std::shared_ptr<shadow::Shadow>* const> copies) const;
  [[nodiscard]] bool holds_copy_lately(const shadow::Shadow* copy) const noexcept {
    const usize at = reinterpret_cast<usize>(copy);
    return at != 0 && held_lately[(at >> 6) % kHeldLately].load(std::memory_order_relaxed) == at;
  }
  // Keeps `object` alive until the reset, once per list (a reference of the list's own).
  void keep(IUnknown* object) const;
  void keep_resource(ID3D12Resource* object) const;
  // Whether this is the list's first sight of `id` since its reset (among keep's ids).
  bool first(usize id) const;
  // Keeps `thing` until the list is reset.
  void hold(std::shared_ptr<void> thing) const;
  // Whether this is the first time since the reset that the list asks about `key` (a texture).
  bool first_use(usize key) const;
  // `work` run at the submission in order with the copies: it may write title memory (refreshes after it copy
  // again); host: it writes host memory only; host_read: and reads title memory [src, src + len).
  void defer(std::move_only_function<void()> work) const;
  void defer_host(std::move_only_function<void()> work) const;
  void defer_host_read(const u8* src, usize len, std::move_only_function<void()> work) const;
  // Whether the Deferred holds nothing that works (HostListCalls::deferred_empty's real one).
  [[nodiscard]] bool deferred_empty() const;

  // ---- card constants, fills and copyback's parts of the Deferred (gpu-host-9b2, host_backs.cpp) ----
  // `len` bytes of host copy `shadow` from title address `address` copied on the card where the list stands into
  // its device-local constants buffer: their GPU address (on 256 bytes), or none (no host, no buffer, no room).
  [[nodiscard]] std::optional<u64> card_constants(const shadow::Shadow& shadow, u64 address, u64 len) const;
  // The same as the buffer (a reference the caller takes) and the byte in it.
  [[nodiscard]] std::optional<std::pair<ID3D12Resource*, u64>> card_constants_at(const shadow::Shadow& shadow,
                                                                               u64 address, u64 len) const;
  // Clear's part: the card constants buffer free (HostListCalls::card_constants_reset's real one).
  void card_constants_reset() const;
  // A table root view of len bytes, copying only the available prefix.
  [[nodiscard]] std::optional<u64> padded_constants(ID3D12Resource* source, u64 offset, u64 available, u64 len) const;
  // Copies `len` bytes of title memory at `src` into the list's upload memory at `dst` when it is submitted (or at
  // its close where fillclose holds the fill).
  void defer_fill(u8* dst, const u8* src, usize len, StepFrom from) const;
  // For copyback: copies into textures' readback buffers recorded behind this submission; a readback object's
  // range the list declares written; the ranges so declared since the reset (a copy); copies of readback objects
  // recorded behind this submission.
  void defer_texture_backs(std::vector<copyback::Back> backs) const;
  void note_readback(const std::shared_ptr<shadow::Shadow>& shadow, usize address, usize len) const;
  [[nodiscard]] std::vector<copyback::readbacks::Writes> readback_writes() const;
  void defer_readback_backs(std::vector<copyback::readbacks::Back> backs) const;

  // ---- the submission's run of the Deferred (gpu-host-10, host_batch.cpp) ----
  // Runs the list's submission-time steps in order, refreshes gathered into `batch`; the card's plan
  // (host::late_plan) takes planned copies, fills and refreshes to the card. Whether the Deferred held work.
  bool run_deferred(host::Batch& batch) const;
  // A title buffer copy the plan takes to the card: both copies' ranges brought up to date, the destination's
  // declared written by this submission, the copy recorded for the list's prelude (nothing if either copy does
  // not hold its address).
  void copy_on_card(const std::shared_ptr<shadow::Shadow>& source, const std::shared_ptr<shadow::Shadow>& dest,
                    usize dst, usize src, usize len, host::Batch& batch) const;
  // The host address of the list's indirect-work budget, zeroed at each submission of the list from the first use
  // after a reset on (nullopt: none).
  [[nodiscard]] std::optional<u64> budget() const;
  // Before the list closes, if this recording charged the card's copy of the budget: its notes go to the mapped
  // words and it goes back to common (HostListCalls::card_budget_out's real one).
  void card_budget_out() const;
  // A device-local unordered-access buffer of at least `size` bytes for clamped indirect arguments, reused across
  // executions and resets (the caller's reference; null: none). One replaced is kept until the reset.
  [[nodiscard]] ID3D12Resource* indirect_scratch(u64 size) const;
  // A place of `size` bytes in it that no earlier clamp of this recording wrote: the buffer (the caller's
  // reference) and the offset.
  [[nodiscard]] std::optional<std::pair<ID3D12Resource*, u64>> indirect_slot(u64 size) const;

  // ---- state (the Rust's fields, each behind its own lock as there) ----
  // Recording calls claim these fields directly. Inspectors and lifecycle
  // operations use the same locks through their regular lock()/unlock().
  using OwnerLock = OwnerMutex::OwnerGuard;
  mutable OwnerMutex named_mu;
  // By host copy (its pointer).
  mutable FlatMap<usize, Named> named;
  mutable OwnerMutex entries_mu;
  mutable std::vector<Stated> entries;
  mutable std::mutex away_mu;
  // The layer's own textures out of their resting state, each with the state it is in.
  mutable std::vector<std::pair<std::shared_ptr<resource::HostTexture>, u32>> away;
  mutable std::atomic<bool> has_away{false};
  mutable std::atomic<bool> has_barrier{false};
  mutable std::mutex twins_mu;
  mutable std::unordered_map<usize, std::shared_ptr<resource::Twin>> twins;
  mutable std::atomic<bool> pass_state{false};
  mutable std::atomic<u64> uses_changed{0};
  mutable std::atomic<u64> texture_writes_{0};
  mutable OwnerMutex pipelines_mu;
  // Own the names until reset. Indices survive vector growth, including short strings.
  mutable FlatMap<u64, usize> pipeline_hashes;
  mutable std::vector<std::string> pipelines;
  mutable std::atomic<u8> repeat_{0};
  mutable std::atomic<u64> hudless_{0};
  mutable std::atomic<u64> id_{0};
  mutable std::atomic<u64> refresh_epoch_{0};
  // The card constants (gpu-host-9b2): declared before the Deferred, so let go after it, as the Rust's fields.
  mutable std::mutex card_constants_mu;
  mutable host::CardConstants card_constants_;
  // Separate destinations because card_constants_ can itself be the source.
  mutable std::vector<std::unique_ptr<host::CardConstants>> padded_;
  mutable std::optional<ScratchPlace> padding_zeros_;
  // Held while the Deferred (9b) is cleared or run at the close (HostListCalls deferred_clear/deferred_at_close are
  // called under it), and while held_lately is emptied.
  mutable OwnerMutex deferred_mu;
  // Copies the list holds, each at the place its address falls on, 0 for none (written under deferred_mu).
  mutable std::array<std::atomic<usize>, kHeldLately> held_lately{};
  // What the list does on the CPU when it is submitted (behind deferred_mu; host_defer.h).
  mutable host::Deferred deferred;
  // Upload memory for data the list's draws make, reused after a reset.
  mutable OwnerMutex scratch_mu;
  mutable host::Scratch scratch_;
  // Opened for recording and not cleared since.
  mutable std::atomic<bool> dirty{false};
  // note_rt_read, note_rt_write (cleared with the list).
  mutable std::atomic<bool> rt_read{false};
  mutable std::atomic<bool> rt_write{false};
  // The prelude's list (Host::prelude_list), asked once: a reference the list holds; null: none.
  mutable std::once_flag prelude_once;
  mutable ID3D12GraphicsCommandList* prelude_list = nullptr;
  // For copyback: the list that runs behind the submission this list ends (Host::prelude_list), asked once when
  // first needed: a reference the list holds; null: none (gpu-mods-c-7).
  mutable std::once_flag behind_once;
  mutable ID3D12GraphicsCommandList* behind_list = nullptr;
  // The leases of the list's recording, its prelude's and its list behind's (kLease*); the list's null once given
  // back.
  mutable std::mutex leases_mu;
  mutable std::array<std::unique_ptr<HeldLease>, 3> leases;
  // What the list's card copies read (9b): host copy, title addresses from and to.
  mutable std::mutex card_reads_mu;
  mutable std::vector<std::tuple<usize, usize, usize>> card_reads;
  // With fill_late: this submission's fills done on the card, in its prelude.
  mutable std::mutex card_fills_mu;
  mutable std::vector<CardFill> card_fills;
  // With copy_late: the ranges of host copies this submission's card copies write (copy, address, bytes), declared
  // as shaders' writes are; set anew at each submission (gpu-host-10).
  mutable std::mutex card_declared_mu;
  mutable std::vector<std::tuple<std::shared_ptr<shadow::Shadow>, usize, usize>> card_declared;
  // With refresh_late: the ranges of host copies this submission's card copies write from another copy (copy,
  // address, bytes, the other copy), kept closed until the flight lands; set anew at each submission.
  mutable std::mutex card_closed_mu;
  mutable std::vector<std::tuple<std::shared_ptr<shadow::Shadow>, usize, usize, std::shared_ptr<shadow::Shadow>>>
      card_closed;
  // The texts of the markers noted, in order (device-removed data).
  mutable std::mutex notes_mu;
  mutable std::vector<Note> notes;
  mutable std::atomic<u32> pix_depth_{0};
  // Counts the list in ALIVE[0] while it lives, in LISTS[3] until its first reset.
  mutable host::Counted alive;
  mutable cardzones::OnList zones;  // cardzones.rs's marks of the list and their timestamps
  mutable query::OnList queries;  // query.rs's occlusion queries of the list (query_record.h)
  // The indirect-work budget: a shader-writable word and the clamp's notes after it, in memory the CPU maps (a
  // reference held, the mapping), asked once; its copy in the card's own memory where the list can zero it
  // (null: none), asked once; the device-local scratch for clamped indirect arguments and its bytes.
  mutable std::once_flag budget_once;
  mutable std::optional<std::pair<ID3D12Resource*, usize>> budget_;
  mutable std::once_flag card_budget_once;
  mutable ID3D12Resource* card_budget_ = nullptr;
  mutable std::mutex indirect_mu;
  mutable std::optional<std::pair<ID3D12Resource*, u64>> indirect_args;

 private:
  // Opens `list` (this list, its prelude or its list behind: `side`) on one of this thread's allocators, the side's
  // last lease given back first; the error's text where it does not open.
  std::optional<std::string> open_side(usize side, ID3D12GraphicsCommandList* list) const;
  // The side was closed.
  void closed_side(usize side) const;
  // What the list kept for its last recording goes.
  void clear() const;
  // scratch and scratch_view: with `place`, the buffer too.
  enum class ScratchUse { General, Table };
  std::optional<ScratchPlace> scratch_at(u64 len, bool place, ScratchUse use = ScratchUse::General) const;
  // The budget's words in the card's own memory, if the list can zero them itself (WriteBufferImmediate).
  ID3D12Resource* make_card_budget() const;
  // Records the zeroing of the card's copy: common, written as a copy, then left for unordered access.
  void zero_card_budget(ID3D12Resource* card) const;
  // The destructor's parts (the Rust's field order).
  void let_go_scratch() const;
  void let_go_budget() const;
  // A marker command with `what` as its text, the text kept in order.
  void marker(std::string what, std::optional<std::pair<u64, u64>> range) const;
  void own_use(const std::shared_ptr<resource::HostTexture>& copy, u32 wanted) const;
  bool twin_copy(const std::shared_ptr<resource::HostTexture>& depth, const std::shared_ptr<resource::Twin>& twin,
                 const std::array<u32, 6>& sub, bool colour) const;

  bool title_ = false;
};

// Named callbacks let each hot call dispatch directly when its own standard
// implementation is installed. Other callbacks may be customized independently.
template <auto Standard>
inline auto draw_query(decltype(Standard) installed, const HostList* h) {
  if (installed == Standard) [[likely]] return Standard(h);
  return installed(h);
}
inline u64 draw_id(const HostList* h) { return h->id(); }
inline std::pair<u64, u64> draw_refresh_key(const HostList* h) { return h->refresh_key(); }
inline u64 draw_texture_writes(const HostList* h) { return h->texture_writes(); }
inline std::pair<u64, u64> draw_uses_key(const HostList* h) { return h->uses_key(); }
inline bool draw_pass_state_left(const HostList* h) { return h->pass_state_left(); }
inline void draw_note_program(const HostList* h, std::string (*what)(const void*), const void* context) {
  h->note_program(what, context);
}

}  // namespace larp::gpu::list

namespace larp::gpu::host {

// A legacy transition barrier of all of `resource`'s subresources, from legacy state `before` to `after` (the
// pointer borrowed): what transition() makes a D3D12_RESOURCE_BARRIER of.
struct Transition {
  ID3D12Resource* resource;
  u32 before;
  u32 after;
};

// What HostList calls outside host_list.cpp.
struct HostListCalls {
  // ID3D12GraphicsCommandList::ResourceBarrier on the list, of a transition() each. Unset: the real one
  // (host_list_win.cpp).
  void (*resource_barrier)(ID3D12GraphicsCommandList* list, std::span<const Transition> barriers) = nullptr;
  // perf_flags::opt_list_reuse. Unset: perf_flags'.
  bool (*opt_list_reuse)() = nullptr;
  // copyback::writes (copyback.rs is not ported; unset: its three lines, in host_list.cpp).
  bool (*copyback_writes)(u32 state) = nullptr;
  // barriers::depth_written and barriers::record_textures. Unset: barriers'.
  std::array<barriers::Texture, 2> (*depth_written)(const resource::HostTexture& depth) = nullptr;
  void (*record_textures)(ID3D12GraphicsCommandList* list, std::span<const barriers::Texture> textures) = nullptr;
  // twin_copy's warning, said once (tracing::warn!(?sub, text)). Unset: the log.
  void (*warn)(std::string_view text, const std::array<u32, 6>& sub) = nullptr;
  // Remember the first copy per resource key for wrote() and distinct live alternatives for copyback.
  void (*deferred_wrote)(const list::HostList& list, usize resource,
                         const std::shared_ptr<resource::HostTexture>& copy) = nullptr;
  bool (*deferred_empty)(const list::HostList& list) = nullptr;
  // query::OnList::has_work (the recording half of query.rs; unset: none);
  bool (*queries_has_work)(const list::HostList& list) = nullptr;
  // cardzones::own(list, what) (unset: nothing);
  void (*cardzones_own)(const list::HostList& list, const char* what) = nullptr;
  // query::outside(list, f) (unset: f run);
  void (*query_outside)(const list::HostList& list, const std::function<void()>& f) = nullptr;
  // host.rs's record_twin_copy and record_plane_pass (gpu-host-19; unset: nothing recorded).
  void (*record_twin_copy)(ID3D12GraphicsCommandList* list, const std::shared_ptr<resource::HostTexture>& depth,
                           const std::shared_ptr<resource::Twin>& twin, const std::array<u32, 6>& sub,
                           bool colour) = nullptr;
  void (*record_plane_pass)(ID3D12GraphicsCommandList* list, ID3D12Resource* depth, ID3D12Resource* plane) = nullptr;

  // ---- gpu-host-8b ----
  // The list's commands (unset: the real ones, host_list_win.cpp): EndEvent; Close, the windows crate's Error text
  // where it fails; SetMarker and BeginEvent (metadata, the UTF-16 text with its NUL, its bytes); a UAV barrier of
  // every resource; CopyBufferRegion; and Release of a list (the prelude's reference).
  void (*end_event)(ID3D12GraphicsCommandList* list) = nullptr;
  std::optional<std::string> (*close)(ID3D12GraphicsCommandList* list) = nullptr;
  void (*set_marker)(ID3D12GraphicsCommandList* list, u32 metadata, const u16* text, u32 bytes) = nullptr;
  void (*begin_event)(ID3D12GraphicsCommandList* list, u32 metadata, const u16* text, u32 bytes) = nullptr;
  void (*uav_barrier)(ID3D12GraphicsCommandList* list) = nullptr;
  void (*copy_buffer_region)(ID3D12GraphicsCommandList* list, ID3D12Resource* to, u64 to_at, ID3D12Resource* from,
                             u64 from_at, u64 bytes) = nullptr;
  void (*release_list)(ID3D12GraphicsCommandList* list) = nullptr;
  // allocators::open(DIRECT, list) inside submitzones::host: the lease, or the windows crate's Error text. Unset:
  // allocators'.
  std::expected<std::unique_ptr<list::HeldLease>, std::string> (*open_allocator)(ID3D12GraphicsCommandList* list) =
      nullptr;
  // host::fail: the layer cannot go on. Unset: host_report's. Where a stand-in returns, the list returns at once.
  void (*fail)(std::string what) = nullptr;
  // host.rs's dred_on. Unset: ReportHooks::dred_on (none: off).
  bool (*dred_on)() = nullptr;
  // Not ported yet, unset until their steps land (nothing done; the prelude: none):
  // query.rs's close(list) and reset(list);
  void (*query_close)(const list::HostList& list) = nullptr;
  void (*query_reset)(const list::HostList& list) = nullptr;
  // cardzones.rs's close(list), the list's zones' reset, layer(list, ahead, name) and layer_close(list);
  void (*cardzones_close)(const list::HostList& list) = nullptr;
  void (*zones_reset)(const list::HostList& list) = nullptr;
  void (*cardzones_layer)(ID3D12GraphicsCommandList* list, bool ahead, const char* name) = nullptr;
  void (*cardzones_layer_close)(ID3D12GraphicsCommandList* list) = nullptr;
  // HostList::card_budget_out (unset: HostList's, gpu-host-9a);
  void (*card_budget_out)(const list::HostList& list) = nullptr;
  // the Deferred's at_close.run(true) and its clear() (9b), called with deferred_mu held;
  void (*deferred_at_close)(const list::HostList& list) = nullptr;
  void (*deferred_clear)(const list::HostList& list) = nullptr;
  // the scratch emptied, its chunks given back (unset: HostList::scratch_reset, gpu-host-9a);
  void (*scratch_reset)(const list::HostList& list) = nullptr;
  // card_constants: the bytes used 0, not in the constant buffer state (9b);
  void (*card_constants_reset)(const list::HostList& list) = nullptr;
  // FILL_LATE[5] counted (12a);
  void (*fill_late_prelude)() = nullptr;
  // Host::prelude_list (15a): a new closed list, a reference the caller takes; null: none (or no host).
  ID3D12GraphicsCommandList* (*prelude_list)() = nullptr;
};
[[nodiscard]] const HostListCalls& host_list_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_host_list_calls(const HostListCalls& calls) noexcept;
[[nodiscard]] HostListCalls real_host_list_calls() noexcept;

// host.rs's transition (host_list_win.cpp): the D3D12_RESOURCE_BARRIER of `t`.
[[nodiscard]] D3D12_RESOURCE_BARRIER transition(const Transition& t) noexcept;

// host.rs's fresh_id: a number no earlier call gave, never 0 (a host list's id at each reset).
[[nodiscard]] u64 fresh_id() noexcept;

// Sets list.rs's, barriers.rs's, hudless.rs's and draw.rs's HostList entries from HostList (host_list_hooks.cpp),
// each table read first and its other entries kept.
void fill_list_hooks() noexcept;

namespace detail {
// Tests: twin_copy's warning may be said again.
void reset_list_said() noexcept;
}  // namespace detail

}  // namespace larp::gpu::host
