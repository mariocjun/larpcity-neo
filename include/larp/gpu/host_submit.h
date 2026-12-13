// host.rs's Host::submit (larp-gpu at 06c7b857 with patch upstream/0104, host.rs 10866-11578 of the patched file,
// gpu-host-18b): one submission of closed host lists to a host queue, from the sweep to the copy-back: the flights
// before it settled as far as it needs (late), the write-watch asked once, the lists' submission-time steps run, the
// layer's copies sent ahead of it, its order behind the other host queue's work; then sent ahead (late: the
// submission lock, still held, and the Sent, for the line of flights) or run and waited for, with what its shaders
// wrote put back.
//
// Differences from the Rust: a free function taking the Host; every call outside this file (the other steps of
// host.rs, the other modules, a host list's state, D3D12, the clock, the log) is a SubmitCalls entry whose real one
// is the function on master. Lists that run are borrowed pointers (an upcast of the host list's, where the Rust's
// cast could fail and leave a hole), the waits recorded anew references held to the end. Not here: what only a
// diagnostics build has (copystat, heapfeed::Submitting, ReadSettle, barriers::submitted, bufobj::submitting and
// check::sweep, the timing run's groups, the 5 s look at lists not finished), and the release build's no-ops
// (vmcalls' phases, queues::submitted/repeated).
//
// Include it after shadow_copy.h and shadow_lookup.h: the <windows.h> it brings defines `small`.
#pragma once

#include <array>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/gpu/bufobj.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_defer.h"
#include "larp/gpu/host_device.h"
#include "larp/gpu/host_execute.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_touch.h"
#include "larp/gpu/list.h"
#include "larp/gpu/queue.h"

struct ID3D12CommandList;

namespace larp::gpu::host {

// What Host::submit calls outside host_submit.cpp. Unset: the real ones (host_submit_win.cpp).
struct SubmitCalls {
  using Runs = std::span<const list::HostList* const>;
  // ---- host.rs's other steps ----
  // host_execute.h's sweep, settle, title_ordered, graphics_lists, compute_lists(_no_flights) and behind_fetch.
  void (*sweep)(Host& host, bool late) = nullptr;
  void (*settle)(Host& host, std::array<u64, 2>& submitted, usize why) = nullptr;
  u64 (*title_ordered)(Host& host, usize queue, std::array<u64, 2> after) = nullptr;
  void (*graphics_lists)(Host& host, const Touch& touch, u64 floor) = nullptr;
  void (*compute_lists)(Host& host, const Touch& touch, u64 title, u64 floor, bool setup) = nullptr;
  void (*compute_lists_no_flights)(Host& host, u64 title, bool setup) = nullptr;
  void (*behind_fetch)(Host& host) = nullptr;
  // host_report.h's working and stood; host_retire.h's submitting and bury.
  bool (*working)(bool on) = nullptr;
  void (*stood)(u64 since) = nullptr;
  void (*submitting)(u64 phase, usize lists) = nullptr;
  void (*bury)(u64 finished) = nullptr;
  // host_plan.h's plan_card_order and recheck_plan; host_settle.h's late_blocked, blocked_by (not counted),
  // stale_under_flights and flying; host_land.h's relay_wait; host_flights.h's late.
  void (*plan_card_order)(Runs runs) = nullptr;
  bool (*recheck_plan)() = nullptr;
  std::optional<usize> (*late_blocked)(Runs runs) = nullptr;
  std::optional<usize> (*blocked_by)(std::span<const std::pair<usize, usize>> written,
                                     std::span<const std::tuple<usize, usize, usize>> by_copy, Runs runs) = nullptr;
  bool (*stale_under_flights)(Runs runs) = nullptr;
  bool (*flying)() = nullptr;
  void (*relay_wait)(usize why, const std::function<bool(const Line&)>& done) = nullptr;
  bool (*late)() = nullptr;
  // host_order.h's order, sends_signal, has_flights, send_groups and send_lists.
  bool (*order)(Host& host, usize queue, u64 value, usize why) = nullptr;
  void (*sends_signal)(Host& host, std::array<u64, 2>& submitted, bool late) = nullptr;
  bool (*has_flights)(Host& host, usize of, u64 floor) = nullptr;
  bool (*one_queue)() = nullptr;
  std::expected<std::pair<std::vector<u64>, u64>, WinError> (*send_groups)(
      Host& host, std::array<u64, 2>& submitted, usize queue, std::span<ID3D12CommandList* const> lists,
      std::span<const usize> ends) = nullptr;
  std::expected<u64, WinError> (*send_lists)(Host& host, std::array<u64, 2>& submitted, usize queue,
                                             std::span<ID3D12CommandList* const> lists) = nullptr;
  // host_texsends.h's object_send and texture_send; host_sends.h's pieces_send, small_send, small_and_heap_send,
  // signal_copies, behind_copies and card_sent.
  void (*object_send)(Host& host, u64 number) = nullptr;
  void (*texture_send)(Host& host, u64 number) = nullptr;
  void (*pieces_send)(Host& host, u64 number) = nullptr;
  void (*small_send)(Host& host, u64 number) = nullptr;
  void (*small_and_heap_send)(Host& host, u64 number) = nullptr;
  void (*signal_copies)(Host& host) = nullptr;
  void (*behind_copies)(Host& host, usize queue) = nullptr;
  void (*card_sent)(Host& host, usize queue) = nullptr;
  // host_lists.h's sync_list (a reference, let go with PlanCalls::release).
  ID3D12CommandList* (*sync_list)(Host& host, u64 number) = nullptr;
  // host_relay.h's card_results_low, card_before and card_done; host_relayland.h's card_back (nothing seen yet).
  bool (*card_results_low)() = nullptr;
  std::optional<CardPlan> (*card_before)(Host& host, std::span<const Declared> back, bool flown) = nullptr;
  void (*card_done)(CardPlan plan) = nullptr;
  void (*card_back)(Host& host, const CardPlan& plan, std::array<u64, 2>& submitted) = nullptr;
  // host_late.h's declared_writes, hand_back and read_backs.
  std::vector<Declared> (*declared_writes)(Runs runs) = nullptr;
  void (*hand_back)(std::span<const Declared> back) = nullptr;
  void (*read_backs)(const list::HostList& list) = nullptr;
  // host_touch.h's Touch::of, with the copies the plan's compare reads.
  Touch (*touch_of)(Runs runs, const CardPlan* card, const list::PreludeNotes& noted, u64 from) = nullptr;
  // host_removal.h's removal_data and log_messages; host_window.h's last_notes.
  std::string (*removal_data)(const Host& host, Runs runs) = nullptr;
  void (*log_messages)(const Host& host) = nullptr;
  std::string (*last_notes)(Runs runs) = nullptr;
  // ---- a host list's ----
  // HostList::list as a command list (borrowed); repeat; is_title; released; skippable_after_steps; ends_at_write;
  // layouts_submitted; take_hudless.
  ID3D12CommandList* (*list_of)(const list::HostList& list) = nullptr;
  list::Repeat (*repeat)(const list::HostList& list) = nullptr;
  bool (*is_title)(const list::HostList& list) = nullptr;
  bool (*released)(const list::HostList& list) = nullptr;
  bool (*skippable)(const list::HostList& list) = nullptr;
  bool (*ends_at_write)(const list::HostList& list) = nullptr;
  void (*layouts_submitted)(const list::HostList& list) = nullptr;
  u64 (*take_hudless)(const list::HostList& list) = nullptr;
  // HostList::run_deferred; Batch::flush; HostList::prelude as a command list (borrowed; null: none).
  bool (*run_deferred)(const list::HostList& list, Batch& batch) = nullptr;
  void (*flush)(Batch& batch) = nullptr;
  ID3D12CommandList* (*prelude)(const list::HostList& list, list::PreludeNotes& noted) = nullptr;
  // Its Deferred's plain refreshes, in order (copy, address, bytes); its read-backs; its bottom-of-pipe writes; its
  // ranges kept closed; its open uses, taken; its pipelines.
  void (*refreshes)(const list::HostList& list,
                    const std::function<void(const shadow::Shadow& copy, usize address, usize len)>& f) = nullptr;
  std::vector<Back> (*backs)(const list::HostList& list) = nullptr;
  std::vector<DeferredWrite> (*writes)(const list::HostList& list) = nullptr;
  std::vector<std::tuple<std::shared_ptr<shadow::Shadow>, usize, usize, std::shared_ptr<shadow::Shadow>>> (
      *card_closed)(const list::HostList& list) = nullptr;
  std::vector<bufobj::ObjectRef> (*take_open_uses)(const list::HostList& list) = nullptr;
  std::set<std::string, std::less<>> (*pipelines)(const list::HostList& list) = nullptr;
  // ---- other modules ----
  // Shadow::unwatched; shadow::preparing, take_snapshots, object_written, owned_sends_waiting, relay_fetched.
  bool (*unwatched)(const shadow::Shadow& copy) = nullptr;
  void (*preparing)(u64 number) = nullptr;
  void (*take_snapshots)() = nullptr;
  bufobj::Closed (*object_written)(const bufobj::ObjectRef& object) = nullptr;
  bool (*owned_sends_waiting)() = nullptr;
  void (*relay_fetched)(u64 number) = nullptr;
  // watch::ask_once and ask_once_end.
  void (*ask_once)(std::span<const std::pair<usize, usize>> ranges) = nullptr;
  void (*ask_once_end)() = nullptr;
  // descriptor::make_waiting, slotfree::send, sparse::send, heapfeed::queued and send.
  void (*make_waiting)() = nullptr;
  void (*slotfree_send)() = nullptr;
  void (*sparse_send)() = nullptr;
  bool (*heapfeed_queued)() = nullptr;
  void (*heapfeed_send)(u64 number) = nullptr;
  // cardzones::layers_before, discard, layers_sent, sent_at and layers_unread.
  void (*layers_before)(usize run, usize queue) = nullptr;
  void (*discard)(const list::HostList& list) = nullptr;
  std::vector<cardzones::Layer> (*layers_sent)(usize runs, usize queue) = nullptr;
  cardzones::Sending (*sent_at)() = nullptr;
  void (*layers_unread)() = nullptr;
  // allocators::skipped, hudless::submitted, pix::capturing, perf_flags' two.
  void (*skipped)() = nullptr;
  void (*hudless_submitted)(u64 id) = nullptr;
  bool (*pix_capturing)() = nullptr;
  bool (*opt_skip_untouched_lists)() = nullptr;
  bool (*opt_copy_batch)() = nullptr;
  // copyback::behind as a command list (borrowed; null: none).
  ID3D12CommandList* (*copyback_behind)(Runs runs, u64 number, std::vector<usize>& moved) = nullptr;
  // bufobj's Object::in_class, lock_event and sent_at_submission.
  bool (*in_class)(const bufobj::Object& object) = nullptr;
  void (*lock_event)(const bufobj::Object& object) = nullptr;
  void (*sent_at_submission)(u64 bytes) = nullptr;
  // queue::Written::write.
  void (*write)(const queue::Written& what, usize at, usize bytes) = nullptr;
  // ---- D3D12, the clock, the log ----
  // The graphics queue's fence: SetEventOnCompletion(value, Host::event); WaitForSingleObject(Host::event, INFINITE).
  std::expected<void, WinError> (*set_event)(Host& host, u64 value) = nullptr;
  // A successful event wait returns the graphics fence's observed completion value.
  std::expected<u64, WinError> (*wait_event)(Host& host) = nullptr;
  // device.GetDeviceRemovedReason() failed.
  bool (*removed)(Host& host) = nullptr;
  // std::time::Instant: microseconds of host_report's clock (now_us, stood's).
  u64 (*now_us)() = nullptr;
  // tracing::error! (error) or tracing::warn!, module larp_gpu::host.
  void (*say)(bool error, std::string_view text) = nullptr;
  // host::fail (host_report's). It does not return (a stand-in that returns: submit returns none at once).
  void (*fail)(std::string what) = nullptr;
};

[[nodiscard]] const SubmitCalls& submit_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_submit_calls(const SubmitCalls& calls) noexcept;
[[nodiscard]] SubmitCalls real_submit_calls() noexcept;

// Host::submit: runs closed lists `runs` on host queue `queue` (not late: the graphics queue). `after`: per host
// queue, the value of its fence the title's waits put the submission behind. `own`: a submission of the layer's own.
// late: sent and not waited for, what comes back is the submission lock and what the line of flights keeps; else it
// has run, and nothing comes back.
Submitted submit(Host& host, std::span<const list::HostList* const> runs, bool late, bool own, usize queue,
                 std::array<u64, 2> after);

// Points ExecuteCalls::submit at submit (after fill_execute_hooks' step's table is in place). Only host-21 calls it.
void fill_submit_hooks() noexcept;

}  // namespace larp::gpu::host
