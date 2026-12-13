// host_submit.h's real calls (D3D12 and the functions of other steps on master) and fill_submit_hooks().
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#ifdef near
#undef near
#endif

#include <mutex>

#include "larp/core/log.h"
#include "larp/gpu/allocators.h"
#include "larp/gpu/copyback.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host_land.h"
#include "larp/gpu/host_late.h"
#include "larp/gpu/host_lists.h"
#include "larp/gpu/host_order.h"
#include "larp/gpu/host_relay.h"
#include "larp/gpu/host_relayback.h"
#include "larp/gpu/host_relayland.h"
#include "larp/gpu/host_removal.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_sends.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/host_submit.h"
#include "larp/gpu/host_texsends.h"
#include "larp/gpu/host_window.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/perf_flags.h"
#include "larp/gpu/pix.h"
#include "larp/gpu/poolheap.h"
#include "larp/gpu/queues.h"
#include "larp/gpu/slotfree.h"
#include "larp/gpu/sparse.h"
#include "larp/gpu/watch.h"

#ifdef _WIN32
#include <d3d12.h>
#endif

namespace larp::gpu::host {

SubmitCalls real_submit_calls() noexcept {
  SubmitCalls r;
  r.sweep = [](Host& h, bool late) { sweep(h, late); };
  r.settle = &settle;
  r.title_ordered = &title_ordered;
  r.graphics_lists = &graphics_lists;
  r.compute_lists = &compute_lists;
  r.compute_lists_no_flights = &compute_lists_no_flights;
  r.behind_fetch = &behind_fetch;
  r.working = &working;
  r.stood = &stood;
  r.submitting = [](u64 phase, usize lists) { submitting(phase, lists); };
  r.bury = [](u64 finished) { bury(finished); };
  r.plan_card_order = &plan_card_order;
  r.recheck_plan = &recheck_plan;
  r.late_blocked = &late_blocked;
  r.blocked_by = [](std::span<const std::pair<usize, usize>> written,
                    std::span<const std::tuple<usize, usize, usize>> by_copy,
                    SubmitCalls::Runs runs) { return blocked_by(written, by_copy, runs, false); };
  r.stale_under_flights = &stale_under_flights;
  r.flying = &flying;
  r.relay_wait = &relay_wait;
  r.late = &late;
  r.order = &order;
  r.sends_signal = &sends_signal;
  r.has_flights = &has_unwaited_flights;
  r.one_queue = &queues::one;
  r.send_groups = &send_groups;
  r.send_lists = &send_lists;
  r.object_send = &object_send;
  r.texture_send = &texture_send;
  r.pieces_send = &pieces_send;
  r.small_send = &small_send;
  r.small_and_heap_send = &small_and_heap_send;
  r.signal_copies = &signal_copies;
  r.behind_copies = &behind_copies;
  r.card_sent = &card_sent;
  r.sync_list = [](Host& h, u64 number) { return sync_list(h, number); };
  r.card_results_low = &card_results_low;
  r.card_before = &card_before;
  r.card_done = &card_done;
  r.card_back = [](Host& h, const CardPlan& plan, std::array<u64, 2>& submitted) {
    std::set<std::tuple<usize, usize, usize>> seen;
    card_back(h, plan, submitted, seen);
  };
  r.declared_writes = &declared_writes;
  r.hand_back = &hand_back;
  r.read_backs = &read_backs;
  r.touch_of = [](SubmitCalls::Runs runs, const CardPlan* card, const list::PreludeNotes& noted, u64 from) {
    std::vector<usize> copies;
    if (card != nullptr) {
      for (const CardRange& range : card->ranges) copies.push_back(reinterpret_cast<usize>(range.shadow.get()));
    }
    return Touch::of(runs, copies, noted, from);
  };
  r.removal_data = &removal_data;
  r.log_messages = [](const Host& h) { (void)log_messages(h); };
  r.last_notes = &last_notes;
  r.list_of = [](const list::HostList& l) -> ID3D12CommandList* { return l.list; };
  r.repeat = [](const list::HostList& l) { return l.repeat(); };
  r.is_title = [](const list::HostList& l) { return l.is_title(); };
  r.released = [](const list::HostList& l) { return l.released(); };
  r.skippable = [](const list::HostList& l) { return l.skippable_after_steps(); };
  r.ends_at_write = [](const list::HostList& l) { return l.ends_at_write(); };
  r.layouts_submitted = [](const list::HostList& l) { l.layouts_submitted(); };
  r.take_hudless = [](const list::HostList& l) { return l.take_hudless(); };
  r.run_deferred = [](const list::HostList& l, Batch& batch) { return l.run_deferred(batch); };
  r.flush = [](Batch& batch) { batch.flush(); };
  r.prelude = [](const list::HostList& l, list::PreludeNotes& noted) -> ID3D12CommandList* { return l.prelude(noted); };
  r.refreshes = [](const list::HostList& l,
                   const std::function<void(const shadow::Shadow& copy, usize address, usize len)>& f) {
    const std::lock_guard lock(l.deferred_mu);
    for (const Step& s : l.deferred.copies) {
      if (s.kind == Step::Kind::Refresh) f(*s.copy, s.src, s.len);
    }
  };
  r.backs = [](const list::HostList& l) {
    const std::lock_guard lock(l.deferred_mu);
    return l.deferred.backs;
  };
  r.writes = [](const list::HostList& l) {
    const std::lock_guard lock(l.deferred_mu);
    return l.deferred.writes;
  };
  r.card_closed = [](const list::HostList& l) {
    const std::lock_guard lock(l.card_closed_mu);
    return l.card_closed;
  };
  r.take_open_uses = [](const list::HostList& l) { return l.take_open_uses(); };
  r.pipelines = [](const list::HostList& l) {
    const std::lock_guard lock(l.pipelines_mu);
    return l.pipelines;
  };
  r.unwatched = [](const shadow::Shadow& copy) { return copy.unwatched(); };
  r.preparing = [](u64 number) { shadow::preparing(number); };
  r.take_snapshots = &shadow::take_snapshots;
  r.object_written = [](const bufobj::ObjectRef& object) { return shadow::object_written(object); };
  r.owned_sends_waiting = [] { return shadow::owned_sends_waiting(); };
  r.relay_fetched = [](u64 number) { shadow::relay_fetched(number); };
  r.ask_once = [](std::span<const std::pair<usize, usize>> ranges) { watch::ask_once(ranges); };
  r.ask_once_end = [] { watch::ask_once_end(); };
  r.make_waiting = [] { descriptor::make_waiting(); };
  r.slotfree_send = [] { slotfree::send(); };
  r.sparse_send = [] {
    sparse::send();
    if (poolheap::has_pending_tile_mappings()) {
      if (Host* h = host()) {
        tiles_send(*h, false, [](void* q) { poolheap::flush_tile_mappings(static_cast<ID3D12CommandQueue*>(q)); });
        geometry_tiles_sent(*h);
      }
    }
  };
  r.heapfeed_queued = [] { return heapfeed::queued(); };
  r.heapfeed_send = [](u64 number) { heapfeed::send(number); };
  r.layers_before = [](usize run, usize queue) { cardzones::layers_before(run, queue); };
  r.discard = [](const list::HostList& l) { cardzones::discard(l); };
  r.layers_sent = [](usize runs, usize queue) { return cardzones::layers_sent(runs, queue); };
  r.sent_at = [] { return cardzones::sent_at(); };
  r.layers_unread = [] { cardzones::layers_unread(); };
  r.skipped = [] { allocators::skipped(); };
  r.hudless_submitted = [](u64 id) { hudless::submitted(id); };
  r.pix_capturing = [] { return pix::capturing(); };
  r.opt_skip_untouched_lists = [] { return perf_flags::opt_skip_untouched_lists(); };
  r.opt_copy_batch = [] { return perf_flags::opt_copy_batch(); };
  r.copyback_behind = [](SubmitCalls::Runs runs, u64 number, std::vector<usize>& moved) -> ID3D12CommandList* {
    return copyback::behind(runs, number, moved);
  };
  r.in_class = [](const bufobj::Object& object) { return object.in_class(); };
  r.lock_event = [](const bufobj::Object& object) { bufobj::lock_event(object); };
  r.sent_at_submission = [](u64 bytes) { bufobj::sent_at_submission(bytes); };
  r.write = [](const queue::Written& what, usize at, usize bytes) { what.write(reinterpret_cast<u8*>(at), bytes); };
  r.set_event = [](Host& h, u64 value) -> std::expected<void, WinError> {
    const HRESULT hr = static_cast<ID3D12Fence*>(h.fences[queues::kGraphics])
                           ->SetEventOnCompletion(value, static_cast<HANDLE>(h.event));
    if (FAILED(hr)) return std::unexpected(error_from_thread(static_cast<i32>(hr)));
    return {};
  };
  r.wait_event = [](Host& h) -> std::expected<u64, WinError> {
    const DWORD status = WaitForSingleObject(static_cast<HANDLE>(h.event), INFINITE);
    if (status != WAIT_OBJECT_0) {
      const HRESULT hr = status == WAIT_FAILED ? HRESULT_FROM_WIN32(GetLastError()) : E_UNEXPECTED;
      return std::unexpected(error_from_hresult(static_cast<i32>(hr)));
    }
    return static_cast<ID3D12Fence*>(h.fences[queues::kGraphics])->GetCompletedValue();
  };
  r.removed = [](Host& h) { return FAILED(h.device->GetDeviceRemovedReason()); };
  r.now_us = [] { return now_us(); };
  r.say = [](bool error, std::string_view text) {
    log_text(error ? Level::Error : Level::Warn, "larp_gpu::host", text);
  };
  r.fail = [](std::string what) { fail(std::move(what)); };
  return r;
}

void fill_submit_hooks() noexcept {
  ExecuteCalls e = execute_calls();
  e.submit = &submit;
  set_execute_calls(e);
}

}  // namespace larp::gpu::host
