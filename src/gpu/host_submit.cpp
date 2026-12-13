// host.rs's Host::submit (gpu/host_submit.h); every outside call through SubmitCalls.
// shadow_copy.h first: <windows.h> (host_cardwork.h's) defines `small`.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_submit.h"
#include "larp/gpu/async_route.h"

#include <algorithm>
#include <format>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_removal.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/queues.h"
#include "larp/gpu/submitzones.h"

namespace larp::gpu::host {

namespace {

SubmitCalls filled(const SubmitCalls& calls) {
  const SubmitCalls real = real_submit_calls();
  SubmitCalls r = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(r.sweep, real.sweep);
  fill(r.settle, real.settle);
  fill(r.title_ordered, real.title_ordered);
  fill(r.graphics_lists, real.graphics_lists);
  fill(r.compute_lists, real.compute_lists);
  fill(r.compute_lists_no_flights, real.compute_lists_no_flights);
  fill(r.behind_fetch, real.behind_fetch);
  fill(r.working, real.working);
  fill(r.stood, real.stood);
  fill(r.submitting, real.submitting);
  fill(r.bury, real.bury);
  fill(r.plan_card_order, real.plan_card_order);
  fill(r.recheck_plan, real.recheck_plan);
  fill(r.late_blocked, real.late_blocked);
  fill(r.blocked_by, real.blocked_by);
  fill(r.stale_under_flights, real.stale_under_flights);
  fill(r.flying, real.flying);
  fill(r.relay_wait, real.relay_wait);
  fill(r.late, real.late);
  fill(r.order, real.order);
  fill(r.sends_signal, real.sends_signal);
  fill(r.has_flights, real.has_flights);
  fill(r.one_queue, real.one_queue);
  fill(r.send_groups, real.send_groups);
  fill(r.send_lists, real.send_lists);
  fill(r.object_send, real.object_send);
  fill(r.texture_send, real.texture_send);
  fill(r.pieces_send, real.pieces_send);
  fill(r.small_send, real.small_send);
  fill(r.small_and_heap_send, real.small_and_heap_send);
  fill(r.signal_copies, real.signal_copies);
  fill(r.behind_copies, real.behind_copies);
  fill(r.card_sent, real.card_sent);
  fill(r.sync_list, real.sync_list);
  fill(r.card_results_low, real.card_results_low);
  fill(r.card_before, real.card_before);
  fill(r.card_done, real.card_done);
  fill(r.card_back, real.card_back);
  fill(r.declared_writes, real.declared_writes);
  fill(r.hand_back, real.hand_back);
  fill(r.read_backs, real.read_backs);
  fill(r.touch_of, real.touch_of);
  fill(r.removal_data, real.removal_data);
  fill(r.log_messages, real.log_messages);
  fill(r.last_notes, real.last_notes);
  fill(r.list_of, real.list_of);
  fill(r.repeat, real.repeat);
  fill(r.is_title, real.is_title);
  fill(r.released, real.released);
  fill(r.skippable, real.skippable);
  fill(r.ends_at_write, real.ends_at_write);
  fill(r.layouts_submitted, real.layouts_submitted);
  fill(r.take_hudless, real.take_hudless);
  fill(r.run_deferred, real.run_deferred);
  fill(r.flush, real.flush);
  fill(r.prelude, real.prelude);
  fill(r.refreshes, real.refreshes);
  fill(r.backs, real.backs);
  fill(r.writes, real.writes);
  fill(r.card_closed, real.card_closed);
  fill(r.take_open_uses, real.take_open_uses);
  fill(r.pipelines, real.pipelines);
  fill(r.unwatched, real.unwatched);
  fill(r.preparing, real.preparing);
  fill(r.take_snapshots, real.take_snapshots);
  fill(r.object_written, real.object_written);
  fill(r.owned_sends_waiting, real.owned_sends_waiting);
  fill(r.relay_fetched, real.relay_fetched);
  fill(r.ask_once, real.ask_once);
  fill(r.ask_once_end, real.ask_once_end);
  fill(r.make_waiting, real.make_waiting);
  fill(r.slotfree_send, real.slotfree_send);
  fill(r.sparse_send, real.sparse_send);
  fill(r.heapfeed_queued, real.heapfeed_queued);
  fill(r.heapfeed_send, real.heapfeed_send);
  fill(r.layers_before, real.layers_before);
  fill(r.discard, real.discard);
  fill(r.layers_sent, real.layers_sent);
  fill(r.sent_at, real.sent_at);
  fill(r.layers_unread, real.layers_unread);
  fill(r.skipped, real.skipped);
  fill(r.hudless_submitted, real.hudless_submitted);
  fill(r.pix_capturing, real.pix_capturing);
  fill(r.opt_skip_untouched_lists, real.opt_skip_untouched_lists);
  fill(r.opt_copy_batch, real.opt_copy_batch);
  fill(r.copyback_behind, real.copyback_behind);
  fill(r.in_class, real.in_class);
  fill(r.lock_event, real.lock_event);
  fill(r.sent_at_submission, real.sent_at_submission);
  fill(r.write, real.write);
  fill(r.set_event, real.set_event);
  fill(r.wait_event, real.wait_event);
  fill(r.removed, real.removed);
  fill(r.now_us, real.now_us);
  fill(r.say, real.say);
  fill(r.fail, real.fail);
  return r;
}

SubmitCalls& table() {
  static SubmitCalls calls = filled(SubmitCalls{});
  return calls;
}

using Range = std::pair<usize, usize>;

// std::time::Instant::elapsed and Duration::saturating_sub, in microseconds.
u64 saturating_sub(u64 a, u64 b) noexcept { return a > b ? a - b : 0; }
u64 since(u64 started) { return saturating_sub(table().now_us(), started); }

usize saturating_add(usize a, usize b) noexcept { return b > ~usize{0} - a ? ~usize{0} : a + b; }
usize saturating_mul(usize a, usize b) noexcept { return a != 0 && b > ~usize{0} / a ? ~usize{0} : a * b; }

// `{:?}` of a set of strings.
std::string debug_names(const std::set<std::string, std::less<>>& names) {
  std::string out = "{";
  for (const std::string& n : names) {
    if (out.size() > 1) out += ", ";
    out += detail::debug_str(n);
  }
  return out + "}";
}

// What one asking of the write watch covers: per host copy the span of its refreshed ranges, and the spans. The
// submitting thread's, reused from submission to submission.
struct AskScratch {
  std::unordered_map<usize, Range> spans;
  std::vector<Range> ranges;
};

// The flights that may write what `runs` read have landed.
std::function<bool(const Line&)> unblocked(std::span<const list::HostList* const> runs) {
  return [runs](const Line& line) { return !table().blocked_by(line.written, line.by_copy, runs); };
}

}  // namespace

const SubmitCalls& submit_calls() noexcept { return table(); }
void set_submit_calls(const SubmitCalls& calls) noexcept { table() = filled(calls); }

Submitted submit(Host& host, std::span<const list::HostList* const> runs, bool late, bool own, usize queue,
                 std::array<u64, 2> after) {
  using submitzones::Place;
  const SubmitCalls& k = table();
  if (!late) queue = queues::kGraphics;
  // The profiler's zones of the stages from here to the return.
  const auto zones = submitzones::submission();
  submitzones::to(Place::Sweep);
  k.sweep(host, late);
  submitzones::to(Place::Lock);
  ActiveGuard active = enter_submit_guard();
  // One submission at a time from preparation to copy-back: snapshots and the ranges shaders write are per host
  // copy, not per submission.
  std::unique_lock lock(host.submitted.lock);
  std::array<u64, 2>& submitted = host.submitted.value;
  submitzones::to(Place::Plan);
  const bool was_working = k.working(true);
  k.submitting(1, runs.size());
  // Flights in the air (late): a submission that is waited for settles them first, one sent ahead only if preparing
  // it reads what they write.
  if (late) {
    k.plan_card_order(runs);
  } else {
    late_plan().planned.clear();
  }
  submitzones::to(Place::Blocked);
  if (!late) {
    k.settle(host, submitted, WHY_SYNC);
  } else if (const std::optional<usize> why = k.late_blocked(runs)) {
    if (*why == WHY_READ) {
      // Only until the flights that may write what is read have landed: their copy-back's end, not the card's other
      // work.
      k.relay_wait(*why, unblocked(runs));
    } else {
      k.settle(host, submitted, *why);
    }
  }
  submitzones::to(Place::Begin);
  const bool behind = late && k.flying();
  // The slots that waited for a texture's host copy, before the lists that may read them run.
  k.make_waiting();
  // The title's freed view slots whose lists have finished go back to its pool.
  k.slotfree_send();
  const u64 number = std::move(active).advance_started();
  // The graphics queue's work of this submission (its sends, and its lists if they run there) goes behind a compute
  // flight the title's value waits before it wait for. Otherwise it waits for compute flights only where a send or
  // the lists touch what they touch (graphics_send, graphics_lists). Compute lists go behind the graphics queue's
  // work they need, and no more (compute_lists).
  // In one-queue mode even future title lists go through kGraphics. No
  // other host queue can ask for the flight's Touch. Keep copy-queue
  // waits, intra-list sync and all completion fences in their usual order.
  const bool single = queue == queues::kGraphics && after[queues::kCompute] == 0 &&
                      submitted[queues::kCompute] == 0 && k.one_queue();
  if (!single && queue == queues::kGraphics)
    k.order(host, queues::kGraphics, after[queues::kCompute], queues::kWhyTitle);
  const u64 floor = single ? 0 : k.title_ordered(host, queue, after);
  // A title list with a wait for earlier work (its setup lists): the submission goes behind everything submitted
  // before it on both host queues (on the compute queue at compute_lists); on its own queue the wait is the list's,
  // recorded anew where the list was submitted before with no reset (sync_list).
  const bool setup = !single && std::any_of(runs.begin(), runs.end(), [&](const list::HostList* r) {
    return k.repeat(*r).syncs;
  });
  if (setup && queue == queues::kGraphics) {
    k.order(host, queues::kGraphics, submitted[queues::kCompute], queues::kWhySetup);
  }
  // Uploads into title texture objects at the title's events (the video planes): on the queue ahead of every list
  // of this submission.
  k.object_send(host, number);
  // The ranges shaders write are counted for it (with the relay).
  k.preparing(number);
  const u64 started = k.now_us();
  std::vector<ID3D12CommandList*> lists;
  lists.reserve(2 * runs.size());
  const bool route = queue == queues::kCompute && host.async;
  std::vector<ID3D12CommandList*> mirrors;
  // The references sync_list gave, held until the lists are on the queue.
  std::vector<Held<ID3D12CommandList>> syncs;
  // The submitting thread's Batch, its capacity reused across submissions.
  thread_local Batch batch_pool;
  Batch batch = std::exchange(batch_pool, Batch{});
  // The time a settle of flights takes inside this preparing: the wait for the card and the copy-back have their own
  // places on the frame line.
  u64 settled = 0;
  submitzones::to(Place::AskOnce);
  // One write-watch asking for everything the submission refreshes: per copy, the span of its refreshed ranges.
  {
    thread_local AskScratch scratch;
    auto& [spans, ranges] = scratch;
    spans.clear();
    ranges.clear();
    auto add_span = [&spans, &k](const shadow::Shadow& copy, usize a, usize b) {
      if (k.unwatched(copy)) return;
      const auto [at, fresh] = spans.try_emplace(reinterpret_cast<usize>(&copy), a, b);
      if (!fresh) at->second = {std::min(at->second.first, a), std::max(at->second.second, b)};
    };
    for (const list::HostList* list : runs) {
      k.refreshes(*list, [&](const shadow::Shadow& copy, usize address, usize len) {
        add_span(copy, address, address + len);
      });
    }
    // The sources of steps done on the card (copy_late, refresh_late): whether the title wrote them under the
    // flights' writes is told by this asking.
    for (const auto& [step, planned] : late_plan().planned) {
      switch (planned.kind) {
        case Planned::Kind::Copy:
          add_span(*planned.source, planned.a, planned.a + planned.b);
          break;
        case Planned::Kind::Refresh:
          for (const auto& [w, a, b] : planned.pieces) add_span(*w, a, b);
          break;
        case Planned::Kind::Fill:
          add_span(*planned.source, planned.b, planned.c);
          break;
        case Planned::Kind::Wait:
          break;
      }
    }
    for (const auto& [copy, span] : spans) ranges.push_back(span);
    k.ask_once(ranges);
    // Steps planned for the card whose source the title wrote under the flights' writes: off the plan, and if that
    // blocks the submission now, the wait it would have had before its steps (only for the flights that write what
    // it reads), and the asking again (the landing wrote title memory).
    if (late && k.recheck_plan() && k.late_blocked(runs) == WHY_READ) {
      const u64 settling = k.now_us();
      k.relay_wait(WHY_READ, unblocked(runs));
      const u64 waited = since(settling);
      batch_counters().card_order[7].fetch_add(waited, std::memory_order_relaxed);
      settled += waited;
      k.ask_once(ranges);
    }
    // Behind flights: the title wrote memory that a flight's shaders may write too, and this submission refreshes
    // it. The flights are settled, and the asking made again: the copy-back wrote title memory, which other copies
    // of it must see.
    if (behind && k.stale_under_flights(runs)) {
      const u64 settling = k.now_us();
      k.settle(host, submitted, WHY_STALE);
      settled += since(settling);
      k.ask_once(ranges);
    }
  }
  list::PreludeNotes noted;
  // Where groups of `lists` end (send_groups), and per run the group its list is in.
  std::vector<usize> ends;
  std::vector<usize> groups_of;
  groups_of.reserve(runs.size());
  const bool any_waits = std::any_of(late_plan().planned.begin(), late_plan().planned.end(),
                                     [](const auto& p) { return p.second.kind == Planned::Kind::Wait; });
  for (usize i = 0; i < runs.size(); ++i) {
    const list::HostList& list = *runs[i];
    submitzones::to(Place::Steps);
    // Fills of this list to be done on the CPU once the flights that write their bytes have landed (fill_late):
    // waited for here, with no list's steps under way.
    if (any_waits) {
      std::vector<Range> waits;
      for (const auto& [step, p] : late_plan().planned) {
        if (p.kind == Planned::Kind::Wait && p.a == i) waits.emplace_back(p.b, p.c);
      }
      if (!waits.empty()) {
        auto met = [&waits](const Line& line) {
          return std::any_of(waits.begin(), waits.end(),
                             [&](const Range& w) { return touches(line.written, w.first, w.second); });
        };
        bool meets = false;
        {
          const std::lock_guard line_lock(line_mutex());
          meets = met(line_locked());
        }
        if (meets) {
          const u64 waiting = k.now_us();
          k.relay_wait(WHY_READ, [&met](const Line& line) { return !met(line); });
          const u64 waited = since(waiting);
          batch_counters().fill_late[1].fetch_add(1, std::memory_order_relaxed);
          batch_counters().fill_late[2].fetch_add(waited, std::memory_order_relaxed);
          settled += waited;
        }
      }
    }
    const bool had_deferred = k.run_deferred(list, batch);
    submitzones::to(Place::Preludes);
    const list::Repeat repeat = k.repeat(list);
    if (repeat.again && repeat.syncs) {
      if (ID3D12CommandList* sync = k.sync_list(host, number)) {
        syncs.emplace_back(sync);
        lists.push_back(sync);
      }
    }
    if (ID3D12CommandList* prelude = k.prelude(list, noted)) lists.push_back(prelude);
    k.layers_before(i, queue);
    // A list given back with nothing recorded since (that of a title list submitted again with no reset) is not run:
    // its allocator may have been reset since.
    if (k.released(list)) {
      k.skipped();
    } else if (k.opt_skip_untouched_lists() && !k.pix_capturing() && !own && k.is_title(list) && !had_deferred &&
               k.skippable(list)) {
      // Only empty title lists are skipped (never the layer's own lists, present(), rt, capture or passrec, which
      // record onto the host list without touching its Deferred). It stays in `runs` for its allocator's reset.
      k.discard(list);
      k.hudless_submitted(k.take_hudless(list));
    } else {
      // Its title barriers run, in this order: the layouts they leave are the textures' from here.
      k.layouts_submitted(list);
      lists.push_back(k.list_of(list));
      if (route && list.recording) {
        if (auto* alt = async_lane::alternate(*list.recording, lists.back())) {
          // Assign by final position. A skipped run consumes no slot and
          // syncs or preludes before this list leave null entries.
          if (mirrors.empty()) mirrors.reserve(runs.size());
          mirrors.resize(lists.size());
          mirrors.back() = alt;
        }
      }
      // Frame generation's colour without the interface: a copy this list recorded before the title's interface
      // composite is the frame's (hudless.h).
      k.hudless_submitted(k.take_hudless(list));
    }
    // A list that ends at a bottom-of-pipe value write a queue may wait for ends a group: the fence is signalled
    // behind it, and the write counts from there, not from the end of the flight.
    groups_of.push_back(ends.size());
    if (late && k.ends_at_write(list)) ends.push_back(lists.size());
  }
  // Copies of the textures the title reads by raw address (copyback.h), behind the lists that wrote them; every host
  // texture's layouts are as the lists leave them.
  if (!own) {
    if (ID3D12CommandList* copies = k.copyback_behind(runs, number, noted.moves)) lists.push_back(copies);
  }
  submitzones::to(Place::Flush);
  k.flush(batch);
  batch_pool = std::move(batch);
  submitzones::to(Place::Snapshots);
  k.ask_once_end();
  // The snapshots of the ranges shaders may write, left for now: the refreshes are done, the lists have not gone to
  // the card.
  k.take_snapshots();
  // Copies in the card's memory: what changed on their CPU side goes up ahead of the lists, and a compare of what
  // the shaders may write follows them in the same submission.
  const bool flown = late;
  if (flown && k.card_results_low()) {
    const u64 settling = k.now_us();
    k.settle(host, submitted, WHY_MOST);
    settled += since(settling);
  }
  // The pieces' uploads (pieces.h): ahead of everything of this submission (small_and_heap_send's with
  // opt_copy_batch).
  if (!k.opt_copy_batch()) {
    submitzones::to(Place::PiecesSend);
    k.pieces_send(host, number);
  }
  // Textures of the title's events (texevents.h): their copies ahead of this submission's lists, then the slots the
  // events wrote.
  submitzones::to(Place::TextureSend);
  k.texture_send(host, number);
  // A buffer object a list used under an open write lock: the title wrote the bytes the list reads before it
  // recorded the use, and the close that would send them up has not come or comes later. Its bytes as they are now go
  // up ahead of this submission, as the console's GPU reads them when the list runs; each object once a submission
  // however many of its lists used it.
  std::unordered_set<const bufobj::Object*> sent_objects;
  for (const list::HostList* l : runs) {
    for (const bufobj::ObjectRef& object : k.take_open_uses(*l)) {
      if (!k.in_class(*object)) continue;
      if (!sent_objects.insert(object.get()).second) continue;
      k.lock_event(*object);
      if (k.object_written(object) == bufobj::Closed::Sent) k.sent_at_submission(object->len);
    }
  }
  // Taken buffers' and buffer objects' bytes: up ahead of everything.
  submitzones::to(Place::SmallSend);
  if (k.opt_copy_batch()) {
    k.small_and_heap_send(host, number);
  } else {
    if (k.owned_sends_waiting()) k.small_send(host, number);
    // The fed heap's copies (heapfeed.h), whichever threads queued them: to the copy queue, and this submission's
    // lists behind them where they are sent (behind_copies).
    if (k.heapfeed_queued()) k.heapfeed_send(number);
  }
  // The copy fence signalled as soon as all copy uploads of this submission are sent, so that the copy queue runs
  // beside the preparing that is left.
  k.signal_copies(host);
  // Tile mappings of reserved buffers (sparse.h): the memory of what the lists of this submission and later ones
  // use, on the graphics queue ahead of them.
  k.sparse_send();
  submitzones::to(Place::CardBefore);
  std::vector<Declared> back = k.declared_writes(runs);
  std::optional<CardPlan> card = k.card_before(host, back, flown);
  if (card && card->check.get() != nullptr) lists.push_back(card->check.get());
  k.sends_signal(host, submitted, late);
  const u64 prepared = k.now_us();
  // What the lists touch, kept with the flight for the other queue's work while they may run; the lists behind the
  // other queue's flights they need. (Every signal of a host queue is made under the submission lock: the next on
  // `queue` is this submission's first.)
  if (late) {
    std::optional<FlightTouch> touch;
    const u64 from = submitted[queue];
    auto touched = [&] { return std::make_unique<Touch>(k.touch_of(runs, card ? &*card : nullptr, noted, from)); };
    if (single) {
      // Nothing retains the per-list resource notes for cross-queue use.
      // A missing touch also makes an unexpected cross-queue query conservative.
    } else if (own) {
      auto t = touched();
      if (queue == queues::kGraphics) {
        k.graphics_lists(host, *t, floor);
      } else {
        k.compute_lists(host, *t, after[queues::kGraphics], floor, setup);
      }
      touch = FlightTouch::ready(std::move(t));
    } else if (queue == queues::kGraphics) {
      if (k.has_flights(host, queues::kCompute, floor)) {
        auto t = touched();
        k.graphics_lists(host, *t, floor);
        touch = FlightTouch::ready(std::move(t));
      } else {
        touch = FlightTouch::pending(std::move(noted), from);
      }
    } else if (k.has_flights(host, queues::kGraphics, floor)) {
      auto t = touched();
      k.compute_lists(host, *t, after[queues::kGraphics], floor, setup);
      touch = FlightTouch::ready(std::move(t));
    } else {
      k.compute_lists_no_flights(host, after[queues::kGraphics], setup);
      touch = FlightTouch::pending(std::move(noted), from);
    }
    submitzones::to(Place::Execute);
    auto signalled = submitzones::host([&] {
      // The compute queue's lists and the relay's fetch go to the queues one at a time (behind_fetch).
      std::unique_lock<std::mutex> one;
      if (queue == queues::kCompute) {
        one = std::unique_lock(queue_order().mu);
        k.behind_fetch(host);
      }
      // A group that would end with the submission's last list is the submission itself.
      std::erase_if(ends, [&](usize end) { return end >= lists.size(); });
      // Behind every copy the copy queue was sent so far, whichever thread queued it: the lists may read what any of
      // them copies.
      k.behind_copies(host, queue);
      if (!mirrors.empty()) async_lane::select_groups(lists, mirrors, ends);
      return k.send_groups(host, submitted, queue, lists, ends);
    });
    k.card_sent(host, queue);
    submitzones::to(Place::After);
    if (!signalled) {
      k.fail(std::format("a submission sent ahead could not be followed by a signal ({})",
                         error_text(signalled.error())));
      return std::nullopt;
    }
    const auto& [marks, fence] = *signalled;
    Sent sent;
    for (usize r = 0; r < runs.size(); ++r) {
      const list::HostList& list = *runs[r];
      for (const auto& [copy, address, len, of] : k.card_closed(list)) {
        const Range range{address, address + len};
        const auto at = std::find_if(sent.closed.begin(), sent.closed.end(),
                                     [&copy, &of](const Closed& c) { return c.copy == copy && c.from == of; });
        if (at == sent.closed.end()) {
          sent.closed.push_back({copy, {range}, of});
        } else if (std::find(at->ranges.begin(), at->ranges.end(), range) == at->ranges.end()) {
          at->ranges.push_back(range);
        }
      }
      // Each write counts from the signal behind its list's group.
      const u64 mark = groups_of[r] < marks.size() ? marks[groups_of[r]] : fence;
      for (const Back& b : k.backs(list)) {
        const auto [row, rows, pitch] = b.rows;
        if (row > 0 && rows > 0) {
          const usize span = saturating_add(saturating_mul(rows - 1, pitch), row);
          sent.backs.emplace_back(b.dst, saturating_add(b.dst, span));
        }
      }
      for (const DeferredWrite& w : k.writes(list)) sent.writes.push_back({w.dst, w.what, w.bytes, mark});
    }
    report_counters().submission_us[0].fetch_add(saturating_sub(saturating_sub(prepared, started), settled),
                                                 std::memory_order_relaxed);
    k.submitting(0, 0);
    sent.number = number;
    sent.queue = queue;
    sent.fence = fence;
    sent.card = std::move(card);
    sent.back = std::move(back);
    sent.touch = std::move(touch);
    sent.layers = k.layers_sent(runs.size(), queue);
    sent.sent_at = k.sent_at();
    k.working(was_working);
    return Submitted(std::in_place, std::move(lock), std::move(sent));
  }
  submitzones::to(Place::Sync);
  k.submitting(2, runs.size());
  // Behind every copy the copy queue was sent so far, as above.
  k.behind_copies(host, queues::kGraphics);
  bool fence_removed = false;
  {
    const u64 sending = k.now_us();
    std::expected<void, WinError> waited;
    const auto value = k.send_lists(host, submitted, queues::kGraphics, lists);
    if (value) {
      k.card_sent(host, queues::kGraphics);
      waited = k.set_event(host, *value);
    } else {
      waited = std::unexpected(value.error());
    }
    if (!waited) {
      // Not sent, or sent and not waited for: what follows counts this submission finished, and what it retired is
      // freed on that count, under lists that may run.
      k.fail(std::format("a synchronous submission could not be sent and waited for ({})", error_text(waited.error())));
      return std::nullopt;
    }
    k.working(false);
    const auto completed = [&] {
      const auto waiting = submitzones::within(submitzones::Kind::Landings);
      return k.wait_event(host);
    }();
    k.stood(sending);
    k.working(true);
    if (!completed) {
      k.fail(std::format("waiting for graphics fence {} failed ({})", *value, error_text(completed.error())));
      return std::nullopt;
    }
    if (*completed < *value) {
      k.fail(std::format("graphics fence event woke at {} before the requested value {}", *completed, *value));
      return std::nullopt;
    }
    // Device removal can wake all fence events and report UINT64_MAX.
    fence_removed = *completed == ~u64{0};
  }
  if (!fence_removed) k.layers_unread();
  const u64 gpu = since(prepared);
  report_counters().submission_us[0].fetch_add(saturating_sub(prepared, started), std::memory_order_relaxed);
  report_counters().submission_us[1].fetch_add(gpu, std::memory_order_relaxed);
  // The host resets a device whose submission runs for about 2 s.
  if (gpu > 250'000) {
    std::set<std::string, std::less<>> names;
    for (const list::HostList* l : runs) names.merge(k.pipelines(*l));
    k.say(false, std::format("host submission: slow, over 250 ms ms={} lists={} pipelines={}", gpu / 1000, runs.size(),
                             debug_names(names)));
  }
  if (k.removed(host) || fence_removed) {
    // Flights sent ahead were settled before this submission was sent: the card stood in one of these lists.
    for (usize n = 0; n < runs.size(); ++n) {
      k.say(true, std::format("the submission at the removal, list {} of {}: pipelines {}", n, runs.size(),
                              debug_names(k.pipelines(*runs[n]))));
    }
    const std::string data = k.removal_data(host, runs);
    const std::string notes = k.last_notes(runs);
    k.fail(std::format("host GPU device removed after a submission of {} lists{}{}", runs.size(), data, notes));
    return std::nullopt;
  }
  // Other threads may release resources as soon as they observe this number.
  retirement().finished.store(number, std::memory_order_seq_cst);
  k.submitting(3, runs.size());
  // What shaders wrote goes back before the bottom-of-pipe writes, which tell the title the GPU is done; each range
  // once per submission, however many dispatches declared it.
  const u64 copying = k.now_us();
  // For copies in the card's memory the compare has run there: the pieces that differ are fetched and merged.
  if (card) k.card_back(host, *card, submitted);
  k.hand_back(back);
  if (card) k.card_done(std::move(*card));
  report_counters().copy_back[0].fetch_add(since(copying), std::memory_order_relaxed);
  for (const list::HostList* list : runs) {
    // Read backs first: a value written at the bottom of the pipe may be what tells the title that they are there.
    k.read_backs(*list);
    for (const DeferredWrite& w : k.writes(*list)) k.write(w.what, w.dst, w.bytes);
  }
  k.log_messages(host);
  k.submitting(0, 0);
  // With the relay: nothing is in the air now, so no fetch still to be merged is older than the sends to card copies
  // so far, and their notes can go.
  if (k.late()) {
    const std::lock_guard order(queue_order().mu);
    k.relay_fetched(queue_order().count);
  }
  // What waited for this submission goes once the submission lock is let go, and still before the caller hears that
  // the submission is done.
  lock.unlock();
  k.bury(number);
  k.working(was_working);
  return std::nullopt;
}

}  // namespace larp::gpu::host
