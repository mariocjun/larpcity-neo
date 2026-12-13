// host.rs's landing of flights and the fetch of card copies' pieces after a submission (gpu/host_relayland.h):
// relay_land and card_back; every outside call through RelayCalls, RelayBackCalls or RelayLandCalls.
// shadow_copy.h first: <windows.h> (host_cardwork.h's) defines `small`.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_relayland.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <format>
#include <mutex>
#include <utility>

#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_late.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/queues.h"

namespace larp::gpu::host {

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;

RelayLandCalls filled(const RelayLandCalls& calls) {
  const RelayLandCalls real = real_relay_land_calls();
  RelayLandCalls r = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(r.signal, real.signal);
  fill(r.phase, real.phase);
  fill(r.removal_data, real.removal_data);
  fill(r.log_messages, real.log_messages);
  fill(r.device_removed, real.device_removed);
  fill(r.hosts, real.hosts);
  fill(r.say_flights, real.say_flights);
  fill(r.last_notes, real.last_notes);
  fill(r.relay_card_back, real.relay_card_back);
  fill(r.relay_hand_back, real.relay_hand_back);
  fill(r.read_backs, real.read_backs);
  fill(r.release, real.release);
  fill(r.layers_landed, real.layers_landed);
  fill(r.landed, real.landed);
  fill(r.card_done, real.card_done);
  fill(r.write, real.write);
  fill(r.settle_late_signal, real.settle_late_signal);
  fill(r.presents_landed, real.presents_landed);
  fill(r.bury, real.bury);
  fill(r.in_air_changed, real.in_air_changed);
  fill(r.working, real.working);
  fill(r.stood, real.stood);
  fill(r.card_merge, real.card_merge);
  return r;
}

RelayLandCalls& table() {
  static RelayLandCalls calls = filled(RelayLandCalls{});
  return calls;
}

void fetch_max(std::atomic<u64>& a, u64 v) {
  u64 cur = a.load(kRelaxed);
  while (cur < v && !a.compare_exchange_weak(cur, v, kRelaxed)) {
  }
}

usize key(const shadow::ShadowRef& s) { return reinterpret_cast<usize>(s.get()); }

// vmcalls::enter's guard: the phase ends as relay_land returns.
struct Phase {
  explicit Phase(const RelayLandCalls& k) : k_(k) { k_.phase(true); }
  ~Phase() { k_.phase(false); }
  Phase(const Phase&) = delete;
  Phase& operator=(const Phase&) = delete;
  const RelayLandCalls& k_;
};

}  // namespace

const RelayLandCalls& relay_land_calls() noexcept { return table(); }

void set_relay_land_calls(const RelayLandCalls& calls) noexcept { table() = filled(calls); }

void relay_land(Host& host, std::vector<Late> items, std::optional<RelayFetchList>& fetch, bool fence_removed) {
  const RelayCalls& k = relay_calls();
  const RelayBackCalls& b = relay_back_calls();
  const RelayLandCalls& l = table();
  const u64 landing = b.now_us();
  const Phase phase(l);
  {
    std::vector<const Flight*> flights;
    for (const Late& item : items)
      if (const Flight* f = std::get_if<Flight>(&item)) flights.push_back(f);
    if (fence_removed || !flights.empty()) {
      if (fence_removed || l.device_removed(host)) {
        // A removed device's fences read as reached (vkd3d-proton with its fault report and breadcrumbs off), so
        // these are every flight the line held, the ones the card finished before the fault among them: which one
        // it stood in is not known here, so all are named.
        l.say_flights(flights, "landing at the removal", 3, true);
        std::vector<const list::HostList*> runs;
        for (const Flight* f : flights) {
          const std::vector<const list::HostList*> hosts = l.hosts(f->lists);
          for (const usize i : f->order()) runs.push_back(hosts[i]);
        }
        const std::string data = l.removal_data(host, runs);
        const std::string notes = l.last_notes(runs);
        k.fail(std::format("host GPU device removed after {} submissions sent ahead of {} lists{}{}", flights.size(),
                           runs.size(), data, notes));
        return;
      }
      std::vector<const CardPlan*> plans;
      for (const Flight* f : flights)
        if (f->card) plans.push_back(&*f->card);
      l.relay_card_back(host, plans, fetch);
      std::vector<Declared> back;
      for (const Flight* flight : flights) {
        for (const auto& [shadow, ranges] : flight->back) {
          auto at = std::find_if(back.begin(), back.end(), [&](const Declared& d) { return d.first == shadow; });
          if (at != back.end()) {
            std::vector<shadow::Range>& all = at->second;
            for (const shadow::Range& range : ranges)
              if (std::find(all.begin(), all.end(), range) == all.end()) all.push_back(range);
          } else {
            back.emplace_back(shadow, ranges);
          }
        }
      }
      l.relay_hand_back(back);
      // Only now, and flight by flight: a range another flight in the air declared too stays closed to refreshes.
      for (const Flight* flight : flights) l.release(*flight);
      report_counters().copy_back[0].fetch_add(b.now_us() - landing, kRelaxed);
      card_counters().relay_stats[0].fetch_add(1, kRelaxed);
      card_counters().relay_stats[1].fetch_add(flights.size(), kRelaxed);
    }
  }
  // In the order given: what tells the title the card is done.
  u64 last = 0;
  std::vector<queue::Taken> landed;
  for (Late& item : items) {
    if (Flight* flight = std::get_if<Flight>(&item)) {
      last = flight->number;
      const std::vector<const list::HostList*> hosts = l.hosts(flight->lists);
      const std::vector<usize>& order = flight->order();
      for (usize run = 0; run < order.size(); ++run) {
        l.layers_landed(flight->layers, run, flight->sent_at);
        l.read_backs(*hosts[order[run]]);
        l.landed(flight->queue, *hosts[order[run]], flight->sent_at);
      }
      l.layers_landed(flight->layers, static_cast<usize>(-1), flight->sent_at);
      if (flight->card) {
        CardPlan card = std::move(*flight->card);
        flight->card.reset();
        l.card_done(std::move(card));
      }
      landed.push_back(std::move(flight->lists));
    } else if (const LateWrite* w = std::get_if<LateWrite>(&item)) {
      l.write(w->what, w->address, w->bytes);
    } else if (LateSignal* s = std::get_if<LateSignal>(&item)) {
      l.settle_late_signal(std::move(s->fence), s->value);
    }
  }
  if (last > 0) {
    retirement().finished.store(last, std::memory_order_seq_cst);
    l.presents_landed(last);
  }
  l.log_messages(host);
  {
    const std::lock_guard lock(line_mutex());
    Line& line = line_locked();
    if (!landed.empty()) {
      const std::chrono::steady_clock::time_point at{std::chrono::microseconds(b.now_us())};
      for (queue::Taken& t : landed) line.landed.emplace_back(at, std::move(t));
      usize waiting = 0;
      for (const auto& kept : line.landed) waiting += l.hosts(kept.second).size();
      fetch_max(land_stats()[0], waiting);
    }
    line.in_hand.clear();
    // What is still in the air, from the flights that are.
    line.written.clear();
    line.by_copy.clear();
    line.lists = 0;
    std::vector<std::pair<usize, usize>> ranges;
    std::vector<std::tuple<usize, usize, usize>> copy_ranges;
    for (const Late& item : line.line) {
      const Flight* flight = std::get_if<Flight>(&item);
      if (flight == nullptr) continue;
      line.lists += std::max<usize>(flight->order().size(), 1);
      for (const auto& [shadow, r] : flight->back) {
        const usize owner = key(shadow);
        for (const shadow::Range& x : r) ranges.push_back(x);
        for (const shadow::Range& x : r) copy_ranges.emplace_back(owner, x.first, x.second);
      }
      for (const shadow::Range& x : flight->backs) ranges.push_back(x);
      for (const shadow::Range& x : flight->backs) copy_ranges.emplace_back(0, x.first, x.second);
      std::vector<ClosedRanges> closed;
      closed.reserve(flight->closed.size());
      for (const Closed& c : flight->closed) closed.push_back(ClosedRanges{key(c.from), c.ranges});
      for (const auto& [owner, a, e] : closed_in_line(closed)) {
        ranges.emplace_back(a, e);
        copy_ranges.emplace_back(owner, a, e);
      }
    }
    join_ranges(line.written, ranges);
    join_copy_ranges(line.by_copy, copy_ranges);
    l.in_air_changed(line.written, line.by_copy);
    line.settling = false;
    // What queues hold is looked at by the helper thread (it takes locks a waiter may hold); the landed lists are
    // reset by the lander, which this landing's notice wakes: not here, where every settle waits for the landing to
    // end.
    line.poke = true;
  }
  line_moved().notify_all();
  line_landed().notify_all();
  // Only now, with no lock held and the waiters woken.
  if (last > 0) l.bury(last);
  card_counters().relay_stats[4].fetch_add(b.now_us() - landing, kRelaxed);
}

void card_back(Host& host, const CardPlan& plan, std::array<u64, 2>& submitted,
               std::set<std::tuple<usize, usize, usize>>& seen) {
  const RelayCalls& k = relay_calls();
  const RelayBackCalls& b = relay_back_calls();
  const RelayLandCalls& l = table();
  if (plan.ranges.empty()) return;
  CardWorkSlot& slot = card_work();
  const std::lock_guard lock(slot.mu);
  if (!slot.work) return;
  CardWork& work = *slot.work;
  // The mapping of the results, which the compare (it has run) wrote.
  const u32* const differs = reinterpret_cast<const u32*>(work.differs.mapping);
  struct Piece {
    usize i = 0;
    usize lo = 0;
    usize hi = 0;
    u64 at = 0;
  };
  std::vector<Piece> pieces;
  u64 total = 0;
  for (usize i = 0; i < plan.ranges.size(); ++i) {
    const CardRange& r = plan.ranges[i];
    for (u32 p = 0; p < r.span.pieces; ++p) {
      if (r.compared && differs[static_cast<usize>(r.at + p)] == 0) continue;
      const auto [lo, hi] = r.shadow->card_piece(r.span, p);
      if (lo < hi && seen.insert({key(r.shadow), lo, hi}).second) {
        pieces.push_back(Piece{i, lo, hi, total});
        total += static_cast<u64>(hi - lo);
      }
    }
    shadow::counters().card_stats[2].fetch_add(r.span.pieces, kRelaxed);
  }
  std::vector<usize> written(plan.ranges.size(), 0);
  if (!pieces.empty()) {
    if (!work.fetched || work.fetched->size < total) {
      constexpr u64 kStep = u64{16} << 20;
      const u64 size = (total + kStep - 1) / kStep * kStep;
      const std::optional<MappedBuffer> got = k.shared_buffer(host, hostmem::Pool::ReadBack, size);
      work.fetched.reset();
      if (got) {
        Mapped m;
        m.buffer = Held<ID3D12Resource>(got->buffer);
        m.mapping = reinterpret_cast<usize>(got->data);
        m.size = size;
        work.fetched = std::move(m);
      }
    }
    if (!work.fetched) {
      k.fail(std::format("no memory to fetch what shaders wrote to the card's memory ({} bytes)", total));
      return;
    }
    ID3D12Resource* const fetched = work.fetched->buffer.get();
    const usize data = work.fetched->mapping;
    const u64 waiting = b.now_us();
    ID3D12CommandAllocator* const allocator = work.fetch.first.get();
    ID3D12GraphicsCommandList* const list = work.fetch.second.get();
    const std::expected<void, WinError> ran = [&]() -> std::expected<void, WinError> {
      if (auto r = k.allocator_reset(allocator); !r) return std::unexpected(r.error());
      if (auto r = k.list_reset(list, allocator); !r) return std::unexpected(r.error());
      for (const Piece& p : pieces)
        k.copy_buffer_region(list, fetched, p.at, static_cast<ID3D12Resource*>(plan.ranges[p.i].shadow->buffer.get()),
                             static_cast<u64>(p.lo), static_cast<u64>(p.hi - p.lo));
      if (auto r = k.close(list); !r) return std::unexpected(r.error());
      auto cast = k.cast_list(list);
      if (!cast) return std::unexpected(cast.error());
      const Held<ID3D12CommandList> sent_list(*cast);
      k.execute(host.queues[queues::kGraphics], sent_list.get());
      k.card_sent(host, queues::kGraphics);
      const std::expected<u64, WinError> value = l.signal(host, submitted, queues::kGraphics);
      if (!value) return std::unexpected(value.error());
      auto* const fence = static_cast<ID3D12Fence*>(host.fences[queues::kGraphics]);
      if (auto r = b.set_event_on_completion(fence, *value, host.event); !r) return std::unexpected(r.error());
      const bool was_working = l.working(false);
      const u32 status = b.wait_card(host.event, "a submission waited for at once");
      l.stood(waiting);
      (void)l.working(was_working);
      return b.check_fetch_wait(status, fence, *value);
    }();
    if (!ran) {
      k.fail(std::format("what shaders wrote to the card's memory could not be fetched ({})", error_text(ran.error())));
      return;
    }
    {
      auto& stats = shadow::counters().card_stats;
      stats[3].fetch_add(pieces.size(), kRelaxed);
      stats[4].fetch_add(total, kRelaxed);
      stats[5].fetch_add(1, kRelaxed);
      stats[6].fetch_add(b.now_us() - waiting, kRelaxed);
    }
    // The pieces' guards opened together, copy by copy, before any is put back.
    for (usize s = 0; s < pieces.size();) {
      usize e = s + 1;
      while (e < pieces.size() && pieces[e].i == pieces[s].i) ++e;
      std::vector<shadow::Range> opened;
      for (usize j = s; j < e; ++j) opened.emplace_back(pieces[j].lo, pieces[j].hi - pieces[j].lo);
      b.opening(*plan.ranges[pieces[s].i].shadow, opened);
      s = e;
    }
    std::vector<u8> title;
    for (const Piece& p : pieces) {
      // The mapping of the fetched bytes, `total` of them; the copy into it has run.
      const std::span<const u8> gpu(reinterpret_cast<const u8*>(data + static_cast<usize>(p.at)), p.hi - p.lo);
      written[p.i] += l.card_merge(*plan.ranges[p.i].shadow, p.lo, gpu, title);
    }
  }
  for (const usize w : written) report_counters().copy_back[1].fetch_add(w, kRelaxed);
}

}  // namespace larp::gpu::host
