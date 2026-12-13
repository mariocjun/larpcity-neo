// host.rs's fetches of what shaders wrote to copies in the card's memory on the thread that lands flights, and the
// mips' read back (gpu/host_relayback.h): make_relay_fetch, read_now, relay_card_back, relay_card_inflight; every
// outside call through RelayCalls or RelayBackCalls.
// shadow_copy.h first: <windows.h> (host_cardwork.h's) defines `small`.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_relayback.h"

#include <algorithm>
#include <format>
#include <map>
#include <mutex>
#include <set>
#include <tuple>

#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/queues.h"

namespace larp::gpu::host {

namespace {

RelayBackCalls filled(const RelayBackCalls& calls) {
  const RelayBackCalls real = real_relay_back_calls();
  RelayBackCalls r = calls;
  auto fill = [](auto& entry, auto real_entry) {
    if (entry == nullptr) entry = real_entry;
  };
  fill(r.create_fence, real.create_fence);
  fill(r.create_event, real.create_event);
  fill(r.signal, real.signal);
  fill(r.set_event_on_completion, real.set_event_on_completion);
  fill(r.wait_card, real.wait_card);
  fill(r.wait_readback, real.wait_readback);
  fill(r.completed, real.completed);
  fill(r.read_back_buffer, real.read_back_buffer);
  fill(r.copy_texture_region, real.copy_texture_region);
  fill(r.map, real.map);
  fill(r.unmap, real.unmap);
  fill(r.add_ref, real.add_ref);
  fill(r.now_us, real.now_us);
  fill(r.opening, real.opening);
  fill(r.card_merge_relay, real.card_merge_relay);
  fill(r.relay_fetched, real.relay_fetched);
  return r;
}

RelayBackCalls& table() {
  static RelayBackCalls calls = filled(RelayBackCalls{});
  return calls;
}

using shadow::Range;
using shadow::ShadowRef;

usize key(const ShadowRef& s) { return reinterpret_cast<usize>(s.get()); }
ID3D12Resource* buffer_of(const shadow::Shadow& s) { return static_cast<ID3D12Resource*>(s.buffer.get()); }

// read_now's own list, fence and event (the Rust's `static OWN`), made by the first read that can.
struct Own {
  Prelude list;
  Held<ID3D12Fence> fence;
  void* event = nullptr;
  u64 sent = 0;
  Held<ID3D12Resource> source;
  Held<ID3D12Resource> destination;
};
struct OwnSlot {
  std::mutex mu;
  std::optional<Own> own;
};
// Never let go, as the Rust's static.
OwnSlot& own_slot() {
  static OwnSlot* const slot = new OwnSlot;
  return *slot;
}

// The highest sent_as of the plans (none without plans).
std::optional<u64> last_sent(std::span<const CardPlan* const> plans) {
  std::optional<u64> last;
  for (const CardPlan* p : plans)
    if (!last || p->sent_as > *last) last = p->sent_as;
  return last;
}

}  // namespace

const RelayBackCalls& relay_back_calls() noexcept { return table(); }

void set_relay_back_calls(const RelayBackCalls& calls) noexcept { table() = filled(calls); }

std::expected<void, WinError> RelayBackCalls::check_fetch_wait(u32 status, ID3D12Fence* fence, u64 target) const {
  if (status != WAIT_OBJECT_0)
    return std::unexpected(
        WinError{static_cast<i32>(E_FAIL), std::format("fetch wait failed with status {:#x}", status)});
  const u64 reached = completed(fence);
  if (reached == ~u64{0})
    return std::unexpected(
        WinError{static_cast<i32>(DXGI_ERROR_DEVICE_REMOVED), "fetch fence reported device removal"});
  if (reached < target)
    return std::unexpected(
        WinError{static_cast<i32>(E_UNEXPECTED), std::format("fetch fence reached {} of {}", reached, target)});
  return {};
}

std::optional<RelayFetchList> make_relay_fetch(Host& host) {
  std::optional<Prelude> list = relay_calls().own_pair(host);
  if (!list) return std::nullopt;
  const RelayBackCalls& b = table();
  auto fence = b.create_fence(host.device);
  if (!fence) return std::nullopt;
  Held<ID3D12Fence> held(*fence);
  auto event = b.create_event();
  if (!event) return std::nullopt;
  RelayFetchList f;
  f.list = std::move(*list);
  f.fence = std::move(held);
  f.event = *event;
  f.sent = 0;
  return f;
}

std::optional<std::vector<u8>> read_now(
    Host& host, ID3D12Resource* texture, std::span<const std::pair<u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT>> parts,
    u64 total) {
  const RelayCalls& k = relay_calls();
  const RelayBackCalls& b = table();
  OwnSlot& slot = own_slot();
  const std::lock_guard lock(slot.mu);
  if (!slot.own) {
    std::optional<Prelude> list = k.own_pair(host);
    if (!list) return std::nullopt;
    auto fence = b.create_fence(host.device);
    if (!fence) return std::nullopt;
    Held<ID3D12Fence> held(*fence);
    auto event = b.create_event();
    if (!event) return std::nullopt;
    slot.own = Own{std::move(*list), std::move(held), *event, 0, {}, {}};
  }
  Own& o = *slot.own;
  Held<ID3D12Resource> buffer;
  enum class State { Ready, Pending, Removed };
  const auto take_completed = [&]() {
    if (!o.destination.get()) return State::Ready;
    const u64 completed = b.completed(o.fence.get());
    if (completed == ~u64{0}) {
      k.fail("host GPU device removed during a mip level readback");
      return State::Removed;
    }
    if (completed < o.sent) return State::Pending;
    o.source.reset();
    buffer = std::move(o.destination);
    return State::Ready;
  };
  // Never reset the allocator or submit another signal over an uncertain copy.
  // If its signal never reached the queue, at most one pair stays pinned.
  if (take_completed() != State::Ready) return std::nullopt;
  buffer.reset();
  buffer = Held<ID3D12Resource>(b.read_back_buffer(host, hostmem::Pool::ReadBack, total));
  if (!buffer.get()) return std::nullopt;
  o.sent += 1;
  ID3D12CommandAllocator* const allocator = o.list.first.get();
  ID3D12GraphicsCommandList* const list = o.list.second.get();
  ID3D12Fence* const fence = o.fence.get();
  void* const event = o.event;
  const u64 sent = o.sent;
  const std::expected<void, WinError> ran = [&]() -> std::expected<void, WinError> {
    if (auto r = k.allocator_reset(allocator); !r) return r;
    if (auto r = k.list_reset(list, allocator); !r) return r;
    for (const auto& [sub, footprint] : parts) b.copy_texture_region(list, buffer.get(), footprint, texture, sub);
    if (auto r = k.close(list); !r) return r;
    auto cast = k.cast_list(list);
    if (!cast) return std::unexpected(cast.error());
    const Held<ID3D12CommandList> sent_list(*cast);
    void* const graphics = host.queues[queues::kGraphics];
    // The caller owns the texture only until read_now returns. Install both
    // holds before Execute, including if a later call fails or unwinds.
    b.add_ref(texture);
    o.source = Held<ID3D12Resource>(texture);
    o.destination = std::move(buffer);
    k.execute(graphics, sent_list.get());
    if (auto r = b.signal(graphics, fence, sent); !r) return r;
    k.card_sent(host, queues::kGraphics);
    // Mip reads are optional. A timeout skips this read without recycling the list.
    return b.wait_readback(fence, sent, event, 2'000);
  }();
  const State state = take_completed();
  if (state == State::Removed) return std::nullopt;
  if (state == State::Pending) {
    k.warn(std::format("mips: readbacks paused until graphics fence {} completes ({})", sent,
                       ran ? std::string("event woke early") : error_text(ran.error())));
    return std::nullopt;
  }
  if (!ran) {
    k.warn(std::format("mips: a level could not be read back from the card error={}", error_text(ran.error())));
    return std::nullopt;
  }
  auto data = b.map(buffer.get(), total);
  if (!data) return std::nullopt;
  std::vector<u8> bytes(*data, *data + total);
  b.unmap(buffer.get());
  return bytes;
}

void relay_card_back(Host& host, std::span<const CardPlan* const> plans, std::optional<RelayFetchList>& fetch) {
  const RelayCalls& k = relay_calls();
  const RelayBackCalls& b = table();
  if (inflight_fetch()) {
    const bool landed = relay_card_inflight(host, plans);
    inflight_tickets_landed(plans);
    if (landed) return;
  }
  std::optional<std::pair<usize, usize>> differs;
  {
    CardWorkSlot& slot = card_work();
    const std::lock_guard lock(slot.mu);
    if (slot.work) differs = std::pair{slot.work->differs.mapping, static_cast<usize>(slot.work->differs.size / 4)};
  }
  struct Piece {
    ShadowRef shadow;
    usize lo = 0;
    usize hi = 0;
    u64 at = 0;
  };
  std::vector<Piece> pieces;
  u64 total = 0;
  if (differs) {
    // The mapping of the results: the compares of these plans have run, and their dwords are given to no other plan
    // before these are done with (card_done).
    const u32* const d = reinterpret_cast<const u32*>(differs->first);
    const usize dwords = differs->second;
    std::set<std::tuple<usize, usize, usize>> seen;
    for (const CardPlan* plan : plans) {
      std::vector<std::tuple<usize, u32, bool>> flags;
      for (const CardRange& r : plan->ranges) {
        for (u32 p = 0; p < r.span.pieces; ++p) {
          const usize at = static_cast<usize>(r.at + p);
          const bool flagged = !r.compared || at >= dwords || d[at] != 0;
          flags.emplace_back(key(r.shadow), r.span.first + p, flagged);
        }
      }
      const auto fetched = flagged_pieces(flags);
      for (const CardRange& r : plan->ranges) {
        const usize copy = key(r.shadow);
        for (u32 p = 0; p < r.span.pieces; ++p) {
          if (!fetched.contains({copy, r.span.first + p})) continue;
          const auto [lo, hi] = r.shadow->card_piece(r.span, p);
          if (lo < hi && seen.insert({copy, lo, hi}).second) {
            pieces.push_back(Piece{r.shadow, lo, hi, total});
            total += static_cast<u64>(hi - lo);
          }
        }
        shadow::counters().card_stats[2].fetch_add(r.span.pieces, std::memory_order_relaxed);
      }
    }
  }
  if (pieces.empty()) {
    if (inflight_fetch()) {
      // The next merge may be of a flight in the air now, with bytes from when it ran: only sends up to these
      // plans' are older than it.
      if (const auto last = last_sent(plans)) b.relay_fetched(*last);
      return;
    }
    // Nothing to fetch: every send so far is older than the next fetch.
    u64 count = 0;
    {
      QueueOrder& order = queue_order();
      const std::lock_guard lock(order.mu);
      count = order.count;
    }
    b.relay_fetched(count);
    return;
  }
  if (inflight_fetch()) card_counters().inflight_stats[3].fetch_add(1, std::memory_order_relaxed);
  if (!fetch) fetch = make_relay_fetch(host);
  if (!fetch) {
    k.fail("no list, fence or event to fetch what shaders wrote to the card's memory");
    return;
  }
  RelayFetchList& f = *fetch;
  if (!f.buffer || f.buffer->bytes < total) {
    constexpr u64 kStep = u64{16} << 20;
    const u64 size = (total + kStep - 1) / kStep * kStep;
    const std::optional<MappedBuffer> got = k.shared_buffer(host, hostmem::Pool::ReadBack, size);
    f.buffer.reset();
    if (got) {
      RelayFetchList::Mapping m;
      m.buffer = Held<ID3D12Resource>(got->buffer);
      m.mapping = reinterpret_cast<usize>(got->data);
      m.bytes = size;
      f.buffer = std::move(m);
    }
  }
  if (!f.buffer) {
    k.fail(std::format("no memory to fetch what shaders wrote to the card's memory ({} bytes)", total));
    return;
  }
  ID3D12Resource* const buffer = f.buffer->buffer.get();
  const usize data = f.buffer->mapping;
  f.sent += 1;
  ID3D12CommandAllocator* const allocator = f.list.first.get();
  ID3D12GraphicsCommandList* const list = f.list.second.get();
  ID3D12Fence* const fence = f.fence.get();
  void* const event = f.event;
  const u64 sent = f.sent;
  const u64 waiting = b.now_us();
  const std::expected<u64, WinError> ran = [&]() -> std::expected<u64, WinError> {
    if (auto r = k.allocator_reset(allocator); !r) return std::unexpected(r.error());
    if (auto r = k.list_reset(list, allocator); !r) return std::unexpected(r.error());
    for (const Piece& p : pieces)
      k.copy_buffer_region(list, buffer, p.at, buffer_of(*p.shadow), static_cast<u64>(p.lo),
                           static_cast<u64>(p.hi - p.lo));
    if (auto r = k.close(list); !r) return std::unexpected(r.error());
    auto cast = k.cast_list(list);
    if (!cast) return std::unexpected(cast.error());
    const Held<ID3D12CommandList> sent_list(*cast);
    // In the order of the graphics queue, where every send goes: the sends of title bytes so far are ahead of this
    // fetch, every later one behind it; behind the compute queue's work sent so far too (Host::behind_fetch puts
    // its later lists behind this fetch).
    QueueOrder& order = queue_order();
    std::unique_lock order_lock(order.mu);
    void* const graphics = host.queues[queues::kGraphics];
    (void)k.order(host, queues::kGraphics, host.signalled[queues::kCompute].load(std::memory_order_acquire),
                  queues::kWhySend);
    k.execute(graphics, sent_list.get());
    if (auto r = b.signal(graphics, fence, sent); !r) return std::unexpected(r.error());
    {
      RelayFetch& mark = relay_fetch();
      const std::lock_guard lock(mark.mu);
      const u64 told = mark.mark ? mark.mark->told : 0;
      b.add_ref(fence);
      mark.mark = FetchMark{Held<ID3D12Fence>(fence), sent, told};
    }
    const u64 after = order.count;
    order_lock.unlock();
    k.card_sent(host, queues::kGraphics);
    if (auto r = b.set_event_on_completion(fence, sent, event); !r) return std::unexpected(r.error());
    const u32 status = b.wait_card(event, "the relay's fetch");
    if (auto r = b.check_fetch_wait(status, fence, sent); !r) return std::unexpected(r.error());
    return after;
  }();
  if (!ran) {
    k.fail(std::format("what shaders wrote to the card's memory could not be fetched ({})", error_text(ran.error())));
    return;
  }
  const u64 after = *ran;
  // This fetch may bring bytes of flights in the air now: their own slots are older than what it puts in the CPU's
  // side there (relay_card_inflight).
  if (inflight_fetch() && after > 1) {
    CardWorkSlot& slot = card_work();
    const std::lock_guard lock(slot.mu);
    if (slot.work && slot.work->inflight) {
      for (const Piece& p : pieces) slot.work->inflight->brought.push_back(Brought{p.shadow, p.lo, p.hi, after - 1});
    }
  }
  const u64 us = b.now_us() - waiting;
  card_counters().relay_stats[3].fetch_add(us, std::memory_order_relaxed);
  {
    auto& stats = shadow::counters().card_stats;
    stats[3].fetch_add(pieces.size(), std::memory_order_relaxed);
    stats[4].fetch_add(total, std::memory_order_relaxed);
    stats[5].fetch_add(1, std::memory_order_relaxed);
    stats[6].fetch_add(us, std::memory_order_relaxed);
  }
  // The pieces' guards opened together, copy by copy, before any is put back.
  for (usize i = 0; i < pieces.size();) {
    std::vector<Range> opened;
    usize j = i;
    for (; j < pieces.size() && pieces[j].shadow == pieces[i].shadow; ++j)
      opened.emplace_back(pieces[j].lo, pieces[j].hi - pieces[j].lo);
    b.opening(*pieces[i].shadow, opened);
    i = j;
  }
  std::vector<u8> title;
  usize written = 0;
  for (const Piece& p : pieces) {
    // The mapping of the fetched bytes, `total` of them; the copy into it has run.
    const std::span<const u8> gpu(reinterpret_cast<const u8*>(data + static_cast<usize>(p.at)), p.hi - p.lo);
    written += b.card_merge_relay(*p.shadow, p.lo, gpu, after, title);
  }
  report_counters().copy_back[1].fetch_add(written, std::memory_order_relaxed);
  // Sends up to `after` are of no use to any later merge; with the fetch inside flights only those up to these
  // plans' are (fallback_fetched_mark).
  b.relay_fetched(fallback_fetched_mark(inflight_fetch(), after, last_sent(plans)));
}

bool relay_card_inflight(Host&, std::span<const CardPlan* const> plans) {
  const RelayBackCalls& b = table();
  struct Piece {
    ShadowRef shadow;
    usize lo = 0;
    usize hi = 0;
    usize at = 0;
    u64 after = 0;
  };
  std::vector<Piece> pieces;
  {
    CardWorkSlot& slot = card_work();
    const std::lock_guard lock(slot.mu);
    if (!slot.work) return false;
    CardWork& work = *slot.work;
    if (!work.inflight) return false;
    const CardInflight& inflight = *work.inflight;
    const usize dwords = static_cast<usize>(work.differs.size / 4);
    // The mappings of the results and the tickets: the compares and fetches of these plans have run, and their dwords
    // are given to no other plan before these are done with (card_done).
    const u32* const differs = reinterpret_cast<const u32*>(work.differs.mapping);
    const u32* const table_at = reinterpret_cast<const u32*>(inflight.table.mapping) + 1;
    const u32 slots = inflight.fetched.size;
    for (const CardPlan* plan : plans) {
      if (plan->ranges.empty()) continue;
      if (!plan->inflight ||
          std::any_of(plan->ranges.begin(), plan->ranges.end(), [](const CardRange& r) { return !r.compared; }))
        return false;
      // Pieces (copy, number) the compare flagged, with their ticket.
      std::map<std::pair<usize, u32>, u32> tickets;
      std::vector<std::tuple<usize, u32, bool>> flags;
      for (const CardRange& r : plan->ranges) {
        const usize copy = key(r.shadow);
        for (u32 p = 0; p < r.span.pieces; ++p) {
          const usize at = static_cast<usize>(r.at + p);
          if (at >= dwords) return false;
          const u32 flag = differs[at];
          const u32 entry = table_at[at];
          if (flag != 0) {
            if (entry == INFLIGHT_NONE) return false;
            if (!inflight_gets_slot(entry, plan->inflight_landed, slots)) {
              card_counters().inflight_stats[2].fetch_add(1, std::memory_order_relaxed);
              return false;
            }
            tickets[{copy, r.span.first + p}] = entry;
          }
          flags.emplace_back(copy, r.span.first + p, flag != 0);
        }
      }
      const auto fetched = flagged_pieces(flags);
      std::set<std::tuple<usize, usize, usize>> seen;
      for (const CardRange& r : plan->ranges) {
        const usize copy = key(r.shadow);
        for (u32 p = 0; p < r.span.pieces; ++p) {
          const u32 piece = r.span.first + p;
          if (!fetched.contains({copy, piece})) continue;
          const auto [lo, hi] = r.shadow->card_piece(r.span, p);
          if (lo >= hi || !seen.insert({copy, lo, hi}).second) continue;
          const usize from = inflight_piece_from(r.span.first, r.span.skew, p);
          const auto ticket = tickets.find({copy, piece});
          if (ticket == tickets.end()) return false;
          if (lo < from || static_cast<u64>(hi - from) > INFLIGHT_SLOT) return false;
          const usize at_slot =
              inflight.fetched.mapping + static_cast<usize>(ticket->second % slots) * static_cast<usize>(INFLIGHT_SLOT);
          // Bytes a fetch the old way brought after this flight ran.
          std::vector<Range> newer;
          for (const Brought& br : inflight.brought)
            if (br.sent >= plan->sent_as && br.copy == r.shadow && br.offset < hi && br.len > lo)
              newer.emplace_back(br.offset, br.len);
          for (const auto& [a, e] : shadow::outside(lo, hi, std::move(newer)))
            pieces.push_back(Piece{r.shadow, a, e, at_slot + (a - from), plan->sent_as});
        }
      }
    }
  }
  // Outside the lock: no slot of these plans is written over before their tickets are landed
  // (inflight_tickets_landed, after this).
  std::vector<u8> title;
  usize written = 0;
  u64 bytes = 0;
  for (const Piece& p : pieces) {
    // Inside the mapping of the slots (checked above); the copy into it ran in the plan's flight.
    const std::span<const u8> gpu(reinterpret_cast<const u8*>(p.at), p.hi - p.lo);
    written += b.card_merge_relay(*p.shadow, p.lo, gpu, p.after, title);
    bytes += static_cast<u64>(p.hi - p.lo);
  }
  for (const CardPlan* plan : plans)
    for (const CardRange& r : plan->ranges)
      shadow::counters().card_stats[2].fetch_add(r.span.pieces, std::memory_order_relaxed);
  report_counters().copy_back[1].fetch_add(written, std::memory_order_relaxed);
  card_counters().inflight_stats[0].fetch_add(pieces.size(), std::memory_order_relaxed);
  card_counters().inflight_stats[1].fetch_add(bytes, std::memory_order_relaxed);
  // The next merge is of a later plan, or a fetch the old way sent now.
  if (const auto last = last_sent(plans)) b.relay_fetched(*last);
  return true;
}

namespace detail {
void reset_read_now_for_tests() noexcept {
  OwnSlot& slot = own_slot();
  const std::lock_guard lock(slot.mu);
  slot.own.reset();
}
}  // namespace detail

}  // namespace larp::gpu::host
