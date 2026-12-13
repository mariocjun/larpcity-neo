// refdiff gpu-host-relayback (gpu-host-16b1): host.rs's make_relay_fetch, read_now, relay_card_back and
// relay_card_inflight (host_relayback.cpp) against the Rust's lines verbatim on stand-ins (seed 0x4057_016b). Per case:
// late in three of four; the host queues' signalled values; 1-4 copies; the card work (none in one of eight) with its
// compare results, the tickets' table, slots, what fetches the old way brought and a fetch buffer drawn; the queue's
// order, the relay's fetch mark and its fetch (list, fence, event, buffer) drawn; then up to four calls: read_now (one
// or two of its fallible calls failing), relay_card_inflight, relay_card_back (one or two failing) of 0-3 plans drawn.
// Every stand-in says what it is asked; the state and the counters are said after each call. Mapped memory is one
// fixed pattern; the clock moves 7 us per read. Never two draws in one expression.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_relayback.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/hostmem.h"

using namespace larp;
namespace gp = larp::gpu;
namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

std::string g_said;
bool g_late = true;
usize g_next = 16;
u32 g_ask = 0;
u64 g_mask = 0;
u32 g_code = 0x8007'0057;
u64 g_clock = 1000;
bool g_failed = false;

void say(const std::string& line) {
  g_said += line;
  g_said += '\n';
}
std::string take_out() { return std::exchange(g_said, {}); }
usize new_id() { return g_next++; }
bool bad() {
  const u32 k = g_ask++;
  return k < 64 && ((g_mask >> k) & 1) == 1;
}
ho::WinError err() { return ho::error_from_hresult(static_cast<i32>(g_code)); }
const char* ok_or(bool failed) { return failed ? "fails" : "ok"; }
usize id(const void* p) { return reinterpret_cast<usize>(p); }
template <class T>
T* obj(usize v) {
  return reinterpret_cast<T*>(v);
}
const char* pool_name(gp::hostmem::Pool pool) { return pool == gp::hostmem::Pool::ReadBack ? "ReadBack" : "Copies"; }

constexpr usize kPatternBytes = usize{32} << 20;
const std::vector<u8>& pattern() {
  static const std::vector<u8> p = [] {
    std::vector<u8> v(kPatternBytes);
    for (usize i = 0; i < kPatternBytes; ++i) v[i] = static_cast<u8>((static_cast<u64>(i) * 0x9e37'79b1ull) >> 11);
    return v;
  }();
  return p;
}
const u8* pattern_at(usize object) { return pattern().data() + (object % 16) * 4096; }
// FNV-1a of every 97th byte and the last.
u32 sample(std::span<const u8> bytes) {
  u32 h = 0x811c'9dc5u;
  for (usize i = 0; i < bytes.size(); i += 97) {
    h ^= bytes[i];
    h *= 0x0100'0193u;
  }
  if (!bytes.empty()) {
    h ^= bytes.back();
    h *= 0x0100'0193u;
  }
  return h;
}
sh::HostRef ref(usize v) { return sh::HostRef(reinterpret_cast<void*>(v), [](void*) {}); }

ho::RelayCalls stand_calls() {
  ho::RelayCalls k;
  k.own_pair = [](ho::Host&) -> std::optional<ho::Prelude> {
    if (bad()) {
      say("own_pair none");
      return std::nullopt;
    }
    const usize a = new_id();
    const usize l = new_id();
    say(std::format("own_pair a{} l{}", a, l));
    return ho::Prelude{ho::Held<ID3D12CommandAllocator>(obj<ID3D12CommandAllocator>(a)),
                       ho::Held<ID3D12GraphicsCommandList>(obj<ID3D12GraphicsCommandList>(l))};
  };
  k.card_sent = [](ho::Host&, usize queue) { say(std::format("card_sent {}", queue)); };
  k.order = [](ho::Host&, usize queue, u64 value, usize why) {
    say(std::format("order {} {} {} 0", queue, value, why));
    return false;
  };
  k.shared_buffer = [](ho::Host&, gp::hostmem::Pool pool, u64 size) -> std::optional<ho::MappedBuffer> {
    if (bad()) {
      say(std::format("shared_buffer {} {} none", pool_name(pool), size));
      return std::nullopt;
    }
    const usize b = new_id();
    say(std::format("shared_buffer {} {} r{}", pool_name(pool), size, b));
    return ho::MappedBuffer{obj<ID3D12Resource>(b), const_cast<u8*>(pattern_at(b))};
  };
  k.fail = [](std::string what) {
    say(std::format("fail {}", what));
    g_failed = true;
  };
  k.warn = [](std::string_view text) { say(std::format("W {}", text)); };
  k.debug = [](std::string_view text) { say(std::format("D {}", text)); };
  k.allocator_reset = [](ID3D12CommandAllocator* allocator) -> std::expected<void, ho::WinError> {
    const bool failed = bad();
    say(std::format("a{} Reset {}", id(allocator), ok_or(failed)));
    if (failed) return std::unexpected(err());
    return {};
  };
  k.list_reset = [](ID3D12GraphicsCommandList* list,
                    ID3D12CommandAllocator* allocator) -> std::expected<void, ho::WinError> {
    const bool failed = bad();
    say(std::format("l{} Reset a{} p0 {}", id(list), id(allocator), ok_or(failed)));
    if (failed) return std::unexpected(err());
    return {};
  };
  k.close = [](ID3D12GraphicsCommandList* list) -> std::expected<void, ho::WinError> {
    const bool failed = bad();
    say(std::format("l{} Close {}", id(list), ok_or(failed)));
    if (failed) return std::unexpected(err());
    return {};
  };
  k.cast_list = [](ID3D12GraphicsCommandList* list) -> std::expected<ID3D12CommandList*, ho::WinError> {
    const bool failed = bad();
    say(std::format("l{} cast {}", id(list), ok_or(failed)));
    if (failed) return std::unexpected(err());
    return obj<ID3D12CommandList>(id(list));
  };
  k.copy_buffer_region = [](ID3D12GraphicsCommandList* list, ID3D12Resource* to, u64 to_at, ID3D12Resource* from,
                            u64 from_at, u64 bytes) {
    say(std::format("l{} copy r{} {} r{} {} {}", id(list), id(to), to_at, id(from), from_at, bytes));
  };
  k.execute = [](void* queue, ID3D12CommandList* list) { say(std::format("q{} execute c{}", id(queue), id(list))); };
  return k;
}

// Shadow::card_merge(_relay)'s stand-in: says the merge, answers a count from the bytes.
usize merged(const sh::Shadow& s, const char* what, usize at, std::span<const u8> gpu, std::optional<u64> after) {
  const usize n = gpu.size() / 3 + (at & 7);
  const std::string a = after ? std::to_string(*after) : std::string("-");
  say(std::format("{} c{} {:#x} n{} h{:08x} a{} -> {}", what, s.id, at, gpu.size(), sample(gpu), a, n));
  return n;
}

ho::RelayBackCalls stand_back_calls() {
  ho::RelayBackCalls b;
  b.create_fence = [](ID3D12Device* device) -> std::expected<ID3D12Fence*, ho::WinError> {
    const bool failed = bad();
    const usize f = failed ? 0 : new_id();
    say(std::format("fence d{} 0 0 {} f{}", id(device), ok_or(failed), f));
    if (failed) return std::unexpected(err());
    return obj<ID3D12Fence>(f);
  };
  b.create_event = []() -> std::expected<void*, ho::WinError> {
    const bool failed = bad();
    const usize e = failed ? 0 : new_id();
    say(std::format("event 0 0 {} e{}", ok_or(failed), e));
    if (failed) return std::unexpected(err());
    return reinterpret_cast<void*>(e);
  };
  b.signal = [](void* queue, ID3D12Fence* fence, u64 value) -> std::expected<void, ho::WinError> {
    const bool failed = bad();
    say(std::format("q{} signal f{} {} {}", id(queue), id(fence), value, ok_or(failed)));
    if (failed) return std::unexpected(err());
    return {};
  };
  b.set_event_on_completion = [](ID3D12Fence* fence, u64 value, void* event) -> std::expected<void, ho::WinError> {
    const bool failed = bad();
    say(std::format("f{} on {} e{} {}", id(fence), value, id(event), ok_or(failed)));
    if (failed) return std::unexpected(err());
    return {};
  };
  b.wait_card = [](void* event, const char* what) -> u32 {
    say(std::format("wait_card e{} {}", id(event), what));
    return 0;
  };
  b.wait_readback = [](ID3D12Fence* fence, u64 value, void* event, u32) {
    const auto& calls = ho::relay_back_calls();
    auto armed = calls.set_event_on_completion(fence, value, event);
    if (armed) calls.wait_card(event, "a mip level read back");
    return armed;
  };
  // These stand-ins execute immediately. Delayed and removed fences have dedicated unit cases.
  b.completed = [](ID3D12Fence*) { return ~u64{0} - 1; };
  b.read_back_buffer = [](ho::Host&, gp::hostmem::Pool pool, u64 size) -> ID3D12Resource* {
    if (bad()) {
      say(std::format("read_back_buffer {} {} none", pool_name(pool), size));
      return nullptr;
    }
    const usize r = new_id();
    say(std::format("read_back_buffer {} {} r{}", pool_name(pool), size, r));
    return obj<ID3D12Resource>(r);
  };
  b.copy_texture_region = [](ID3D12GraphicsCommandList* list, ID3D12Resource* buffer,
                             const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp, ID3D12Resource* texture, u32 sub) {
    say(std::format("l{} copytex r{} fp o{} f{} {}x{}x{} p{} at 0,0,0 from r{} t0 s{} box 0", id(list), id(buffer),
                    fp.Offset, static_cast<i32>(fp.Footprint.Format), fp.Footprint.Width, fp.Footprint.Height,
                    fp.Footprint.Depth, fp.Footprint.RowPitch, id(texture), sub));
  };
  b.map = [](ID3D12Resource* buffer, u64 total) -> std::expected<const u8*, ho::WinError> {
    const bool failed = bad();
    say(std::format("r{} Map 0 0-{} {}", id(buffer), total, ok_or(failed)));
    if (failed) return std::unexpected(err());
    return pattern_at(id(buffer));
  };
  b.unmap = [](ID3D12Resource* buffer) { say(std::format("r{} Unmap 0 0-0", id(buffer))); };
  b.add_ref = [](void*) {};
  b.now_us = []() -> u64 {
    const u64 v = g_clock;
    g_clock += 7;
    return v;
  };
  b.opening = [](sh::Shadow& copy, std::span<const sh::Range> pieces) {
    std::string line = std::format("opening c{}", copy.id);
    for (const auto& [at, n] : pieces) line += std::format(" {:#x}+{:#x}", at, n);
    say(line);
  };
  b.card_merge_relay = [](sh::Shadow& copy, usize at, std::span<const u8> gpu, u64 after, std::vector<u8>&) -> usize {
    return merged(copy, "card_merge_relay", at, gpu, after);
  };
  b.relay_fetched = [](u64 number) { say(std::format("relay_fetched {}", number)); };
  return b;
}

std::vector<sh::ShadowRef> shadows(Mix& m) {
  std::vector<sh::ShadowRef> pool;
  const u32 n = m.below(4) + 1;
  for (usize i = 0; i < n; ++i) {
    const u64 base = u64{m.below(64)} * 0x10000;
    u64 skew = 0;
    switch (m.below(3)) {
      case 0: skew = 0; break;
      case 1: skew = u64{m.below(0x10000)} & ~u64{15}; break;
      default: skew = m.below(0x10000); break;
    }
    u64 len = 0;
    switch (m.below(4)) {
      case 0: len = u64{m.below(0x100)} + 1; break;
      case 1: len = u64{m.below(0x100000)} + 1; break;
      default: len = u64{m.below(0x30000)} + 1; break;
    }
    auto s = std::make_shared<sh::Shadow>();
    s->id = i;
    s->buffer = ref(new_id());
    s->start = base + skew;
    s->len = len;
    pool.push_back(std::move(s));
  }
  return pool;
}

sh::ShadowRef pick(Mix& m, const std::vector<sh::ShadowRef>& pool) {
  const usize i = m.below(static_cast<u32>(pool.size()));
  return pool[i];
}

std::vector<ho::CardPlan> plans(Mix& m, const std::vector<sh::ShadowRef>& pool, u32 dwords, u32 landed) {
  std::vector<ho::CardPlan> out;
  const u32 n = m.below(4);
  for (u32 j = 0; j < n; ++j) {
    ho::CardPlan plan;
    const u32 rn = m.below(4);
    for (u32 q = 0; q < rn; ++q) {
      sh::ShadowRef s = pick(m, pool);
      const u32 len = static_cast<u32>(s->len);
      const u32 from = m.below(len);
      const u32 more = m.below(len - from + 0x100);
      const u32 to = from + more + 1;
      ho::CardRange r;
      r.span = s->card_run(from, to);
      r.at = m.below(dwords + 8);
      r.compared = m.below(4) != 0;
      r.declared = {static_cast<usize>(s->start) + from, static_cast<usize>(s->start) + to};
      r.shadow = std::move(s);
      plan.ranges.push_back(std::move(r));
    }
    plan.sent_as = m.below(9);
    plan.inflight = m.below(4) != 0;
    const u32 back = m.below(3);
    plan.inflight_landed = landed - back;
    out.push_back(std::move(plan));
  }
  return out;
}

std::string say_plans(const std::vector<ho::CardPlan>& plans) {
  std::string out;
  for (const ho::CardPlan& p : plans) {
    out += std::format(" {{sent {} inflight {} landed {:#x}", p.sent_as, p.inflight ? 1 : 0, p.inflight_landed);
    for (const ho::CardRange& r : p.ranges)
      out += std::format(" [c{} {}-{} f{} n{} k{:#x} at{} {}]", r.shadow->id, r.span.from, r.span.to, r.span.first,
                         r.span.pieces, r.span.skew, r.at, r.compared ? 1 : 0);
    out += "}";
  }
  return out;
}

template <usize N>
std::string swap(std::array<std::atomic<u64>, N>& c, usize from = 0) {
  std::string out;
  for (usize i = from; i < N; ++i) {
    if (i > from) out += ' ';
    out += std::to_string(c[i].exchange(0, std::memory_order_relaxed));
  }
  return out;
}

std::string say_state(const std::optional<ho::RelayFetchList>& fetch) {
  std::string out;
  {
    ho::QueueOrder& order = ho::queue_order();
    const std::lock_guard lock(order.mu);
    out = std::format("state order {}", order.count);
  }
  {
    ho::RelayFetch& mark = ho::relay_fetch();
    const std::lock_guard lock(mark.mu);
    if (mark.mark)
      out += std::format(" mark f{} {} {}", id(mark.mark->fence.get()), mark.mark->value, mark.mark->told);
    else
      out += " mark none";
  }
  if (fetch) {
    out += std::format(" fetch a{}/l{} f{} e{} sent {}", id(fetch->list.first.get()), id(fetch->list.second.get()),
                       id(fetch->fence.get()), id(fetch->event), fetch->sent);
    if (fetch->buffer)
      out += std::format(" buffer r{} {}", id(fetch->buffer->buffer.get()), fetch->buffer->bytes);
    else
      out += " buffer -";
  } else {
    out += " fetch none";
  }
  {
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    if (slot.work) {
      if (slot.work->fetched)
        out += std::format(" work fetched r{} {}", id(slot.work->fetched->buffer.get()), slot.work->fetched->size);
      else
        out += " work fetched -";
      if (slot.work->inflight) {
        out += std::format(" inflight landed {:#x} brought", slot.work->inflight->landed);
        for (const ho::Brought& b : slot.work->inflight->brought)
          out += std::format(" [c{} {:#x}-{:#x} {}]", b.copy->id, b.offset, b.len, b.sent);
      } else {
        out += " inflight -";
      }
    } else {
      out += " work none";
    }
  }
  out += std::format("\nstats card {} copy_back {} relay {} inflight {}", swap(sh::counters().card_stats, 2),
                     swap(ho::report_counters().copy_back), swap(ho::card_counters().relay_stats),
                     swap(ho::card_counters().inflight_stats));
  return out;
}

u64 mask(Mix& m, u32 asks) {
  switch (m.below(4)) {
    case 0: {
      const u32 a = m.below(asks);
      return u64{1} << a;
    }
    case 1: {
      const u32 a = m.below(asks);
      const u32 b = m.below(asks);
      return (u64{1} << a) | (u64{1} << b);
    }
    default: return 0;
  }
}

u32 code(Mix& m) {
  switch (m.below(3)) {
    case 0: return 0x8007'0057u;
    case 1: return 0x887a'0005u;
    default: return 0x8000'4005u;
  }
}

std::string one_case(Mix& m, ho::Host& host, u64 c) {
  g_next = 16;
  g_clock = 1000;
  const bool late_on = m.below(4) != 0;
  g_late = late_on;
  g_code = code(m);
  const u64 s0 = m.below(20);
  const u64 s1 = m.below(20);
  host.signalled[0].store(s0);
  host.signalled[1].store(s1);
  const u32 kind = m.below(8);
  std::string out = std::format("c{}: k{} late {} signalled {} {}\n", c, kind, late_on ? 1 : 0, s0, s1);
  const std::vector<sh::ShadowRef> pool = shadows(m);
  const u32 dwords = m.below(48) + 16;
  std::vector<u32> differs;
  for (u32 i = 0; i < dwords; ++i) {
    const bool zero = m.below(3) == 0;
    const u32 d = zero ? 0 : m.below(5);
    differs.push_back(d);
  }
  const u32 landed = static_cast<u32>(m.next());
  std::vector<u32> table{0x5555};
  if (kind == 0) {
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    slot.work.reset();
    out += "work none\n";
  } else {
    for (u32 i = 0; i < dwords; ++i) {
      const bool none = m.below(6) == 0;
      const u32 e = none ? ho::INFLIGHT_NONE : landed + m.below(24) - 4;
      table.push_back(e);
    }
    const bool has_inflight = m.below(4) != 0;
    const u32 slots = u32{1} << m.below(5);
    const usize slot_at = usize{m.below(16)} * 4096;
    std::vector<ho::Brought> brought;
    const u32 nb = m.below(3);
    for (u32 i = 0; i < nb; ++i) {
      sh::ShadowRef s = pick(m, pool);
      const usize lo = m.below(static_cast<u32>(s->len) + 1);
      const usize n = usize{m.below(0x20000)} + 1;
      const u64 sent = m.below(9);
      brought.push_back(ho::Brought{std::move(s), lo, lo + n, sent});
    }
    ho::CardWork w;
    if (m.below(3) == 0) {
      const usize fid = new_id();
      w.fetched = ho::Mapped{ho::Held<ID3D12Resource>(obj<ID3D12Resource>(fid)), id(pattern_at(fid)), 0x100000};
    }
    const usize fa = new_id();
    const usize fl = new_id();
    w.fetch = ho::Prelude{ho::Held<ID3D12CommandAllocator>(obj<ID3D12CommandAllocator>(fa)),
                          ho::Held<ID3D12GraphicsCommandList>(obj<ID3D12GraphicsCommandList>(fl))};
    w.root = ho::Held<ID3D12RootSignature>(obj<ID3D12RootSignature>(new_id()));
    w.pso = ho::Held<ID3D12PipelineState>(obj<ID3D12PipelineState>(new_id()));
    const usize differs_res = new_id();
    w.differs = ho::Mapped{ho::Held<ID3D12Resource>(obj<ID3D12Resource>(differs_res)), id(differs.data()),
                           u64{dwords} * 4};
    if (has_inflight) {
      ho::CardInflight in;
      in.root = ho::Held<ID3D12RootSignature>(obj<ID3D12RootSignature>(new_id()));
      in.pso = ho::Held<ID3D12PipelineState>(obj<ID3D12PipelineState>(new_id()));
      const usize table_res = new_id();
      const usize slots_res = new_id();
      in.table = ho::Mapped{ho::Held<ID3D12Resource>(obj<ID3D12Resource>(table_res)), id(table.data()),
                            u64{dwords + 1} * 4};
      in.fetched = ho::MappedAs<u32>{ho::Held<ID3D12Resource>(obj<ID3D12Resource>(slots_res)),
                                     id(pattern().data()) + slot_at, slots};
      in.landed = landed;
      in.brought = std::move(brought);
      w.inflight = std::move(in);
    }
    out += std::format("work dwords {} slots {} at {:#x} landed {:#x}\n", dwords,
                       w.inflight ? w.inflight->fetched.size : 0, slot_at, landed);
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    slot.work = std::move(w);
  }
  {
    ho::QueueOrder& order = ho::queue_order();
    const std::lock_guard lock(order.mu);
    order.count = m.below(9);
  }
  std::optional<ho::FetchMark> mark;
  if (m.below(3) != 0) {
    const usize f = new_id();
    const u64 value = m.below(5);
    const u64 told = m.below(5);
    mark = ho::FetchMark{ho::Held<ID3D12Fence>(obj<ID3D12Fence>(f)), value, told};
  }
  {
    ho::RelayFetch& r = ho::relay_fetch();
    const std::lock_guard lock(r.mu);
    r.mark = std::move(mark);
  }
  std::optional<ho::RelayFetchList> fetch;
  if (m.below(3) == 0) {
    ho::RelayFetchList f;
    const usize la = new_id();
    const usize ll = new_id();
    f.list = ho::Prelude{ho::Held<ID3D12CommandAllocator>(obj<ID3D12CommandAllocator>(la)),
                         ho::Held<ID3D12GraphicsCommandList>(obj<ID3D12GraphicsCommandList>(ll))};
    f.fence = ho::Held<ID3D12Fence>(obj<ID3D12Fence>(new_id()));
    f.event = reinterpret_cast<void*>(new_id());
    f.sent = m.below(4);
    if (m.below(2) != 0) {
      const usize bid = new_id();
      const u64 size = u64{m.below(2) + 1} * 0x100000;
      ho::RelayFetchList::Mapping map;
      map.buffer = ho::Held<ID3D12Resource>(obj<ID3D12Resource>(bid));
      map.mapping = id(pattern_at(bid));
      map.bytes = size;
      f.buffer = std::move(map);
    }
    fetch = std::move(f);
  }
  out += say_state(fetch);
  out += "\n";
  const u32 calls = m.below(4) + 1;
  for (u32 i = 0; i < calls; ++i) {
    const u32 what = m.below(6);
    if (what == 0) {
      const usize texture = new_id();
      std::vector<std::pair<u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT>> parts;
      const u32 np = m.below(4);
      for (u32 j = 0; j < np; ++j) {
        const u32 sub = m.below(8);
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        fp.Offset = m.below(0x1000);
        fp.Footprint.Format = static_cast<DXGI_FORMAT>(m.below(100));
        fp.Footprint.Width = m.below(256) + 1;
        fp.Footprint.Height = m.below(64) + 1;
        fp.Footprint.Depth = m.below(2) + 1;
        fp.Footprint.RowPitch = m.below(0x1000) + 256;
        parts.emplace_back(sub, fp);
      }
      const u64 total = u64{m.below(0x3000)} + 1;
      const u64 k = mask(m, 10);
      g_mask = k;
      g_ask = 0;
      out += std::format("#{} read_now r{} n{} total {} mask {:#x}\n", i, texture, parts.size(), total, k);
      const auto read = ho::read_now(host, obj<ID3D12Resource>(texture), parts, total);
      out += take_out();
      if (read)
        out += std::format("read n{} h{:08x}\n", read->size(), sample(*read));
      else
        out += "read none\n";
    } else if (what == 1) {
      const std::vector<ho::CardPlan> ps = plans(m, pool, dwords, landed);
      std::vector<const ho::CardPlan*> refs;
      for (const ho::CardPlan& p : ps) refs.push_back(&p);
      g_mask = 0;
      g_ask = 0;
      out += std::format("#{} inflight{}\n", i, say_plans(ps));
      const bool done = ho::relay_card_inflight(host, refs);
      out += take_out();
      out += std::format("merged {}\n", done ? 1 : 0);
    } else {
      const std::vector<ho::CardPlan> ps = plans(m, pool, dwords, landed);
      std::vector<const ho::CardPlan*> refs;
      for (const ho::CardPlan& p : ps) refs.push_back(&p);
      const u64 k = mask(m, 12);
      g_mask = k;
      g_ask = 0;
      out += std::format("#{} back mask {:#x}{}\n", i, k, say_plans(ps));
      g_failed = false;
      ho::relay_card_back(host, refs, fetch);
      out += take_out();
      out += g_failed ? "failed\n" : "back done\n";
    }
    out += say_state(fetch);
    out += "\n";
  }
  out += take_out();
  {
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    slot.work.reset();
  }
  {
    ho::RelayFetch& r = ho::relay_fetch();
    const std::lock_guard lock(r.mu);
    r.mark.reset();
  }
  fetch.reset();
  return out;
}

int cases(u64 n) {
  const ho::RelayCalls saved = ho::relay_calls();
  const ho::RelayBackCalls saved_back = ho::relay_back_calls();
  const ho::FlightCalls saved_flights = ho::flight_calls();
  const ho::PlanCalls saved_plan = ho::plan_calls();
  ho::set_relay_calls(stand_calls());
  ho::set_relay_back_calls(stand_back_calls());
  ho::FlightCalls f;
  f.timing_on = [] { return !g_late; };
  ho::set_flight_calls(f);
  ho::PlanCalls p;
  p.release = [](void*) {};
  ho::set_plan_calls(p);
  ho::Host host;
  host.device = obj<ID3D12Device>(1);
  host.queues = {reinterpret_cast<void*>(usize{2}), reinterpret_cast<void*>(usize{3})};
  Mix m{0x4057'016bull};
  std::string out;
  for (u64 c = 0; c < n; ++c) out += one_case(m, host, c);
  // Not ours to let go: the stand-in objects are numbers. read_now's list, fence and event (numbers too) stay in its
  // static, never let go, as the Rust's.
  host.device = nullptr;
  host.queues = {};
  ho::set_relay_calls(saved);
  ho::set_relay_back_calls(saved_back);
  ho::set_flight_calls(saved_flights);
  ho::set_plan_calls(saved_plan);
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_relayback_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-relayback") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
