// refdiff gpu-host-relayland (gpu-host-16b2): host.rs's relay_land and card_back (host_relayland.cpp) against the
// Rust's lines verbatim on stand-ins (seed 0x4057_016c). Per case: the error code, whether the device reads as
// removed, what `working` answers, the queues' submitted values, 1-4 copies and 64-127 compare dwords drawn; then
// either one landing (0-4 items: flights with lists, order, plan, declared, closed and back ranges, layers; writes;
// signals) over a line holding 0-2 flights still in the air, 0-2 kept landings and junk the landing clears, or 1-3
// card_back calls of a plan each (its dwords inside the results) on the card work (none in one of eight) with a fetch
// buffer drawn, one or two fallible calls failing. Every stand-in says what it is asked; the line, the counters and
// the state are said after each call. Mapped memory is one fixed pattern; the clock moves 7 us per read. Never two
// draws in one expression.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_relayland.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_late.h"
#include "larp/gpu/host_pure.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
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
bool g_removed = false;
u64 g_armed = 0;
bool g_working = false;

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
    g_armed = value;
    return {};
  };
  b.completed = [](ID3D12Fence*) { return g_armed; };
  b.wait_card = [](void* event, const char* what) -> u32 {
    say(std::format("wait_card e{} {}", id(event), what));
    return 0;
  };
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


// The counters from `from` on, said and set back to 0.
template <usize N>
std::string take_counts(std::array<std::atomic<u64>, N>& c, usize from = 0) {
  std::string out;
  for (usize i = from; i < N; ++i) {
    if (i > from) out += ' ';
    out += std::to_string(c[i].exchange(0, std::memory_order_relaxed));
  }
  return out;
}

// ---- 16b2's own stand-ins ----
const gp::list::HostList* host_list(usize v) { return reinterpret_cast<const gp::list::HostList*>(v); }
// A flight's lists: the ids of its host lists (queue::Taken's opaque lists, let go by the Taken).
gp::queue::Taken taken(std::vector<usize> ids, std::vector<usize> order) {
  return gp::queue::Taken(new std::vector<usize>(std::move(ids)), std::move(order),
                          [](void* lists) { delete static_cast<std::vector<usize>*>(lists); });
}
const std::vector<usize>& ids_of(const gp::queue::Taken& t) {
  static const std::vector<usize> none;
  const auto* v = static_cast<const std::vector<usize>*>(t.lists());
  return v != nullptr ? *v : none;
}
std::string host_ids(std::span<const gp::list::HostList* const> runs) {
  std::string out;
  for (const gp::list::HostList* h : runs) out += std::format(" h{}", id(h));
  return out;
}
std::string say_ranges(std::span<const sh::Range> ranges) {
  std::string out;
  for (const auto& [a, b] : ranges) out += std::format(" {:#x}-{:#x}", a, b);
  return out;
}

ho::RelayLandCalls stand_land_calls() {
  ho::RelayLandCalls l;
  l.signal = [](ho::Host&, std::array<u64, 2>& submitted, usize queue) -> std::expected<u64, ho::WinError> {
    submitted[queue] += 1;
    const u64 value = submitted[queue];
    const bool failed = bad();
    say(std::format("signal {} {} {}", queue, value, ok_or(failed)));
    if (failed) return std::unexpected(err());
    return value;
  };
  l.phase = [](bool enter) { say(enter ? "phase enter" : "phase leave"); };
  l.removal_data = [](ho::Host&, std::span<const gp::list::HostList* const> runs) {
    say(std::format("removal_data{}", host_ids(runs)));
    return std::format(" [data {}]", runs.size());
  };
  l.log_messages = [](ho::Host&) { say("log_messages"); };
  l.device_removed = [](ho::Host& host) {
    say(std::format("removed_reason d{} {}", id(host.device), ok_or(g_removed)));
    return g_removed;
  };
  l.hosts = [](const gp::queue::Taken& lists) {
    std::vector<const gp::list::HostList*> out;
    for (const usize v : ids_of(lists)) out.push_back(host_list(v));
    return out;
  };
  l.say_flights = [](std::span<const ho::Flight* const> flights, std::string_view what, usize noted, bool error) {
    std::string numbers;
    for (const ho::Flight* f : flights) numbers += std::format(" {}", f->number);
    say(std::format("say_flights{} {} {} {}", numbers, what, noted, error ? 1 : 0));
  };
  l.last_notes = [](std::span<const gp::list::HostList* const> runs) {
    say(std::format("last_notes{}", host_ids(runs)));
    return std::format(" [notes {}]", runs.size());
  };
  l.relay_card_back = [](ho::Host&, std::span<const ho::CardPlan* const> plans,
                         std::optional<ho::RelayFetchList>& fetch) {
    std::string sent;
    for (const ho::CardPlan* p : plans) sent += std::format(" {}/{}", p->sent_as, p->ranges.size());
    say(std::format("relay_card_back{} fetch {}", sent, fetch ? "some" : "none"));
  };
  l.relay_hand_back = [](std::span<const ho::Declared> back) {
    std::string line = "hand_back";
    for (const auto& [s, r] : back) line += std::format(" c{}", s->id) + say_ranges(r);
    say(line);
  };
  l.read_backs = [](const gp::list::HostList& list) { say(std::format("read_backs h{}", id(&list))); };
  l.release = [](const ho::Flight& flight) { say(std::format("release {}", flight.number)); };
  l.layers_landed = [](std::vector<gp::cardzones::Layer>& layers, usize run, gp::cardzones::Sending sent) {
    std::string ids;
    for (const gp::cardzones::Layer& y : layers) ids += std::format(" y{}", y.list);
    say(std::format("layers_landed{} run {} s{}", ids, run, sent.submission));
    if (!layers.empty()) layers.erase(layers.begin());
  };
  l.landed = [](usize queue, const gp::list::HostList& list, gp::cardzones::Sending sent) {
    say(std::format("landed {} h{} s{}", queue, id(&list), sent.submission));
  };
  l.card_done = [](ho::CardPlan card) { say(std::format("card_done {}/{}", card.sent_as, card.ranges.size())); };
  l.write = [](const gp::queue::Written& what, usize at, usize bytes) {
    say(std::format("write {:#x} v{:#x} {}", at, what.value, bytes));
  };
  l.settle_late_signal = [](gp::fence::FenceRef, u64 value) { say(std::format("settle {}", value)); };
  l.presents_landed = [](u64 last) { say(std::format("presents_landed {}", last)); };
  l.bury = [](u64 last) { say(std::format("bury {}", last)); };
  l.in_air_changed = [](std::span<const sh::Range> written, std::span<const std::tuple<usize, usize, usize>> by_copy) {
    say(std::format("in_air_changed w{} c{}", written.size(), by_copy.size()));
  };
  l.working = [](bool on) {
    const bool was = std::exchange(g_working, on);
    say(std::format("working {} was {}", on ? 1 : 0, was ? 1 : 0));
    return was;
  };
  l.stood = [](u64 since) { say(std::format("stood {}", ho::relay_back_calls().now_us() - since)); };
  l.card_merge = [](sh::Shadow& copy, usize at, std::span<const u8> gpu, std::vector<u8>&) -> usize {
    return merged(copy, "card_merge", at, gpu, std::nullopt);
  };
  return l;
}

// ---- the driver ----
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
    case 0: return 0x8007'0057;
    case 1: return 0x887a'0005;
    default: return 0x8000'4005;
  }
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

// A plan whose compared dwords lie inside the results (`dwords` of them).
ho::CardPlan land_plan(Mix& m, const std::vector<sh::ShadowRef>& pool, u32 dwords) {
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
    r.at = m.below(dwords - static_cast<u32>(r.span.pieces) + 1);
    r.compared = m.below(4) != 0;
    r.declared = {static_cast<usize>(s->start) + from, static_cast<usize>(s->start) + to};
    r.shadow = std::move(s);
    plan.ranges.push_back(std::move(r));
  }
  plan.sent_as = m.below(9);
  return plan;
}

std::string say_plan(const ho::CardPlan& p) {
  std::string out = std::format(" {{sent {}", p.sent_as);
  for (const ho::CardRange& r : p.ranges)
    out += std::format(" [c{} {}-{} f{} n{} k{:#x} at{} {}]", r.shadow->id, r.span.from, r.span.to, r.span.first,
                       r.span.pieces, r.span.skew, r.at, r.compared ? 1 : 0);
  return out + "}";
}

std::vector<sh::Range> draw_ranges(Mix& m, u32 n) {
  std::vector<sh::Range> out;
  for (u32 i = 0; i < n; ++i) {
    const usize a = 0x10000 + usize{m.below(16)} * 0x100;
    const bool empty = m.below(8) == 0;
    const usize len = empty ? 0 : (usize{m.below(4)} + 1) * 0x80;
    out.emplace_back(a, a + len);
  }
  return out;
}

ho::Flight flight(Mix& m, const std::vector<sh::ShadowRef>& pool, u64 number, u32 dwords) {
  ho::Flight f;
  f.number = number;
  f.queue = m.below(2);
  f.fence = m.below(100);
  const usize nl = m.below(4);
  std::vector<usize> lists;
  for (usize i = 0; i < nl; ++i) lists.push_back(new_id());
  std::vector<usize> order;
  for (usize i = 0; i < nl; ++i)
    if (m.below(4) != 0) order.push_back(i);
  if (m.below(2) == 0) std::reverse(order.begin(), order.end());
  f.lists = taken(std::move(lists), std::move(order));
  if (m.below(2) == 0) f.card = land_plan(m, pool, dwords);
  const u32 nback = m.below(3);
  for (u32 i = 0; i < nback; ++i) {
    sh::ShadowRef s = pick(m, pool);
    const u32 n = m.below(2) + 1;
    std::vector<sh::Range> r = draw_ranges(m, n);
    f.back.emplace_back(std::move(s), std::move(r));
  }
  const u32 nclosed = m.below(2);
  for (u32 i = 0; i < nclosed; ++i) {
    ho::Closed c;
    c.copy = pick(m, pool);
    const u32 n = m.below(2) + 1;
    c.ranges = draw_ranges(m, n);
    c.from = pick(m, pool);
    f.closed.push_back(std::move(c));
  }
  const u32 nb = m.below(3);
  f.backs = draw_ranges(m, nb);
  const u32 ny = m.below(3);
  for (u32 i = 0; i < ny; ++i) {
    gp::cardzones::Layer y;
    y.list = new_id();
    f.layers.push_back(std::move(y));
  }
  f.sent_at.submission = m.below(1000);
  return f;
}

std::string joined(const std::vector<usize>& v, const char* prefix) {
  std::string out;
  for (usize i = 0; i < v.size(); ++i) out += std::format("{}{}{}", i > 0 ? " " : "", prefix, v[i]);
  return out;
}

std::string say_flight(const ho::Flight& f) {
  std::string out = std::format(" F{} q{} f{} l[{}] o[{}]", f.number, f.queue, f.fence, joined(ids_of(f.lists), "h"),
                                joined(f.order(), ""));
  out += f.card ? say_plan(*f.card) : std::string(" card -");
  for (const auto& [s, r] : f.back) out += std::format(" back c{}", s->id) + say_ranges(r);
  for (const ho::Closed& c : f.closed)
    out += std::format(" closed c{} from c{}", c.copy->id, c.from->id) + say_ranges(c.ranges);
  out += " backs" + say_ranges(f.backs);
  for (const gp::cardzones::Layer& y : f.layers) out += std::format(" y{}", y.list);
  return out + std::format(" s{}", f.sent_at.submission);
}

std::vector<ho::Late> items(Mix& m, const std::vector<sh::ShadowRef>& pool, u32 dwords, u64& number) {
  std::vector<ho::Late> out;
  const u32 n = m.below(5);
  for (u32 i = 0; i < n; ++i) {
    switch (m.below(4)) {
      case 0:
      case 1: {
        number += u64{m.below(3)} + 1;
        out.emplace_back(flight(m, pool, number, dwords));
        break;
      }
      case 2: {
        ho::LateWrite w;
        w.address = 0x2000'0000 + usize{m.below(0x1000)} * 8;
        w.what.value = m.next();
        w.bytes = m.below(2) == 0 ? 4 : 8;
        w.fence = m.below(50);
        out.emplace_back(std::move(w));
        break;
      }
      default: {
        ho::LateSignal s;
        s.value = m.below(1000);
        out.emplace_back(std::move(s));
        break;
      }
    }
  }
  return out;
}

std::string say_items(const std::vector<ho::Late>& items) {
  std::string out;
  for (const ho::Late& item : items) {
    if (const ho::Flight* f = std::get_if<ho::Flight>(&item)) {
      out += say_flight(*f);
    } else if (const ho::LateWrite* w = std::get_if<ho::LateWrite>(&item)) {
      out += std::format(" W{:#x} v{:#x} {} f{}", w->address, w->what.value, w->bytes, w->fence);
    } else if (const ho::LateSignal* s = std::get_if<ho::LateSignal>(&item)) {
      out += std::format(" S{}", s->value);
    }
  }
  return out;
}

// The owner as a number that does not move between runs: 0 for none, the copy's id + 1, or 99 if not in the pool.
usize owner_key(const std::vector<sh::ShadowRef>& pool, usize owner) {
  if (owner == 0) return 0;
  for (const sh::ShadowRef& s : pool)
    if (id(s.get()) == owner) return s->id + 1;
  return 99;
}

std::string say_line(const std::vector<sh::ShadowRef>& pool) {
  const std::lock_guard lock(ho::line_mutex());
  const ho::Line& line = ho::line_locked();
  std::string out = std::format("line n{} written{} by_copy", line.line.size(), say_ranges(line.written));
  // In the order of the copies' ids (the line's is the copies' addresses').
  std::vector<std::tuple<usize, usize, usize>> by;
  for (const auto& [o, a, b] : line.by_copy) by.emplace_back(owner_key(pool, o), a, b);
  std::sort(by.begin(), by.end());
  for (const auto& [k, a, b] : by) out += std::format(" {}:{:#x}-{:#x}", k, a, b);
  out += std::format(" lists {} settling {} poke {} landed", line.lists, line.settling ? 1 : 0, line.poke ? 1 : 0);
  for (const auto& [t, lists] : line.landed) {
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(t.time_since_epoch()).count();
    out += std::format(" t{} [{}] o[{}]", us, joined(ids_of(lists), "h"), joined(lists.order(), ""));
  }
  return out + std::format(" in_hand {}", line.in_hand.size());
}

std::string say_work() {
  ho::CardWorkSlot& slot = ho::card_work();
  const std::lock_guard lock(slot.mu);
  if (!slot.work) return " work none";
  if (!slot.work->fetched) return " work fetched -";
  return std::format(" work fetched r{} {}", id(slot.work->fetched->buffer.get()), slot.work->fetched->size);
}

void clear_line() {
  const std::lock_guard lock(ho::line_mutex());
  ho::Line& line = ho::line_locked();
  line.line.clear();
  line.written.clear();
  line.by_copy.clear();
  line.lists = 0;
  line.settling = false;
  line.poke = false;
  line.landed.clear();
  line.in_hand.clear();
}

std::string one_case(Mix& m, ho::Host& host, u64 c) {
  g_next = 16;
  g_clock = 1000;
  g_code = code(m);
  const u64 s0 = m.below(20);
  const u64 s1 = m.below(20);
  g_removed = m.below(8) == 0;
  g_working = m.below(2) == 0;
  const u32 kind = m.below(2);
  std::string out = std::format("c{}: k{} code {:#x} removed {} working {} submitted {} {}\n", c, kind, g_code,
                                g_removed ? 1 : 0, g_working ? 1 : 0, s0, s1);
  const std::vector<sh::ShadowRef> pool = shadows(m);
  out += "pool";
  for (const sh::ShadowRef& s : pool) out += std::format(" c{} {:#x}+{:#x}", s->id, s->start, s->len);
  out += "\n";
  const u32 dwords = m.below(64) + 64;
  std::vector<u32> differs;
  for (u32 i = 0; i < dwords; ++i) {
    const bool zero = m.below(3) == 0;
    const u32 d = zero ? 0 : m.below(5);
    differs.push_back(d);
  }
  if (kind == 0) {
    u64 number = m.below(50);
    std::vector<ho::Late> landing = items(m, pool, dwords, number);
    {
      const std::lock_guard lock(ho::line_mutex());
      ho::Line& line = ho::line_locked();
      const u32 air = m.below(3);
      for (u32 i = 0; i < air; ++i) {
        number += u64{m.below(3)} + 1;
        line.line.emplace_back(flight(m, pool, number, dwords));
      }
      const u32 kept = m.below(3);
      for (u32 i = 0; i < kept; ++i) {
        const u64 t = m.below(500);
        const usize nl = m.below(3);
        std::vector<usize> lists;
        for (usize j = 0; j < nl; ++j) lists.push_back(new_id());
        std::vector<usize> order;
        for (usize j = 0; j < nl; ++j) order.push_back(j);
        line.landed.emplace_back(std::chrono::steady_clock::time_point(std::chrono::microseconds(t)),
                                 taken(std::move(lists), std::move(order)));
      }
      const u32 hand = m.below(3);
      for (u32 i = 0; i < hand; ++i) {
        gp::queue::Written w;
        w.value = m.next();
        line.in_hand.emplace_back(usize{0x3000'0000}, w, usize{8});
      }
      line.written.emplace_back(1, 2);
      line.by_copy.emplace_back(0, 1, 2);
      line.lists = 99;
      line.settling = true;
      line.poke = false;
    }
    out += std::format("#land{}\n", say_items(landing));
    {
      const std::lock_guard lock(ho::line_mutex());
      out += std::format("air{}\n", say_items(ho::line_locked().line));
    }
    std::optional<ho::RelayFetchList> fetch;
    g_failed = false;
    ho::relay_land(host, std::move(landing), fetch);
    out += take_out();
    out += g_failed ? "failed\n" : "land done\n";
    out += say_line(pool);
    const u64 finished = ho::retirement().finished.exchange(0, std::memory_order_relaxed);
    const std::string relay = take_counts(ho::card_counters().relay_stats);
    const std::string copy_back = take_counts(ho::report_counters().copy_back);
    const std::string land = take_counts(ho::land_stats());
    out += std::format("\nstate finished {} relay {} copy_back {} land {}\n", finished, relay, copy_back, land);
    clear_line();
  } else {
    if (m.below(8) != 0) {
      ho::CardWork w;
      const usize differs_res = new_id();
      const usize la = new_id();
      const usize ll = new_id();
      w.fetch = ho::Prelude{ho::Held<ID3D12CommandAllocator>(obj<ID3D12CommandAllocator>(la)),
                            ho::Held<ID3D12GraphicsCommandList>(obj<ID3D12GraphicsCommandList>(ll))};
      w.root = ho::Held<ID3D12RootSignature>(obj<ID3D12RootSignature>(new_id()));
      w.pso = ho::Held<ID3D12PipelineState>(obj<ID3D12PipelineState>(new_id()));
      w.differs = ho::Mapped{ho::Held<ID3D12Resource>(obj<ID3D12Resource>(differs_res)), id(differs.data()),
                             u64{dwords} * 4};
      if (m.below(2) != 0) {
        const usize b = new_id();
        const u64 size = (u64{m.below(2)} + 1) * 0x100000;
        w.fetched = ho::Mapped{ho::Held<ID3D12Resource>(obj<ID3D12Resource>(b)), id(pattern_at(b)), size};
      }
      ho::CardWorkSlot& slot = ho::card_work();
      const std::lock_guard lock(slot.mu);
      slot.work = std::move(w);
    }
    out += std::format("work dwords {}{}\n", dwords, say_work());
    std::array<u64, 2> submitted{s0, s1};
    std::set<std::tuple<usize, usize, usize>> seen;
    const u32 calls = m.below(3) + 1;
    for (u32 i = 0; i < calls; ++i) {
      const bool clear = m.below(4) == 0;
      if (clear) seen.clear();
      const ho::CardPlan plan = land_plan(m, pool, dwords);
      const u64 k = mask(m, 10);
      g_mask = k;
      g_ask = 0;
      out += std::format("#{} back clear {} mask {:#x}{}\n", i, clear ? 1 : 0, k, say_plan(plan));
      g_failed = false;
      ho::card_back(host, plan, submitted, seen);
      out += take_out();
      out += g_failed ? "failed\n" : "back done\n";
      const std::string work = say_work();
      const std::string stats = take_counts(gp::shadow::counters().card_stats, 2);
      const std::string copy_back = take_counts(ho::report_counters().copy_back);
      out += std::format("state submitted {} {} seen {}{} card_stats {} copy_back {}\n", submitted[0], submitted[1],
                         seen.size(), work, stats, copy_back);
    }
    ho::CardWorkSlot& slot = ho::card_work();
    const std::lock_guard lock(slot.mu);
    slot.work.reset();
  }
  out += take_out();
  return out;
}

int cases(u64 n) {
  const ho::RelayCalls saved = ho::relay_calls();
  const ho::RelayBackCalls saved_back = ho::relay_back_calls();
  const ho::RelayLandCalls saved_land = ho::relay_land_calls();
  const ho::PlanCalls saved_plan = ho::plan_calls();
  ho::set_relay_calls(stand_calls());
  ho::set_relay_back_calls(stand_back_calls());
  ho::set_relay_land_calls(stand_land_calls());
  ho::PlanCalls p;
  p.release = [](void*) {};
  ho::set_plan_calls(p);
  ho::Host host;
  host.device = obj<ID3D12Device>(1);
  host.queues = {reinterpret_cast<void*>(usize{2}), reinterpret_cast<void*>(usize{3})};
  host.fences = {reinterpret_cast<void*>(usize{4}), reinterpret_cast<void*>(usize{5})};
  host.event = reinterpret_cast<void*>(usize{6});
  Mix m{0x4057'016cull};
  std::string out;
  for (u64 c = 0; c < n; ++c) out += one_case(m, host, c);
  // Not ours to let go: the stand-in objects are numbers.
  host.device = nullptr;
  host.queues = {};
  host.fences = {};
  host.event = nullptr;
  ho::set_relay_calls(saved);
  ho::set_relay_back_calls(saved_back);
  ho::set_relay_land_calls(saved_land);
  ho::set_plan_calls(saved_plan);
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_relayland_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-relayland") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
