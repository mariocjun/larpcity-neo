// refdiff gpu-host-submit (gpu-host-18b): host.rs's Host::submit (host_submit.cpp) against the Rust's lines verbatim
// (0104-patched host.rs) on stand-ins (seed 0x4057_018b). Per case: a pool of host copies and buffer objects; 0-3
// lists with what each holds (its repeat, marks, refreshes, read-backs, writes, closed ranges, pipelines, open uses);
// the line's written ranges; the thread's plan; late, own, the queue, the title's waits, the submission lock's
// values, the clock's step; then one submission. Every stand-in says what it is asked and answers from the case's
// own draws, in the order of the calls. Never two draws in one expression.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_submit.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"

using namespace larp;
namespace gp = larp::gpu;
namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;
namespace bo = larp::gpu::bufobj;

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

using HostList = gp::list::HostList;
using Runs = ho::SubmitCalls::Runs;

// What a list of the case holds; the HostList is its number, 1 up.
struct OneList {
  gp::list::Repeat repeat{};
  bool title = false;
  bool released = false;
  bool ends = false;
  u64 hudless = 0;
  // (copy, address, bytes, exact)
  std::vector<std::tuple<u32, usize, usize, bool>> copies;
  std::vector<ho::Back> backs;
  std::vector<ho::DeferredWrite> writes;
  std::vector<std::tuple<sh::ShadowRef, usize, usize, sh::ShadowRef>> closed;
  std::set<std::string, std::less<>> pipelines;
  std::vector<bo::ObjectRef> open;
};

std::string g_said;
Mix g_ans{0};
usize g_next = 0;
u64 g_now = 0;
u64 g_step = 0;
std::array<bool, 5> g_unwatched{};
std::array<bool, 4> g_class{};
std::vector<OneList> g_lists;
struct Failed {};

void say(const std::string& line) {
  g_said += line;
  g_said += '\n';
}
u32 ans(u32 n) { return g_ans.below(n); }
usize new_id() { return g_next++; }
usize id(const void* p) { return reinterpret_cast<usize>(p); }
ID3D12CommandList* command_list(usize v) { return reinterpret_cast<ID3D12CommandList*>(v); }
// The host copy of the pool at `i`.
sh::ShadowRef pool(u32 i) {
  return sh::ShadowRef(std::shared_ptr<void>(), reinterpret_cast<sh::Shadow*>(usize{i} + 1));
}
OneList& at(const HostList& l) { return g_lists[id(&l) - 1]; }
ho::WinError err() {
  const std::array<u32, 3> codes{0x8007'0057, 0x887a'0005, 0x8007'000e};
  return ho::error_from_hresult(static_cast<i32>(codes[ans(3)]));
}
// Answers true one time in `n`, said.
bool flag(const std::string& what, u32 n) {
  const bool b = ans(n) == 0;
  say(std::format("{} -> {}", what, b ? 1 : 0));
  return b;
}
std::string host_ids(Runs runs) {
  std::string out;
  for (const HostList* h : runs) out += std::format(" h{}", id(h));
  return out;
}
std::string list_ids(std::span<ID3D12CommandList* const> lists) {
  std::string out;
  for (ID3D12CommandList* l : lists) out += std::format(" c{}", id(l));
  return out;
}
std::string say_back(std::span<const ho::Declared> back) {
  std::string out;
  for (const auto& [s, ranges] : back) {
    out += std::format(" s{}:", id(s.get()));
    for (const auto& [a, b] : ranges) out += std::format("({:#x},{:#x})", a, b);
  }
  return out;
}
std::string say_opt(std::optional<usize> v) { return v ? std::to_string(*v) : std::string("none"); }
std::string say_plan(const ho::CardPlan& p) {
  std::string out = std::format("P{}[", p.sent_as);
  for (const ho::CardRange& r : p.ranges) out += std::format(" s{}", id(r.shadow.get()));
  return out + " ]";
}
std::string say_list(const std::vector<usize>& v) {
  std::string out = "[";
  for (usize i = 0; i < v.size(); ++i) out += std::format("{}{}", i == 0 ? "" : ", ", v[i]);
  return out + "]";
}
std::optional<usize> why_answer(u32 n) {
  const u32 k = ans(n);
  if (k == 0) return ho::WHY_READ;
  if (k == 1) return ho::WHY_RUN;
  return std::nullopt;
}

ho::SubmitCalls stand_calls() {
  ho::SubmitCalls k;
  k.sweep = [](ho::Host&, bool late) { say(std::format("sweep {}", late ? 1 : 0)); };
  k.settle = [](ho::Host&, std::array<u64, 2>& submitted, usize why) {
    say(std::format("settle {} {} {}", why, submitted[0], submitted[1]));
  };
  k.title_ordered = [](ho::Host&, usize queue, std::array<u64, 2> after) {
    const u64 v = ans(30);
    say(std::format("title_ordered {} {} {} -> {}", queue, after[0], after[1], v));
    return v;
  };
  k.graphics_lists = [](ho::Host&, const ho::Touch& t, u64 floor) {
    say(std::format("graphics_lists {} {}", t.from, floor));
  };
  k.compute_lists = [](ho::Host&, const ho::Touch& t, u64 title, u64 floor, bool setup) {
    say(std::format("compute_lists {} {} {} {}", t.from, title, floor, setup ? 1 : 0));
  };
  k.compute_lists_no_flights = [](ho::Host&, u64 title, bool setup) {
    say(std::format("compute_lists_no_flights {} {}", title, setup ? 1 : 0));
  };
  k.behind_fetch = [](ho::Host&) { say("behind_fetch"); };
  k.working = [](bool on) {
    const bool was = ans(2) == 0;
    say(std::format("working {} -> {}", on ? 1 : 0, was ? 1 : 0));
    return was;
  };
  k.stood = [](u64 since) { say(std::format("stood {}", since)); };
  k.submitting = [](u64 phase, usize lists) { say(std::format("submitting {} {}", phase, lists)); };
  k.bury = [](u64 n) { say(std::format("bury {}", n)); };
  k.plan_card_order = [](Runs runs) { say("plan_card_order" + host_ids(runs)); };
  k.recheck_plan = [] { return flag("recheck_plan", 2); };
  k.late_blocked = [](Runs runs) {
    const std::optional<usize> v = why_answer(4);
    say(std::format("late_blocked{} -> {}", host_ids(runs), say_opt(v)));
    return v;
  };
  k.blocked_by = [](std::span<const std::pair<usize, usize>> written,
                    std::span<const std::tuple<usize, usize, usize>> by_copy, Runs runs) {
    const std::optional<usize> v = why_answer(3);
    say(std::format("blocked_by w{} c{}{} 0 -> {}", written.size(), by_copy.size(), host_ids(runs), say_opt(v)));
    return v;
  };
  k.stale_under_flights = [](Runs runs) { return flag("stale" + host_ids(runs), 2); };
  k.flying = [] { return flag("flying", 2); };
  k.relay_wait = [](usize why, const std::function<bool(const ho::Line&)>& done) {
    const bool d = done(ho::line_locked());
    say(std::format("relay_wait {} done {}", why, d ? 1 : 0));
  };
  k.late = [] { return flag("late", 2); };
  k.order = [](ho::Host&, usize queue, u64 value, usize why) {
    return flag(std::format("order {} {} {}", queue, value, why), 2);
  };
  k.sends_signal = [](ho::Host&, std::array<u64, 2>& submitted, bool late) {
    const u64 more = ans(2);
    submitted[0] += more;
    say(std::format("sends_signal {} +{}", late ? 1 : 0, more));
  };
  k.has_flights = [](ho::Host&, usize of, u64 floor) { return flag(std::format("has_flights {} {}", of, floor), 2); };
  k.send_groups = [](ho::Host&, std::array<u64, 2>& submitted, usize queue, std::span<ID3D12CommandList* const> lists,
                     std::span<const usize> ends) -> std::expected<std::pair<std::vector<u64>, u64>, ho::WinError> {
    const bool bad = ans(12) == 0;
    // (Asked on another thread's behalf: the lock is this thread's own.)
    const bool held = queue == 1;
    say(std::format("send_groups {} [{} ] {} held {} {}", queue, list_ids(lists),
                    say_list(std::vector<usize>(ends.begin(), ends.end())), held ? 1 : 0, bad ? 1 : 0));
    if (bad) return std::unexpected(err());
    std::vector<u64> marks;
    for (usize i = 0; i < ends.size(); ++i) {
      submitted[queue] += 1;
      marks.push_back(submitted[queue]);
    }
    submitted[queue] += 1;
    return std::pair{std::move(marks), submitted[queue]};
  };
  k.send_lists = [](ho::Host&, std::array<u64, 2>& submitted, usize queue,
                    std::span<ID3D12CommandList* const> lists) -> std::expected<u64, ho::WinError> {
    const bool bad = ans(12) == 0;
    say(std::format("send_lists {} [{} ] {}", queue, list_ids(lists), bad ? 1 : 0));
    if (bad) return std::unexpected(err());
    submitted[queue] += 1;
    return submitted[queue];
  };
  k.object_send = [](ho::Host&, u64 n) { say(std::format("object_send {}", n)); };
  k.texture_send = [](ho::Host&, u64 n) { say(std::format("texture_send {}", n)); };
  k.pieces_send = [](ho::Host&, u64 n) { say(std::format("pieces_send {}", n)); };
  k.small_send = [](ho::Host&, u64 n) { say(std::format("small_send {}", n)); };
  k.small_and_heap_send = [](ho::Host&, u64 n) { say(std::format("small_and_heap_send {}", n)); };
  k.signal_copies = [](ho::Host&) { say("signal_copies"); };
  k.behind_copies = [](ho::Host&, usize queue) { say(std::format("behind_copies {}", queue)); };
  k.card_sent = [](ho::Host&, usize queue) { say(std::format("card_sent {}", queue)); };
  k.sync_list = [](ho::Host&, u64 n) {
    const bool some = ans(3) != 0;
    const usize v = new_id();
    say(std::format("sync_list {} -> {}", n, some ? v : 0));
    return command_list(some ? v : 0);
  };
  k.card_results_low = [] { return flag("card_results_low", 4); };
  k.card_before = [](ho::Host&, std::span<const ho::Declared> back, bool flown) -> std::optional<ho::CardPlan> {
    const u32 kind = ans(3);
    say(std::format("card_before{} {} -> {}", say_back(back), flown ? 1 : 0, kind));
    if (kind == 0) return std::nullopt;
    const u32 n = ans(3);
    ho::CardPlan plan;
    plan.sent_as = new_id();
    if (kind == 2) plan.check = ho::Held<ID3D12CommandList>(command_list(new_id()));
    for (u32 i = 0; i < n; ++i) {
      ho::CardRange r;
      r.shadow = pool(i);
      plan.ranges.push_back(std::move(r));
    }
    return plan;
  };
  k.card_done = [](ho::CardPlan plan) { say("card_done " + say_plan(plan)); };
  k.card_back = [](ho::Host&, const ho::CardPlan& plan, std::array<u64, 2>& submitted) {
    submitted[0] += 1;
    say(std::format("card_back {} 0", say_plan(plan)));
  };
  k.declared_writes = [](Runs runs) {
    const u32 n = ans(3);
    std::vector<ho::Declared> out;
    for (u32 i = 0; i < n; ++i) {
      const usize a = usize{ans(64)} * 16;
      const usize l = usize{ans(8)} * 16;
      out.push_back({pool(i), {{a, a + l}}});
    }
    say(std::format("declared_writes{} ->{}", host_ids(runs), say_back(out)));
    return out;
  };
  k.hand_back = [](std::span<const ho::Declared> back) { say("hand_back" + say_back(back)); };
  k.read_backs = [](const HostList& l) { say(std::format("read_backs h{}", id(&l))); };
  k.touch_of = [](Runs runs, const ho::CardPlan* card, const gp::list::PreludeNotes& noted, u64 from) {
    say(std::format("touch{} {} {} {} from {}", host_ids(runs), card != nullptr ? say_plan(*card) : std::string("none"),
                    say_list(noted.moves), say_list(noted.read), from));
    ho::Touch t;
    t.from = from;
    return t;
  };
  k.removal_data = [](const ho::Host&, Runs runs) {
    const u32 v = ans(100);
    say("removal_data" + host_ids(runs));
    return std::format("; data {}", v);
  };
  k.log_messages = [](const ho::Host&) { say("log_messages"); };
  k.last_notes = [](Runs runs) {
    const u32 v = ans(100);
    say("last_notes" + host_ids(runs));
    return std::format("; notes {}", v);
  };
  k.list_of = [](const HostList& l) { return command_list(id(&l) + 100); };
  k.repeat = [](const HostList& l) { return at(l).repeat; };
  k.is_title = [](const HostList& l) { return at(l).title; };
  k.released = [](const HostList& l) { return at(l).released; };
  k.skippable = [](const HostList& l) { return flag(std::format("skippable h{}", id(&l)), 2); };
  k.ends_at_write = [](const HostList& l) { return at(l).ends; };
  k.layouts_submitted = [](const HostList& l) { say(std::format("layouts_submitted h{}", id(&l))); };
  k.take_hudless = [](const HostList& l) {
    say(std::format("take_hudless h{}", id(&l)));
    return at(l).hudless;
  };
  k.run_deferred = [](const HostList& l, ho::Batch&) { return flag(std::format("run_deferred h{}", id(&l)), 2); };
  k.flush = [](ho::Batch&) { say("flush"); };
  k.prelude = [](const HostList& l, gp::list::PreludeNotes& noted) {
    const bool some = ans(3) == 0;
    const usize v = new_id();
    if (some) {
      noted.read.push_back(v);
      noted.moves.push_back(v + 1);
    }
    say(std::format("prelude h{} -> {}", id(&l), some ? v : 0));
    return command_list(some ? v : 0);
  };
  k.refreshes = [](const HostList& l, const std::function<void(const sh::Shadow&, usize, usize)>& f) {
    for (const auto& [s, a, len, exact] : at(l).copies) {
      if (!exact) f(*pool(s), a, len);
    }
  };
  k.backs = [](const HostList& l) { return at(l).backs; };
  k.writes = [](const HostList& l) { return at(l).writes; };
  k.card_closed = [](const HostList& l) { return at(l).closed; };
  k.take_open_uses = [](const HostList& l) {
    say(std::format("take_open_uses h{}", id(&l)));
    return at(l).open;
  };
  k.pipelines = [](const HostList& l) { return at(l).pipelines; };
  k.unwatched = [](const sh::Shadow& s) { return g_unwatched[id(&s)]; };
  k.preparing = [](u64 n) { say(std::format("preparing {}", n)); };
  k.take_snapshots = [] { say("take_snapshots"); };
  k.object_written = [](const bo::ObjectRef& o) {
    const bool sent = ans(2) == 0;
    say(std::format("object_written o{} -> {}", o->start, sent ? 1 : 0));
    return sent ? bo::Closed::Sent : bo::Closed::BeforeUse;
  };
  k.owned_sends_waiting = [] { return flag("owned_sends_waiting", 2); };
  k.relay_fetched = [](u64 n) { say(std::format("relay_fetched {}", n)); };
  k.ask_once = [](std::span<const std::pair<usize, usize>> ranges) {
    std::vector<std::pair<usize, usize>> r(ranges.begin(), ranges.end());
    std::sort(r.begin(), r.end());
    std::string line = "ask_once";
    for (const auto& [a, b] : r) line += std::format(" {:#x}-{:#x}", a, b);
    say(line);
  };
  k.ask_once_end = [] { say("ask_once_end"); };
  k.make_waiting = [] { say("make_waiting"); };
  k.slotfree_send = [] { say("slotfree::send"); };
  k.sparse_send = [] { say("sparse::send"); };
  k.heapfeed_queued = [] { return flag("heapfeed::queued", 2); };
  k.heapfeed_send = [](u64 n) { say(std::format("heapfeed::send {}", n)); };
  k.layers_before = [](usize run, usize queue) { say(std::format("layers_before {} {}", run, queue)); };
  k.discard = [](const HostList& l) { say(std::format("discard h{}", id(&l))); };
  k.layers_sent = [](usize runs, usize queue) {
    std::vector<gp::cardzones::Layer> out;
    std::string line = std::format("layers_sent {} {} ->", runs, queue);
    for (usize i = 0; i < runs; ++i) {
      gp::cardzones::Layer l;
      l.list = new_id();
      line += std::format(" y{}", l.list);
      out.push_back(std::move(l));
    }
    say(line);
    return out;
  };
  k.sent_at = [] {
    gp::cardzones::Sending s;
    s.submission = new_id();
    say(std::format("sent_at s{}", s.submission));
    return s;
  };
  k.layers_unread = [] { say("layers_unread"); };
  k.skipped = [] { say("skipped"); };
  k.hudless_submitted = [](u64 v) { say(std::format("hudless {}", v)); };
  k.pix_capturing = [] { return flag("capturing", 8); };
  k.opt_skip_untouched_lists = [] { return flag("opt_skip", 2) || flag("opt_skip2", 2); };
  k.opt_copy_batch = [] { return flag("opt_copy_batch", 2); };
  k.copyback_behind = [](Runs runs, u64 n, std::vector<usize>& moves) {
    const bool some = ans(3) == 0;
    const usize v = new_id();
    const u32 moved = ans(3);
    for (u32 i = 0; i < moved; ++i) moves.push_back(v * 10 + i);
    say(std::format("copyback::behind{} {} m{} -> {}", host_ids(runs), n, moved, some ? v : 0));
    return command_list(some ? v : 0);
  };
  k.in_class = [](const bo::Object& o) { return g_class[o.start]; };
  k.lock_event = [](const bo::Object& o) { say(std::format("lock_event o{}", o.start)); };
  k.sent_at_submission = [](u64 n) { say(std::format("sent_at_submission {}", n)); };
  k.write = [](const gp::queue::Written& w, usize to, usize bytes) {
    say(std::format("write {:#x} {} {}", to, w.value, bytes));
  };
  k.set_event = [](ho::Host&, u64 value) -> std::expected<void, ho::WinError> {
    const bool bad = ans(12) == 0;
    say(std::format("set_event f0 {} {}", value, bad ? 1 : 0));
    if (bad) return std::unexpected(err());
    return {};
  };
  k.wait_event = [](ho::Host& h) -> std::expected<u64, ho::WinError> {
    say("wait 1");
    return h.submitted.value[0];
  };
  k.removed = [](ho::Host&) { return flag("removed", 10); };
  k.now_us = [] { return std::exchange(g_now, g_now + g_step); };
  k.say = [](bool error, std::string_view text) { say(std::format("{} {}", error ? "error" : "warn", text)); };
  k.fail = [](std::string what) {
    say("fail " + what);
    throw Failed{};
  };
  return k;
}

std::string say_sent(const ho::Sent& s) {
  std::string o = std::format("sent {} q{} f{} card {}\n", s.number, s.queue, s.fence,
                              s.card ? say_plan(*s.card) : std::string("none"));
  o += std::format("  back{}\n", say_back(s.back));
  for (const ho::Closed& c : s.closed) {
    o += std::format("  closed s{} from s{}:", id(c.copy.get()), id(c.from.get()));
    for (const auto& [a, b] : c.ranges) o += std::format(" {:#x}-{:#x}", a, b);
    o += '\n';
  }
  o += "  backs";
  for (const auto& [a, b] : s.backs) o += std::format(" {:#x}-{:#x}", a, b);
  o += "\n  writes";
  for (const ho::LateWrite& w : s.writes) o += std::format(" {:#x}={}/{}@{}", w.address, w.what.value, w.bytes, w.fence);
  o += '\n';
  if (!s.touch) {
    o += "  touch none\n";
  } else {
    std::string pending;
    const ho::Touch& t = s.touch->get_or_build([&](const gp::list::PreludeNotes& noted, u64 from) {
      pending = std::format("  touch pending {} {} {}\n", say_list(noted.moves), say_list(noted.read), from);
      ho::Touch built;
      built.from = from;
      return built;
    });
    o += !pending.empty() ? pending : std::format("  touch ready {}\n", t.from);
  }
  o += "  layers";
  for (const gp::cardzones::Layer& l : s.layers) o += std::format(" y{}", l.list);
  return o + std::format(" at {}\n", s.sent_at.submission);
}

std::string one_case(Mix& m, u64 c) {
  g_next = 1000;
  for (u32 i = 0; i < 4; ++i) g_unwatched[i + 1] = m.below(4) == 0;
  std::array<bo::ObjectRef, 3> objects;
  for (u32 i = 0; i < 3; ++i) {
    const usize len = m.below(1000);
    g_class[i + 1] = m.below(4) != 0;
    objects[i] = std::make_shared<bo::Object>(usize{i} + 1, len, u16{0}, u16{0}, bo::Heap{}, false, false);
  }
  const u32 n = m.below(4);
  g_lists.clear();
  for (u32 i = 0; i < n; ++i) {
    OneList l;
    l.repeat.syncs = m.below(3) == 0;
    l.repeat.again = m.below(2) == 0;
    l.repeat.worked = m.below(2) == 0;
    l.title = m.below(4) != 0;
    l.released = m.below(6) == 0;
    l.ends = m.below(3) == 0;
    l.hudless = m.below(3);
    const u32 copies = m.below(4);
    for (u32 j = 0; j < copies; ++j) {
      const u32 s = m.below(4);
      const usize a = usize{m.below(64)} * 16;
      const usize len = m.below(16);
      const bool exact = m.below(4) == 0;
      l.copies.emplace_back(s, a, len, exact);
    }
    const u32 backs = m.below(3);
    for (u32 j = 0; j < backs; ++j) {
      const usize dst = m.below(4096);
      const usize row = usize{m.below(3)} * 16;
      const usize rows = m.below(3);
      const bool huge = m.below(8) == 0;
      const usize pitch = m.below(64);
      const bool far_off = m.below(8) == 0;
      ho::Back b;
      b.dst = far_off ? ~usize{0} - dst : dst;
      b.rows = {row, rows, huge ? ~usize{0} - pitch : pitch};
      l.backs.push_back(b);
    }
    const u32 writes = m.below(3);
    for (u32 j = 0; j < writes; ++j) {
      ho::DeferredWrite w;
      w.dst = m.below(4096);
      w.what.value = m.below(1000);
      w.bytes = m.below(2) == 0 ? 4 : 8;
      l.writes.push_back(w);
    }
    const u32 closed = m.below(4);
    for (u32 j = 0; j < closed; ++j) {
      const u32 s = m.below(2);
      const u32 f = m.below(2);
      const usize a = usize{m.below(3)} * 16;
      const usize len = usize{m.below(2)} * 16 + 16;
      l.closed.emplace_back(pool(s), a, len, pool(f + 1));
    }
    const u32 pipelines = m.below(3);
    for (u32 j = 0; j < pipelines; ++j) {
      const std::array<const char*, 4> names{"cs \"a\"", "ps_b", "gs\\c", "plain"};
      l.pipelines.insert(names[m.below(4)]);
    }
    const u32 open = m.below(3);
    for (u32 j = 0; j < open; ++j) l.open.push_back(objects[m.below(3)]);
    g_lists.push_back(std::move(l));
  }
  {
    const std::lock_guard lock(ho::line_mutex());
    ho::Line& line = ho::line_locked();
    line.written.clear();
    line.by_copy.clear();
    const u32 w = m.below(3);
    for (u32 i = 0; i < w; ++i) {
      const usize a = usize{m.below(32)} * 16 + usize{i} * 1024;
      const usize len = usize{m.below(64)} + 1;
      line.written.emplace_back(a, a + len);
      if (m.below(2) == 0) line.by_copy.emplace_back(1, a, a + len);
    }
  }
  auto& planned = ho::late_plan().planned;
  planned.clear();
  const u32 nplan = m.below(4);
  for (u32 i = 0; i < nplan; ++i) {
    const u32 kind = m.below(5);
    const u32 s = m.below(4);
    const usize a = usize{m.below(128)} * 16;
    const usize len = m.below(128);
    const usize li = m.below(4);
    ho::Planned p;
    switch (kind) {
      case 0:
        p.kind = ho::Planned::Kind::Copy;
        p.source = pool(s);
        p.dest = pool(0);
        p.a = a;
        p.b = len;
        break;
      case 1:
        p.kind = ho::Planned::Kind::Refresh;
        p.pieces.emplace_back(pool(s), a, a + len);
        p.pieces.emplace_back(pool(1), a + 8, a + len + 8);
        break;
      case 2:
        p.kind = ho::Planned::Kind::Fill;
        p.source = pool(s);
        p.a = li;
        p.b = a;
        p.c = a + len;
        break;
      default:
        p.kind = ho::Planned::Kind::Wait;
        p.a = li;
        p.b = a;
        p.c = a + len;
        break;
    }
    planned.insert_or_assign(usize{i} + 1, std::move(p));
  }
  const bool late = m.below(3) != 0;
  const bool own = m.below(4) == 0;
  const usize queue = m.below(2);
  const u64 a0 = m.below(20);
  const u64 a1 = m.below(20);
  const u64 s0 = m.below(50);
  const u64 s1 = m.below(50);
  const u64 order = m.below(100);
  const bool slow = m.below(8) == 0;
  const u64 step = u64{m.below(90)} + 5;
  const u64 start = m.below(1000);
  const u64 seed = m.next();
  ho::queue_order().count = order;
  g_step = slow ? 140'000 + step : step;
  g_now = start;
  g_ans = Mix{seed};
  ho::Host host;
  host.submitted.value = {s0, s1};
  std::vector<const HostList*> runs;
  for (u32 i = 0; i < n; ++i) runs.push_back(reinterpret_cast<const HostList*>(usize{i} + 1));
  std::string out =
      std::format("c{}: n{} late {} own {} q{} {} {}\n", c, n, late ? 1 : 0, own ? 1 : 0, queue, a0, a1);
  std::string r;
  try {
    ho::Submitted got = ho::submit(host, runs, late, own, queue, {a0, a1});
    r = got ? std::format("held {} {} ", host.submitted.value[0], host.submitted.value[1]) + say_sent(got->second)
            : std::string("none\n");
  } catch (const Failed&) {
    r = "failed\n";
  }
  out += std::exchange(g_said, {});
  out += r;
  auto& us = ho::report_counters().submission_us;
  auto& late_fills = ho::batch_counters().fill_late;
  const u64 fin = ho::retirement().finished.exchange(0);
  const u64 us0 = us[0].exchange(0);
  const u64 us1 = us[1].exchange(0);
  const u64 cb = ho::report_counters().copy_back[0].exchange(0);
  const u64 co = ho::batch_counters().card_order[7].exchange(0);
  const u64 f1 = late_fills[1].exchange(0);
  const u64 f2 = late_fills[2].exchange(0);
  out += std::format("= {} {} fin {} us {} {} back {} co {} fl {} {} plan {}\n", host.submitted.value[0],
                     host.submitted.value[1], fin, us0, us1, cb, co, f1, f2, planned.size());
  return out;
}

int cases(u64 n) {
  const ho::SubmitCalls saved = ho::submit_calls();
  const ho::PlanCalls saved_plan = ho::plan_calls();
  ho::set_submit_calls(stand_calls());
  ho::PlanCalls p;
  p.release = [](void*) {};
  ho::set_plan_calls(p);
  Mix m{0x4057'018bull};
  std::string out;
  for (u64 c = 0; c < n; ++c) out += one_case(m, c);
  ho::late_plan().planned.clear();
  g_lists.clear();
  ho::set_submit_calls(saved);
  ho::set_plan_calls(saved_plan);
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_submit_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-submit") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}
