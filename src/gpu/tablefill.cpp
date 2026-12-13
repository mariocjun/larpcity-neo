// Port of larp-gpu tablefill.rs (rel-src 06c7b857): see gpu/tablefill.h.
#include "larp/gpu/tablefill.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/cardzones.h"

namespace larp::gpu::tablefill {

namespace {

u64 range_end(u64 start, u64 len) noexcept { return len > ~u64{0} - start ? ~u64{0} : start + len; }

constexpr std::string_view kModule = "larp_gpu::tablefill";
constexpr auto kRelaxed = std::memory_order_relaxed;

TablefillCalls g_calls;

void say(int level, const std::string& text) {
  if (g_calls.log) {
    g_calls.log(level, text);
  } else {
    log_text(level == 2 ? Level::Warn : level == 1 ? Level::Info : Level::Debug, kModule, text);
  }
}

bool times() { return g_calls.times ? g_calls.times() : cardzones::times(); }

// Title data, read in place.
u8 byte_at(u64 at) { return *reinterpret_cast<const u8*>(static_cast<usize>(at)); }
u16 u16_at(u64 at) {
  u16 v;
  std::memcpy(&v, reinterpret_cast<const void*>(static_cast<usize>(at)), sizeof v);
  return v;
}
u32 u32_at(u64 at) {
  u32 v;
  std::memcpy(&v, reinterpret_cast<const void*>(static_cast<usize>(at)), sizeof v);
  return v;
}
u64 u64_at(u64 at) {
  u64 v;
  std::memcpy(&v, reinterpret_cast<const void*>(static_cast<usize>(at)), sizeof v);
  return v;
}

// The thread's last fill no bind has taken: the table's address and its layout (0: none).
thread_local std::pair<u64, u64> t_note{0, 0};

std::atomic<bool> g_said_odd{false};
std::atomic<bool> g_said_past{false};

// The front end's place of the title's array of persistent table objects: the array's address, its count, the
// address of the byte that says they are made, and in an object the offsets of the layout pointer and of the
// table's address.
std::atomic<usize> g_objects[5] = {};

// One persistent table.
struct Table {
  u64 start = 0;
  u64 end = 0;
  u32 index = 0;
};

// The persistent tables, by address, and by its index in the title's array each one's layout (0: no table there)
// and count of writes; the first table's start and the last one's end.
struct Persistent {
  std::vector<Table> tables;
  std::vector<u64> layouts;
  std::unique_ptr<std::atomic<u64>[]> writes;
  usize count = 0;
  u64 low = 0;
  u64 high = 0;

  // The index of the table that begins at `table`.
  [[nodiscard]] std::optional<u32> at(u64 table) const {
    const auto i = std::partition_point(tables.begin(), tables.end(), [&](const Table& t) { return t.start < table; });
    if (i != tables.end() && i->start == table) return i->index;
    return std::nullopt;
  }
};

std::atomic<Persistent*> g_persistent{nullptr};

// The persistent tables, read from the title's array once the title has made its objects; none before (or
// without the front end's place of it).
const Persistent* persistent() {
  if (const Persistent* p = g_persistent.load(std::memory_order_acquire)) return p;
  const usize array = g_objects[0].load(kRelaxed);
  const usize count = g_objects[1].load(kRelaxed);
  const usize made = g_objects[2].load(kRelaxed);
  const usize layout_at = g_objects[3].load(kRelaxed);
  const usize table_at = g_objects[4].load(kRelaxed);
  if (array == 0 || count == 0 || made == 0 || *reinterpret_cast<const volatile u8*>(made) == 0) return nullptr;
  auto mine = std::make_unique<Persistent>();
  mine->tables.reserve(count);
  mine->layouts.assign(count, 0);
  for (usize i = 0; i < count; ++i) {
    const usize object = *reinterpret_cast<const volatile usize*>(array + 8 * i);
    if (object == 0) continue;
    const u64 layout = u64_at(object + layout_at) & ~u64{3};
    const u64 start = u64_at(object + table_at);
    if (layout == 0 || start == 0) continue;
    const u64 slots = u16_at(layout + 8);
    mine->layouts[i] = layout;
    mine->tables.push_back({start, range_end(start, 32 * slots), static_cast<u32>(i)});
  }
  std::stable_sort(mine->tables.begin(), mine->tables.end(),
                   [](const Table& a, const Table& b) { return a.start < b.start; });
  mine->low = mine->tables.empty() ? 0 : mine->tables.front().start;
  for (const Table& t : mine->tables) mine->high = std::max(mine->high, t.end);
  mine->count = count;
  mine->writes = std::make_unique<std::atomic<u64>[]>(count);
  for (usize i = 0; i < count; ++i) mine->writes[i].store(0, kRelaxed);
  Persistent* expected = nullptr;
  const Persistent* p = mine.get();
  if (g_persistent.compare_exchange_strong(expected, mine.get(), std::memory_order_acq_rel)) {
    mine.release();
  } else {
    p = expected;
  }
  say(0, std::format("descriptor tables: the persistent ones read from the title's table objects, {:#x} to {:#x} "
                     "tables={}",
                     p->low, p->high, p->tables.size()));
  return p;
}

// Totals since the start, and a thread's counts not yet in them with how many were added since they last went there.
std::atomic<u64> g_total[kCounts] = {};
struct Local {
  std::array<u64, kCounts> counts{};
  u32 adds = 0;
};
thread_local Local t_local;

// The counts since the last call with `seen`, per frame.
std::array<f64, kCounts> since(std::mutex& lock, std::array<u64, kCounts>& seen, f64 frames) {
  std::lock_guard guard(lock);
  std::array<f64, kCounts> out{};
  for (usize i = 0; i < kCounts; ++i) {
    const u64 now = g_total[i].load(kRelaxed);
    const u64 n = now - seen[i];
    seen[i] = now;
    out[i] = static_cast<f64>(n) / frames;
  }
  return out;
}

// The counts as a report's text.
std::string text(const std::array<f64, kCounts>& v) {
  const auto at = [&](N n) { return v[static_cast<usize>(n)]; };
  return std::format(
      "{:.0f} fills noted; lists built {:.0f} of transient tables, {:.0f} of persistent ones ({:.0f} "
      "entries, {:.0f} of them views named by their bytes' place in the heap view; {:.1f} views made of "
      "such bytes for a stage whose program takes the entry as a slot alone, {:.1f} of them for a program "
      "that takes every entry of the table so); binds of a standing list: {:.0f} with nothing owed by the "
      "entries their stage reads ({:.0f} of them with no entry of the list owed: none read), {:.0f} that "
      "made {:.0f} entries readable; {:.0f} standing lists taken again (a staged slot may have moved), "
      "{:.0f} with their entries' work owed again (bits emptied), {:.0f} with their buffer objects' "
      "entries' work owed again (a write lock on an object opened); {:.1f} lists copied forward into a "
      "bind's scratch chunk; {:.1f} draws or dispatches dropped for a table nothing described; {:.1f} fills"
      " whose layout has +10 or +12 set; {:.0f} transient lists built from the list of the fill before at "
      "their root slot, {:.0f} entries carried from it, {:.0f} of those lists in its place (no word "
      "changed); root arguments at a bind, sent and not sent as the host list had them: tables {:.0f} and "
      "{:.0f}, views {:.0f} and {:.0f}, blocks of constants {:.0f} and {:.0f}{}",
      at(N::Fills), at(N::BuiltTransient), at(N::BuiltPersistent), at(N::Entries), at(N::Bytes), at(N::ByteViews),
      at(N::ByteViewsEvery), at(N::Found), at(N::Skipped), at(N::Worked), at(N::WorkedEntries), at(N::Retaken),
      at(N::Emptied), at(N::Opened), at(N::Copied), at(N::Dropped), at(N::OddLayouts), at(N::Carries), at(N::Carried),
      at(N::CarriesInPlace), at(N::RootTables), at(N::RootTablesSame), at(N::RootViews), at(N::RootViewsSame),
      at(N::RootConstants), at(N::RootConstantsSame), std::string());
}

}  // namespace

const TablefillCalls& tablefill_calls() noexcept { return g_calls; }
void set_tablefill_calls(const TablefillCalls& calls) noexcept { g_calls = calls; }

void filled(u64 table, u64 layout) {
  add(N::Fills, 1);
  if (layout != 0) {
    const u8 a = byte_at(layout + 10);
    const u8 b = byte_at(layout + 12);
    if ((a | b) != 0) {
      add(N::OddLayouts, 1);
      if (!g_said_odd.exchange(true)) {
        say(2, std::format("descriptor tables: a transient table's layout has bytes +10 or +12 set, which its fill "
                           "does not read (said once; counted) layout={:#x}",
                           layout));
      }
    }
  }
  t_note = {table, layout};
}

std::optional<u64> noted(u64 table) {
  const auto [at, layout] = t_note;
  if (at == table && layout != 0) {
    t_note = {0, 0};
    return layout;
  }
  return std::nullopt;
}

Described unfilled(u64 table) {
  const Persistent* p = persistent();
  if (p == nullptr) return {};
  const std::optional<u32> i = p->at(table);
  if (!i) return {};
  return Described{Described::Kind::Persistent, *i};
}

std::optional<u32> entries(const Described& described, std::vector<u32>& out) {
  u64 layout = 0;
  bool is_persistent = false;
  switch (described.kind) {
    case Described::Kind::None:
      return std::nullopt;
    case Described::Kind::Transient:
      layout = described.value;
      break;
    case Described::Kind::Persistent: {
      const Persistent* p = persistent();
      if (p == nullptr || described.value >= p->layouts.size()) return std::nullopt;
      layout = p->layouts[static_cast<usize>(described.value)];
      is_persistent = true;
      break;
    }
  }
  if (layout == 0) return std::nullopt;
  const auto byte = [&](u64 at) -> u32 { return byte_at(layout + at); };
  const u32 count = u16_at(layout + 8);
  // The runs as the title's code that fills such a table reads them.
  std::array<std::pair<u32, u32>, 3> runs;
  if (is_persistent) {
    runs = {{{kSrv, byte(10) + byte(11)}, {kUav, byte(12) + byte(13)}, {kCbv, byte(15)}}};
  } else {
    runs = {{{kSrv, byte(11)}, {kUav, byte(13)}, {kCbv, byte(15)}}};
  }
  u64 at = layout + 24;
  out.reserve(out.size() + runs[0].second + runs[1].second + runs[2].second);
  for (const auto& [cls, n] : runs) {
    for (u32 j = 0; j < n; ++j) {
      const u32 word = u32_at(at);
      at += 4;
      const u32 k = word >> 16 & 0x3FF;
      if (k >= count) {
        if (!g_said_past.exchange(true)) {
          say(2, std::format("descriptor tables: a layout names an entry past the table's size; left out (said once) "
                             "layout={:#x} k={} count={}",
                             layout, k, count));
        }
        continue;
      }
      out.push_back(k | cls << kClassShift);
    }
  }
  return count;
}

void persistent_tables(usize array, usize count, usize made, usize layout_at, usize table_at) {
  const usize values[5] = {array, count, made, layout_at, table_at};
  for (usize i = 0; i < 5; ++i) g_objects[i].store(values[i], kRelaxed);
}

u64 writes(u32 i) {
  const Persistent* p = g_persistent.load(std::memory_order_acquire);
  if (p == nullptr || i >= p->count) return 0;
  return p->writes[i].load(kRelaxed);
}

void written(u64 dst, u64 len) {
  const Persistent* p = g_persistent.load(std::memory_order_acquire);
  if (p == nullptr) return;
  const u64 end = range_end(dst, len);
  if (end <= p->low || dst >= p->high) return;
  // Tables are disjoint: from the last that begins at or before `dst`.
  const auto upto =
      std::partition_point(p->tables.begin(), p->tables.end(), [&](const Table& t) { return t.start <= dst; });
  usize from = static_cast<usize>(upto - p->tables.begin());
  from = from > 0 ? from - 1 : 0;
  for (usize i = from; i < p->tables.size() && p->tables[i].start < end; ++i) {
    if (p->tables[i].end > dst) p->writes[p->tables[i].index].fetch_add(1, kRelaxed);
  }
}

void add(N n, u64 by) {
  if (n == N::Dropped || n == N::OddLayouts) {
    g_total[static_cast<usize>(n)].fetch_add(by, kRelaxed);
    return;
  }
  if (!times()) return;
  Local& l = t_local;
  l.counts[static_cast<usize>(n)] += by;
  l.adds += 1;
  if (l.adds == kTogether) {
    l.adds = 0;
    for (usize i = 0; i < kCounts; ++i) {
      const u64 v = std::exchange(l.counts[i], 0);
      if (v != 0) g_total[i].fetch_add(v, kRelaxed);
    }
  }
}

void report(f64 frames) {
  static std::mutex lock;
  static std::array<u64, kCounts> seen{};
  const std::string t = text(since(lock, seen, frames));
  say(1, std::format("descriptor tables from the title's fills (LARP_CARD_TIMES), per frame over {:.0f} frames: {}",
                     frames, t));
}

namespace detail {

void forget_persistent() { delete g_persistent.exchange(nullptr); }

std::array<u64, kCounts> totals() {
  std::array<u64, kCounts> out{};
  for (usize i = 0; i < kCounts; ++i) out[i] = g_total[i].load(kRelaxed);
  return out;
}

std::optional<Seen> seen() {
  const Persistent* p = g_persistent.load(std::memory_order_acquire);
  if (p == nullptr) return std::nullopt;
  Seen s;
  for (const Table& t : p->tables) s.tables.push_back({t.start, t.end, t.index});
  s.layouts = p->layouts;
  for (usize i = 0; i < p->count; ++i) s.writes.push_back(p->writes[i].load(kRelaxed));
  s.low = p->low;
  s.high = p->high;
  return s;
}

std::pair<u64, u64> note() { return t_note; }

}  // namespace detail

}  // namespace larp::gpu::tablefill
