// tablefill.rs: a fill's note taken by the bind of its table only; a layout's entries (transient and persistent runs,
// an entry past the size left out); the persistent tables read once made, found by address, their writes counted;
// the counts kept per thread until 256 additions; install()'s wiring (Windows), the tables saved and restored.
#include <array>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/tablefill.h"
#if defined(_WIN32)
#include "larp/gpu/cardzones.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/draw_lists.h"
#endif

using namespace larp;
namespace tf = larp::gpu::tablefill;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

bool g_times_on = false;
int g_lines = 0;

struct Calls {
  tf::TablefillCalls before = tf::tablefill_calls();
  Calls() {
    tf::TablefillCalls c;
    c.times = [] { return g_times_on; };
    c.log = [](int, const std::string&) { g_lines += 1; };
    tf::set_tablefill_calls(c);
    tf::detail::forget_persistent();
  }
  ~Calls() {
    tf::detail::forget_persistent();
    tf::persistent_tables(0, 0, 0, 0, 0);
    tf::set_tablefill_calls(before);
  }
};

// A layout: its slot count at +8, the run bytes at +10..+15, words from +24 (entry k at bits 16..25).
struct alignas(8) Layout {
  std::array<u8, 24 + 4 * 16> bytes{};
  Layout(u16 count, std::array<u8, 6> runs, std::vector<u32> ks) {
    std::memcpy(&bytes[8], &count, 2);
    for (usize i = 0; i < 6; ++i) bytes[10 + i] = runs[i];
    for (usize i = 0; i < ks.size(); ++i) {
      const u32 word = ks[i] << 16 | 0x1234;
      std::memcpy(&bytes[24 + 4 * i], &word, 4);
    }
  }
  [[nodiscard]] u64 at() const { return reinterpret_cast<u64>(bytes.data()); }
};

}  // namespace

TEST(tablefill_a_fills_note_is_taken_by_its_tables_bind) {
  Calls calls;
  Layout l(4, {0, 1, 0, 0, 0, 0}, {2});
  tf::filled(0x1000, l.at());
  CK(!tf::noted(0x2000));
  CK(tf::noted(0x1000) == std::optional<u64>(l.at()));
  CK(!tf::noted(0x1000));
  tf::filled(0x3000, 0);
  CK(!tf::noted(0x3000));
}

TEST(tablefill_entries_of_a_layout) {
  Calls calls;
  // Transient: SRVs by +11, UAVs by +13, CBVs by +15; +10 and +12 are not read (and a fill with them is counted).
  Layout l(4, {1, 2, 1, 1, 0, 1}, {0, 3, 9, 1, 2, 0});
  std::vector<u32> out;
  CK(tf::entries({tf::Described::Kind::Transient, l.at()}, out) == std::optional<u32>(4));
  // 0, 3 SRV; the UAV 9 past the size, left out; 1 CBV.
  CK(out == std::vector<u32>{0, 3, 1 | tf::kCbv << tf::kClassShift});
  out.clear();
  CK(!tf::entries({}, out) && !tf::entries({tf::Described::Kind::Transient, 0}, out));
  const u64 odd = tf::detail::totals()[static_cast<usize>(tf::N::OddLayouts)];
  tf::filled(0x10, l.at());
  CK(tf::detail::totals()[static_cast<usize>(tf::N::OddLayouts)] == odd + 1);
}

TEST(tablefill_persistent_tables_read_once_made) {
  Calls calls;
  Layout a(2, {1, 1, 0, 0, 0, 0}, {0, 1});
  Layout b(3, {0, 0, 0, 1, 0, 0}, {2});
  struct Object {
    u64 layout;
    u64 table;
  };
  Object objects[2] = {{b.at() | 1, 0x9000}, {a.at(), 0x8000}};
  const usize array[3] = {reinterpret_cast<usize>(&objects[0]), 0, reinterpret_cast<usize>(&objects[1])};
  u8 made = 0;
  tf::persistent_tables(reinterpret_cast<usize>(array), 3, reinterpret_cast<usize>(&made), 0, 8);
  CK(tf::unfilled(0x8000) == tf::Described{});
  CK(!tf::detail::seen());
  made = 1;
  CK(tf::unfilled(0x8000) == (tf::Described{tf::Described::Kind::Persistent, 2}));
  CK(tf::unfilled(0x9000) == (tf::Described{tf::Described::Kind::Persistent, 0}));
  CK(tf::unfilled(0x8020) == tf::Described{});
  std::vector<u32> out;
  // Persistent runs: +10 + +11 SRVs.
  CK(tf::entries({tf::Described::Kind::Persistent, 2}, out) == std::optional<u32>(2));
  CK(out == std::vector<u32>{0, 1});
  CK(!tf::entries({tf::Described::Kind::Persistent, 1}, out));
  // Writes: table 2 is [0x8000, 0x8040), table 0 [0x9000, 0x9060).
  tf::written(0x8020, 0x20);
  tf::written(0x8040, 0xfc0);
  tf::written(0x8000, 0x1001);
  tf::written(0x9060, 32);
  CK(tf::writes(2) == 2 && tf::writes(0) == 1 && tf::writes(1) == 0 && tf::writes(7) == 0);
  CK(g_lines >= 1);
}

TEST(tablefill_written_saturates_ranges_at_address_limit) {
  Calls calls;
  Layout layout(1, {1, 0, 0, 0, 0, 0}, {0});
  struct Object {
    u64 layout;
    u64 table;
  } object{layout.at(), std::numeric_limits<u64>::max() - 15};
  const usize array[] = {reinterpret_cast<usize>(&object)};
  u8 made = 1;
  tf::persistent_tables(reinterpret_cast<usize>(array), 1, reinterpret_cast<usize>(&made),
                        offsetof(Object, layout), offsetof(Object, table));
  const u64 start = object.table;
  CK(tf::unfilled(start).kind == tf::Described::Kind::Persistent);
  CK(tf::writes(0) == 0);

  // This range crosses the top of the address space. Its end must saturate
  // so the table near UINT64_MAX is still counted.
  tf::written(start + 4, std::numeric_limits<u64>::max());
  CK(tf::writes(0) == 1);
}

TEST(tablefill_counts_go_to_the_total_256_at_a_time) {
  Calls calls;
  const auto at = [](tf::N n) { return tf::detail::totals()[static_cast<usize>(n)]; };
  const u64 dropped = at(tf::N::Dropped);
  tf::add(tf::N::Dropped, 2);
  CK(at(tf::N::Dropped) == dropped + 2);
  g_times_on = false;
  const u64 found = at(tf::N::Found);
  for (int i = 0; i < 300; ++i) tf::add(tf::N::Found, 1);
  CK(at(tf::N::Found) == found);
  g_times_on = true;
  // This thread may hold some from before: the first flush comes within 256 additions.
  for (int i = 0; i < 256; ++i) tf::add(tf::N::Found, 1);
  CK(at(tf::N::Found) > found);
  g_times_on = false;
  tf::report(1.0);
}

#if defined(_WIN32)
TEST(tablefill_install_fills_the_callers_tables) {
  namespace draw = larp::gpu::draw;
  namespace descriptor = larp::gpu::descriptor;
  namespace cardzones = larp::gpu::cardzones;
  const draw::DrawHooks d0 = draw::draw_hooks();
  const draw::ListsHooks l0 = draw::lists_hooks();
  const descriptor::DescriptorHooks h0 = descriptor::descriptor_hooks();
  const cardzones::CardzonesCalls c0 = cardzones::cardzones_calls();
  tf::install();
  CK(draw::draw_hooks().tablefill_add && draw::draw_hooks().tablefill_noted && draw::draw_hooks().tablefill_unfilled);
  CK(draw::lists_hooks().tablefill_writes && draw::lists_hooks().tablefill_entries);
  CK(descriptor::descriptor_hooks().tablefill_written != nullptr);
  CK(cardzones::cardzones_calls().tablefill_report != nullptr);
  CK(draw::draw_hooks().bind == d0.bind && draw::lists_hooks().list_entry == l0.list_entry);
  draw::set_draw_hooks(d0);
  draw::set_lists_hooks(l0);
  descriptor::set_descriptor_hooks(h0);
  cardzones::set_cardzones_calls(c0);
}
#endif
