// host.rs's threads of the line of flights (host_land.cpp, gpu-host-14b) on stand-in calls: the relay's step landing
// the line's landable front (the writes in hand, the line settling), waiting for the first flight's fence otherwise
// (a sleep where the fence's event cannot be set), and woken on an empty line by a flight; the lander's step resetting
// landed lists (now and once woken); the helper's step after a poke; relay_wait counting a settle and its wait, and
// the compute queue settled; late_threads starting nothing until fill_land_hooks, then the three threads once (and the
// copy feeder where its switch is on, said where it cannot start), and a lander that cannot start a failure;
// relay_worker without a host or an event; the copy feeder's step a wait then a round, and the feeder without a host.
// Every table and the line are put back.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include "larp/gpu/host_land.h"

#include <array>
#include <atomic>
#include <chrono>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_late.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/queues.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace gq = larp::gpu::queue;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
std::mutex g_said_mu;
std::array<u64, 2> g_completed{};
std::atomic<int> g_landed{0};
std::atomic<int> g_recycled{0};
std::atomic<int> g_released{0};
std::atomic<int> g_settled{0};
std::atomic<int> g_framed{0};
bool g_spawn_fails = false;
bool g_host = false;
bool g_feeder = false;
bool g_feeder_fails = false;

void note(std::string s) {
  std::lock_guard lock(g_said_mu);
  g_said.push_back(std::move(s));
}

ho::LandCalls stand() {
  ho::LandCalls k;
  k.frame_thread = [] { g_framed.fetch_add(1); };
  k.stall_doing = [](u32, u64) {};
  k.stall_done = [] {};
  k.recycle = [](gq::Taken) { g_recycled.fetch_add(1); };
  k.release_held = [] { g_released.fetch_add(1); };
  k.queues_settled = [] { g_settled.fetch_add(1); };
  k.spawn = [](const char* name, void (*)()) -> std::string {
    note(std::format("spawn {}", name));
    if (g_spawn_fails && std::string_view(name) == "larp-land") return "no room";
    if (g_feeder_fails && std::string_view(name) == "larp-copy-feed") return "no room";
    return {};
  };
  k.warn = [](std::string_view t) { note(std::format("W {}", t)); };
  k.debug = [](std::string_view t) { note(std::format("D {}", t)); };
  k.fail = [](std::string t) { note("F " + t); };
  k.host_there = [] { return g_host; };
  k.wide_behind = [] { note("wide_behind"); };
  k.create_event = []() -> void* { return nullptr; };
  k.completed = [](usize q) { return g_completed[q]; };
  k.wait_fence = [](usize q, u64 target, void* event) -> std::optional<u32> {
    note(std::format("wait {} {} {}", q, target, reinterpret_cast<usize>(event)));
    return std::nullopt;
  };
  k.sleep_ms = [](u64 ms) { note(std::format("sleep {}", ms)); };
  k.relay_land = [](std::vector<ho::Late> items, std::optional<ho::RelayFetchList>&, bool removed) {
    if (removed) {
      note(std::format("removed {}", items.size()));
      return;
    }
    note(std::format("land {}", items.size()));
    g_landed.fetch_add(1);
  };
  k.copy_feeder = [] { return g_feeder; };
  k.feed_wait = [] { note("feed_wait"); };
  k.feed_copies = [] { note("feed_copies"); };
  return k;
}

ho::Flight flight(usize queue, u64 fence) {
  ho::Flight f;
  f.queue = queue;
  f.fence = fence;
  return f;
}

void clear_line() {
  std::lock_guard lock(ho::line_mutex());
  ho::Line& line = ho::line_locked();
  line.line.clear();
  line.in_hand.clear();
  line.landed.clear();
  line.settling = false;
  line.poke = false;
}

}  // namespace

TEST(gpu_host_land_relay_step) {
  const ho::LandCalls saved = ho::land_calls();
  ho::set_land_calls(stand());
  clear_line();
  std::optional<ho::RelayFetchList> fetch;
  {
    std::lock_guard lock(ho::line_mutex());
    ho::Line& line = ho::line_locked();
    line.line.emplace_back(flight(0, 5));
    gq::Written w;
    line.line.emplace_back(ho::LateWrite{0x1000, w, 8, 5});
    line.line.emplace_back(flight(1, 9));
  }
  g_said.clear();
  // The graphics flight has run, the compute one not: the first two are landed.
  g_completed = {5, 3};
  ho::relay_step(reinterpret_cast<void*>(usize{77}), fetch);
  CK(g_said == std::vector<std::string>{"land 2"});
  {
    std::lock_guard lock(ho::line_mutex());
    ho::Line& line = ho::line_locked();
    CK(line.settling && line.line.size() == 1 && line.in_hand.size() == 1);
    CK(std::get<0>(line.in_hand[0]) == 0x1000);
    line.settling = false;
  }
  // The front not run: a wait for its fence, a sleep where the event cannot be set.
  g_said.clear();
  ho::relay_step(reinterpret_cast<void*>(usize{77}), fetch);
  CK(g_said == std::vector<std::string>{"wait 1 9 77", "sleep 1"});
  // An empty line: woken by a flight that has run.
  clear_line();
  g_said.clear();
  g_landed = 0;
  std::thread t([&] { ho::relay_step(nullptr, fetch); });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CK(g_landed.load() == 0);
  {
    std::lock_guard lock(ho::line_mutex());
    ho::line_locked().line.emplace_back(flight(0, 1));
  }
  ho::relay_moved().notify_all();
  t.join();
  CK(g_landed.load() == 1);
  clear_line();
  g_said.clear();
  ho::set_land_calls(saved);
}

TEST(gpu_host_land_relay_wait_is_only_a_wake) {
  const auto saved = ho::land_calls();
  auto k = stand();
  clear_line();
  {
    std::lock_guard lock(ho::line_mutex());
    ho::line_locked().line.emplace_back(flight(1, 9));
    ho::line_locked().line.emplace_back(flight(0, 5));
  }
  std::optional<ho::RelayFetchList> fetch;
  g_completed = {5, 8};
  g_said.clear();
  k.wait_fence = [](usize, u64, void*) -> std::optional<u32> { return 0; };
  ho::set_land_calls(k);
  ho::relay_step(nullptr, fetch);
  CK(g_said.empty());
  k.wait_fence = [](usize, u64, void*) -> std::optional<u32> { return ~u32{0}; };
  ho::set_land_calls(k);
  ho::relay_step(nullptr, fetch);
  CK(g_said == std::vector<std::string>{"F relay wait for queue 1 fence 9 failed with status 0xffffffff"});
  {
    std::lock_guard lock(ho::line_mutex());
    CK(!ho::line_locked().settling && ho::line_locked().line.size() == 2);
  }
  // The compute flight is still pending when the other fence reports removal.
  g_said.clear();
  g_completed = {~u64{0}, 8};
  ho::relay_step(nullptr, fetch);
  CK(g_said == std::vector<std::string>{"removed 2"});
  g_completed = {};
  clear_line();
  g_said.clear();
  ho::set_land_calls(saved);
}

TEST(gpu_host_land_lander_and_helper) {
  const ho::LandCalls saved = ho::land_calls();
  ho::set_land_calls(stand());
  clear_line();
  g_recycled = 0;
  {
    std::lock_guard lock(ho::line_mutex());
    ho::Line& line = ho::line_locked();
    line.landed.emplace_back(std::chrono::steady_clock::now(), gq::Taken{});
    line.landed.emplace_back(std::chrono::steady_clock::now(), gq::Taken{});
  }
  ho::lander_step();
  CK(g_recycled.load() == 2);
  {
    std::lock_guard lock(ho::line_mutex());
    CK(ho::line_locked().landed.empty());
  }
  std::thread t([] { ho::lander_step(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CK(g_recycled.load() == 2);
  {
    std::lock_guard lock(ho::line_mutex());
    ho::line_locked().landed.emplace_back(std::chrono::steady_clock::now(), gq::Taken{});
  }
  ho::line_landed().notify_all();
  t.join();
  CK(g_recycled.load() == 3);
  // The helper: after a poke.
  g_released = 0;
  std::thread h([] { ho::late_helper_step(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CK(g_released.load() == 0);
  {
    std::lock_guard lock(ho::line_mutex());
    ho::line_locked().poke = true;
  }
  ho::line_moved().notify_all();
  h.join();
  CK(g_released.load() == 1);
  {
    std::lock_guard lock(ho::line_mutex());
    CK(!ho::line_locked().poke);
  }
  clear_line();
  ho::set_land_calls(saved);
}

TEST(gpu_host_land_relay_wait) {
  const ho::LandCalls saved = ho::land_calls();
  ho::set_land_calls(stand());
  clear_line();
  auto& stats = ho::late_stats();
  const u64 settles = stats[1].load();
  const u64 why = stats[ho::WHY_RUN].load();
  // Done at once: not a settle.
  ho::relay_wait(ho::WHY_RUN, [](const ho::Line&) { return true; });
  CK(stats[1].load() == settles);
  {
    std::lock_guard lock(ho::line_mutex());
    ho::Line& line = ho::line_locked();
    line.settling = true;
    line.line.emplace_back(flight(gpu::queues::kCompute, 3));
  }
  g_settled = 0;
  std::atomic<bool> back{false};
  std::thread t([&] {
    ho::relay_wait(ho::WHY_RUN, [](const ho::Line& line) { return !line.settling; });
    back = true;
  });
  // Until the waiter is in: it counts the settle and settles the compute
  // queue (host_land.cpp:207-213) before it waits, and flipping `settling`
  // before it gets there lets it see `done` at entry and return uncounted,
  // which a fixed 20 ms sleep let happen under load.
  for (int k = 0; k < 10000 && g_settled.load() == 0; ++k)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  CK(!back.load());
  ho::set_line_landing(false);
  t.join();
  CK(back.load());
  CK(stats[1].load() == settles + 1 && stats[ho::WHY_RUN].load() == why + 1);
  CK(g_settled.load() == 1);
  clear_line();
  ho::set_land_calls(saved);
}

TEST(gpu_host_land_threads) {
  const ho::LandCalls saved = ho::land_calls();
  ho::set_land_calls(stand());
  ho::detail::reset_land_threads_for_tests(false);
  g_said.clear();
  ho::late_threads();
  CK(g_said.empty());
  ho::detail::reset_land_threads_for_tests(true);
  ho::late_threads();
  ho::late_threads();
  CK(g_said == std::vector<std::string>{"spawn larp-late-wait", "spawn larp-land",
                                        "D submissions: sent to the card without a wait for each, landed by a thread "
                                        "of their own",
                                        "spawn larp-relay"});
  ho::detail::reset_land_threads_for_tests(true);
  g_spawn_fails = true;
  g_said.clear();
  ho::late_threads();
  CK(g_said == std::vector<std::string>{"spawn larp-late-wait", "spawn larp-land",
                                        "F no thread to reset the lists of landed submissions: no room"});
  g_spawn_fails = false;
  // The copy feeder with its switch on: after the relay; one that cannot start is said, not a failure.
  g_feeder = true;
  for (const bool fails : {false, true}) {
    g_feeder_fails = fails;
    ho::detail::reset_land_threads_for_tests(true);
    g_said.clear();
    ho::late_threads();
    CK(g_said.size() == (fails ? 6 : 5) && g_said[3] == "spawn larp-relay" && g_said[4] == "spawn larp-copy-feed");
    if (fails) {
      CK(g_said[5] == "W submissions: no thread to send the fed heap's copies between submissions error=no room");
    }
  }
  g_feeder_fails = false;
  g_feeder = false;
  // The feeder's step: a wait, then a round. Without a host the feeder returns at once.
  g_said.clear();
  ho::copy_feeder_step();
  CK(g_said == std::vector<std::string>{"feed_wait", "feed_copies"});
  g_said.clear();
  g_framed = 0;
  g_host = false;
  ho::copy_feeder();
  CK(g_framed.load() == 1 && g_said.empty());
  // The relay without a host, then without an event.
  g_said.clear();
  g_framed = 0;
  g_host = false;
  ho::relay_worker();
  CK(g_framed.load() == 1 && g_said.empty());
  g_host = true;
  ho::relay_worker();
  CK(g_said == std::vector<std::string>{"wide_behind", "F no event for the thread that lands submissions sent ahead"});
  g_host = false;
  g_said.clear();
  ho::detail::reset_land_threads_for_tests(false);
  ho::set_land_calls(saved);
}

TEST(gpu_host_land_real_table) {
  const ho::LandCalls r = ho::real_land_calls();
  CK(r.frame_thread && r.stall_doing && r.stall_done && r.recycle && r.release_held && r.queues_settled && r.spawn &&
     r.warn && r.debug && r.fail && r.host_there && r.wide_behind && r.create_event && r.completed && r.wait_fence &&
     r.sleep_ms && r.relay_land && r.copy_feeder && r.feed_wait && r.feed_copies);
}
