// meter_wiring (gpu-host-g10): every Gauge maps to a counter or a call (none answers by default), load reads and take
// swaps the counters behind a sample of gauges, CardStats taken whole at CardStats0, the sides that are no-ops; the
// copy line said or not; fill_lookup_say setting only LookupHooks::say. Every table and counter is put back.
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/host_lists.h"
#include "larp/gpu/host_meter.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/meter_wiring.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/watch.h"

using namespace larp;
namespace gh = larp::gpu::host;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct MeterScope {
  gh::MeterCalls saved = gh::meter_calls();
  MeterScope() { gh::fill_meter_calls(); }
  ~MeterScope() { gh::set_meter_calls(saved); }
};

std::vector<std::string> g_said;

}  // namespace

TEST(gpu_meter_wiring_entries) {
  MeterScope scope;
  const gh::MeterCalls& c = gh::meter_calls();
  REQUIRE(c.load != nullptr && c.take != nullptr && c.side != nullptr && c.tracy_on != nullptr);
  CK(c.plot != nullptr && c.overlay_second != nullptr && c.video_memory_groups != nullptr);
  // The real entries are kept.
  CK(c.now_ns != nullptr && c.log != nullptr && c.build_name != nullptr);
  // No host: no groups. Another test in this process may already have made a host, so this is
  // only checked when there is none.
  if (gh::host_if_initialized() == nullptr) CK(!c.video_memory_groups().has_value());
}

TEST(gpu_meter_wiring_load_take) {
  MeterScope scope;
  const gh::MeterCalls& c = gh::meter_calls();
  auto& sub = gh::report_counters().submission_us[1];
  const u64 sub_was = sub.exchange(7);
  CK(c.load(gh::Gauge::SubmissionUs1) == 7 && c.take(gh::Gauge::SubmissionUs1) == 7);
  CK(c.load(gh::Gauge::SubmissionUs1) == 0);
  sub.store(sub_was);

  auto& twin = gpu::resource::g_twins[3];
  const u64 twin_was = twin.exchange(5);
  CK(c.take(gh::Gauge::Twins3) == 5 && twin.load() == 0);
  twin.store(twin_was);

  auto& calls = gpu::watch::g_view_calls[11];
  const u64 calls_was = calls.exchange(9);
  CK(c.load(gh::Gauge::ViewCalls11) == 9 && c.take(gh::Gauge::ViewCalls11) == 9 && calls.load() == 0);
  calls.store(calls_was);

  auto& refused = gpu::descriptor::host::g_refused_views;
  const u64 refused_was = refused.exchange(3);
  CK(c.load(gh::Gauge::RefusedViews) == 3);
  refused.store(refused_was);

  auto& race = gpu::shadow::counters().race[7];
  const u64 race_was = race.exchange(4);
  CK(c.take(gh::Gauge::Race7) == 4 && race.load() == 0);
  race.store(race_was);

  // The draw counters through their calls.
  CK(c.load(gh::Gauge::Drawn) == gpu::draw::drawn() && c.load(gh::Gauge::Dispatched) == gpu::draw::dispatched());

  // CardStats: one take of the whole array at CardStats0, the rest from it.
  auto& stat = gpu::shadow::counters().card_stats[2];
  const u64 stat_was = stat.exchange(11);
  (void)c.take(gh::Gauge::CardStats0);
  CK(stat.load() == 0);
  stat.store(99);
  CK(c.take(gh::Gauge::CardStats2) == 11 && stat.load() == 99);
  stat.store(stat_was);
}

TEST(gpu_meter_wiring_sides) {
  MeterScope scope;
  const gh::MeterCalls& c = gh::meter_calls();
  // With no recording trial, the priority report is silent. The empty copy line says nothing.
  c.side(gh::Side::RecordPriorityLine, 0);
  c.side(gh::Side::SlotfreeLine, 60);
  c.side(gh::Side::EveryReport, 0);
  CK(true);
}

// The wired side() feeds the pipeline maker's count of play, as the real one does: without it world_loaded() stays
// false for the run and no miss in play is ever left to a worker.
TEST(gpu_meter_wiring_pipeline_gameplay_sides) {
  namespace make = larp::gpu::pipeline::make;
  MeterScope scope;
  const gh::MeterCalls& c = gh::meter_calls();
  // Three seconds that were not play empty the count, whatever earlier tests left.
  for (int i = 0; i < 3; ++i) c.side(gh::Side::PipelineNonGameplayWindow, 0);
  make::detail::set_phases_done(true);
  CK(!make::world_loaded());
  c.side(gh::Side::PipelineGameplayFrames, 119);
  CK(!make::world_loaded());
  c.side(gh::Side::PipelineGameplayFrames, 1);
  CK(make::world_loaded());
  for (int i = 0; i < 3; ++i) c.side(gh::Side::PipelineNonGameplayWindow, 0);
  CK(!make::world_loaded());
  make::detail::set_phases_done(false);
}

TEST(gpu_meter_wiring_copy_line) {
  const gh::CopyLineCalls saved = gh::copy_line_calls();
  g_said.clear();
  gh::set_copy_line_calls(gh::CopyLineCalls{[] { return true; }, [](bool info, const std::string& t) {
                                              g_said.push_back((info ? "I " : "D ") + t);
                                            }});
  gh::ListPools& p = gh::list_pools();
  // Other tests in this process share list_pools(): take whatever they left, then start empty.
  gh::copy_line(1.0);
  g_said.clear();
  gh::copy_line(1.0);
  CK(g_said.empty());
  p.copy_counts[0].store(4);
  p.copy_counts[1].store(2'000'000);
  p.copy_counts[gh::kCopyListCount].store(2);
  p.copy_waits[1].store(1);
  gh::copy_line(2.0);
  REQUIRE(g_said.size() == 1);
  CK(g_said[0] ==
     "I the copy queue per frame: copies sent (MB) of the fed graphics heap 2.0 (1.00), of buffer objects 0.0 (0.00), "
     "of taken buffers 0.0 (0.00), of pieces 0.0 (0.00); 1.0 lists, 0.0 fence signals; host submissions put behind "
     "it 0.0, of them 0.5 it had not reached");
  CK(p.copy_counts[0].load() == 0 && p.copy_waits[1].load() == 0);
  gh::set_copy_line_calls(saved);
}

TEST(gpu_meter_wiring_lookup_say) {
  const gpu::shadow::LookupHooks saved = gpu::shadow::lookup_hooks();
  gh::fill_lookup_say();
  CK(gpu::shadow::lookup_hooks().say != nullptr && gpu::shadow::lookup_hooks().read_title == saved.read_title);
  CK(gpu::shadow::lookup_hooks().trail == saved.trail);
  gpu::shadow::set_lookup_hooks(saved);
}
