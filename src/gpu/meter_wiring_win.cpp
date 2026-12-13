// The frame meter's wiring: every Gauge to its counter, every Side to its line, the profiler, the overlay's second and
// the card's memory groups; shadow_lookup's say to the log (gpu-host-g10, gaps G10 and G16). See meter_wiring.h.
#include "larp/gpu/meter_wiring.h"

// Before anything that brings in windows.h: its `small` and `near` macros break these headers.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#include <atomic>
#include <optional>
#include <string_view>

#include "larp/core/log.h"
#include "larp/core/prof.h"
#include "larp/gpu/allocators.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_adapter.h"
#include "larp/gpu/host_cardwork.h"
#include "larp/gpu/host_late.h"
#include "larp/gpu/host_meter.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/host_scratch.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/list.h"
#include "larp/gpu/made.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/overlay_perf.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/record_priority.h"
#include "larp/gpu/reflex.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/skinstat.h"
#include "larp/gpu/slotfree.h"
#include "larp/gpu/watch.h"

namespace larp::gpu::host {

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;

// Where `g` falls in a run of gauges starting at `first` of `n`: its index, else none.
std::optional<usize> in(Gauge g, Gauge first, usize n) {
  const usize at = static_cast<usize>(g);
  const usize from = static_cast<usize>(first);
  return at >= from && at < from + n ? std::optional<usize>(at - from) : std::nullopt;
}

// The counter of every gauge that is one atomic; null for those that are a call (Drawn, Dispatched, DroppedNow,
// TakeDropped, TakeIndirect, Making, CardStats*).
std::atomic<u64>* counter(Gauge g) {
  switch (g) {
    case Gauge::Started: return &retirement().started;
    case Gauge::ViewsAlive: return &watch::g_views_alive;
    case Gauge::PlacedTextureSlots: return &descriptor::host::g_placed_texture_slots;
    case Gauge::ObjectTextureSlots: return &descriptor::host::g_object_texture_slots;
    case Gauge::RefusedViews: return &descriptor::host::g_refused_views;
    case Gauge::HeapBufferPasses: return &draw::counters::heap_buffer_passes;
    case Gauge::HeapBufferMicros: return &draw::counters::heap_buffer_micros;
    default: break;
  }
  if (auto i = in(g, Gauge::SubmissionUs0, 2)) return &report_counters().submission_us[*i];
  if (auto i = in(g, Gauge::Preparing0, 2)) return &report_counters().preparing[*i];
  if (auto i = in(g, Gauge::CopyBack0, 2)) return &report_counters().copy_back[*i];
  if (auto i = in(g, Gauge::MeshGroups0, 2)) return &scratch_counters().mesh_groups[*i];
  if (auto i = in(g, Gauge::BudgetSpent0, 2)) return &scratch_counters().budget_spent[*i];
  if (auto i = in(g, Gauge::ClampNotes0, 2)) return &scratch_counters().clamp_notes[*i];
  if (auto i = in(g, Gauge::Mapped0, 4)) return &shadow::counters().mapped[*i];
  if (auto i = in(g, Gauge::MappedRead0, 5)) return &shadow::counters().mapped_read[*i];
  if (auto i = in(g, Gauge::Race0, 8)) return &shadow::counters().race[*i];
  if (auto i = in(g, Gauge::ScratchOnCard0, 2)) return &scratch_counters().scratch_on_card[*i];
  if (auto i = in(g, Gauge::CardPasses0, 3)) return &card_counters().card_passes[*i];
  if (auto i = in(g, Gauge::Remaps0, 3)) return &watch::g_remaps[*i];
  if (auto i = in(g, Gauge::ViewCalls0, 12)) return &watch::g_view_calls[*i];
  if (auto i = in(g, Gauge::HeapPassViews0, 2)) return &draw::counters::heap_pass_views[*i];
  if (auto i = in(g, Gauge::HeapPassWhy0, 5)) return &draw::counters::heap_pass_why[*i];
  if (auto i = in(g, Gauge::Twins0, 4)) return &resource::g_twins[*i];
  if (auto i = in(g, Gauge::Planes0, 2)) return &resource::g_planes[*i];
// windows.h (through the headers above) defines `small` as char.
#pragma push_macro("small")
#undef small
  if (auto i = in(g, Gauge::Small0, 3)) return &shadow::counters().small[*i];
#pragma pop_macro("small")
  if (auto i = in(g, Gauge::MergeSettles0, 4)) return &shadow::counters().merge_settles[*i];
  if (auto i = in(g, Gauge::FreedSlots0, 2)) return &descriptor::host::g_freed_slots[*i];
  if (auto i = in(g, Gauge::DepthUnordered0, 4)) return &resource::g_depth_unordered[*i];
  return nullptr;
}

// shadow::card_stats() swaps its counters as one: taken at CardStats0, the rest read from that take.
thread_local std::array<u64, 10> t_card_stats{};

u64 meter_load(Gauge g) {
  switch (g) {
    case Gauge::Drawn: return draw::drawn();
    case Gauge::Dispatched: return draw::dispatched();
    case Gauge::DroppedNow: return draw::dropped_now();
    case Gauge::Making: return static_cast<u64>(pipeline::making());
    default: break;
  }
  std::atomic<u64>* const c = counter(g);
  return c != nullptr ? c->load(kRelaxed) : 0;
}

u64 meter_take(Gauge g) {
  switch (g) {
    case Gauge::TakeDropped: return draw::take_dropped();
    case Gauge::TakeIndirect: return list::take_indirect();
    default: break;
  }
  if (auto i = in(g, Gauge::CardStats0, 10)) {
    if (*i == 0) t_card_stats = shadow::card_stats();
    return t_card_stats[*i];
  }
  std::atomic<u64>* const c = counter(g);
  return c != nullptr ? c->exchange(0, kRelaxed) : meter_load(g);
}

void meter_side(Side which, f64 frames) {
  switch (which) {
    case Side::OverlayFrame: overlay::perf::frame(); break;
    case Side::CardzonesFrame: cardzones::frame(); break;
    case Side::LateLine: late_line(frames); break;
    case Side::HostmemSecond: hostmem::second(); break;
    case Side::HeapfeedLine: heapfeed::line(frames); break;
    case Side::CopyLine: copy_line(frames); break;
    case Side::PresentsAheadLine: presents_ahead_line(); break;
    case Side::BackLine: shadow::back_line(frames); break;
    case Side::PagerLine: pager::line(frames); break;
    case Side::MipsLine: mips::line(frames); break;
    case Side::SlotfreeLine:
      slotfree::line(frames);
      if (log_cap() >= Level::Debug) skinstat::line(frames);
      break;
    case Side::MadeLog: made::log(frames); break;
    case Side::AllocatorsLog: allocators::log(frames); break;
    case Side::ReflexLine: reflex::line(); break;
    case Side::CardzonesReport: cardzones::report(); break;
    case Side::MemoryLine: shadow::memory_line(); break;
    case Side::EveryReport:
      if (void (*const report)() = every_report()) report();
      break;
    case Side::RecordPriorityLine: list::record_priority_line(); break;
    case Side::PipelineGameplayFrames: pipeline::note_gameplay_frames(static_cast<u64>(frames)); break;
    case Side::PipelineNonGameplayWindow: pipeline::note_non_gameplay_window(); break;
  }
}

void meter_plot([[maybe_unused]] std::string_view name, [[maybe_unused]] f64 value) {
  // The meter's names are string literals: null-terminated and lasting, as Tracy wants them.
  LARP_PLOT(name.data(), value);
}

std::optional<std::array<std::array<u64, 4>, 2>> meter_video_memory_groups() {
  Host* const h = host_if_initialized();
  if (h == nullptr) return std::nullopt;
  const auto groups = video_memory_groups(h->adapter);
  if (groups) hostmem::report_pressure(*groups);
  return groups;
}

}  // namespace

void fill_meter_calls() noexcept {
  MeterCalls c;
  c.load = meter_load;
  c.take = meter_take;
  c.side = meter_side;
#if defined(LARP_TRACY)
  c.tracy_on = [] { return true; };
#else
  c.tracy_on = [] { return false; };
#endif
  c.plot = meter_plot;
  c.overlay_second = [](std::optional<f64> busy, f64 copy_mb) { overlay::perf::second(busy, copy_mb); };
  c.video_memory_groups = meter_video_memory_groups;
  // set_meter_calls keeps the real entries this leaves unset (clock, log, caption, card clock line, build name).
  set_meter_calls(c);
}

void fill_lookup_say() noexcept {
  shadow::LookupHooks l = shadow::lookup_hooks();
  l.say = [](const std::string& text) {
    // shadow.rs: the taken-buffer line is a warning; memory_line's are info.
    const bool warn = text.starts_with("taken buffer:");
    log_text(warn ? Level::Warn : Level::Info, "larp_gpu::shadow", text);
  };
  shadow::set_lookup_hooks(l);
}

}  // namespace larp::gpu::host
