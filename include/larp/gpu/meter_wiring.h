// The frame meter's wiring (SWITCH-ON gaps G10 and G16; gpu-host-g10): what host_meter.h's MeterCalls read, take and
// call, from the C++ modules that hold them, and shadow_lookup's `say` to the log. Also host.rs's copy_line (host.rs
// 1047-1080 at 06c7b857; the release patches leave it as it was), the meter's one side line that had no C++.
//
// fill_meter_calls() sets MeterCalls load, take, side, tracy_on, plot, overlay_second and video_memory_groups (the
// meter's other entries stay the real ones). Every Gauge is its C++ counter: load reads it, take swaps it to 0;
// CardStats0..9 are shadow::card_stats()'s array, taken whole at CardStats0 (the meter takes them in order on one
// thread) as the Rust takes it. RecordPriorityLine advances the opt-in recording trial. The two pipeline
// sides pass gameplay frames and menu windows to the pipeline maker. tracy_on is the build's LARP_TRACY and plot LARP_PLOT.
//
// fill_lookup_say() sets shadow::LookupHooks::say: the memory lines at info, the taken-buffer warning at warn, as the
// Rust says them (shadow.rs: tracing::info!/warn!).
//
// Nothing calls either until host-21's install.
#pragma once

#include <array>
#include <string>

#include "larp/core/base.h"

namespace larp::gpu::host {

struct CopyLineCalls {
  // cardzones::times(): with LARP_CARD_TIMES the line is info, else debug.
  bool (*times)() = nullptr;
  void (*say)(bool info, const std::string& text) = nullptr;
};
void set_copy_line_calls(const CopyLineCalls& calls) noexcept;
[[nodiscard]] const CopyLineCalls& copy_line_calls() noexcept;
[[nodiscard]] CopyLineCalls real_copy_line_calls() noexcept;

// What the copy queue carried per frame since the last line (list_pools()'s copy_counts and copy_waits, taken), said
// unless all are 0.
void copy_line(f64 frames);

void fill_meter_calls() noexcept;
void fill_lookup_say() noexcept;

}  // namespace larp::gpu::host
