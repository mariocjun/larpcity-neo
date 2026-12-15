// LarpCity Neo's switches for what its patch queue adds to the GPU layer
// (port of larp-gpu neo.rs of the patched release, common/0001; the patches
// are patches/rust in the Neo repository, design/HYBRID.md there).
//
// As gpu/perf_flags: an environment variable read once and said once in the
// log. Unlike those, a Neo switch that changes what the layer does is off
// until it is set to `1` or `on`: each waits for its in-game gate.
//
// The environment and the log go through NeoCalls (null: std::getenv and
// log_text), which tests and the refdiff replace.
#pragma once

#include <atomic>
#include <optional>
#include <string>
#include <string_view>

#include "larp/core/base.h"
#include "larp/core/log.h"

namespace larp::gpu::neo {

// Whether a switch's value turns it on: `1` or `on` (any case), trimmed
// (cmd's `set NAME=1 ` keeps the space). Unset or anything else: off.
[[nodiscard]] bool asked_on(std::optional<std::string_view> value) noexcept;
// Whether a switch that is on by default stays on: unset, or anything but
// `0` or `off`.
[[nodiscard]] bool left_on(std::optional<std::string_view> value) noexcept;
// A number of MiB, trimmed (as Rust's u64 parse: an optional `+`, digits, no
// overflow), at most 2^20; none for unset or anything else.
[[nodiscard]] std::optional<u64> mib(std::optional<std::string_view> value) noexcept;

struct NeoCalls {
  // std::env::var: the variable's value; none where it is not set (null:
  // std::getenv).
  std::optional<std::string> (*var)(std::string_view name) = nullptr;
  // tracing's line (null: log_text).
  void (*say)(Level level, std::string_view module, std::string_view text) = nullptr;
};
void set_neo_calls(const NeoCalls& calls) noexcept;
[[nodiscard]] const NeoCalls& neo_calls() noexcept;

// The environment's `name`, and a line in the log, through NeoCalls.
[[nodiscard]] std::optional<std::string> var(std::string_view name);
void say(Level level, std::string_view module, std::string_view text);

// A switch read once: 0 not read yet, 1 off, 2 on (the Rust's OnceLock<bool>).
using Switch = std::atomic<u8>;
// An opt-in switch `name`, read once and said once.
[[nodiscard]] bool opt_in(Switch& cell, std::string_view name, std::string_view label);
// A switch `name` that is on unless set to `0` or `off`, read once and said
// once.
[[nodiscard]] bool opt_out(Switch& cell, std::string_view name, std::string_view label);

// Opt-in fast path for the view heap's per-frame buffer-view pass
// (LARP_NEO_FAST_HEAP_PASS, default off).
[[nodiscard]] bool fast_heap_pass_enabled();

namespace detail {
// Tests: clear the cached LARP_NEO_FAST_HEAP_PASS switch state.
void reset_fast_heap_pass() noexcept;
}  // namespace detail

}  // namespace larp::gpu::neo
