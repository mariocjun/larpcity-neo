// `larp translate [PATHS]... [--validate] [--pipelines] [--list] [-j|--jobs <JOBS>]`
// (port of apps/larp translate.rs and shader.rs `sources`): offline batch shader
// translation across raw DXBC containers, SGD5 archives, and `created-shaders.bin`
// (`VICPSHD1`) catalogs or cache directories, enforcing `ensure_outside_repo` on
// every input and dump path.
#pragma once

#include <array>
#include <expected>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli.h"
#include "larp/core/base.h"

namespace larp::app::translate_cmd {

struct Tally {
  usize containers = 0;
  usize duplicates = 0;
  usize programs = 0;
  usize translated = 0;
  usize instructions = 0;
  usize structured = 0;
  usize vector = 0;
  usize guarded = 0;
  usize opaque = 0;
  usize lane_branches = 0;
  usize uniform_branches = 0;
  usize tracked = 0;
  usize loaded = 0;
  usize built = 0;
  usize constant = 0;
  usize dynamic = 0;
  usize scalar = 0;
  usize used = 0;
  std::map<std::string, usize> untraced_used;
  usize unlisted = 0;
  usize io_programs = 0;
  usize io_raised = 0;
  usize interpolated = 0;
  usize vertex_values = 0;
  std::map<std::string, usize> exports;
  usize compressed = 0;
  usize emit_programs = 0;
  usize emitted = 0;
  usize validated = 0;
  usize pipelines = 0;
  usize cs_programs = 0;
  usize cs_emitted = 0;
  usize cs_validated = 0;
  usize cs_pipelines = 0;
  usize ms_programs = 0;
  usize ms_emitted = 0;
  usize ms_validated = 0;
  usize ms_pipelines = 0;
  usize replaced = 0;
  u64 dxil_bytes = 0;
  usize live_quads = 0;
  std::array<usize, 2> live_quad_kills{};
  usize live_quads_before = 0;
  usize lds_split = 0;
  std::array<usize, 2> lds_meetings{};
  std::map<std::string, std::pair<usize, std::string>> failed;
  bool list = false;
  std::vector<std::string> lines;
  std::optional<std::string> validator_shown;

  void fail(std::string reason, std::string example);
  void merge(Tally&& other);
};

// Runs the batch translation and returns the aggregated Tally (or the error text
// on policy refusal, missing input path, missing dxil.dll with --validate, etc.).
[[nodiscard]] std::expected<Tally, std::string> execute(const TranslateArgs& args);

// Formats the report text as printed to stdout.
[[nodiscard]] std::string format_report(const Tally& tally, std::array<u64, 3> replace_counts = {});

// The command's entry point: prints the report to stdout or `Error: ...` to stderr.
int run(const TranslateArgs& args);

namespace detail {
[[nodiscard]] std::optional<u32> u32_from_env_text(std::optional<std::string_view> value) noexcept;
}  // namespace detail

}  // namespace larp::app::translate_cmd
