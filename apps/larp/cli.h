// `larp`'s command line (port of apps/larp main.rs's clap definitions, for
// the commands the C++ build has: `run`, `config`, `zip-logs`, `nv-profile`,
// `inspect` and `translate`). Same spelling of commands, flags and values as
// the Rust.
#pragma once

#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/log.h"

namespace larp::app {

// First bare level of the LARP_LOG filter, or Info if none matches.
[[nodiscard]] Level parse_log_level(std::string_view rest) noexcept;

// What unimplemented imports do when called.
enum class Unimplemented : u8 { Trap, Zero };
// The console model the title sees (device type, memory).
enum class ConsoleArg : u8 { SeriesX, SeriesS };

struct RunArgs {
  std::string exe;  // UTF-8
  Unimplemented unimplemented = Unimplemented::Trap;
  // Disable host pass-through (everything must be implemented by us).
  bool strict = false;
  // Actually start the title. Without it, stop after binding.
  bool execute = false;
  // Without it, the one chosen in the settings menu, else Series X.
  std::optional<ConsoleArg> console;
  // The title's budget for streamed memory in MB, lower only.
  std::optional<u64> stream_budget;
  // The budget of the card's memory the layer goes by, in MB.
  std::optional<u64> card_budget;
  // Arguments for the title, after `--`.
  std::vector<std::string> title_args;

  friend bool operator==(const RunArgs&, const RunArgs&) = default;
};

enum class Command : u8 {
  Run,
  Config,
  ZipLogs,
  NvProfile,
  Inspect,
  Translate,
  Help,       // `--help`, `-h`, `help`
  Version,    // `--version`, `-V`
  NotPorted,  // a command of the Rust the C++ build does not have yet
};

// `larp nv-profile`: without an option, the shader heap's size as the driver
// has it for each executable.
struct NvProfileArgs {
  // `--mb <MB>`: set the shader heap to 1024 or 2048 MiB.
  std::optional<u32> mb;
  // `--remove`: remove our profile. Not with `--mb` or `--exe`.
  bool remove = false;
  // `--exe <EXE>`, any number of times: executable names besides larp's own.
  std::vector<std::string> exes;

  friend bool operator==(const NvProfileArgs&, const NvProfileArgs&) = default;
};

// `larp inspect <FILE> [--imports] [--exports]`.
struct InspectArgs {
  std::string file;  // UTF-8
  // List every imported function.
  bool imports = false;
  // List every exported function.
  bool exports = false;

  friend bool operator==(const InspectArgs&, const InspectArgs&) = default;
};

// `larp translate [PATHS]... [--validate] [--pipelines] [--list] [-j|--jobs <JOBS>]`.
struct TranslateArgs {
  std::vector<std::string> paths;  // UTF-8; empty defaults to LARP_GAME_DIR
  // Check emitted DXIL with dxil.dll's validator (LARP_DXIL, else Windows SDK).
  bool validate = false;
  // Also create a host D3D12 pipeline for each emitted shader.
  bool pipelines = false;
  // Print one line per program and outcome.
  bool list = false;
  // Worker threads (default: every logical core).
  std::optional<usize> jobs;

  friend bool operator==(const TranslateArgs&, const TranslateArgs&) = default;
};

// The largest budget `--stream-budget` and `--card-budget` take, in MB.
inline constexpr u64 kMaxBudgetMb = 1'048'576;

// A budget in MB as the command line and the menu's file write it: a whole
// number in 1..=kMaxBudgetMb.
[[nodiscard]] std::optional<u64> parse_budget_mb(std::string_view value) noexcept;

struct Cli {
  Command command = Command::Help;
  // `--lang <TAG>` (global): the display language asked for. The C++ build
  // has the English texts only; the tag is taken and said by `config`.
  std::optional<std::string> lang;
  RunArgs run;
  NvProfileArgs nv_profile;
  InspectArgs inspect;
  TranslateArgs translate;
  // For NotPorted: the command as written.
  std::string name;
};

// `args` without the program name. The error is the text to print.
[[nodiscard]] std::expected<Cli, std::string> parse(std::span<const std::string> args);

[[nodiscard]] std::string_view usage() noexcept;

}  // namespace larp::app
