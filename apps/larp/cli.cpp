#include "cli.h"

#include <array>
#include <charconv>

namespace larp::app {

namespace {

constexpr std::array<std::string_view, 3> kRustOnly = {"census", "lib-exports", "shader-info"};

std::unexpected<std::string> fail(std::string text) { return std::unexpected<std::string>(std::move(text)); }

// All supported commands share the same help text. Leave everything
// following the argument separator to the title or inspect's file parser.
bool asks_help(std::span<const std::string> args) noexcept {
  for (const std::string& arg : args) {
    if (arg == "--") return false;
    if (arg == "--help" || arg == "-h") return true;
  }
  return false;
}

std::expected<u64, std::string> megabytes(std::string_view flag, std::string_view value) {
  if (const std::optional<u64> mb = parse_budget_mb(value)) return *mb;
  return fail("error: invalid value '" + std::string(value) + "' for '" + std::string(flag) +
              " <MB>': budget must be a positive integer in MB (1..=" + std::to_string(kMaxBudgetMb) + ")");
}

// `larp nv-profile [--mb <MB>] [--remove] [--exe <EXE>]...`, `args` after the command's name.
std::expected<NvProfileArgs, std::string> nv_profile(std::span<const std::string> args) {
  NvProfileArgs out;
  for (usize i = 0; i < args.size(); ++i) {
    std::string_view arg = args[i];
    std::optional<std::string_view> inline_value;
    if (const usize eq = arg.find('='); arg.starts_with("--") && eq != std::string_view::npos) {
      inline_value = arg.substr(eq + 1);
      arg = arg.substr(0, eq);
    }
    if (arg == "--remove") {
      if (inline_value) return fail("error: unexpected value for '--remove'");
      if (out.remove) return fail("error: the argument '--remove' cannot be used multiple times");
      out.remove = true;
      continue;
    }
    if (arg != "--mb" && arg != "--exe") return fail("error: unexpected argument '" + args[i] + "' found");
    const std::string_view shown = arg == "--mb" ? "--mb <MB>" : "--exe <EXE>";
    // A value is not another option: `--exe --remove` names no executable.
    if (!inline_value && (i + 1 >= args.size() || args[i + 1].starts_with('-')))
      return fail("error: a value is required for '" + std::string(shown) + "' but none was supplied");
    const std::string_view value = inline_value ? *inline_value : std::string_view(args[++i]);
    if (arg == "--exe") {
      out.exes.emplace_back(value);
      continue;
    }
    if (out.mb) return fail("error: the argument '--mb <MB>' cannot be used multiple times");
    // As Rust's `u32::from_str`; which sizes there are is the command's to say.
    u32 mb = 0;
    const std::string_view digits = value.starts_with('+') ? value.substr(1) : value;
    const auto [end, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), mb);
    if (ec != std::errc{} || end != digits.data() + digits.size() || digits.empty())
      return fail("error: invalid value '" + std::string(value) + "' for '--mb <MB>': not a number of MiB");
    out.mb = mb;
  }
  // The Rust's `conflicts_with_all`.
  if (out.remove && out.mb) return fail("error: the argument '--remove' cannot be used with '--mb <MB>'");
  if (out.remove && !out.exes.empty()) return fail("error: the argument '--remove' cannot be used with '--exe <EXE>'");
  return out;
}

// `larp inspect <FILE> [--imports] [--exports]`, `args` after the command's name. The errors are clap's.
std::expected<InspectArgs, std::string> inspect(std::span<const std::string> args) {
  InspectArgs out;
  bool have_file = false, only_values = false;
  for (const std::string& written : args) {
    const std::string_view arg = written;
    if (!only_values && arg == "--") {
      only_values = true;
      continue;
    }
    if (!only_values && arg.starts_with("--")) {
      const usize eq = arg.find('=');
      const std::string_view flag = arg.substr(0, eq);
      if (flag != "--imports" && flag != "--exports") return fail("error: unexpected argument '" + written + "' found");
      if (eq != std::string_view::npos) {
        return fail("error: unexpected value '" + std::string(arg.substr(eq + 1)) + "' for '" + std::string(flag) +
                    "' found; no more were expected");
      }
      bool& on = flag == "--imports" ? out.imports : out.exports;
      if (on) return fail("error: the argument '" + std::string(flag) + "' cannot be used multiple times");
      on = true;
      continue;
    }
    // (`-` alone is a value, as clap takes it)
    if (!only_values && arg.size() > 1 && arg.starts_with('-'))
      return fail("error: unexpected argument '" + written + "' found");
    if (have_file) return fail("error: unexpected argument '" + written + "' found");
    out.file = written;
    have_file = true;
  }
  if (!have_file) return fail("error: the following required arguments were not provided:\n  <FILE>");
  return out;
}

std::optional<usize> parse_positive_jobs(std::string_view value) noexcept {
  if (value.starts_with('+')) value.remove_prefix(1);
  if (value.empty() || value.front() == '-') return std::nullopt;
  usize n = 0;
  const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
  if (ec != std::errc{} || end != value.data() + value.size() || n == 0) return std::nullopt;
  return n;
}

// `larp translate [PATHS]... [--validate] [--pipelines] [--list] [-j|--jobs <JOBS>]`.
std::expected<TranslateArgs, std::string> translate(std::span<const std::string> args) {
  TranslateArgs out;
  bool only_values = false;
  for (usize i = 0; i < args.size(); ++i) {
    const std::string& written = args[i];
    const std::string_view arg = written;
    if (!only_values && arg == "--") {
      only_values = true;
      continue;
    }
    if (!only_values && arg.starts_with("--")) {
      const usize eq = arg.find('=');
      const std::string_view flag = arg.substr(0, eq);
      if (flag == "--validate" || flag == "--pipelines" || flag == "--list") {
        if (eq != std::string_view::npos) {
          return fail("error: unexpected value '" + std::string(arg.substr(eq + 1)) + "' for '" + std::string(flag) +
                      "' found; no more were expected");
        }
        bool& on = flag == "--validate" ? out.validate : (flag == "--pipelines" ? out.pipelines : out.list);
        if (on) return fail("error: the argument '" + std::string(flag) + "' cannot be used multiple times");
        on = true;
        continue;
      }
      if (flag == "--jobs") {
        if (out.jobs) return fail("error: the argument '--jobs <JOBS>' cannot be used multiple times");
        std::string_view val;
        if (eq != std::string_view::npos) {
          val = arg.substr(eq + 1);
        } else {
          if (i + 1 >= args.size() || args[i + 1].starts_with("--"))
            return fail("error: a value is required for '--jobs <JOBS>' but none was supplied");
          val = args[++i];
        }
        const std::optional<usize> n = parse_positive_jobs(val);
        if (!n)
          return fail("error: invalid value '" + std::string(val) +
                      "' for '--jobs <JOBS>': number must be a positive integer");
        out.jobs = *n;
        continue;
      }
      return fail("error: unexpected argument '" + written + "' found");
    }
    if (!only_values && arg.size() > 1 && arg.starts_with('-')) {
      if (arg == "-j" || arg.starts_with("-j")) {
        if (out.jobs) return fail("error: the argument '--jobs <JOBS>' cannot be used multiple times");
        std::string_view val;
        if (arg == "-j") {
          if (i + 1 >= args.size() || args[i + 1].starts_with("--"))
            return fail("error: a value is required for '--jobs <JOBS>' but none was supplied");
          val = args[++i];
        } else if (arg.starts_with("-j=")) {
          val = arg.substr(3);
        } else {
          val = arg.substr(2);
        }
        const std::optional<usize> n = parse_positive_jobs(val);
        if (!n)
          return fail("error: invalid value '" + std::string(val) +
                      "' for '--jobs <JOBS>': number must be a positive integer");
        out.jobs = *n;
        continue;
      }
      return fail("error: unexpected argument '" + written + "' found");
    }
    out.paths.push_back(written);
  }
  return out;
}

}  // namespace

Level parse_log_level(std::string_view rest) noexcept {
  while (!rest.empty()) {
    const usize comma = rest.find(',');
    std::string_view part = rest.substr(0, comma);
    rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
    // cmd keeps the space before `&&` (`set LARP_LOG=debug && larp`): a
    // level with spaces around it is still that level (upstream #5312).
    while (!part.empty() && (part.front() == ' ' || part.front() == '\t')) part.remove_prefix(1);
    while (!part.empty() && (part.back() == ' ' || part.back() == '\t')) part.remove_suffix(1);
    if (part == "error") return Level::Error;
    if (part == "warn") return Level::Warn;
    if (part == "info") return Level::Info;
    if (part == "debug") return Level::Debug;
    if (part == "trace") return Level::Trace;
  }
  return Level::Info;
}

std::optional<u64> parse_budget_mb(std::string_view value) noexcept {
  // As Rust's `u64::from_str`: digits, with one `+` allowed before them.
  if (value.starts_with('+')) value.remove_prefix(1);
  u64 n = 0;
  const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
  if (ec != std::errc{} || end != value.data() + value.size() || value.empty() || value.front() == '-')
    return std::nullopt;
  if (n < 1 || n > kMaxBudgetMb) return std::nullopt;
  return n;
}

std::string_view usage() noexcept {
  return "Run an Xbox Series title natively on Windows\n"
         "\n"
         "Usage: larp [OPTIONS] <COMMAND>\n"
         "\n"
         "Commands:\n"
         "  run       Prepare, map and bind a title executable; with --execute, run it\n"
         "            larp run <EXE> [--unimplemented <trap|zero>] [--strict] [--execute]\n"
         "                     [--console <series-x|series-s>] [--stream-budget <MB>]\n"
         "                     [--card-budget <MB>] [-- <TITLE_ARGS>...]\n"
         "  config    Show the paths the environment gives (LARP_GAME_DIR, LARP_CACHE_DIR,\n"
         "            LARP_DATA_DIR) and check them\n"
         "  zip-logs  Bundle the latest logs and settings into a ZIP. Review it for personal\n"
         "            information before sharing\n"
         "  nv-profile  Inspect or set NVIDIA's shader heap (driver setting 0x001ABC0F) to 1024\n"
         "            or 2048 MiB to prevent 0x887A0005 Device Lost crashes\n"
         "            larp nv-profile [--mb <MB>] [--remove] [--exe <EXE>]...\n"
         "              --mb <MB>    Set the shader heap to 1024 or 2048 MiB (requires Administrator)\n"
         "              --remove     Remove the \"Larp (shader heap)\" profile (requires Administrator)\n"
         "              --exe <EXE>  Check a name or full path. --mb uses the file name only.\n"
         "  inspect   Summarise one PE image: headers, sections, imports, TLS, build id\n"
         "            larp inspect <FILE> [--imports] [--exports]\n"
         "              --imports  List every imported function\n"
         "              --exports  List every exported function\n"
         "  translate Run every shader found (containers, SGD5 files) through the translator\n"
         "            and report what it cannot handle yet\n"
         "            larp translate [PATHS]... [--validate] [--pipelines] [--list] [-j|--jobs <JOBS>]\n"
         "              --validate        Check emitted DXIL with dxil.dll's validator\n"
         "              --pipelines       Also create a host D3D12 pipeline for each emitted shader\n"
         "              --list            Print one line per program and outcome\n"
         "              -j, --jobs <JOBS> Worker threads (default: every logical core)\n"
         "\n"
         "Options:\n"
         "      --lang <TAG>  Display language (e.g. en, de, fr, es, pl, pt-BR, ru, tr, zh-CN, zh-TW, auto)\n"
         "  -h, --help     Print help\n"
         "  -V, --version  Print version\n";
}

std::expected<Cli, std::string> parse(std::span<const std::string> args) {
  Cli cli;
  // `--lang` is global: before the command or among its arguments.
  std::vector<std::string> kept;
  kept.reserve(args.size());
  for (usize i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--") {
      kept.insert(kept.end(), args.begin() + static_cast<std::ptrdiff_t>(i), args.end());
      break;
    }
    if (arg == "--lang") {
      if (i + 1 >= args.size()) return fail("error: a value is required for '--lang <TAG>' but none was supplied");
      cli.lang = args[++i];
    } else if (arg.starts_with("--lang=")) {
      cli.lang = std::string(arg.substr(7));
    } else {
      kept.push_back(args[i]);
    }
  }
  args = kept;
  if (args.empty()) return fail("error: no command given\n\n" + std::string(usage()));
  const std::string_view command = args[0];
  if (command == "--help" || command == "-h" || command == "help") return cli;
  if (command == "--version" || command == "-V") {
    cli.command = Command::Version;
    return cli;
  }
  const bool help = asks_help(args.subspan(1));
  if (command == "config" || command == "zip-logs") {
    if (help) return cli;
    if (args.size() > 1) return fail("error: unexpected argument '" + args[1] + "' found");
    cli.command = command == "config" ? Command::Config : Command::ZipLogs;
    return cli;
  }
  if (command == "nv-profile") {
    if (help) return cli;
    auto parsed = nv_profile(args.subspan(1));
    if (!parsed) return fail(std::move(parsed.error()));
    cli.command = Command::NvProfile;
    cli.nv_profile = std::move(*parsed);
    return cli;
  }
  if (command == "inspect") {
    if (help) return cli;
    auto parsed = inspect(args.subspan(1));
    if (!parsed) return fail(std::move(parsed.error()));
    cli.command = Command::Inspect;
    cli.inspect = std::move(*parsed);
    return cli;
  }
  if (command == "translate") {
    for (usize i = 1; i < args.size() && args[i] != "--"; ++i) {
      if (args[i] == "--help" || args[i] == "-h") return cli;
    }
    auto parsed = translate(args.subspan(1));
    if (!parsed) return fail(std::move(parsed.error()));
    cli.command = Command::Translate;
    cli.translate = std::move(*parsed);
    return cli;
  }
  for (const std::string_view rust : kRustOnly) {
    if (command == rust) {
      cli.command = Command::NotPorted;
      cli.name = std::string(command);
      return cli;
    }
  }
  if (command != "run") return fail("error: unrecognized subcommand '" + std::string(command) + "'");
  if (help) return cli;

  cli.command = Command::Run;
  RunArgs& run = cli.run;
  bool have_exe = false;
  for (usize i = 1; i < args.size(); ++i) {
    std::string_view arg = args[i];
    if (arg == "--") {
      run.title_args.assign(args.begin() + static_cast<std::ptrdiff_t>(i) + 1, args.end());
      break;
    }
    if (arg.starts_with("--")) {
      // `--flag value` or `--flag=value`.
      std::optional<std::string_view> inline_value;
      if (const usize eq = arg.find('='); eq != std::string_view::npos) {
        inline_value = arg.substr(eq + 1);
        arg = arg.substr(0, eq);
      }
      const auto value = [&]() -> std::expected<std::string_view, std::string> {
        if (inline_value) return *inline_value;
        if (i + 1 >= args.size())
          return fail("error: a value is required for '" + std::string(arg) + "' but none was supplied");
        return std::string_view(args[++i]);
      };
      const auto no_value = [&]() -> std::expected<void, std::string> {
        if (inline_value) return fail("error: unexpected value for '" + std::string(arg) + "'");
        return {};
      };
      if (arg == "--strict") {
        if (auto ok = no_value(); !ok) return fail(ok.error());
        run.strict = true;
      } else if (arg == "--execute") {
        if (auto ok = no_value(); !ok) return fail(ok.error());
        run.execute = true;
      } else if (arg == "--unimplemented") {
        const auto v = value();
        if (!v) return fail(v.error());
        if (*v == "trap") {
          run.unimplemented = Unimplemented::Trap;
        } else if (*v == "zero") {
          run.unimplemented = Unimplemented::Zero;
        } else {
          return fail("error: invalid value '" + std::string(*v) +
                      "' for '--unimplemented <UNIMPLEMENTED>'\n  [possible values: trap, zero]");
        }
      } else if (arg == "--console") {
        const auto v = value();
        if (!v) return fail(v.error());
        if (*v == "series-x") {
          run.console = ConsoleArg::SeriesX;
        } else if (*v == "series-s") {
          run.console = ConsoleArg::SeriesS;
        } else {
          return fail("error: invalid value '" + std::string(*v) +
                      "' for '--console <CONSOLE>'\n  [possible values: series-x, series-s]");
        }
      } else if (arg == "--stream-budget" || arg == "--card-budget") {
        const auto v = value();
        if (!v) return fail(v.error());
        const auto mb = megabytes(arg, *v);
        if (!mb) return fail(mb.error());
        (arg == "--stream-budget" ? run.stream_budget : run.card_budget) = *mb;
      } else {
        return fail("error: unexpected argument '" + std::string(arg) + "' found");
      }
      continue;
    }
    // A single dash is a positional value. No short options remain here.
    if (have_exe || (arg.size() > 1 && arg.starts_with('-')))
      return fail("error: unexpected argument '" + std::string(arg) + "' found");
    run.exe = std::string(arg);
    have_exe = true;
  }
  if (!have_exe) return fail("error: the following required arguments were not provided:\n  <EXE>");
  return cli;
}

}  // namespace larp::app
