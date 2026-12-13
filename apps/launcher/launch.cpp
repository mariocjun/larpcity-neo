#include "launch.h"

#include <algorithm>
#include <cwctype>
#include <format>
#include <thread>

namespace larp::launcher {

std::string_view name(Console v) noexcept { return v == Console::SeriesS ? "series-s" : "series-x"; }

std::string_view name(Input v) noexcept {
  switch (v) {
    case Input::Auto: return "auto";
    case Input::Gamepad: return "gamepad";
    case Input::KeyboardMouse: return "kbm";
  }
  return "auto";
}

std::optional<Console> console_of(std::string_view text) noexcept {
  if (same_text(text, "series-x") || same_text(text, "x")) return Console::SeriesX;
  if (same_text(text, "series-s") || same_text(text, "s")) return Console::SeriesS;
  return std::nullopt;
}

std::optional<Input> input_of(std::string_view text) noexcept {
  if (same_text(text, "auto")) return Input::Auto;
  if (same_text(text, "gamepad") || same_text(text, "pad")) return Input::Gamepad;
  if (same_text(text, "kbm") || same_text(text, "mnk")) return Input::KeyboardMouse;
  return std::nullopt;
}

Flavor flavor_of(std::string_view build_txt, const Ini& options) {
  if (!build_txt.empty()) {
    const std::vector<std::string_view> lines = lines_of(without_bom(build_txt));
    if (!lines.empty() && lines.front().find("Windows AMD") != std::string_view::npos)
      return build_txt.find("Graphics: C++ GPU layer") != std::string_view::npos ? Flavor::NativeAmd : Flavor::Amd;
    return Flavor::Nvidia;
  }
  return options.get("fsr_fg_version") ? Flavor::Amd : Flavor::Nvidia;
}

std::vector<OptionKey> option_keys(Flavor flavor) {
  const bool amd = flavor == Flavor::Amd;
  std::vector<OptionKey> keys;
  keys.push_back({"graphics_mode", "default", {"default", "low", "lowest"}, "graphics_mode is default, low or lowest"});
  keys.push_back({"preload_threads", flavor == Flavor::Nvidia ? "high" : "auto", {"high", "auto"}, "preload_threads is high or auto"});
  if (amd)
    keys.push_back({"frame_rate", "60", {"30", "40", "60", "120", "240"}, "frame_rate is 30, 40, 60, 120 or 240"});
  else
    keys.push_back({"frame_rate", "60", {"30", "40", "60"}, "frame_rate is 30, 40 or 60"});
  // A graphics pipeline not made at its first draw in play: made by a worker while its draw is left out for a
  // frame or two (LARP_ASYNC_PIPELINES=1, upstream larp #2673, patches/rust/upstream-open/0208), or waited for
  // with the frame held. Both native builds support this. The legacy AMD backend does not.
  if (!amd) keys.push_back({"pipeline_misses", "wait", {"worker", "wait"}, "pipeline_misses is worker or wait"});
  keys.push_back({"stream_budget", "default", {}, "stream_budget is default or a number of MB (as 2000)"});
  if (amd) {
    keys.push_back({"fsr_fg_version", "default", {}, "fsr_fg_version is default or a version (as 3.1)"});
    for (const std::string_view key : {"heap_first_lane", "coherent_views", "no_live_quads"})
      keys.push_back({key, "default", {"default", "on", "off"}, {}});
    keys.push_back({"cores", "default", {"default", "fast", "ccd", "title", "free"},
                    "cores is default, fast, ccd, title or free"});
  }
  return keys;
}

namespace {

bool digits(std::string_view text) noexcept {
  if (text.empty()) return false;
  for (const char c : text)
    if (c < '0' || c > '9') return false;
  return true;
}

// ^(default|[1-9][0-9]{0,6})$
bool stream_budget_valid(std::string_view v) noexcept {
  if (v == "default") return true;
  return digits(v) && v.front() != '0' && v.size() <= 7;
}

// ^(default|[0-9]+(\.[0-9]+){0,2})$
bool version_valid(std::string_view v) noexcept {
  if (v == "default") return true;
  int parts = 0;
  while (true) {
    const usize dot = v.find('.');
    if (!digits(v.substr(0, dot))) return false;
    ++parts;
    if (dot == std::string_view::npos) break;
    v.remove_prefix(dot + 1);
  }
  return parts <= 3;
}

std::string rule_of(const OptionKey& key) {
  if (!key.rule.empty()) return std::string(key.rule);
  return std::format("{} is default, on or off", key.key);
}

}  // namespace

bool option_valid(Flavor flavor, std::string_view key, std::string_view value) {
  if (key == "stream_budget") return stream_budget_valid(value);
  if (key == "fsr_fg_version") return flavor == Flavor::Amd && version_valid(value);
  for (const OptionKey& k : option_keys(flavor))
    if (k.key == key) return std::find(k.values.begin(), k.values.end(), value) != k.values.end();
  return false;
}

Result<Options> read_options(const Ini& ini, Flavor flavor, std::vector<std::string>* warnings) {
  const std::vector<OptionKey> keys = option_keys(flavor);
  Options opt;
  for (const OptionKey& k : keys) opt.emplace(std::string(k.key), std::string(k.shipped));
  const std::string text = ini.text();
  for (const std::string_view raw : lines_of(without_bom(text))) {
    const std::string_view t = trim(raw.substr(0, std::min(raw.find_first_of(";#"), raw.size())));
    if (t.empty()) continue;
    const usize eq = t.find('=');
    const std::string k = lower(trim(t.substr(0, eq)));
    const auto at = opt.find(k);
    // A line the script does not know is said and left out (a file of another test's package, a typo).
    if (eq == std::string_view::npos || at == opt.end()) {
      if (warnings != nullptr)
        warnings->push_back(std::format("options.ini: not an option of this package, left out: {}", raw));
      continue;
    }
    at->second = lower(trim(t.substr(eq + 1)));
  }
  // The script's checks, in its order.
  static constexpr std::string_view kOrder[] = {"frame_rate",     "stream_budget",   "fsr_fg_version",
                                                "heap_first_lane", "coherent_views",  "no_live_quads",
                                                "cores",          "preload_threads", "graphics_mode",
                                                "pipeline_misses"};
  for (const std::string_view key : kOrder) {
    const auto at = opt.find(key);
    if (at == opt.end()) continue;
    if (option_valid(flavor, key, at->second)) continue;
    for (const OptionKey& k : keys)
      if (k.key == key) return fail(std::format("options.ini: {}, not {}", rule_of(k), at->second));
  }
  return opt;
}

namespace {

// The first word after `Build: ` in BUILD.txt (neo-t3, neo-t3-amd), or nothing.
std::string_view build_token(std::string_view build_txt) {
  for (const std::string_view line : lines_of(without_bom(build_txt))) {
    const std::string_view t = trim(line);
    if (!t.starts_with("Build: ")) continue;
    const std::string_view rest = trim(t.substr(7));
    return rest.substr(0, std::min(rest.find(' '), rest.size()));
  }
  return {};
}

}  // namespace

std::optional<std::string> package_mismatch(std::string_view build_txt, std::string_view package_txt) {
  const std::string_view own = build_token(build_txt);
  const std::vector<std::string_view> lines = lines_of(without_bom(package_txt));
  const std::string_view bin = lines.empty() ? std::string_view() : trim(lines.front());
  if (own.empty() || bin.empty() || own == bin) return std::nullopt;
  return std::format(
      "bin\\ is from another test (bin\\package.txt: {}, BUILD.txt: {}): extract the zip into an empty folder", bin,
      own);
}

namespace {

std::optional<std::string_view> quoted_after(std::string_view text, std::string_view before) {
  const usize at = text.find(before);
  if (at == std::string_view::npos) return std::nullopt;
  const usize from = at + before.size();
  const usize to = text.find('\'', from);
  if (to == std::string_view::npos) return std::nullopt;
  const std::string_view found = text.substr(from, to - from);
  if (found.find_first_of("\r\n") != std::string_view::npos) return std::nullopt;
  return found;
}

}  // namespace

Result<TitleFacts> title_facts(std::string_view launch_ps1) {
  TitleFacts facts;
  const std::optional<std::string_view> program = quoted_after(launch_ps1, "Join-Path $gameDir '");
  if (!program || program->empty() || program->find_first_of("\\/:*?\"<>|") != std::string_view::npos)
    return fail("bin\\launch.ps1 does not name the game's program");
  facts.program = wide(*program);
  if (const std::optional<std::string_view> skip = quoted_after(launch_ps1, "if (-not $Intro) { $args_ += '"))
    facts.skip_intro = wide(*skip);
  return facts;
}

LaunchPlan plan_launch(const LaunchRequest& request) {
  const Options& opt = request.options;
  const auto value = [&](std::string_view key) -> std::string_view {
    const auto at = opt.find(key);
    return at == opt.end() ? std::string_view() : std::string_view(at->second);
  };
  const Path bin = request.root / L"bin";
  LaunchPlan plan;
  plan.exe = bin / L"larp.exe";
  plan.cwd = request.root;
  auto& env = plan.env;
  env[L"LARP_CACHE_DIR"] = (request.root / L"cache").native();
  env[L"LARP_DATA_DIR"] = (request.root / L"data").native();
  env[L"LARP_FRAME_RATE"] = wide(value("frame_rate"));
  if (value("preload_threads") == "high") env[L"LARP_PRELOAD_THREADS"] = L"high";
  else if (request.flavor == Flavor::NativeAmd)
    env[L"LARP_PRELOAD_THREADS"] = std::to_wstring(std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u));
  // With a mode on, the values options.ini ships with count as not chosen.
  if (value("graphics_mode") != "default") {
    env[L"LARP_GRAPHICS_MODE"] = wide(value("graphics_mode"));
    if (value("frame_rate") == "60") env.erase(L"LARP_FRAME_RATE");
    if (request.flavor == Flavor::Nvidia && value("preload_threads") == "high") env.erase(L"LARP_PRELOAD_THREADS");
  }
  if (request.flavor != Flavor::Amd && value("pipeline_misses") == "worker") env[L"LARP_ASYNC_PIPELINES"] = L"1";
  env[L"LARP_DLSS_PATH"] = (bin / L"dlss").native();
  env[L"LARP_FSR_PATH"] = (bin / L"fsr").native();
  if (request.flavor == Flavor::Amd) {
    if (value("fsr_fg_version") != "default") env[L"LARP_FSR_FG_VERSION"] = wide(value("fsr_fg_version"));
    struct Switch {
      std::string_view key;
      const wchar_t* var;
      const wchar_t* on;
    };
    static constexpr Switch kSwitches[] = {{"heap_first_lane", L"LARP_HEAP_FIRST_LANE", L"1"},
                                           {"coherent_views", L"LARP_COHERENT_VIEWS", L"1"},
                                           {"no_live_quads", L"LARP_NO_LIVE_QUADS", L"all"}};
    for (const Switch& s : kSwitches) {
      if (value(s.key) == "on") env[s.var] = s.on;
      else if (value(s.key) == "off") env[s.var] = L"0";
    }
    if (value("cores") != "default") env[L"LARP_CORES"] = wide(value("cores"));
  }
  env[L"LARP_DS_TRIGGERS"] = L"1";
  env[L"LARP_PROMPTS"] = L"auto";
  env[L"LARP_TRAINER"] = L"1";
  // What the regular build's own launchers add for a named input (docs/launchers of the release).
  if (request.input == Input::Gamepad) {
    env[L"LARP_CONTROLS"] = L"pad";
    env[L"LARP_KEYBOARD_DRIVING"] = L"0";
  } else if (request.input == Input::KeyboardMouse) {
    env[L"LARP_CONTROLS"] = L"mnk";
    env[L"LARP_CONTROLS_INI"] = (request.root / L"controls.ini").native();
    env[L"LARP_PROMPTS"] = L"keys";
    env[L"LARP_MOUSE_CAMERA"] = L"direct";
    env[L"LARP_KEYBOARD_DRIVING"] = L"1";
    env[L"LARP_VEHICLE_AUTO_CENTER"] = L"0";
  }

  plan.folders = {request.root / L"cache", request.root / L"data", request.root / L"logs"};
  plan.log = request.root / L"logs" / L"play.log";
  plan.args = {L"run", request.title.native(), L"--execute"};
  if (request.console == Console::SeriesS) {
    plan.args.emplace_back(L"--console");
    plan.args.emplace_back(L"series-s");
  }
  if (value("stream_budget") != "default") {
    plan.args.emplace_back(L"--stream-budget");
    plan.args.push_back(wide(value("stream_budget")));
  }
  plan.args.emplace_back(L"--");
  if (!request.intro && !request.skip_intro.empty()) plan.args.push_back(request.skip_intro);
  return plan;
}

std::wstring quote_arg(std::wstring_view arg) {
  if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring_view::npos) return std::wstring(arg);
  std::wstring out = L"\"";
  usize slashes = 0;
  for (const wchar_t c : arg) {
    if (c == L'\\') {
      ++slashes;
      continue;
    }
    if (c == L'"') {
      out.append(slashes * 2 + 1, L'\\');
    } else {
      out.append(slashes, L'\\');
    }
    slashes = 0;
    out.push_back(c);
  }
  out.append(slashes * 2, L'\\');
  out.push_back(L'"');
  return out;
}

std::wstring command_line(const Path& exe, std::span<const std::wstring> args) {
  // The program's own name is always quoted: Windows reads it by another rule than the arguments.
  std::wstring out = L"\"" + exe.native() + L"\"";
  for (const std::wstring& arg : args) {
    out.push_back(L' ');
    out += quote_arg(arg);
  }
  return out;
}

namespace {

std::wstring_view name_of(std::wstring_view entry) noexcept {
  // A name can start with `=` (the per-drive folders Windows keeps): the separator is the next one.
  const usize eq = entry.find(L'=', entry.empty() ? 0 : 1);
  return entry.substr(0, eq);
}

bool larp_name(std::wstring_view name) noexcept {
  static constexpr std::wstring_view kPrefix = L"LARP_";
  if (name.size() < kPrefix.size()) return false;
  for (usize i = 0; i < kPrefix.size(); ++i)
    if (static_cast<wchar_t>(std::towupper(name[i])) != kPrefix[i]) return false;
  return true;
}

bool name_less(std::wstring_view a, std::wstring_view b) noexcept {
  const usize n = std::min(a.size(), b.size());
  for (usize i = 0; i < n; ++i) {
    const wint_t x = std::towupper(a[i]);
    const wint_t y = std::towupper(b[i]);
    if (x != y) return x < y;
  }
  return a.size() < b.size();
}

}  // namespace

std::vector<std::wstring> environment_list(std::span<const std::wstring> parent,
                                           const std::map<std::wstring, std::wstring>& set) {
  std::vector<std::wstring> out;
  for (const std::wstring& entry : parent) {
    if (entry.empty() || larp_name(name_of(entry))) continue;
    out.push_back(entry);
  }
  for (const auto& [var, value] : set) out.push_back(var + L"=" + value);
  std::stable_sort(out.begin(), out.end(),
                   [](const std::wstring& a, const std::wstring& b) { return name_less(name_of(a), name_of(b)); });
  return out;
}

std::vector<wchar_t> environment_block(std::span<const std::wstring> parent,
                                       const std::map<std::wstring, std::wstring>& set) {
  std::vector<wchar_t> block;
  for (const std::wstring& entry : environment_list(parent, set)) {
    block.insert(block.end(), entry.begin(), entry.end());
    block.push_back(L'\0');
  }
  if (block.empty()) block.push_back(L'\0');
  block.push_back(L'\0');
  return block;
}

bool help_lists(std::string_view help, std::string_view command) noexcept {
  if (command.empty()) return false;
  for (const std::string_view line : lines_of(help)) {
    // Only a line of the list of commands: indented, the command, then blanks or the line's end.
    if (!line.starts_with(' ') && !line.starts_with('\t')) continue;
    const std::string_view t = trim(line);
    if (!t.starts_with(command)) continue;
    if (t.size() == command.size() || t[command.size()] == ' ' || t[command.size()] == '\t') return true;
  }
  return false;
}

std::optional<Path> game_dir_of(std::string_view game_dir_txt) {
  const std::vector<std::string_view> lines = lines_of(without_bom(game_dir_txt));
  if (lines.empty()) return std::nullopt;
  std::string_view dir = trim(lines.front());
  while (!dir.empty() && dir.front() == '"') dir.remove_prefix(1);
  while (!dir.empty() && dir.back() == '"') dir.remove_suffix(1);
  dir = trim(dir);
  if (dir.empty()) return std::nullopt;
  return Path(wide(dir));
}

std::string build_name_of(std::string_view build_txt) {
  for (const std::string_view line : lines_of(without_bom(build_txt))) {
    if (!line.starts_with("Build: ")) continue;
    const std::string_view rest = line.substr(7);
    return std::string(rest.substr(0, rest.find(' ')));
  }
  return {};
}

std::optional<u32> test_number_of(std::string_view tag) noexcept {
  if (!tag.starts_with("neo-t")) return std::nullopt;
  tag.remove_prefix(5);
  u32 n = 0;
  usize used = 0;
  while (used < tag.size() && tag[used] >= '0' && tag[used] <= '9' && used < 6) {
    n = n * 10 + static_cast<u32>(tag[used] - '0');
    ++used;
  }
  if (used == 0) return std::nullopt;
  if (used < tag.size() && tag[used] != '-' && tag[used] != '.') return std::nullopt;
  return n;
}

}  // namespace larp::launcher
