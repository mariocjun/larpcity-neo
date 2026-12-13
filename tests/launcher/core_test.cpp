// The launcher's plain parts (apps/launcher): the ini files kept line by line, options.ini as launch.ps1
// reads it, the start of larp.exe, command lines, the settings the file describes, the copy plan, the
// releases list and the advice with its changes.
#include <windows.h>

#include <shellapi.h>

#include <algorithm>
#include <cwchar>
#include <format>
#include <optional>
#include <string>
#include <vector>

#include "advice.h"
#include "check.h"
#include "copy.h"
#include "ini.h"
#include "launch.h"
#include "release.h"
#include "settings.h"
#include "test_util.h"

using namespace larp::launcher;

namespace {

constexpr std::string_view kOptionsText =
    "\xEF\xBB\xBF; What the launchers start the game with.\r\n"
    "\r\n"
    "; Frames a second: 30, 40, 60.\r\n"
    "frame_rate = 60   ; the shipped value\r\n"
    "\n"
    "  Stream_Budget=default\r\n"
    "# a comment with = in it\r\n"
    "[a section the launcher does not know]\r\n"
    "future_key = something   # kept\r\n"
    "preload_threads = high\r\n"
    "graphics_mode = default";

std::map<std::wstring, std::wstring> env_of(Console console, Input input, Flavor flavor, const Options& options) {
  LaunchRequest r;
  r.root = L"C:\\Neo";
  r.title = L"D:\\Game\\title_program.exe";
  r.console = console;
  r.input = input;
  r.flavor = flavor;
  r.options = options;
  return plan_launch(r).env;
}

Options options_of(Flavor flavor, std::string_view text) {
  Result<Options> read = read_options(Ini::parse(text), flavor);
  return read ? *read : Options{};
}

std::vector<std::wstring> argv_of(const std::wstring& line) {
  int argc = 0;
  wchar_t** const argv = CommandLineToArgvW(line.c_str(), &argc);
  std::vector<std::wstring> out;
  for (int i = 0; argv != nullptr && i < argc; ++i) out.emplace_back(argv[i]);
  if (argv != nullptr) LocalFree(argv);
  return out;
}

}  // namespace

TEST(launcher_ini_round_trip_keeps_every_byte) {
  // Mixed line ends, a signature, comments, unknown keys, a header, no line end at the end.
  const Ini ini = Ini::parse(kOptionsText);
  CHECK(ini.text() == kOptionsText);
  for (const std::string_view text : {std::string_view(""), std::string_view("\n"), std::string_view("a=1"),
                                      std::string_view("a=1\r\n\r\n"), std::string_view("; only a comment\n\n\n"),
                                      std::string_view("=\n==\n[x\nkey\n")}) {
    CHECK(Ini::parse(text).text() == text);
  }
}

TEST(launcher_ini_reads_keys_and_values) {
  const Ini ini = Ini::parse(kOptionsText);
  CHECK(ini.get("frame_rate") == std::optional<std::string>("60"));
  CHECK(ini.get("FRAME_RATE") == std::optional<std::string>("60"));
  CHECK(ini.get("stream_budget") == std::optional<std::string>("default"));
  CHECK(ini.get("future_key") == std::optional<std::string>("something"));
  CHECK(!ini.get("a comment with"));
  CHECK(!ini.get("missing"));
  const std::vector<Ini::Entry> entries = ini.entries();
  REQUIRE(entries.size() == 5);
  CHECK(entries[0].key == "frame_rate" && entries[0].line == 4 && entries[0].section.empty());
  CHECK(entries[2].key == "future_key" && entries[2].section == "a section the launcher does not know");
  CHECK(ini.strays().empty());
  CHECK(Ini::parse("key\n[x]\nb = 1\n").strays() == std::vector<usize>{1});
}

TEST(launcher_ini_set_changes_one_value_and_nothing_else) {
  Ini ini = Ini::parse(kOptionsText);
  CHECK(ini.set("frame_rate", "40"));
  CHECK(ini.set("stream_budget", "2000"));
  CHECK(ini.set("graphics_mode", "low"));
  CHECK(!ini.set("missing", "1"));
  std::string expected(kOptionsText);
  const auto swap = [&](std::string_view from, std::string_view to) {
    const usize at = expected.find(from);
    REQUIRE(at != std::string::npos);
    expected.replace(at, from.size(), to);
  };
  // The inline comment, the blanks, the key's own spelling and the line ends stay.
  swap("frame_rate = 60   ; the shipped value", "frame_rate = 40   ; the shipped value");
  swap("  Stream_Budget=default", "  Stream_Budget=2000");
  swap("graphics_mode = default", "graphics_mode = low");
  CHECK(ini.text() == expected);
  // And back: the file is the one it was.
  ini.set("frame_rate", "60");
  ini.set("stream_budget", "default");
  ini.set("graphics_mode", "default");
  CHECK(ini.text() == kOptionsText);
}

TEST(launcher_ini_set_an_empty_value_and_append) {
  Ini ini = Ini::parse("a =\nb=\n");
  ini.set("a", "1");
  ini.set("b", "2");
  CHECK(ini.text() == "a = 1\nb= 2\n");
  // A new key takes the file's line end; a file without a last line end gets one first.
  Ini crlf = Ini::parse("x = 1\r\ny = 2");
  crlf.put("z", "3");
  crlf.put("x", "9");
  CHECK(crlf.text() == "x = 9\r\ny = 2\r\nz = 3\r\n");
  // Into a section: after its last line with text, before the next header.
  Ini sections = Ini::parse("[one]\na = 1\n\n[two]\nb = 2\n");
  sections.append("c", "3", "one");
  CHECK(sections.text() == "[one]\na = 1\nc = 3\n\n[two]\nb = 2\n");
  sections.append("d", "4", "three");
  CHECK(sections.text() == "[one]\na = 1\nc = 3\n\n[two]\nb = 2\n\n[three]\nd = 4\n");
  Ini empty;
  empty.put("k", "v");
  CHECK(empty.text() == "k = v\r\n");
}

TEST(launcher_ini_comments_above_a_key) {
  const Ini ini = Ini::parse("; one\n; two\nkey = 1\n\n# other\nnext = 2\nbare = 3\n");
  CHECK(ini.comments_above("key") == (std::vector<std::string>{"one", "two"}));
  CHECK(ini.comments_above("next") == std::vector<std::string>{"other"});
  CHECK(ini.comments_above("bare").empty());
  CHECK(ini.comments_above("missing").empty());
}

TEST(launcher_options_are_read_as_the_script_reads_them) {
  const Result<Options> nv = read_options(Ini::parse(kOptionsText.substr(0, kOptionsText.find("[a section"))),
                                          Flavor::Nvidia);
  REQUIRE(nv.has_value());
  CHECK(nv->at("frame_rate") == "60");
  CHECK(nv->at("stream_budget") == "default");
  CHECK(nv->at("preload_threads") == "high");  // not in the cut text: the shipped value
  CHECK(nv->at("graphics_mode") == "default");
  CHECK(nv->at("pipeline_misses") == "wait");  // not in the cut text: the shipped value
  CHECK(nv->size() == 5);
  // Any case, any blanks, a comment after the value.
  const Result<Options> loose =
      read_options(Ini::parse("  FRAME_RATE=  40 ; mine\nGraphics_Mode = LOW\n\n#x\npreload_threads=auto"), Flavor::Nvidia);
  REQUIRE(loose.has_value());
  CHECK(loose->at("frame_rate") == "40" && loose->at("graphics_mode") == "low" && loose->at("preload_threads") == "auto");
  // No file at all: every shipped value; the AMD package's differ.
  CHECK(options_of(Flavor::Nvidia, "").at("preload_threads") == "high");
  const Options amd = options_of(Flavor::Amd, "");
  CHECK(amd.at("preload_threads") == "auto" && amd.at("fsr_fg_version") == "default" && amd.at("cores") == "default");
  CHECK(amd.size() == 9);
  CHECK(!amd.contains("pipeline_misses"));  // the AMD flavor does not carry the change
}

TEST(launcher_options_warn_of_a_line_the_script_leaves_out) {
  // A key of another package (another test's, or the other flavor's), a line without `=`, a section: the script
  // says each with Write-Warning and goes on; nothing of it reaches the options.
  const auto read = [](Flavor flavor, std::string_view text, std::vector<std::string>& warnings) {
    warnings.clear();
    return read_options(Ini::parse(text), flavor, &warnings);
  };
  std::vector<std::string> warnings;
  Result<Options> r = read(Flavor::Nvidia, "frame_rate = 40\nbogus = 1\nframe_rate_x\n[picture]\n", warnings);
  REQUIRE(r.has_value());
  CHECK(r->at("frame_rate") == "40");
  CHECK(*r == *read(Flavor::Nvidia, "frame_rate = 40\n", warnings));
  REQUIRE((warnings.empty()));
  r = read(Flavor::Nvidia, "frame_rate = 40\nbogus = 1\nframe_rate_x\n[picture]\n", warnings);
  CHECK(warnings == (std::vector<std::string>{"options.ini: not an option of this package, left out: bogus = 1",
                                              "options.ini: not an option of this package, left out: frame_rate_x",
                                              "options.ini: not an option of this package, left out: [picture]"}));
  // A key of the AMD script is no option of the NVIDIA one, and the other way round.
  r = read(Flavor::Nvidia, "cores = ccd\n", warnings);
  REQUIRE(r.has_value());
  CHECK(!r->contains("cores") && warnings.size() == 1);
  r = read(Flavor::Amd, "cores = ccd\npipeline_misses = wait\n", warnings);
  REQUIRE(r.has_value());
  CHECK(r->at("cores") == "ccd" && !r->contains("pipeline_misses") && warnings.size() == 1);
  // Without a list to fill, the same options.
  CHECK(read_options(Ini::parse("bogus = 1\n"), Flavor::Nvidia).has_value());
}

TEST(launcher_pipeline_misses_switch) {
  CHECK(options_of(Flavor::Nvidia, "").at("pipeline_misses") == "wait");
  CHECK(options_of(Flavor::Nvidia, "Pipeline_Misses = WAIT ; mine\n").at("pipeline_misses") == "wait");
  const auto error = [](std::string_view text) {
    const Result<Options> read = read_options(Ini::parse(text), Flavor::Nvidia);
    return read ? std::string() : read.error();
  };
  CHECK(error("pipeline_misses = worker\n").empty());
  CHECK(error("pipeline_misses = wait\n").empty());
  for (const std::string_view bad : {"skip", "async", "1", "on", ""})
    CHECK(error(std::string("pipeline_misses = ") + std::string(bad) + "\n") ==
          std::format("options.ini: pipeline_misses is worker or wait, not {}", bad));
  CHECK(option_valid(Flavor::Nvidia, "pipeline_misses", "worker"));
  CHECK(!option_valid(Flavor::Amd, "pipeline_misses", "worker"));
}

TEST(launcher_bin_of_another_package) {
  const std::string_view build = "\xEF\xBB\xBFLarpCity Neo - Test 4 (Windows NVIDIA)\r\n\r\nBuild: neo-t4 (pre-release, FULL)\r\n";
  CHECK(!package_mismatch(build, "neo-t4\r\n"));
  CHECK(!package_mismatch(build, "  neo-t4  "));
  CHECK(package_mismatch(build, "neo-t3\r\n") ==
        std::optional<std::string>("bin\\ is from another test (bin\\package.txt: neo-t3, BUILD.txt: neo-t4): extract the "
                                   "zip into an empty folder"));
  CHECK(package_mismatch("Build: neo-t4-amd (pre-release, Windows AMD, FULL)\n", "neo-t4\n").has_value());
  // An older package (no stamp) or no build line: no check.
  CHECK(!package_mismatch(build, ""));
  CHECK(!package_mismatch("LarpCity Neo\r\n", "neo-t3\r\n"));
  CHECK(!package_mismatch("", "neo-t3"));
}

TEST(launcher_options_refuse_what_the_script_refuses) {
  const auto error = [](Flavor flavor, std::string_view text) {
    const Result<Options> read = read_options(Ini::parse(text), flavor);
    return read ? std::string() : read.error();
  };
  // A line that is no option is warned of, not refused (launcher_options_warn_of_a_line_the_script_leaves_out).
  CHECK(error(Flavor::Amd, "cores = ccd\n").empty());
  CHECK(error(Flavor::Nvidia, "frame_rate = 120\n") == "options.ini: frame_rate is 30, 40 or 60, not 120");
  CHECK(error(Flavor::Amd, "frame_rate = 120\n").empty());
  CHECK(error(Flavor::Amd, "frame_rate = 90\n") == "options.ini: frame_rate is 30, 40, 60, 120 or 240, not 90");
  for (const std::string_view bad : {"0", "02000", "12345678", "2000mb", "-1", ""})
    CHECK(!error(Flavor::Nvidia, std::string("stream_budget = ") + std::string(bad) + "\n").empty());
  for (const std::string_view good : {"default", "1", "2000", "9999999"})
    CHECK(error(Flavor::Nvidia, std::string("stream_budget = ") + std::string(good) + "\n").empty());
  CHECK(error(Flavor::Nvidia, "preload_threads = low\n") == "options.ini: preload_threads is high or auto, not low");
  CHECK(error(Flavor::Nvidia, "graphics_mode = medium\n") ==
        "options.ini: graphics_mode is default, low or lowest, not medium");
  for (const std::string_view good : {"default", "3", "3.1", "3.1.4"})
    CHECK(error(Flavor::Amd, std::string("fsr_fg_version = ") + std::string(good) + "\n").empty());
  for (const std::string_view bad : {"3.", ".1", "3.1.4.1", "v3", "latest"})
    CHECK(!error(Flavor::Amd, std::string("fsr_fg_version = ") + std::string(bad) + "\n").empty());
  CHECK(error(Flavor::Amd, "coherent_views = yes\n") == "options.ini: coherent_views is default, on or off, not yes");
  CHECK(error(Flavor::Amd, "cores = all\n") == "options.ini: cores is default, fast, ccd, title or free, not all");
}

TEST(launcher_environment_is_launch_ps1s_for_each_console_and_input) {
  using Env = std::map<std::wstring, std::wstring>;
  // The NVIDIA package's launch.ps1 with its shipped options.ini.
  const Env base = {{L"LARP_CACHE_DIR", L"C:\\Neo\\cache"},     {L"LARP_DATA_DIR", L"C:\\Neo\\data"},
                    {L"LARP_DLSS_PATH", L"C:\\Neo\\bin\\dlss"}, {L"LARP_DS_TRIGGERS", L"1"},
                    {L"LARP_FRAME_RATE", L"60"},                {L"LARP_FSR_PATH", L"C:\\Neo\\bin\\fsr"},
                    {L"LARP_PRELOAD_THREADS", L"high"},         {L"LARP_PROMPTS", L"auto"},
                    {L"LARP_TRAINER", L"1"}};
  const Options shipped = options_of(Flavor::Nvidia, "");
  for (const Console console : {Console::SeriesX, Console::SeriesS}) {
    // The console is an argument, never a variable.
    CHECK(env_of(console, Input::Auto, Flavor::Nvidia, shipped) == base);
    Env pad = base;
    pad[L"LARP_CONTROLS"] = L"pad";
    pad[L"LARP_KEYBOARD_DRIVING"] = L"0";
    CHECK(env_of(console, Input::Gamepad, Flavor::Nvidia, shipped) == pad);
    Env keys = base;
    keys[L"LARP_CONTROLS"] = L"mnk";
    keys[L"LARP_CONTROLS_INI"] = L"C:\\Neo\\controls.ini";
    keys[L"LARP_PROMPTS"] = L"keys";
    keys[L"LARP_MOUSE_CAMERA"] = L"direct";
    keys[L"LARP_KEYBOARD_DRIVING"] = L"1";
    keys[L"LARP_VEHICLE_AUTO_CENTER"] = L"0";
    CHECK(env_of(console, Input::KeyboardMouse, Flavor::Nvidia, shipped) == keys);
  }
  // pipeline_misses = wait: the variable is not set.
  CHECK(env_of(Console::SeriesX, Input::Auto, Flavor::Nvidia, options_of(Flavor::Nvidia, "pipeline_misses = wait\n")) ==
        base);
  Env worker = base;
  worker[L"LARP_ASYNC_PIPELINES"] = L"1";
  CHECK(env_of(Console::SeriesX, Input::Auto, Flavor::Nvidia, options_of(Flavor::Nvidia, "pipeline_misses = worker\n")) ==
        worker);
  // The AMD package: no LARP_PRELOAD_THREADS with its shipped `auto`, and no pipeline_misses.
  Env amd = base;
  amd.erase(L"LARP_PRELOAD_THREADS");
  CHECK(env_of(Console::SeriesX, Input::Auto, Flavor::Amd, options_of(Flavor::Amd, "")) == amd);
  amd[L"LARP_FRAME_RATE"] = L"240";
  amd[L"LARP_FSR_FG_VERSION"] = L"3.1";
  amd[L"LARP_HEAP_FIRST_LANE"] = L"1";
  amd[L"LARP_COHERENT_VIEWS"] = L"0";
  amd[L"LARP_NO_LIVE_QUADS"] = L"all";
  amd[L"LARP_CORES"] = L"ccd";
  amd[L"LARP_PRELOAD_THREADS"] = L"high";
  CHECK(env_of(Console::SeriesS, Input::Auto, Flavor::Amd,
               options_of(Flavor::Amd, "frame_rate = 240\nfsr_fg_version = 3.1\nheap_first_lane = on\n"
                                       "coherent_views = off\nno_live_quads = on\ncores = ccd\npreload_threads = high\n")) ==
        amd);
  Env off = env_of(Console::SeriesX, Input::Auto, Flavor::Amd, options_of(Flavor::Amd, "no_live_quads = off\n"));
  CHECK(off[L"LARP_NO_LIVE_QUADS"] == L"0");
}

TEST(launcher_native_amd_uses_cpp_options_and_bounded_preload) {
  const Flavor gpu = flavor_of("Test 9 (Windows AMD)\r\nGraphics: C++ GPU layer and shader translator, Windows AMD.\r\n", Ini());
  REQUIRE(gpu == Flavor::NativeAmd);
  const Options base = options_of(gpu, "");
  CHECK(base.at("preload_threads") == "auto" && !base.contains("fsr_fg_version") && !base.contains("heap_first_lane"));
  auto env = env_of(Console::SeriesX, Input::Auto, gpu, base);
  const auto workers = env.at(L"LARP_PRELOAD_THREADS");
  CHECK(workers.size() == 1 && workers[0] >= L'1' && workers[0] <= L'8');
  CHECK(!env.contains(L"LARP_ASYNC_PIPELINES"));
  env = env_of(Console::SeriesX, Input::Auto, gpu, options_of(gpu, "pipeline_misses=worker\n"));
  CHECK(env.at(L"LARP_ASYNC_PIPELINES") == L"1");
  env = env_of(Console::SeriesX, Input::Auto, gpu, options_of(gpu, "preload_threads=high\npipeline_misses=wait\n"));
  CHECK(env.at(L"LARP_PRELOAD_THREADS") == L"high" && !env.contains(L"LARP_ASYNC_PIPELINES"));
}

TEST(launcher_environment_with_a_graphics_mode) {
  // With a mode on, the shipped frame_rate and (NVIDIA) preload_threads count as not chosen.
  auto env = env_of(Console::SeriesX, Input::Auto, Flavor::Nvidia, options_of(Flavor::Nvidia, "graphics_mode = low\n"));
  CHECK(env[L"LARP_GRAPHICS_MODE"] == L"low");
  CHECK(!env.contains(L"LARP_FRAME_RATE") && !env.contains(L"LARP_PRELOAD_THREADS"));
  // A value of the player's is passed on.
  env = env_of(Console::SeriesX, Input::Auto, Flavor::Nvidia,
               options_of(Flavor::Nvidia, "graphics_mode = lowest\nframe_rate = 40\npreload_threads = auto\n"));
  CHECK(env[L"LARP_GRAPHICS_MODE"] == L"lowest" && env[L"LARP_FRAME_RATE"] == L"40");
  CHECK(!env.contains(L"LARP_PRELOAD_THREADS"));
  // The AMD script leaves a chosen `high` alone.
  env = env_of(Console::SeriesX, Input::Auto, Flavor::Amd,
               options_of(Flavor::Amd, "graphics_mode = low\npreload_threads = high\n"));
  CHECK(env[L"LARP_PRELOAD_THREADS"] == L"high" && !env.contains(L"LARP_FRAME_RATE"));
  // default sets no variable at all.
  CHECK(!env_of(Console::SeriesX, Input::Auto, Flavor::Nvidia, options_of(Flavor::Nvidia, "")).contains(L"LARP_GRAPHICS_MODE"));
}

TEST(launcher_arguments_and_folders) {
  LaunchRequest r;
  r.root = L"C:\\Larp Neo";
  r.title = L"D:\\My Games\\title_program.exe";
  r.options = options_of(Flavor::Nvidia, "");
  r.skip_intro = L"-skipIntro";
  LaunchPlan plan = plan_launch(r);
  CHECK(plan.exe == Path(L"C:\\Larp Neo\\bin\\larp.exe") && plan.cwd == Path(L"C:\\Larp Neo"));
  CHECK(plan.log == Path(L"C:\\Larp Neo\\logs\\play.log"));
  CHECK(plan.folders == (std::vector<Path>{L"C:\\Larp Neo\\cache", L"C:\\Larp Neo\\data", L"C:\\Larp Neo\\logs"}));
  CHECK(plan.args == (std::vector<std::wstring>{L"run", L"D:\\My Games\\title_program.exe", L"--execute", L"--", L"-skipIntro"}));
  r.console = Console::SeriesS;
  r.intro = true;
  r.options = options_of(Flavor::Nvidia, "stream_budget = 2000\n");
  plan = plan_launch(r);
  CHECK(plan.args == (std::vector<std::wstring>{L"run", L"D:\\My Games\\title_program.exe", L"--execute", L"--console",
                                               L"series-s", L"--stream-budget", L"2000", L"--"}));
}

TEST(launcher_command_line_quoting_reads_back) {
  // Each list goes through the command line and Windows' own reader and comes back as it was.
  const std::vector<std::vector<std::wstring>> lists = {
      {L"run", L"D:\\Games\\title.exe", L"--execute", L"--", L"-skipIntro"},
      {L"run", L"D:\\My Games\\the game\\title.exe", L"--execute"},
      {L"run", L"D:\\\u0418\u0433\u0440\u044B\\\u30B2\u30FC\u30E0 \u00FC\\title.exe"},
      {L"", L"a b", L"a\"b", L"a\\b", L"a b\\", L"a\\\\\"b c", L"\\\\server\\share\\", L"tab\there", L"\"\""},
      {L"C:\\folder with blank\\"},
  };
  for (const std::vector<std::wstring>& list : lists) {
    for (const wchar_t* const exe : {L"C:\\Neo\\bin\\larp.exe", L"C:\\Larp Neo \u00FC\\bin\\larp.exe"}) {
      const std::vector<std::wstring> back = argv_of(command_line(exe, list));
      REQUIRE(back.size() == list.size() + 1);
      CHECK(back[0] == exe);
      for (usize i = 0; i < list.size(); ++i) CHECK(back[i + 1] == list[i]);
    }
  }
  CHECK(quote_arg(L"plain") == L"plain");
  CHECK(quote_arg(L"") == L"\"\"");
  CHECK(quote_arg(L"a b") == L"\"a b\"");
  CHECK(quote_arg(L"a b\\") == L"\"a b\\\\\"");
  CHECK(quote_arg(L"say \"hi\"") == L"\"say \\\"hi\\\"\"");
  // What launch.ps1's own line gives for a path with a blank is this line.
  const std::vector<std::wstring> args = {L"run", L"D:\\My Games\\title.exe", L"--execute", L"--", L"-skipIntro"};
  CHECK(command_line(L"C:\\Neo\\bin\\larp.exe", args) ==
        L"\"C:\\Neo\\bin\\larp.exe\" run \"D:\\My Games\\title.exe\" --execute -- -skipIntro");
}

TEST(launcher_environment_block_drops_every_larp_variable) {
  const std::vector<std::wstring> parent = {L"=C:=C:\\Neo", L"Path=C:\\Windows", L"LARP_LOG=debug", L"larp_Hdr=1",
                                            L"Larp_Trainer=0", L"LARPX=stays", L"ALARP_=stays", L"TEMP=C:\\T",
                                            L"windir=C:\\Windows"};
  const std::map<std::wstring, std::wstring> set = {{L"LARP_TRAINER", L"1"}, {L"LARP_CACHE_DIR", L"C:\\Neo \u00FC\\cache"}};
  const std::vector<std::wstring> list = environment_list(parent, set);
  // Sorted by name without regard to case, as Windows wants the block (`X` comes before `_`).
  CHECK(list == (std::vector<std::wstring>{L"=C:=C:\\Neo", L"ALARP_=stays", L"LARPX=stays",
                                           L"LARP_CACHE_DIR=C:\\Neo \u00FC\\cache", L"LARP_TRAINER=1",
                                           L"Path=C:\\Windows", L"TEMP=C:\\T", L"windir=C:\\Windows"}));
  const std::vector<wchar_t> block = environment_block(parent, set);
  REQUIRE(block.size() >= 2);
  CHECK(block[block.size() - 1] == L'\0' && block[block.size() - 2] == L'\0');
  usize entries = 0;
  for (const wchar_t* at = block.data(); *at != L'\0'; at += wcslen(at) + 1) ++entries;
  CHECK(entries == list.size());
  CHECK(environment_block({}, {}).size() == 2);
}

TEST(launcher_title_facts_from_the_script) {
  const Result<TitleFacts> facts =
      title_facts("$gameDir = x\r\n$title = Join-Path $gameDir 'title_program.exe'\r\nif (-not $Intro) { $args_ += '-skipIntro' }\r\n");
  REQUIRE(facts.has_value());
  CHECK(facts->program == L"title_program.exe" && facts->skip_intro == L"-skipIntro");
  CHECK(!title_facts("nothing of the kind").has_value());
  CHECK(!title_facts("Join-Path $gameDir '..\\other.exe'").has_value());
  CHECK(!title_facts("Join-Path $gameDir ''").has_value());
  const Result<TitleFacts> no_skip = title_facts("Join-Path $gameDir 't.exe'");
  REQUIRE(no_skip.has_value());
  CHECK(no_skip->skip_intro.empty());
}

TEST(launcher_small_readers) {
  CHECK(game_dir_of("D:\\Games\\The Game\r\nmore\r\n") == std::optional<Path>(L"D:\\Games\\The Game"));
  CHECK(game_dir_of("\xEF\xBB\xBF  \"D:\\\xD0\x98\xD0\xB3\xD1\x80\xD1\x8B\"  \n") == std::optional<Path>(L"D:\\\u0418\u0433\u0440\u044B"));
  CHECK(!game_dir_of("") && !game_dir_of("\r\n") && !game_dir_of("\"\"\n"));
  const std::string_view build = "\xEF\xBB\xBFLarpCity Neo \xE2\x80\x94 Test 3 (Windows AMD) [Test]\r\n\r\nBuild: neo-t3-amd (pre-release)\r\n";
  CHECK(build_name_of(build) == "neo-t3-amd");
  CHECK(build_name_of("no such line").empty());
  CHECK(flavor_of(build, Ini()) == Flavor::Amd);
  CHECK(flavor_of("LarpCity Neo - Test 3 (Windows NVIDIA)\nBuild: neo-t3\n", Ini::parse("fsr_fg_version = default")) == Flavor::Nvidia);
  CHECK(flavor_of("", Ini::parse("fsr_fg_version = default")) == Flavor::Amd);
  CHECK(flavor_of("", Ini()) == Flavor::Nvidia);
  CHECK(test_number_of("neo-t3") == std::optional<u32>(3));
  CHECK(test_number_of("neo-t12-amd") == std::optional<u32>(12));
  CHECK(!test_number_of("v1.2.6") && !test_number_of("neo-t") && !test_number_of("neo-t3x"));
  CHECK(console_of("Series-S") == std::optional<Console>(Console::SeriesS) && !console_of("one"));
  CHECK(input_of("KBM") == std::optional<Input>(Input::KeyboardMouse) && input_of("gamepad") && !input_of("wheel"));
}

TEST(launcher_offers_only_the_tools_larp_exe_has) {
  // The help of a larp.exe without the two tools, and of one with them.
  const std::string_view without =
      "Run an Xbox Series title natively on Windows\n\nUsage: larp [OPTIONS] <COMMAND>\n\nCommands:\n"
      "  run     Prepare, map and bind a title executable; with --execute, run it\n"
      "          larp run <EXE> [--execute]\n"
      "  config  Show the paths\n\nOptions:\n  -h, --help     Print help\n";
  CHECK(help_lists(without, "run") && help_lists(without, "config"));
  CHECK(!help_lists(without, "zip-logs") && !help_lists(without, "nv-profile"));
  const std::string with = std::string(without) +
                           "  zip-logs    Zip the logs for a report\r\n\tnv-profile\r\n  nv-profiles  another\r\n";
  CHECK(help_lists(with, "zip-logs") && help_lists(with, "nv-profile"));
  // A word of a sentence, the start of a longer word, an error line: none lists the command.
  CHECK(!help_lists("error: the command 'zip-logs' is not in the C++ build yet\n", "zip-logs"));
  CHECK(!help_lists("zip-logs at the line's start\n", "zip-logs"));
  CHECK(!help_lists("  zip-logs-all  x\n  see zip-logs\n", "zip-logs"));
  CHECK(!help_lists("", "zip-logs") && !help_lists(with, ""));
}

TEST(launcher_settings_are_described_by_the_file) {
  const std::string text = test::fixture("settings.ini");
  REQUIRE(!text.empty());
  const Ini ini = Ini::parse(text);
  const std::vector<SettingDef> defs = setting_defs(ini);
  const auto def = [&](std::string_view key) -> const SettingDef* {
    for (const SettingDef& d : defs)
      if (d.key == key) return &d;
    return nullptr;
  };
  const SettingDef* const resolution = def("resolution");
  REQUIRE(resolution != nullptr);
  CHECK(resolution->label == "Resolution");
  CHECK(resolution->about.starts_with("Output size the title renders at"));
  CHECK(resolution->values == (std::vector<std::string>{"default", "3840x2160", "5120x1440", "3440x1440", "2560x1440",
                                                        "1920x1080", "1664x936", "1280x720"}));
  CHECK(resolution->at_start && resolution->env == "LARP_RESOLUTION" && resolution->value == "default");
  const SettingDef* const mode = def("upscaler_mode");
  REQUIRE(mode != nullptr);
  CHECK(!mode->at_start && mode->env == "LARP_UPSCALER_SCALE");
  CHECK(setting_valid(*mode, "ultra performance") && setting_valid(*mode, "Quality") && !setting_valid(*mode, "best"));
  const SettingDef* const gamma = def("gamma");
  REQUIRE(gamma != nullptr);
  CHECK(gamma->values.size() == 32 && gamma->values[1] == "0" && gamma->values[31] == "30");
  CHECK(gamma->env.empty());
  const SettingDef* const sharpening = def("upscaler_sharpening");
  REQUIRE(sharpening != nullptr);
  CHECK(setting_valid(*sharpening, "0.5") && setting_valid(*sharpening, "1") && !setting_valid(*sharpening, "0.55"));
  // `default (off), off, on`: the note is no part of the value. A path is not offered.
  const SettingDef* const keep = def("keep_graphics_pipelines");
  REQUIRE(keep != nullptr);
  CHECK(keep->values == (std::vector<std::string>{"default", "off", "on"}) && keep->at_start);
  CHECK(def("pipeline_cache_dir") == nullptr);
  // A key without the two comment lines is not offered either, and stays in the file.
  CHECK(def("some_future_key") == nullptr && ini.get("some_future_key") == std::optional<std::string>("3"));
  // Every key the page shows that the file has is one of the described ones.
  usize shown = 0;
  for (const CommonKey& common : common_keys())
    if (def(common.key) != nullptr) ++shown;
  CHECK(shown >= 10);
}

TEST(launcher_settings_edit_keeps_the_rest_of_the_file) {
  const std::string text = test::fixture("settings.ini");
  Ini ini = Ini::parse(text);
  CHECK(ini.set("resolution", "3440x1440"));
  CHECK(ini.set("rt_dynamic_shadows", "off"));
  const std::vector<std::string_view> before = lines_of(text);
  const std::string after_text = ini.text();
  const std::vector<std::string_view> after = lines_of(after_text);
  REQUIRE(before.size() == after.size());
  usize changed = 0;
  for (usize i = 0; i < before.size(); ++i) {
    if (before[i] == after[i]) continue;
    ++changed;
    CHECK(after[i] == "resolution = 3440x1440" || after[i] == "rt_dynamic_shadows = off");
  }
  CHECK(changed == 2);
  CHECK(after_text.size() == text.size() + std::string_view("3440x1440").size() - 7 + 3 - 7);
}

TEST(launcher_resolution_notes) {
  const std::vector<Mode> modes = {{3440, 1440}, {2560, 1440}, {1920, 1080}};
  const Mode now{3440, 1440};
  CHECK(resolution_note("3440x1440", modes, now) == "this display's size, ultrawide");
  CHECK(resolution_note("5120x1440", modes, now) == "larger than this display, ultrawide");
  CHECK(resolution_note("3840x2160", modes, now) == "larger than this display");
  CHECK(resolution_note("2560x1440", modes, now) == "a mode of this display");
  CHECK(resolution_note("1664x936", modes, now) == "fits this display");
  CHECK(resolution_note("default", modes, now).empty());
  CHECK(resolution_note("3440x1440", {}, Mode{}) == "ultrawide");
  CHECK(mode_of("2560x1440").width == 2560 && mode_of("2560x1440").height == 1440 && mode_of("x").width == 0);
}

TEST(launcher_copy_plan_is_the_scripts_selection) {
  CopyFacts all;
  all.has_program = all.has_game_dir = all.has_data = all.has_shaders = all.has_pipelines = all.has_controls = true;
  all.shaders_bytes = u64{2} << 30;
  all.pipelines_bytes = u64{11} << 30;
  all.here_free_bytes = u64{100} << 30;
  // Everything, into a fresh folder.
  CopyPlan plan = plan_copy(all, true, true);
  CHECK(plan.error.empty() && plan.game_dir && plan.data && plan.controls);
  CHECK(plan.cache_parts == (std::vector<std::string>{"shaders", "pipelines"}) && plan.cache_bytes == u64{13} << 30);
  // Never: the rest of cache\, options.ini, mods\ - the plan has no word for them.
  for (const std::string& line : plan.lines) CHECK(line.find("options.ini") == std::string::npos && line.find("mods") == std::string::npos);
  // A build that cannot reuse the cache copies none, whatever is asked; so does the player's "no".
  plan = plan_copy(all, false, true);
  CHECK(plan.cache_parts.empty() && plan.cache_bytes == 0 && plan.data && plan.error.empty());
  plan = plan_copy(all, true, false);
  CHECK(plan.cache_parts.empty() && plan.game_dir);
  // This folder's own data and key bindings are kept.
  CopyFacts own = all;
  own.here_data_empty = false;
  own.here_has_controls = true;
  plan = plan_copy(own, true, true);
  CHECK(!plan.data && !plan.controls && plan.game_dir && plan.cache_parts.size() == 2);
  // Only the parts the regular folder has.
  CopyFacts some = all;
  some.has_shaders = some.has_data = some.has_game_dir = some.has_controls = false;
  plan = plan_copy(some, true, true);
  CHECK(plan.cache_parts == std::vector<std::string>{"pipelines"} && !plan.data && !plan.game_dir && !plan.controls);
  // Refusals: this folder itself, no Larp folder, no room for the cache (and room without it).
  CopyFacts same = all;
  same.same_folder = true;
  CHECK(!plan_copy(same, true, true).error.empty());
  CopyFacts none = all;
  none.has_program = false;
  CHECK(!plan_copy(none, true, true).error.empty());
  CopyFacts tight = all;
  tight.here_free_bytes = (u64{13} << 30) + (u64{1} << 29);
  CHECK(!plan_copy(tight, true, true).error.empty());
  CHECK(plan_copy(tight, true, false).error.empty());
  tight.here_free_bytes = u64{14} << 30;
  CHECK(plan_copy(tight, true, true).error.empty());
  // This folder's data replaced only when the player asks (its own is renamed first); asked with a fresh
  // folder, it is the plain copy.
  plan = plan_copy(own, false, true, true);
  CHECK(plan.data && plan.data_replaces && !plan.controls && plan.error.empty());
  CHECK(std::find_if(plan.lines.begin(), plan.lines.end(), [](const std::string& line) {
          return line.find("data-before-copy") != std::string::npos;
        }) != plan.lines.end());
  plan = plan_copy(all, false, true, true);
  CHECK(plan.data && !plan.data_replaces);
  CopyFacts no_data = own;
  no_data.has_data = false;
  CHECK(!plan_copy(no_data, false, true, true).data);
  CHECK(!plan_copy(none, false, true, true).data);
}

TEST(launcher_copy_reads_the_builds_cache_flag) {
  CHECK(cache_reusable_of("param()\r\n$cacheReusable = $true\r\n$here = 1\r\n"));
  CHECK(!cache_reusable_of("param()\r\n$cacheReusable = $false\r\n"));
  CHECK(!cache_reusable_of("# $cacheReusable = $true\n"));
  CHECK(!cache_reusable_of(""));
}

TEST(launcher_releases_from_a_saved_answer) {
  const std::string json = test::fixture("releases.json");
  REQUIRE(!json.empty());
  const Result<std::vector<Release>> list = parse_releases(json);
  REQUIRE(list.has_value());
  // The draft is left out.
  REQUIRE(list->size() == 4);
  const Release& t3 = (*list)[0];
  CHECK(t3.tag == "neo-t3" && t3.prerelease && t3.published == "2026-12-10");
  CHECK(t3.title == "LarpCity Neo \xE2\x80\x94 Test 3 (Windows NVIDIA) \xE2\x80\x94 EXPERIMENTAL C++ edition");
  CHECK(t3.notes.starts_with("## Not the regular build\r\n\r\nQuotes \"like this\", a tab\there, a backslash \\ and "));
  CHECK(t3.notes.find("\xF0\x9F\x99\x82") != std::string::npos);  // a pair of \u escapes
  CHECK(t3.page == "https://github.com/larpcity/larpcity-neo/releases/tag/neo-t3");
  // A page that is not the Neo repository's is not kept: the list of releases is opened instead.
  CHECK((*list)[2].tag == "neo-t10-amd" && (*list)[2].page.empty());
  CHECK(page_of((*list)[2]) == "https://github.com/larpcity/larpcity-neo/releases");
  // The newest is the highest test number, wherever it is in the list.
  const std::optional<Release> newest = newest_release(*list);
  REQUIRE(newest.has_value());
  CHECK(newest->tag == "neo-t10-amd");
  CHECK(is_newer(*newest, "neo-t3") == Newer::Yes && is_newer(*newest, "neo-t10") == Newer::No);
  CHECK(is_newer(*newest, "neo-t11-amd") == Newer::No && is_newer(*newest, "") == Newer::Unknown);
  CHECK(is_newer((*list)[3], "neo-t3") == Newer::Unknown);
}

TEST(launcher_releases_refuse_what_is_no_list) {
  CHECK(!parse_releases("").has_value());
  CHECK(!parse_releases("<html>rate limited</html>").has_value());
  CHECK(!parse_releases("[{\"tag_name\": \"neo-t3\"}").has_value());
  CHECK(!parse_releases("[] trailing").has_value());
  const Result<std::vector<Release>> limited =
      parse_releases("{\"message\": \"API rate limit exceeded\", \"documentation_url\": \"https://docs.github.com\"}");
  REQUIRE(!limited.has_value());
  CHECK(limited.error() == "GitHub says: API rate limit exceeded");
  const Result<std::vector<Release>> empty = parse_releases(" [ ] ");
  REQUIRE(empty.has_value());
  CHECK(empty->empty() && !newest_release(*empty));
  // One release alone, and values of other types where texts are expected.
  const Result<std::vector<Release>> one = parse_releases("{\"tag_name\":\"neo-t4\",\"name\":null,\"body\":7,\"draft\":false}");
  REQUIRE(one.has_value() && one->size() == 1);
  CHECK((*one)[0].tag == "neo-t4" && (*one)[0].title.empty() && (*one)[0].notes.empty());
  // Deep nesting is refused, not followed.
  CHECK(!parse_releases(std::string(5000, '[')).has_value());
}

TEST(launcher_advice_from_the_checks_file) {
  const std::string text = test::fixture("recommended-settings.txt");
  REQUIRE(!text.empty());
  const Result<PcReport> report = report_of_file(text);
  REQUIRE(report.has_value());
  REQUIRE(report->facts.size() == 7);
  CHECK(report->facts[0].first == "card" && report->facts[0].second.starts_with("NVIDIA GeForce RTX 3060 Ti (NVIDIA), 8 GB"));
  CHECK(report->facts[3].first == "game folder" && report->facts[3].second == "on an SSD");
  CHECK(report->facts[6].first == "this run");
  REQUIRE(report->notes.size() == 1);
  CHECK(report->notes[0].starts_with("16 GB of memory"));
  REQUIRE(report->items.size() == 6);
  const AdviceItem& mode = report->items[0];
  CHECK(mode.where == Where::OptionsIni && mode.key == "graphics_mode" && mode.value == "low");
  CHECK(mode.why == "a card with 8 GB: the mode for 6 to 8 GB" && mode.has.empty() && !mode.by_mode);
  const AdviceItem& threads = report->items[1];
  CHECK(threads.key == "preload_threads" && threads.value == "auto" && threads.has == "high");
  const AdviceItem& resolution = report->items[2];
  CHECK(resolution.where == Where::SettingsIni && resolution.key == "resolution" && resolution.value == "1920x1080");
  CHECK(resolution.by_mode && resolution.has == "2560x1440");
  CHECK(resolution.why == "8 GB cannot hold the targets of 2560x1440 beside the textures");
  CHECK(report->items[4].key == "texture_detail" && report->items[4].value == "1 level down");
  const AdviceItem& fix = report->items[5];
  CHECK(fix.where == Where::Fix && fix.key.empty() && fix.value == "Set the page file to 16 GB or more");
  CHECK(fix.why.starts_with("the first start commits more"));
  CHECK(recommended_mode(*report) == "low");
  CHECK(!report_of_file("some other text\n").has_value());
  // A check with nothing to change.
  const Result<PcReport> nothing = report_of_file(
      "LarpCity Neo - recommended settings for this PC\r\n\r\nSystem check\r\n  card         a card\r\n\r\n"
      "Nothing to change: the settings of this run suit this PC.\r\n");
  REQUIRE(nothing.has_value());
  CHECK(nothing->items.empty() && nothing->facts.size() == 1 && recommended_mode(*nothing).empty());
}

TEST(launcher_apply_plan_shows_the_players_values_against_the_advice) {
  const PcReport report = *report_of_file(test::fixture("recommended-settings.txt"));
  const std::string settings_text = test::fixture("settings.ini");
  // The shipped options.ini, and a settings.ini where the player set the upscaler mode.
  Ini options = Ini::parse("frame_rate = 60\npreload_threads = high\ngraphics_mode = default\n");
  Ini settings = Ini::parse(settings_text);
  settings.set("upscaler_mode", "quality");
  std::vector<Change> changes = plan_apply(report, options, settings, true, Flavor::Nvidia);
  REQUIRE(changes.size() == 5);
  CHECK(changes[0].key == "graphics_mode" && changes[0].from == "default" && changes[0].to == "low");
  CHECK(changes[0].ticked && !changes[0].yours);
  CHECK(changes[1].key == "preload_threads" && changes[1].from == "high" && changes[1].ticked);
  // The mode is applied, so what it gives by itself needs no line.
  CHECK(changes[2].key == "resolution" && changes[2].by_mode && !changes[2].ticked);
  // The player's own value is shown and kept.
  CHECK(changes[3].key == "upscaler_mode" && changes[3].from == "quality" && changes[3].to == "balanced");
  CHECK(changes[3].yours && !changes[3].ticked && changes[3].possible);
  CHECK(changes[4].key == "texture_detail" && changes[4].from == "default" && changes[4].ticked);
  CHECK(change_text(changes[3]) == "upscaler_mode: quality -> balanced");

  // A mode the player chose stays; then the mode covers nothing, and the resolution's line is offered.
  options.set("graphics_mode", "lowest");
  options.set("preload_threads", "auto");
  changes = plan_apply(report, options, settings, true, Flavor::Nvidia);
  REQUIRE(changes.size() == 4);  // preload_threads is what is recommended already: no change
  CHECK(changes[0].key == "graphics_mode" && changes[0].yours && !changes[0].ticked && changes[0].from == "lowest");
  CHECK(changes[1].key == "resolution" && !changes[1].by_mode && changes[1].ticked);

  // Without a settings.ini its lines cannot be applied, and say so.
  changes = plan_apply(report, Ini::parse(""), Ini(), false, Flavor::Nvidia);
  REQUIRE(changes.size() == 5);
  CHECK(changes[0].ticked && changes[1].ticked);
  for (usize i = 2; i < 5; ++i) CHECK(!changes[i].possible && !changes[i].ticked && !changes[i].blocked.empty());

  // A key or value the package's launchers do not take is never written.
  PcReport odd;
  odd.items.push_back({Where::OptionsIni, "cores", "ccd", "why", "", false});
  odd.items.push_back({Where::OptionsIni, "frame_rate", "120", "why", "", false});
  odd.items.push_back({Where::SettingsIni, "no_such_key", "1", "why", "", false});
  changes = plan_apply(odd, options, settings, true, Flavor::Nvidia);
  REQUIRE(changes.size() == 3);
  for (const Change& c : changes) CHECK(!c.possible && !c.ticked);
  // The AMD package's script takes both.
  changes = plan_apply(odd, Ini(), settings, true, Flavor::Amd);
  CHECK(changes[0].possible && changes[1].possible);
}

TEST(launcher_apply_changes_only_the_ticked_lines) {
  const PcReport report = *report_of_file(test::fixture("recommended-settings.txt"));
  const std::string options_text = "; mine\r\nframe_rate = 60\r\npreload_threads = high ; shipped\r\ngraphics_mode = default\r\n";
  const std::string settings_text = test::fixture("settings.ini");
  Ini options = Ini::parse(options_text);
  Ini settings = Ini::parse(settings_text);
  std::vector<Change> changes = plan_apply(report, options, settings, true, Flavor::Nvidia);
  // The player unticks one and ticks the one the mode covers.
  REQUIRE(changes.size() == 5);
  changes[1].ticked = false;
  changes[2].ticked = true;
  apply_to(changes, options, settings);
  CHECK(options.text() == "; mine\r\nframe_rate = 60\r\npreload_threads = high ; shipped\r\ngraphics_mode = low\r\n");
  const std::vector<std::string_view> before = lines_of(settings_text);
  const std::string after_text = settings.text();
  const std::vector<std::string_view> after = lines_of(after_text);
  REQUIRE(before.size() == after.size());
  std::vector<std::string> differing;
  for (usize i = 0; i < before.size(); ++i)
    if (before[i] != after[i]) differing.emplace_back(after[i]);
  CHECK(differing == (std::vector<std::string>{"resolution = 1920x1080", "upscaler_mode = balanced", "texture_detail = 1 level down"}));
  // Applied once more, there is nothing left to do.
  CHECK(plan_apply(report, options, settings, true, Flavor::Nvidia).size() == 1);
}
