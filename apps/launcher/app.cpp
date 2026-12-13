#include "app.h"

#include <windows.h>

#include <algorithm>
#include <cstdlib>
#include <format>
#include <thread>

namespace larp::launcher {

Path settings_path(const Path& root) { return root / L"data" / L"7952987A" / L"settings.ini"; }

namespace {

using ui::Item;
using ui::Kind;
using ui::Tone;

// Another program may have changed the file since this page opened. Only a missing
// file can start from a template. Preserve an existing file if the read fails.
Result<Ini> ini_for_edit(const Path& file, std::string_view initial) {
  if (GetFileAttributesW(file.c_str()) == INVALID_FILE_ATTRIBUTES && GetLastError() == ERROR_FILE_NOT_FOUND)
    return Ini::parse(initial);
  const Result<std::string> text = read_file(file);
  if (!text) return fail(text.error());
  return Ini::parse(*text);
}

Result<void> save_edit(const Path& file, const Ini& ini, bool& backed_up) {
  if (!backed_up) {
    if (Result<void> saved = backup_file(file); !saved) return saved;
    backed_up = true;
  }
  return write_file(file, ini.text());
}

// Adds a page's items one after another.
struct Build {
  std::vector<Item>& out;

  Item& add(Kind kind, std::string_view words) {
    Item item;
    item.kind = kind;
    item.text = wide(words);
    out.push_back(std::move(item));
    return out.back();
  }
  void heading(std::string_view words) { add(Kind::Heading, words); }
  void group(std::string_view words) { add(Kind::Group, words); }
  void text(std::string_view words) { add(Kind::Text, words); }
  void dim(std::string_view words) { add(Kind::Dim, words); }
  void mono(std::string_view words, bool localize = false) { add(Kind::Mono, words).localize = localize; }
  void banner(std::string_view words, Tone tone) { add(Kind::Banner, words).tone = tone; }
  void fact(std::string_view label, std::string_view value) { add(Kind::Fact, label).note = wide(value); }
  Item& button(std::string_view id, std::string_view words, bool enabled = true, bool primary = false) {
    Item& item = add(Kind::Button, words);
    item.id = std::string(id);
    item.enabled = enabled;
    item.primary = primary;
    return item;
  }
  Item& pick(Kind kind, std::string_view id, std::string_view label, const std::vector<std::string>& options,
             int selected, std::string_view note, bool enabled = true) {
    Item& item = add(kind, label);
    item.id = std::string(id);
    for (const std::string& option : options) item.options.push_back(wide(option));
    item.selected = selected;
    item.note = wide(note);
    item.enabled = enabled;
    return item;
  }
  Item& check(std::string_view id, std::string_view words, bool on, std::string_view note = {}, bool enabled = true) {
    Item& item = add(Kind::Check, words);
    item.id = std::string(id);
    item.on = on;
    item.note = wide(note);
    item.enabled = enabled;
    return item;
  }
};

int index_in(const std::vector<std::string>& values, std::string_view value) {
  for (usize i = 0; i < values.size(); ++i)
    if (same_text(values[i], value)) return static_cast<int>(i);
  return -1;
}

std::string option_of(const State& s, std::string_view key) {
  const auto at = s.options.find(key);
  return at == s.options.end() ? std::string() : at->second;
}

std::string exit_text(u32 code) {
  return code < 0x10000 ? std::format("{}", code) : std::format("0x{:08X}", code);
}

std::string_view exit_detail(const RunEnd& end) noexcept {
  if (!end.crash_line.empty()) return end.crash_line;
  if (!end.crash_file.empty()) return "Open the crash report for details.";
  // The GPU layer uses EXIT_UNSUPPORTED_GPU for missing shader capabilities and ray tracing.
  if (end.exit_code == 78)
    return "The selected GPU did not report a required feature. Search logs\\play.log for \"unsupported GPU\".";
  return "No crash file was saved. See logs\\play.log.";
}

// The values a key of options.ini is offered with: the script's own, and the file's value when it is another.
std::vector<std::string> option_values(const State& s, const OptionKey& key) {
  std::vector<std::string> values;
  for (const std::string_view v : key.values) values.emplace_back(v);
  if (key.key == "stream_budget") values = {"default", "1500", "2000", "2500", "3000", "3500"};
  const std::string has = option_of(s, key.key);
  if (!has.empty() && index_in(values, has) < 0) values.push_back(has);
  return values;
}

void option_row(Build& b, const State& s, std::string_view key, std::string_view label, std::string_view note,
                Kind kind = Kind::Choice) {
  for (const OptionKey& k : option_keys(s.flavor)) {
    if (k.key != key) continue;
    const std::vector<std::string> values = option_values(s, k);
    if (values.empty()) return;
    std::vector<std::string> shown = values;
    if (key == "stream_budget")
      for (std::string& v : shown)
        if (v != "default") v += " MB";
    b.pick(kind, std::format("opt:{}", key), label, shown, index_in(values, option_of(s, key)), note,
           s.options_error.empty());
  }
}

void page_play(Build& b, const State& s, const Result<LaunchPlan>& plan) {
  // At the top: what starts, and the one large button that starts it.
  static constexpr std::string_view kInputNames[] = {"Automatic input", "Gamepad", "Keyboard + mouse"};
  const std::string mode = option_of(s, "graphics_mode");
  Item& hero = b.add(Kind::Hero, s.run == Run::Running ? "The game is running"
                                 : plan.has_value()    ? "Ready to play"
                                                       : "Not ready to play");
  hero.note = wide(s.game_dir ? std::format("Game folder: {}", utf8(*s.game_dir))
                              : std::string("Choose the game folder below first."));
  hero.options = {wide(s.flavor != Flavor::Nvidia ? "AMD build" : "NVIDIA build"),
                  wide(s.console == Console::SeriesS ? "Series S" : "Series X"),
                  wide(std::format("Graphics mode: {}", mode.empty() ? std::string("default") : mode)),
                  wide(kInputNames[static_cast<usize>(s.input)])};
  b.button("play:go", s.run == Run::Running ? "Running…" : "Play", plan.has_value() && s.run != Run::Running, true)
      .big = true;
  if (!plan && s.run != Run::Running) b.banner(plan.error(), Tone::Warn);
  if (!s.choices_error.empty()) b.banner(s.choices_error, Tone::Warn);
  switch (s.run) {
    case Run::Idle: break;
    case Run::Running:
      b.banner(std::format("Running since {}{}. The log is logs\\play.log.", s.run_since,
                           s.pid != 0 ? std::format(" (process {})", s.pid) : std::string()),
               Tone::Good);
      break;
    case Run::Failed: b.banner(std::format("The game was not started: {}", s.run_error), Tone::Warn); break;
    case Run::Ended:
      if (s.end.exit_code == 0) {
        b.banner("The game ended normally (exit code 0).", Tone::Plain);
        break;
      }
      b.banner(std::format("The game ended with exit code {}.\n{}", exit_text(s.end.exit_code), exit_detail(s.end)),
               Tone::Warn);
      b.button("crash:open", "Open crash report", !s.end.crash_file.empty());
      if (s.can_zip)
        b.button("logs:zip", s.zip == Busy::Yes ? "Zipping…" : "Zip logs for a report", s.zip != Busy::Yes);
      b.button("logs:open", "Open logs folder");
      if (!s.zip_text.empty()) b.mono(s.zip_text);
      break;
  }
  // Where the game is: right under the Play button, so that a first start asks for it before anything else.
  b.group("Game folder");
  if (s.game_dir) b.fact("Folder", utf8(*s.game_dir));
  else if (s.title)
    b.text(std::format("Not chosen yet. Choose the folder your copy of the game is in, the one with {} in it. It "
                       "is kept in game-dir.txt in this folder, which series-x.cmd and series-s.cmd read too.",
                       utf8(s.title->program)));
  if (!s.folder_said.empty()) b.banner(s.folder_said, s.folder_failed ? Tone::Warn : Tone::Good);
  b.button("play:folder", s.game_dir ? "Choose another game folder…" : "Choose game folder…", s.run != Run::Running,
           !s.game_dir);
  // The system check's advice, in a card.
  if (s.report) {
    const std::string recommended = recommended_mode(*s.report);
    int changes = 0;
    for (const Change& c : plan_apply(*s.report, s.options_ini, s.settings_ini, s.have_settings, s.flavor))
      if (c.possible) ++changes;
    Item& card = b.add(Kind::Card, recommended.empty() ? "The system check: this PC suits the game's own mode"
                                                       : std::format("The system check recommends graphics mode {}",
                                                                     recommended));
    card.note = wide(changes == 0 ? std::string("Nothing to change: the settings suit this PC.")
                                  : std::format("{} recommended change{} for this PC. Nothing is applied until you "
                                                "confirm it on This PC.",
                                                changes, changes == 1 ? "" : "s"));
    card.tone = changes == 0 ? Tone::Good : Tone::Plain;
  } else {
    b.add(Kind::Card, "No system check yet").note = wide(s.report_note);
  }
  b.button("play:pc", "Open This PC");

  b.group("Options");
  b.pick(Kind::Segments, "play:console", "Console the game sees", {"Series X", "Series S"},
         s.console == Console::SeriesS ? 1 : 0,
         "Series S renders less and is the one for cards with 6 to 12 GB of memory.");
  static constexpr std::string_view kInputNotes[] = {
      "Automatic, as series-x.cmd and series-s.cmd: a connected pad is used, else keyboard and mouse.",
      "Pad only. The mouse pointer stays free.",
      "Keyboard and mouse, with key caps as prompts, the direct mouse camera and keyboard driving. Your own keys: "
      "controls.ini in this folder."};
  b.pick(Kind::Segments, "play:input", "Input", {"Automatic", "Gamepad", "Keyboard + mouse"},
         static_cast<int>(s.input), kInputNotes[static_cast<usize>(s.input)]);
  b.check("play:intro", "Keep the game's intro video", s.intro);
  b.dim("Play starts bin\\larp.exe exactly as series-x.cmd and series-s.cmd do: the same options.ini, the same "
        "variables, the same log (logs\\play.log). Those launchers keep working without this program.");
}

std::string_view where_name(Where where) {
  switch (where) {
    case Where::OptionsIni: return "options.ini";
    case Where::SettingsIni: return "settings.ini";
    case Where::Fix: return "In Windows";
  }
  return {};
}

void page_this_pc(Build& b, const State& s) {
  b.heading("This PC");
  if (!s.applied.empty()) b.banner(s.applied, Tone::Good);
  bool any_change = false;
  if (s.report) {
    b.dim(s.report->source);
    for (const auto& [label, value] : s.report->facts) b.fact(label, value);
    for (const std::string& note : s.report->notes) b.fact("note", note);
    b.group("Recommended for this PC");
    const std::vector<Change> changes =
        plan_apply(*s.report, s.options_ini, s.settings_ini, s.have_settings, s.flavor);
    if (s.report->items.empty()) b.text("Nothing to change: the settings suit this PC.");
    for (const AdviceItem& item : s.report->items) {
      if (item.where == Where::Fix) {
        b.fact(where_name(item.where), item.why.empty() ? item.value : std::format("{}: {}.", item.value, item.why));
        continue;
      }
      // What the file has now, against the recommended value.
      std::string yours = "you have it";
      for (const Change& c : changes) {
        if (c.where != item.where || c.key != item.key) continue;
        yours = !c.possible ? c.blocked
                : c.yours   ? std::format("you chose {}", c.from)
                            : std::format("now {}", c.from);
        any_change = any_change || c.possible;
      }
      b.fact(where_name(item.where),
             std::format("{} = {}  ({})\n{}.{}", item.key, item.value, yours, item.why,
                         item.by_mode ? " The graphics mode gives this by itself." : ""));
    }
    b.button("apply:open", "Apply recommended…", any_change && s.run != Run::Running);
    if (live_check_built())
      b.button("pc:check", s.live == Busy::Yes ? "Checking…" : "Check this PC now", s.live != Busy::Yes);
    b.dim("Nothing is written until you confirm: the exact lines are shown first, a value you chose stays unless "
          "you tick it, and a copy of each file is kept (options.ini.bak, settings.ini.bak).");
  } else {
    b.banner(s.report_note, Tone::Plain);
    if (live_check_built())
      b.button("pc:check", s.live == Busy::Yes ? "Checking…" : "Check this PC now", s.live != Busy::Yes);
  }

  b.group("Graphics mode");
  if (!s.options_error.empty()) b.banner(s.options_error, Tone::Warn);
  if (!s.edit_error.empty()) b.banner(s.edit_error, Tone::Warn);
  const std::string recommended = s.report ? recommended_mode(*s.report) : std::string();
  option_row(b, s, "graphics_mode", "Graphics mode",
             std::format("For older and weaker cards. Recommended for 8 GB or less: low for 6 to 8 GB, lowest for 4 GB.{} "
                         "A mode only fills in what you have not chosen yourself.",
                         recommended.empty() ? std::string() : std::format(" For this PC: {}.", recommended)),
             Kind::Segments);
  option_row(b, s, "preload_threads", "Threads that compile pipelines",
             "high: three quarters of the processor's threads, at most 24. auto: the program's own count, fewer on a "
             "PC with 32 GB of memory or less; use it if the first start runs out of memory.",
             Kind::Segments);
  b.dim("Both are lines of options.ini. A change is written at once, keeps the file's comments, and the file as it "
        "was is kept as options.ini.bak.");
}

void page_settings(Build& b, const State& s) {
  b.heading("Settings");
  const bool running = s.run == Run::Running;
  if (!s.options_error.empty()) b.banner(s.options_error, Tone::Warn);
  if (!s.edit_error.empty()) b.banner(s.edit_error, Tone::Warn);
  b.group("At start (options.ini)");
  option_row(b, s, "frame_rate", "Frame-rate cap",
             "Frames a second the game aims for. It wins over the cap in settings.ini and in the game's menu.");
  option_row(b, s, "stream_budget", "Budget for streamed textures",
             "For a card whose memory fills: the game drops texture detail to fit. default is the game's own.");
  if (s.flavor == Flavor::Amd) {
    option_row(b, s, "heap_first_lane", "heap_first_lane", "The \"device removed\" fix in pixel shaders. default: by the card.");
    option_row(b, s, "coherent_views", "coherent_views", "The fix for tearing mouths. default: by the card.");
    option_row(b, s, "no_live_quads", "no_live_quads", "Discarded pixels leave at the discard. default: by the card.");
    option_row(b, s, "cores", "Where the game's threads run", "default is fast; ccd binds the game to the first CCD.");
  }
  if (!s.have_settings) {
    b.group("The title's settings (settings.ini)");
    b.banner("There is no settings.ini yet. The first start of the game writes it; its settings are then offered "
             "here, with the values the file itself lists.",
             Tone::Plain);
  } else {
    if (running)
      b.banner("The game is running and writes settings.ini from its own menu (F10). Change settings there, or here "
               "after it has ended.",
               Tone::Plain);
    std::string_view group;
    for (const CommonKey& common : common_keys()) {
      const SettingDef* def = nullptr;
      for (const SettingDef& d : s.defs)
        if (d.key == common.key) def = &d;
      if (def == nullptr) continue;
      if (common.group != group) {
        group = common.group;
        b.group(group);
      }
      std::vector<std::string> shown = def->values;
      if (def->key == "resolution") {
        for (std::string& v : shown) {
          const std::string note = resolution_note(v, s.modes, s.mode_now);
          if (!note.empty()) v += std::format("  –  {}", note);
        }
      }
      int selected = index_in(def->values, def->value);
      if (selected < 0) {
        shown.push_back(std::format("{} (not a listed value)", def->value));
        selected = static_cast<int>(shown.size()) - 1;
      }
      std::string note = def->about;
      if (def->key == "frame_rate" && option_of(s, "frame_rate") != "60")
        note += std::format(" options.ini's cap ({}) wins over this one.", option_of(s, "frame_rate"));
      else if (def->key == "frame_rate" && option_of(s, "graphics_mode") == "default")
        note += " options.ini's cap (60) wins over this one.";
      b.pick(Kind::Choice, std::format("set:{}", def->key),
             def->at_start ? std::format("{} (next start)", def->label) : def->label, shown, selected, note, !running);
    }
    b.dim("(next start): takes effect when the game is started again; the rest at once. Every other key and every "
          "comment of settings.ini is kept, and the file as it was stays as settings.ini.bak.");
  }
  b.button("set:open", "Open settings.ini", s.have_settings);
  b.button("opt:open", "Open options.ini", s.have_options);
}

void page_tools(Build& b, const State& s) {
  b.heading("Tools");
  b.group("Copy from a regular LarpCity install");
  b.text(s.cache_reusable
             ? "Copies your game folder setting, saves, settings and shader cache from a Larp folder into this one."
             : "Copies your game folder setting, saves and settings from a Larp folder into this one. This build "
               "cannot reuse a copied shader cache, so none is copied.");
  b.dim("The Larp folder is only read: nothing in it is moved, changed or deleted. You see what will be copied "
        "before anything is.");
  b.button("copy:pick", s.copy == Busy::Yes ? "Working…" : "Choose the Larp folder…",
           s.copy != Busy::Yes && s.run != Run::Running);
  if (!s.copy_said.empty()) {
    std::string lines;
    for (const std::string& line : s.copy_said) lines += (lines.empty() ? "" : "\n") + line;
    b.banner(lines, s.copy == Busy::Failed ? Tone::Warn : Tone::Good);
  }

  const bool asking = s.commands == Busy::Yes || s.commands == Busy::No;
  b.group("NVIDIA shader heap");
  b.text("The driver's shader cache size for larp.exe. Too small a size can end the game with a lost device.");
  if (s.can_nv) {
    b.mono(s.nv == Busy::Yes ? std::string("asking larp.exe …")
                             : s.nv_text.empty() ? std::string("not asked yet") : s.nv_text);
    b.pick(Kind::Segments, "nv:size", "Size to set", {"1024 MiB", "2048 MiB"}, s.nv_size,
           "1024 MiB for cards with 8 to 10 GB, 2048 MiB for 12 GB or more.");
    b.button("nv:set", "Set it (asks for administrator)…", s.nv != Busy::Yes && s.have_program);
    b.button("nv:refresh", "Show the size now", s.nv != Busy::Yes && s.have_program);
    b.dim("Setting it runs \"larp.exe nv-profile --mb <size>\" as administrator, once, when you press the button. "
          "Nothing else the launcher does asks for administrator rights.");
  } else {
    b.banner(asking && s.have_program
                 ? "Asking larp.exe which tools it has …"
                 : "Not in this build: its larp.exe has no nv-profile command yet. A later test brings it; nothing "
                   "is missing from your install.",
             Tone::Plain);
  }

  b.group("Folders, logs and reports");
  b.button("logs:open", "Open logs folder");
  b.button("mods:open", "Open mods folder");
  if (s.can_zip)
    b.button("logs:zip", s.zip == Busy::Yes ? "Zipping…" : "Zip logs for a bug report",
             s.zip != Busy::Yes && s.have_program);
  b.button("logs:issue", "Open the issue page");
  if (!s.zip_text.empty()) b.mono(s.zip_text);
  if (s.can_zip)
    b.dim("The zip is made by larp.exe (zip-logs), which takes your user folder's name out of the texts. Look into "
          "it before you attach it. The issue page opens in your browser; the launcher sends nothing itself.");
  else
    b.dim(asking && s.have_program
              ? "The issue page opens in your browser; the launcher sends nothing itself."
              : "This build's larp.exe has no zip-logs command yet: attach logs\\play.log and the newest "
                "logs\\crash-*.txt yourself. The issue page opens in your browser; the launcher sends nothing itself.");
}

void page_updates(Build& b, const State& s) {
  b.heading("Updates");
  b.fact("Installed", std::format("{} ({})", s.build.empty() ? std::string("unknown build") : s.build,
                                  s.flavor != Flavor::Nvidia ? "Windows AMD" : "Windows NVIDIA"));
  b.text("The launcher never looks for updates by itself and never downloads or installs anything.");
  b.dim("The button makes one request to api.github.com for the public list of LarpCity Neo releases. It sends the "
        "name \"LarpNeo-Launcher\" and nothing about you, this PC or your game.");
  b.button("update:check", s.check == Busy::Yes ? "Checking…" : "Check for a new Neo test", s.check != Busy::Yes,
           true);
  if (s.check == Busy::Failed) b.banner(s.check_error, Tone::Warn);
  if (s.check == Busy::Done && !s.newest) b.banner("The list has no release yet.", Tone::Plain);
  if (s.check == Busy::Done && s.newest) {
    const Release& r = *s.newest;
    const Newer newer = is_newer(r, s.build);
    b.banner(std::format("Newest: {}{}{}\n{}", r.tag, r.title.empty() || r.title == r.tag ? "" : " – " + r.title,
                         r.published.empty() ? std::string() : std::format(" (published {})", r.published),
                         newer == Newer::Yes  ? "That is newer than this build."
                         : newer == Newer::No ? "You have the newest test."
                                              : "Compare it with the build named above."),
             newer == Newer::Yes ? Tone::Good : Tone::Plain);
    b.button("update:open", "Open the release page");
    if (!r.notes.empty()) {
      // The start of the notes; the page has the rest.
      std::string notes;
      int lines = 0;
      for (const std::string_view line : lines_of(r.notes)) {
        if (++lines > 28 || notes.size() > 2400) {
          notes += "\n…";
          break;
        }
        notes += (notes.empty() ? "" : "\n") + std::string(line);
      }
      b.mono(notes);
    }
  }
}

ui::Sheet sheet_apply(const State& s) {
  ui::Sheet sheet;
  sheet.title = L"Apply recommended settings";
  Build b{sheet.items};
  b.text("These lines are written when you press Apply. Nothing else in the two files changes; each file is first "
         "copied to <name>.bak.");
  bool any = false;
  for (usize i = 0; i < s.changes.size(); ++i) {
    const Change& c = s.changes[i];
    std::string note = c.why;
    if (!c.possible) note = std::format("Cannot be applied: {}.", c.blocked);
    else if (c.yours) note = std::format("You chose {} yourself; tick it to replace it. {}", c.from, c.why);
    else if (c.by_mode) note = std::format("The graphics mode gives this by itself; no line is needed. {}", c.why);
    b.check(std::format("chg:{}", i), std::format("{}   {}", where_name(c.where), change_text(c)), c.ticked, note,
            c.possible);
    any = any || (c.ticked && c.possible);
  }
  b.add(Kind::Gap, {});
  b.button("apply:go", "Apply", any, true);
  b.button("sheet:cancel", "Cancel");
  return sheet;
}

ui::Sheet sheet_copy(const State& s) {
  ui::Sheet sheet;
  sheet.title = L"Copy from a regular LarpCity install";
  Build b{sheet.items};
  b.fact("From", utf8(s.copy_from));
  b.fact("To", utf8(s.root));
  if (!s.copy_plan.error.empty()) b.banner(s.copy_plan.error, Tone::Warn);
  if (!s.copy_plan.lines.empty()) {
    std::string lines;
    for (const std::string& line : s.copy_plan.lines) lines += (lines.empty() ? "" : "\n") + line;
    b.mono(lines, true);  // the launcher's copy preview, not external tool output
  } else if (s.copy_plan.error.empty()) {
    b.text("There is nothing to copy from that folder.");
  }
  if (s.cache_reusable && (s.copy_facts.has_shaders || s.copy_facts.has_pipelines))
    b.check("copy:cache",
            std::format("Copy the shader cache ({})",
                        size_text(s.copy_facts.shaders_bytes + s.copy_facts.pipelines_bytes)),
            s.copy_with_cache, "Without it the first start builds the cache once, which can take 30 to 60 minutes.");
  if (s.copy_plan.error.empty() && s.copy_facts.has_data && !s.copy_facts.here_data_empty)
    b.check("copy:data", "Replace this folder's saves and settings with the Larp folder's", s.copy_replace_data,
            "This folder has data of its own (the game was started here). It is not deleted: data\\ is renamed to "
            "data-before-copy\\ first.");
  b.dim("The Larp folder is only read.");
  const bool anything = s.copy_plan.game_dir || s.copy_plan.data || s.copy_plan.controls || !s.copy_plan.cache_parts.empty();
  b.button("copy:go", "Copy", s.copy_plan.error.empty() && anything, true);
  b.button("sheet:cancel", "Cancel");
  return sheet;
}

}  // namespace

App::App(Path root, Post post) : post_(std::move(post)) { s.root = std::move(root); }

void App::load() {
  const Path& root = s.root;
  const auto text_of = [](const Path& file) -> std::optional<std::string> {
    if (!is_file(file)) return std::nullopt;
    Result<std::string> text = read_file(file);
    if (!text) return std::nullopt;
    return std::move(*text);
  };
  const std::string build_txt = text_of(root / L"BUILD.txt").value_or(std::string());
  s.build = build_name_of(build_txt);
  s.have_program = is_file(root / L"bin" / L"larp.exe");
  s.package_error =
      package_mismatch(build_txt, text_of(root / L"bin" / L"package.txt").value_or(std::string())).value_or(std::string());

  const std::optional<std::string> options = text_of(root / L"options.ini");
  s.have_options = options.has_value();
  s.options_ini = Ini::parse(options.value_or(std::string()));
  s.flavor = flavor_of(build_txt, s.options_ini);
  s.options_error.clear();
  s.options_warnings.clear();
  if (Result<Options> read = read_options(s.options_ini, s.flavor, &s.options_warnings)) {
    s.options = std::move(*read);
  } else {
    s.options_error = read.error() + ". Open options.ini and correct the line; series-x.cmd would stop at it too.";
    s.options = *read_options(Ini(), s.flavor);
  }

  s.title.reset();
  s.title_error = "bin\\launch.ps1 is not in this folder; Play takes the game's program name from it.";
  if (const std::optional<std::string> script = text_of(root / L"bin" / L"launch.ps1")) {
    if (Result<TitleFacts> facts = title_facts(*script)) s.title = std::move(*facts);
    else s.title_error = facts.error();
  }
  s.game_dir.reset();
  if (const std::optional<std::string> dir = text_of(root / L"game-dir.txt")) s.game_dir = game_dir_of(*dir);
  s.have_title = s.title && s.game_dir && is_file(*s.game_dir / s.title->program);

  if (const std::optional<std::string> own = text_of(root / L"launcher.ini")) {
    const Ini ini = Ini::parse(*own);
    if (const auto v = ini.get("console"))
      if (const auto c = console_of(*v)) s.console = *c;
    if (const auto v = ini.get("input"))
      if (const auto i = input_of(*v)) s.input = *i;
    if (const auto v = ini.get("intro")) s.intro = same_text(*v, "on");
  }

  const std::optional<std::string> settings = text_of(settings_path(root));
  s.have_settings = settings.has_value();
  s.settings_ini = Ini::parse(settings.value_or(std::string()));
  s.defs = setting_defs(s.settings_ini);

  s.cache_reusable = cache_reusable_of(text_of(root / L"bin" / L"copy-from-larp.ps1").value_or(std::string()));

  // A check asked of the PC in this session stays; else what the last start of the game wrote.
  if (s.live != Busy::Done) {
    s.report.reset();
    const Path file = root / L"recommended-settings.txt";
    s.report_note = "No system check yet. larp.exe checks this PC at each start of the game and writes what it "
                    "recommends to recommended-settings.txt in this folder; start the game once and the result is "
                    "shown here.";
    if (const std::optional<std::string> text = text_of(file)) {
      if (Result<PcReport> report = report_of_file(*text)) {
        report->source = std::format("From recommended-settings.txt, written by larp.exe at the start of {}.",
                                     file_time_text(file));
        s.report = std::move(*report);
      } else {
        s.report_note = report.error() + ".";
      }
    }
  }
}

Result<LaunchPlan> App::plan() const {
  if (!s.have_program) return fail("bin\\larp.exe is not in this folder: put the launcher into the LarpNeo folder.");
  if (!s.package_error.empty()) return fail(s.package_error);
  if (!s.title) return fail(s.title_error);
  if (!s.options_error.empty()) return fail(s.options_error);
  if (!s.game_dir) return fail("No game folder yet: choose the folder your copy of the game is in.");
  if (!s.have_title)
    return fail(std::format("The game's program ({}) is not in {}. Choose the game folder again.",
                            utf8(s.title->program), utf8(*s.game_dir)));
  LaunchRequest request;
  request.root = s.root;
  request.title = *s.game_dir / s.title->program;
  request.console = s.console;
  request.input = s.input;
  request.intro = s.intro;
  request.flavor = s.flavor;
  request.options = s.options;
  request.skip_intro = s.title->skip_intro;
  return plan_launch(request);
}

Result<RunEnd> App::play_and_wait() {
  Result<LaunchPlan> p = plan();
  if (!p) return std::unexpected(p.error());
  return run_game(*p, {});
}

ui::View App::view() const {
  ui::View v;
  v.brand = L"LarpCity Neo";
  v.brand_note = wide(std::format("{}{}", s.build.empty() ? std::string("C++ edition") : s.build,
                                  s.flavor != Flavor::Nvidia ? " · AMD" : " · NVIDIA"));
  v.nav = {L"Play", L"This PC", L"Settings", L"Tools", L"Updates"};
  v.page = static_cast<int>(s.page);
  Build b{v.items};
  switch (s.page) {
    case Page::Play: page_play(b, s, plan()); break;
    case Page::ThisPc: page_this_pc(b, s); break;
    case Page::Settings: page_settings(b, s); break;
    case Page::Tools: page_tools(b, s); break;
    case Page::Updates: page_updates(b, s); break;
  }
  if (s.sheet == SheetKind::Apply) v.sheet = sheet_apply(s);
  else if (s.sheet == SheetKind::Copy) v.sheet = sheet_copy(s);
  return v;
}

void App::background(std::function<std::function<void(App&)>()> work) {
  std::thread([post = post_, work = std::move(work)] {
    std::function<void(App&)> done = work();
    if (post && done) post(std::move(done));
  }).detach();
}

std::map<std::wstring, std::wstring> App::tool_env() const {
  return {{L"LARP_CACHE_DIR", (s.root / L"cache").native()}, {L"LARP_DATA_DIR", (s.root / L"data").native()}};
}

void App::save_choices() {
  const Path file = s.root / L"launcher.ini";
  s.choices_error.clear();
  Result<Ini> ini = ini_for_edit(file, "; LarpCity Neo's launcher: what the Play page was last set to. Safe to delete.\r\n");
  if (!ini) {
    s.choices_error = "Play choices were not saved. " + ini.error();
    return;
  }
  ini->put("console", name(s.console));
  ini->put("input", name(s.input));
  ini->put("intro", s.intro ? "on" : "off");
  if (Result<void> done = write_file(file, ini->text()); !done)
    s.choices_error = "Play choices were not saved. " + done.error();
}

void App::set_option(std::string_view key, std::string_view value) {
  if (!option_valid(s.flavor, key, value)) return;
  const Path file = s.root / L"options.ini";
  Result<Ini> ini = ini_for_edit(file, "");
  if (!ini) {
    s.edit_error = ini.error();
    return;
  }
  ini->put(key, value);
  if (Result<void> done = save_edit(file, *ini, options_saved_); !done) {
    s.edit_error = done.error();
    return;
  }
  s.edit_error.clear();
  load();
}

void App::set_setting(std::string_view key, std::string_view value) {
  if (s.run == Run::Running) return;
  const Path file = settings_path(s.root);
  Result<std::string> text = read_file(file);
  if (!text) {
    s.edit_error = text.error();
    return;
  }
  Ini ini = Ini::parse(*text);
  // The list the file itself gives for the key decides, as it is now.
  bool valid = false;
  for (const SettingDef& def : setting_defs(ini)) valid = valid || (def.key == key && setting_valid(def, value));
  if (!valid || !ini.set(key, value)) {
    s.edit_error = "The choices in settings.ini have changed. Check the updated list and try again.";
    load();
    return;
  }
  if (Result<void> done = save_edit(file, ini, settings_saved_); !done) {
    s.edit_error = done.error();
    return;
  }
  s.edit_error.clear();
  load();
}

void App::choose_game_folder() {
  if (!s.title) {
    s.folder_failed = true;
    s.folder_said = s.title_error;
    return;
  }
  const std::optional<Path> picked =
      pick_folder(window, L"The folder of your copy of the game (the one with " + s.title->program + L" in it)");
  if (!picked) return;
  (void)use_game_folder(*picked);
}

Result<Path> App::use_game_folder(const Path& picked) {
  const auto refused = [this](std::string why) -> Result<Path> {
    s.folder_failed = true;
    s.folder_said = why;
    return fail(std::move(why));
  };
  if (!s.title) return refused(s.title_error);
  const std::wstring& program = s.title->program;
  // The folder picked, or the one meant when the picker was left a level off (a folder inside the game's, or
  // the one above it).
  const std::optional<Path> found = find_folder_with(picked, program, 2);
  if (!found)
    return refused(std::format("{} is not in {}, above it or in the folders in it. The game folder was left as it "
                               "was: choose the folder that has {} in it.",
                               utf8(program), utf8(picked), utf8(program)));
  // As configure.cmd writes it: the folder on the first line, UTF-8.
  if (Result<void> done = write_file(s.root / L"game-dir.txt", "\xEF\xBB\xBF" + utf8(*found) + "\r\n"); !done)
    return refused(std::format("The game folder could not be kept: {}.", done.error()));
  load();
  // As Play and the package's launchers will read it.
  if (!s.game_dir || *s.game_dir != *found || !s.have_title)
    return refused(std::format("game-dir.txt was written but does not read back as {}.", utf8(*found)));
  s.folder_failed = false;
  s.folder_said = std::format("Game folder set: {}.", utf8(*found));
  if (s.run == Run::Failed) s.run = Run::Idle;
  return *found;
}

void App::start_game() {
  if (s.run == Run::Running) return;
  Result<LaunchPlan> p = plan();
  if (!p) {
    s.run = Run::Failed;
    s.run_error = p.error();
    return;
  }
  s.run = Run::Running;
  s.pid = 0;
  s.run_since = clock_text();
  s.end = {};
  s.zip_text.clear();
  s.zip = Busy::No;
  background([launch = std::move(*p), post = post_]() -> std::function<void(App&)> {
    Result<RunEnd> end = run_game(launch, [post](u32 pid) {
      if (post) post([pid](App& app) { app.s.pid = pid; });
    });
    return [end = std::move(end)](App& app) {
      if (end) {
        app.s.run = Run::Ended;
        app.s.end = *end;
      } else {
        app.s.run = Run::Failed;
        app.s.run_error = end.error();
      }
      // The run wrote settings.ini and recommended-settings.txt.
      app.load();
    };
  });
}

void App::start_live_check() {
  if (!live_check_built() || s.live == Busy::Yes) return;
  s.live = Busy::Yes;
  background([game = s.game_dir.value_or(s.root), options = s.options, settings = s.settings_ini,
              have = s.have_settings, series_s = s.console == Console::SeriesS,
              flavor = s.flavor]() -> std::function<void(App&)> {
    std::optional<PcReport> report = live_check(game, options, settings, have, series_s, flavor);
    return [report = std::move(report)](App& app) {
      if (report) {
        app.s.report = *report;
        app.s.live = Busy::Done;
      } else {
        app.s.live = Busy::Failed;
      }
    };
  });
}

void App::open_apply() {
  if (!s.report) return;
  // Against the files as they are now.
  load();
  if (!s.report) return;
  s.changes = plan_apply(*s.report, s.options_ini, s.settings_ini, s.have_settings, s.flavor);
  s.applied.clear();
  s.sheet = SheetKind::Apply;
}

void App::pick_copy_source() {
  const std::optional<Path> picked =
      pick_folder(window, L"Your regular Larp folder (the one with bin\\larp.exe, cache and data in it)");
  if (!picked) return;
  use_copy_source(*picked);
}

void App::use_copy_source(const Path& picked) {
  s.copy = Busy::Yes;
  s.copy_said.clear();
  background([picked, here = s.root, reusable = s.cache_reusable]() -> std::function<void(App&)> {
    const Path from = copy_source_of(picked, here);
    const CopyFacts facts = copy_facts(from, here);
    return [from, facts, reusable](App& app) {
      app.s.copy = Busy::No;
      app.s.copy_from = from;
      app.s.copy_facts = facts;
      app.s.copy_with_cache = true;
      app.s.copy_replace_data = false;
      app.s.copy_plan = plan_copy(facts, reusable, true, false);
      app.s.sheet = SheetKind::Copy;
    };
  });
}

void App::start_copy() {
  s.sheet = SheetKind::None;
  s.copy = Busy::Yes;
  s.copy_said = {"Copying …"};
  background([plan = s.copy_plan, from = s.copy_from, here = s.root]() -> std::function<void(App&)> {
    std::vector<std::string> said;
    Result<void> done = run_copy(plan, from, here, [&said](std::string line) { said.push_back(std::move(line)); });
    return [said = std::move(said), done = std::move(done)](App& app) mutable {
      app.s.copy = done ? Busy::Done : Busy::Failed;
      if (!done) said.push_back(done.error());
      else said.emplace_back("Done. Your regular Larp folder is as it was.");
      app.s.copy_said = std::move(said);
      app.load();
    };
  });
}

void App::ask_commands() {
  if (s.commands != Busy::No || !s.have_program) return;
  s.commands = Busy::Yes;
  background([exe = s.root / L"bin" / L"larp.exe", cwd = s.root, env = tool_env()]() -> std::function<void(App&)> {
    const std::vector<std::wstring> args = {L"--help"};
    Result<Said> said = run_and_read(exe, args, cwd, env, 15'000);
    return [said = std::move(said)](App& app) {
      app.s.commands = said ? Busy::Done : Busy::Failed;
      app.s.can_zip = said && help_lists(said->text, "zip-logs");
      app.s.can_nv = said && help_lists(said->text, "nv-profile");
      // The driver's setting is read when the page that shows it is open.
      if (app.s.can_nv && app.s.page == Page::Tools && !app.heap_asked_) {
        app.heap_asked_ = true;
        app.refresh_heap();
      }
    };
  });
}

void App::refresh_heap() {
  if (s.nv == Busy::Yes || !s.have_program || !s.can_nv) return;
  s.nv = Busy::Yes;
  background([exe = s.root / L"bin" / L"larp.exe", cwd = s.root, env = tool_env()]() -> std::function<void(App&)> {
    const std::vector<std::wstring> args = {L"nv-profile"};
    Result<Said> said = run_and_read(exe, args, cwd, env, 20'000);
    return [said = std::move(said)](App& app) {
      app.s.nv = said ? Busy::Done : Busy::Failed;
      app.s.nv_text = said ? std::string(trim(said->text)) : said.error();
      if (app.s.nv_text.empty()) app.s.nv_text = "larp.exe said nothing";
    };
  });
}

void App::set_heap() {
  if (s.nv == Busy::Yes || !s.have_program || !s.can_nv) return;
  s.nv = Busy::Yes;
  background([exe = s.root / L"bin" / L"larp.exe", cwd = s.root, env = tool_env(), owner = window,
              mb = s.nv_size == 0 ? L"1024" : L"2048"]() -> std::function<void(App&)> {
    const std::vector<std::wstring> set = {L"nv-profile", L"--mb", mb};
    const Result<u32> code = run_elevated(exe, set, owner);
    // What the driver's profile says afterwards, asked without the rights.
    const std::vector<std::wstring> ask = {L"nv-profile"};
    Result<Said> said = run_and_read(exe, ask, cwd, env, 20'000);
    return [code, said = std::move(said)](App& app) {
      std::string text;
      if (!code) text = code.error();
      else if (*code != 0) text = std::format("larp.exe nv-profile ended with exit code {}: nothing was set.", *code);
      else text = "Set. Start the game again for it to apply.";
      if (said && !trim(said->text).empty()) text += "\n" + std::string(trim(said->text));
      app.s.nv = code && *code == 0 ? Busy::Done : Busy::Failed;
      app.s.nv_text = std::move(text);
    };
  });
}

void App::zip_logs() {
  if (s.zip == Busy::Yes || !s.have_program || !s.can_zip) return;
  s.zip = Busy::Yes;
  s.zip_text.clear();
  background([exe = s.root / L"bin" / L"larp.exe", cwd = s.root, env = tool_env()]() -> std::function<void(App&)> {
    const std::vector<std::wstring> args = {L"zip-logs"};
    Result<Said> said = run_and_read(exe, args, cwd, env, 120'000);
    return [said = std::move(said)](App& app) {
      app.s.zip = said && said->exit_code == 0 ? Busy::Done : Busy::Failed;
      app.s.zip_text = said ? std::string(trim(said->text)) : said.error();
      if (said && said->exit_code != 0)
        app.s.zip_text += std::format("\n(larp.exe zip-logs ended with exit code {}; attach logs\\play.log itself.)",
                                      said->exit_code);
    };
  });
}

void App::check_updates() {
  if (s.check == Busy::Yes) return;
  s.check = Busy::Yes;
  s.newest.reset();
  background([]() -> std::function<void(App&)> {
    Result<std::string> body = https_get(kReleaseHost, kReleasePath, 10'000);
    Result<std::vector<Release>> list = fail(std::string());
    if (body) list = parse_releases(*body);
    else list = fail(body.error());
    return [list = std::move(list)](App& app) {
      if (!list) {
        app.s.check = Busy::Failed;
        app.s.check_error = list.error() + ". Nothing was changed; the releases are at " + std::string(kReleasePage) + ".";
        return;
      }
      app.s.check = Busy::Done;
      app.s.newest = newest_release(*list);
    };
  });
}

void App::act(const ui::Action& action) {
  const std::string_view id = action.id;
  if (id == "nav") {
    if (action.index < 0 || action.index > static_cast<int>(Page::Updates)) return;
    s.page = static_cast<Page>(action.index);
    // The driver's setting is read when the page that shows it is first opened.
    if (s.page == Page::Tools) ask_commands();
    if (s.page == Page::Tools && s.can_nv && !heap_asked_) {
      heap_asked_ = true;
      refresh_heap();
    }
    return;
  }
  if (id == "sheet:cancel") {
    s.sheet = SheetKind::None;
    return;
  }
  if (id == "play:pc") return act(ui::Action{"nav", static_cast<int>(Page::ThisPc)});
  if (id == "play:folder") return choose_game_folder();
  if (id == "play:console") {
    s.console = action.index == 1 ? Console::SeriesS : Console::SeriesX;
    return save_choices();
  }
  if (id == "play:input") {
    if (action.index >= 0 && action.index <= 2) s.input = static_cast<Input>(action.index);
    return save_choices();
  }
  if (id == "play:intro") {
    s.intro = action.index == 1;
    return save_choices();
  }
  if (id == "play:go") return start_game();
  if (id == "crash:open") {
    if (!s.end.crash_file.empty()) open_path(s.end.crash_file);
    return;
  }
  if (id == "pc:check") return start_live_check();
  if (id == "apply:open") return open_apply();
  if (id.starts_with("chg:")) {
    const usize n = static_cast<usize>(std::atoi(std::string(id.substr(4)).c_str()));
    if (n < s.changes.size() && s.changes[n].possible) s.changes[n].ticked = action.index == 1;
    return;
  }
  if (id == "apply:go") {
    s.sheet = SheetKind::None;
    const Result<std::vector<Path>> written = apply(s.changes, s.root / L"options.ini", settings_path(s.root));
    if (!written) {
      s.applied = std::format("Not applied: {}.", written.error());
    } else if (written->empty()) {
      s.applied = "Nothing had to be written.";
    } else {
      s.applied = "Applied. Written:";
      for (const Path& file : *written) s.applied += std::format(" {} (the old one is {}.bak)", utf8(file.filename()), utf8(file.filename()));
      s.applied += ".";
    }
    load();
    return;
  }
  if (id == "opt:open") return open_path(s.root / L"options.ini");
  if (id == "set:open") return open_path(settings_path(s.root));
  if (id.starts_with("opt:")) {
    const std::string_view key = id.substr(4);
    for (const OptionKey& k : option_keys(s.flavor)) {
      if (k.key != key) continue;
      const std::vector<std::string> values = option_values(s, k);
      if (action.index >= 0 && static_cast<usize>(action.index) < values.size())
        set_option(key, values[static_cast<usize>(action.index)]);
    }
    return;
  }
  if (id.starts_with("set:")) {
    const std::string_view key = id.substr(4);
    for (const SettingDef& def : s.defs)
      if (def.key == key && action.index >= 0 && static_cast<usize>(action.index) < def.values.size())
        return set_setting(key, def.values[static_cast<usize>(action.index)]);
    return;
  }
  if (id == "copy:pick") return pick_copy_source();
  if (id == "copy:cache" || id == "copy:data") {
    (id == "copy:cache" ? s.copy_with_cache : s.copy_replace_data) = action.index == 1;
    s.copy_plan = plan_copy(s.copy_facts, s.cache_reusable, s.copy_with_cache, s.copy_replace_data);
    return;
  }
  if (id == "copy:go") return start_copy();
  if (id == "nv:size") {
    s.nv_size = action.index == 0 ? 0 : 1;
    return;
  }
  if (id == "nv:refresh") return refresh_heap();
  if (id == "nv:set") return set_heap();
  if (id == "logs:open") return open_path(is_folder(s.root / L"logs") ? s.root / L"logs" : s.root);
  if (id == "mods:open") {
    // The folder larp.exe loads mods from; made here when it is not there yet. Nothing is put into it.
    CreateDirectoryW((s.root / L"mods").c_str(), nullptr);
    return open_path(is_folder(s.root / L"mods") ? s.root / L"mods" : s.root);
  }
  if (id == "logs:zip") return zip_logs();
  if (id == "logs:issue") return open_page(kIssuePage);
  if (id == "update:check") return check_updates();
  if (id == "update:open") return open_page(s.newest ? page_of(*s.newest) : std::string(kReleasePage));
}

}  // namespace larp::launcher
