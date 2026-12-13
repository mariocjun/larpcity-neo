// Standalone regression check for launcher-only Chinese presentation.
// Build with C++23 and UTF-8; no application, game, DirectWrite or GPU is started.
#include "localization.h"
#include <iostream>
#include <set>
#include <stdexcept>

namespace {
int checks = 0;
void check(bool ok, const char* message) {
  ++checks;
  if (!ok) throw std::runtime_error(message);
}
}

int main() {
  using namespace larp::launcher;
  try {
    check(localization::automatic(L"zh-CN") == localization::Language::SimplifiedChinese, "Simplified Chinese Windows UI");
    check(localization::automatic(L"zh_SG") == localization::Language::SimplifiedChinese, "Singapore Windows UI");
    check(localization::automatic(L"zh-Hans-CN") == localization::Language::SimplifiedChinese, "Simplified Chinese script tag");
    check(localization::automatic(L"zh-TW") == localization::Language::English, "Traditional Chinese must not select Simplified Chinese");
    check(localization::automatic(L"de-DE") == localization::Language::English, "unsupported system language falls back to English");
    check(localization::select(L"en", L"zh-CN"), "explicit English selection");
    check(localization::text(L"Play") == L"Play", "English presentation preserved");
    check(!localization::select(L"fr", L"zh-CN") && !localization::chinese(), "invalid override must not change selection");
    check(localization::select(L"zh-CN", L"en-US"), "explicit Chinese selection");
    check(localization::text(L"Play") == L"启动", "Chinese presentation selected");
    check(localization::select(L"auto", L"en-US") && !localization::chinese(), "automatic English selection");
    ui::View english_view;
    english_view.nav = {L"Play", L"Settings"};
    localization::view(english_view);
    check(english_view.nav[0] == L"Play" && english_view.nav[1] == L"Settings", "English View must stay unchanged");
    ui::Item raw;
    raw.kind = ui::Kind::Mono;
    raw.text = L"Settings\nPlay\nhttps://example.org/releases";
    raw.localize = false;
    english_view.items.push_back(raw);
    check(localization::select(L"auto", L"zh-CN"), "automatic Chinese selection");
    localization::view(english_view);
    check(english_view.nav[0] == L"启动", "Chinese View must localize");
    check(english_view.items[0].text == raw.text, "raw release notes and diagnostics must stay unchanged");
    std::set<std::wstring_view> keys;
    for (const auto& pair : zh_cn::kText)
      check(keys.insert(pair.en).second, "duplicate exact translation key");
    const auto placeholders = [](std::wstring_view value) {
      std::array<size_t, 10> count{};
      for (size_t i = 0; i < value.size(); ++i) {
        if (value[i] == L'}') throw std::runtime_error("unmatched closing brace in template");
        if (value[i] != L'{') continue;
        check(i + 2 < value.size() && value[i + 1] >= L'0' && value[i + 1] <= L'9' &&
                  value[i + 2] == L'}', "invalid launcher template placeholder");
        ++count[static_cast<size_t>(value[i + 1] - L'0')];
        i += 2;
      }
      return count;
    };
    for (const auto& pair : zh_cn::kPatterns) {
      check(keys.insert(pair.en).second, "duplicate template key");
      check(placeholders(pair.en) == placeholders(pair.zh), "translated template changes placeholders");
    }

    check(zh_cn::text(L"Game folder: Play") == L"游戏目录：Play", "relative directory named like an action");
    check(zh_cn::text(L"Game folder: E:\\Games\\Title, ultrawide") == L"游戏目录：E:\\Games\\Title, ultrawide",
          "resolution suffix inside directory");
    check(zh_cn::text(L"Game folder set: E:\\Games\\标题  –  Play.") == L"已设置游戏目录：E:\\Games\\标题  –  Play。",
          "resolution separator inside directory");
    check(zh_cn::text(L"The game was not started: The game's program (title.exe) is not in Play. Choose the game folder again.") ==
              L"游戏未能启动：在 Play 中未找到游戏程序 title.exe，请重新选择游戏目录。",
          "nested launch error must preserve the directory while reordering arguments");
    ui::View folders;
    ui::Item hero;
    hero.kind = ui::Kind::Hero;
    hero.note = L"Game folder: E:\\Games\\标题  –  Play";
    folders.items.push_back(hero);
    ui::Item fact;
    fact.kind = ui::Kind::Fact;
    fact.text = L"Folder";
    fact.note = L"Play";
    folders.items.push_back(fact);
    folders.sheet.emplace();
    fact.text = L"From";
    fact.note = L"Settings";
    folders.sheet->items.push_back(fact);
    fact.text = L"To";
    fact.note = L"quality";
    folders.sheet->items.push_back(fact);
    for (int layout = 0; layout < 2; ++layout) {
      localization::view(folders);
      check(folders.items[0].note == L"游戏目录：E:\\Games\\标题  –  Play", "game directory across layouts");
      check(folders.items[1].text == L"目录" && folders.items[1].note == L"Play", "folder fact");
      check(folders.sheet->items[0].text == L"来源" && folders.sheet->items[0].note == L"Settings", "copy source");
      check(folders.sheet->items[1].text == L"目标" && folders.sheet->items[1].note == L"quality", "copy destination");
    }

    check(zh_cn::text(L"Game folder set: E:\\Games\\Title.v1.0.2.1.") ==
          L"已设置游戏目录：E:\\Games\\Title.v1.0.2.1。", "dotted path suffix");
    check(zh_cn::text(L"E:\\Games\\Title (next start)") ==
          L"E:\\Games\\Title (next start)", "absolute path must remain exact");
    check(zh_cn::text(L"\\\\server\\share\\Title (next start)") ==
          L"\\\\server\\share\\Title (next start)", "UNC path must remain exact");
    check(zh_cn::text(L"https://example.org/Play (next start)") ==
          L"https://example.org/Play (next start)", "URL must remain exact");
    check(zh_cn::text(L"E:\\Games\\Title.v1: Windows error 5") ==
          L"E:\\Games\\Title.v1：Windows 错误 5", "path-led error still translates");
    check(zh_cn::text(L"could not write E:\\Games\\foo.bar: Windows error 5") ==
          L"无法写入 E:\\Games\\foo.bar：Windows 错误 5", "nested error and dotted path");
    check(zh_cn::text(L"2560x1440  –  this display's size") ==
          L"2560x1440  –  当前显示器分辨率", "resolution option note");
    check(zh_cn::text(L"a card with 8 GB: the mode for 6 to 8 GB") ==
          L"显存为 8 GB：建议采用适合 6 to 8 GB 的模式", "dynamic system recommendation");
    check(zh_cn::text(L"Ray-tracing structure quality") == L"光追结构质量", "dynamic setting title");
    const auto report = zh_cn::text(L"resolution = 1920x1080 (you chose 2560x1440)\n8 GB cannot hold the targets of 2560x1440 beside the textures.");
    check(report.starts_with(L"resolution = 1920x1080"), "recommendation must not absorb previous setting line");
    check(report.find(L"cannot hold") == std::wstring::npos, "punctuated recommendation not translated");
    const auto nested_report = zh_cn::text(L"You chose 2560x1440 yourself; tick it to replace it. 8 GB cannot hold the targets of 2560x1440 beside the textures");
    check(nested_report.starts_with(L"你自行选择了 2560x1440"), "hardware fact must not capture enclosing message");
    check(nested_report.find(L"显存为 8 GB") != std::wstring::npos, "nested hardware fact not translated");
    check(zh_cn::text(L"less of the card's memory goes to the render targets.").find(L"less of") == std::wstring::npos,
          "report and sheet must translate the same reason");

    ui::View view;
    view.nav = {L"Play", L"This PC", L"Settings"};
    view.page = 2;
    ui::Item item;
    item.kind = ui::Kind::Choice;
    item.id = "set:upscaler_mode";
    item.text = L"Upscaler mode";
    item.options = {L"default", L"quality", L"balanced"};
    item.selected = 1;
    item.enabled = false;
    item.on = true;
    view.items.push_back(item);
    const std::array<std::string_view, 3> raw_values = {"default", "quality", "balanced"};
    zh_cn::view(view);
    check(view.items[0].id == item.id, "action ID changed");
    check(view.items[0].selected == 1 && view.items[0].options.size() == 3, "option indexes changed");
    check(raw_values[view.items[0].selected] == "quality", "selected raw ini value changed");
    check(view.items[0].on && !view.items[0].enabled && view.page == 2, "control state changed");
    check(view.items[0].text == L"超分辨率模式", "setting label not translated");
    check(view.items[0].options[1] == L"quality（质量）", "option label not translated");
    check(view.nav[0] == L"启动" && view.nav[1] == L"本机配置", "navigation not translated");
    const auto translated_options = view.items[0].options;
    const auto translated_label = view.items[0].text;
    zh_cn::view(view);
    check(view.items[0].options == translated_options && view.items[0].text == translated_label,
          "repeated layout must be idempotent");

    std::cout << "launcher Chinese presentation: " << checks << " checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "launcher Chinese presentation failed: " << error.what() << '\n';
    return 1;
  }
}
