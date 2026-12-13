// Presentation language of LarpNeo.exe only. Never changes the title's settings,
// the runtime's language, or the environment passed to larp.exe.
#pragma once

#include "zh_cn.h"

namespace larp::launcher::localization {

enum class Language { English, SimplifiedChinese };
inline Language current = Language::English;

inline std::wstring normalized(std::wstring_view tag) {
  std::wstring result(tag);
  for (wchar_t& c : result) {
    if (c >= L'A' && c <= L'Z') c += L'a' - L'A';
    else if (c == L'_') c = L'-';
  }
  return result;
}

inline Language automatic(std::wstring_view windows_language) {
  const std::wstring tag = normalized(windows_language);
  return tag == L"zh-cn" || tag == L"zh-sg" || tag == L"zh-hans" || tag.starts_with(L"zh-hans-")
             ? Language::SimplifiedChinese : Language::English;
}

// Validate before changing state. Unsupported overrides do not silently change
// the selected language. Auto falls back to English for an unknown system tag.
inline bool select(std::wstring_view choice, std::wstring_view windows_language) {
  const std::wstring tag = normalized(choice);
  if (tag == L"auto") current = automatic(windows_language);
  else if (tag == L"en") current = Language::English;
  else if (tag == L"zh-cn") current = Language::SimplifiedChinese;
  else return false;
  return true;
}

inline bool chinese() noexcept { return current == Language::SimplifiedChinese; }
inline std::wstring text(std::wstring_view value) {
  return chinese() ? zh_cn::text(value) : std::wstring(value);
}
inline void view(ui::View& value) {
  if (chinese()) zh_cn::view(value);
}

}  // namespace larp::launcher::localization
