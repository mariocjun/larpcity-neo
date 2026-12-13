#include "ui.h"
#include "localization.h"

#include <windows.h>

#include <d2d1.h>
#include <dwrite.h>

#include <algorithm>
#include <cmath>

namespace larp::launcher::ui {

namespace {

constexpr Color rgb(unsigned hex, float a = 1.0f) noexcept {
  return {static_cast<float>((hex >> 16) & 0xFF) / 255.0f, static_cast<float>((hex >> 8) & 0xFF) / 255.0f,
          static_cast<float>(hex & 0xFF) / 255.0f, a};
}

D2D1_COLOR_F d2d(Color c, float alpha = 1.0f) noexcept { return D2D1::ColorF(c.r, c.g, c.b, c.a * alpha); }
D2D1_RECT_F d2d(const Rect& r) noexcept { return D2D1::RectF(r.l, r.t, r.r, r.b); }
Rect grown(const Rect& r, float by) noexcept { return {r.l - by, r.t - by, r.r + by, r.b + by}; }

// Everything is on a grid of 8 device-independent pixels (4 inside a control).
constexpr float kRow = 40.0f;      // a control's height
constexpr float kBig = 56.0f;      // the page's one large button
constexpr float kOption = 32.0f;   // a line of an open list
constexpr float kPad = 32.0f;      // beside the page
constexpr float kMaxContent = 760.0f;
constexpr float kSheetHead = 64.0f;
constexpr float kRadius = 8.0f;    // a control's corners
constexpr float kCardRadius = 12.0f;

struct Pen {
  ID2D1RenderTarget* target;
  ID2D1SolidColorBrush* brush;

  void fill(const Rect& r, float radius, Color color, float alpha = 1.0f) const {
    brush->SetColor(d2d(color, alpha));
    if (radius > 0) target->FillRoundedRectangle(D2D1::RoundedRect(d2d(r), radius, radius), brush);
    else target->FillRectangle(d2d(r), brush);
  }
  void stroke(const Rect& r, float radius, Color color, float width = 1.0f, float alpha = 1.0f) const {
    brush->SetColor(d2d(color, alpha));
    const Rect in = grown(r, -width / 2);
    target->DrawRoundedRectangle(D2D1::RoundedRect(d2d(in), radius, radius), brush, width);
  }
  void line(float x0, float y0, float x1, float y1, Color color, float width, float alpha = 1.0f) const {
    brush->SetColor(d2d(color, alpha));
    target->DrawLine(D2D1::Point2F(x0, y0), D2D1::Point2F(x1, y1), brush, width);
  }
  void text(std::wstring_view s, IDWriteTextFormat* face, const Rect& r, Color color, float alpha = 1.0f) const {
    if (s.empty()) return;
    brush->SetColor(d2d(color, alpha));
    target->DrawText(s.data(), static_cast<UINT32>(s.size()), face, d2d(r), brush, D2D1_DRAW_TEXT_OPTIONS_NONE);
  }
  // A soft shadow under a card: a few wider, fainter outlines.
  void shadow(const Rect& r, float radius, float strength) const {
    for (int i = 1; i <= 4; ++i) {
      const float by = static_cast<float>(i) * 2.0f;
      fill({r.l - by, r.t - by + 4, r.r + by, r.b + by + 4}, radius + by, rgb(0x000000), strength / static_cast<float>(i * 2));
    }
  }
  // A filled triangle pointing right, inside `r` (the Play mark).
  void play_mark(const Rect& r, Color color) const {
    ID2D1Factory* factory = nullptr;
    target->GetFactory(&factory);
    ID2D1PathGeometry* path = nullptr;
    if (factory != nullptr && SUCCEEDED(factory->CreatePathGeometry(&path))) {
      ID2D1GeometrySink* sink = nullptr;
      if (SUCCEEDED(path->Open(&sink))) {
        sink->BeginFigure(D2D1::Point2F(r.l, r.t), D2D1_FIGURE_BEGIN_FILLED);
        sink->AddLine(D2D1::Point2F(r.r, (r.t + r.b) / 2));
        sink->AddLine(D2D1::Point2F(r.l, r.b));
        sink->EndFigure(D2D1_FIGURE_END_CLOSED);
        (void)sink->Close();
        sink->Release();
        brush->SetColor(d2d(color));
        target->FillGeometry(path, brush);
      }
      path->Release();
    }
    if (factory != nullptr) factory->Release();
  }
};

int count_of(const Item& item) noexcept { return static_cast<int>(item.options.size()); }

// How many options an open list shows, and the first of them.
struct Listing {
  int shown = 0;
  int first = 0;
};
Listing listing_of(const Item& item, float room, int at) noexcept {
  Listing l;
  const int n = count_of(item);
  l.shown = std::clamp(static_cast<int>((room - 8.0f) / kOption), 1, std::max(1, n));
  l.first = std::clamp(at - l.shown / 2, 0, std::max(0, n - l.shown));
  return l;
}

std::wstring upper(std::wstring_view text) {
  std::wstring out(text);
  if (!out.empty()) CharUpperBuffW(out.data(), static_cast<DWORD>(out.size()));
  return out;
}

// The family when this Windows has it (Segoe UI Variable is Windows 11's), else the older one.
const wchar_t* family_or(IDWriteFactory* dwrite, const wchar_t* want, const wchar_t* fallback) {
  IDWriteFontCollection* fonts = nullptr;
  if (FAILED(dwrite->GetSystemFontCollection(&fonts, FALSE)) || fonts == nullptr) return fallback;
  UINT32 index = 0;
  BOOL exists = FALSE;
  const bool found = SUCCEEDED(fonts->FindFamilyName(want, &index, &exists)) && exists != FALSE;
  fonts->Release();
  return found ? want : fallback;
}

}  // namespace

Theme theme_of(bool dark) noexcept {
  Theme t;
  t.dark = dark;
  if (dark) {
    t.window = rgb(0x111318);
    t.side = rgb(0x181B21);
    t.card = rgb(0x1D2027);
    t.field = rgb(0x272B34);
    t.text = rgb(0xF3F4F7);
    t.dim = rgb(0x9CA2AF);
    t.line = rgb(0x30343E);
    t.accent = rgb(0x6E56F8);
    t.accent_hover = rgb(0x8069FF);
    t.accent_down = rgb(0x5A43E2);
    t.accent_text = rgb(0xA897FF);
    t.on_accent = rgb(0xFFFFFF);
    t.hover = rgb(0x323743);
    t.warn = rgb(0x2B2416);
    t.warn_ink = rgb(0xE5A93D);
    t.good = rgb(0x14271E);
    t.good_ink = rgb(0x45C47B);
    t.scrim = rgb(0x05060A, 0.66f);
  } else {
    t.window = rgb(0xF3F4F8);
    t.side = rgb(0xFFFFFF);
    t.card = rgb(0xFFFFFF);
    t.field = rgb(0xECEEF3);
    t.text = rgb(0x15171C);
    t.dim = rgb(0x5B6170);
    t.line = rgb(0xDCDFE6);
    t.accent = rgb(0x5B43E6);
    t.accent_hover = rgb(0x6E56F8);
    t.accent_down = rgb(0x4A33CF);
    t.accent_text = rgb(0x5B43E6);
    t.on_accent = rgb(0xFFFFFF);
    t.hover = rgb(0xE2E5EC);
    t.warn = rgb(0xFFF5DC);
    t.warn_ink = rgb(0xC07F12);
    t.good = rgb(0xE4F6EA);
    t.good_ink = rgb(0x1E8E4F);
    t.scrim = rgb(0x10121A, 0.40f);
  }
  return t;
}

Canvas::Canvas() = default;

Canvas::~Canvas() {
  for (IDWriteTextFormat*& face : faces_)
    if (face != nullptr) face->Release();
  if (dwrite_ != nullptr) dwrite_->Release();
}

Result<void> Canvas::init() {
  if (FAILED(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory),
                                 reinterpret_cast<IUnknown**>(&dwrite_))))
    return fail("DirectWrite could not be started");
  const wchar_t* const text = localization::chinese()
      ? family_or(dwrite_, L"Microsoft YaHei UI", L"Microsoft YaHei")
      : family_or(dwrite_, L"Segoe UI Variable Text", L"Segoe UI");
  const wchar_t* const display = localization::chinese() ? text
      : family_or(dwrite_, L"Segoe UI Variable Display", L"Segoe UI");
  const wchar_t* const little = localization::chinese() ? text
      : family_or(dwrite_, L"Segoe UI Variable Small", L"Segoe UI");
  struct Spec {
    const wchar_t* family;
    float size;
    DWRITE_FONT_WEIGHT weight;
  };
  const Spec faces[] = {
      {text, 14.0f, DWRITE_FONT_WEIGHT_NORMAL},       // Body
      {little, 12.5f, DWRITE_FONT_WEIGHT_NORMAL},      // Small
      {text, 14.0f, DWRITE_FONT_WEIGHT_SEMI_BOLD},    // Bold
      {display, 28.0f, DWRITE_FONT_WEIGHT_SEMI_BOLD}, // Heading
      {L"Consolas", 12.5f, DWRITE_FONT_WEIGHT_NORMAL},  // Mono
      {display, 20.0f, DWRITE_FONT_WEIGHT_BOLD},      // Brand
      {display, 18.0f, DWRITE_FONT_WEIGHT_SEMI_BOLD}, // Big
      {little, 11.5f, DWRITE_FONT_WEIGHT_SEMI_BOLD},   // Caps
      {display, 20.0f, DWRITE_FONT_WEIGHT_SEMI_BOLD}, // Title
  };
  static_assert(sizeof faces / sizeof faces[0] == static_cast<usize>(Face::Count));
  for (usize i = 0; i < std::size(faces); ++i) {
    if (FAILED(dwrite_->CreateTextFormat(faces[i].family, nullptr, faces[i].weight, DWRITE_FONT_STYLE_NORMAL,
                                         DWRITE_FONT_STRETCH_NORMAL, faces[i].size,
                                         localization::chinese() ? L"zh-cn" : L"en-us", &faces_[i])))
      return fail("a font could not be made");
    faces_[i]->SetWordWrapping(DWRITE_WORD_WRAPPING_EMERGENCY_BREAK);
  }
  return {};
}

Size Canvas::measure(std::wstring_view text, Face face, float width) const {
  if (text.empty() || dwrite_ == nullptr) return {0, 0};
  IDWriteTextLayout* made = nullptr;
  if (FAILED(dwrite_->CreateTextLayout(text.data(), static_cast<UINT32>(text.size()),
                                       faces_[static_cast<usize>(face)], std::max(width, 1.0f), 100000.0f, &made)) ||
      made == nullptr)
    return {0, 0};
  DWRITE_TEXT_METRICS m{};
  made->GetMetrics(&m);
  made->Release();
  return {std::ceil(m.widthIncludingTrailingWhitespace), std::ceil(m.height)};
}

float Canvas::place(std::vector<Item>& items, float x, float y, float width) {
  // The buttons from `first` to `last` side by side from (x, y), on more lines when they need them.
  const auto buttons = [&](usize first, usize last, float bx0, float top, float room) {
    float bx = bx0;
    for (usize b = first; b <= last; ++b) {
      Item& button = items[b];
      const float h = button.big ? kBig : kRow;
      const float w = button.big ? std::max(208.0f, measure(button.text, Face::Big, 1000).w + 88)
                                 : std::max(104.0f, measure(button.text, Face::Bold, 1000).w + 40);
      if (bx > bx0 && bx + w > bx0 + room) {
        bx = bx0;
        top += kRow + 8;
      }
      button.box = button.control = {bx, top, bx + std::min(w, room), top + h};
      button.parts.clear();
      bx += w + 8;
    }
    return items[last].control.b;
  };
  const auto run_of_buttons = [&](usize from) {
    usize last = from;
    while (last + 1 < items.size() && items[last + 1].kind == Kind::Button && !items[last + 1].big) ++last;
    return last;
  };

  for (usize i = 0; i < items.size(); ++i) {
    Item& item = items[i];
    item.parts.clear();
    item.control = {};
    switch (item.kind) {
      case Kind::Heading: {
        item.box = {x, y, x + width, y + 40};
        y += 48;
        break;
      }
      case Kind::Group: {
        y += 16;
        item.box = {x, y, x + width, y + 24};
        y += 32;
        break;
      }
      case Kind::Text:
      case Kind::Dim: {
        const float h = measure(item.text, item.kind == Kind::Text ? Face::Body : Face::Small, width).h;
        item.box = {x, y, x + width, y + h};
        y += h + 8;
        break;
      }
      case Kind::Mono: {
        const float h = measure(item.text, Face::Mono, width - 32).h;
        item.box = {x, y, x + width, y + h + 24};
        y += h + 40;
        break;
      }
      case Kind::Banner: {
        const float h = measure(item.text, Face::Body, width - 48).h;
        item.box = {x, y, x + width, y + h + 24};
        y += h + 40;
        break;
      }
      case Kind::Fact: {
        const float label = 144;
        const float h = std::max(measure(item.note, Face::Body, width - label).h, 20.0f);
        item.box = {x, y, x + width, y + h};
        y += h + 8;
        break;
      }
      case Kind::Hero: {
        // Title, line and tags on the left; the big button that follows on the right, or under them when the
        // card is narrow.
        const bool has_button = i + 1 < items.size() && items[i + 1].kind == Kind::Button && items[i + 1].big;
        const float button_w = has_button ? std::max(208.0f, measure(items[i + 1].text, Face::Big, 1000).w + 88) : 0;
        const bool beside = has_button && width - 64 - button_w - 32 >= 280;
        const float text_w = width - 64 - (beside ? button_w + 32 : 0);
        float ty = y + 32;
        ty += measure(item.text, Face::Heading, text_w).h + 4;
        if (!item.note.empty()) ty += measure(item.note, Face::Body, text_w).h;
        // The tags.
        float tx = x + 32;
        float tag_top = ty + 16;
        for (const std::wstring& tag : item.options) {
          const float w = std::min(measure(tag, Face::Small, 1000).w + 24, text_w);
          if (tx > x + 32 && tx + w > x + 32 + text_w) {
            tx = x + 32;
            tag_top += 32;
          }
          item.parts.push_back({tx, tag_top, tx + w, tag_top + 24});
          tx += w + 8;
        }
        float bottom = item.options.empty() ? ty : tag_top + 24;
        if (has_button && !beside) bottom = buttons(i + 1, i + 1, x + 32, bottom + 24, width - 64);
        bottom += 32;
        if (has_button && beside) {
          bottom = std::max(bottom, y + kBig + 64);
          const float by = std::floor(y + (bottom - y - kBig) / 2);
          buttons(i + 1, i + 1, x + width - 32 - button_w, by, button_w);
        }
        item.box = {x, y, x + width, bottom};
        item.control = {x + 32, y + 32, x + 32 + text_w, bottom - 32};  // the text's column; a Hero takes no focus
        if (has_button) ++i;
        y = bottom + 24;
        break;
      }
      case Kind::Card: {
        const float inner = width - 48 - 24;  // the mark's room on the left
        float bottom = y + 24 + measure(item.text, Face::Bold, inner).h;
        if (!item.note.empty()) bottom += 4 + measure(item.note, Face::Body, inner).h;
        if (i + 1 < items.size() && items[i + 1].kind == Kind::Button && !items[i + 1].big) {
          const usize last = run_of_buttons(i + 1);
          bottom = buttons(i + 1, last, x + 24 + 24, bottom + 16, inner);
          i = last;
        }
        bottom += 24;
        item.box = {x, y, x + width, bottom};
        y = bottom + 24;
        break;
      }
      case Kind::Button: {
        // The buttons that follow share lines.
        const usize last = item.big ? i : run_of_buttons(i);
        y = buttons(i, last, x, y, width) + 16;
        i = last;
        break;
      }
      case Kind::Choice:
      case Kind::Segments: {
        float control_w = 0;
        std::vector<float> widths;
        if (item.kind == Kind::Choice) {
          control_w = std::min(304.0f, width);
        } else {
          for (const std::wstring& option : item.options) {
            widths.push_back(measure(option, Face::Bold, 1000).w + 32);
            control_w += widths.back();
          }
          control_w += 8;  // the track's edge around the options
        }
        float label_w = width - control_w - 24;
        const bool stacked = label_w < 176;
        if (stacked) label_w = width;
        const float label_h = measure(item.text, Face::Body, label_w).h;
        float top = y;
        float cx = x + width - control_w;
        float row_h = std::max(label_h, kRow);
        if (stacked) {
          top = y + label_h + 8;
          cx = x;
          row_h = label_h + 8 + kRow;
        }
        item.control = {cx, top, cx + control_w, top + kRow};
        float px = cx + 4;
        for (const float w : widths) {
          item.parts.push_back({px, top, px + w, top + kRow});
          px += w;
        }
        float bottom = y + row_h;
        item.note_top = bottom + 4;
        if (!item.note.empty()) bottom = item.note_top + measure(item.note, Face::Small, width).h;
        item.box = {x, y, x + width, bottom};
        y = bottom + 16;
        break;
      }
      case Kind::Check: {
        const float h = std::max(measure(item.text, Face::Body, width - 32).h, 20.0f);
        item.control = {x, y, x + width, y + h};
        float bottom = y + h;
        item.note_top = bottom + 2;
        if (!item.note.empty()) bottom = item.note_top + measure(item.note, Face::Small, width - 32).h;
        item.box = {x, y, x + width, bottom};
        y = bottom + 16;
        break;
      }
      case Kind::Gap: {
        item.box = {x, y, x + width, y + 8};
        y += 8;
        break;
      }
    }
  }
  return y;
}

void Canvas::layout(View& view, Size size, Input& input) {
  localization::view(view);
  // The tabs, left to right under the header.
  view.nav_boxes.clear();
  float nx = kPad - 12;
  for (const std::wstring& tab : view.nav) {
    const float w = measure(tab, Face::Bold, 1000).w + 32;
    view.nav_boxes.push_back({nx, kHeaderHeight + 4, nx + w, kTop - 4});
    nx += w + 4;
  }
  const float width = std::min(size.w - 2 * kPad, kMaxContent);
  const float left = std::floor(std::max(kPad, (size.w - width) / 2));
  const float bottom = place(view.items, left, 0, width);
  view.content_height = bottom + 2 * 24;
  input.scroll = std::clamp(input.scroll, 0.0f, std::max(0.0f, view.content_height - (size.h - kTop)));
  place(view.items, left, kTop + 24 - input.scroll, width);

  if (view.sheet) {
    Sheet& sheet = *view.sheet;
    const float sw = std::min(640.0f, size.w - 64);
    const float inner = sw - 64;
    sheet.content_height = place(sheet.items, 0, 0, inner);
    const float sh = std::min(sheet.content_height + kSheetHead + 16, size.h - 48);
    const float sl = std::floor((size.w - sw) / 2);
    const float st = std::floor((size.h - sh) / 2);
    sheet.box = {sl, st, sl + sw, st + sh};
    input.sheet_scroll =
        std::clamp(input.sheet_scroll, 0.0f, std::max(0.0f, sheet.content_height + kSheetHead + 16 - sh));
    place(sheet.items, sl + 32, st + kSheetHead - input.sheet_scroll, inner);
  }
}

Rect Canvas::popup_box(const Item& item, Size size) const {
  const float below = size.h - item.control.b - 8;
  const float above = item.control.t - kTop - 8;
  const float want = static_cast<float>(count_of(item)) * kOption + 8;
  const bool down = below >= want || below >= above;
  const float room = down ? below : above;
  const Listing l = listing_of(item, room, 0);
  const float h = static_cast<float>(l.shown) * kOption + 8;
  // As wide as its longest option, never narrower than the control; it grows to the left.
  float w = item.control.w();
  for (const std::wstring& option : item.options) w = std::max(w, measure(option, Face::Body, 1000).w + 40);
  const float left = std::max(kPageLeft + 8, item.control.r - w);
  if (down) return {left, item.control.b + 4, item.control.r, item.control.b + 4 + h};
  return {left, item.control.t - 4 - h, item.control.r, item.control.t - 4};
}

void Canvas::paint(ID2D1RenderTarget* target, ID2D1SolidColorBrush* brush, const std::vector<Item>& items,
                   const Theme& theme, const Input& input, bool active) {
  const Pen pen{target, brush};
  const auto face = [&](Face f) { return faces_[static_cast<usize>(f)]; };
  const auto tinted = [&](Tone tone) { return tone == Tone::Warn ? theme.warn : tone == Tone::Good ? theme.good : theme.card; };
  const auto ink = [&](Tone tone) {
    return tone == Tone::Warn ? theme.warn_ink : tone == Tone::Good ? theme.good_ink : theme.accent_text;
  };
  for (const Item& item : items) {
    const float alpha = item.enabled ? 1.0f : 0.42f;
    const bool hover = active && item.enabled && input.hover == item.id && !item.id.empty();
    const bool focus = active && input.focus_ring && input.focus == item.id && !item.id.empty();
    const bool down = active && input.pressed == item.id && hover;
    switch (item.kind) {
      case Kind::Heading: pen.text(item.text, face(Face::Heading), item.box, theme.text); break;
      case Kind::Group:
        pen.text(upper(item.text), face(Face::Caps), {item.box.l, item.box.t + 4, item.box.r, item.box.b},
                 theme.dim);
        break;
      case Kind::Text: pen.text(item.text, face(Face::Body), item.box, theme.text, alpha); break;
      case Kind::Dim: pen.text(item.text, face(Face::Small), item.box, theme.dim, alpha); break;
      case Kind::Mono:
        pen.fill(item.box, kRadius, theme.dark ? theme.window : theme.field);
        pen.stroke(item.box, kRadius, theme.line);
        pen.text(item.text, face(Face::Mono), {item.box.l + 16, item.box.t + 12, item.box.r - 16, item.box.b},
                 theme.text);
        break;
      case Kind::Banner: {
        pen.fill(item.box, kRadius, tinted(item.tone));
        pen.stroke(item.box, kRadius, theme.line, 1.0f, 0.6f);
        pen.fill({item.box.l + 8, item.box.t + 10, item.box.l + 11, item.box.b - 10}, 1.5f, ink(item.tone));
        pen.text(item.text, face(Face::Body), {item.box.l + 24, item.box.t + 12, item.box.r - 24, item.box.b},
                 theme.text);
        break;
      }
      case Kind::Fact:
        pen.text(item.text, face(Face::Small), {item.box.l, item.box.t + 1, item.box.l + 136, item.box.b}, theme.dim);
        pen.text(item.note, face(Face::Body), {item.box.l + 144, item.box.t, item.box.r, item.box.b}, theme.text);
        break;
      case Kind::Hero: {
        const Rect& r = item.box;
        pen.shadow(r, kCardRadius, theme.dark ? 0.35f : 0.08f);
        pen.fill(r, kCardRadius, theme.card);
        // A wash of the accent from the card's right, drawn in code.
        ID2D1RadialGradientBrush* glow = nullptr;
        ID2D1GradientStopCollection* stops = nullptr;
        const D2D1_GRADIENT_STOP stop[] = {{0.0f, d2d(theme.accent, theme.dark ? 0.32f : 0.16f)},
                                           {1.0f, d2d(theme.accent, 0.0f)}};
        if (SUCCEEDED(target->CreateGradientStopCollection(stop, 2, &stops)) &&
            SUCCEEDED(target->CreateRadialGradientBrush(
                D2D1::RadialGradientBrushProperties(D2D1::Point2F(r.r - 120, r.t + r.h() / 2), D2D1::Point2F(0, 0),
                                                    360, r.h() * 1.1f),
                stops, &glow))) {
          target->FillRoundedRectangle(D2D1::RoundedRect(d2d(r), kCardRadius, kCardRadius), glow);
        }
        if (glow != nullptr) glow->Release();
        if (stops != nullptr) stops->Release();
        pen.stroke(r, kCardRadius, theme.line, 1.0f, 0.8f);
        const float text_r = item.control.r;
        float ty = r.t + 32;
        const Size title = measure(item.text, Face::Heading, text_r - r.l - 32);
        pen.text(item.text, face(Face::Heading), {r.l + 32, ty, text_r, ty + title.h}, theme.text);
        ty += title.h + 4;
        pen.text(item.note, face(Face::Body), {r.l + 32, ty, text_r, r.b}, theme.dim);
        for (usize p = 0; p < item.parts.size() && p < item.options.size(); ++p) {
          const Rect& tag = item.parts[p];
          pen.fill(tag, 12, p == 0 ? theme.accent : theme.field, p == 0 ? 0.22f : 1.0f);
          const Size s = measure(item.options[p], Face::Small, 1000);
          pen.text(item.options[p], face(Face::Small),
                   {std::floor(tag.l + (tag.w() - s.w) / 2), std::floor(tag.t + (tag.h() - s.h) / 2), tag.r + 40, tag.b},
                   p == 0 ? theme.accent_text : theme.text);
        }
        break;
      }
      case Kind::Card: {
        const Rect& r = item.box;
        pen.fill(r, kCardRadius, item.tone == Tone::Plain ? theme.card : tinted(item.tone));
        pen.stroke(r, kCardRadius, theme.line, 1.0f, 0.8f);
        // The mark: a ring with a dot, in the tone's colour.
        const float cx = r.l + 24 + 8;
        const float cy = r.t + 24 + 9;
        brush->SetColor(d2d(ink(item.tone)));
        target->DrawEllipse(D2D1::Ellipse(D2D1::Point2F(cx, cy), 8, 8), brush, 2.0f);
        target->FillEllipse(D2D1::Ellipse(D2D1::Point2F(cx, cy), 3, 3), brush);
        const float tl = r.l + 24 + 24;
        const Size title = measure(item.text, Face::Bold, r.r - 24 - tl);
        pen.text(item.text, face(Face::Bold), {tl, r.t + 24, r.r - 24, r.t + 24 + title.h}, theme.text);
        pen.text(item.note, face(Face::Body), {tl, r.t + 24 + title.h + 4, r.r - 24, r.b}, theme.dim);
        break;
      }
      case Kind::Button: {
        const Rect& r = item.control;
        const float radius = item.big ? 12.0f : kRadius;
        if (item.primary) {
          if (item.big && item.enabled) pen.shadow(r, radius, theme.dark ? 0.30f : 0.10f);
          pen.fill(r, radius, down ? theme.accent_down : hover ? theme.accent_hover : theme.accent, alpha);
          // A lighter top edge, for depth.
          pen.line(r.l + radius, r.t + 0.5f, r.r - radius, r.t + 0.5f, rgb(0xFFFFFF), 1.0f, 0.18f * alpha);
        } else {
          pen.fill(r, radius, down ? theme.window : hover ? theme.hover : theme.field, alpha);
          pen.stroke(r, radius, theme.line, 1.0f, alpha);
        }
        const Face f = item.big ? Face::Big : Face::Bold;
        const Size s = measure(item.text, f, 1000);
        const float mark = item.big ? 22.0f : 0.0f;  // the Play mark and its gap before the words
        const float tx = std::floor(r.l + (r.w() - s.w - mark) / 2 + mark);
        const float ty = std::floor(r.t + (r.h() - s.h) / 2) + (down ? 1.0f : 0.0f);
        if (item.big) {
          const float my = r.t + r.h() / 2 + (down ? 1.0f : 0.0f);
          pen.play_mark({tx - mark, my - 7, tx - mark + 12, my + 7}, item.primary ? theme.on_accent : theme.text);
        }
        pen.text(item.text, face(f), {tx, ty, r.r, r.b}, item.primary ? theme.on_accent : theme.text, alpha);
        if (focus) pen.stroke(grown(r, 4), radius + 4, item.primary ? theme.text : theme.accent_text, 2.0f);
        break;
      }
      case Kind::Choice:
      case Kind::Segments: {
        const float label_r = item.control.t > item.box.t + 1 ? item.box.r : item.control.l - 24;
        const float label_h = measure(item.text, Face::Body, label_r - item.box.l).h;
        const float label_t =
            item.control.t > item.box.t + 1 ? item.box.t : item.box.t + std::max(0.0f, std::floor((kRow - label_h) / 2));
        pen.text(item.text, face(Face::Body), {item.box.l, label_t, label_r, item.box.b}, theme.text, alpha);
        const Rect& r = item.control;
        const bool open = input.open == item.id;
        if (item.kind == Kind::Choice) {
          pen.fill(r, kRadius, hover || open ? theme.hover : theme.field, alpha);
          pen.stroke(r, kRadius, open ? theme.accent : theme.line, 1.0f, alpha);
          if (item.selected >= 0 && item.selected < count_of(item)) {
            const std::wstring& shown = item.options[static_cast<usize>(item.selected)];
            const Size s = measure(shown, Face::Body, 1000);
            target->PushAxisAlignedClip(d2d(Rect{r.l + 8, r.t, r.r - 32, r.b}), D2D1_ANTIALIAS_MODE_ALIASED);
            pen.text(shown, face(Face::Body), {r.l + 16, std::floor(r.t + (kRow - s.h) / 2), r.l + 2000, r.b},
                     theme.text, alpha);
            target->PopAxisAlignedClip();
          }
          const float cx = r.r - 20;
          const float cy = r.t + kRow / 2;
          pen.line(cx - 4.5f, cy - 2, cx, cy + 2.5f, theme.dim, 1.6f, alpha);
          pen.line(cx, cy + 2.5f, cx + 4.5f, cy - 2, theme.dim, 1.6f, alpha);
        } else {
          pen.fill(r, kRadius, theme.field, alpha);
          for (usize p = 0; p < item.parts.size(); ++p) {
            const Rect& part = item.parts[p];
            const Rect pill = {part.l, part.t + 4, part.r, part.b - 4};
            const bool chosen = static_cast<int>(p) == item.selected;
            if (chosen) pen.fill(pill, 6, theme.accent, alpha);
            else if (hover && input.hover_part == static_cast<int>(p)) pen.fill(pill, 6, theme.hover, alpha);
            const Size s = measure(item.options[p], Face::Bold, 1000);
            pen.text(item.options[p], face(Face::Bold),
                     {std::floor(part.l + (part.w() - s.w) / 2), std::floor(part.t + (kRow - s.h) / 2), part.r + 40,
                      part.b},
                     chosen ? theme.on_accent : theme.dim, alpha);
          }
        }
        if (focus) pen.stroke(grown(r, 4), kRadius + 4, theme.accent_text, 2.0f);
        if (!item.note.empty())
          pen.text(item.note, face(Face::Small), {item.box.l, item.note_top, item.box.r, item.box.b + 2}, theme.dim,
                   alpha);
        break;
      }
      case Kind::Check: {
        const Rect tick = {item.control.l, item.control.t, item.control.l + 20, item.control.t + 20};
        if (item.on) {
          pen.fill(tick, 5, hover ? theme.accent_hover : theme.accent, alpha);
          pen.line(tick.l + 5, tick.t + 10.5f, tick.l + 8.5f, tick.t + 14, theme.on_accent, 1.8f, alpha);
          pen.line(tick.l + 8.5f, tick.t + 14, tick.l + 15, tick.t + 6.5f, theme.on_accent, 1.8f, alpha);
        } else {
          pen.fill(tick, 5, hover ? theme.hover : theme.field, alpha);
          pen.stroke(tick, 5, theme.dim, 1.0f, 0.7f * alpha);
        }
        pen.text(item.text, face(Face::Body), {item.control.l + 32, item.control.t, item.control.r, item.control.b},
                 theme.text, alpha);
        if (focus) pen.stroke(grown(tick, 4), 8, theme.accent_text, 2.0f);
        if (!item.note.empty())
          pen.text(item.note, face(Face::Small), {item.box.l + 32, item.note_top, item.box.r, item.box.b + 2},
                   theme.dim, alpha);
        break;
      }
      case Kind::Gap: break;
    }
  }
}

void Canvas::draw(ID2D1RenderTarget* target, const View& view, const Theme& theme, const Input& input, Size size) {
  ID2D1SolidColorBrush* brush = nullptr;
  if (FAILED(target->CreateSolidColorBrush(d2d(theme.text), &brush)) || brush == nullptr) return;
  const Pen pen{target, brush};
  const auto face = [&](Face f) { return faces_[static_cast<usize>(f)]; };
  target->SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
  target->Clear(d2d(theme.window));
  const bool page_active = !view.sheet;

  // The page, clipped to the window under the tabs.
  target->PushAxisAlignedClip(d2d(Rect{0, kTop, size.w, size.h}), D2D1_ANTIALIAS_MODE_ALIASED);
  paint(target, brush, view.items, theme, input, page_active);
  const float room = size.h - kTop;
  if (view.content_height > room) {
    const float track = room - 8;
    const float thumb = std::max(32.0f, track * room / view.content_height);
    const float at = kTop + 4 + (track - thumb) * input.scroll / (view.content_height - room);
    pen.fill({size.w - 8, at, size.w - 4, at + thumb}, 2.0f, theme.dim, 0.5f);
  }
  target->PopAxisAlignedClip();

  // The header: the mark, the wordmark and the build; then the tabs.
  pen.fill({0, 0, size.w, kTop}, 0, theme.side);
  {
    ID2D1RadialGradientBrush* glow = nullptr;
    ID2D1GradientStopCollection* stops = nullptr;
    const D2D1_GRADIENT_STOP stop[] = {{0.0f, d2d(theme.accent, theme.dark ? 0.20f : 0.10f)},
                                       {1.0f, d2d(theme.accent, 0.0f)}};
    if (SUCCEEDED(target->CreateGradientStopCollection(stop, 2, &stops)) &&
        SUCCEEDED(target->CreateRadialGradientBrush(
            D2D1::RadialGradientBrushProperties(D2D1::Point2F(kPad + 16, 8), D2D1::Point2F(0, 0), 320, 96), stops,
            &glow)))
      target->FillRectangle(d2d(Rect{0, 0, size.w, kTop}), glow);
    if (glow != nullptr) glow->Release();
    if (stops != nullptr) stops->Release();
  }
  pen.line(0, kTop - 0.5f, size.w, kTop - 0.5f, theme.line, 1.0f);
  // The mark: a rounded square of the accent with three bars of a skyline, drawn in code.
  const Rect mark = {kPad, 12, kPad + 32, 44};
  pen.fill(mark, 8, theme.accent);
  pen.fill({mark.l + 7, mark.t + 15, mark.l + 12, mark.b - 7}, 1.5f, theme.on_accent, 0.75f);
  pen.fill({mark.l + 14, mark.t + 8, mark.l + 19, mark.b - 7}, 1.5f, theme.on_accent);
  pen.fill({mark.l + 21, mark.t + 12, mark.l + 26, mark.b - 7}, 1.5f, theme.on_accent, 0.85f);
  // The wordmark: its last word in the accent.
  const std::wstring_view brand = view.brand;
  const usize space = brand.rfind(L' ');
  const std::wstring_view first = space == std::wstring_view::npos ? brand : brand.substr(0, space + 1);
  const std::wstring_view last = space == std::wstring_view::npos ? std::wstring_view() : brand.substr(space + 1);
  const Size brand_s = measure(brand, Face::Brand, 1000);
  const float brand_t = std::floor((kHeaderHeight - brand_s.h) / 2) + 2;
  const float word_l = mark.r + 12;
  pen.text(first, face(Face::Brand), {word_l, brand_t, word_l + 1000, brand_t + 40}, theme.text);
  const float first_w = measure(first, Face::Brand, 1000).w;
  pen.text(last, face(Face::Brand), {word_l + first_w, brand_t, word_l + first_w + 1000, brand_t + 40},
           theme.accent_text);
  // The build, in a chip on the right.
  if (!view.brand_note.empty()) {
    const float most = std::max(0.0f, size.w - 2 * kPad - (word_l + brand_s.w + 24 - kPad));
    const Size s = measure(view.brand_note, Face::Small, 1000);
    const float w = std::min(s.w + 24, most);
    if (w > 48) {
      const Rect chip = {size.w - kPad - w, 16, size.w - kPad, 40};
      pen.fill(chip, 12, theme.field);
      target->PushAxisAlignedClip(d2d(Rect{chip.l + 8, chip.t, chip.r - 8, chip.b}), D2D1_ANTIALIAS_MODE_ALIASED);
      pen.text(view.brand_note, face(Face::Small),
               {chip.l + 12, std::floor(chip.t + (chip.h() - s.h) / 2), chip.l + 2000, chip.b}, theme.dim);
      target->PopAxisAlignedClip();
    }
  }
  for (usize i = 0; i < view.nav.size() && i < view.nav_boxes.size(); ++i) {
    const Rect& r = view.nav_boxes[i];
    const bool chosen = static_cast<int>(i) == view.page;
    const bool hover = page_active && input.hover == "nav" && input.hover_part == static_cast<int>(i);
    const bool down = hover && input.pressed == "nav";
    if (hover && !chosen) pen.fill({r.l, r.t + 4, r.r, r.b - 4}, kRadius, theme.hover, down ? 1.0f : 0.7f);
    const Size s = measure(view.nav[i], Face::Bold, 1000);
    pen.text(view.nav[i], face(Face::Bold), {std::floor(r.l + (r.w() - s.w) / 2), std::floor(r.t + (r.h() - s.h) / 2), r.r + 40, r.b},
             chosen || hover ? theme.text : theme.dim);
    if (chosen) pen.fill({r.l + 12, kTop - 3, r.r - 12, kTop + 1}, 2.0f, theme.accent_text);
    if (chosen && page_active && input.focus_ring && input.focus == "nav")
      pen.stroke({r.l, r.t + 2, r.r, r.b - 2}, kRadius, theme.accent_text, 2.0f);
  }

  // The open list of a choice.
  if (page_active || view.sheet) {
    const Item* const open = input.open.empty() ? nullptr : find_item(view, input.open);
    if (open != nullptr && open->kind == Kind::Choice) {
      const Rect box = popup_box(*open, size);
      const Listing l = listing_of(*open, box.h(), input.open_at);
      if (!view.sheet) {
        pen.shadow(box, kRadius, theme.dark ? 0.5f : 0.12f);
        pen.fill(box, kRadius, theme.dark ? theme.field : theme.card);
        pen.stroke(box, kRadius, theme.line);
        for (int row = 0; row < l.shown; ++row) {
          const int option = l.first + row;
          const Rect r = {box.l + 4, box.t + 4 + static_cast<float>(row) * kOption, box.r - 4,
                          box.t + 4 + static_cast<float>(row + 1) * kOption};
          if (option == input.open_at) pen.fill(r, 6, theme.hover);
          if (option == open->selected) pen.fill({r.l + 2, r.t + 9, r.l + 5, r.b - 9}, 1.5f, theme.accent_text);
          const std::wstring& text = open->options[static_cast<usize>(option)];
          const Size s = measure(text, Face::Body, 1000);
          target->PushAxisAlignedClip(d2d(r), D2D1_ANTIALIAS_MODE_ALIASED);
          pen.text(text, face(option == open->selected ? Face::Bold : Face::Body),
                   {r.l + 16, std::floor(r.t + (kOption - s.h) / 2), r.l + 2000, r.b}, theme.text);
          target->PopAxisAlignedClip();
        }
        if (l.shown < count_of(*open)) {
          const float track = box.h() - 12;
          const float thumb = std::max(18.0f, track * static_cast<float>(l.shown) / static_cast<float>(count_of(*open)));
          const float at = box.t + 6 +
                           (track - thumb) * static_cast<float>(l.first) / static_cast<float>(count_of(*open) - l.shown);
          pen.fill({box.r - 6, at, box.r - 3, at + thumb}, 1.5f, theme.dim, 0.6f);
        }
      }
    }
  }

  // The sheet over the page.
  if (view.sheet) {
    const Sheet& sheet = *view.sheet;
    pen.fill({0, 0, size.w, size.h}, 0, theme.scrim);
    pen.shadow(sheet.box, kCardRadius, 0.5f);
    pen.fill(sheet.box, kCardRadius, theme.dark ? theme.card : theme.window);
    pen.stroke(sheet.box, kCardRadius, theme.line);
    pen.text(sheet.title, face(Face::Title), {sheet.box.l + 32, sheet.box.t + 24, sheet.box.r - 32, sheet.box.t + 56},
             theme.text);
    target->PushAxisAlignedClip(d2d(Rect{sheet.box.l, sheet.box.t + kSheetHead - 8, sheet.box.r, sheet.box.b - 8}),
                                D2D1_ANTIALIAS_MODE_ALIASED);
    paint(target, brush, sheet.items, theme, input, true);
    target->PopAxisAlignedClip();
  }
  brush->Release();
}

const Item* find_item(const View& view, std::string_view id) noexcept {
  if (id.empty()) return nullptr;
  if (view.sheet) {
    for (const Item& item : view.sheet->items)
      if (item.id == id) return &item;
    return nullptr;
  }
  for (const Item& item : view.items)
    if (item.id == id) return &item;
  return nullptr;
}

Hit Canvas::hit(const View& view, const Input& input, Size size, float x, float y) const {
  Hit found;
  const auto in_items = [&](const std::vector<Item>& items) {
    for (const Item& item : items) {
      if (!item.focusable() || !item.control.has(x, y)) continue;
      found.what = Hit::What::Item;
      found.id = item.id;
      for (usize p = 0; p < item.parts.size(); ++p)
        if (item.parts[p].has(x, y)) found.part = static_cast<int>(p);
      return true;
    }
    return false;
  };
  if (view.sheet) {
    if (!view.sheet->box.has(x, y)) {
      found.what = Hit::What::Scrim;
      return found;
    }
    if (y >= view.sheet->box.t + kSheetHead - 6) in_items(view.sheet->items);
    return found;
  }
  if (const Item* const open = input.open.empty() ? nullptr : find_item(view, input.open)) {
    const Rect box = popup_box(*open, size);
    if (box.has(x, y)) {
      const Listing l = listing_of(*open, box.h(), input.open_at);
      const int row = static_cast<int>((y - box.t - 4) / kOption);
      found.what = Hit::What::Popup;
      found.id = open->id;
      found.part = std::clamp(l.first + row, 0, count_of(*open) - 1);
      return found;
    }
  }
  if (y < kTop) {
    for (usize i = 0; i < view.nav_boxes.size(); ++i) {
      if (!view.nav_boxes[i].has(x, y)) continue;
      found.what = Hit::What::Nav;
      found.id = "nav";
      found.part = static_cast<int>(i);
    }
    return found;
  }
  in_items(view.items);
  return found;
}

void Canvas::reveal(const View& view, Size size, Input& input) const {
  const Item* const item = find_item(view, input.focus);
  if (item == nullptr) return;
  if (view.sheet) {
    const float top = view.sheet->box.t + kSheetHead;
    const float bottom = view.sheet->box.b - 16;
    if (item->box.t < top) input.sheet_scroll -= top - item->box.t;
    else if (item->box.b > bottom) input.sheet_scroll += item->box.b - bottom;
    return;
  }
  if (item->box.t < kTop + 16) input.scroll -= kTop + 16 - item->box.t;
  else if (item->box.b > size.h - 16) input.scroll += item->box.b - (size.h - 16);
}

std::vector<std::string> focus_order(const View& view) {
  std::vector<std::string> order;
  if (!view.sheet) order.emplace_back("nav");
  for (const Item& item : view.sheet ? view.sheet->items : view.items)
    if (item.focusable() && !item.id.empty()) order.push_back(item.id);
  return order;
}

std::optional<unsigned> view_key(bool alt, unsigned key) noexcept {
  if (!alt) return key;
  if (key == VK_DOWN) return static_cast<unsigned>(VK_F4);
  return std::nullopt;
}

std::optional<Action> on_key(const View& view, Input& input, unsigned key, bool shift, bool ctrl, bool* handled) {
  *handled = true;
  const int pages = static_cast<int>(view.nav.size());
  // An open list takes the keys first.
  if (!input.open.empty()) {
    const Item* const open = find_item(view, input.open);
    if (open == nullptr) {
      input.open.clear();
    } else {
      const int last = count_of(*open) - 1;
      switch (key) {
        case VK_UP: input.open_at = std::max(0, input.open_at - 1); return std::nullopt;
        case VK_DOWN: input.open_at = std::min(last, input.open_at + 1); return std::nullopt;
        case VK_HOME: input.open_at = 0; return std::nullopt;
        case VK_END: input.open_at = last; return std::nullopt;
        case VK_PRIOR: input.open_at = std::max(0, input.open_at - 8); return std::nullopt;
        case VK_NEXT: input.open_at = std::min(last, input.open_at + 8); return std::nullopt;
        case VK_RETURN:
        case VK_SPACE: {
          Action action{input.open, input.open_at};
          input.open.clear();
          return action;
        }
        case VK_ESCAPE:
        case VK_F4: input.open.clear(); return std::nullopt;
        case VK_TAB: input.open.clear(); break;
        default: return std::nullopt;
      }
    }
  }
  if (key == VK_ESCAPE && view.sheet) return Action{"sheet:cancel", -1};
  if (key == VK_TAB && ctrl && !view.sheet && pages > 0)
    return Action{"nav", (view.page + (shift ? pages - 1 : 1)) % pages};
  const std::vector<std::string> order = focus_order(view);
  if (key == VK_TAB) {
    if (order.empty()) return std::nullopt;
    const auto at = std::find(order.begin(), order.end(), input.focus);
    usize next = 0;
    if (at == order.end()) next = shift ? order.size() - 1 : 0;
    else next = (static_cast<usize>(at - order.begin()) + (shift ? order.size() - 1 : 1)) % order.size();
    input.focus = order[next];
    input.focus_ring = true;
    return std::nullopt;
  }
  if (input.focus == "nav" && !view.sheet) {
    input.focus_ring = true;
    if (key == VK_UP && view.page > 0) return Action{"nav", view.page - 1};
    if (key == VK_DOWN && view.page + 1 < pages) return Action{"nav", view.page + 1};
    if (key == VK_HOME) return Action{"nav", 0};
    if (key == VK_END) return Action{"nav", pages - 1};
  }
  const Item* const item = find_item(view, input.focus);
  if (item != nullptr && item->focusable()) {
    const bool act = key == VK_RETURN || key == VK_SPACE;
    switch (item->kind) {
      case Kind::Button:
        if (act) return Action{item->id, -1};
        break;
      case Kind::Check:
        if (act) return Action{item->id, item->on ? 0 : 1};
        break;
      case Kind::Segments:
        input.focus_ring = true;
        if ((key == VK_LEFT || key == VK_UP) && item->selected > 0) return Action{item->id, item->selected - 1};
        if ((key == VK_RIGHT || key == VK_DOWN) && item->selected + 1 < count_of(*item))
          return Action{item->id, item->selected + 1};
        if (key == VK_LEFT || key == VK_RIGHT || key == VK_UP || key == VK_DOWN) return std::nullopt;
        break;
      case Kind::Choice:
        input.focus_ring = true;
        if (act || key == VK_F4) {
          input.open = item->id;
          input.open_at = std::clamp(item->selected, 0, std::max(0, count_of(*item) - 1));
          return std::nullopt;
        }
        if (key == VK_UP && item->selected > 0) return Action{item->id, item->selected - 1};
        if (key == VK_DOWN && item->selected + 1 < count_of(*item)) return Action{item->id, item->selected + 1};
        if (key == VK_UP || key == VK_DOWN) return std::nullopt;
        break;
      default: break;
    }
  }
  float& scroll = view.sheet ? input.sheet_scroll : input.scroll;
  switch (key) {
    case VK_PRIOR: scroll -= 320; return std::nullopt;
    case VK_NEXT: scroll += 320; return std::nullopt;
    case VK_HOME: scroll = 0; return std::nullopt;
    case VK_END: scroll = 1e9f; return std::nullopt;
    case VK_UP: scroll -= 48; return std::nullopt;
    case VK_DOWN: scroll += 48; return std::nullopt;
    default: break;
  }
  *handled = false;
  return std::nullopt;
}

void on_move(const Hit& hit, const View& view, Input& input) {
  (void)view;
  input.hover = hit.id;
  input.hover_part = hit.part;
  if (hit.what == Hit::What::Popup) input.open_at = hit.part;
}

void on_press(const Hit& hit, const View& view, Input& input) {
  (void)view;
  if (!input.open.empty() && hit.what != Hit::What::Popup) {
    // A press outside an open list closes it; on its own control it is the toggle of on_release.
    if (hit.id != input.open) input.open.clear();
  }
  input.pressed = hit.what == Hit::What::Popup ? "popup" : hit.id;
  if (hit.what == Hit::What::Item || hit.what == Hit::What::Nav) {
    input.focus = hit.id;
    input.focus_ring = false;
  }
}

std::optional<Action> on_release(const Hit& hit, const View& view, Input& input) {
  const std::string pressed = std::move(input.pressed);
  input.pressed.clear();
  if (hit.what == Hit::What::Popup) {
    if (pressed != "popup") return std::nullopt;
    Action action{input.open, hit.part};
    input.open.clear();
    return action;
  }
  if (hit.id.empty() || pressed != hit.id) return std::nullopt;
  if (hit.what == Hit::What::Nav) return Action{"nav", hit.part};
  const Item* const item = find_item(view, hit.id);
  if (item == nullptr || !item->focusable()) return std::nullopt;
  switch (item->kind) {
    case Kind::Button: return Action{item->id, -1};
    case Kind::Check: return Action{item->id, item->on ? 0 : 1};
    case Kind::Segments:
      if (hit.part >= 0 && hit.part != item->selected) return Action{item->id, hit.part};
      return std::nullopt;
    case Kind::Choice:
      if (input.open == item->id) {
        input.open.clear();
      } else {
        input.open = item->id;
        input.open_at = std::clamp(item->selected, 0, std::max(0, count_of(*item) - 1));
      }
      return std::nullopt;
    default: return std::nullopt;
  }
}

void on_wheel(const View& view, Input& input, float lines) {
  input.open.clear();
  if (view.sheet) input.sheet_scroll -= lines * 48;
  else input.scroll -= lines * 48;
}

}  // namespace larp::launcher::ui
