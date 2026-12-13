// The launcher's window contents: a small set of widgets drawn with Direct2D and DirectWrite, laid out in
// device-independent pixels, so one description of a page draws the same into the window (at any monitor
// scale) and into a bitmap (the render test, which makes no window at all).
//
//   View      what a page shows: the navigation, the items of the page top to bottom, and at most one
//             sheet over it (a confirmation with its own items).
//   Input     what the pointer and the keyboard did to it: focus, hover, the open list, the scroll offset.
//   Canvas    measures (layout), draws, and answers what is at a point (hit).
//   on_key, on_click ...   turn keys and clicks into an Action (`id`, `index`) for the page's owner.
//
// Keyboard: Tab and Shift+Tab walk the controls, the arrows move inside the navigation, a row of choices
// and an open list, Space or Enter act, Escape closes a list or a sheet, Ctrl+Tab changes the page.
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "util.h"

struct ID2D1RenderTarget;
struct ID2D1SolidColorBrush;
struct IDWriteFactory;
struct IDWriteTextFormat;

namespace larp::launcher::ui {

struct Color {
  float r = 0, g = 0, b = 0, a = 1;
};
struct Theme {
  bool dark = false;
  // side: the header and the tab bar. accent_hover, accent_down: a primary button under the pointer and pressed.
  // accent_text: the accent where it is text or a thin line. warn_ink, good_ink: a tinted card's edge.
  Color window, side, card, field, text, dim, line, accent, on_accent, hover, warn, good, scrim;
  Color accent_hover, accent_down, accent_text, warn_ink, good_ink;
};
[[nodiscard]] Theme theme_of(bool dark) noexcept;

struct Rect {
  float l = 0, t = 0, r = 0, b = 0;
  [[nodiscard]] bool has(float x, float y) const noexcept { return x >= l && x < r && y >= t && y < b; }
  [[nodiscard]] float w() const noexcept { return r - l; }
  [[nodiscard]] float h() const noexcept { return b - t; }
};
struct Size {
  float w = 0, h = 0;
};

enum class Kind : unsigned char {
  Heading,   // the page's title
  Group,     // a heading inside the page
  Text,      // a paragraph
  Dim,       // a paragraph in the smaller, quieter face
  Mono,      // lines of a file or a program's output, in a card
  Fact,      // a name and its text: `text` and `note`
  Banner,    // a paragraph in a tinted card (`tone`)
  Button,    // buttons that follow each other share a line
  Choice,    // a label and a list to pick one of `options` from
  Segments,  // a label and a few `options` side by side
  Check,     // a tick box with its text
  Gap,
  Hero,      // a large card: a title (`text`), a line (`note`) and tags (`options`); a `big` Button right after it
             // is placed inside it
  Card,      // a card with a title (`text`) and a paragraph (`note`); the buttons right after it go inside it
};
enum class Tone : unsigned char { Plain, Good, Warn };

struct Item {
  Kind kind = Kind::Text;
  std::string id;      // of a control: what its Action carries
  std::wstring text;   // the label, or the paragraph
  std::wstring note;   // a quieter line under a control; a Fact's text
  std::vector<std::wstring> options;
  int selected = 0;
  bool on = false;       // Check
  bool enabled = true;
  bool primary = false;  // Button
  bool big = false;      // Button: the page's one large button
  Tone tone = Tone::Plain;
  bool localize = true;  // false for upstream release notes and raw tool output
  // Set by Canvas::layout.
  Rect box;                 // everything of the item
  Rect control;             // what is clicked and gets the focus ring
  std::vector<Rect> parts;  // Segments: each option
  float note_top = 0;

  [[nodiscard]] bool focusable() const noexcept {
    return enabled && (kind == Kind::Button || kind == Kind::Choice || kind == Kind::Segments || kind == Kind::Check);
  }
};

struct Sheet {
  std::wstring title;
  std::vector<Item> items;
  Rect box;
  float content_height = 0;
};

struct View {
  std::wstring brand;       // the wordmark, text only
  std::wstring brand_note;  // the build, beside it
  std::vector<std::wstring> nav;  // the tabs under the header
  int page = 0;
  std::vector<Item> items;
  std::optional<Sheet> sheet;
  // Set by Canvas::layout.
  std::vector<Rect> nav_boxes;
  float content_height = 0;
};

struct Input {
  std::string focus;        // an item's id, or "nav"
  bool focus_ring = false;  // the focus came from the keyboard
  std::string hover;
  int hover_part = -1;
  std::string pressed;
  std::string open;  // the Choice whose list is open
  int open_at = 0;   // the option under the keyboard or the pointer
  float scroll = 0;
  float sheet_scroll = 0;
};

struct Action {
  std::string id;  // "nav" with the page's index; "sheet:cancel" for Escape in a sheet
  int index = -1;
};

struct Hit {
  enum class What : unsigned char { None, Nav, Item, Popup, Scrim } what = What::None;
  std::string id;
  int part = -1;
};

class Canvas {
 public:
  Canvas();
  ~Canvas();
  Canvas(const Canvas&) = delete;
  Canvas& operator=(const Canvas&) = delete;

  [[nodiscard]] Result<void> init();
  // Places everything for a window of `size` and keeps the scroll offsets inside the page.
  void layout(View& view, Size size, Input& input);
  void draw(ID2D1RenderTarget* target, const View& view, const Theme& theme, const Input& input, Size size);
  [[nodiscard]] Hit hit(const View& view, const Input& input, Size size, float x, float y) const;
  // Scrolls so that the focused control is inside the window.
  void reveal(const View& view, Size size, Input& input) const;

 private:
  enum class Face : unsigned char { Body, Small, Bold, Heading, Mono, Brand, Big, Caps, Title, Count };
  [[nodiscard]] Size measure(std::wstring_view text, Face face, float width) const;
  float place(std::vector<Item>& items, float x, float y, float width);
  void paint(ID2D1RenderTarget* target, ID2D1SolidColorBrush* brush, const std::vector<Item>& items, const Theme& theme,
             const Input& input, bool active);
  [[nodiscard]] Rect popup_box(const Item& item, Size size) const;

  IDWriteFactory* dwrite_ = nullptr;
  IDWriteTextFormat* faces_[static_cast<int>(Face::Count)] = {};
};

// The controls that take the focus, in Tab order: the sheet's alone while one is open.
[[nodiscard]] std::vector<std::string> focus_order(const View& view);
[[nodiscard]] const Item* find_item(const View& view, std::string_view id) noexcept;

// The key a key-down message gives the view: a plain key as it is; with Alt (WM_SYSKEYDOWN) only Alt+Down,
// which opens a list as F4 does. Every other Alt key is none: it stays Windows' own (Alt+F4 closes the window,
// Alt+Space opens its menu). A key the view does not take goes to Windows as it came, never as the F4 it
// stood for: Alt+Down with no list in focus did nothing, and must not become Alt+F4.
[[nodiscard]] std::optional<unsigned> view_key(bool alt, unsigned key) noexcept;
// A key (a virtual-key code) and what it does. `handled` says whether the key was the view's.
[[nodiscard]] std::optional<Action> on_key(const View& view, Input& input, unsigned key, bool shift, bool ctrl,
                                           bool* handled);
// The pointer: moved, pressed, released (which acts), and the wheel (`lines` up is positive).
void on_move(const Hit& hit, const View& view, Input& input);
void on_press(const Hit& hit, const View& view, Input& input);
[[nodiscard]] std::optional<Action> on_release(const Hit& hit, const View& view, Input& input);
void on_wheel(const View& view, Input& input, float lines);

// The header (the wordmark) and the tab bar over the page; the page uses the whole width below them.
inline constexpr float kHeaderHeight = 56.0f;
inline constexpr float kTabsHeight = 48.0f;
inline constexpr float kTop = kHeaderHeight + kTabsHeight;
inline constexpr float kPageLeft = 0.0f;
inline constexpr float kMinWidth = 820.0f;
inline constexpr float kMinHeight = 560.0f;

}  // namespace larp::launcher::ui
