// LarpCity Neo's launcher (LarpNeo.exe, in the package's folder beside bin\): a window over what the
// package's own launchers do. It is never needed: series-x.cmd, series-s.cmd and bin\launch.ps1 work
// without it, and it starts larp.exe exactly as they do (launch.h).
//
//   LarpNeo.exe                      the window
//   LarpNeo.exe --play [--series-x|--series-s] [--input auto|gamepad|kbm] [--intro|--no-intro]
//                                    no window: starts the game with the Play page's choices (or the ones
//                                    named), waits, and ends with larp.exe's exit code (2: not started)
//   LarpNeo.exe --render-test <dir>  no window: draws every page into PNG files (render_test.cpp)
//   --root <dir>                     the package's folder, instead of the program's own (for the tests)
//   --launcher-language auto|en|zh-CN
//                                    this window's language only; auto follows the Windows UI language
//
// No network unless "Check for a new Neo test" is pressed; no administrator rights unless the NVIDIA shader
// heap button is pressed; nothing is written outside the package's folder.
#include <windows.h>

#include <d2d1.h>
#include <dwmapi.h>
#include <objbase.h>
#include <shellapi.h>
#include <windowsx.h>

#include <cstdio>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "app.h"
#include "localization.h"
#include "render_test.h"
#include "ui.h"

namespace larp::launcher {

namespace {

constexpr UINT kCall = WM_APP + 1;
constexpr wchar_t kClass[] = L"LarpNeoLauncher";

ui::Theme system_theme() {
  HIGHCONTRASTW contrast{};
  contrast.cbSize = sizeof contrast;
  if (SystemParametersInfoW(SPI_GETHIGHCONTRAST, sizeof contrast, &contrast, 0) != 0 &&
      (contrast.dwFlags & HCF_HIGHCONTRASTON) != 0) {
    // Windows' own contrast colours, whatever they are.
    const auto sys = [](int index) {
      const COLORREF c = GetSysColor(index);
      return ui::Color{GetRValue(c) / 255.0f, GetGValue(c) / 255.0f, GetBValue(c) / 255.0f, 1.0f};
    };
    ui::Theme t = ui::theme_of(true);
    t.window = t.side = t.card = t.field = t.warn = t.good = sys(COLOR_WINDOW);
    t.text = t.dim = t.line = t.warn_ink = t.good_ink = sys(COLOR_WINDOWTEXT);
    t.accent = t.hover = t.accent_hover = t.accent_down = t.accent_text = sys(COLOR_HIGHLIGHT);
    t.on_accent = sys(COLOR_HIGHLIGHTTEXT);
    return t;
  }
  // The launcher is dark whatever the system's apps are: one look, the one its pages are drawn for.
  return ui::theme_of(true);
}

struct Window {
  HWND hwnd = nullptr;
  App* app = nullptr;
  ui::Canvas canvas;
  ui::View view;
  ui::Input input;
  ui::Theme theme;
  ID2D1Factory* factory = nullptr;
  ID2D1HwndRenderTarget* target = nullptr;
  float scale = 1.0f;  // pixels to a device-independent pixel
  bool tracking = false;
  bool close_when_ended = false;

  [[nodiscard]] ui::Size size() const {
    RECT r{};
    GetClientRect(hwnd, &r);
    return {static_cast<float>(r.right) / scale, static_cast<float>(r.bottom) / scale};
  }

  // The frame Windows draws: dark, with round corners and Mica on Windows 11. An attribute this Windows does not
  // know is refused and changes nothing, so Windows 10 keeps its own frame (dark from 1809 on).
  void title_bar() const {
    const BOOL dark = theme.dark ? TRUE : FALSE;
    if (FAILED(DwmSetWindowAttribute(hwnd, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof dark)))
      DwmSetWindowAttribute(hwnd, 19 /* the same before Windows 10 20H1 */, &dark, sizeof dark);
    const int corners = 2;  // DWMWCP_ROUND
    DwmSetWindowAttribute(hwnd, 33 /* DWMWA_WINDOW_CORNER_PREFERENCE */, &corners, sizeof corners);
    const int backdrop = 2;  // DWMSBT_MAINWINDOW: Mica
    DwmSetWindowAttribute(hwnd, 38 /* DWMWA_SYSTEMBACKDROP_TYPE */, &backdrop, sizeof backdrop);
  }

  // The view anew from the state, placed for the window as it is.
  void refresh() {
    view = app->view();
    if (ui::find_item(view, input.open) == nullptr) input.open.clear();
    canvas.layout(view, size(), input);
    InvalidateRect(hwnd, nullptr, FALSE);
  }

  void act(const std::optional<ui::Action>& action) {
    if (action) {
      const Page before = app->s.page;
      const SheetKind sheet = app->s.sheet;
      app->act(*action);
      if (app->s.page != before) input.scroll = 0;
      if (app->s.sheet != sheet) {
        input.sheet_scroll = 0;
        // A sheet takes the focus to its first control and gives it back to the page.
        input.focus.clear();
      }
    }
    refresh();
  }

  void paint() {
    if (target == nullptr) {
      RECT r{};
      GetClientRect(hwnd, &r);
      const D2D1_RENDER_TARGET_PROPERTIES props = D2D1::RenderTargetProperties(
          D2D1_RENDER_TARGET_TYPE_DEFAULT, D2D1::PixelFormat(DXGI_FORMAT_UNKNOWN, D2D1_ALPHA_MODE_IGNORE));
      if (FAILED(factory->CreateHwndRenderTarget(
              props, D2D1::HwndRenderTargetProperties(hwnd, D2D1::SizeU(static_cast<UINT32>(r.right),
                                                                        static_cast<UINT32>(r.bottom))),
              &target)))
        target = nullptr;
      if (target != nullptr) target->SetDpi(96.0f * scale, 96.0f * scale);
    }
    if (target != nullptr) {
      target->BeginDraw();
      canvas.draw(target, view, theme, input, size());
      if (target->EndDraw() == D2DERR_RECREATE_TARGET) {
        target->Release();
        target = nullptr;
      }
    }
    ValidateRect(hwnd, nullptr);
  }
};

LRESULT CALLBACK window_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam) {
  auto* const w = reinterpret_cast<Window*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
  if (w == nullptr) return DefWindowProcW(hwnd, message, wparam, lparam);
  const auto point = [&](float* x, float* y) {
    *x = static_cast<float>(GET_X_LPARAM(lparam)) / w->scale;
    *y = static_cast<float>(GET_Y_LPARAM(lparam)) / w->scale;
  };
  switch (message) {
    case WM_PAINT: w->paint(); return 0;
    case WM_ERASEBKGND: return 1;
    case WM_SIZE:
      if (w->target != nullptr) w->target->Resize(D2D1::SizeU(LOWORD(lparam), HIWORD(lparam)));
      w->canvas.layout(w->view, w->size(), w->input);
      InvalidateRect(hwnd, nullptr, FALSE);
      return 0;
    case WM_DPICHANGED: {
      w->scale = static_cast<float>(HIWORD(wparam)) / 96.0f;
      if (w->target != nullptr) w->target->SetDpi(96.0f * w->scale, 96.0f * w->scale);
      const RECT* const r = reinterpret_cast<const RECT*>(lparam);
      SetWindowPos(hwnd, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top,
                   SWP_NOZORDER | SWP_NOACTIVATE);
      return 0;
    }
    case WM_GETMINMAXINFO: {
      auto* const info = reinterpret_cast<MINMAXINFO*>(lparam);
      info->ptMinTrackSize.x = static_cast<LONG>(ui::kMinWidth * w->scale);
      info->ptMinTrackSize.y = static_cast<LONG>(ui::kMinHeight * w->scale);
      return 0;
    }
    case WM_SETTINGCHANGE:
    case WM_SYSCOLORCHANGE:
      w->theme = system_theme();
      w->title_bar();
      InvalidateRect(hwnd, nullptr, FALSE);
      return 0;
    case WM_MOUSEMOVE: {
      if (!w->tracking) {
        TRACKMOUSEEVENT track{sizeof track, TME_LEAVE, hwnd, 0};
        TrackMouseEvent(&track);
        w->tracking = true;
      }
      float x = 0, y = 0;
      point(&x, &y);
      const std::string hover = w->input.hover;
      const int part = w->input.hover_part;
      const int at = w->input.open_at;
      ui::on_move(w->canvas.hit(w->view, w->input, w->size(), x, y), w->view, w->input);
      if (hover != w->input.hover || part != w->input.hover_part || at != w->input.open_at)
        InvalidateRect(hwnd, nullptr, FALSE);
      return 0;
    }
    case WM_MOUSELEAVE:
      w->tracking = false;
      w->input.hover.clear();
      w->input.hover_part = -1;
      InvalidateRect(hwnd, nullptr, FALSE);
      return 0;
    case WM_LBUTTONDOWN: {
      float x = 0, y = 0;
      point(&x, &y);
      SetCapture(hwnd);
      ui::on_press(w->canvas.hit(w->view, w->input, w->size(), x, y), w->view, w->input);
      InvalidateRect(hwnd, nullptr, FALSE);
      return 0;
    }
    case WM_LBUTTONUP: {
      float x = 0, y = 0;
      point(&x, &y);
      ReleaseCapture();
      w->act(ui::on_release(w->canvas.hit(w->view, w->input, w->size(), x, y), w->view, w->input));
      return 0;
    }
    case WM_MOUSEWHEEL:
      ui::on_wheel(w->view, w->input, static_cast<float>(GET_WHEEL_DELTA_WPARAM(wparam)) / WHEEL_DELTA);
      w->canvas.layout(w->view, w->size(), w->input);
      InvalidateRect(hwnd, nullptr, FALSE);
      return 0;
    case WM_SYSKEYDOWN:
    case WM_KEYDOWN: {
      // Alt+Down opens a list, as in Windows' own. A key the view does not take goes on to Windows as it came
      // (wparam is never changed here): Alt+Down handed on as Alt+F4 closed the launcher (exit code 0)
      // whenever no list had the focus, as on a first start.
      const std::optional<unsigned> key = ui::view_key(message == WM_SYSKEYDOWN, static_cast<unsigned>(wparam));
      if (!key) break;
      bool handled = false;
      const std::string focus = w->input.focus;
      const std::optional<ui::Action> action = ui::on_key(w->view, w->input, *key, GetKeyState(VK_SHIFT) < 0,
                                                          GetKeyState(VK_CONTROL) < 0, &handled);
      if (!handled) break;
      w->act(action);
      if (focus != w->input.focus || action) {
        w->canvas.reveal(w->view, w->size(), w->input);
        w->canvas.layout(w->view, w->size(), w->input);
      }
      return 0;
    }
    case WM_KILLFOCUS:
      w->input.open.clear();
      w->input.pressed.clear();
      InvalidateRect(hwnd, nullptr, FALSE);
      return 0;
    case kCall: {
      auto* const call = reinterpret_cast<std::function<void(App&)>*>(lparam);
      (*call)(*w->app);
      delete call;
      w->refresh();
      if (w->close_when_ended && w->app->s.run != Run::Running) DestroyWindow(hwnd);
      return 0;
    }
    case WM_CLOSE:
      // While the game runs the launcher stays until it has ended (it still has the log to finish), out of sight.
      if (w->app->s.run == Run::Running) {
        w->close_when_ended = true;
        ShowWindow(hwnd, SW_HIDE);
        return 0;
      }
      DestroyWindow(hwnd);
      return 0;
    case WM_DESTROY: PostQuitMessage(0); return 0;
    default: break;
  }
  return DefWindowProcW(hwnd, message, wparam, lparam);
}

int run_window(const Path& root, HINSTANCE instance, int show) {
  // Per-monitor v2, as the manifest says; this holds also for a copy whose manifest was lost. It fails when the
  // manifest set it already, which is the same.
  SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
  Window w;
  if (FAILED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, &w.factory)) || !w.canvas.init()) return 3;

  WNDCLASSEXW cls{};
  cls.cbSize = sizeof cls;
  cls.lpfnWndProc = window_proc;
  cls.hInstance = instance;
  cls.hCursor = LoadCursorW(nullptr, IDC_ARROW);
  cls.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
  cls.lpszClassName = kClass;
  if (RegisterClassExW(&cls) == 0) return 3;
  const HWND hwnd = CreateWindowExW(0, kClass, L"LarpCity Neo", WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
                                    1040, 720, nullptr, nullptr, instance, nullptr);
  if (hwnd == nullptr) return 3;
  w.hwnd = hwnd;
  w.scale = static_cast<float>(GetDpiForWindow(hwnd)) / 96.0f;
  SetWindowPos(hwnd, nullptr, 0, 0, static_cast<int>(1040 * w.scale), static_cast<int>(720 * w.scale),
               SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);

  App app(root, [hwnd](std::function<void(App&)> call) {
    auto* const boxed = new std::function<void(App&)>(std::move(call));
    if (PostMessageW(hwnd, kCall, 0, reinterpret_cast<LPARAM>(boxed)) == 0) delete boxed;
  });
  app.window = hwnd;
  app.load();
  app.s.modes = display_modes();
  app.s.mode_now = display_now();
  app.ask_commands();
  CreateDirectoryW((root / L"mods").c_str(), nullptr);  // where larp.exe looks for mods; empty until the player adds one
  w.app = &app;
  w.theme = system_theme();
  w.title_bar();
  SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(&w));
  w.refresh();
  ShowWindow(hwnd, show);
  UpdateWindow(hwnd);

  MSG message{};
  while (GetMessageW(&message, nullptr, 0, 0) > 0) {
    TranslateMessage(&message);
    DispatchMessageW(&message);
  }
  SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
  if (w.target != nullptr) w.target->Release();
  w.factory->Release();
  return 0;
}

}  // namespace

}  // namespace larp::launcher

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
  using namespace larp::launcher;
  int argc = 0;
  wchar_t** const argv = CommandLineToArgvW(GetCommandLineW(), &argc);
  std::vector<std::wstring> args;
  for (int i = 1; argv != nullptr && i < argc; ++i) args.emplace_back(argv[i]);
  if (argv != nullptr) LocalFree(argv);

  Path root = own_folder();
  std::optional<Path> render;
  bool play = false;
  std::optional<Console> console;
  std::optional<Input> input;
  std::optional<bool> intro;
  std::wstring launcher_language = L"auto";
  for (usize i = 0; i < args.size(); ++i) {
    const std::wstring& a = args[i];
    const bool more = i + 1 < args.size();
    if (a == L"--root" && more) root = args[++i];
    else if (a == L"--render-test" && more) render = args[++i];
    else if (a == L"--play") play = true;
    else if (a == L"--series-x") console = Console::SeriesX;
    else if (a == L"--series-s") console = Console::SeriesS;
    else if (a == L"--input" && more) input = input_of(utf8(args[++i]));
    else if (a == L"--intro") intro = true;
    else if (a == L"--no-intro") intro = false;
    else if (a == L"--launcher-language") {
      if (!more) {
        std::fprintf(stderr, "LarpNeo: --launcher-language requires auto, en or zh-CN\n");
        return 2;
      }
      launcher_language = args[++i];
    }
  }

  wchar_t windows_language[LOCALE_NAME_MAX_LENGTH]{};
  (void)LCIDToLocaleName(MAKELCID(GetUserDefaultUILanguage(), SORT_DEFAULT), windows_language,
                         LOCALE_NAME_MAX_LENGTH, 0);
  if (!localization::select(launcher_language, windows_language)) {
    std::fprintf(stderr, "LarpNeo: --launcher-language is auto, en or zh-CN\n");
    return 2;
  }

  const HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
  int result = 0;
  if (render) {
    result = render_test(*render);
  } else if (play) {
    App app(root, {});
    app.load();
    // As the script's Write-Warning: a line of options.ini it leaves out.
    for (const std::string& warning : app.s.options_warnings) std::fprintf(stderr, "WARNING: %s\n", warning.c_str());
    if (console) app.s.console = *console;
    if (input) app.s.input = *input;
    if (intro) app.s.intro = *intro;
    const Result<RunEnd> end = app.play_and_wait();
    if (end) {
      result = static_cast<int>(end->exit_code);
    } else {
      std::fprintf(stderr, "LarpNeo: the game was not started: %s\n", end.error().c_str());
      result = 2;
    }
  } else {
    result = run_window(root, instance, show);
  }
  if (SUCCEEDED(com)) CoUninitialize();
  return result;
}
