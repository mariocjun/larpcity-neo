#include "shell.h"
#include "localization.h"

#include <windows.h>

#include <objbase.h>
#include <shellapi.h>
#include <shobjidl.h>
#include <winhttp.h>

#include <algorithm>
#include <format>
#include <system_error>

#include "release.h"

namespace larp::launcher {

namespace {

u64 number_of(const FILETIME& t) noexcept { return (u64{t.dwHighDateTime} << 32) | t.dwLowDateTime; }

std::string windows_error(std::string_view what) { return std::format("{}: Windows error {}", what, GetLastError()); }

HANDLE inheritable_file(const Path& file, DWORD access, DWORD creation) {
  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof sa;
  sa.bInheritHandle = TRUE;
  return CreateFileW(file.c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, &sa, creation,
                     FILE_ATTRIBUTE_NORMAL, nullptr);
}

// CreateProcess with exactly these three handles inherited and no window of its own.
Result<PROCESS_INFORMATION> start(const Path& exe, std::span<const std::wstring> args, const Path& cwd,
                                  const std::map<std::wstring, std::wstring>& env, HANDLE in, HANDLE out, HANDLE err) {
  std::wstring line = command_line(exe, args);
  const std::vector<std::wstring> parent = own_environment();
  std::vector<wchar_t> block = environment_block(parent, env);

  HANDLE handles[3] = {in, out, err};
  // The same handle twice in the list is refused.
  DWORD count = 0;
  HANDLE unique[3] = {};
  for (const HANDLE h : handles)
    if (std::find(unique, unique + count, h) == unique + count) unique[count++] = h;
  SIZE_T size = 0;
  InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
  std::vector<unsigned char> buffer(size);
  const auto list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(buffer.data());
  if (InitializeProcThreadAttributeList(list, 1, 0, &size) == 0) return fail(windows_error("could not start larp.exe"));
  if (UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, unique, count * sizeof(HANDLE), nullptr,
                                nullptr) == 0) {
    DeleteProcThreadAttributeList(list);
    return fail(windows_error("could not start larp.exe"));
  }
  STARTUPINFOEXW si{};
  si.StartupInfo.cb = sizeof si;
  si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  si.StartupInfo.hStdInput = in;
  si.StartupInfo.hStdOutput = out;
  si.StartupInfo.hStdError = err;
  si.lpAttributeList = list;
  PROCESS_INFORMATION pi{};
  const BOOL ok = CreateProcessW(exe.c_str(), line.data(), nullptr, nullptr, TRUE,
                                 CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW,
                                 block.data(), cwd.c_str(), &si.StartupInfo, &pi);
  const std::string error = ok ? std::string() : windows_error(std::format("could not start {}", utf8(exe)));
  DeleteProcThreadAttributeList(list);
  if (!ok) return fail(error);
  return pi;
}

std::string first_line(const Path& file) {
  const Result<std::string> text = read_file(file, 4u << 20);
  if (!text) return {};
  const std::vector<std::string_view> lines = lines_of(without_bom(*text));
  return lines.empty() ? std::string() : std::string(trim(lines.front()));
}

}  // namespace

u64 file_time_now() {
  FILETIME now{};
  GetSystemTimeAsFileTime(&now);
  return number_of(now);
}

std::string clock_text() {
  SYSTEMTIME now{};
  GetLocalTime(&now);
  return std::format("{:02}:{:02}", now.wHour, now.wMinute);
}

std::string file_time_text(const Path& file) {
  WIN32_FILE_ATTRIBUTE_DATA data{};
  if (GetFileAttributesExW(file.c_str(), GetFileExInfoStandard, &data) == 0) return {};
  SYSTEMTIME utc{};
  SYSTEMTIME local{};
  if (FileTimeToSystemTime(&data.ftLastWriteTime, &utc) == 0 ||
      SystemTimeToTzSpecificLocalTime(nullptr, &utc, &local) == 0)
    return {};
  return std::format("{:04}-{:02}-{:02} {:02}:{:02}", local.wYear, local.wMonth, local.wDay, local.wHour,
                     local.wMinute);
}

std::optional<Path> newest_crash(const Path& logs, u64 since) {
  WIN32_FIND_DATAW found{};
  const HANDLE find = FindFirstFileW((logs / L"crash-*.txt").c_str(), &found);
  if (find == INVALID_HANDLE_VALUE) return std::nullopt;
  std::optional<Path> best;
  u64 best_time = 0;
  do {
    if ((found.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) continue;
    const u64 written = number_of(found.ftLastWriteTime);
    if (written < since || (best && written < best_time)) continue;
    best = logs / found.cFileName;
    best_time = written;
  } while (FindNextFileW(find, &found) != 0);
  FindClose(find);
  return best;
}

Result<RunEnd> run_game(const LaunchPlan& plan, const std::function<void(u32)>& started) {
  for (const Path& folder : plan.folders) {
    std::error_code ec;
    std::filesystem::create_directories(folder, ec);
    if (ec) return fail(std::format("could not make {}: {}", utf8(folder), ec.message()));
  }
  if (!is_file(plan.exe)) return fail(std::format("{} is not there", utf8(plan.exe)));
  Path err_log = plan.log;
  err_log += L".err";
  const HANDLE out = inheritable_file(plan.log, GENERIC_WRITE, CREATE_ALWAYS);
  const HANDLE err = inheritable_file(err_log, GENERIC_WRITE, CREATE_ALWAYS);
  const HANDLE in = inheritable_file(L"NUL", GENERIC_READ, OPEN_EXISTING);
  const auto close_all = [&] {
    for (const HANDLE h : {out, err, in})
      if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
  };
  if (out == INVALID_HANDLE_VALUE || err == INVALID_HANDLE_VALUE || in == INVALID_HANDLE_VALUE) {
    std::string text = windows_error(std::format("could not write {}", utf8(plan.log)));
    close_all();
    return fail(std::move(text));
  }
  // A second before the start: a file time is coarser than the clock on some drives.
  const u64 since = file_time_now() - 10'000'000;
  Result<PROCESS_INFORMATION> process = start(plan.exe, plan.args, plan.cwd, plan.env, in, out, err);
  close_all();
  if (!process) {
    DeleteFileW(err_log.c_str());
    return std::unexpected(process.error());
  }
  if (started) started(process->dwProcessId);
  const ULONGLONG began = GetTickCount64();
  WaitForSingleObject(process->hProcess, INFINITE);
  const ULONGLONG seconds = (GetTickCount64() - began) / 1000;
  RunEnd end;
  DWORD code = 0;
  GetExitCodeProcess(process->hProcess, &code);
  end.exit_code = code;
  CloseHandle(process->hThread);
  CloseHandle(process->hProcess);

  // stderr after stdout in the one log, as the script leaves it; then one line of the launcher's own with
  // how the run ended. An end that leaves no crash file (a fail-fast, a kill from outside) is in the log so.
  std::string tail;
  if (Result<std::string> said = read_file(err_log, 256u << 20)) tail = std::move(*said);
  if (!tail.empty() && tail.back() != '\n') tail += "\r\n";
  tail += std::format("launcher: larp.exe exited 0x{:08X} after {} s\r\n", end.exit_code, seconds);
  const HANDLE log = CreateFileW(plan.log.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ, nullptr, OPEN_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL, nullptr);
  if (log != INVALID_HANDLE_VALUE) {
    usize at = 0;
    while (at < tail.size()) {
      DWORD put = 0;
      const DWORD want = static_cast<DWORD>(std::min<usize>(tail.size() - at, 1u << 20));
      if (WriteFile(log, tail.data() + at, want, &put, nullptr) == 0 || put == 0) break;
      at += put;
    }
    CloseHandle(log);
  }
  DeleteFileW(err_log.c_str());

  if (end.exit_code != 0) {
    if (std::optional<Path> crash = newest_crash(plan.log.parent_path(), since)) {
      end.crash_line = first_line(*crash);
      end.crash_file = std::move(*crash);
    }
  }
  return end;
}

Result<Said> run_and_read(const Path& exe, std::span<const std::wstring> args, const Path& cwd,
                          const std::map<std::wstring, std::wstring>& env, u32 timeout_ms) {
  if (!is_file(exe)) return fail(std::format("{} is not there", utf8(exe)));
  SECURITY_ATTRIBUTES sa{};
  sa.nLength = sizeof sa;
  sa.bInheritHandle = TRUE;
  HANDLE read = nullptr;
  HANDLE write = nullptr;
  if (CreatePipe(&read, &write, &sa, 0) == 0) return fail(windows_error("could not make a pipe"));
  SetHandleInformation(read, HANDLE_FLAG_INHERIT, 0);
  const HANDLE in = inheritable_file(L"NUL", GENERIC_READ, OPEN_EXISTING);
  Result<PROCESS_INFORMATION> process = start(exe, args, cwd, env, in, write, write);
  CloseHandle(write);
  if (in != INVALID_HANDLE_VALUE) CloseHandle(in);
  if (!process) {
    CloseHandle(read);
    return std::unexpected(process.error());
  }
  Said said;
  const ULONGLONG began = GetTickCount64();
  bool timed_out = false;
  while (true) {
    DWORD ready = 0;
    const bool open = PeekNamedPipe(read, nullptr, 0, nullptr, &ready, nullptr) != 0;
    if (open && ready > 0) {
      char chunk[4096];
      DWORD got = 0;
      if (ReadFile(read, chunk, std::min<DWORD>(ready, sizeof chunk), &got, nullptr) != 0 && got > 0 &&
          said.text.size() < (1u << 20))
        said.text.append(chunk, got);
      continue;
    }
    if (!open) break;
    if (WaitForSingleObject(process->hProcess, 15) == WAIT_OBJECT_0) {
      // What it wrote last may still be in the pipe.
      if (PeekNamedPipe(read, nullptr, 0, nullptr, &ready, nullptr) != 0 && ready > 0) continue;
      break;
    }
    if (GetTickCount64() - began > timeout_ms) {
      TerminateProcess(process->hProcess, 1);
      timed_out = true;
      break;
    }
  }
  WaitForSingleObject(process->hProcess, 2000);
  DWORD code = 0;
  GetExitCodeProcess(process->hProcess, &code);
  said.exit_code = code;
  CloseHandle(process->hThread);
  CloseHandle(process->hProcess);
  CloseHandle(read);
  if (timed_out) return fail(std::format("{} did not finish in {} seconds", utf8(exe.filename()), timeout_ms / 1000));
  return said;
}

Result<u32> run_elevated(const Path& exe, std::span<const std::wstring> args, void* owner) {
  std::wstring params;
  for (const std::wstring& arg : args) {
    if (!params.empty()) params.push_back(L' ');
    params += quote_arg(arg);
  }
  const std::wstring folder = exe.parent_path().native();
  // The shell wants COM on the thread that asks; a thread that has it already is left as it is.
  const HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
  struct Leave {
    HRESULT com;
    ~Leave() {
      if (SUCCEEDED(com)) CoUninitialize();
    }
  } leave{com};
  SHELLEXECUTEINFOW info{};
  info.cbSize = sizeof info;
  info.fMask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC | SEE_MASK_NO_CONSOLE;
  info.hwnd = static_cast<HWND>(owner);
  info.lpVerb = L"runas";
  info.lpFile = exe.c_str();
  info.lpParameters = params.c_str();
  info.lpDirectory = folder.c_str();
  info.nShow = SW_HIDE;
  if (ShellExecuteExW(&info) == 0) {
    if (GetLastError() == ERROR_CANCELLED) return fail("Not done: the administrator prompt was declined.");
    return fail(windows_error("could not start it as administrator"));
  }
  if (info.hProcess == nullptr) return fail("could not start it as administrator");
  const DWORD waited = WaitForSingleObject(info.hProcess, 120'000);
  DWORD code = 1;
  GetExitCodeProcess(info.hProcess, &code);
  CloseHandle(info.hProcess);
  if (waited != WAIT_OBJECT_0) return fail("it did not finish in two minutes");
  return static_cast<u32>(code);
}

void open_path(const Path& path) { ShellExecuteW(nullptr, L"open", path.c_str(), nullptr, nullptr, SW_SHOWNORMAL); }

void open_page(std::string_view url) {
  if (!url.starts_with("https://") || url.find_first_of(" \"'<>\r\n\t") != std::string_view::npos) return;
  ShellExecuteW(nullptr, L"open", wide(url).c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

std::optional<Path> pick_folder(void* owner, std::wstring_view title) {
  IFileOpenDialog* dialog = nullptr;
  if (FAILED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog))) ||
      dialog == nullptr)
    return std::nullopt;
  std::optional<Path> picked;
  FILEOPENDIALOGOPTIONS options = 0;
  dialog->GetOptions(&options);
  dialog->SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
  const std::wstring text = localization::text(title);
  dialog->SetTitle(text.c_str());
  if (SUCCEEDED(dialog->Show(static_cast<HWND>(owner)))) {
    IShellItem* item = nullptr;
    if (SUCCEEDED(dialog->GetResult(&item)) && item != nullptr) {
      PWSTR path = nullptr;
      if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path)) && path != nullptr) {
        picked = Path(path);
        CoTaskMemFree(path);
      }
      item->Release();
    }
  }
  dialog->Release();
  return picked;
}

std::vector<Mode> display_modes() {
  std::vector<Mode> modes;
  DEVMODEW mode{};
  mode.dmSize = sizeof mode;
  for (DWORD i = 0; EnumDisplaySettingsW(nullptr, i, &mode) != 0; ++i) {
    const Mode m{mode.dmPelsWidth, mode.dmPelsHeight};
    bool have = false;
    for (const Mode& other : modes) have = have || (other.width == m.width && other.height == m.height);
    if (!have) modes.push_back(m);
  }
  return modes;
}

Mode display_now() {
  DEVMODEW mode{};
  mode.dmSize = sizeof mode;
  if (EnumDisplaySettingsW(nullptr, ENUM_CURRENT_SETTINGS, &mode) == 0) return {};
  return {mode.dmPelsWidth, mode.dmPelsHeight};
}

bool system_dark() {
  DWORD light = 1;
  DWORD size = sizeof light;
  if (RegGetValueW(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
                   L"AppsUseLightTheme", RRF_RT_REG_DWORD, nullptr, &light, &size) != ERROR_SUCCESS)
    return false;
  return light == 0;
}

Result<std::string> https_get(std::wstring_view host, std::wstring_view path, u32 timeout_ms) {
  const std::wstring agent(kUserAgent);
  const std::wstring host_name(host);
  const std::wstring object(path);
  const HINTERNET session = WinHttpOpen(agent.c_str(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                                        WINHTTP_NO_PROXY_BYPASS, 0);
  if (session == nullptr) return fail(windows_error("the request could not be made"));
  HINTERNET connection = nullptr;
  HINTERNET request = nullptr;
  const auto close = [&] {
    if (request != nullptr) WinHttpCloseHandle(request);
    if (connection != nullptr) WinHttpCloseHandle(connection);
    WinHttpCloseHandle(session);
  };
  const auto failed = [&](std::string_view what) {
    std::string text = windows_error(what);
    close();
    return fail(std::move(text));
  };
  const int ms = static_cast<int>(timeout_ms);
  WinHttpSetTimeouts(session, ms, ms, ms, ms);
  // TLS 1.2 or newer; a Windows that does not know 1.3 takes 1.2 alone.
  DWORD protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
  if (WinHttpSetOption(session, WINHTTP_OPTION_SECURE_PROTOCOLS, &protocols, sizeof protocols) == 0) {
    protocols = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2;
    WinHttpSetOption(session, WINHTTP_OPTION_SECURE_PROTOCOLS, &protocols, sizeof protocols);
  }
  connection = WinHttpConnect(session, host_name.c_str(), INTERNET_DEFAULT_HTTPS_PORT, 0);
  if (connection == nullptr) return failed("no connection");
  const wchar_t* accept[] = {L"application/vnd.github+json", nullptr};
  request = WinHttpOpenRequest(connection, L"GET", object.c_str(), nullptr, WINHTTP_NO_REFERER, accept,
                               WINHTTP_FLAG_SECURE);
  if (request == nullptr) return failed("no request");
  // Nothing of the player goes along: no cookies, no credentials, and no redirect away from HTTPS.
  DWORD off = WINHTTP_DISABLE_COOKIES | WINHTTP_DISABLE_AUTHENTICATION;
  WinHttpSetOption(request, WINHTTP_OPTION_DISABLE_FEATURE, &off, sizeof off);
  DWORD redirects = WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP;
  WinHttpSetOption(request, WINHTTP_OPTION_REDIRECT_POLICY, &redirects, sizeof redirects);
  if (WinHttpSendRequest(request, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) == 0 ||
      WinHttpReceiveResponse(request, nullptr) == 0)
    return failed("GitHub could not be reached");
  DWORD status = 0;
  DWORD status_size = sizeof status;
  WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                      &status, &status_size, WINHTTP_NO_HEADER_INDEX);
  std::string body;
  while (body.size() < (2u << 20)) {
    char chunk[8192];
    DWORD got = 0;
    if (WinHttpReadData(request, chunk, sizeof chunk, &got) == 0) return failed("the answer could not be read");
    if (got == 0) break;
    body.append(chunk, got);
  }
  close();
  if (status != 200) return fail(std::format("GitHub answered {} (try again later)", status));
  return body;
}

std::vector<std::wstring> own_environment() {
  std::vector<std::wstring> out;
  wchar_t* const block = GetEnvironmentStringsW();
  if (block == nullptr) return out;
  for (const wchar_t* at = block; *at != L'\0';) {
    const std::wstring_view entry(at);
    out.emplace_back(entry);
    at += entry.size() + 1;
  }
  FreeEnvironmentStringsW(block);
  return out;
}

Path own_folder() {
  std::wstring buffer(32768, L'\0');
  const DWORD n = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
  buffer.resize(n);
  return Path(buffer).parent_path();
}

}  // namespace larp::launcher
