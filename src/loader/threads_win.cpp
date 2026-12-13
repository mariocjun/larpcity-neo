// Thread notices for title images (port of larp-loader threads.rs).
//
// Not ported: the Rust saves its own image's static TLS block around the
// notices of threads Rust's std started, because std aborts when its
// per-thread state was touched before it set the thread up. The C++ runtime
// initialises its thread-locals on demand and has no such check, and putting
// the block back would undo that initialisation, so nothing is saved here.
#include "larp/loader/threads.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <utility>

#include <windows.h>

#include <tlhelp32.h>
#include <winternl.h>

#include "larp/core/log.h"
#include "larp/loader/image.h"
#include "larp/loader/tls_watch.h"

namespace larp::threads {

namespace {

constexpr u32 kDllThreadAttach = 2;
constexpr u32 kDllThreadDetach = 3;

struct Mapped {
  std::shared_ptr<const loader::LoadedImage> image;
  // Its `DLL_PROCESS_ATTACH` is done; only then does it get thread notices.
  bool attached = false;
  // `DisableThreadLibraryCalls`: no more `DllMain` thread notices.
  bool quiet = false;
};

// Every title image we mapped, in load order. Never destroyed: threads end
// after the static destructors ran.
struct Registry {
  std::mutex lock;
  std::vector<Mapped> images;
};

Registry& registry() noexcept {
  static Registry* const r = new Registry;
  return *r;
}

// Set once the process is ending: no more thread notices.
std::atomic<bool> g_exiting{false};

// How long title images may take to detach before the process ends anyway
// (a thread ended while holding a lock their detach code wants).
constexpr u64 kDetachDeadlineMs = 5000;

// The exit watchdog's thread id, set when it runs its own code; 0 until then.
std::atomic<u32> g_watchdog{0};

// Ends this process when the title images do not detach in time. It does
// not use the heap or any lock: a thread that ended can hold them.
void end_process() noexcept { TerminateProcess(GetCurrentProcess(), 1); }

DWORD WINAPI watchdog_main(void*) {
  g_watchdog.store(GetCurrentThreadId(), std::memory_order_seq_cst);
  Sleep(static_cast<DWORD>(kDetachDeadlineMs));
  end_process();
  return 0;
}

// Whether `handle`'s start routine lies in the module named `module`
// (null: our exe).
bool starts_in(HANDLE handle, const char* module) noexcept {
  constexpr int kThreadQuerySetWin32StartAddress = 9;
  uptr start = 0;
  const NTSTATUS status =
      NtQueryInformationThread(handle, static_cast<THREADINFOCLASS>(kThreadQuerySetWin32StartAddress), &start,
                               static_cast<ULONG>(sizeof start), nullptr);
  HMODULE found = nullptr;
  // Looks up the module containing an address, taking no reference.
  return status == 0 &&
         GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(start), &found) != 0 &&
         found == GetModuleHandleA(module);
}

// Ends every thread of the process but this one and those in `keep` (and
// the ones started while doing so), as `ExitProcess` does first; except the
// system's thread-pool workers, which `TerminateThread` refuses (the process
// fails fast) and which run no title code (no title image uses that pool).
void end_other_threads(std::span<const u32> keep) noexcept {
  const DWORD process = GetCurrentProcessId();
  const DWORD me = GetCurrentThreadId();
  std::vector<u32> ended;
  for (;;) {
    std::vector<u32> others;
    {
      const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
      if (snapshot == INVALID_HANDLE_VALUE) break;
      THREADENTRY32 entry{};
      entry.dwSize = static_cast<DWORD>(sizeof entry);
      BOOL more = Thread32First(snapshot, &entry);
      while (more) {
        if (entry.th32OwnerProcessID == process && entry.th32ThreadID != me &&
            std::find(keep.begin(), keep.end(), static_cast<u32>(entry.th32ThreadID)) == keep.end()) {
          others.push_back(entry.th32ThreadID);
        }
        more = Thread32Next(snapshot, &entry);
      }
      CloseHandle(snapshot);
    }
    std::vector<u32> fresh;
    for (const u32 id : others) {
      if (std::find(ended.begin(), ended.end(), id) == ended.end()) {
        ended.push_back(id);
        fresh.push_back(id);
      }
    }
    if (fresh.empty()) break;
    for (const u32 id : fresh) {
      const HANDLE handle = OpenThread(THREAD_TERMINATE | THREAD_QUERY_INFORMATION, FALSE, id);
      if (handle != nullptr) {
        if (!starts_in(handle, "ntdll.dll")) TerminateThread(handle, 0);
        CloseHandle(handle);
      }
    }
  }
}

// Process exit (the CRT's `exit`, which titles call), in `ExitProcess`'s
// order: the title's exit functions have run; every other thread ends
// (title threads and ours); every attached image gets `DLL_PROCESS_DETACH`,
// DLLs in reverse initialisation order, then the exe's TLS callbacks; then
// the CRT ends the process.
void __cdecl detach_all() {
  std::vector<std::shared_ptr<const loader::LoadedImage>> dlls;
  std::vector<std::shared_ptr<const loader::LoadedImage>> exes;
  {
    Registry& r = registry();
    const std::lock_guard<std::mutex> guard(r.lock);
    for (auto m = r.images.rbegin(); m != r.images.rend(); ++m) {
      if (!m->attached) continue;
      m->attached = false;
      (m->image->info().is_dll() ? dlls : exes).push_back(m->image);
    }
  }
  const usize images = dlls.size() + exes.size();
  LARP_LOG(Info, "loader", "process exit: ending other threads, detaching title images", LARP_KV(images));
  g_exiting.store(true, std::memory_order_seq_cst);
  // As on Windows, a lock a thread held when it ended stays taken; detach
  // code that waits for one would hang the exit. The watchdog runs before
  // the other threads end: a thread that ends can hold the heap lock or the
  // loader lock, and a new thread needs both to start. After the deadline
  // it only ends the process; it does not log, because logging needs the
  // heap and the log writer's lock.
  const HANDLE watchdog_thread = CreateThread(nullptr, 0, &watchdog_main, nullptr, 0, nullptr);
  if (watchdog_thread != nullptr) CloseHandle(watchdog_thread);
  // Its start (loader notices) is done only when it runs its own code. The
  // loader notices need the loader lock. This thread can hold it, or a
  // thread that waits for this thread can hold it. Then the watchdog does
  // not start, so this wait has the same deadline.
  const u64 waiting = GetTickCount64();
  u32 watchdog = 0;
  for (;;) {
    watchdog = g_watchdog.load(std::memory_order_seq_cst);
    if (watchdog != 0) break;
    if (GetTickCount64() - waiting >= kDetachDeadlineMs) end_process();
    SwitchToThread();
  }
  end_other_threads(std::span<const u32>(&watchdog, 1));
  // Attached images are bound. A non-null third argument tells the entry
  // points the process is ending.
  void* const ending = reinterpret_cast<void*>(uptr{1});
  for (const auto& image : dlls) (void)image->notify(loader::kDllProcessDetach, true, ending);
  for (const auto& image : exes) (void)image->notify(loader::kDllProcessDetach, true, ending);
}

void NTAPI on_thread(void*, DWORD reason, void*) {
  if (reason != kDllThreadAttach && reason != kDllThreadDetach) return;
  if (g_exiting.load(std::memory_order_seq_cst)) {
    return;  // our exit watchdog, or threads ending with the process
  }
  // A snapshot: title code may map and attach another DLL from here.
  std::vector<std::pair<std::shared_ptr<const loader::LoadedImage>, bool>> notify;
  {
    Registry& r = registry();
    const std::lock_guard<std::mutex> guard(r.lock);
    for (const Mapped& m : r.images) {
      if (m.attached) notify.emplace_back(m.image, !m.quiet);
    }
  }
  if (notify.empty()) return;
  // Ahead of the title's notices, which may write the watched words (a
  // no-op without LARP_DIAGNOSTICS).
  if (reason == kDllThreadAttach) tls_watch::arm_this_thread();
  // Starts in load order, ends in reverse, as the Windows loader does.
  // Attached images have their imports bound.
  if (reason == kDllThreadAttach) {
    for (auto it = notify.begin(); it != notify.end(); ++it) (void)it->first->notify(reason, it->second, nullptr);
  } else {
    for (auto it = notify.rbegin(); it != notify.rend(); ++it) (void)it->first->notify(reason, it->second, nullptr);
  }
}

}  // namespace

// Windows calls every pointer between the CRT's markers `.CRT$XLA` and
// `.CRT$XLZ`; `XLAV` sorts ahead of the usual `XLB`, so ours runs before any
// other callback linked into the exe.
#pragma section(".CRT$XLAV", long, read)
extern "C" __declspec(allocate(".CRT$XLAV")) const PIMAGE_TLS_CALLBACK larp_on_thread_callback = &on_thread;
#pragma comment(linker, "/INCLUDE:_tls_used")
#pragma comment(linker, "/INCLUDE:larp_on_thread_callback")

void mapped(const loader::LoadedImage& image) noexcept {
  // Reads our own static, so the linker keeps it (and its section).
  const void* const volatile keep = &larp_on_thread_callback;
  (void)keep;
  auto shared = std::make_shared<const loader::LoadedImage>(image);
  const uptr base = shared->base();
  Registry& r = registry();
  const std::lock_guard<std::mutex> guard(r.lock);
  std::erase_if(r.images, [base](const Mapped& m) { return m.image->base() == base; });
  r.images.push_back(Mapped{std::move(shared), false, false});
}

namespace detail {

void mark_attached(uptr base) noexcept {
  Registry& r = registry();
  const std::lock_guard<std::mutex> guard(r.lock);
  const auto at = std::find_if(r.images.begin(), r.images.end(),
                               [base](const Mapped& m) { return m.image->base() == base; });
  if (at == r.images.end()) return;
  Mapped m = std::move(*at);
  r.images.erase(at);
  m.attached = true;
  r.images.push_back(std::move(m));
}

std::vector<Row> rows() {
  Registry& r = registry();
  const std::lock_guard<std::mutex> guard(r.lock);
  std::vector<Row> out;
  out.reserve(r.images.size());
  for (const Mapped& m : r.images) out.push_back(Row{m.image->base(), m.attached, m.quiet});
  return out;
}

}  // namespace detail

void attached(uptr base) noexcept {
  detail::mark_attached(base);
  static std::atomic<bool> at_exit{false};
  // Registered before the title's own exit functions, so it runs after
  // them, as `ExitProcess` follows `exit`'s functions on Windows.
  if (!at_exit.exchange(true, std::memory_order_seq_cst)) std::atexit(&detach_all);
}

void detached(uptr base) noexcept {
  Registry& r = registry();
  const std::lock_guard<std::mutex> guard(r.lock);
  for (Mapped& m : r.images) {
    if (m.image->base() == base) {
      m.attached = false;
      break;
    }
  }
}

void unmapped(uptr base) noexcept {
  Registry& r = registry();
  const std::lock_guard<std::mutex> guard(r.lock);
  std::erase_if(r.images, [base](const Mapped& m) { return m.image->base() == base; });
}

std::optional<bool> disable_thread_calls(uptr base) noexcept {
  Registry& r = registry();
  const std::lock_guard<std::mutex> guard(r.lock);
  for (Mapped& m : r.images) {
    if (m.image->base() != base) continue;
    if (m.image->info().tls.has_value()) return false;
    m.quiet = true;
    return true;
  }
  return std::nullopt;
}

std::optional<bool> in_title_code(uptr at, u32 len) noexcept {
  Registry& r = registry();
  const std::unique_lock<std::mutex> guard(r.lock, std::try_to_lock);
  if (!guard.owns_lock()) return std::nullopt;
  for (const Mapped& m : r.images) {
    if (!m.image) continue;
    const uptr b = m.image->base();
    const u64 sz = m.image->info().size_of_image;
    if (at >= b && at - b <= sz && (at - b) + u64{len} <= sz) {
      return m.image->in_code(static_cast<u32>(at - b), len) == std::optional<bool>(true);
    }
  }
  return false;
}

}  // namespace larp::threads
