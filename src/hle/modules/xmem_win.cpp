// `xmem.dll`: console memory, served from host memory (port of larp-hle
// modules/xmem.rs).
#include "larp/hle/modules/xmem.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

#include <windows.h>

#include <psapi.h>

#include "larp/core/log.h"
#include "larp/gpu/console.h"
#include "larp/hle/gpu_hooks.h"
#include "larp/hle/host.h"
#include "larp/hle/runtime.h"
#include "larp/loader/crash.h"

namespace larp::hle::xmem {

namespace {

constexpr usize kMiB = usize{1} << 20;

// Standard memory the title has handed to the system.
std::atomic<usize> g_transferred{0};

// The title's own memory, for `XMemGetWorkingSetStatistics`: what it got
// from this module, counted apart from the rest of the process (the layer's
// own memory and the card's copies of title memory).
// shortcut: memory the title gets from the host directly (its imports of
// `VirtualAlloc` and the heap functions) is not in it.

// Reservations made by `XMemVirtualAlloc` (not placeholders), by base. Their
// committed private pages are the title's. Recorded only while the title is
// told its own memory (tracking()).
std::mutex g_reservations_mu;
std::map<usize, detail::Reservation>& reservations() {
  static auto* m = new std::map<usize, detail::Reservation>;  // used by title threads until exit
  return *m;
}
std::atomic<u64> g_next_reservation{0};
std::atomic<bool> g_tracking_for_tests{false};

// Whether reservations are recorded and their releases watched: only when
// the title is told its own memory (`LARP_TITLE_MEMORY=title`), so the
// default path takes no lock and no hook.
bool tracking() { return g_tracking_for_tests.load(std::memory_order_relaxed) || report_title_memory(); }

// Bytes of `XMemAllocDefault` blocks not freed yet (outside 32-bit memory,
// which is a reservation above).
std::atomic<usize> g_heap_bytes{0};
// Bytes of physical pages allocated and not freed yet.
std::atomic<usize> g_physical_bytes{0};

// Virtual address space reserved below 4 GiB before the host device is
// created, so the host driver cannot exhaust the low 4 GiB before the
// title's 32-bit `XMemVirtualAlloc` (a 185 MiB descriptor heap) runs.
std::mutex g_low4g_mu;
usize g_low4g_cushion = 0;

// Console additions to the host's flags.
// 2 MiB pages; the host reads this bit as large pages, which need a privilege.
constexpr u32 kPages2M = 0x2000'0000;
// With kPages2M: 64 KiB pages; the host reads it as AWE memory.
constexpr u32 kPages64KBit = 0x40'0000;
constexpr u32 kPages64K = kPages2M | kPages64KBit;
// The host's protection constants and `PAGE_GUARD`. Above them the console
// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
// dropped too: our GPU side reads this memory through the CPU.
constexpr u32 kHostProtection = 0x1ff;
// XMem flags of memory both processors reach: all of ours.
constexpr u64 kGraphics = 3;
// XMem flag bit of 32-bit graphics memory.
constexpr u64 kAddress32Bit = 4;
// With `MEM_RELEASE`: joins placeholders that lie side by side.
constexpr u32 kCoalescePlaceholders = 0x1;

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
constexpr u64 kAlignmentShift = 24;
constexpr u64 kAlloc32Bit = u64{1} << 33;
// Our block header: the block's size and alignment, just below the pointer
// handed out.
constexpr usize kHeader = 2 * sizeof(usize);
// In a block's header, with its alignment: the block is the installed heap's.
constexpr usize kFromInstalledHeap = 1;
DefaultHeap g_default_heap;  // written once, before g_use_default_heap is set
std::atomic<bool> g_default_heap_set{false};
std::atomic<bool> g_use_default_heap{false};

constexpr usize kPage = usize{64} << 10;
// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of 16:
// the title keeps them as 21-bit `number >> 4` and rebuilds them with `<< 4`.
constexpr usize kFrames = kPage >> 12;
// The most a view grows to by joining its neighbours (map_joined).
constexpr usize kViewMost = 64 * kPage;

// The placeholder calls live in kernelbase.dll only (no import library of the
// classic set has them): taken from the host at first use.
void* virtual_alloc2(void* base, usize size, u32 kind, u32 protect, MEM_EXTENDED_PARAMETER* parameters, u32 count) {
  return LARP_HLE_HOST("kernelbase.dll", "VirtualAlloc2",
                       void*(HANDLE, void*, usize, u32, u32, MEM_EXTENDED_PARAMETER*, u32))(
      GetCurrentProcess(), base, size, kind, protect, parameters, count);
}
void* map_view3(HANDLE section, void* base, u64 offset, usize size, u32 kind, u32 protect) {
  return LARP_HLE_HOST("kernelbase.dll", "MapViewOfFile3",
                       void*(HANDLE, HANDLE, void*, u64, usize, u32, u32, MEM_EXTENDED_PARAMETER*, u32))(
      section, GetCurrentProcess(), base, offset, size, kind, protect, nullptr, 0);
}
i32 unmap_view2(void* base, u32 flags) {
  return LARP_HLE_HOST("kernelbase.dll", "UnmapViewOfFile2", i32(HANDLE, void*, u32))(GetCurrentProcess(), base, flags);
}

std::string hex(u64 v) {
  char b[24];
  std::snprintf(b, sizeof b, "%#llx", static_cast<unsigned long long>(v));
  return b;
}

std::string last_error_text(u32 code) {
  char b[48];
  std::snprintf(b, sizeof b, "os error %u", code);
  return b;
}

bool release_low4g_cushion() {
  std::lock_guard lock(g_low4g_mu);
  const usize at = g_low4g_cushion;
  if (at == 0) return false;
  g_low4g_cushion = 0;
  VirtualFree(reinterpret_cast<void*>(at), 0, MEM_RELEASE);
  LARP_LOG(Info, "larp_hle::modules::xmem", "xmem: released low-4GiB cushion for 32-bit title allocation",
           log_arg("at", hex(at)));
  return true;
}

// Logs the largest free gap and large occupied regions (>= 32 MiB) below
// 4 GiB when a 32-bit `XMemVirtualAlloc` fails.
void log_low4g_map() {
  usize addr = 0;
  const usize limit = usize{1} << 32;
  usize max_free = 0, total_free = 0;
  std::string busy = "[";
  while (addr < limit) {
    MEMORY_BASIC_INFORMATION info{};
    if (VirtualQueryEx(GetCurrentProcess(), reinterpret_cast<const void*>(addr), &info, sizeof info) == 0 ||
        info.RegionSize == 0)
      break;
    const usize end = std::min(addr + info.RegionSize < addr ? ~usize{0} : addr + info.RegionSize, limit);
    const usize span = end > addr ? end - addr : 0;
    if (info.State == MEM_FREE) {
      max_free = std::max(max_free, span);
      total_free += span;
    } else if (span >= 32 * kMiB) {
      if (busy.size() > 1) busy += ", ";
      busy += "\"" + hex(addr) + ".." + hex(end) + " (" + std::to_string(span / kMiB) + " MiB, state=" + hex(info.State) +
              ", type=" + hex(info.Type) + ")\"";
    }
    addr = end;
  }
  busy += "]";
  LARP_LOG(Warn, "larp_hle::modules::xmem", "XMemVirtualAlloc: low 4 GiB address space map",
           log_arg("max_free_mb", max_free / kMiB), log_arg("total_free_mb", total_free / kMiB),
           log_arg("large_regions", busy));
}

// The title's own memory in use: what it committed of its `XMemVirtualAlloc`
// reservations, its `XMemAllocDefault` blocks and its physical pages. Walked
// again at most every 250 ms (the title asks often). When a walk is not
// complete (committed_private) the last complete figure stands, and is
// walked for again at the next asking; nothing before there is one.
std::optional<usize> title_used() {
  using Clock = std::chrono::steady_clock;
  static std::mutex mu;
  static std::optional<std::pair<Clock::time_point, usize>> last;
  std::lock_guard lock(mu);
  if (last && Clock::now() - last->first < std::chrono::milliseconds(250)) return last->second;
  // A copy is walked, so recording a reservation (`XMemVirtualAlloc`) never
  // waits for the walk; the lock is taken again only to forget the
  // reservations found released.
  std::vector<std::pair<usize, detail::Reservation>> recorded;
  {
    std::lock_guard held(g_reservations_mu);
    recorded.assign(reservations().begin(), reservations().end());
  }
  std::map<usize, usize> walked;
  for (const auto& [base, entry] : recorded) walked[base] = entry.size;
  const std::optional<usize> priv = detail::committed_private(walked);
  // Those found released are released, complete walk or not.
  if (walked.size() < recorded.size()) detail::forget_walked_out(recorded, walked);
  if (!priv) return last ? std::optional<usize>(last->second) : std::nullopt;
  // The physical bytes count every physical page the title holds, those of
  // its alias pool too, which commit no memory of the process: so this can
  // exceed the process' own committed figure.
  const usize used =
      *priv + g_heap_bytes.load(std::memory_order_relaxed) + g_physical_bytes.load(std::memory_order_relaxed);
  last = {Clock::now(), used};
  return used;
}

// Which places of a section (64 KiB each, in order) hold a page, a bit each,
// and where the search for a free one starts.
struct Places {
  std::vector<u64> taken;
  usize next = 0;
};

// A section, and which of its pages are committed (a bit each, in order;
// all of them from the start in a section committed whole): once committed
// through any view, a page is committed for all. Then its bytes, which of
// its places hold a page, and whether it is the alias pool's: a view of such
// a section is not committed when it is mapped.
struct Section {
  HANDLE handle;
  std::unique_ptr<std::atomic<u64>[]> committed;
  usize size;
  std::mutex places_mu;
  Places places;
  bool pool;

  Section(HANDLE h, usize n, bool whole, usize bytes, bool is_pool)
      : handle(h), committed(new std::atomic<u64>[(n + 63) / 64]), size(bytes), pool(is_pool) {
    for (usize i = 0; i < (n + 63) / 64; ++i) committed[i].store(whole ? ~u64{0} : 0, std::memory_order_relaxed);
  }
  // Our handle; views keep the section alive on their own.
  ~Section() { CloseHandle(handle); }

  // Takes a place for a page: `wanted` if it is in the section and free,
  // else the first free one. There is one for every page of the allocation,
  // and none is given back.
  usize take(std::optional<usize> wanted) {
    const usize n = size / kPage;
    std::lock_guard lock(places_mu);
    if (places.taken.empty()) places.taken.assign((n + 63) / 64, 0);
    const auto free_at = [&](usize i) { return (places.taken[i / 64] >> (i % 64) & 1) == 0; };
    usize at;
    if (wanted && *wanted < n && free_at(*wanted)) {
      at = *wanted;
    } else {
      while (places.next < n && !free_at(places.next)) ++places.next;
      at = std::min(places.next, n == 0 ? 0 : n - 1);
    }
    places.taken[at / 64] |= u64{1} << (at % 64);
    return at;
  }
};

// Where a page lives, or what a view starts with: a section and a page index
// in it.
struct Slice {
  std::shared_ptr<Section> section;
  usize index = 0;
};

// A page the title holds: its section, and its place in it once it has one.
struct Page {
  std::shared_ptr<Section> section;
  std::optional<usize> place;
};

struct Physical {
  // Page numbers are opaque to titles; 0 stays unused.
  usize next_page = 0x10'0000;
  std::unordered_map<usize, Page> pages;
  // The title's reservations that take physical pages, by base: their length.
  std::map<usize, usize> reservations;
  // Mapped views by address: their length and what they show.
  std::map<usize, std::pair<usize, Slice>> views;
  // The placeholders known to cover exactly a range (`map` needs no split there).
  detail::Placeholders placeholders;

  // Where `page` lives. A page gets its place in its section the first time
  // it is asked for: `wanted` if that place is free, else the first free
  // one, so that memory consecutive for the title is consecutive in the
  // section.
  std::optional<Slice> slice(usize page, std::optional<usize> wanted) {
    const auto it = pages.find(page);
    if (it == pages.end()) return std::nullopt;
    Page& p = it->second;
    if (!p.place) p.place = p.section->take(wanted);
    return Slice{p.section, *p.place};
  }

  // Where `page` lives, if it has a place yet.
  std::optional<Slice> placed(usize page) const {
    const auto it = pages.find(page);
    if (it == pages.end() || !it->second.place) return std::nullopt;
    return Slice{it->second.section, *it->second.place};
  }

  // The place that keeps a page mapped at `address` in the order of the
  // addresses: its distance in pages from the start of the reservation it
  // is mapped into.
  std::optional<usize> wanted(usize address) const {
    auto it = reservations.upper_bound(address);
    if (it == reservations.begin()) return std::nullopt;
    --it;
    if (address < it->first + it->second) return (address - it->first) / kPage;
    return std::nullopt;
  }

  // The view holding `at`, if any.
  std::map<usize, std::pair<usize, Slice>>::const_iterator view_holding(usize at) const {
    auto it = views.upper_bound(at);
    if (it == views.begin()) return views.end();
    --it;
    return it->first + it->second.first > at ? it : views.end();
  }
};

std::mutex g_physical_mu;
Physical& physical_state() {
  static Physical* p = new Physical;  // used by title threads until exit
  return *p;
}

// larp_gpu::title_memory_remapping's guard.
class Remapping {
 public:
  Remapping(usize at, usize len) noexcept : at_(at), len_(len) {
    if (auto f = gpu_hooks().title_memory_remapping) f(at, len);
  }
  ~Remapping() {
    if (auto f = gpu_hooks().title_memory_remapping_done) f(at_, len_);
  }
  Remapping(const Remapping&) = delete;
  Remapping& operator=(const Remapping&) = delete;

 private:
  usize at_, len_;
};

void told_remapped(usize at, usize len) {
  if (auto f = gpu_hooks().title_memory_remapped) f(at, len);
}
void told_view_again(usize at, usize len) {
  if (auto f = gpu_hooks().title_memory_view_again) f(at, len);
}
void told_reserved(usize base, usize len, u32 kind, u64 flags, u32 protect, bool title_placed) {
  if (auto f = gpu_hooks().regions_reserved) f(base, len, kind, flags, protect, title_placed);
}

// The allocation and free routines the title's exe exports as
// `__XMemAllocationHooks__`: XMemAlloc and XMemFree call them, for the
// title's own calls and its middleware's; the `...Default` exports do not.
struct Hooks {
  uptr alloc = 0, free = 0;
};
Hooks hooks() {
  // 0: not looked up yet; 1: none.
  static std::atomic<uptr> g_at{0};
  uptr at = g_at.load(std::memory_order_acquire);
  if (at == 0) {
    // Looked up once the title is mapped, which is before it runs.
    const std::optional<uptr> base = runtime::main_image();
    if (!base) return {};
    const FARPROC found = GetProcAddress(reinterpret_cast<HMODULE>(*base), "__XMemAllocationHooks__");
    uptr want = found ? reinterpret_cast<uptr>(found) : 1;
    uptr none = 0;
    if (g_at.compare_exchange_strong(none, want, std::memory_order_acq_rel)) {
      LARP_LOG(Debug, "larp_hle::modules::xmem", "xmem allocation hooks: looked up", log_arg("found", want != 1));
      at = want;
    } else {
      at = none;
    }
  }
  if (at == 1) return {};
  Hooks h;
  std::memcpy(&h, reinterpret_cast<const void*>(at), sizeof h);  // the export is two routine pointers
  return h;
}

using AllocRoutine = void* (*)(usize, u64);
using FreeRoutine = void (*)(void*, u64);

// The count of pages the title asks for its alias pool, 0 when not known.
std::atomic<usize> g_alias_pool_pages{0};
// Pages of the alias pool committed for an access of title memory there.
std::atomic<u64> g_alias_pool_touched{0};

LONG CALLBACK alias_pool_touched(EXCEPTION_POINTERS* info) {
  const EXCEPTION_RECORD& r = *info->ExceptionRecord;
  if (r.ExceptionCode != static_cast<DWORD>(EXCEPTION_ACCESS_VIOLATION) || r.NumberParameters < 2 ||
      r.ExceptionInformation[0] > 1)
    return EXCEPTION_CONTINUE_SEARCH;
  const uptr at = r.ExceptionInformation[1];
  // Whether the page is the pool's is read from the host's own record of
  // it, with no lock (see the Rust for why a reserved page of a mapped view,
  // outside a change of mapping, is a page of the pool). The state test also
  // keeps a committed page, whatever protection another part of the layer
  // set on it, from being committed again read-write.
  const uptr page = at & ~uptr{0xFFF};
  MEMORY_BASIC_INFORMATION mbi{};
  const bool known = VirtualQuery(reinterpret_cast<const void*>(page), &mbi, sizeof mbi) != 0;
  if (!known || mbi.Type != MEM_MAPPED || mbi.State != MEM_RESERVE) return EXCEPTION_CONTINUE_SEARCH;
  if (VirtualAlloc(reinterpret_cast<void*>(page), 0x1000, MEM_COMMIT, PAGE_READWRITE) == nullptr)
    return EXCEPTION_CONTINUE_SEARCH;
  const u64 n = g_alias_pool_touched.fetch_add(1, std::memory_order_relaxed) + 1;
  if (n <= 8 || std::has_single_bit(n)) {
    LARP_LOG_RATE(Warn, 64, 0, "larp_hle::modules::xmem", "alias pool: the title accessed its memory, the page committed",
                  log_arg("n", n), log_arg("at", hex(at)),
                  log_arg("code", hex(reinterpret_cast<uptr>(r.ExceptionAddress))),
                  log_arg("write", r.ExceptionInformation[0] == 1));
  }
  return EXCEPTION_CONTINUE_EXECUTION;
}

bool same(const std::shared_ptr<Section>& a, const std::shared_ptr<Section>& b) { return a.get() == b.get(); }

// Whether every page of `pages` is shown at `base` on, page after page, by
// the views mapped now: mapping them there again changes nothing.
bool shown_already(const Physical& physical, usize base, const usize* pages, usize n) {
  for (usize k = 0; k < n; ++k) {
    const usize at = base + k * kPage;
    const std::optional<Slice> want = physical.placed(pages[k]);
    if (!want) return false;
    const auto it = physical.view_holding(at);
    if (it == physical.views.end()) return false;
    const Slice& slice = it->second.second;
    if (!same(slice.section, want->section) || slice.index + (at - it->first) / kPage != want->index) return false;
  }
  return true;
}

std::string commit_limit_message(usize len, u32 error, const PERFORMANCE_INFORMATION* info) {
  std::string message = "larp: Windows commit limit reached while committing " + std::to_string(len) +
                        " bytes of physical pages: " + last_error_text(error) + ".\n";
  if (info) {
    const usize committed = info->CommitTotal * info->PageSize / kMiB;
    const usize limit = info->CommitLimit * info->PageSize / kMiB;
    message += "System commit: " + std::to_string(committed) + " MiB of " + std::to_string(limit) + " MiB in use.\n";
  }
  message += "Close other applications or increase the Windows paging file size, then retry.\n";
  return message;
}

// Commits the section pages a view shows, `slice` and those after it (once
// per page, whichever view: a page committed through one view is committed
// in the section, for all).
bool commit(usize base, usize len, const Slice& slice) {
  const usize first = slice.index, past = slice.index + (len + kPage - 1) / kPage;
  if (slice.section->pool) return true;
  auto& committed = slice.section->committed;
  bool all = true;
  for (usize i = first; i < past && all; ++i)
    all = (committed[i / 64].load(std::memory_order_acquire) >> (i % 64) & 1) != 0;
  if (all) return true;
  if (VirtualAlloc(reinterpret_cast<void*>(base), len, MEM_COMMIT, PAGE_READWRITE) != nullptr) {
    for (usize i = first; i < past; ++i) committed[i / 64].fetch_or(u64{1} << (i % 64), std::memory_order_release);
    return true;
  }
  const u32 error = GetLastError();
  if (error == ERROR_COMMITMENT_LIMIT) {
    PERFORMANCE_INFORMATION info{};
    info.cb = sizeof info;
    const bool queried = K32GetPerformanceInfo(&info, info.cb) != 0;
    crash::log_crash(commit_limit_message(len, error, queried ? &info : nullptr));
  } else {
    LARP_LOG(Warn, "larp_hle::modules::xmem", "physical pages: committing failed", log_arg("len", len),
             log_arg("error", last_error_text(error)));
  }
  return false;
}

bool unmap_view(usize at) {
  return unmap_view2(reinterpret_cast<void*>(at), MEM_PRESERVE_PLACEHOLDER) != 0;
}

// Joins the placeholders `[base, base + len)` lies over into one of exactly
// that range: its first and last page are split out of the placeholders
// that hold them, which makes the range's ends placeholder ends, and those
// between are joined. Whether it is one now.
//
// An end of the range known to be a placeholder's end already is not split
// out first. A view lifted to be joined leaves a placeholder of exactly its
// range (lift), so a page that joins the view before it finds the range's
// start known: at one frame reset the title mapped 28,700 pages one by one,
// each joining the view before it, and each join split a first page out that
// the joining put back. If the join fails without a split the belief was
// wrong, and the range is joined with both, as it was before.
bool join_split(detail::Placeholders& placeholders, usize base, usize len, bool spare_start, bool spare_end);
bool join(detail::Placeholders& placeholders, usize base, usize len) {
  if (placeholders.exact(base, len)) return true;
  const bool start = placeholders.starts(base), end = placeholders.ends(base + len);
  return join_split(placeholders, base, len, start, end) ||
         ((start || end) && join_split(placeholders, base, len, false, false));
}
bool join(Physical& physical, usize base, usize len) { return join(physical.placeholders, base, len); }

// `join` with the range's first and last page split out, but for the ends
// spared (the start, the end).
bool join_split(detail::Placeholders& placeholders, usize base, usize len, bool spare_start, bool spare_end) {
  const std::pair<usize, bool> edges[] = {{base, spare_start}, {base + len - kPage, spare_end}};
  for (const auto& [edge, spared] : edges) {
    if (spared) continue;
    // Splits a placeholder around one page (failing harmlessly when the
    // page is the whole placeholder); acts only on placeholders.
    if (VirtualFree(reinterpret_cast<void*>(edge), kPage, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0)
      placeholders.split(edge, kPage);
  }
  // Joins placeholders that lie side by side over exactly the range; fails
  // and changes nothing otherwise.
  const bool joined = VirtualFree(reinterpret_cast<void*>(base), len, MEM_RELEASE | kCoalescePlaceholders) != 0;
  if (joined) placeholders.one(base, len);
  return joined;
}

// Maps `slice` and the slices after it over `[base, base + len)`, which must
// lie in one placeholder. `fresh` (start, end) is the part of the range that
// shows the title something new; the rest showed the same pages a moment
// ago in a view taken away for this one, and the GPU side is told nothing of
// it but the view.
bool map(Physical& physical, usize base, usize len, const Slice& slice, std::pair<usize, usize> fresh) {
  // Maps the section in place of the placeholder that is exactly the range;
  // changes nothing where there is none.
  const auto replace = [&]() -> usize {
    return reinterpret_cast<usize>(map_view3(slice.section->handle, reinterpret_cast<void*>(base),
                                             u64{slice.index} * kPage, len, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE));
  };
  // Where the range is known to be exactly one placeholder, a split would
  // fail and change nothing: the view is mapped without one. If that fails
  // the belief was wrong; it is forgotten and the mapping goes on as it
  // would have: split, map.
  usize view = 0;
  if (physical.placeholders.exact(base, len)) {
    view = replace();
    if (view != base) physical.placeholders.forget(base, len);
  }
  if (view != base) {
    // Splits the placeholder around the range (failing harmlessly when the
    // range is the whole placeholder or lies over several).
    if (VirtualFree(reinterpret_cast<void*>(base), len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0)
      physical.placeholders.split(base, len);
    view = replace();
  }
  // A range of several pages may lie over several placeholders: they are
  // joined into one, which the view replaces.
  if (view != base && len > kPage && join(physical, base, len)) view = replace();
  // Still not: page by page, each inside the placeholder that holds it.
  if (view != base && len > kPage) {
    for (usize k = 0; k < len / kPage; ++k) {
      if (!map(physical, base + k * kPage, kPage, Slice{slice.section, slice.index + k}, fresh)) return false;
    }
    return true;
  }
  if (view != base) {
    LARP_LOG(Warn, "larp_hle::modules::xmem", "physical pages: mapping failed", log_arg("address", hex(base)),
             log_arg("len", len), log_arg("error", last_error_text(GetLastError())));
    return false;
  }
  // A view now: no placeholder there.
  physical.placeholders.forget(base, len);
  if (!commit(base, len, slice)) {
    if (unmap_view(base)) physical.placeholders.one(base, len);
    return false;
  }
  // New contents, read-write: the GPU side's copies no longer guard it.
  const usize from = std::clamp(fresh.first, base, base + len), to = std::clamp(fresh.second, base, base + len);
  if (from < to) told_remapped(from, to - from);
  // What the range shows now: what the GPU side reads in place, and the
  // addresses that show the same bytes.
  if (auto f = gpu_hooks().title_memory_view)
    f(base, len, reinterpret_cast<uptr>(slice.section->handle), u64{slice.index} * kPage);
  physical.views[base] = {len, slice};
  return true;
}

// Takes the whole view at `at` away, to be mapped again at once as part of
// a longer one: what it shows does not change, and the GPU side is told so.
void lift(Physical& physical, usize at) {
  const auto it = physical.views.find(at);
  if (it == physical.views.end()) return;
  const usize size = it->second.first;
  physical.views.erase(it);
  told_view_again(at, size);
  if (unmap_view(at)) physical.placeholders.one(at, size);
}

// `map`, after joining the view to its neighbours: where the view that ends
// at `base` shows the places just before `slice`'s in the same section, or
// the view that starts at the range's end those just after, that view is
// taken away and one view is mapped over both, up to kViewMost. So the views
// follow the places whatever the order the title maps its pages in.
bool map_joined(Physical& physical, usize base, usize len, Slice slice) {
  const std::pair<usize, usize> fresh{base, base + len};
  usize joined = 0;
  if (auto it = physical.views.lower_bound(base); it != physical.views.begin()) {
    --it;
    const usize at = it->first, size = it->second.first;
    const Slice s = it->second.second;
    if (at + size == base && size + len <= kViewMost && same(s.section, slice.section) &&
        s.index + size / kPage == slice.index) {
      lift(physical, at);
      base = at;
      len += size;
      slice = s;
      ++joined;
    }
  }
  if (const auto it = physical.views.find(base + len); it != physical.views.end()) {
    const usize size = it->second.first;
    const Slice& s = it->second.second;
    if (size + len <= kViewMost && same(s.section, slice.section) && s.index == slice.index + len / kPage) {
      lift(physical, base + len);
      len += size;
      ++joined;
    }
  }
  // One placeholder under the view to be: `map` then maps at once.
  if (joined > 0) (void)join(physical, base, len);
  return map(physical, base, len, slice, fresh);
}

// The bytes a mapping of `[from, to)` changes with the neighbours map_joined
// may join: the view ending at `from` and the one starting at `to`, where
// they could still grow.
std::pair<usize, usize> joins(const Physical& physical, usize from, usize to) {
  std::pair<usize, usize> reach{from, to};
  if (auto it = physical.views.lower_bound(from); it != physical.views.begin()) {
    --it;
    if (it->first + it->second.first == from && it->second.first < kViewMost) reach.first = it->first;
  }
  if (const auto it = physical.views.find(to); it != physical.views.end() && it->second.first < kViewMost)
    reach.second = to + it->second.first;
  return reach;
}

// Start and end of the bytes whose mapping `unmap(physical, base, len)` and
// mapping `[base, base + len)` again change: the range, and the whole of the
// views reaching out of it.
std::pair<usize, usize> reach(const Physical& physical, usize base, usize len) {
  const usize end = base + len < base ? ~usize{0} : base + len;
  if (len == 0) return {base, end};  // `unmap` changes nothing
  std::pair<usize, usize> r{base, end};
  if (const auto it = physical.view_holding(base); it != physical.views.end())
    r = {it->first, std::max(end, it->first + it->second.first)};
  // The last view starting inside (views do not overlap).
  if (auto it = physical.views.lower_bound(end); it != physical.views.begin()) {
    --it;
    if (it->first > base) r.second = std::max(r.second, it->first + it->second.first);
  }
  return r;
}

// Returns `[base, base + len)` to placeholders; views reaching past it are
// mapped again outside it.
void unmap(Physical& physical, usize base, usize len) {
  if (len == 0) return;
  const usize end = base + len;
  // Views do not overlap: the one holding `base`, then those starting inside.
  std::vector<usize> hit;
  if (const auto it = physical.view_holding(base); it != physical.views.end()) hit.push_back(it->first);
  for (auto it = physical.views.upper_bound(base); it != physical.views.end() && it->first < end; ++it)
    hit.push_back(it->first);
  for (const usize at : hit) {
    const auto it = physical.views.find(at);
    if (it == physical.views.end()) continue;
    const usize size = it->second.first;
    const Slice slice = it->second.second;
    physical.views.erase(it);
    // The part that goes shows nothing from here on; the rest is mapped
    // again below at the same addresses and shows what it showed: the GPU
    // side gives up its guards there and is told nothing else.
    const usize gone = std::max(at, base), gone_end = std::min(at + size, end);
    told_remapped(gone, gone_end - gone);
    if (at < gone) told_view_again(at, gone - at);
    if (gone_end < at + size) told_view_again(gone_end, at + size - gone_end);
    // A placeholder of exactly the view's range (what is mapped again of it
    // below splits it).
    if (unmap_view(at)) physical.placeholders.one(at, size);
    if (at < base) (void)map(physical, at, base - at, slice, {at, at});
    if (at + size > end)
      (void)map(physical, end, at + size - end, Slice{slice.section, slice.index + (end - at) / kPage}, {end, end});
  }
}

}  // namespace

namespace detail {

std::pair<usize, usize> address_range(u64 flags) noexcept {
  // The low 4 GiB for 32-bit memory; else from 4 GiB (kept for 32-bit
  // requests, which the title's big pools would otherwise crowd out) up to
  // 46 down to 40 bits from the field at bit 12, or 40 bits without one: the
  // console keeps title memory there, and its ray-tracing structures must be.
  if (flags & kAddress32Bit) return {0, usize{0xFFFF'FFFF}};
  const u64 field = flags >> 12 & 7;
  const u64 bits = field == 0 ? 40 : 47 - field;
  return {usize{1} << 32, (usize{1} << bits) - 1};
}

bool layout(usize size, u64 attributes, usize* block, usize* align) noexcept {
  // An alignment of at least 16 leaves room for the header.
  const usize a = usize{1} << std::max<u64>(attributes >> kAlignmentShift & 0x1f, 4);
  if (size > ~usize{0} - a) return false;
  // As Rust's Layout: the size rounded up to the alignment must fit isize.
  if (size + a > (usize{1} << 63) - a) return false;
  *block = size + a;
  *align = a;
  return true;
}

bool Placeholders::exact(usize base, usize len) const {
  const auto it = known.find(base);
  return it != known.end() && it->second == len;
}

bool Placeholders::starts(usize at) const { return known.contains(at); }

bool Placeholders::ends(usize at) const {
  auto it = known.lower_bound(at);
  if (it == known.begin()) return false;
  --it;
  return it->first + it->second == at;
}

void Placeholders::forget(usize base, usize len) {
  const usize end = base + len;
  if (auto it = known.lower_bound(base); it != known.begin()) {
    --it;
    if (it->first + it->second > base) known.erase(it);
  }
  known.erase(known.lower_bound(base), known.lower_bound(end));
}

void Placeholders::one(usize base, usize len) {
  forget(base, len);
  known[base] = len;
}

void Placeholders::split(usize base, usize len) {
  const usize end = base + len;
  std::optional<std::pair<usize, usize>> holder;
  if (auto it = known.upper_bound(base); it != known.begin()) {
    --it;
    if (it->first + it->second >= end) holder = {it->first, it->first + it->second};
  }
  one(base, len);
  if (holder) {
    if (holder->first < base) known[holder->first] = base - holder->first;
    if (holder->second > end) known[end] = holder->second - end;
  }
}

bool join_for_tests(Placeholders& known, usize base, usize len, bool spare) {
  return spare ? join(known, base, len) : join_split(known, base, len, false, false);
}

void set_tracking_for_tests(bool on) noexcept { g_tracking_for_tests.store(on, std::memory_order_relaxed); }

void record_reservation(usize base, usize size) {
  const u64 id = g_next_reservation.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard lock(g_reservations_mu);
  reservations()[base] = Reservation{size, id};
}

std::optional<Reservation> reservation_at(usize base) {
  std::lock_guard lock(g_reservations_mu);
  const auto it = reservations().find(base);
  if (it == reservations().end()) return std::nullopt;
  return it->second;
}

void forget_reservation_for_tests(usize base) {
  std::lock_guard lock(g_reservations_mu);
  reservations().erase(base);
}

bool records(u32 kind) noexcept { return (kind & MEM_RESERVE) != 0 && (kind & MEM_RESERVE_PLACEHOLDER) == 0; }

// From then on its addresses are not the title's, even if a later
// allocation of the same base and size takes them, which the walk could not
// tell apart. Another thread can be given the same base between the release
// and the forgetting, and its new reservation stays.
bool release_reservation(usize base, const std::function<bool()>& free) {
  const std::optional<Reservation> before = reservation_at(base);
  const bool freed = free();
  if (freed && before) {
    std::lock_guard lock(g_reservations_mu);
    const auto it = reservations().find(base);
    if (it != reservations().end() && it->second == *before) reservations().erase(it);
  }
  return freed;
}

// A live reservation is one allocation: every region in its span is reserved
// or committed and has its base as the allocation's base. So a region
// anywhere in the span that is free or belongs to another allocation means
// it was released (and the span perhaps reused, in part, by memory that is
// not the title's), checked on every region, not only the first.
std::optional<usize> committed_private_with(std::map<usize, usize>& map,
                                            const std::function<std::optional<Region>(usize)>& query) {
  usize total = 0;
  bool complete = true;
  for (auto it = map.begin(); it != map.end();) {
    const usize base = it->first, size = it->second;
    const usize end = base + size < base ? ~usize{0} : base + size;
    usize at = base, committed = 0;
    bool released = false;
    while (at < end) {
      const std::optional<Region> info = query(at);
      if (!info || info->size == 0) {
        complete = false;
        break;
      }
      if (info->state == MEM_FREE || info->allocation_base != base) {
        released = true;
        break;
      }
      const usize past = info->base + info->size < info->base ? ~usize{0} : info->base + info->size;
      const usize next = std::min(past, end);
      if (info->state == MEM_COMMIT && info->type == MEM_PRIVATE) committed += next - at;
      at = next;
    }
    if (released) {
      it = map.erase(it);
      continue;
    }
    total += committed;
    ++it;
  }
  if (!complete) return std::nullopt;
  return total;
}

std::optional<usize> committed_private(std::map<usize, usize>& map) {
  return committed_private_with(map, [](usize at) -> std::optional<Region> {
    MEMORY_BASIC_INFORMATION info{};
    if (VirtualQuery(reinterpret_cast<const void*>(at), &info, sizeof info) == 0) return std::nullopt;
    return Region{reinterpret_cast<usize>(info.BaseAddress), reinterpret_cast<usize>(info.AllocationBase), info.RegionSize,
                  info.State, info.Type};
  });
}

void forget_walked_out(const std::vector<std::pair<usize, Reservation>>& recorded, const std::map<usize, usize>& walked) {
  std::lock_guard lock(g_reservations_mu);
  auto& live = reservations();
  for (const auto& [base, entry] : recorded) {
    if (walked.contains(base)) continue;
    const auto it = live.find(base);
    if (it != live.end() && it->second == entry) live.erase(it);
  }
}

std::optional<bool> title_mode(std::optional<std::string_view> value) {
  if (!value) return false;
  std::string v(*value);
  const auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
  while (!v.empty() && space(v.back())) v.pop_back();
  usize from = 0;
  while (from < v.size() && space(v[from])) ++from;
  v.erase(0, from);
  for (char& c : v)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  if (v.empty() || v == "process") return false;
  if (v == "title") return true;
  return std::nullopt;
}

usize told(std::optional<usize> own, usize process, bool title) noexcept { return own && title ? *own : process; }

usize heap_bytes() noexcept { return g_heap_bytes.load(std::memory_order_relaxed); }
usize physical_bytes() noexcept { return g_physical_bytes.load(std::memory_order_relaxed); }

// The host's, and a released reservation of the title's is forgotten.
i32 title_virtual_free(void* address, usize size, u32 kind) {
  if ((kind & MEM_RELEASE) == 0) return VirtualFree(address, size, kind);
  i32 freed = 0;
  release_reservation(reinterpret_cast<usize>(address), [&] {
    freed = VirtualFree(address, size, kind);
    return freed != 0;
  });
  return freed;
}

bool mapped_pages(usize from, usize to, std::vector<std::pair<usize, std::pair<usize, usize>>>& out) {
  std::unique_lock lock(g_physical_mu, std::try_to_lock);
  if (!lock.owns_lock()) return false;
  const Physical& physical = physical_state();
  usize first = from;
  if (const auto it = physical.view_holding(from); it != physical.views.end()) first = it->first;
  for (auto it = physical.views.lower_bound(first); it != physical.views.end() && it->first < to; ++it) {
    const usize base = it->first, len = it->second.first;
    const Slice& slice = it->second.second;
    const usize section = reinterpret_cast<usize>(slice.section.get());
    usize at = base < from ? base + (from - base + kPage - 1) / kPage * kPage : base;
    for (; at < std::min(base + len, to); at += kPage)
      out.push_back({at, {section, slice.index + (at - base) / kPage}});
  }
  return true;
}

}  // namespace detail

void* XMemVirtualAlloc(void* base, usize size, u32 kind, u64 flags, u32 protect) {
  const u32 asked_kind = kind, asked_protect = protect;
  const auto [lowest, highest] = detail::address_range(flags);
  MEM_ADDRESS_REQUIREMENTS requirements{};
  requirements.LowestStartingAddress = reinterpret_cast<void*>(lowest);
  requirements.HighestEndingAddress = reinterpret_cast<void*>(highest);
  requirements.Alignment = (kind & (kPages2M | kPages64KBit)) == kPages2M ? 2 * kMiB : 0;
  protect = (protect & kHostProtection) == 0 ? PAGE_NOACCESS : protect & kHostProtection;
  // A reservation of 64 KiB pages takes physical pages later
  // (XMemMapPhysicalPages); on the host only a placeholder can.
  // shortcut: committing part of such a reservation later would fail (the
  // title's calls never do); replace that part of the placeholder then.
  const bool placeholder = (kind & kPages64K) == kPages64K && (kind & MEM_COMMIT) == 0;
  if (placeholder) {
    if (kind & MEM_REPLACE_PLACEHOLDER) {
      // Part of a placeholder the title split: it stays one.
      told_reserved(reinterpret_cast<usize>(base), size, asked_kind, flags, asked_protect, true);
      return base;
    }
    protect = PAGE_NOACCESS;
  }
  kind &= ~(kPages2M | kPages64KBit);
  // The write-combined heap is committed as the title allocates from it
  // (the GPU layer's wcdemand), where its allocator's entries are hooked.
  bool on_demand = false;
  if (base == nullptr)
    if (auto f = gpu_hooks().wcdemand_on_demand) on_demand = f(asked_kind, flags, asked_protect);
  if (on_demand) kind &= ~u32{MEM_COMMIT};
  if (placeholder) kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
  MEM_EXTENDED_PARAMETER parameter{};
  parameter.Type = MemExtendedParameterAddressRequirements;
  parameter.Pointer = &requirements;
  // Address requirements apply to reservations at an address of our choice.
  const bool constrained = base == nullptr;
  if (constrained) {
    kind |= MEM_RESERVE;
    // The GPU side copies only the pages the title wrote since its last
    // copy; placeholders cannot be watched (their physical-page views are
    // copied whole).
    if ((kind & MEM_RESERVE_PLACEHOLDER) == 0) kind |= MEM_WRITE_WATCH;
  }
  void* at = virtual_alloc2(base, size, kind, protect, constrained ? &parameter : nullptr, constrained ? 1 : 0);
  // Retried into the freshly freed low-4GiB cushion.
  if (at == nullptr && constrained && (flags & kAddress32Bit) != 0 && release_low4g_cushion())
    at = virtual_alloc2(base, size, kind, protect, &parameter, 1);
  if (at == nullptr) {
    const u32 error = GetLastError();
    LARP_LOG(Warn, "larp_hle::modules::xmem", "XMemVirtualAlloc: failed",
             log_arg("base", hex(reinterpret_cast<uptr>(base))), log_arg("size", size),
             log_arg("size_mb", size / kMiB), log_arg("kind", hex(kind)), log_arg("flags", hex(flags)),
             log_arg("error", last_error_text(error)));
    LARP_LOG(Warn, "larp_hle::modules::xmem", "XMemVirtualAlloc: requested address range", log_arg("size", size),
             log_arg("asked_kind", hex(asked_kind)), log_arg("lowest", hex(lowest)), log_arg("highest", hex(highest)),
             log_arg("code", error));
    if (base == nullptr && (flags & kAddress32Bit) != 0) log_low4g_map();
  } else if (base == nullptr) {
    LARP_LOG(Debug, "larp_hle::modules::xmem", "XMemVirtualAlloc: placed by the host", log_arg("size", size),
             log_arg("kind", hex(kind)), log_arg("flags", hex(flags)), log_arg("at", hex(reinterpret_cast<uptr>(at))));
  }
  if (at != nullptr) {
    told_reserved(reinterpret_cast<usize>(at), size, asked_kind, flags, asked_protect, base != nullptr);
    if (tracking() && detail::records(kind)) detail::record_reservation(reinterpret_cast<usize>(at), size);
  }
  if (on_demand && at != nullptr)
    if (auto f = gpu_hooks().wcdemand_reserved) f(reinterpret_cast<usize>(at), size, protect);
  // What physical pages are mapped into, for their places (Physical::wanted).
  if ((kind & MEM_RESERVE_PLACEHOLDER) != 0 && at != nullptr) {
    std::lock_guard lock(g_physical_mu);
    physical_state().reservations[reinterpret_cast<usize>(at)] = size;
  }
  return at;
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here; remember the flags of XMemVirtualAlloc
// regions if a title tells CPU-only memory apart.
i32 XMemVirtualQuery(void* process, const void* address, BasicInformation* out) {
  static_assert(sizeof(MEMORY_BASIC_INFORMATION) == sizeof out->host);
  if (VirtualQueryEx(process, address, reinterpret_cast<MEMORY_BASIC_INFORMATION*>(out),
                     sizeof(MEMORY_BASIC_INFORMATION)) == 0)
    return 0;
  MEMORY_BASIC_INFORMATION host;
  std::memcpy(&host, out->host, sizeof host);
  out->flags = host.State == MEM_COMMIT ? kGraphics : 0;
  out->tag_code = 0;
  std::memset(out->tag, 0, sizeof out->tag);
  return 1;
}

void* XMemAlloc(usize size, u64 attributes) {
  const uptr hook = hooks().alloc;
  if (hook == 0) return XMemAllocDefault(size, attributes);
  return reinterpret_cast<AllocRoutine>(hook)(size, attributes);
}

void XMemFree(void* address, u64 attributes) {
  const uptr hook = hooks().free;
  if (hook == 0) return XMemFreeDefault(address, attributes);
  reinterpret_cast<FreeRoutine>(hook)(address, attributes);
}

void* XMemAllocDefault(usize size, u64 attributes) {
  if (attributes & kAlloc32Bit)
    return XMemVirtualAlloc(nullptr, size, MEM_RESERVE | MEM_COMMIT, kGraphics | kAddress32Bit, PAGE_READWRITE);
  usize block_size = 0, align = 0;
  if (!detail::layout(size, attributes, &block_size, &align)) return nullptr;
  // shortcut: the host heap's addresses lie above 2^40, unlike the
  // console's; nothing seen builds ray-tracing structures in this memory.
  // The heap the program installed (the release's allocator), else the C
  // runtime's. The header says which, in the alignment's lowest bit (an
  // alignment is a power of two of 16 or more).
  const bool installed = g_use_default_heap.load(std::memory_order_acquire);
  u8* const block = static_cast<u8*>(installed ? g_default_heap.alloc(block_size, align)
                                               : _aligned_malloc(block_size, align));
  if (block == nullptr) return nullptr;
  g_heap_bytes.fetch_add(block_size, std::memory_order_relaxed);
  // The block holds the alignment (at least the header) and then `size` bytes.
  u8* const user = block + align;
  const usize header[2] = {block_size, align | (installed ? kFromInstalledHeap : 0)};
  std::memcpy(user - kHeader, header, sizeof header);
  return user;
}

void XMemFreeDefault(void* address, u64 attributes) {
  if (address == nullptr) return;
  if (attributes & kAlloc32Bit) {
    const auto free = [&] { return VirtualFree(address, 0, MEM_RELEASE) != 0; };
    if (tracking()) {
      detail::release_reservation(reinterpret_cast<usize>(address), free);
    } else {
      free();
    }
    return;
  }
  u8* const user = static_cast<u8*>(address);
  usize header[2];
  std::memcpy(header, user - kHeader, sizeof header);
  g_heap_bytes.fetch_sub(header[0], std::memory_order_relaxed);
  const usize align = header[1] & ~kFromInstalledHeap;
  if ((header[1] & kFromInstalledHeap) != 0) {
    g_default_heap.free(user - align, header[0], align);
  } else {
    _aligned_free(user - align);
  }
}

bool set_default_heap(const DefaultHeap& heap) noexcept {
  if (heap.alloc == nullptr || heap.free == nullptr) return false;
  bool expected = false;
  if (!g_default_heap_set.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    LARP_LOG(Warn, "larp_hle::modules::xmem", "XMemAllocDefault: a second heap is not taken; the first stays");
    return false;
  }
  g_default_heap = heap;
  g_use_default_heap.store(true, std::memory_order_release);
  LARP_LOG(Info, "larp_hle::modules::xmem",
           "XMemAllocDefault: blocks come from the program's allocator, as the release's (LARP_XMEM_SYSTEM_HEAP=1: "
           "from the C runtime's heap)");
  return true;
}

void use_installed_default_heap(bool use) noexcept {
  g_use_default_heap.store(use && g_default_heap_set.load(std::memory_order_acquire), std::memory_order_release);
}

bool default_heap_installed() noexcept { return g_use_default_heap.load(std::memory_order_acquire); }

bool system_heap_asked(std::optional<std::string_view> value) noexcept {
  if (!value) return false;
  std::string_view v = *value;
  const auto blank = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
  while (!v.empty() && blank(v.front())) v.remove_prefix(1);
  while (!v.empty() && blank(v.back())) v.remove_suffix(1);
  const auto is = [&](std::string_view word) {
    if (v.size() != word.size()) return false;
    for (usize i = 0; i < v.size(); ++i) {
      const char c = (v[i] >= 'A' && v[i] <= 'Z') ? static_cast<char>(v[i] + ('a' - 'A')) : v[i];
      if (c != word[i]) return false;
    }
    return true;
  };
  return is("1") || is("on") || is("true") || is("yes");
}

i32 XMemIsToolsMemAvailable() { return 0; }

void alias_pool_pages(usize count) {
  g_alias_pool_pages.store(count, std::memory_order_relaxed);
  static std::once_flag once;
  std::call_once(once, [] { AddVectoredExceptionHandler(1, &alias_pool_touched); });
}

i32 XMemAllocatePhysicalPages(u64 flags, usize* count, usize* pages) {
  if (count == nullptr || pages == nullptr) return 0;
  const usize n = *count;
  if (n == 0 || n > ~usize{0} / kPage) return 0;
  const usize size = n * kPage;
  // A pagefile-backed section of `size` bytes, committed whole. On Windows
  // it is charged to the commit limit at once, and the title asks for
  // several GiB at a time, which a busy host may not have (errors 1450,
  // 1455): then a reserved section, its pages committed when first mapped.
  const auto make = [&](u32 kind) {
    return CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE | kind, static_cast<u32>(u64{size} >> 32),
                              static_cast<u32>(size), nullptr);
  };
  const bool pool = n == g_alias_pool_pages.load(std::memory_order_relaxed);
  HANDLE handle = pool ? make(SEC_RESERVE) : make(SEC_COMMIT);
  const bool whole = !pool && handle != nullptr;
  if (!whole && !pool) {
    LARP_LOG(Warn, "larp_hle::modules::xmem",
             "physical pages: a section could not be committed whole, made reserved with its pages committed as they "
             "are mapped",
             log_arg("n", n), log_arg("error", last_error_text(GetLastError())));
    handle = make(SEC_RESERVE);
  }
  if (handle == nullptr) {
    LARP_LOG(Warn, "larp_hle::modules::xmem", "XMemAllocatePhysicalPages: failed", log_arg("n", n),
             log_arg("error", last_error_text(GetLastError())));
    *count = 0;
    return 0;
  }
  LARP_LOG(Debug, "larp_hle::modules::xmem", "XMemAllocatePhysicalPages: allocated", log_arg("n", n),
           log_arg("flags", hex(flags)));
  // Every page of a section committed whole is committed.
  const auto section = std::make_shared<Section>(handle, n, whole, size, pool);
  g_physical_bytes.fetch_add(size, std::memory_order_relaxed);
  std::lock_guard lock(g_physical_mu);
  Physical& physical = physical_state();
  const usize first = physical.next_page;
  physical.next_page += n * kFrames;
  for (usize index = 0; index < n; ++index) {
    const usize number = first + index * kFrames;
    physical.pages[number] = Page{section, std::nullopt};
    pages[index] = number;
  }
  return 1;
}

i32 XMemFreePhysicalPages(usize n, const usize* pages) {
  if (pages == nullptr) return 0;
  std::lock_guard lock(g_physical_mu);
  Physical& physical = physical_state();
  for (usize i = 0; i < n; ++i) {
    if (physical.pages.erase(pages[i]) != 0) g_physical_bytes.fetch_sub(kPage, std::memory_order_relaxed);
  }
  return 1;
}

void* XMemMapPhysicalPages(void* address, usize n, const usize* pages) {
  const usize base = reinterpret_cast<usize>(address);
  std::lock_guard lock(g_physical_mu);
  Physical& physical = physical_state();
  // Pages already shown where the title maps them are left as they are:
  // they show the same bytes, and nothing is told to the GPU side either.
  if (pages != nullptr && n > 0 && shown_already(physical, base, pages, n)) return address;
  // Until the pages are mapped again: `unmap` takes whole views away and
  // maps what stays of them again, and a mapped view is a reservation until
  // it is committed. A read of title memory in place must not fall into
  // that gap (the GPU layer's title_memory_remapping); the table is held
  // across that wait, as in the Rust.
  std::pair<usize, usize> r = reach(physical, base, n * kPage);
  if (pages != nullptr) r = joins(physical, r.first, r.second);
  const Remapping changing(r.first, r.second - r.first);
  unmap(physical, base, n * kPage);
  if (pages == nullptr) return address;
  // Pages mapped for the first time take their places by their addresses.
  const std::optional<usize> wanted = physical.wanted(base);
  for (usize k = 0; k < n; ++k) (void)physical.slice(pages[k], wanted ? std::optional<usize>(*wanted + k) : std::nullopt);
  usize i = 0;
  while (i < n) {
    const std::optional<Slice> first = physical.placed(pages[i]);
    if (!first) {
      LARP_LOG(Warn, "larp_hle::modules::xmem", "XMemMapPhysicalPages: unknown page", log_arg("page", pages[i]));
      return nullptr;
    }
    // One view per run of consecutive slices of one section.
    usize run = 1;
    while (i + run < n) {
      const std::optional<Slice> s = physical.placed(pages[i + run]);
      if (!s || !same(s->section, first->section) || s->index != first->index + run) break;
      ++run;
    }
    if (!map_joined(physical, base + i * kPage, run * kPage, *first)) return nullptr;
    i += run;
  }
  return address;
}

i32 XMemMapPhysicalPagesScatter(void* const* addresses, usize n, const usize* pages) {
  if (addresses == nullptr) return 0;
  // Addresses that follow one another and are all mapped or all cleared go
  // to XMemMapPhysicalPages as one run: one view for the pages that also
  // follow one another in their section, one call to take a run away.
  const auto address = [&](usize i) { return reinterpret_cast<usize>(addresses[i]); };
  const auto clear = [&](usize i) { return pages == nullptr || pages[i] == 0; };
  // Pages shown already where the title maps them stay out of the runs.
  std::vector<bool> shown(n);
  {
    std::lock_guard lock(g_physical_mu);
    const Physical& physical = physical_state();
    for (usize i = 0; i < n; ++i) shown[i] = !clear(i) && shown_already(physical, address(i), pages + i, 1);
  }
  usize i = 0;
  while (i < n) {
    if (shown[i]) {
      ++i;
      continue;
    }
    usize run = 1;
    while (i + run < n && !shown[i + run] && address(i + run) == address(i) + run * kPage && clear(i + run) == clear(i))
      ++run;
    if (XMemMapPhysicalPages(addresses[i], run, clear(i) ? nullptr : pages + i) == nullptr) return 0;
    i += run;
  }
  return 1;
}

// The title's budget and what it uses (see below). No tools memory: a retail
// console.
// shortcut: all fields are filled whatever the flags ask for, and use is not
// split by bandwidth class (GPU-optimal use reads 0).
i32 XMemGetWorkingSetStatistics(u32 which, WorkingSet* out) {
  if (out == nullptr) return 0;
  PROCESS_MEMORY_COUNTERS counters{};
  counters.cb = sizeof counters;
  K32GetProcessMemoryInfo(GetCurrentProcess(), &counters, counters.cb);
  const auto [gpu_optimal, standard] = gpu::console::title_memory(gpu::console::current());
  // "Used" was all the process has committed, the layer's own memory and the
  // card's included (27 GB in one run's gameplay against a limit of 13.5 GB):
  // a title that budgets its streaming from these two figures believes it is
  // far over its limit. The title's own memory (title_used) is told with
  // `LARP_TITLE_MEMORY=title`, and then both are logged, to compare.
  // What the title is told, logged at the first asking and at every 1,024th.
  static std::atomic<u64> g_asked{0};
  const u64 asked = g_asked.fetch_add(1, std::memory_order_relaxed);
  const bool logged = asked % 1024 == 0;
  // The title's own figure only when it is told it: nothing of it is
  // recorded otherwise (tracking()).
  const bool title = report_title_memory();
  const std::optional<usize> own = title ? title_used() : std::nullopt;
  const usize process = counters.PagefileUsage;
  WorkingSet stats{};
  stats.title_limit = gpu_optimal + standard - g_transferred.load(std::memory_order_relaxed);
  stats.title_used = detail::told(own, process, title);
  stats.gpu_optimal_limit = gpu_optimal;
  if (logged) {
    LARP_LOG_RATE(Info, 64, 0, "larp_hle::modules::xmem", "title memory: the title asked how much it uses",
                  log_arg("asked", asked + 1), log_arg("which", which), log_arg("limit_mb", stats.title_limit >> 20),
                  log_arg("told_mb", stats.title_used >> 20),
                  log_arg("title_mb", own ? "Some(" + std::to_string(*own >> 20) + ")" : std::string("None")),
                  log_arg("process_mb", process >> 20));
  }
  *out = stats;
  return 1;
}

i32 XMemTransferMemory(u32 kind, usize size) {
  constexpr u32 kTitleToSystem = 0;
  LARP_LOG(Debug, "larp_hle::modules::xmem", "XMemTransferMemory: called", log_arg("kind", kind), log_arg("size", size));
  if (size == 0) return 1;
  if (size > ~usize{0} - (2 * kMiB - 1)) return 0;
  size = (size + 2 * kMiB - 1) / (2 * kMiB) * (2 * kMiB);
  if (kind != kTitleToSystem) return 0;
  const usize standard = gpu::console::title_memory(gpu::console::current()).second;
  usize t = g_transferred.load(std::memory_order_relaxed);
  for (;;) {
    if (t > ~usize{0} - size || t + size > standard) return 0;
    if (g_transferred.compare_exchange_weak(t, t + size, std::memory_order_relaxed)) return 1;
  }
}

bool mapped_pages_c(uptr from, uptr to, void* ctx, GpuHooks::MappedPagesPush push) {
  std::vector<std::pair<usize, std::pair<usize, usize>>> out;
  if (!detail::mapped_pages(from, to, out)) return false;
  for (const auto& [at, page] : out) push(ctx, at, page.first, page.second);
  return true;
}

bool report_title_memory() {
  static const bool title = [] {
    const char* const raw = std::getenv("LARP_TITLE_MEMORY");
    const std::optional<bool> mode = detail::title_mode(raw ? std::optional<std::string_view>(raw) : std::nullopt);
    if (!mode) {
      LARP_LOG(Warn, "larp_hle::modules::xmem", "LARP_TITLE_MEMORY is neither `title` nor `process`: taken as `process`",
               log_arg("value", std::string_view(raw)));
    }
    const bool on = mode.value_or(false);
    LARP_LOG(Info, "larp_hle::modules::xmem",
             "title memory: what the title is told it uses (LARP_TITLE_MEMORY=title|process)", log_arg("title", on));
    return on;
  }();
  return title;
}

void reserve_low4g_cushion() {
  std::lock_guard lock(g_low4g_mu);
  if (g_low4g_cushion != 0) return;
  MEM_ADDRESS_REQUIREMENTS requirements{};
  requirements.HighestEndingAddress = reinterpret_cast<void*>(usize{0xFFFF'FFFF});
  MEM_EXTENDED_PARAMETER parameter{};
  parameter.Type = MemExtendedParameterAddressRequirements;
  parameter.Pointer = &requirements;
  for (const usize mb : {usize{512}, usize{384}, usize{256}}) {
    // Reserves virtual address space only (no commit).
    void* const at = virtual_alloc2(nullptr, mb * kMiB, MEM_RESERVE, PAGE_NOACCESS, &parameter, 1);
    if (at != nullptr) {
      g_low4g_cushion = reinterpret_cast<usize>(at);
      LARP_LOG(Info, "larp_hle::modules::xmem", "xmem: reserved low-4GiB cushion for 32-bit title allocations",
               log_arg("at", hex(reinterpret_cast<uptr>(at))), log_arg("size_mb", mb));
      return;
    }
  }
}

HleModule release_module() {
  static constexpr std::string_view kDlls[] = {"kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"};
  return HleModule{"xmem release", kDlls, {HleExport{"VirtualFree", reinterpret_cast<uptr>(&detail::title_virtual_free)}}};
}

HleModule module() {
  static constexpr std::string_view kDlls[] = {"xmem.dll"};
  return HleModule{"xmem",
                   kDlls,
                   {
                       LARP_HLE_EXPORT(XMemAlloc),
                       LARP_HLE_EXPORT(XMemFree),
                       LARP_HLE_EXPORT(XMemAllocDefault),
                       LARP_HLE_EXPORT(XMemFreeDefault),
                       LARP_HLE_EXPORT(XMemIsToolsMemAvailable),
                       LARP_HLE_EXPORT(XMemAllocatePhysicalPages),
                       LARP_HLE_EXPORT(XMemFreePhysicalPages),
                       LARP_HLE_EXPORT(XMemMapPhysicalPages),
                       LARP_HLE_EXPORT(XMemMapPhysicalPagesScatter),
                       LARP_HLE_EXPORT(XMemVirtualAlloc),
                       LARP_HLE_EXPORT(XMemVirtualQuery),
                       LARP_HLE_EXPORT(XMemGetWorkingSetStatistics),
                       LARP_HLE_EXPORT(XMemTransferMemory),
                   }};
}

}  // namespace larp::hle::xmem
