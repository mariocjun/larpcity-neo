// Port of larp-gpu pipeline/blobs.rs.
//
// The host's pipeline library, which this replaced, is written whole at
// every save. Here:
// - An entry's name is split into its first two hex digits and the rest.
//   Native Windows uses a directory for the adapter, driver and PIX mode, or
//   keeps blobs in process if that identity is unavailable.
// - An entry that is short, of another tag or whose hash does not match is
//   counted as damaged and taken as absent.
// - The one lock shared with creation is the map of blobs still queued, held
//   for a lookup, an insert or a removal and never over a disk call. What the
//   queue holds when the process is killed is lost and compiled again by the
//   next run.
// - The host refuses a blob of another adapter, driver or vkd3d-proton build
//   or of another description: the pipeline is then created without it, the
//   code counted, and the entry replaced. Under vkd3d-proton each such host
//   has a folder of its own (`vkd3d_host`).
// - The list of the title's creations (`created`) is appended to by the
//   writer (at most every 20 s, from the sweep), and at the end.
#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>

#include "larp/core/hash.h"
#include "larp/core/log.h"
#include "larp/core/pipeline_note.h"
#include "larp/core/prof.h"
#include "larp/gpu/neo_blobs.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/pso_pack.h"

namespace larp::gpu::pipeline::blobs {
namespace {

using Clock = std::chrono::steady_clock;
using Blob = std::shared_ptr<const std::vector<u8>>;

// (Rust's str::trim, for the ASCII the switches hold.)
std::string_view trim(std::string_view text) {
  const auto is_space = [](char ch) { return ch == ' ' || (ch >= '\t' && ch <= '\r'); };
  while (!text.empty() && is_space(text.front())) text.remove_prefix(1);
  while (!text.empty() && is_space(text.back())) text.remove_suffix(1);
  return text;
}

// Microseconds and milliseconds since the first call (host::now_us, now_ms).
u64 now_us() {
  static const Clock::time_point epoch = Clock::now();
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - epoch).count());
}
u64 now_ms() {
  static const Clock::time_point epoch = Clock::now();
  return static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - epoch).count());
}
f64 ms_since(Clock::time_point began) {
  return std::chrono::duration<f64, std::milli>(Clock::now() - began).count();
}

// A time measured many times: how many, the total and the longest, in
// microseconds.
struct Timed {
  std::atomic<u64> n{0}, total{0}, longest{0};
  void add(Clock::duration took) {
    const u64 us = static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(took).count());
    n.fetch_add(1, std::memory_order_relaxed);
    total.fetch_add(us, std::memory_order_relaxed);
    u64 seen = longest.load(std::memory_order_relaxed);
    while (seen < us && !longest.compare_exchange_weak(seen, us, std::memory_order_relaxed)) {
    }
  }
  // "<n> in <total> ms, longest <longest> ms".
  [[nodiscard]] std::string text() const {
    char out[96];
    std::snprintf(out, sizeof out, "%llu in %.1f ms, longest %.1f ms",
                  static_cast<unsigned long long>(n.load(std::memory_order_relaxed)),
                  static_cast<f64>(total.load(std::memory_order_relaxed)) / 1e3,
                  static_cast<f64>(longest.load(std::memory_order_relaxed)) / 1e3);
    return out;
  }
};

// The kinds of pipeline `pipeline` is given.
constexpr std::array<std::string_view, 3> kKinds = {"compute", "graphics", "mesh"};

struct CountsState {
  // Pipelines whose entry was not on disk, was damaged, or was refused by
  // the host (and created without it).
  std::atomic<u64> absent{0}, damaged{0};
  // Entries written, and their bytes (header included); writes that failed;
  // GetCachedBlob calls that failed.
  std::atomic<u64> written{0}, written_bytes{0}, write_failed{0}, blob_failed{0};
  // Entries in the writer's queue now, and the most at once.
  std::atomic<u64> queue{0}, queue_peak{0};
  Timed write, get_blob, read;
  // Creation by kind: with a blob (accepted), and without.
  std::array<Timed, 3> with_blob, without;
  // Creation by a title thread that waited for it (in_play): with its blob,
  // and compiled without one.
  Timed in_play_from_blob, in_play_compiled;
  // The bytes of the blobs pipelines were created with, by kind.
  std::array<std::atomic<u64>, 3> blob_bytes{};
};

using PendingMap = std::unordered_map<std::string, Blob>;
// Entries awaiting the writer, or retained for this process when the native
// device's identity could not be established.
struct Pending {
  std::mutex mu;
  PendingMap map;
};

// What the writer is given.
struct Job {
  // An entry: written unless one is there already, or over it (`replace`:
  // the one there was refused or damaged). Without a blob: the list of the
  // title's creations, and the counts' line after it.
  Path dir;
  std::shared_ptr<Pending> pending;
  std::shared_ptr<pso_pack::PsoPack> pack;
  std::string name;
  Blob blob;
  bool replace = false;
};

// The creations running now: thread, what (load, make), the pipeline, and since when.
struct Running {
  u32 thread;
  std::string_view what;
  std::string name;
  u64 since;
  u64 serial;
};

struct State {
  std::mutex dir_mu;
  std::optional<Path> dir;
  // The run's store, made once the folder (and on native Windows the
  // device's identity) is known.
  std::shared_ptr<detail::Store> store;
  // Set once the native device and its capture mode have been selected.
  std::optional<std::optional<WindowsIdentity>> windows_identity;
  std::optional<bool> blobs_on;
  std::optional<u64> retained_cap;
  std::optional<std::optional<std::string>> vkd3d_host;

  CountsState counts;
  std::mutex calls_mu;
  std::vector<Running> calls;
  u64 calls_started = 0;
  // Blobs the host refused at creation, by result code.
  std::mutex refused_mu;
  std::map<i32, u64> refused;
  // The writer's channel.
  std::mutex jobs_mu;
  std::condition_variable jobs_cv;
  std::deque<Job> jobs;
  std::once_flag writer_once;
  bool writer = false;
};
State& state() {
  static State& s = *new State;
  return s;
}

std::atomic<u64> g_made{0}, g_loaded{0}, g_passed_over{0};
std::atomic<u64> g_shared{0};

// The pipeline this thread is making (its shaders), for the calls' list.
thread_local std::string t_label;
// This thread makes a pipeline only for its blob (`unless_on_disk`), and
// whether `pipeline` passed one over because it had one.
thread_local std::pair<bool, bool> t_warming{false, false};
thread_local bool t_cached_only = false;
// This thread is making a pipeline a title thread waited for (in_play).
thread_local WaitCreations* t_in_play = nullptr;
// The name of the pipeline `pipeline` was last asked for on this thread
// (take_last_name).
thread_local std::optional<std::string> t_last_name;

void trail(const std::string& what) {
  if (pipeline_hooks().host_trail != nullptr) pipeline_hooks().host_trail(what);
}

// A creation of this thread, listed until dropped.
struct Call {
  u32 thread;
  u64 since;
  u64 serial;
  u64* overlaps;
  Call(std::string_view what, std::string_view entry, u64* others = nullptr)
      : thread(thread::current_id()), since(now_us()), overlaps(others) {
    std::string text(entry);
    text += ' ';
    text += t_label;
    State& s = state();
    std::lock_guard lock(s.calls_mu);
    serial = ++s.calls_started;
    if (overlaps) *overlaps = s.calls.size();
    s.calls.push_back(Running{thread, what, std::move(text), since, serial});
  }
  ~Call() {
    State& s = state();
    std::lock_guard lock(s.calls_mu);
    // Include calls that started and ended entirely inside this one.
    // Overlap of registered scopes cannot establish driver serialization.
    if (overlaps) *overlaps += s.calls_started - serial;
    // Nested calls on one thread can share a microsecond timestamp.
    std::erase_if(s.calls, [&](const Running& c) { return c.serial == serial; });
  }
};

// Under vkd3d-proton, what it takes a cached blob by, as 16 hex digits: a
// hash of the blob header's version, vendor and device, its build, its shader
// interface key and the driver's cache UUID (a blob that differs in one of
// them is refused), read from the blob of a pipeline of our own. None on
// Windows, where a blob's layout is the driver's own, and if that pipeline or
// its blob is not to be had. (Called with `dir_mu` held.)
std::optional<std::string> vkd3d_host() {
  State& s = state();
  if (s.vkd3d_host) return *s.vkd3d_host;
  s.vkd3d_host.emplace();
  if (!thread::under_wine()) return std::nullopt;
  ID3D12PipelineState* const pso =
      pipeline_hooks().indirect_own_pipeline != nullptr ? pipeline_hooks().indirect_own_pipeline() : nullptr;
  if (pso == nullptr) {
    LARP_LOG(Warn, "gpu", "pipeline blobs: no pipeline of ours to read the host from, the entries are in `blobs`");
    return std::nullopt;
  }
  // Version, vendor, device (12 bytes), a checksum of the contents (4), then
  // build, interface key and UUID (32).
  std::vector<u8> head;
  ID3DBlob* blob = nullptr;
  if (SUCCEEDED(pso->GetCachedBlob(&blob)) && blob != nullptr) {
    const u8* const bytes = static_cast<const u8*>(blob->GetBufferPointer());
    if (blob->GetBufferSize() >= 48) {
      head.assign(bytes, bytes + 12);
      head.insert(head.end(), bytes + 16, bytes + 48);
    }
    blob->Release();
  }
  if (head.empty()) {
    LARP_LOG(Warn, "gpu",
             "pipeline blobs: no cached blob of our own pipeline to read the host from, the entries are in `blobs`");
    return std::nullopt;
  }
  // FNV-1a, 64 bits.
  u64 hash = 0xcbf2'9ce4'8422'2325;
  for (const u8 b : head) hash = (hash ^ b) * 0x0100'0000'01b3;
  char host[17];
  std::snprintf(host, sizeof host, "%016llx", static_cast<unsigned long long>(hash));
  const auto word = [&](usize at) {
    u64 v;
    std::memcpy(&v, head.data() + at, 8);
    return v;
  };
  LARP_LOG(Info, "gpu",
           "pipeline blobs: this host's entries (vkd3d-proton's build, its shader interface key and the driver's "
           "cache UUID)",
           log_arg("folder", std::string("blobs-") + host), log_arg("build", word(12)),
           log_arg("interface_key", word(20)),
           log_arg("cache_uuid", pipeline::detail::hex(std::span<const u8>(head).subspan(28, 16))));
  s.vkd3d_host = std::optional<std::string>(host);
  return *s.vkd3d_host;
}

// `path` in the form Windows opens past MAX_PATH, as Rust's std::fs makes it
// (std's sys/path/windows.rs, get_long_path): from 248 characters on (a
// folder's limit, MAX_PATH - 12), the absolute path behind \\?\ (\\?\UNC\ for
// a share). Shorter paths, and ones already behind \\?\, are kept.
Path long_path(const Path& path) {
  constexpr usize kLegacy = MAX_PATH - 12;
  const std::wstring& given = path.native();
  if (given.size() < kLegacy || given.starts_with(L"\\\\?\\")) return path;
  std::error_code ec;
  const Path full = std::filesystem::absolute(path, ec);
  if (ec) return path;
  std::wstring text = full.lexically_normal().make_preferred().native();
  if (text.starts_with(L"\\\\?\\")) return Path(std::move(text));
  if (text.starts_with(L"\\\\")) return Path(L"\\\\?\\UNC\\" + text.substr(2));
  return Path(L"\\\\?\\" + text);
}

// The entry's file for the pipeline named `name` (32 hex digits), behind
// \\?\ when it is long (long_path): the writer's folders, its temporary file
// and the rename, and the reads, all go through it.
Path path_of(const Path& folder, std::string_view entry) {
  const usize split = std::min<usize>(entry.size(), 2);
  return long_path(folder / entry.substr(0, split) / entry.substr(split));
}

// What `read` found for a pipeline: the host's blob; no entry; or an entry
// that is short, of another tag or whose hash does not match.
struct Found {
  enum Kind : u8 { Memory, File, Absent, Damaged } kind = Absent;
  Blob blob;
};

// The entry named `name`: still in the writer's queue, or on disk.
Found read(const detail::Store& store, std::string_view entry);
std::shared_ptr<pso_pack::PsoPack> pack_of(const detail::Store& store) noexcept;

// Removes a completed job's blob if a later job has not replaced it.
void forget(Pending& pending, const std::string& entry, const Blob& blob) {
  {
    std::lock_guard lock(pending.mu);
    if (const auto it = pending.map.find(entry); it != pending.map.end() && it->second == blob) pending.map.erase(it);
  }
  state().counts.queue.fetch_sub(1, std::memory_order_release);
}

// Writes the entry named `name` (the writer's thread): to a temporary name
// beside it, renamed over it when whole.
void write(const Path& folder, const std::string& entry, std::span<const u8> blob, bool replace) {
  LARP_ZONE("pipeline blob: write");
  State& s = state();
  const Path path = path_of(folder, entry);
  std::error_code ec;
  if (!replace && std::filesystem::is_regular_file(path, ec)) return;
  const auto began = Clock::now();
  // A writer finishes one file before taking another. The process and
  // thread IDs distinguish concurrent writers, even across instances.
  // At most 25 characters, shorter than the 30-digit final name. Appending
  // a suffix to the entry could exceed MAX_PATH even when the entry fits.
  const Path tmp = path.parent_path() / (std::to_wstring(GetCurrentProcessId()) + L"-" +
                                        std::to_wstring(GetCurrentThreadId()) + L".tmp");
  std::filesystem::create_directories(path.parent_path(), ec);
  DWORD why = ec ? static_cast<DWORD>(ec.value()) : ERROR_SUCCESS;
  bool ok = !ec;
  if (ok) {
    const HANDLE file = CreateFileW(tmp.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    ok = file != INVALID_HANDLE_VALUE;
    if (ok) {
      const auto head = header(blob);
      DWORD wrote = 0;
      ok = WriteFile(file, head.data(), static_cast<DWORD>(head.size()), &wrote, nullptr) != 0 && wrote == head.size();
      usize at = 0;
      while (ok && at < blob.size()) {
        ok = WriteFile(file, blob.data() + at, static_cast<DWORD>(std::min<usize>(blob.size() - at, usize{1} << 30)),
                       &wrote, nullptr) != 0;
        at += wrote;
      }
      if (!ok) why = GetLastError();
      CloseHandle(file);
    } else {
      why = GetLastError();
    }
    if (ok) {
      ok = MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
      if (!ok) why = GetLastError();
    }
  }
  s.counts.write.add(Clock::now() - began);
  if (ok) {
    s.counts.written.fetch_add(1, std::memory_order_relaxed);
    s.counts.written_bytes.fetch_add(kHeader + blob.size(), std::memory_order_relaxed);
  } else {
    DeleteFileW(tmp.c_str());
    if (s.counts.write_failed.fetch_add(1, std::memory_order_relaxed) == 0)
      LARP_LOG(Warn, "gpu", "pipeline blobs: an entry was not written", log_arg("error", u32{why}),
               log_arg("path", path.string()));
  }
}

// The counts' lines, said `at` a save of the list, the end, or the
// diagnostics report: pipelines created with their blob and made without one
// (no entry on disk, a damaged entry, or a blob the host refused, by result
// code), entries written by the writer thread and their MB, its queue now
// and at most, and the times.
void say(std::string_view at) {
  State& s = state();
  const CountsState& c = s.counts;
  const auto load = [](const std::atomic<u64>& v) { return v.load(std::memory_order_relaxed); };
  std::string refused;
  {
    std::lock_guard lock(s.refused_mu);
    u64 n = 0;
    std::string codes;
    for (const auto& [code, count] : s.refused) {
      n += count;
      char text[48];
      std::snprintf(text, sizeof text, "%s%llu with %#x", codes.empty() ? "" : ", ",
                    static_cast<unsigned long long>(count), static_cast<u32>(code));
      codes += text;
    }
    refused = codes.empty() ? "0" : std::to_string(n) + " (" + codes + ")";
  }
  const auto by_kind = [&](const std::array<Timed, 3>& timed) {
    std::string out;
    for (usize i = 0; i < 3; ++i) {
      if (i != 0) out += "; ";
      out += kKinds[i];
      out += ' ';
      out += timed[i].text();
    }
    return out;
  };
  std::string blob_mb;
  u64 loaded_n = 0, made_n = 0;
  for (usize i = 0; i < 3; ++i) {
    char text[48];
    std::snprintf(text, sizeof text, "%s%.*s %.0f", i == 0 ? "" : "; ", static_cast<int>(kKinds[i].size()),
                  kKinds[i].data(), static_cast<f64>(load(c.blob_bytes[i])) / 1e6);
    blob_mb += text;
    loaded_n += load(c.with_blob[i].n);
    made_n += load(c.without[i].n);
  }
  LARP_LOG(Debug, "gpu", "pipeline blobs since the start: created with their blob and made without one",
           log_arg("at", at), log_arg("loaded_with_blob", loaded_n), log_arg("made_without", made_n),
           log_arg("no_entry", load(c.absent)), log_arg("damaged", load(c.damaged)), log_arg("refused", refused));
  LARP_LOG(Debug, "gpu", "pipeline blobs since the start: entries written by the writer thread, its queue",
           log_arg("written", load(c.written)), log_arg("written_mb", static_cast<f64>(load(c.written_bytes)) / 1e6),
           log_arg("write_failed", load(c.write_failed)), log_arg("no_blob_from_host", load(c.blob_failed)),
           log_arg("queue_now", load(c.queue)), log_arg("queue_peak", load(c.queue_peak)));
  LARP_LOG(Debug, "gpu", "pipeline blobs since the start: the times of writes, GetCachedBlob and reads",
           log_arg("writes", c.write.text()), log_arg("get_cached_blob", c.get_blob.text()),
           log_arg("reads", c.read.text()));
  LARP_LOG(Debug, "gpu",
           "pipeline blobs since the start: creation with a blob and without by kind, the MB of the blobs created with",
           log_arg("create_with_blob", by_kind(c.with_blob)), log_arg("create_without", by_kind(c.without)),
           log_arg("blob_mb", blob_mb));
}

// Sends `job` to the writer, started on first use; whether it went.
bool send(Job job) {
  State& s = state();
  std::call_once(s.writer_once, [&] {
    s.writer = pipeline::detail::spawn(
        "larp-pipeline-blobs",
        [&s] {
          for (;;) {
            Job next;
            std::vector<Job> batch;
            {
              std::unique_lock lock(s.jobs_mu);
              s.jobs_cv.wait(lock, [&] { return !s.jobs.empty(); });
              next = std::move(s.jobs.front());
              s.jobs.pop_front();
              if (next.blob != nullptr && next.pack != nullptr && key_from_hex(next.name).has_value()) {
                batch.push_back(std::move(next));
                while (batch.size() < 256 && !s.jobs.empty() && s.jobs.front().blob != nullptr &&
                       s.jobs.front().pack == batch.front().pack &&
                       key_from_hex(s.jobs.front().name).has_value()) {
                  batch.push_back(std::move(s.jobs.front()));
                  s.jobs.pop_front();
                }
              }
            }
            // LarpCity Neo (common/0005): the writer's priority for its queue.
            neo::blobs::writer_pace(s.counts.queue.load(std::memory_order_relaxed));
            if (!batch.empty()) {
              std::vector<pso_pack::BatchItem> items;
              items.reserve(batch.size());
              for (const Job& j : batch) {
                items.push_back(pso_pack::BatchItem{*key_from_hex(j.name), *j.blob, j.replace});
              }
              const auto began = Clock::now();
              u64 wrote_bytes = 0;
              bool io_ok = true;
              const usize wrote_n = batch.front().pack->append_batch(items, false, &wrote_bytes, &io_ok);
              s.counts.write.add(Clock::now() - began);
              if (io_ok) {
                s.counts.written.fetch_add(wrote_n, std::memory_order_relaxed);
                s.counts.written_bytes.fetch_add(wrote_bytes, std::memory_order_relaxed);
              } else {
                s.counts.write_failed.fetch_add(batch.size(), std::memory_order_relaxed);
              }
              for (Job& j : batch) {
                j.pack.reset();
                forget(*j.pending, j.name, j.blob);
              }
            } else if (next.blob != nullptr) {
              write(next.dir, next.name, *next.blob, next.replace);
              forget(*next.pending, next.name, next.blob);
            } else {
              std::shared_ptr<pso_pack::PsoPack> active_pack;
              {
                std::lock_guard lock(s.dir_mu);
                if (s.store != nullptr) active_pack = pack_of(*s.store);
              }
              if (active_pack != nullptr) (void)active_pack->flush_index();
              save_created();
              say("a save of the list");
            }
          }
        },
        // Below the title's threads and ours that it waits for.
        true);
    if (!s.writer)
      LARP_LOG(Warn, "gpu", "pipeline blobs: no thread to write them, pipelines are not kept");
  });
  if (!s.writer) return false;
  {
    std::lock_guard lock(s.jobs_mu);
    s.jobs.push_back(std::move(job));
  }
  s.jobs_cv.notify_one();
  return true;
}

std::string hresult_text(Hresult hr);

}  // namespace

namespace detail {

// The persistent store of one scope: the folder its entries are kept in (none:
// blobs are kept in this process alone), what awaits the writer or is retained,
// and the retained ones' ledger.
class Store {
 public:
  Store(const Path& root, const Scope& scope, u64 cap) : retained_cap(cap) {
    if (scope.native) {
      if (scope.identity) {
        char driver[17];
        std::snprintf(driver, sizeof driver, "%016llx", static_cast<unsigned long long>(scope.identity->driver));
        entries = root / ("blobs-windows-v1-" + pipeline::detail::hex(scope.identity->adapter) + "-" + driver + "-" +
                          (scope.identity->pix ? "pix" : "plain"));
      }
    } else if (scope.pix) {
      entries = root / "blobs-pix";
    } else if (scope.vkd3d) {
      entries = root / ("blobs-" + *scope.vkd3d);
    } else {
      entries = root / "blobs";
    }
    if (entries && pso_pack::enabled()) {
      pack = pso_pack::PsoPack::open(*entries);
    }
  }

  std::optional<Path> entries;
  std::shared_ptr<pso_pack::PsoPack> pack;
  mutable pso_pack::SingleFlight single_flight;
  const std::shared_ptr<Pending> pending = std::make_shared<Pending>();
  // What `pending` retains for this process, with no `entries` (retain):
  // untouched while there is a writer. Always locked after `pending`.
  mutable std::mutex retained_mu;
  mutable Retained retained;
  // The most bytes `retained` holds.
  const u64 retained_cap;

  // Whether the entry named `name` is queued for the writer (or retained) or
  // on disk past its header's length (a damaged one is found when it is read).
  [[nodiscard]] bool on_disk(std::string_view entry) const {
    {
      std::lock_guard lock(pending->mu);
      if (pending->map.contains(std::string(entry))) return true;
    }
    if (!entries) return false;
    if (pack != nullptr) {
      if (const auto key = key_from_hex(entry)) {
        if (pack->contains(*key)) return true;
        if (!pack->has_legacy_dirs()) return false;
      }
    }
    std::error_code ec;
    const Path path = path_of(*entries, entry);
    if (!std::filesystem::is_regular_file(path, ec) || ec) return false;
    const auto size = std::filesystem::file_size(path, ec);
    return !ec && size > kHeader;
  }
};

void retain(std::unordered_map<std::string, std::shared_ptr<const std::vector<u8>>>& map, Retained& retained,
            std::string_view entry, std::shared_ptr<const std::vector<u8>> blob, u64 cap) {
  const std::string key(entry);
  if (map.erase(key) != 0) {
    const auto at = std::ranges::find_if(retained.order, [&](const auto& e) { return e.first == key; });
    if (at != retained.order.end()) {
      retained.bytes -= at->second;
      retained.order.erase(at);
    }
  }
  const usize len = blob->size();
  if (cap == 0 || len > cap) return;
  map.emplace(key, std::move(blob));
  retained.order.emplace_back(key, len);
  retained.bytes += len;
  while (retained.bytes > cap && !retained.order.empty()) {
    const auto [oldest, size] = std::move(retained.order.front());
    retained.order.pop_front();
    map.erase(oldest);
    retained.bytes -= size;
  }
}

u64 retained_cap(std::optional<std::string_view> value) noexcept {
  u64 mb = kRetainedMbDefault;
  if (value) {
    // Rust's `trim().parse::<u64>()`: digits alone, after an optional plus.
    std::string_view text = trim(*value);
    if (text.starts_with('+')) text.remove_prefix(1);
    u64 parsed = 0;
    bool ok = !text.empty();
    for (const char c : text) {
      if (c < '0' || c > '9' || parsed > (~u64{0} - static_cast<u64>(c - '0')) / 10) {
        ok = false;
        break;
      }
      parsed = parsed * 10 + static_cast<u64>(c - '0');
    }
    if (ok) mb = parsed;
  }
  return mb > (~u64{0} >> 20) ? ~u64{0} : mb << 20;
}

bool blobs_switch(std::optional<std::string_view> value) noexcept {
  if (!value) return true;
  const std::string_view v = trim(*value);
  if (v == "0") return false;
  return !(v.size() == 3 && (v[0] | 0x20) == 'o' && (v[1] | 0x20) == 'f' && (v[2] | 0x20) == 'f');
}

std::shared_ptr<Store> make_store(const Path& root, const Scope& scope, u64 cap) {
  return std::make_shared<Store>(root, scope, cap);
}
std::optional<Path> store_entries(const Store& store) { return store.entries; }
bool store_on_disk(const Store& store, std::string_view entry) { return store.on_disk(entry); }
u64 store_retained_bytes(const Store& store) {
  std::lock_guard lock(store.retained_mu);
  return store.retained.bytes;
}

}  // namespace detail

namespace {

std::shared_ptr<pso_pack::PsoPack> pack_of(const detail::Store& store) noexcept { return store.pack; }

Found read(const detail::Store& store, std::string_view entry) {
  State& s = state();
  {
    std::lock_guard lock(store.pending->mu);
    if (const auto it = store.pending->map.find(std::string(entry)); it != store.pending->map.end())
      return {Found::Memory, it->second};
  }
  if (!store.entries) return {Found::Absent, nullptr};
  LARP_ZONE("pipeline blob: read");
  const auto began = Clock::now();
  if (store.pack != nullptr) {
    if (const auto key = key_from_hex(entry)) {
      const pso_pack::ReadResult res = store.pack->read(*key);
      if (res.kind == pso_pack::ReadResult::Has) {
        s.counts.read.add(Clock::now() - began);
        return {Found::File, res.blob};
      }
      if (res.kind == pso_pack::ReadResult::Damaged) {
        s.counts.read.add(Clock::now() - began);
        return {Found::Damaged, nullptr};
      }
      if (!store.pack->has_legacy_dirs()) {
        s.counts.read.add(Clock::now() - began);
        return {Found::Absent, nullptr};
      }
    }
  }
  bool missing = false;
  auto bytes = pipeline::detail::read_file(path_of(*store.entries, entry), &missing);
  Found found;
  if (!bytes) {
    found.kind = missing ? Found::Absent : Found::Damaged;
  } else {
    bool whole = bytes->size() > kHeader && std::memcmp(bytes->data(), kTag.data(), 8) == 0;
    if (whole) {
      u64 length;
      std::memcpy(&length, bytes->data() + 8, 8);
      const auto rest = std::span<const u8>(*bytes).subspan(kHeader);
      whole = length == rest.size() && std::memcmp(bytes->data() + 16, blake3_256(rest).data(), 16) == 0;
    }
    if (whole) {
      found.kind = Found::File;
      found.blob = std::make_shared<const std::vector<u8>>(bytes->begin() + kHeader, bytes->end());
    } else {
      found.kind = Found::Damaged;
    }
  }
  s.counts.read.add(Clock::now() - began);
  return found;
}

// Publishes the blob for this process and, when scoped, for later runs; with
// no folder for them, retained in process within a cap (retain).
void keep(const detail::Store& store, std::string_view entry, Blob blob, bool replace) {
  State& s = state();
  std::unique_lock pending(store.pending->mu);
  if (!store.entries) {
    std::lock_guard retained(store.retained_mu);
    detail::retain(store.pending->map, store.retained, entry, std::move(blob), store.retained_cap);
    return;
  }
  store.pending->map.insert_or_assign(std::string(entry), blob);
  const u64 now = s.counts.queue.fetch_add(1, std::memory_order_relaxed) + 1;
  u64 peak = s.counts.queue_peak.load(std::memory_order_relaxed);
  while (peak < now && !s.counts.queue_peak.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {
  }
  if (!send(Job{*store.entries, store.pending, store.pack, std::string(entry), std::move(blob), replace})) {
    store.pending->map.erase(std::string(entry));
    s.counts.queue.fetch_sub(1, std::memory_order_relaxed);
  }
}

// Counts a creation towards the in-play split when this thread is in
// `in_play`: with its blob or compiled without one, and the time in the
// driver's creation call.
void note_in_play(bool from_blob, Clock::duration driver) {
  if (!t_in_play) return;
  CountsState& c = state().counts;
  (from_blob ? c.in_play_from_blob : c.in_play_compiled).add(driver);
  const u64 us = static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(driver).count());
  if (from_blob) {
    ++t_in_play->loaded;
    t_in_play->loaded_us += us;
  } else {
    ++t_in_play->compiled;
    t_in_play->compiled_us += us;
  }
}

// Whether compiled pipelines are kept on disk and loaded from there
// (LARP_PIPELINE_BLOBS=0 turns that off). Off, every pipeline is made without
// a blob and none is kept, while the lists of the title's creations are still
// read and written. Under Wine with Mesa RADV on RDNA2, pipelines made from
// their blobs drew corrupted geometry and hung the GPU where the same
// pipelines made anew did not. (Called with `dir_mu` held.)
bool blobs_on() {
  State& s = state();
  if (!s.blobs_on) {
    const auto value = pipeline::detail::env("LARP_PIPELINE_BLOBS");
    s.blobs_on = detail::blobs_switch(value ? std::optional<std::string_view>(*value) : std::nullopt);
    if (!*s.blobs_on)
      LARP_LOG(Info, "gpu", "pipeline blobs: off (LARP_PIPELINE_BLOBS=0), every pipeline is made anew");
  }
  return *s.blobs_on;
}

// The run's store: none without a cache folder, with the blobs off, or on
// native Windows before the device's identity is told.
std::shared_ptr<detail::Store> store() {
  State& s = state();
  std::lock_guard lock(s.dir_mu);
  if (s.store != nullptr) return s.store;
  if (!s.dir || !blobs_on()) return nullptr;
  detail::Scope scope;
  if (thread::under_wine()) {
    scope.native = false;
    scope.pix = pipeline_hooks().pix_capturing != nullptr && pipeline_hooks().pix_capturing();
    if (!scope.pix) scope.vkd3d = vkd3d_host();
  } else {
    if (!s.windows_identity) return nullptr;
    scope.native = true;
    scope.identity = *s.windows_identity;
  }
  if (!s.retained_cap) {
    const auto value = pipeline::detail::env("LARP_PIPELINE_BLOBS_MEMORY_MB");
    s.retained_cap = detail::retained_cap(value ? std::optional<std::string_view>(*value) : std::nullopt);
  }
  s.store = detail::make_store(*s.dir, scope, *s.retained_cap);
  if (s.store->entries)
    LARP_LOG(Debug, "gpu", "pipeline blobs: scoped entries", log_arg("folder", s.store->entries->string()));
  else
    LARP_LOG(Warn, "gpu",
             "pipeline blobs: the native adapter or driver identity is unavailable, blobs are kept in this process");
  return s.store;
}

std::string hresult_text(Hresult hr) {
  char text[16];
  std::snprintf(text, sizeof text, "0x%08X", static_cast<u32>(hr));
  return text;
}

}  // namespace

void use_pipeline_cache(Path folder) {
  State& s = state();
  std::lock_guard lock(s.dir_mu);
  if (!s.dir) s.dir = std::move(folder);
}

std::optional<Path> dir() {
  State& s = state();
  std::lock_guard lock(s.dir_mu);
  return s.dir;
}

std::string name(std::string_view kind, std::span<const u8> root, std::span<const std::span<const u8>> code,
                 std::string_view state_text) {
  Blake3 h;
  const auto part = [&](std::span<const u8> bytes) {
    const u64 len = bytes.size();
    h.update(&len, 8);
    h.update(bytes);
  };
  part({reinterpret_cast<const u8*>(kind.data()), kind.size()});
  part(root);
  for (const auto c : code) part(c);
  part({reinterpret_cast<const u8*>(state_text.data()), state_text.size()});
  return pipeline::detail::hex(std::span<const u8>(h.finish256()).first(16));
}

std::array<u8, kHeader> header(std::span<const u8> blob) {
  std::array<u8, kHeader> out{};
  std::memcpy(out.data(), kTag.data(), 8);
  const u64 len = blob.size();
  std::memcpy(out.data() + 8, &len, 8);
  std::memcpy(out.data() + 16, blake3_256(blob).data(), 16);
  return out;
}

void label(std::string text) { t_label = std::move(text); }

bool passed_over() { return t_warming.second; }

void set_windows_identity(std::optional<WindowsIdentity> identity) {
  State& s = state();
  std::lock_guard lock(s.dir_mu);
  if (!s.windows_identity) s.windows_identity = identity;
}

std::optional<std::string> take_last_name() { return std::exchange(t_last_name, std::nullopt); }

std::optional<Path> entries_dir() {
  const auto run = store();
  return run != nullptr ? run->entries : std::nullopt;
}

bool on_disk(std::string_view entry) {
  const auto run = store();
  return run != nullptr && run->on_disk(entry);
}

std::pair<InPlay, InPlay> in_play_counts() noexcept {
  const auto one = [](const Timed& timed) {
    return InPlay{timed.n.load(std::memory_order_relaxed),
                  static_cast<f64>(timed.total.load(std::memory_order_relaxed)) / 1e3,
                  static_cast<f64>(timed.longest.load(std::memory_order_relaxed)) / 1e3};
  };
  const CountsState& c = state().counts;
  return {one(c.in_play_from_blob), one(c.in_play_compiled)};
}

u64 queued_writes() noexcept { return state().counts.queue.load(std::memory_order_relaxed); }
u64 queue_peak() noexcept { return state().counts.queue_peak.load(std::memory_order_relaxed); }

Hresult pipeline(std::string_view entry, std::string_view kind_name, const Create& create, ID3D12PipelineState** out) {
  const auto run = store();
  return detail::pipeline_in(
      run.get(), entry, kind_name,
      [&](const std::vector<u8>* cached, void** pso) {
        return create(cached, reinterpret_cast<ID3D12PipelineState**>(pso));
      },
      [](void* pso, std::shared_ptr<const std::vector<u8>>* blob) -> Hresult {
        // A live pipeline; the blob is copied out before it is released.
        ID3DBlob* host_blob = nullptr;
        const Hresult got = static_cast<ID3D12PipelineState*>(pso)->GetCachedBlob(&host_blob);
        if (got < 0) return got;
        if (host_blob == nullptr) return object::kPointer;
        const usize size = host_blob->GetBufferSize();
        const u8* const bytes = size == 0 ? nullptr : static_cast<const u8*>(host_blob->GetBufferPointer());
        *blob = size == 0 ? std::make_shared<const std::vector<u8>>()
                          : std::make_shared<const std::vector<u8>>(bytes, bytes + size);
        host_blob->Release();
        return object::kOk;
      },
      reinterpret_cast<void**>(out));
}

Hresult detail::pipeline_in(const Store* run, std::string_view entry, std::string_view kind_name,
                            const CreateAny& create, const BlobOf& cached_blob, void** out) {
  State& s = state();
  CountsState& c = s.counts;
  *out = nullptr;
  t_last_name = std::string(entry);
  if (t_warming.first && kind_name != "compute" && run != nullptr && run->on_disk(entry)) {
    t_warming = {true, true};
    return kAbort;
  }
  const auto position = std::ranges::find(kKinds, kind_name);
  const usize kind = position == kKinds.end() ? kKinds.size() - 1 : static_cast<usize>(position - kKinds.begin());
  const auto began = Clock::now();
  std::string found;
  bool replace = false;
  bool follower_refused = false;
  Found on_file = run != nullptr ? read(*run, entry) : Found{};
  std::optional<Key128> sf_key;
  pso_pack::SingleFlight::Ticket sf_ticket;
  if (on_file.kind == Found::Absent && run != nullptr && pso_pack::enabled()) {
    sf_key = key_from_hex(entry);
    if (sf_key) {
      sf_ticket = run->single_flight.acquire(*sf_key);
      if (sf_ticket.leader) {
        // Close the TOCTOU window where an earlier leader finished and published
        // to pending/pack right between our initial read() and acquire().
        on_file = read(*run, entry);
      } else {
        const Blob shared_blob = pso_pack::SingleFlight::wait(sf_ticket.slot);
        if (shared_blob != nullptr && !shared_blob->empty()) {
          if (t_warming.first && kind_name != "compute") {
            t_warming = {true, true};
            return kAbort;
          }
          const auto created_sf = Clock::now();
          Hresult hr_sf;
          {
            const Call call("load", entry);
            LARP_ZONE("pipeline: load");
            hr_sf = create(shared_blob.get(), out);
          }
          if (hr_sf >= 0 && *out != nullptr) {
            const auto driver_sf = Clock::now() - created_sf;
            c.with_blob[kind].add(driver_sf);
            note_in_play(true, driver_sf);
            c.blob_bytes[kind].fetch_add(shared_blob->size(), std::memory_order_relaxed);
            g_loaded.fetch_add(1, std::memory_order_relaxed);
            if (pipeline_hooks().host_trail != nullptr) {
              char text[64];
              std::snprintf(text, sizeof text, " from its blob in %.1f ms", ms_since(began));
              trail("pipeline blobs: created " + t_label + text);
            }
            return object::kOk;
          }
          *out = nullptr;
          {
            std::lock_guard lock(s.refused_mu);
            ++s.refused[hr_sf];
          }
          found = "its blob refused: " + hresult_text(hr_sf);
          replace = true;
          follower_refused = true;
        }
      }
    }
  }
  const bool has_on_file = on_file.kind == Found::Memory || on_file.kind == Found::File;
  struct LeaderGuard {
    const Store* run = nullptr;
    Key128 key{};
    std::shared_ptr<pso_pack::SingleFlight::Slot> slot;
    Blob published;
    ~LeaderGuard() {
      if (run != nullptr && slot != nullptr) run->single_flight.finish(key, slot, std::move(published));
    }
  } sf_leader{sf_ticket.leader ? run : nullptr, sf_key.value_or(Key128{}), sf_ticket.slot,
              (sf_ticket.leader && has_on_file) ? on_file.blob : nullptr};
  if (has_on_file && t_warming.first && kind_name != "compute") {
    t_warming = {true, true};
    return kAbort;
  }
  switch (on_file.kind) {
    case Found::Memory:
    case Found::File: {
      const auto created = Clock::now();
      WaitCreations* const title = t_in_play;
      Clock::duration callback{};
      u64 overlaps = 0;
      Hresult hr;
      {
        const Call call("load", entry, title ? &overlaps : nullptr);
        LARP_ZONE("pipeline: load");
        const crash::PipelineScope scope(kind_name == "compute" ? "compute cached" :
                                         kind_name == "mesh" ? "mesh cached" : "graphics cached", t_label);
        const auto started = title ? Clock::now() : Clock::time_point{};
        hr = create(on_file.blob.get(), out);
        if (title) callback = Clock::now() - started;
      }
      if (hr >= 0 && *out != nullptr) {
        const auto driver = Clock::now() - created;
        c.with_blob[kind].add(driver);
        note_in_play(true, driver);
        if (title) {
          const auto micros = [](Clock::duration d) {
            return static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(d).count());
          };
          if (on_file.kind == Found::File) ++title->file_loads;
          title->lookup_us += micros(created - began);
          title->callback_us += micros(callback);
          title->other_scopes += overlaps;
        }
        c.blob_bytes[kind].fetch_add(on_file.blob->size(), std::memory_order_relaxed);
        g_loaded.fetch_add(1, std::memory_order_relaxed);
        if (pipeline_hooks().host_trail != nullptr) {
          char text[64];
          std::snprintf(text, sizeof text, " from its blob in %.1f ms", ms_since(began));
          trail("pipeline blobs: created " + t_label + text);
        }
        return object::kOk;
      }
      *out = nullptr;
      sf_leader.published.reset();
      bool first;
      {
        std::lock_guard lock(s.refused_mu);
        first = s.refused.empty();
        ++s.refused[hr];
      }
      if (first)
        LARP_LOG(Debug, "gpu",
                 "pipeline blobs: the host refused a cached blob (another driver, adapter or vkd3d-proton build, or a "
                 "damaged blob), a normal request can replace it. The counts line has refusals by code",
                 log_arg("error", hresult_text(hr)));
      found = "its blob refused: " + hresult_text(hr);
      replace = true;
      break;
    }
    case Found::Absent:
      if (!follower_refused) {
        c.absent.fetch_add(1, std::memory_order_relaxed);
        found = "no blob";
      }
      break;
    case Found::Damaged:
      c.damaged.fetch_add(1, std::memory_order_relaxed);
      found = "its blob damaged";
      replace = true;
      break;
  }
  // Only a successful driver load above can satisfy an ahead request.
  // Do not repair, compile a different variant or advertise a manifest hit.
  if (t_cached_only) {
    t_last_name.reset();
    t_warming.second = true;
    return kAbort;
  }
  const auto created = Clock::now();
  Hresult hr;
  {
    const Call call("make", entry);
    LARP_ZONE("pipeline: create");
    const crash::PipelineScope scope(kind_name == "compute" ? "compute fresh" :
                                     kind_name == "mesh" ? "mesh fresh" : "graphics fresh", t_label);
    hr = create(nullptr, out);
  }
  if (hr < 0 || *out == nullptr) {
    *out = nullptr;
    return hr < 0 ? hr : object::kPointer;
  }
  const auto driver = Clock::now() - created;
  c.without[kind].add(driver);
  note_in_play(false, driver);
  g_made.fetch_add(1, std::memory_order_relaxed);
  if (pipeline_hooks().host_trail != nullptr) {
    char text[64];
    std::snprintf(text, sizeof text, " in %.1f ms (", ms_since(began));
    trail("pipeline blobs: made " + t_label + text + found + ")");
  }
  if (run == nullptr) return object::kOk;
  const auto asked = Clock::now();
  Blob blob;
  Hresult got;
  {
    LARP_ZONE("pipeline blob: get from the host");
    got = cached_blob(*out, &blob);
    if (got < 0) blob.reset();
  }
  c.get_blob.add(Clock::now() - asked);
  if (blob != nullptr && !blob->empty()) {
    sf_leader.published = blob;
    keep(*run, entry, std::move(blob), replace);
  } else if (blob != nullptr) {
    c.blob_failed.fetch_add(1, std::memory_order_relaxed);
  } else if (c.blob_failed.fetch_add(1, std::memory_order_relaxed) == 0) {
    LARP_LOG(Warn, "gpu", "pipeline blobs: the host gave none for a pipeline, it is compiled again by the next run",
             log_arg("error", hresult_text(got)));
  }
  return object::kOk;
}

u64 made() noexcept { return g_made.load(std::memory_order_relaxed); }
u64 loaded() noexcept { return g_loaded.load(std::memory_order_relaxed); }
u64 shared_count() noexcept { return g_shared.load(std::memory_order_relaxed); }
void note_shared(std::string_view entry) {
  t_last_name = std::string(entry);
  g_shared.fetch_add(1, std::memory_order_relaxed);
}
u64 passed_over_count() noexcept { return g_passed_over.load(std::memory_order_relaxed); }
void count_passed_over() noexcept { g_passed_over.fetch_add(1, std::memory_order_relaxed); }

void save_created() {
  const auto saved = created::save();
  if (!saved) {
  } else if (!saved->has_value()) {
    LARP_LOG(Warn, "gpu", "pipeline creations: the list for the next start is not saved",
             log_arg("error", saved->error()));
  } else if ((*saved)->count > 0) {
    LARP_LOG(Debug, "gpu", "pipeline creations: listed for the next start", log_arg("new", (*saved)->count),
             log_arg("listed", (*saved)->listed));
  }
  if (const auto flushed = manifest::flush()) {
    if (flushed->has_value())
      LARP_LOG(Debug, "gpu", "pipeline warm manifest: saved for the next start", log_arg("entries", **flushed));
    else
      LARP_LOG(Warn, "gpu", "pipeline warm manifest: not saved", log_arg("error", flushed->error()));
  }
}

void save_soon() {
  static detail::SaveInterval interval;
  interval.request(now_ms(), state().counts.written.load(std::memory_order_relaxed),
                   [] { return created::waiting(); }, [] { return send(Job{}); });
}

void end() {
  const auto began = Clock::now();
  // LarpCity Neo (common/0005): up to LARP_NEO_BLOB_FLUSH_S with the switch on, 2 s as the release without.
  const auto limit = std::chrono::seconds(neo::blobs::end_wait(state().counts.queue.load(std::memory_order_acquire)));
  while (state().counts.queue.load(std::memory_order_acquire) > 0 && Clock::now() - began < limit) Sleep(10);
  {
    State& s = state();
    std::shared_ptr<pso_pack::PsoPack> active_pack;
    {
      std::lock_guard lock(s.dir_mu);
      if (s.store != nullptr) active_pack = s.store->pack;
    }
    if (active_pack != nullptr) (void)active_pack->flush_index();
  }
  neo::blobs::ended(state().counts.queue.load(std::memory_order_relaxed),
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - began));
  say("the end");
}

std::string removal_note() {
  const u64 now = now_us();
  std::string text = "pipelines: ";
  State& s = state();
  std::lock_guard lock(s.calls_mu);
  if (s.calls.empty()) text += "no creation running";
  for (usize i = 0; i < s.calls.size(); ++i) {
    const Running& call = s.calls[i];
    char ms[32];
    std::snprintf(ms, sizeof ms, "%.1f", static_cast<f64>(now - std::min(now, call.since)) / 1000.0);
    if (i != 0) text += ", ";
    text += call.what;
    text += " of ";
    text += call.name;
    text += " running for ";
    text += ms;
    text += " ms on thread ";
    text += std::to_string(call.thread);
  }
  return text;
}

void prepare_host() {
  if (!dir() || !thread::under_wine()) return;
  const std::string config = pipeline::detail::env("VKD3D_CONFIG").value_or(std::string());
  const auto with = detail::with_app_cache(config);
  if (!with) return;
  SetEnvironmentVariableA("VKD3D_CONFIG", with->c_str());
  LARP_LOG(Info, "gpu", "vkd3d-proton: keeps compiled pipelines in their cached blobs, not in a cache of its own",
           log_arg("config", *with));
}

namespace detail {

CachedOnly::CachedOnly() noexcept : warming_(t_warming), previous_(std::exchange(t_cached_only, true)) {
  t_warming = {false, false};  // a live shared PSO is eligible too
}

CachedOnly::~CachedOnly() {
  t_warming = warming_;
  t_cached_only = previous_;
}

void set_warming(bool warming_now, bool passed) { t_warming = {warming_now, passed}; }
std::pair<bool, bool> warming() { return t_warming; }
WaitCreations* set_in_play(WaitCreations* now) noexcept { return std::exchange(t_in_play, now); }

std::optional<Path> entries() { return entries_dir(); }

std::optional<std::string> with_app_cache(std::string_view config) {
  // The option of vkd3d-proton's VKD3D_CONFIG that has it keep compiled
  // pipelines in the application's library.
  static constexpr std::string_view kAppCache = "pipeline_library_app_cache";
  for (usize at = 0; at <= config.size();) {
    const usize end = std::min(config.find_first_of(",;", at), config.size());
    if (trim(config.substr(at, end - at)) == kAppCache) return std::nullopt;
    at = end + 1;
  }
  if (trim(config).empty()) return std::string(kAppCache);
  return std::string(config) + "," + std::string(kAppCache);
}

Counts counts() {
  State& s = state();
  Counts out;
  out.written = s.counts.written.load(std::memory_order_relaxed);
  out.queue = s.counts.queue.load(std::memory_order_relaxed);
  out.absent = s.counts.absent.load(std::memory_order_relaxed);
  out.damaged = s.counts.damaged.load(std::memory_order_relaxed);
  std::lock_guard lock(s.refused_mu);
  for (const auto& [_, n] : s.refused) out.refused += n;
  return out;
}

void reset() {
  State& s = state();
  std::lock_guard lock(s.dir_mu);
  s.dir.reset();
  s.store.reset();
  s.windows_identity.reset();
  s.blobs_on.reset();
  s.retained_cap.reset();
  s.vkd3d_host.reset();
  pso_pack::detail::reset();
}

}  // namespace detail

}  // namespace larp::gpu::pipeline::blobs

namespace larp::gpu::pipeline {

void save_lists_soon() { blobs::save_soon(); }
std::string removal_note() { return blobs::removal_note(); }
void use_pipeline_cache(Path dir) { blobs::use_pipeline_cache(std::move(dir)); }
void prepare_host() { blobs::prepare_host(); }

void save_pipeline_cache() {
  blobs::end();
  blobs::save_created();
}

}  // namespace larp::gpu::pipeline
