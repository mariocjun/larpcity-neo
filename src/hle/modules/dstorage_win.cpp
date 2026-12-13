// Port of larp-hle modules/dstorage.rs (see dstorage.h). Diagnostics-only
// statistics (stats.rs) are not ported: a release build's calls to them do
// nothing, and so do these.
#include "larp/hle/modules/dstorage.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <expected>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "larp/core/log.h"
#include "larp/core/perf_log.h"
#include "larp/core/prof.h"
#include "larp/formats/bcpack.h"
#include "larp/formats/deflate.h"
#include "larp/hle/gpu_hooks.h"
#include "larp/hle/modules/dstorage/destinations.h"
#include "larp/hle/modules/dstorage/store.h"
#include "larp/hle/modules/files.h"
#include "larp/hle/modules/xasync.h"
#include "larp/hle/perf_switch.h"

#include <winioctl.h>

namespace larp::hle::dstorage {
namespace {

using xgameruntime::kOk;
using xgameruntime::Object;
constexpr Hresult kInvalidArg = xasync::kInvalidArg;
constexpr Hresult kNotImpl = xasync::kNotImpl;
constexpr Hresult kPending = xasync::kPending;

using Out = void**;

std::string iid_text(const Guid* iid) { return iid ? xgameruntime::to_string(*iid) : std::string("null"); }

std::string text(const char* name) { return xgameruntime::text(name).value_or(std::string()); }

// HRESULT_FROM_WIN32 of a host error (E_INVALIDARG when there is none).
Hresult from_win32(DWORD e) {
  return e == 0 ? kInvalidArg : static_cast<Hresult>(0x80070000u | (e & 0xffffu));
}

// One of our objects with state: the runtime's object header (method table
// first), a reference count, then T.
template <class T>
struct Instance {
  Object base;
  std::atomic<u32> refs{1};
  T state;
};

template <class T>
void* create(const void* const* vtable, std::string_view area, T state) {
  return new Instance<T>{Object{vtable, area}, 1, std::move(state)};
}

template <class T>
u32 add_ref_instance(Instance<T>* self) {
  return self->refs.fetch_add(1, std::memory_order_relaxed) + 1;
}

template <class T>
u32 release(Instance<T>* self) {
  const u32 left = self->refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
  if (left == 0) delete self;
  return left;
}

// Files.

// Whether the drive under `file` pays for seeks (a spinning disk), where
// reads side by side could cost more seeks than they save; none if the host
// cannot tell (a network share, a RAM disk without the query).
std::optional<bool> seek_penalty(HANDLE file) {
  // `\\?\Volume{...}\the\path`: the volume is the part before the 4th `\`.
  std::wstring path(512, L'\0');
  for (;;) {
    const DWORD n = GetFinalPathNameByHandleW(file, path.data(), static_cast<DWORD>(path.size()), VOLUME_NAME_GUID);
    if (n == 0) return std::nullopt;
    if (n >= path.size()) {
      path.resize(usize{n} + 1);
      continue;
    }
    path.resize(n);
    break;
  }
  usize end = std::wstring::npos;
  for (usize i = 0, seen = 0; i < path.size(); ++i) {
    if (path[i] == L'\\' && ++seen == 4) {
      end = i;
      break;
    }
  }
  if (end == std::wstring::npos) return std::nullopt;
  path.resize(end);
  // No access is asked for, only the query.
  const HANDLE volume =
      CreateFileW(path.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
  if (volume == INVALID_HANDLE_VALUE) return std::nullopt;
  STORAGE_PROPERTY_QUERY query{};
  query.PropertyId = StorageDeviceSeekPenaltyProperty;
  query.QueryType = PropertyStandardQuery;
  DEVICE_SEEK_PENALTY_DESCRIPTOR answer{};
  DWORD size = 0;
  const BOOL ok = DeviceIoControl(volume, IOCTL_STORAGE_QUERY_PROPERTY, &query, sizeof query, &answer, sizeof answer,
                                  &size, nullptr);
  CloseHandle(volume);
  if (ok == 0 || size < sizeof answer) return std::nullopt;
  return answer.IncursSeekPenalty != FALSE;
}

// A file the title opened. Every worker read through `handle` at first
// (the old path, still what LARP_DSTORAGE_WORKER_HANDLES=0 and a drive that
// seeks get): it is a synchronous handle, and the host serves a synchronous
// file object's reads one at a time, so workers on one archive waited for
// each other's reads. Upstream's measurement of the change (larp #3951, an
// NVMe drive, four cold-cache runs a build): reading a request's source
// 0.54 -> 0.12 ms, Submit-to-completion p99 329 -> 89 ms. This build's own:
// larp_hle_bench `storage`, numbers in design/HYBRID.md.
struct File {
  HANDLE handle = INVALID_HANDLE_VALUE;
  // What the decoded-result store knows it by (none: its size and time
  // could not be read; nothing of it is stored).
  std::optional<store::FileId> id;
  // Handles the workers read through, each `handle` opened again (a file
  // object of its own; a duplicated handle would share the one and its
  // reads would still wait) and given back after its read. Never more than
  // the workers reading the file at one time; closed with the file.
  std::mutex readers_mu;
  std::vector<HANDLE> readers;
  // No more handles are opened: the switch is off, the drive seeks (or the
  // host cannot tell), or the host refused to open the file again. A read
  // that finds `readers` empty goes through `handle`, one at a time as before.
  std::atomic<bool> no_readers{true};

  File() = default;
  // `seeks`: seek_penalty() of the drive under `h`.
  File(HANDLE h, std::optional<store::FileId> i, std::optional<bool> seeks = std::nullopt)
      : handle(h), id(std::move(i)), no_readers(!(perfsw::dstorage_worker_handles.on() && seeks == false)) {}
  // Moved only into its object, before anything reads it.
  File(File&& o) noexcept
      : handle(std::exchange(o.handle, INVALID_HANDLE_VALUE)),
        id(std::move(o.id)),
        readers(std::move(o.readers)),
        no_readers(o.no_readers.load(std::memory_order_relaxed)) {}
  ~File() {
    for (const HANDLE h : readers) CloseHandle(h);
    if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
  }

  // A handle of its own for one read: one given back, else `handle` opened
  // again; INVALID_HANDLE_VALUE where reads go through `handle`.
  [[nodiscard]] HANDLE reader() {
    {
      const std::lock_guard lock(readers_mu);
      if (!readers.empty()) {
        const HANDLE h = readers.back();
        readers.pop_back();
        return h;
      }
    }
    if (no_readers.load(std::memory_order_relaxed)) return INVALID_HANDLE_VALUE;
    const HANDLE h = ReOpenFile(handle, GENERIC_READ, FILE_SHARE_READ, 0);
    if (h == nullptr || h == INVALID_HANDLE_VALUE) {
      const DWORD e = GetLastError();
      if (!no_readers.exchange(true, std::memory_order_relaxed))
        LARP_LOG(Debug, "dstorage", "dstorage: opening a file again failed; its reads go one at a time",
                 log_arg("os", static_cast<u32>(e)));
      return INVALID_HANDLE_VALUE;
    }
    return h;
  }

  void give_back(HANDLE h) {
    const std::lock_guard lock(readers_mu);
    readers.push_back(h);
  }
};

// Status arrays.

struct StatusArray {
  std::unique_ptr<std::atomic<Hresult>[]> entries;
  u32 capacity = 0;
};
using Array = Instance<StatusArray>;

// The result of the requests before entry `index`: pending, the first
// failure, or success.
Hresult status_result(Array* self, u32 index) {
  if (index >= self->state.capacity) return kInvalidArg;
  return self->state.entries[index].load(std::memory_order_acquire);
}

// The title polls this (entry 0, a Sleep(1) loop) and never reads the result itself.
bool is_complete(Array* self, u32 index) { return status_result(self, index) != kPending; }

// A status entry to write, holding a reference on its array.
struct Status {
  Array* array = nullptr;
  u32 index = 0;
  Status(Array* a, u32 i) : array(a), index(i) {}
  Status(Status&& o) noexcept : array(std::exchange(o.array, nullptr)), index(o.index) {}
  Status& operator=(Status&& o) noexcept {
    std::swap(array, o.array);
    index = o.index;
    return *this;
  }
  ~Status() {
    if (array) release(array);
  }
  [[nodiscard]] std::atomic<Hresult>& entry() const { return array->state.entries[index]; }
};

// A reference on the file object a queued read reads from, held from the
// title's enqueue until the read has run or is dropped unrun (upstream
// #5461): the title may let go of its own reference as soon as it has
// enqueued, and a worker would then read through a freed object. Only a
// plain file source is counted (no option but zlib and BCPack, and a source),
// as the Rust's `Request::file_source`.
class FileHold {
 public:
  FileHold() = default;
  explicit FileHold(const Request& r) noexcept {
    if ((r.options & ~(kZlib | kBcpack)) == 0 && r.source != nullptr) {
      file_ = static_cast<Instance<File>*>(const_cast<void*>(r.source));
      add_ref_instance(file_);
    }
  }
  FileHold(FileHold&& o) noexcept : file_(std::exchange(o.file_, nullptr)) {}
  FileHold& operator=(FileHold&& o) noexcept {
    std::swap(file_, o.file_);
    return *this;
  }
  FileHold(const FileHold&) = delete;
  FileHold& operator=(const FileHold&) = delete;
  ~FileHold() {
    if (file_) release(file_);
  }

 private:
  Instance<File>* file_ = nullptr;
};

// A read, with where its address destination lies (asked at enqueue; none
// for page destinations): from then on the request names that memory, and
// one in a mip handle's transient buffer holds the buffer's memory until the
// request has run or is dropped unrun (a queue closed).
struct Read {
  Request request;
  std::optional<MipDestination> into;
  // perf::stamp() at the title's submit (0 without LARP_PERF_LOG).
  u64 submitted = 0;
  FileHold file;
  Read(const Request& r, std::optional<MipDestination> d) : request(r), into(d), file(r) {}
  Read(Read&& o) noexcept
      : request(o.request), into(std::exchange(o.into, std::nullopt)), submitted(o.submitted), file(std::move(o.file)) {}
  Read& operator=(Read&& o) noexcept {
    request = o.request;
    std::swap(into, o.into);
    submitted = o.submitted;
    file = std::move(o.file);
    return *this;
  }
  ~Read() {
    if (into) mips_dropped(*into);
  }
};

using Command = std::variant<Read, Status>;

// Priority weights per class (low, normal, high and real-time), as the
// console's: about 10x per level, counted against request sizes.
constexpr u64 kCost[detail::kPriorityClasses] = {1000, 100, 10, 1};
// The console's default staging buffer.
constexpr u64 kStaging = u64{32} << 20;

// A whole number in an environment variable (the first of `names` that is
// set), surrounding whitespace ignored; none if unset or not a number.
std::optional<u64> env_number(std::initializer_list<const char*> names) {
  for (const char* name : names) {
    const char* raw = std::getenv(name);
    if (raw == nullptr) continue;
    std::string_view v(raw);
    const auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
    while (!v.empty() && space(v.front())) v.remove_prefix(1);
    while (!v.empty() && space(v.back())) v.remove_suffix(1);
    if (!v.empty() && v.front() == '+') v.remove_prefix(1);
    if (v.empty()) return std::nullopt;
    u64 x = 0;
    for (const char c : v) {
      if (c < '0' || c > '9' || x > (~u64{0} - static_cast<u64>(c - '0')) / 10) return std::nullopt;
      x = x * 10 + static_cast<u64>(c - '0');
    }
    return x;
  }
  return std::nullopt;
}

// `LARP_DSTORAGE_STAGING_MB` (16 to 512): the staging buffer's size whatever
// the title asks for.
std::optional<u64> staging_override() {
  static const std::optional<u64> bytes = [] {
    const auto mb = env_number({"LARP_DSTORAGE_STAGING_MB", "DARNER_DSTORAGE_STAGING_MB"});
    return mb ? std::optional<u64>(std::clamp<u64>(*mb, 16, 512) << 20) : std::nullopt;
  }();
  return bytes;
}

// The winner by virtual time whose front request does not fit the staging
// left, and how many smaller requests have gone before it since.
struct BlockedWinner {
  u64 lane = 0;
  u64 seq = 0;
  usize bypasses = 0;
};

// A queue's requests in the scheduler.
struct Lane {
  usize klass = 1;
  usize capacity = 0;
  // Bytes started, for round robin among the lanes of a class.
  u64 clock = 0;
  // Enqueued, not yet submitted.
  std::vector<Command> unsubmitted;
  // Submitted, by sequence number: reads not started, status entries not
  // written, reads running (with their destination range when by address),
  // and failures not yet reported.
  std::deque<std::pair<u64, Read>> reads;
  std::deque<std::pair<u64, Status>> statuses;
  std::map<u64, std::optional<std::pair<uptr, usize>>> running;
  std::map<u64, Hresult> failures;
  bool closed = false;

  Lane(i8 priority, u16 cap) : klass(detail::class_of(priority)), capacity(cap) {}

  // Requests and status entries held, submitted or not.
  [[nodiscard]] usize entries() const {
    return unsubmitted.size() + reads.size() + statuses.size() + running.size();
  }

  // Writes the status entries whose earlier reads have all finished.
  void flush() {
    while (!statuses.empty()) {
      const u64 seq = statuses.front().first;
      if (!reads.empty() && reads.front().first < seq) return;
      if (!running.empty() && running.begin()->first < seq) return;
      Status status = std::move(statuses.front().second);
      statuses.pop_front();
      // The first failure before this entry; later ones stay.
      std::optional<Hresult> first;
      if (!failures.empty() && failures.begin()->first < seq) first = failures.begin()->second;
      failures.erase(failures.begin(), failures.lower_bound(seq));
      status.entry().store(first.value_or(kOk), std::memory_order_release);
    }
  }
};

// A read a worker runs.
struct Job {
  u64 lane = 0;
  u64 seq = 0;
  Request request{};
  // Its destination, taken when it has run.
  std::optional<MipDestination> into;
  u64 staging = 0;
  // perf::stamp() at the title's submit and at this start (0 without LARP_PERF_LOG).
  u64 submitted = 0;
  u64 started = 0;
  // The read's reference on its file, let go when the job is.
  FileHold file;
};

struct Lanes {
  std::unordered_map<u64, Lane> lanes;
  // The address destinations of every read held, unsubmitted to running.
  Destinations destinations;
  u64 next_id = 0;
  // Submission order over all queues.
  u64 next_seq = 0;
  // Bytes of staging held by running requests, and the limit.
  u64 staged = 0;
  u64 staging = kStaging;
  // A start waited for staging space since the last finish.
  bool starved = false;
  // The blocked winner and its bypass count, for fairness at the head of the line.
  std::optional<BlockedWinner> blocked;
  // Weighted round robin: each class's virtual time (bytes x cost), and the
  // time of the last start; within a class, the lane clock of the last start.
  u64 clock[detail::kPriorityClasses] = {};
  u64 now = 0;
  u64 lane_now[detail::kPriorityClasses] = {};

  // Starts the next read of the class with the least virtual time, from its
  // lane that has started the fewest bytes, if the staging buffer has room
  // for it (or nothing else holds any). If the winning lane's front request
  // exceeds the staging left, up to kMaxHolBypass smaller front requests of
  // other lanes go first; then nothing starts until the staging in flight
  // has drained enough for the blocked winner (or all of it, for a request
  // larger than the buffer).
  std::optional<Job> start() {
    if (blocked) {
      const auto it = lanes.find(blocked->lane);
      const bool still_front =
          it != lanes.end() && !it->second.reads.empty() && it->second.reads.front().first == blocked->seq;
      if (!still_front) blocked.reset();
    }
    using Key = std::tuple<u64, usize, u64, u64>;
    const auto key = [&](const Lane& l, u64 seq) { return Key{clock[l.klass], l.klass, l.clock, seq}; };
    const auto fits = [&](u64 bytes) { return staged == 0 || (staged + bytes >= staged && staged + bytes <= staging); };

    std::optional<Key> best;
    u64 winner_id = 0, winner_seq = 0, winner_staging = 0;
    for (const auto& [id, l] : lanes) {
      if (l.reads.empty()) continue;
      const auto& [seq, read] = l.reads.front();
      const Key k = key(l, seq);
      if (!best || k < *best) {
        best = k;
        winner_id = id;
        winner_seq = seq;
        winner_staging = detail::staging_bytes(read.request);
      }
    }
    if (!best) return std::nullopt;

    u64 id;
    if (fits(winner_staging)) {
      if (blocked && blocked->seq == winner_seq) blocked.reset();
      id = winner_id;
    } else {
      // The bypasses counted stay if another blocked leader takes over while
      // staging is held, so alternating leaders cannot starve.
      const usize bypasses = blocked ? blocked->bypasses : 0;
      if (!blocked || blocked->seq != winner_seq) blocked = BlockedWinner{winner_id, winner_seq, bypasses};
      if (bypasses >= detail::kMaxHolBypass) {
        starved = true;
        return std::nullopt;
      }
      std::optional<Key> bypass;
      u64 bypass_id = 0;
      for (const auto& [lane_id, l] : lanes) {
        if (l.reads.empty()) continue;
        const auto& [seq, read] = l.reads.front();
        if (!fits(detail::staging_bytes(read.request))) continue;
        const Key k = key(l, seq);
        if (!bypass || k < *bypass) {
          bypass = k;
          bypass_id = lane_id;
        }
      }
      if (!bypass) {
        starved = true;
        return std::nullopt;
      }
      ++blocked->bypasses;
      id = bypass_id;
    }
    Lane& lane = lanes.at(id);
    const usize klass = lane.klass;
    auto [seq, read] = std::move(lane.reads.front());
    lane.reads.pop_front();
    const u64 staging_need = detail::staging_bytes(read.request);
    lane.running.emplace(seq, detail::destination_range(read.request));
    staged += staging_need;
    const u64 size = std::max<u64>(std::max(read.request.destination_size, read.request.source_size), 1);
    now = clock[klass];
    clock[klass] += size * kCost[klass];
    lane_now[klass] = lane.clock;
    lane.clock += size;
    Job job{id,          seq,           read.request, std::exchange(read.into, std::nullopt), staging_need, read.submitted,
            perf::stamp(), std::move(read.file)};
    return job;
  }

  // Gives the job's staging back before it has finished.
  void release_staging(Job& job) { staged -= std::exchange(job.staging, 0); }

  void finish(const Job& job, std::optional<Hresult> failed) {
    staged -= job.staging;
    if (const auto it = lanes.find(job.lane); it != lanes.end()) {
      if (const auto running = it->second.running.find(job.seq); running != it->second.running.end()) {
        destinations.remove(running->second);
        it->second.running.erase(running);
      }
      if (failed) it->second.failures.emplace(job.seq, *failed);
      it->second.flush();
    }
  }

  // Moves a queue's enqueued commands to the workers (on the title's Submit,
  // or because the queue fills).
  void submit(u64 id) {
    const auto it = lanes.find(id);
    if (it == lanes.end()) return;
    const usize klass = it->second.klass;
    // A class that had nothing waiting starts from now, not from the credit
    // it left behind.
    const bool waiting =
        std::ranges::any_of(lanes, [&](const auto& kv) { return kv.second.klass == klass && !kv.second.reads.empty(); });
    if (!waiting) clock[klass] = std::max(clock[klass], now);
    Lane& lane = it->second;
    if (lane.reads.empty()) lane.clock = std::max(lane.clock, lane_now[klass]);
    // Emptied in place: the list keeps its room for the next batch.
    const u64 submitted = perf::stamp();
    for (Command& c : lane.unsubmitted) {
      const u64 seq = next_seq++;
      if (auto* r = std::get_if<Read>(&c)) {
        r->submitted = submitted;
        lane.reads.emplace_back(seq, std::move(*r));
      } else
        lane.statuses.emplace_back(seq, std::move(std::get<Status>(c)));
    }
    lane.unsubmitted.clear();
    lane.flush();
  }
};

// Every queue's requests, run by a pool of workers.
struct Scheduler {
  std::mutex mu;
  Lanes lanes;
  // Requests to start, or staging space freed.
  std::condition_variable work;
  // A request finished (for full queues and close).
  std::condition_variable finished;
};

void work(Scheduler* s);

// The scheduler, with its workers started on first use; null if not even one
// worker could start.
// `work` never returns, which an optimized build sees: the thread routine's
// `return 0` (its type needs one) is then unreachable (C4702 under /WX).
#pragma warning(push)
#pragma warning(disable : 4702)
Scheduler* scheduler() {
  static Scheduler* const s = [] {
    auto* sch = new Scheduler;  // lives until exit: workers wait on it
    sch->lanes.staging = staging_override().value_or(kStaging);
    const usize parallelism = std::max<usize>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS), 1);
    // Without `LARP_DSTORAGE_WORKERS` the workers share the machine's memory
    // with the host's pipeline compiles: bounded by the installed memory
    // (detail::memory_cap). A number given is taken as it is (1 to 64).
    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof mem;
    const std::optional<u64> ram_gib =
        GlobalMemoryStatusEx(&mem) != 0 ? std::optional<u64>(mem.ullTotalPhys >> 30) : std::nullopt;
    const auto asked = env_number({"LARP_DSTORAGE_WORKERS", "DARNER_DSTORAGE_WORKERS"});
    const usize workers = asked ? static_cast<usize>(std::clamp<u64>(*asked, 1, 64))
                                : detail::workers_for(ram_gib, parallelism);
    usize started = 0;
    for (usize i = 0; i < workers; ++i) {
      const HANDLE t = CreateThread(
          nullptr, 0,
          [](void* p) -> DWORD {
            work(static_cast<Scheduler*>(p));
            return 0;
          },
          sch, 0, nullptr);
      if (t == nullptr) continue;
      const std::wstring name = L"dstorage " + std::to_wstring(i);
      SetThreadDescription(t, name.c_str());
      CloseHandle(t);
      ++started;
    }
    LARP_LOG(Debug, "dstorage", "dstorage: workers", log_arg("workers", started));
    return started > 0 ? sch : nullptr;
  }();
  return s;
}
#pragma warning(pop)

// Ends a queue: what was not started is dropped, and this waits for the reads
// already running (they write title memory).
void close_lane(u64 id) {
  Scheduler* s = scheduler();
  if (s == nullptr) return;
  // Reads dropped unrun: their transient mip buffers are told failed once
  // the scheduler's lock is released.
  std::vector<MipDestination> dropped;
  {
    std::unique_lock lock(s->mu);
    auto it = s->lanes.lanes.find(id);
    if (it == s->lanes.lanes.end()) return;
    Lane& lane = it->second;
    lane.closed = true;
    const auto drop = [&](Read& r) {
      s->lanes.destinations.remove(detail::destination_range(r.request));
      if (r.into) dropped.push_back(*std::exchange(r.into, std::nullopt));
    };
    for (Command& c : lane.unsubmitted)
      if (auto* r = std::get_if<Read>(&c)) drop(*r);
    lane.unsubmitted.clear();
    for (auto& [seq, r] : lane.reads) drop(r);
    lane.reads.clear();
    lane.statuses.clear();  // releases their arrays
    s->finished.wait(lock, [&] {
      const auto f = s->lanes.lanes.find(id);
      return f == s->lanes.lanes.end() || f->second.running.empty();
    });
    s->lanes.lanes.erase(id);
    s->finished.notify_all();
  }
  for (const MipDestination& into : dropped) mips_landed(into, false);
}

// Queues.

// A queue object: its lane in the scheduler.
struct Queue {
  u64 id = 0;
  bool owns = true;
  explicit Queue(u64 i) : id(i) {}
  Queue(Queue&& o) noexcept : id(o.id), owns(std::exchange(o.owns, false)) {}
  ~Queue() {
    if (owns) close_lane(id);
  }
};
using QueueRef = Instance<Queue>;

// Says why a request failed; its result.
Hresult fail(const Request& r, Hresult hr, std::string_view why) {
  LARP_LOG(Warn, "dstorage", "dstorage: request failed", log_arg("why", why), log_arg("options", r.options),
           log_arg("offset", r.offset), log_arg("source_size", r.source_size),
           log_arg("destination_size", r.destination_size), log_arg("hr", static_cast<u32>(hr)));
  LARP_LOG(Warn, "dstorage", "dstorage: failed request details", log_arg("hr", static_cast<u32>(hr)),
           log_arg("offset", r.offset), log_arg("tag", r.tag), log_arg("name", text(r.name)),
           log_arg("intermediate_size", r.intermediate_size));
  return hr;
}

template <class T = void>
using Res = std::expected<T, Hresult>;

File& file_of(const Request& r) { return static_cast<Instance<File>*>(const_cast<void*>(r.source))->state; }

// Fills `out` (the source size) from the request's file or memory.
Res<> read_from(const Request& r, std::span<u8> out) {
  if ((r.options & kMemorySource) != 0) {
    std::memcpy(out.data(), r.source, out.size());
    return {};
  }
  File& file = file_of(r);
  // A handle of this read's own where the file gives one, else the file's.
  const HANDLE own = file.reader();
  const HANDLE h = own != INVALID_HANDLE_VALUE ? own : file.handle;
  Res<> result{};
  usize done = 0;
  while (done < out.size()) {
    const u64 at = r.offset + done;
    OVERLAPPED o{};
    o.Offset = static_cast<DWORD>(at);
    o.OffsetHigh = static_cast<DWORD>(at >> 32);
    DWORD n = 0;
    const DWORD want = static_cast<DWORD>(std::min<usize>(out.size() - done, 1u << 30));
    if (!ReadFile(h, out.data() + done, want, &n, &o)) {
      const DWORD e = GetLastError();
      result = std::unexpected(e == ERROR_HANDLE_EOF ? kEndOfFile : from_win32(e));
      break;
    }
    if (n == 0) {
      result = std::unexpected(kEndOfFile);
      break;
    }
    done += n;
  }
  if (own != INVALID_HANDLE_VALUE) file.give_back(own);
  return result;
}

Res<> read_into(const Request& r, std::span<u8> out) {
  LARP_ZONE("dstorage: read");
  return read_from(r, out);
}

// Per-worker reusable uninitialized scratch buffers so hot decompression and
// file-read requests avoid per-request heap alloc + zero-fill overhead.
struct ScratchBuf {
  std::unique_ptr<u8[]> data;
  usize cap = 0;

  std::span<u8> acquire(usize n) {
    if (n == 0) return {};
    if (n > cap) {
      data = std::make_unique_for_overwrite<u8[]>(n);
      cap = n;
    }
    return {data.get(), n};
  }

  void release_if_large() {
    // Two buffers per worker, at most 48 MiB retained with 24 workers.
    constexpr usize kKeepCap = usize{1} << 20;
    if (cap > kKeepCap) {
      data.reset();
      cap = 0;
    }
  }
};

struct WorkerScratch {
  ScratchBuf source;
  ScratchBuf packed;

  void trim() {
    source.release_if_large();
    packed.release_if_large();
  }
};

// A compressed request's source: borrowed from memory, or read into `scratch.source`.
Res<std::span<const u8>> read_source(const Request& r, WorkerScratch& scratch) {
  LARP_ZONE("dstorage: read the source");
  const usize size = r.source_size;
  if ((r.options & kMemorySource) != 0) {
    return std::span<const u8>(static_cast<const u8*>(r.source), size);
  }
  const std::span<u8> bytes = scratch.source.acquire(size);
  if (auto ok = read_into(r, bytes); !ok) return std::unexpected(ok.error());
  return std::span<const u8>(bytes);
}

// Inflates a zlib stream into `out`, returning the bytes written. A stream
// that ends short of `out` passes: the title's chunks fill it exactly, and
// nothing says that is required.
Res<usize> inflate(std::span<const u8> source, std::span<u8> out) {
  LARP_ZONE("dstorage: inflate");
  if (const auto n = deflate::zlib_inflate(source, out)) return *n;
  LARP_LOG(Debug, "dstorage", "dstorage: zlib stream");
  return std::unexpected(kInvalidData);
}

// The BCPack format's constant tables, parsed once. If they do not parse every
// BCPack request fails: one warning, then debug.
Res<const bcpack::Tables*> bcpack_tables() {
  static std::atomic<bool> warned{false};
  const auto t = bcpack::builtin();
  if (t) return *t;
  if (!warned.exchange(true, std::memory_order_relaxed))
    LARP_LOG(Warn, "dstorage", "dstorage: BCPack requests fail: the built-in BCPack tables",
             log_arg("why", errc_text(t.error().code)));
  else
    LARP_LOG(Trace, "dstorage", "dstorage: BCPack request failed: no tables");
  return std::unexpected(kNotImpl);
}

// A compressed request's source as the last stage takes it: read, and with
// zlib before BCPack (the console's order) inflated into `scratch.packed`.
Res<std::span<const u8>> unpacked_source(const Request& r, u8 bc, WorkerScratch& scratch) {
  const auto read = read_source(r, scratch);
  if (!read) return std::unexpected(fail(r, read.error(), "reading the source"));
  const std::span<const u8> view = *read;
  if (bc != 0 && (r.options & kZlib) != 0) {
    const std::span<u8> packed = scratch.packed.acquire(r.intermediate_size);
    const auto n = inflate(view, packed);
    if (!n) return std::unexpected(fail(r, n.error(), "zlib"));
    return std::span<const u8>(packed.data(), *n);
  }
  return view;
}

// The last stage into `out` (the destination's size): BCPack with `tables`,
// else zlib. Returns the bytes it produced.
Res<usize> unpack(const Request& r, u8 bc, const bcpack::Tables* tables, std::span<const u8> source,
                  std::span<u8> out) {
  if (tables != nullptr) {
    if (auto ok = bcpack::decode(bc, source, out, *tables); !ok)
      return std::unexpected(fail(r, kInvalidData, errc_text(ok.error().code)));
    return out.size();
  }
  const auto n = inflate(source, out);
  if (!n) return std::unexpected(fail(r, n.error(), "zlib"));
  return *n;
}

// Runs `fill` on the destination's first `len` bytes; `fill` returns how many
// it produced. GPU-visible destinations are host memory like the rest, so the
// address is written in place. One inside a mip handle's transient buffer is
// the layer's own memory: written there, nothing announced. One that is a
// handle, or runs past such a buffer, is no memory to write: the request fails.
template <class F>
Res<> into_destination(const Request& r, const std::optional<MipDestination>& into, usize len, F&& fill) {
  LARP_ZONE("dstorage: into the destination");
  if (!into || into->kind == MipDestination::Kind::Refused) return std::unexpected(kInvalidArg);
  const std::span<u8> out(static_cast<u8*>(r.destination), len);
  if (into->kind == MipDestination::Kind::Buffer) {
    auto n = fill(out);
    if (!n) return std::unexpected(n.error());
    return {};
  }
  // Opens the guarded blocks: `fill` writes from user mode (a file read is
  // read beside first), so a block guarded again meanwhile faults into the
  // guard instead of failing the write.
  kernel_write_begins(reinterpret_cast<uptr>(r.destination), len);
  auto done = fill(out);
  // Told once the bytes are in (after a failure too: part may be written).
  kernel_wrote(reinterpret_cast<uptr>(r.destination), len);
  if (!done) return std::unexpected(done.error());
  return {};
}

const store::FileId* file_id(const Request& r) {
  if ((r.options & kMemorySource) != 0) return nullptr;
  const auto& id = file_of(r).id;
  return id ? &*id : nullptr;
}

// Reads, inflates and/or unpacks, and writes one request.
Res<> execute(const Request& r, const std::optional<MipDestination>& into, WorkerScratch& scratch) {
  LARP_ZONE("dstorage: request");
  const u64 options = r.options;
  if ((options & kPageDestination) != 0) {
    static std::once_flag said;
    std::call_once(said, [&] {
      LARP_LOG(Error, "dstorage",
               "dstorage: requests that name their destination by physical pages are not supported: they fail with "
               "their destinations unwritten",
               log_arg("options", options), log_arg("destination_size", r.destination_size),
               log_arg("name", text(r.name)));
    });
    return std::unexpected(kNotImpl);
  }
  if ((options & ~(kZlib | kBcpack | kMemorySource)) != 0)
    return std::unexpected(fail(r, kNotImpl, "unsupported options"));
  if (r.source == nullptr || r.destination == nullptr)
    return std::unexpected(fail(r, kInvalidArg, "no source or destination"));
  const u8 bc = static_cast<u8>((options & kBcpack) >> 1);
  const usize size = r.destination_size;
  if ((options & (kZlib | kBcpack)) == 0) {
    if (r.source_size > r.destination_size)
      return std::unexpected(fail(r, kInvalidArg, "source larger than destination"));
    const usize n = r.source_size;
    if (!into || into->kind == MipDestination::Kind::Refused) return std::unexpected(fail(r, kInvalidArg, "copying"));
    // When targeting a transient mip buffer (layer-owned memory without write
    // guards), read directly into the buffer and skip the extra staging copy.
    // A failed read returns an error before the mip destination is committed,
    // so any partial bytes written into the transient buffer are never uploaded.
    if ((options & kMemorySource) == 0 && into->kind == MipDestination::Kind::Buffer) {
      auto done = into_destination(r, into, n, [&](std::span<u8> out) -> Res<usize> {
        if (auto ok = read_into(r, out); !ok) return std::unexpected(ok.error());
        return n;
      });
      if (!done) return std::unexpected(fail(r, done.error(), "copying"));
      return {};
    }
    // A file read into a title address is the kernel's write, which does not
    // fault into the GPU side's guard (a block guarded again meanwhile made
    // the read fail with ERROR_INVALID_USER_BUFFER): read beside into
    // `scratch.source` and copied in, so the copy faults into the guard like
    // the title's own writes.
    // The file is read before the title's pages are opened: opened first,
    // they stayed exposed throughout the disk wait, and a write was reported
    // even when no bytes could be read.
    std::span<const u8> staged;
    if ((options & kMemorySource) == 0) {
      const std::span<u8> buf = scratch.source.acquire(n);
      if (auto ok = read_into(r, buf); !ok) return std::unexpected(fail(r, ok.error(), "reading the plain source"));
      staged = buf;
    }
    auto done = into_destination(r, into, n, [&](std::span<u8> out) -> Res<usize> {
      if ((options & kMemorySource) == 0) {
        std::memcpy(out.data(), staged.data(), n);
      } else if (auto ok = read_into(r, out); !ok) {
        return std::unexpected(ok.error());
      }
      return n;
    });
    if (!done) return std::unexpected(fail(r, done.error(), "copying"));
    return {};
  }
  const bcpack::Tables* tables = nullptr;
  if (bc != 0) {
    auto t = bcpack_tables();
    if (!t) return std::unexpected(t.error());
    tables = *t;
  }
  // The store: a BCPack request from a file it holds is written from there,
  // through the same destination path as a decode.
  const auto wanted = store::Wanted::of(r, file_id(r));
  const auto stored = wanted ? wanted->get() : std::nullopt;
  if (wanted && stored) {
    const auto bytes = stored->bytes();
    if (store::check()) {
      std::vector<u8> decoded(size);
      WorkerScratch check_scratch;
      std::optional<usize> n;
      if (auto src = unpacked_source(r, bc, check_scratch))
        if (auto k = unpack(r, bc, tables, *src, decoded)) n = *k;
      wanted->checked(r, bytes,
                      n ? std::optional<std::span<const u8>>(std::span<const u8>(decoded).first(*n)) : std::nullopt);
    }
    const usize n = std::min(bytes.size(), size);
    return into_destination(r, into, size, [&](std::span<u8> out) -> Res<usize> {
      std::memcpy(out.data(), bytes.data(), n);
      return n;
    });
  }
  const auto source = unpacked_source(r, bc, scratch);
  if (!source) return std::unexpected(source.error());
  std::optional<store::Kept> kept;
  auto done = into_destination(r, into, size, [&](std::span<u8> out) -> Res<usize> {
    auto n = unpack(r, bc, tables, *source, out);
    if (!n) return n;
    if (wanted)
      if (auto k = wanted->keep(out.first(*n))) kept.emplace(std::move(*k));
    return n;
  });
  if (!done) return done;
  if (wanted && kept) wanted->put(std::move(*kept));
  LARP_LOG(Trace, "dstorage", "dstorage: request done", log_arg("options", options), log_arg("offset", r.offset),
           log_arg("size", size));
  return {};
}

// A worker: runs the next read of the most deserving queue.
void work(Scheduler* s) {
  // Decompression stays below the title's threads.
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
  WorkerScratch scratch;
  std::unique_lock lock(s->mu);
  for (;;) {
    std::optional<Job> job = s->lanes.start();
    if (!job) {
      s->work.wait(lock);
      continue;
    }
    lock.unlock();
    const auto result = execute(job->request, job->into, scratch);
    scratch.trim();
    perf::dstorage_done(job->submitted, job->started, job->request.destination_size);
    // The source's staging is given back before the mip buffer lands, so
    // another queued read can enter staging without waiting for the GPU
    // side's upload.
    if (job->into && job->into->kind == MipDestination::Kind::Buffer && job->staging > 0) {
      lock.lock();
      s->lanes.release_staging(*job);
      if (std::exchange(s->lanes.starved, false)) s->work.notify_all();
      lock.unlock();
    }
    // A read into a mip handle's transient buffer: its bytes are in (or
    // failed), and the buffer it completes is detiled and its copy queued
    // here, before the status entry after it is written. Its hold goes with it.
    if (job->into) mips_landed(*std::exchange(job->into, std::nullopt), result.has_value());
    lock.lock();
    s->lanes.finish(*job, result ? std::nullopt : std::optional<Hresult>(result.error()));
    if (std::exchange(s->lanes.starved, false)) s->work.notify_all();
    s->finished.notify_all();
  }
}

// Adds a command to the queue; blocks while the queue is full. A queue's
// requests start at the title's Submit and not before (the title fills a
// batch, then at its own Submit makes their destinations: see the Rust's
// notes). A queue submits on its own only when it is full and the title
// could otherwise wait for room forever.
void queue(QueueRef* self, Command command) {
  const u64 id = self->state.id;
  // A read that will not run: its transient mip buffer is told failed, so
  // the buffer and its open mip change are released. Never under the
  // scheduler's lock.
  const auto drop_unrun = [&] {
    if (auto* r = std::get_if<Read>(&command); r && r->into) mips_landed(*std::exchange(r->into, std::nullopt), false);
  };
  Scheduler* s = scheduler();
  if (s == nullptr) return drop_unrun();
  std::unique_lock lock(s->mu);
  for (;;) {
    const auto it = s->lanes.lanes.find(id);
    if (it == s->lanes.lanes.end() || it->second.closed) {
      // Closed: dropped (a status releases its array; a mip read lands failed).
      lock.unlock();
      return drop_unrun();
    }
    Lane& lane = it->second;
    // One slot stays free, as the console's count of empty slots says.
    if (lane.entries() + 1 < std::max<usize>(lane.capacity, 2)) break;
    // Full with commands the title has not submitted: nothing would ever
    // make room. They go now.
    if (!lane.unsubmitted.empty()) {
      s->lanes.submit(id);
      s->work.notify_all();
      continue;
    }
    s->finished.wait(lock);
  }
  if (const auto* r = std::get_if<Read>(&command)) s->lanes.destinations.add(detail::destination_range(r->request));
  s->lanes.lanes.at(id).unsubmitted.push_back(std::move(command));
}

void enqueue_request(QueueRef* self, const Request* request) {
  if (request == nullptr) return;
  uptr at;
  usize len;
  std::optional<MipDestination> into;
  if (detail::address_destination(*request, at, len)) into = mips_destination(at, len);
  queue(self, Command(std::in_place_type<Read>, *request, into));
}

void enqueue_status(QueueRef* self, Array* array, u32 index) {
  if (array == nullptr) return;
  if (index >= array->state.capacity) {
    LARP_LOG(Warn, "dstorage", "dstorage: status entry out of range", log_arg("index", index));
    return;
  }
  array->state.entries[index].store(kPending, std::memory_order_release);
  add_ref_instance(array);
  queue(self, Command(std::in_place_type<Status>, array, index));
}

void submit(QueueRef* self) {
  LARP_ZONE("dstorage: the title submits");
  Scheduler* s = scheduler();
  if (s == nullptr) return;
  std::lock_guard lock(s->mu);
  const auto it = s->lanes.lanes.find(self->state.id);
  LARP_LOG(Trace, "dstorage", "dstorage: submit",
           log_arg("commands", it == s->lanes.lanes.end() ? usize{0} : it->second.unsubmitted.size()));
  s->lanes.submit(self->state.id);
  s->work.notify_all();
}

// Ends the queue whatever its reference count: what was not started never
// completes, and this returns once the reads already running have finished.
// The title calls this, not Release.
void close(QueueRef* self) { close_lane(self->state.id); }

// Method tables. Slots by the 2020 order, which the argument shapes at the
// title's call sites match.
#define SLOT(f) LARP_HLE_SLOT(f)
#define MISSING(n) LARP_HLE_MISSING(n)

extern const xgameruntime::Methods<8> kFileVtable;
extern const xgameruntime::Methods<5> kStatusVtable;
extern const xgameruntime::Methods<16> kQueueVtable;

// The factory.

using Factory = const Object*;

// Opens `path` for reading; the file object owns the handle.
Hresult open_file(Factory, const wchar_t* path, const Guid* iid, Out out) {
  if (path == nullptr) return kInvalidArg;
  // Goes through `files`, so paths on our virtual drives work too.
  void* handle = files::CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
  const std::wstring_view wide(path);
  std::string name;
  name.reserve(wide.size());
  if (!wide.empty()) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr,
                                      nullptr);
    name.resize(static_cast<usize>(n));
    WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), name.data(), n, nullptr, nullptr);
  }
  if (handle == INVALID_HANDLE_VALUE) {
    const DWORD e = GetLastError();
    LARP_LOG(Warn, "dstorage", "dstorage: opening a file failed", log_arg("path", name), log_arg("os", static_cast<u32>(e)));
    return from_win32(e);
  }
  // Asked only where the answer is used: one query of the volume a file.
  const std::optional<bool> seeks =
      perfsw::dstorage_worker_handles.on() ? seek_penalty(static_cast<HANDLE>(handle)) : std::nullopt;
  LARP_LOG(Debug, "dstorage", "dstorage: file opened", log_arg("path", name), log_arg("iid", iid_text(iid)),
           log_arg("seek_penalty", std::string_view(!seeks ? "unknown" : *seeks ? "yes" : "no")));
  auto id = store::FileId::of(name, handle);
  return xgameruntime::put(out, create(kFileVtable.slots, "dstorage file", File(handle, std::move(id), seeks)));
}

// (capacity, name, iid, out).
Hresult create_status_array(Factory, u32 capacity, const char* name, const Guid* iid, Out out) {
  LARP_LOG(Debug, "dstorage", "dstorage: status array", log_arg("capacity", capacity), log_arg("name", text(name)),
           log_arg("iid", iid_text(iid)));
  StatusArray a;
  a.capacity = capacity;
  a.entries = std::make_unique<std::atomic<Hresult>[]>(capacity);
  for (u32 i = 0; i < capacity; ++i) a.entries[i].store(kOk, std::memory_order_relaxed);
  return xgameruntime::put(out, create(kStatusVtable.slots, "dstorage status array", std::move(a)));
}

Hresult create_queue(Factory, const QueueDesc* desc, const Guid* iid, Out out) {
  if (desc == nullptr) return kInvalidArg;
  LARP_LOG(Debug, "dstorage", "dstorage: queue", log_arg("source", desc->source_type),
           log_arg("capacity", desc->capacity), log_arg("priority", desc->priority), log_arg("name", text(desc->name)),
           log_arg("unknown", desc->unknown), log_arg("iid", iid_text(iid)));
  Scheduler* s = scheduler();
  if (s == nullptr) return kOutOfMemory;
  u64 id;
  {
    std::lock_guard lock(s->mu);
    id = s->lanes.next_id++;
    s->lanes.lanes.emplace(id, Lane(desc->priority, desc->capacity));
  }
  return xgameruntime::put(out, create(kQueueVtable.slots, "dstorage queue", Queue(id)));
}

// The title asks for 32 MiB and stops if this fails.
Hresult set_staging_buffer_size(Factory, u32 size) {
  const u64 effective = staging_override().value_or(size);
  LARP_LOG(Debug, "dstorage", "dstorage: staging buffer size", log_arg("requested", size),
           log_arg("effective", effective));
  if (Scheduler* s = scheduler()) {
    std::lock_guard lock(s->mu);
    s->lanes.staging = effective;
  }
  return kOk;
}

u32 factory_add_ref(const Object* self) { return xgameruntime::add_ref(self); }

const xgameruntime::Methods<16> kFactoryVtable{{
    MISSING(0),
    SLOT(factory_add_ref),
    SLOT(factory_add_ref),
    MISSING(3),                      // 0x18 (2020: queue creation)
    SLOT(open_file),                 // 0x20
    SLOT(create_status_array),       // 0x28
    MISSING(6),                      // 0x30 (2020: CPU affinity)
    MISSING(7),                      // 0x38 (2020: debug flags)
    SLOT(set_staging_buffer_size),   // 0x40
    MISSING(9),
    SLOT(create_queue),              // 0x50
    MISSING(11), MISSING(12), MISSING(13), MISSING(14), MISSING(15),
}};

const xgameruntime::Methods<8> kFileVtable{{
    MISSING(0), SLOT(add_ref_instance<File>), SLOT(release<File>), MISSING(3), MISSING(4), MISSING(5), MISSING(6),
    MISSING(7),
}};

const xgameruntime::Methods<5> kStatusVtable{{
    MISSING(0),
    SLOT(add_ref_instance<StatusArray>),
    SLOT(release<StatusArray>),
    SLOT(is_complete),    // 0x18
    SLOT(status_result),  // 0x20
}};

// Spare slots follow, as on the factory: a method a newer interface adds logs
// its offset instead of jumping into whatever lies past the table.
const xgameruntime::Methods<16> kQueueVtable{{
    MISSING(0),
    SLOT(add_ref_instance<Queue>),
    SLOT(release<Queue>),
    SLOT(enqueue_request),  // 0x18
    SLOT(enqueue_status),   // 0x20
    MISSING(5),             // 0x28 (2020: fence signal)
    SLOT(submit),           // 0x30
    MISSING(7),             // 0x38 (2020: cancel by tag)
    SLOT(close),            // 0x40
    MISSING(9),             // 0x48 (2020: error event)
    MISSING(10),            // 0x50 (2020: error record)
    MISSING(11),            // 0x58 (2020: queue info)
    MISSING(12), MISSING(13), MISSING(14), MISSING(15),
}};

const Object kFactoryObject{kFactoryVtable.slots, "dstorage factory"};

}  // namespace

Hresult DStorageGetFactory(const Guid* iid, void** out) {
  if (iid != nullptr && *iid == kFactory) return xgameruntime::put(out, const_cast<void*>(static_cast<const void*>(&kFactoryObject)));
  LARP_LOG(Warn, "dstorage", "DStorageGetFactory: unknown interface", log_arg("iid", iid_text(iid)));
  return kNoInterface;
}

void use_cache(const Path& dir) { store::open(dir); }

bool destination_in_flight(uptr at, usize len) {
  Scheduler* s = scheduler();
  if (s == nullptr) return false;
  std::lock_guard lock(s->mu);
  return s->lanes.destinations.meets(at, len);
}

namespace detail {

usize memory_cap(std::optional<u64> ram_gib) noexcept {
  if (!ram_gib) return 8;
  return *ram_gib <= 16 ? 4 : *ram_gib <= 24 ? 6 : *ram_gib <= 32 ? 12 : *ram_gib <= 64 ? 16 : 24;
}

usize workers_for(std::optional<u64> ram_gib, usize parallelism) noexcept {
  return std::min(std::max<usize>(parallelism, 1), memory_cap(ram_gib));
}

std::span<const void* const> queue_table_for_tests() noexcept { return kQueueVtable.slots; }

struct TestLanes::Impl {
  Lanes lanes;
  std::vector<std::optional<Job>> jobs;
};

TestLanes::TestLanes(u64 staging) : impl_(new Impl) { impl_->lanes.staging = staging; }
TestLanes::~TestLanes() { delete impl_; }
void TestLanes::add_lane(u64 id, i8 priority, u16 capacity) { impl_->lanes.lanes.emplace(id, Lane(priority, capacity)); }
void TestLanes::push(u64 id, u32 source_size, u64 options, u64 tag) {
  Request r{};
  r.options = options;
  r.destination_size = source_size;
  r.source_size = source_size;
  r.tag = tag;
  impl_->lanes.lanes.at(id).unsubmitted.emplace_back(std::in_place_type<Read>, r, std::nullopt);
}
void TestLanes::push_status(u64 id, void* array, u32 index) {
  auto* a = static_cast<Array*>(array);
  add_ref_instance(a);
  a->state.entries[index].store(kPending, std::memory_order_release);
  impl_->lanes.lanes.at(id).unsubmitted.emplace_back(std::in_place_type<Status>, a, index);
}
void TestLanes::submit(u64 id) { impl_->lanes.submit(id); }
std::optional<TestLanes::Started> TestLanes::start() {
  std::optional<Job> job = impl_->lanes.start();
  if (!job) return std::nullopt;
  const Started started{job->lane, job->seq, job->staging, impl_->jobs.size()};
  impl_->jobs.push_back(std::move(job));
  return started;
}
void TestLanes::release_staging(usize handle) { impl_->lanes.release_staging(*impl_->jobs.at(handle)); }
u64 TestLanes::staging_of(usize handle) const { return impl_->jobs.at(handle)->staging; }
void TestLanes::finish(usize handle, std::optional<Hresult> failed) {
  impl_->lanes.finish(*impl_->jobs.at(handle), failed);
  impl_->jobs.at(handle).reset();
}
u64 TestLanes::staged() const { return impl_->lanes.staged; }
bool TestLanes::starved() const { return impl_->lanes.starved; }
u64 TestLanes::next_seq() const { return impl_->lanes.next_seq; }
std::vector<std::pair<u64, u64>> TestLanes::reads() const {
  std::vector<std::pair<u64, u64>> out;
  for (const auto& [id, lane] : impl_->lanes.lanes)
    for (const auto& [seq, read] : lane.reads) out.emplace_back(seq, read.request.tag);
  std::ranges::sort(out);
  return out;
}
usize TestLanes::unsubmitted_capacity(u64 id) const { return impl_->lanes.lanes.at(id).unsubmitted.capacity(); }
usize TestLanes::unsubmitted_count(u64 id) const { return impl_->lanes.lanes.at(id).unsubmitted.size(); }
usize TestLanes::statuses(u64 id) const { return impl_->lanes.lanes.at(id).statuses.size(); }
usize TestLanes::running(u64 id) const { return impl_->lanes.lanes.at(id).running.size(); }

namespace {
std::optional<Job>& held_job() {
  static std::optional<Job> job;
  return job;
}
}  // namespace

bool submit_and_start_for_tests(void* queue_object) {
  Scheduler* s = scheduler();
  if (s == nullptr) return false;
  const u64 id = static_cast<QueueRef*>(queue_object)->state.id;
  std::lock_guard lock(s->mu);
  s->lanes.submit(id);
  // The test's queues are the only ones with reads waiting; another lane's read starting is a failed test.
  std::optional<Job> job = s->lanes.start();
  if (!job || job->lane != id) return false;
  held_job() = std::move(job);
  return true;
}

void finish_for_tests(std::optional<Hresult> failed) {
  Scheduler* s = scheduler();
  if (s == nullptr || !held_job()) return;
  std::lock_guard lock(s->mu);
  s->lanes.finish(*held_job(), failed);
  held_job().reset();
  if (std::exchange(s->lanes.starved, false)) s->work.notify_all();
  s->finished.notify_all();
}

u64 hold_staging_for_tests(bool hold) {
  Scheduler* s = scheduler();
  if (s == nullptr) return 0;
  std::lock_guard lock(s->mu);
  if (hold) {
    s->lanes.staged += 1;
  } else {
    s->lanes.staged -= 1;
    s->work.notify_all();
  }
  return s->lanes.staging;
}

void* open_file_for_tests(const Path& path, std::optional<bool> seeks, bool share) {
  const HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, share ? FILE_SHARE_READ : 0, nullptr, OPEN_EXISTING, 0, nullptr);
  if (h == INVALID_HANDLE_VALUE) return nullptr;
  return create(kFileVtable.slots, "dstorage file", File(h, std::nullopt, seeks));
}

void* open_file_as_the_title_for_tests(const Path& path) {
  void* out = nullptr;
  return open_file(nullptr, path.c_str(), nullptr, &out) == kOk ? out : nullptr;
}

void release_file_for_tests(void* file) { release(static_cast<Instance<File>*>(file)); }

u32 file_refs_for_tests(void* file) {
  return static_cast<Instance<File>*>(file)->refs.load(std::memory_order_relaxed);
}

void run_reads_for_tests(std::span<const Request> requests, bool transient, std::span<Hresult> results,
                         std::span<usize> retained) {
  WorkerScratch scratch;
  const MipDestination target{transient ? MipDestination::Kind::Buffer : MipDestination::Kind::Title, 0};
  for (usize i = 0; i < std::min({requests.size(), results.size(), retained.size()}); ++i) {
    const auto result = execute(requests[i], target, scratch);
    results[i] = result ? kOk : result.error();
    scratch.trim();
    retained[i] = scratch.source.cap + scratch.packed.cap;
  }
}

Hresult read_for_tests(void* file, u64 offset, std::span<u8> out) {
  Request r{};
  r.source = file;
  r.offset = offset;
  r.source_size = static_cast<u32>(out.size());
  r.destination_size = r.source_size;
  const Res<> read = read_from(r, out);
  return read ? kOk : read.error();
}

usize readers_for_tests(void* file) {
  File& f = static_cast<Instance<File>*>(file)->state;
  const std::lock_guard lock(f.readers_mu);
  return f.readers.size();
}

bool side_by_side_for_tests(void* file) {
  return !static_cast<Instance<File>*>(file)->state.no_readers.load(std::memory_order_relaxed);
}

std::optional<bool> seek_penalty_for_tests(const Path& path) {
  const HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
  if (h == INVALID_HANDLE_VALUE) return std::nullopt;
  const std::optional<bool> seeks = seek_penalty(h);
  CloseHandle(h);
  return seeks;
}

usize submitted_reads_for_tests(void* queue_object) {
  Scheduler* s = scheduler();
  if (s == nullptr) return 0;
  std::lock_guard lock(s->mu);
  const auto it = s->lanes.lanes.find(static_cast<QueueRef*>(queue_object)->state.id);
  return it == s->lanes.lanes.end() ? 0 : it->second.reads.size();
}

}  // namespace detail

HleModule module() {
  HleModule m;
  m.name = "dstorage";
  static constexpr std::string_view kDlls[] = {"xcrdapi.dll"};
  m.dlls = kDlls;
  m.exports = {LARP_HLE_EXPORT(DStorageGetFactory)};
  // Read, and said in the log, where the start registers the modules.
  (void)perfsw::dstorage_worker_handles.on();
  (void)perfsw::dstorage_store_zlib.on();
  return m;
}

}  // namespace larp::hle::dstorage
