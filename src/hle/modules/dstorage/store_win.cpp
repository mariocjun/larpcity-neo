#include "larp/hle/modules/dstorage/store.h"

#include <windows.h>

#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <expected>
#include <mutex>
#include <shared_mutex>
#include <chrono>
#include <thread>
#include <memory>
#include <unordered_map>
#include <utility>

#include "larp/core/crc32.h"
#include "larp/core/hash.h"
#include "larp/core/log.h"
#include "larp/formats/bcpack.h"
#include "larp/hle/modules/dstorage.h"
#include "larp/hle/perf_switch.h"

namespace larp::hle::dstorage::store {
namespace {

constexpr u8 kMagic[16] = {'l', 'a', 'r', 'p', ' ', 'd', 's', 't', 'o', 'r', 'a', 'g', 'e', 0, 0, 0};
// The layout of the two files.
constexpr u32 kFormat = 1;
// Magic and identity.
constexpr u64 kHeader = 48;
// Key, data offset, path length, decoded length, decoded CRC, own CRC.
constexpr usize kIndexRecord = kKey + 8 + 4 + 4 + 4 + 4;
constexpr u32 kRecordMagic = 'L' | 'D' << 8 | 'S' << 16 | u32{'R'} << 24;
// Magic, path length, key.
constexpr usize kRecordHead = 4 + 4 + kKey;
// Decoded bytes waiting for the writer.
constexpr u64 kQueueBytes = u64{256} << 20;
constexpr u64 kDefaultCapGb = 256;
// Largest thread-local read/write scratch buffer retained between requests.
constexpr usize kScratchRetainCap = usize{8} << 20;
// Payloads up to this size are merged with their record header into one write.
constexpr usize kWriteMergeMax = usize{16} << 10;
// Records read per chunk when the index is loaded at the start (~64 KiB).
constexpr usize kIndexChunkRecords = 910;

// Not opened yet, being read, serving, or failed to open.
enum : u8 { kOff, kLoading, kReady, kFailed };
std::atomic<u8> g_state{kOff};
// Cleared when a write fails: nothing more is stored.
std::atomic<bool> g_writing{true};
std::atomic<bool> g_full{false};
std::atomic<u64> g_pending{0};

// Counts since the last report (the last two are the store's size).
std::atomic<u64> g_hits, g_hit_bytes, g_misses, g_bad, g_memory, g_unready, g_unknown_file, g_stored, g_stored_bytes,
    g_duplicates, g_dropped, g_over_cap, g_checked, g_different, g_entries, g_data_end;

void put32(u8* p, u32 v) { std::memcpy(p, &v, 4); }
void put64(u8* p, u64 v) { std::memcpy(p, &v, 8); }
u32 get32(const u8* p) {
  u32 v;
  std::memcpy(&v, p, 4);
  return v;
}
u64 get64(const u8* p) {
  u64 v;
  std::memcpy(&v, p, 8);
  return v;
}

struct Loc {
  u64 offset;
  u32 path_len;
  u32 len;
  u32 crc;
  [[nodiscard]] u64 record_len() const noexcept { return kRecordHead + u64{path_len} + len; }
  friend bool operator==(const Loc&, const Loc&) = default;
};

struct Entry {
  std::array<u8, kKey> key;
  std::string path;
  Kept bytes;  // gives its room in the queue back when the entry goes
};

using Key = std::array<u8, kKey>;

// The key is six words that are hashes and offsets already: mixed a word at
// a time (the Rust's KeyHasher).
struct KeyHash {
  usize operator()(const Key& key) const noexcept {
    u64 h = 0;
    for (usize i = 0; i < kKey; i += 8) h = (std::rotl(h, 5) ^ get64(key.data() + i)) * 0x517c'c1b7'2722'0a95;
    h ^= h >> 33;
    h *= 0xff51'afd7'ed55'8ccd;
    h ^= h >> 33;
    return h;
  }
};
using IndexMap = std::unordered_map<Key, Loc, KeyHash>;

struct Store {
  Path data;
  u64 cap = 0;
  // detail::kMaxEntries, smaller in tests.
  usize max_entries = detail::kMaxEntries;
  // By the exact 48-byte request key: where the entry's data record is.
  std::shared_mutex index_mu;
  IndexMap index;
  std::mutex queue_mu;
  std::condition_variable wake;
  std::deque<Entry> queue;
  std::condition_variable idle;  // tests: the queue emptied
  bool writing_one = false;
};

Store* g_store = nullptr;  // set once by open(); lives until exit
std::once_flag g_once;

// An owned Win32 file handle.
struct Handle {
  HANDLE h = INVALID_HANDLE_VALUE;
  Handle() = default;
  explicit Handle(HANDLE x) : h(x) {}
  Handle(Handle&& o) noexcept : h(std::exchange(o.h, INVALID_HANDLE_VALUE)) {}
  Handle& operator=(Handle&& o) noexcept {
    std::swap(h, o.h);
    return *this;
  }
  ~Handle() {
    if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
  }
  [[nodiscard]] bool ok() const noexcept { return h != INVALID_HANDLE_VALUE; }
};

bool read_all_at(HANDLE f, u8* out, usize len, u64 at) {
  while (len > 0) {
    OVERLAPPED o{};
    o.Offset = static_cast<DWORD>(at);
    o.OffsetHigh = static_cast<DWORD>(at >> 32);
    DWORD n = 0;
    const DWORD want = static_cast<DWORD>(std::min<usize>(len, 1u << 30));
    if (!ReadFile(f, out, want, &n, &o) || n == 0) return false;
    out += n;
    len -= n;
    at += n;
  }
  return true;
}

bool write_all_at(HANDLE f, const u8* bytes, usize len, u64 at) {
  while (len > 0) {
    OVERLAPPED o{};
    o.Offset = static_cast<DWORD>(at);
    o.OffsetHigh = static_cast<DWORD>(at >> 32);
    DWORD n = 0;
    const DWORD want = static_cast<DWORD>(std::min<usize>(len, 1u << 30));
    if (!WriteFile(f, bytes, want, &n, &o) || n == 0) return false;
    bytes += n;
    len -= n;
    at += n;
  }
  return true;
}

std::optional<u64> file_len(HANDLE f) {
  LARGE_INTEGER n;
  if (!GetFileSizeEx(f, &n)) return std::nullopt;
  return static_cast<u64>(n.QuadPart);
}

bool set_len(HANDLE f, u64 len) {
  FILE_END_OF_FILE_INFO e{};
  e.EndOfFile.QuadPart = static_cast<LONGLONG>(len);
  return SetFileInformationByHandle(f, FileEndOfFileInfo, &e, sizeof e) != 0;
}

// The open data and index files and where each ends.
struct Files {
  Handle data, index;
  u64 data_end = kHeader, index_end = kHeader;
};

// Opens the two files (emptied if another identity made them) and reads the index.
std::optional<Files> load(Store& store, const Path& dir) {
  const auto open = [&](const wchar_t* name) {
    // A second process does not write the same store.
    return Handle(CreateFileW((dir / name).c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                              OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr));
  };
  Files files{open(L"data-cpp.bin"), open(L"index-cpp.bin")};
  if (!files.data.ok() || !files.index.ok()) return std::nullopt;
  std::array<u8, kHeader> header{};
  std::memcpy(header.data(), kMagic, 16);
  const auto id = detail::identity();
  std::memcpy(header.data() + 16, id.data(), 32);
  const auto ours = [&](HANDLE f) {
    std::array<u8, kHeader> found{};
    return read_all_at(f, found.data(), found.size(), 0) && found == header;
  };
  if (!(ours(files.data.h) && ours(files.index.h))) {
    const u64 had = file_len(files.data.h).value_or(0);
    if (!set_len(files.data.h, 0) || !set_len(files.index.h, 0) ||
        !write_all_at(files.data.h, header.data(), header.size(), 0) ||
        !write_all_at(files.index.h, header.data(), header.size(), 0))
      return std::nullopt;
    LARP_LOG(Info, "dstorage", "dstorage store: new (another decoder, format or none before)",
             log_arg("dir", dir.string()), log_arg("emptied_mb", had >> 20));
    return files;
  }
  const auto data_len = file_len(files.data.h), index_len = file_len(files.index.h);
  if (!data_len || !index_len) return std::nullopt;
  const usize whole = static_cast<usize>((*index_len - kHeader) / kIndexRecord);
  IndexMap map;
  map.reserve(std::min(whole, store.max_entries));
  u64 data_end = kHeader, bad = 0;
  std::vector<u8> chunk(std::min(kIndexChunkRecords, std::max<usize>(whole, 1)) * kIndexRecord);
  usize remaining = whole;
  u64 at = kHeader;
  while (remaining > 0) {
    const usize take = std::min(remaining, kIndexChunkRecords);
    const usize bytes = take * kIndexRecord;
    if (!read_all_at(files.index.h, chunk.data(), bytes, at)) return std::nullopt;
    for (usize r = 0; r < take; ++r) {
      const u8* rec = chunk.data() + r * kIndexRecord;
      const u32 own = get32(rec + kIndexRecord - 4);
      const Loc loc{get64(rec + kKey), get32(rec + kKey + 8), get32(rec + kKey + 12), get32(rec + kKey + 16)};
      const u64 end = loc.offset + loc.record_len();
      if (crc32(0, std::span<const u8>(rec, kIndexRecord - 4)) != own || loc.offset < kHeader || end < loc.offset ||
          end > *data_len) {
        ++bad;
        continue;
      }
      Key key;
      std::memcpy(key.data(), rec, kKey);
      // A later record of a key (one stored again after a bad read) wins.
      // Past the entry limit (a store written without one) the rest stay on
      // disk, not in memory: `data_end` still covers them, so nothing
      // overwrites them.
      if (map.size() < store.max_entries || map.contains(key)) map[key] = loc;
      data_end = std::max(data_end, end);
    }
    remaining -= take;
    at += bytes;
  }
  const u64 index_end = kHeader + whole * kIndexRecord;
  if (*index_len > index_end && !set_len(files.index.h, index_end)) return std::nullopt;
  if (*data_len > data_end && !set_len(files.data.h, data_end)) return std::nullopt;
  g_entries.store(map.size(), std::memory_order_relaxed);
  g_data_end.store(data_end, std::memory_order_relaxed);
  LARP_LOG(Info, "dstorage", "dstorage store: read", log_arg("dir", dir.string()), log_arg("entries", map.size()),
           log_arg("mb", data_end >> 20), log_arg("cap_gb", store.cap >> 30));
  LARP_LOG(Info, "dstorage", "dstorage store: scan results", log_arg("entries", map.size()),
           log_arg("bad_records", bad), log_arg("torn_index_bytes", *index_len - index_end),
           log_arg("unindexed_data_bytes", *data_len - data_end));
  {
    std::unique_lock lock(store.index_mu);
    store.index = std::move(map);
  }
  files.data_end = data_end;
  files.index_end = index_end;
  return files;
}

enum class WriteOutcome : u8 { Stored, Duplicate, OverCap, LowSpace, Oversized, Failed };

// Appends one entry to `files` and publishes it into the store's index;
// `write_buf` is reused across calls (no allocation per entry, and a small
// payload goes out in one write with its record's head).
WriteOutcome append_entry(Store& store, Files& files, const Key& key, std::string_view path, std::span<const u8> bytes,
                          std::vector<u8>& write_buf, detail::Room* room = nullptr) {
  {
    std::shared_lock lock(store.index_mu);
    if (store.index.contains(key)) return WriteOutcome::Duplicate;
    if (store.index.size() >= store.max_entries) return WriteOutcome::OverCap;
  }
  if (path.size() > 0xffff'ffffu || bytes.size() > 0xffff'ffffu) return WriteOutcome::Oversized;
  const Loc loc{files.data_end, static_cast<u32>(path.size()), static_cast<u32>(bytes.size()), crc32(0, bytes)};
  const u64 end = files.data_end + loc.record_len();
  if (end < files.data_end || end > store.cap) return WriteOutcome::OverCap;
  // Check after the duplicate and size filters. A cache hit needs no disk space.
  if (room != nullptr) {
    const auto available = [&]() -> std::optional<u64> {
      ULARGE_INTEGER free{};
      if (!::GetDiskFreeSpaceExW(store.data.parent_path().c_str(), &free, nullptr, nullptr)) return std::nullopt;
      return free.QuadPart;
    };
    if (files.index_end > ~u64{0} - files.data_end ||
        !room->allows(files.data_end + files.index_end, loc.record_len() + kIndexRecord, available))
      return WriteOutcome::LowSpace;
  }
  const usize head_len = kRecordHead + path.size();
  const bool merge = bytes.size() <= kWriteMergeMax;
  write_buf.clear();
  write_buf.resize(head_len);
  put32(write_buf.data(), kRecordMagic);
  put32(write_buf.data() + 4, loc.path_len);
  std::memcpy(write_buf.data() + 8, key.data(), kKey);
  std::memcpy(write_buf.data() + kRecordHead, path.data(), path.size());
  if (merge) write_buf.insert(write_buf.end(), bytes.begin(), bytes.end());
  std::array<u8, kIndexRecord> record{};
  std::memcpy(record.data(), key.data(), kKey);
  put64(record.data() + kKey, loc.offset);
  put32(record.data() + kKey + 8, loc.path_len);
  put32(record.data() + kKey + 12, loc.len);
  put32(record.data() + kKey + 16, loc.crc);
  put32(record.data() + kIndexRecord - 4, crc32(0, std::span<const u8>(record.data(), kIndexRecord - 4)));
  const bool written = write_all_at(files.data.h, write_buf.data(), write_buf.size(), loc.offset) &&
                       (merge || write_all_at(files.data.h, bytes.data(), bytes.size(), loc.offset + head_len)) &&
                       write_all_at(files.index.h, record.data(), record.size(), files.index_end);
  if (!written) return WriteOutcome::Failed;
  if (write_buf.capacity() > kScratchRetainCap) std::vector<u8>().swap(write_buf);
  files.data_end += loc.record_len();
  files.index_end += kIndexRecord;
  usize entries;
  {
    std::unique_lock lock(store.index_mu);
    store.index[key] = loc;
    entries = store.index.size();
  }
  g_stored.fetch_add(1, std::memory_order_relaxed);
  g_stored_bytes.fetch_add(loc.len, std::memory_order_relaxed);
  g_entries.store(entries, std::memory_order_relaxed);
  g_data_end.store(files.data_end, std::memory_order_relaxed);
  return WriteOutcome::Stored;
}

// The writer: appends each queued entry not already stored, data record
// first, then its index record, then makes it visible. Stops after a write
// error, so entries enqueued late neither overwrite anything nor fill the log.
void write(Store& store, Files files) {
  detail::Room room;
  const auto stop_writing = [&store] {
    std::lock_guard lock(store.queue_mu);
    g_writing.store(false, std::memory_order_release);
    store.queue.clear();
    store.writing_one = false;
    store.idle.notify_all();
  };
  std::vector<u8> write_buf;
  for (;;) {
    std::optional<Entry> taken;
    {
      std::unique_lock lock(store.queue_mu);
      store.writing_one = false;
      for (;;) {
        if (!g_writing.load(std::memory_order_acquire)) {
          store.queue.clear();
          store.idle.notify_all();
          return;
        }
        if (!store.queue.empty()) break;
        store.idle.notify_all();
        store.wake.wait(lock);
      }
      taken.emplace(std::move(store.queue.front()));
      store.queue.pop_front();
      store.writing_one = true;
    }
    const Entry& entry = *taken;
    switch (append_entry(store, files, entry.key, entry.path, entry.bytes.bytes(), write_buf, &room)) {
      case WriteOutcome::Stored:
        break;
      case WriteOutcome::Duplicate:
        g_duplicates.fetch_add(1, std::memory_order_relaxed);
        break;
      case WriteOutcome::LowSpace:
        if (!g_full.exchange(true, std::memory_order_relaxed))
          LARP_LOG(Warn, "dstorage", "cache writes stopped because free disk space is low or unknown",
                   log_arg("keep_free_gib", detail::kKeepFree >> 30));
        g_over_cap.fetch_add(1, std::memory_order_relaxed);
        taken.reset();
        stop_writing();
        return;
      case WriteOutcome::OverCap:
        if (!g_full.exchange(true, std::memory_order_relaxed))
          LARP_LOG(Debug, "dstorage",
                   "dstorage store: full (LARP_DSTORAGE_CACHE_GB or the index's entry limit); nothing more is stored",
                   log_arg("cap_gb", store.cap >> 30), log_arg("max_entries", store.max_entries));
        g_over_cap.fetch_add(1, std::memory_order_relaxed);
        break;
      case WriteOutcome::Oversized:
        g_dropped.fetch_add(1, std::memory_order_relaxed);
        break;
      case WriteOutcome::Failed: {
        LARP_LOG(Warn, "dstorage", "dstorage store: a write failed; nothing more is stored in this run",
                 log_arg("os", static_cast<u32>(GetLastError())));
        taken.reset();
        stop_writing();
        return;
      }
    }
  }
}

// Each thread's own read handle on the data file (opened again when the
// store's file is another, or the last opening failed) and a scratch buffer
// kept between hits.
struct Reader {
  std::optional<std::pair<Path, Handle>> open;
  std::vector<u8> scratch;

  HANDLE file_for(const Path& path) {
    if (!open || open->first != path) {
      Handle h(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr));
      if (h.ok())
        open.emplace(path, std::move(h));
      else
        open.reset();
    }
    return open ? open->second.h : INVALID_HANDLE_VALUE;
  }

  void return_scratch(std::vector<u8>&& buf) {
    if (buf.capacity() <= kScratchRetainCap && buf.capacity() > scratch.capacity()) scratch = std::move(buf);
  }
};
thread_local Reader t_reader;

// Why a stored result was not served: this thread has no handle on the data
// file, or the record is not what the index says.
enum class Unread : u8 { NoReader, Bad };

// Reads and checks the record at `loc`, through this thread's own handle on
// the data file and its scratch buffer.
std::expected<Stored, Unread> read_record(Store& store, const Key& key, const FileId& file, Loc loc) {
  const usize need = static_cast<usize>(loc.record_len());
  Reader& reader = t_reader;
  const HANDLE f = reader.file_for(store.data);
  if (f == INVALID_HANDLE_VALUE) return std::unexpected(Unread::NoReader);
  std::vector<u8> record = std::exchange(reader.scratch, {});
  if (record.size() < need) record.resize(need);
  const bool read = read_all_at(f, record.data(), need, loc.offset);
  const usize start = kRecordHead + loc.path_len;
  const u8* r = record.data();
  const bool ok = read && get32(r) == kRecordMagic && get32(r + 4) == loc.path_len &&
                  std::memcmp(r + 8, key.data(), kKey) == 0 && loc.path_len == file.path.size() &&
                  std::memcmp(r + kRecordHead, file.path.data(), loc.path_len) == 0 &&
                  crc32(0, std::span<const u8>(r + start, need - start)) == loc.crc;
  if (!ok) {
    reader.return_scratch(std::move(record));
    return std::unexpected(Unread::Bad);
  }
  Stored stored;
  stored.record = std::move(record);
  stored.start = start;
  stored.end = need;
  return stored;
}

std::optional<Stored> get_from(Store& store, const Key& key, const FileId& file) {
  Loc loc;
  {
    std::shared_lock lock(store.index_mu);
    const auto it = store.index.find(key);
    if (it == store.index.end()) {
      g_misses.fetch_add(1, std::memory_order_relaxed);
      return std::nullopt;
    }
    loc = it->second;
  }
  auto stored = read_record(store, key, file, loc);
  if (stored) {
    g_hits.fetch_add(1, std::memory_order_relaxed);
    g_hit_bytes.fetch_add(loc.len, std::memory_order_relaxed);
    return std::move(*stored);
  }
  if (stored.error() == Unread::NoReader) {
    g_unready.fetch_add(1, std::memory_order_relaxed);
    return std::nullopt;
  }
  g_bad.fetch_add(1, std::memory_order_relaxed);
  std::unique_lock lock(store.index_mu);
  if (const auto it = store.index.find(key); it != store.index.end() && it->second == loc) store.index.erase(it);
  return std::nullopt;
}

}  // namespace

Stored::~Stored() {
  if (record.capacity() <= kScratchRetainCap && !record.empty()) t_reader.return_scratch(std::move(record));
}

namespace detail {

u64 parse_cap_bytes(std::optional<std::string_view> raw) noexcept {
  u64 gb = kDefaultCapGb;
  if (raw) {
    std::string_view v = *raw;
    const auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
    while (!v.empty() && space(v.front())) v.remove_prefix(1);
    while (!v.empty() && space(v.back())) v.remove_suffix(1);
    if (!v.empty() && v.front() == '+') v.remove_prefix(1);
    u64 x = 0;
    bool ok = !v.empty();
    for (const char c : v) {
      if (c < '0' || c > '9' || x > (~u64{0} - static_cast<u64>(c - '0')) / 10) {
        ok = false;
        break;
      }
      x = x * 10 + static_cast<u64>(c - '0');
    }
    if (ok) gb = x;
  }
  return gb > (~u64{0} >> 30) ? ~u64{0} : gb << 30;
}

struct Private::Impl {
  Store store;
  Path dir;
  std::optional<Files> files;
  std::vector<u8> write_buf;
};

Private::Private(const Path& dir, u64 cap, usize max_entries) : impl_(new Impl) {
  impl_->dir = dir;
  impl_->store.data = dir / L"data-cpp.bin";
  impl_->store.cap = cap;
  impl_->store.max_entries = max_entries;
}
Private::~Private() {
  forget_reader_for_tests();
  delete impl_;
}
bool Private::load() {
  impl_->files.reset();
  impl_->files = store::load(impl_->store, impl_->dir);
  return impl_->files.has_value();
}
void Private::close_files() { impl_->files.reset(); }
Private::Outcome Private::append(const FileId& file, const Request& request, std::span<const u8> payload) {
  if (!impl_->files) return Outcome::Failed;
  switch (append_entry(impl_->store, *impl_->files, key_of(file, request), file.path, payload, impl_->write_buf)) {
    case WriteOutcome::Stored: return Outcome::Stored;
    case WriteOutcome::Duplicate: return Outcome::Duplicate;
    case WriteOutcome::LowSpace:
    case WriteOutcome::OverCap: return Outcome::OverCap;
    case WriteOutcome::Oversized: return Outcome::Oversized;
    case WriteOutcome::Failed: break;
  }
  return Outcome::Failed;
}
std::optional<Stored> Private::get(const FileId& file, const Request& request) {
  return get_from(impl_->store, key_of(file, request), file);
}
bool Private::no_reader(const FileId& file, const Request& request) {
  const Loc loc{kHeader, static_cast<u32>(file.path.size()), 0, 0};
  const auto read = read_record(impl_->store, key_of(file, request), file, loc);
  return !read && read.error() == Unread::NoReader;
}
bool Private::holds(const FileId& file, const Request& request) {
  std::shared_lock lock(impl_->store.index_mu);
  return impl_->store.index.contains(key_of(file, request));
}
usize Private::entries() {
  std::shared_lock lock(impl_->store.index_mu);
  return impl_->store.index.size();
}
u64 Private::data_end() const { return impl_->files ? impl_->files->data_end : 0; }
u64 Private::index_end() const { return impl_->files ? impl_->files->index_end : 0; }
bool Private::write_data(u64 at, std::span<const u8> bytes) {
  return impl_->files && write_all_at(impl_->files->data.h, bytes.data(), bytes.size(), at);
}
bool Private::write_index(u64 at, std::span<const u8> bytes) {
  return impl_->files && write_all_at(impl_->files->index.h, bytes.data(), bytes.size(), at);
}
std::optional<u64> Private::payload_offset(const FileId& file, const Request& request) {
  std::shared_lock lock(impl_->store.index_mu);
  const auto it = impl_->store.index.find(key_of(file, request));
  if (it == impl_->store.index.end()) return std::nullopt;
  return it->second.offset + kRecordHead + it->second.path_len;
}

void forget_reader_for_tests() { t_reader.open.reset(); }
void drop_reader_scratch_for_tests() { std::vector<u8>().swap(t_reader.scratch); }
usize reader_scratch_capacity_for_tests() { return t_reader.scratch.capacity(); }

Interest wanted_in(bool open, u64 options, bool known_file, bool zlib_too) noexcept {
  const u64 decoding = zlib_too ? (kBcpack | kZlib) : kBcpack;
  if ((options & decoding) == 0 || !open) return Interest::None;
  if ((options & kMemorySource) != 0) return Interest::MemorySource;
  return known_file ? Interest::Wanted : Interest::UnknownFile;
}

u64 fnv(std::span<const u8> bytes) noexcept {
  u64 h = 0xcbf2'9ce4'8422'2325;
  for (const u8 b : bytes) h = (h ^ b) * 0x0100'0000'01b3;
  return h;
}

std::array<u8, kKey> key_of(const FileId& file, const Request& request) noexcept {
  std::array<u8, kKey> key{};
  const u64 decoding = request.options & (kZlib | kBcpack);
  const u32 intermediate = (decoding & kZlib) != 0 ? request.intermediate_size : 0;
  const u64 words[4] = {file.path_hash, file.size, file.time, request.offset};
  for (usize i = 0; i < 4; ++i) put64(key.data() + i * 8, words[i]);
  const u32 small[4] = {request.source_size, intermediate, request.destination_size, static_cast<u32>(decoding)};
  for (usize i = 0; i < 4; ++i) put32(key.data() + 32 + i * 4, small[i]);
  return key;
}

// The store's identity: its format and the decoder (its version and tables),
// which fix an entry's bytes. A change to what a key means or to the stages
// before the decoder raises kFormat.
std::array<u8, 32> identity() noexcept {
  Blake3 h;
  h.pod(kFormat);
  static constexpr std::string_view kWho = "larp C++ bcpack";
  const u64 n = kWho.size();
  h.pod(n);
  h.update(kWho.data(), kWho.size());
  h.pod(bcpack::kDecoderVersion);
  const auto blob = bcpack::builtin_blob();
  const u64 m = blob.size();
  h.pod(m);
  h.update(blob);
  // The A/B switch changes what the decoder writes for BC7.
  const u8 old_bc7 = bcpack::old_bc7_reading() ? 1 : 0;
  h.update(&old_bc7, 1);
  return h.finish256();
}

bool wait_idle(u32 timeout_ms) {
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (g_state.load() == kLoading)
    if (std::chrono::steady_clock::now() > until) return false;
    else std::this_thread::sleep_for(std::chrono::milliseconds(1));
  if (g_store == nullptr || g_state.load() != kReady) return g_state.load() != kLoading;
  std::unique_lock lock(g_store->queue_mu);
  return g_store->idle.wait_until(lock, until, [] { return g_store->queue.empty() && !g_store->writing_one; });
}

}  // namespace detail

bool check() noexcept {
#if defined(LARP_DIAGNOSTICS)
  static const bool on = [] {
    const char* v = std::getenv("LARP_DSTORAGE_CACHE_CHECK");
    return v != nullptr && std::string_view(v) == "1";
  }();
  return on;
#else
  return false;
#endif
}

// No writer will consume the queue after a failed open. Close the gate
// under the same lock as put(), then release the pending bytes outside it.
static void fail_open() {
  if (g_store != nullptr) {
    std::deque<Entry> dropped;
    std::lock_guard lock(g_store->queue_mu);
    g_writing.store(false, std::memory_order_release);
    dropped.swap(g_store->queue);
  } else {
    g_writing.store(false, std::memory_order_release);
  }
  g_state.store(kFailed, std::memory_order_release);
}

void open(const Path& dir) {
  bool first = false;
  std::call_once(g_once, [&] { first = true; });
  if (!first) return;
  const char* const raw = std::getenv("LARP_DSTORAGE_CACHE_GB");
  g_store = new Store;
  g_store->data = dir / L"data-cpp.bin";
  g_store->cap = detail::parse_cap_bytes(raw ? std::optional<std::string_view>(raw) : std::nullopt);
  g_state.store(kLoading, std::memory_order_release);
  struct Start {
    Path dir;
  };
  auto* start = new Start{dir};
  const auto body = [](void* p) -> DWORD {
    const std::unique_ptr<Start> start(static_cast<Start*>(p));
    SetThreadDescription(GetCurrentThread(), L"dstorage store");
    if (auto files = load(*g_store, start->dir)) {
      g_state.store(kReady, std::memory_order_release);
      write(*g_store, std::move(*files));
    } else {
      // The error of the failed open, before fail_open() takes a lock and may change it.
      const DWORD os = GetLastError();
      fail_open();
      LARP_LOG(Warn, "dstorage", "dstorage store: cannot be opened; nothing is stored or served",
               log_arg("dir", start->dir.string()), log_arg("os", static_cast<u32>(os)));
    }
    return 0;
  };
  const HANDLE t = CreateThread(nullptr, 0, static_cast<LPTHREAD_START_ROUTINE>(body), start, 0, nullptr);
  if (t == nullptr) {
    delete start;
    fail_open();
    return;
  }
  CloseHandle(t);
}

std::optional<FileId> FileId::of(std::string_view path, void* handle) {
  BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileInformationByHandle(static_cast<HANDLE>(handle), &info)) return std::nullopt;
  FileId id;
  id.path.reserve(path.size());
  // Lower case as Rust's to_lowercase on the title's (ASCII) paths.
  for (const char c : path) id.path += (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
  id.path_hash = detail::fnv(std::span<const u8>(reinterpret_cast<const u8*>(id.path.data()), id.path.size()));
  id.size = u64{info.nFileSizeHigh} << 32 | info.nFileSizeLow;
  id.time = u64{info.ftLastWriteTime.dwHighDateTime} << 32 | info.ftLastWriteTime.dwLowDateTime;
  return id;
}

Kept::~Kept() { g_pending.fetch_sub(bytes_.size(), std::memory_order_relaxed); }

std::optional<Wanted> Wanted::of(const Request& request, const FileId* file) {
  const u8 s = g_state.load(std::memory_order_acquire);
  const bool open = s == kLoading || s == kReady;
  switch (detail::wanted_in(open, request.options, file != nullptr, perfsw::dstorage_store_zlib.on())) {
    case detail::Interest::Wanted: return Wanted(detail::key_of(*file, request), file);
    case detail::Interest::MemorySource: g_memory.fetch_add(1, std::memory_order_relaxed); break;
    case detail::Interest::UnknownFile: g_unknown_file.fetch_add(1, std::memory_order_relaxed); break;
    case detail::Interest::None: break;
  }
  return std::nullopt;
}

std::optional<Stored> Wanted::get() const {
  if (g_state.load(std::memory_order_acquire) != kReady || g_store == nullptr) {
    g_unready.fetch_add(1, std::memory_order_relaxed);
    return std::nullopt;
  }
  return get_from(*g_store, key_, *file_);
}

std::optional<Kept> Wanted::keep(std::span<const u8> bytes) const {
  if (!g_writing.load(std::memory_order_acquire) || g_state.load(std::memory_order_acquire) == kFailed)
    return std::nullopt;
  if (g_full.load(std::memory_order_relaxed)) {
    g_over_cap.fetch_add(1, std::memory_order_relaxed);
    return std::nullopt;
  }
  const u64 n = bytes.size();
  if (g_pending.fetch_add(n, std::memory_order_relaxed) + n > kQueueBytes) {
    g_pending.fetch_sub(n, std::memory_order_relaxed);
    g_dropped.fetch_add(1, std::memory_order_relaxed);
    return std::nullopt;
  }
  return Kept(std::vector<u8>(bytes.begin(), bytes.end()));
}

void Wanted::put(Kept bytes) const {
  if (g_store == nullptr) return;
  {
    std::lock_guard lock(g_store->queue_mu);
    if (!g_writing.load(std::memory_order_acquire)) return;
    g_store->queue.push_back(Entry{key_, file_->path, std::move(bytes)});
  }
  g_store->wake.notify_one();
}

void Wanted::checked(const Request& request, std::span<const u8> stored,
                     std::optional<std::span<const u8>> decoded) const {
  g_checked.fetch_add(1, std::memory_order_relaxed);
  if (decoded && std::ranges::equal(*decoded, stored)) return;
  const u64 n = g_different.fetch_add(1, std::memory_order_relaxed) + 1;
  if (n <= 8 || (n & (n - 1)) == 0) {
    i64 first = -1;
    if (decoded)
      for (usize i = 0; i < std::min(decoded->size(), stored.size()); ++i)
        if ((*decoded)[i] != stored[i]) {
          first = static_cast<i64>(i);
          break;
        }
    LARP_LOG(Warn, "dstorage", "dstorage store: a stored result differs from its decode", log_arg("mismatches", n),
             log_arg("path", file_->path), log_arg("offset", request.offset),
             log_arg("source_size", request.source_size), log_arg("destination_size", request.destination_size),
             log_arg("options", request.options));
    LARP_LOG(Warn, "dstorage", "dstorage store: decoded byte comparison", log_arg("mismatches", n),
             log_arg("stored", stored.size()), log_arg("decoded", decoded ? static_cast<i64>(decoded->size()) : -1),
             log_arg("first_difference", first));
  }
}

void report() {
  const auto take = [](std::atomic<u64>& a) { return a.exchange(0, std::memory_order_relaxed); };
  const u8 s = g_state.load(std::memory_order_acquire);
  const char* state = s == kOff       ? "off"
                      : s == kLoading ? "being read"
                      : s == kReady   ? (g_full.load() ? "full" : !g_writing.load() ? "on, not writing" : "on")
                                      : "failed";
  LARP_LOG(Debug, "dstorage", "dstorage store", log_arg("state", std::string_view(state)),
           log_arg("served", take(g_hits)), log_arg("served_bytes", take(g_hit_bytes)),
           log_arg("not_found", take(g_misses)), log_arg("bad_entries", take(g_bad)),
           log_arg("memory_source", take(g_memory)));
  LARP_LOG(Debug, "dstorage", "dstorage store: writes", log_arg("stored", take(g_stored)),
           log_arg("stored_bytes", take(g_stored_bytes)), log_arg("already_stored", take(g_duplicates)),
           log_arg("queue_full", take(g_dropped)), log_arg("over_cap", take(g_over_cap)));
  LARP_LOG(Debug, "dstorage", "dstorage store: checks", log_arg("not_read_yet", take(g_unready)),
           log_arg("file_not_known", take(g_unknown_file)), log_arg("entries", g_entries.load()),
           log_arg("bytes", g_data_end.load()), log_arg("checked", take(g_checked)),
           log_arg("different", take(g_different)));
}

}  // namespace larp::hle::dstorage::store
