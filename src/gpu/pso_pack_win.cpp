#include "larp/gpu/pso_pack.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>

#include "larp/gpu/neo.h"

namespace larp::gpu::pso_pack {
namespace {

constexpr u64 kCheckpointBatch = 512;
constexpr usize kMaxChunk = usize{1} << 30;

neo::Switch g_enabled{0};

bool pread_exact(HANDLE file, u64 offset, void* dst, usize len) noexcept {
  u8* out = static_cast<u8*>(dst);
  usize done = 0;
  while (done < len) {
    const u64 at = offset + done;
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(at & 0xFFFF'FFFFull);
    ov.OffsetHigh = static_cast<DWORD>(at >> 32);
    const DWORD ask = static_cast<DWORD>((std::min)(len - done, kMaxChunk));
    DWORD got = 0;
    if (!ReadFile(file, out + done, ask, &got, &ov) || got == 0) return false;
    done += got;
  }
  return true;
}

bool pwrite_all(HANDLE file, u64 offset, const void* src, usize len, DWORD* err_out = nullptr) noexcept {
  const u8* in = static_cast<const u8*>(src);
  usize done = 0;
  while (done < len) {
    const u64 at = offset + done;
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(at & 0xFFFF'FFFFull);
    ov.OffsetHigh = static_cast<DWORD>(at >> 32);
    const DWORD ask = static_cast<DWORD>((std::min)(len - done, kMaxChunk));
    DWORD put = 0;
    if (!WriteFile(file, in + done, ask, &put, &ov) || put == 0) {
      if (err_out != nullptr) *err_out = GetLastError();
      return false;
    }
    done += put;
  }
  return true;
}

bool is_two_hex_dir(const std::filesystem::directory_entry& e) noexcept {
  std::error_code ec;
  if (!e.is_directory(ec) || ec) return false;
  const std::wstring name = e.path().filename().wstring();
  if (name.size() != 2) return false;
  const auto is_hex = [](wchar_t c) {
    return (c >= L'0' && c <= L'9') || (c >= L'a' && c <= L'f') || (c >= L'A' && c <= L'F');
  };
  return is_hex(name[0]) && is_hex(name[1]);
}

void unmap_handles(const u8*& data, u64& size, void*& mapping) noexcept {
  if (data != nullptr) UnmapViewOfFile(data);
  if (mapping != nullptr) CloseHandle(static_cast<HANDLE>(mapping));
  data = nullptr;
  size = 0;
  mapping = nullptr;
}

void remap_file(HANDLE read_file, u64 valid_bytes, const u8*& data, u64& size, void*& mapping) noexcept {
  unmap_handles(data, size, mapping);
  if (read_file == nullptr || read_file == INVALID_HANDLE_VALUE || valid_bytes <= sizeof(PackHeader)) return;
  const DWORD hi = static_cast<DWORD>(valid_bytes >> 32);
  const DWORD lo = static_cast<DWORD>(valid_bytes & 0xFFFF'FFFFull);
  HANDLE m = CreateFileMappingW(read_file, nullptr, PAGE_READONLY, hi, lo, nullptr);
  if (m == nullptr) return;
  const void* view = MapViewOfFile(m, FILE_MAP_READ, 0, 0, static_cast<SIZE_T>(valid_bytes));
  if (view == nullptr) {
    CloseHandle(m);
    return;
  }
  mapping = m;
  data = static_cast<const u8*>(view);
  size = valid_bytes;
}

}  // namespace

bool enabled() {
  return neo::opt_in(g_enabled, "LARP_NEO_PSO_PACK",
                     "append-only mmapped pso.pack + open-addressed pso.idx and single-flight coalescing");
}

namespace detail {
void reset() noexcept { g_enabled.store(0, std::memory_order_release); }
}  // namespace detail

std::unique_ptr<PsoPack> PsoPack::open(const Path& folder) {
  std::error_code ec;
  std::filesystem::create_directories(folder, ec);
  if (ec) return nullptr;

  std::unique_ptr<PsoPack> pack(new PsoPack());
  pack->folder_ = folder;

  for (const auto& entry : std::filesystem::directory_iterator(folder, ec)) {
    if (!ec && is_two_hex_dir(entry)) {
      pack->has_legacy_dirs_ = true;
      break;
    }
  }

  const Path pack_path = folder / L"pso.pack";
  HANDLE rw = CreateFileW(pack_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_ALWAYS,
                          FILE_ATTRIBUTE_NORMAL, nullptr);
  if (rw == INVALID_HANDLE_VALUE) return nullptr;

  LARGE_INTEGER li{};
  if (!GetFileSizeEx(rw, &li) || li.QuadPart < 0) {
    CloseHandle(rw);
    return nullptr;
  }
  u64 file_size = static_cast<u64>(li.QuadPart);

  bool fresh_pack = false;
  if (file_size >= sizeof(PackHeader)) {
    PackHeader hdr{};
    if (!pread_exact(rw, 0, &hdr, sizeof(hdr)) || hdr.magic != kPackMagic || hdr.version != kFormatVersion) {
      fresh_pack = true;
    }
  } else {
    fresh_pack = true;
  }

  if (fresh_pack) {
    const PackHeader hdr{};
    if (!pwrite_all(rw, 0, &hdr, sizeof(hdr))) {
      CloseHandle(rw);
      return nullptr;
    }
    LARGE_INTEGER end_pos{};
    end_pos.QuadPart = sizeof(PackHeader);
    SetFilePointerEx(rw, end_pos, nullptr, FILE_BEGIN);
    SetEndOfFile(rw);
    file_size = sizeof(PackHeader);
  }

  pack->capacity_log2_ = kMinCapacityLog2;
  pack->slots_.assign(usize{1} << pack->capacity_log2_, IdxSlot{});
  pack->count_ = 0;

  bool need_save_idx = fresh_pack;
  if (!fresh_pack && pack->load_index(file_size)) {
    if (pack->write_offset_ < file_size) {
      const u64 before = pack->write_offset_;
      pack->scan_pack_from(rw, before, file_size);
      need_save_idx = true;
    }
  } else {
    pack->capacity_log2_ = kMinCapacityLog2;
    pack->slots_.assign(usize{1} << pack->capacity_log2_, IdxSlot{});
    pack->count_ = 0;
    pack->write_offset_ = sizeof(PackHeader);
    if (file_size > sizeof(PackHeader)) {
      pack->scan_pack_from(rw, sizeof(PackHeader), file_size);
    }
    need_save_idx = true;
  }

  // Truncate any torn/corrupt tail record before creating a section mapping.
  if (pack->write_offset_ < file_size) {
    LARGE_INTEGER end_pos{};
    end_pos.QuadPart = static_cast<LONGLONG>(pack->write_offset_);
    if (SetFilePointerEx(rw, end_pos, nullptr, FILE_BEGIN)) SetEndOfFile(rw);
    need_save_idx = true;
  }

  if (need_save_idx) {
    (void)pack->save_index_locked(pack->write_offset_);
    pack->unflushed_entries_ = 0;
  }

  (void)FlushFileBuffers(rw);
  CloseHandle(rw);

  HANDLE r = CreateFileW(pack_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (r == INVALID_HANDLE_VALUE) return nullptr;
  pack->read_file_ = r;

  HANDLE w = CreateFileW(pack_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (w == INVALID_HANDLE_VALUE) return nullptr;
  pack->write_file_ = w;

  remap_file(r, pack->write_offset_, pack->mapped_data_, pack->mapped_size_, pack->mapping_);
  return pack;
}

PsoPack::~PsoPack() {
  (void)flush_index();
  unmap_handles(mapped_data_, mapped_size_, mapping_);
  if (read_file_ != nullptr && read_file_ != INVALID_HANDLE_VALUE) {
    CloseHandle(static_cast<HANDLE>(read_file_));
    read_file_ = nullptr;
  }
  if (write_file_ != nullptr && write_file_ != INVALID_HANDLE_VALUE) {
    CloseHandle(static_cast<HANDLE>(write_file_));
    write_file_ = nullptr;
  }
}

void PsoPack::ensure_capacity_locked(u64 extra) {
  const u64 needed = count_ + extra;
  u32 log2 = capacity_log2_;
  while ((needed * 2ull) > (u64{1} << log2) && log2 < kMaxCapacityLog2) {
    ++log2;
  }
  if (log2 == capacity_log2_) return;
  std::vector<IdxSlot> grown(usize{1} << log2, IdxSlot{});
  for (const IdxSlot& s : slots_) {
    if (!s.empty()) (void)detail::table_upsert(grown, s.key(), s.payload_offset, s.blob_len);
  }
  slots_ = std::move(grown);
  capacity_log2_ = log2;
}

bool PsoPack::upsert_locked(Key128 key, u64 payload_offset, u64 blob_len) {
  ensure_capacity_locked(1);
  if (((count_ + 1) * 2ull) > slots_.size() && detail::table_find(slots_, key) == nullptr) {
    return false;
  }
  const bool inserted = detail::table_upsert(slots_, key, payload_offset, blob_len);
  if (inserted) ++count_;
  return inserted;
}

bool PsoPack::load_index(u64 pack_size) {
  auto mapped = MappedFile::open_read(folder_ / L"pso.idx");
  if (!mapped) return false;
  const std::span<const u8> bytes = mapped->bytes();
  if (bytes.size() < sizeof(IdxHeader)) return false;

  IdxHeader hdr{};
  std::memcpy(&hdr, bytes.data(), sizeof(hdr));
  if (hdr.magic != kIdxMagic || hdr.version != kFormatVersion) return false;
  if (hdr.capacity_log2 < kMinCapacityLog2 || hdr.capacity_log2 > kMaxCapacityLog2) return false;

  const u64 cap = u64{1} << hdr.capacity_log2;
  const u64 table_bytes = cap * sizeof(IdxSlot);
  if (bytes.size() != sizeof(IdxHeader) + table_bytes) return false;
  if (hdr.count * 2ull > cap) return false;
  if (hdr.indexed_pack_bytes < sizeof(PackHeader) || hdr.indexed_pack_bytes > pack_size ||
      (hdr.indexed_pack_bytes & 7ull) != 0) {
    return false;
  }

  const std::span<const u8> raw_slots = bytes.subspan(sizeof(IdxHeader));
  const Key128 digest = blake3_128(raw_slots);
  if (digest.lo != hdr.table_blake3_lo || digest.hi != hdr.table_blake3_hi) return false;

  std::vector<IdxSlot> loaded(static_cast<usize>(cap));
  std::memcpy(loaded.data(), raw_slots.data(), static_cast<usize>(table_bytes));

  u64 live = 0;
  for (const IdxSlot& s : loaded) {
    if (s.empty()) continue;
    ++live;
    if (s.payload_offset < sizeof(PackHeader) + sizeof(RecordHeader)) return false;
    if (((s.payload_offset - sizeof(RecordHeader)) & 7ull) != 0) return false;
    if (s.blob_len > hdr.indexed_pack_bytes || s.payload_offset > hdr.indexed_pack_bytes - s.blob_len) return false;
    // Representation invariant (Z3 FIX3): every non-empty slot must be the unique
    // linear-probing target of its key (no empty-slot gap in its probe chain and no duplicate key).
    if (detail::table_find(loaded, s.key()) != &s) return false;
  }
  if (live != hdr.count) return false;

  capacity_log2_ = hdr.capacity_log2;
  count_ = hdr.count;
  write_offset_ = hdr.indexed_pack_bytes;
  slots_ = std::move(loaded);
  return true;
}

void PsoPack::scan_pack_from(void* handle, u64 start_offset, u64 pack_size) {
  HANDLE file = static_cast<HANDLE>(handle);
  u64 cursor = start_offset;
  std::vector<u8> buf;
  while (cursor + sizeof(RecordHeader) <= pack_size) {
    RecordHeader rec{};
    if (!pread_exact(file, cursor, &rec, sizeof(rec))) break;
    if (rec.magic != kRecordMagic) break;
    const u64 stride = record_stride(rec.blob_len);
    if (rec.blob_len > (u64{1} << 30) || stride < sizeof(RecordHeader) || cursor > pack_size - stride) break;

    buf.resize(static_cast<usize>(rec.blob_len));
    if (rec.blob_len > 0 && !pread_exact(file, cursor + sizeof(RecordHeader), buf.data(), buf.size())) break;

    const Key128 digest = blake3_128(buf);
    if (digest.lo != rec.blake3_lo || digest.hi != rec.blake3_hi) break;

    (void)upsert_locked(Key128{rec.key_lo, rec.key_hi}, cursor + sizeof(RecordHeader), rec.blob_len);
    cursor += stride;
  }
  write_offset_ = cursor;
}

bool PsoPack::save_index_locked(u64 indexed_bytes) {
  if (write_file_ != nullptr && write_file_ != INVALID_HANDLE_VALUE) {
    (void)FlushFileBuffers(static_cast<HANDLE>(write_file_));
  }
  const usize table_bytes = slots_.size() * sizeof(IdxSlot);
  const std::span<const u8> slot_span(reinterpret_cast<const u8*>(slots_.data()), table_bytes);
  const Key128 digest = blake3_128(slot_span);

  IdxHeader hdr{};
  hdr.magic = kIdxMagic;
  hdr.version = kFormatVersion;
  hdr.capacity_log2 = capacity_log2_;
  hdr.count = count_;
  hdr.indexed_pack_bytes = indexed_bytes;
  hdr.table_blake3_lo = digest.lo;
  hdr.table_blake3_hi = digest.hi;

  std::vector<u8> out(sizeof(IdxHeader) + table_bytes);
  std::memcpy(out.data(), &hdr, sizeof(hdr));
  std::memcpy(out.data() + sizeof(hdr), slots_.data(), table_bytes);
  return write_file_atomic(folder_ / L"pso.idx", out).has_value();
}

bool PsoPack::contains(Key128 key) const noexcept {
  std::shared_lock lock(index_mu_);
  return detail::table_find(slots_, key) != nullptr;
}

ReadResult PsoPack::read(Key128 key) const {
  u64 payload_off = 0;
  u64 blob_len = 0;
  {
    std::shared_lock lock(index_mu_);
    const IdxSlot* slot = detail::table_find(slots_, key);
    if (slot == nullptr) return {ReadResult::Absent, nullptr};
    payload_off = slot->payload_offset;
    blob_len = slot->blob_len;
  }
  if (payload_off < sizeof(PackHeader) + sizeof(RecordHeader)) return {ReadResult::Damaged, nullptr};

  RecordHeader rec{};
  std::shared_ptr<std::vector<u8>> payload;
  const u64 rec_off = payload_off - sizeof(RecordHeader);
  // mapping_ is immutable from open() to ~PsoPack(), so copying from mapped_data_
  // needs no lock; entries appended or replaced in this run sit at >= mapped_size_
  // and take the stateless positional pread_exact path.
  if (mapped_data_ != nullptr && payload_off <= mapped_size_ && blob_len <= mapped_size_ - payload_off) {
    std::memcpy(&rec, mapped_data_ + rec_off, sizeof(rec));
    payload = std::make_shared<std::vector<u8>>(mapped_data_ + payload_off,
                                                mapped_data_ + payload_off + static_cast<usize>(blob_len));
  } else {
    HANDLE r = static_cast<HANDLE>(read_file_);
    if (r == nullptr || r == INVALID_HANDLE_VALUE) return {ReadResult::Damaged, nullptr};
    if (!pread_exact(r, rec_off, &rec, sizeof(rec))) return {ReadResult::Damaged, nullptr};
    payload = std::make_shared<std::vector<u8>>(static_cast<usize>(blob_len));
    if (blob_len > 0 && !pread_exact(r, payload_off, payload->data(), payload->size())) {
      return {ReadResult::Damaged, nullptr};
    }
  }

  if (rec.magic != kRecordMagic || rec.key_lo != key.lo || rec.key_hi != key.hi || rec.blob_len != blob_len) {
    return {ReadResult::Damaged, nullptr};
  }
  const Key128 digest = blake3_128(*payload);
  if (digest.lo != rec.blake3_lo || digest.hi != rec.blake3_hi) {
    return {ReadResult::Damaged, nullptr};
  }
  return {ReadResult::Has, std::move(payload)};
}

usize PsoPack::append_batch(std::span<const BatchItem> items, bool flush_idx, u64* bytes_written_out, bool* io_ok_out) {
  if (bytes_written_out != nullptr) *bytes_written_out = 0;
  if (io_ok_out != nullptr) *io_ok_out = true;
  if (items.empty()) {
    if (flush_idx) (void)flush_index();
    return 0;
  }

  std::lock_guard wlock(write_mu_);
  HANDLE w = static_cast<HANDLE>(write_file_);
  if (w == nullptr || w == INVALID_HANDLE_VALUE) {
    if (io_ok_out != nullptr) *io_ok_out = false;
    return 0;
  }

  struct Staged {
    Key128 key;
    u64 rel_payload_offset;
    u64 blob_len;
  };
  std::vector<Staged> staged;
  staged.reserve(items.size());
  write_buf_.clear();

  for (const BatchItem& item : items) {
    if (!item.replace && contains(item.key)) continue;
    // Skip duplicate non-replace keys inside the same batch.
    if (!item.replace) {
      const bool dup = std::ranges::any_of(staged, [&](const Staged& s) { return s.key == item.key; });
      if (dup) continue;
    }

    const Key128 digest = blake3_128(item.blob);
    RecordHeader rec{};
    rec.magic = kRecordMagic;
    rec.key_lo = item.key.lo;
    rec.key_hi = item.key.hi;
    rec.blob_len = item.blob.size();
    rec.blake3_lo = digest.lo;
    rec.blake3_hi = digest.hi;

    const u64 rec_start = write_buf_.size();
    const u64 stride = record_stride(item.blob.size());
    write_buf_.resize(static_cast<usize>(rec_start + stride), 0);
    std::memcpy(write_buf_.data() + rec_start, &rec, sizeof(rec));
    if (!item.blob.empty()) {
      std::memcpy(write_buf_.data() + rec_start + sizeof(rec), item.blob.data(), item.blob.size());
    }
    staged.push_back(Staged{item.key, rec_start + sizeof(rec), item.blob.size()});
  }

  if (staged.empty()) {
    if (flush_idx) (void)flush_index();
    return 0;
  }

  const u64 base_offset = write_offset_;
  if (!pwrite_all(w, base_offset, write_buf_.data(), write_buf_.size())) {
    if (io_ok_out != nullptr) *io_ok_out = false;
    return 0;
  }

  const u64 new_end = base_offset + write_buf_.size();
  write_offset_ = new_end;
  if (bytes_written_out != nullptr) *bytes_written_out = write_buf_.size();

  {
    std::unique_lock ilock(index_mu_);
    ensure_capacity_locked(staged.size());
    for (const Staged& s : staged) {
      (void)upsert_locked(s.key, base_offset + s.rel_payload_offset, s.blob_len);
    }
    unflushed_entries_ += staged.size();
    if (flush_idx || unflushed_entries_ >= kCheckpointBatch) {
      if (save_index_locked(new_end)) unflushed_entries_ = 0;
    }
  }
  return staged.size();
}

bool PsoPack::flush_index() {
  std::lock_guard wlock(write_mu_);
  std::unique_lock ilock(index_mu_);
  if (unflushed_entries_ == 0) return true;
  if (!save_index_locked(write_offset_)) return false;
  unflushed_entries_ = 0;
  return true;
}

u64 PsoPack::entry_count() const noexcept {
  std::shared_lock lock(index_mu_);
  return count_;
}

u64 PsoPack::pack_bytes() const noexcept {
  std::lock_guard wlock(write_mu_);
  return write_offset_;
}

}  // namespace larp::gpu::pso_pack
