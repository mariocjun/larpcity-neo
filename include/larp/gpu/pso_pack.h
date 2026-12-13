// LarpCity Neo: append-only memory-mapped pipeline blob archive (pso.pack +
// open-addressing pso.idx, design/ARCHITECTURE.md section 5.5 and
// design/PERF-ROADMAP.md item 7) plus single-flight PsoKey coalescing, gated
// behind LARP_NEO_PSO_PACK=1.
//
// Legacy loose blob files (00/..ff/) remain readable when already present on
// disk so existing caches never recompile from scratch.
#pragma once

#include <array>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/hash.h"
#include "larp/core/platform.h"

namespace larp::gpu::pso_pack {

inline constexpr std::array<u8, 8> kPackMagic = {'L', 'P', 'S', 'O', 'P', 'K', '0', '1'};
inline constexpr std::array<u8, 8> kRecordMagic = {'L', 'P', 'S', 'O', 'R', 'E', 'C', '1'};
inline constexpr std::array<u8, 8> kIdxMagic = {'L', 'P', 'S', 'O', 'I', 'D', 'X', '1'};

inline constexpr u32 kFormatVersion = 1;
inline constexpr u32 kMinCapacityLog2 = 10;  // 1,024 slots (32 KiB)
inline constexpr u32 kMaxCapacityLog2 = 24;  // 16,777,216 slots

struct PackHeader {
  std::array<u8, 8> magic = kPackMagic;
  u32 version = kFormatVersion;
  u32 flags = 0;
  u64 reserved0 = 0;
  u64 reserved1 = 0;
};

struct RecordHeader {
  std::array<u8, 8> magic = kRecordMagic;
  u64 key_lo = 0;
  u64 key_hi = 0;
  u64 blob_len = 0;
  u64 blake3_lo = 0;
  u64 blake3_hi = 0;
};

struct IdxHeader {
  std::array<u8, 8> magic = kIdxMagic;
  u32 version = kFormatVersion;
  u32 capacity_log2 = kMinCapacityLog2;
  u64 count = 0;
  u64 indexed_pack_bytes = 0;
  u64 table_blake3_lo = 0;
  u64 table_blake3_hi = 0;
  u64 reserved0 = 0;
  u64 reserved1 = 0;
};

// payload_offset == 0 marks an empty slot: every valid record begins at or
// after sizeof(PackHeader) (32), so its payload begins at >= 80 (> 0), even
// for Key128{0, 0} or an empty payload.
struct IdxSlot {
  u64 key_lo = 0;
  u64 key_hi = 0;
  u64 payload_offset = 0;
  u64 blob_len = 0;

  [[nodiscard]] constexpr bool empty() const noexcept { return payload_offset == 0; }
  [[nodiscard]] constexpr Key128 key() const noexcept { return {key_lo, key_hi}; }
};

[[nodiscard]] constexpr u64 align8(u64 n) noexcept {
  return n > (~u64{0} - 7ull) ? (~u64{0} & ~7ull) : ((n + 7ull) & ~7ull);
}

[[nodiscard]] constexpr u64 record_stride(u64 blob_len) noexcept {
  const u64 aligned = align8(blob_len);
  return aligned > (~u64{0} - sizeof(RecordHeader)) ? ~u64{0} : (sizeof(RecordHeader) + aligned);
}

[[nodiscard]] constexpr u64 slot_hash(Key128 k) noexcept {
  return mix64(k.lo ^ mix64(k.hi + 0x9e37'79b9'7f4a'7c15ull));
}

namespace detail {

// Pure open-addressing linear-probing lookup over a power-of-two slot span.
[[nodiscard]] constexpr const IdxSlot* table_find(std::span<const IdxSlot> slots, Key128 key) noexcept {
  if (slots.empty()) return nullptr;
  const usize mask = slots.size() - 1;
  usize idx = static_cast<usize>(slot_hash(key)) & mask;
  for (usize step = 0; step < slots.size(); ++step) {
    const IdxSlot& s = slots[idx];
    if (s.empty()) return nullptr;
    if (s.key_lo == key.lo && s.key_hi == key.hi) return &s;
    idx = (idx + 1) & mask;
  }
  return nullptr;
}

// Upserts (key -> payload_offset, blob_len) into a power-of-two slot span with
// at least one empty slot. Returns true if a new key was inserted, false if an
// existing key was updated in place.
constexpr bool table_upsert(std::span<IdxSlot> slots, Key128 key, u64 payload_offset, u64 blob_len) noexcept {
  const usize mask = slots.size() - 1;
  usize idx = static_cast<usize>(slot_hash(key)) & mask;
  for (usize step = 0; step < slots.size(); ++step) {
    IdxSlot& s = slots[idx];
    if (s.empty()) {
      s = IdxSlot{key.lo, key.hi, payload_offset, blob_len};
      return true;
    }
    if (s.key_lo == key.lo && s.key_hi == key.hi) {
      s.payload_offset = payload_offset;
      s.blob_len = blob_len;
      return false;
    }
    idx = (idx + 1) & mask;
  }
  return false;
}

static_assert(sizeof(PackHeader) == 32 && sizeof(RecordHeader) == 48);
static_assert(sizeof(IdxHeader) == 64 && sizeof(IdxSlot) == 32);
static_assert(std::is_trivially_copyable_v<PackHeader> && std::is_trivially_copyable_v<RecordHeader>);
static_assert(std::is_trivially_copyable_v<IdxHeader> && std::is_trivially_copyable_v<IdxSlot>);
static_assert(sizeof(PackHeader) + sizeof(RecordHeader) == 80);

consteval bool verify_pack_invariants() {
  // 8-byte alignment closure for all blob sizes mod 8.
  u64 off = sizeof(PackHeader);
  for (u64 len = 0; len < 33; ++len) {
    if ((off & 7ull) != 0) return false;
    off += record_stride(len);
  }
  if ((off & 7ull) != 0) return false;

  // Open-addressing upsert, zero-key safety, collision probing, and replace.
  std::array<IdxSlot, 8> table{};
  const Key128 k_zero{0, 0};
  const Key128 k_a{0x1111'2222'3333'4444ull, 0x5555'6666'7777'8888ull};
  const Key128 k_b{0x9999'aaaa'bbbb'ccccull, 0xdddd'eeee'ffff'0001ull};
  if (!table_upsert(table, k_zero, 80, 12)) return false;
  if (!table_upsert(table, k_a, 144, 4096)) return false;
  if (!table_upsert(table, k_b, 4288, 512)) return false;
  // Updating k_a in place must not count as a new key.
  if (table_upsert(table, k_a, 9600, 8192)) return false;

  const IdxSlot* f0 = table_find(table, k_zero);
  const IdxSlot* fa = table_find(table, k_a);
  const IdxSlot* fb = table_find(table, k_b);
  if (f0 == nullptr || f0->payload_offset != 80 || f0->blob_len != 12) return false;
  if (fa == nullptr || fa->payload_offset != 9600 || fa->blob_len != 8192) return false;
  if (fb == nullptr || fb->payload_offset != 4288 || fb->blob_len != 512) return false;
  if (table_find(table, Key128{42, 99}) != nullptr) return false;
  return true;
}
static_assert(verify_pack_invariants());

void reset() noexcept;

}  // namespace detail

// Whether LARP_NEO_PSO_PACK=1 is enabled.
[[nodiscard]] bool enabled();

struct ReadResult {
  enum Kind : u8 { Has, Absent, Damaged } kind = Absent;
  std::shared_ptr<const std::vector<u8>> blob;
};

struct BatchItem {
  Key128 key{};
  std::span<const u8> blob;
  bool replace = false;
};

class PsoPack {
 public:
  [[nodiscard]] static std::unique_ptr<PsoPack> open(const Path& folder);
  ~PsoPack();

  PsoPack(const PsoPack&) = delete;
  PsoPack& operator=(const PsoPack&) = delete;

  // Zero-syscall O(1) presence check in the open-addressed RAM index.
  [[nodiscard]] bool contains(Key128 key) const noexcept;

  // Reads and BLAKE3-verifies the cached blob for `key` (zero-copy from the
  // initial read-only mapping for blobs present at open, or positional read
  // for blobs appended during the current run).
  [[nodiscard]] ReadResult read(Key128 key) const;

  // Appends a batch of records in one sequential WriteFile and updates the
  // open-addressed index. Checkpoints pso.idx when `flush_idx` is true or
  // enough new entries have accumulated. Returns the number of entries written.
  usize append_batch(std::span<const BatchItem> items, bool flush_idx, u64* bytes_written_out = nullptr,
                     bool* io_ok_out = nullptr);

  // Checkpoints pso.idx atomically if dirty.
  bool flush_index();

  // Whether any legacy 00..ff loose-blob directory existed when opened.
  [[nodiscard]] bool has_legacy_dirs() const noexcept { return has_legacy_dirs_; }

  [[nodiscard]] u64 entry_count() const noexcept;
  [[nodiscard]] u64 pack_bytes() const noexcept;
  [[nodiscard]] u64 mapped_bytes() const noexcept { return mapped_size_; }

 private:
  PsoPack() = default;

  void ensure_capacity_locked(u64 extra);
  bool upsert_locked(Key128 key, u64 payload_offset, u64 blob_len);
  bool load_index(u64 pack_size);
  void scan_pack_from(void* handle, u64 start_offset, u64 pack_size);
  bool save_index_locked(u64 indexed_bytes);

  Path folder_;
  bool has_legacy_dirs_ = false;

  void* read_file_ = nullptr;
  void* mapping_ = nullptr;
  const u8* mapped_data_ = nullptr;
  u64 mapped_size_ = 0;

  mutable std::mutex write_mu_;
  void* write_file_ = nullptr;
  u64 write_offset_ = 0;
  std::vector<u8> write_buf_;

  mutable std::shared_mutex index_mu_;
  u32 capacity_log2_ = kMinCapacityLog2;
  u64 count_ = 0;
  u64 unflushed_entries_ = 0;
  std::vector<IdxSlot> slots_;
};

// Sharded single-flight table for concurrent uncached pipeline compilations of
// the same 128-bit PsoKey. Only the leader invokes the driver's uncached
// Create*PipelineState(nullptr); concurrent warmup followers pass over once
// the blob is published, and live followers instantiate from the leader's
// freshly extracted driver blob.
class SingleFlight {
 public:
  using BlobPtr = std::shared_ptr<const std::vector<u8>>;

  struct Slot {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    BlobPtr blob;
  };

  struct Ticket {
    bool leader = false;
    std::shared_ptr<Slot> slot;
  };

  [[nodiscard]] Ticket acquire(Key128 key) {
    Shard& shard = shards_[static_cast<usize>(slot_hash(key)) & (kShards - 1)];
    std::lock_guard lock(shard.mu);
    for (const auto& entry : shard.inflight) {
      if (entry.first == key) return {false, entry.second};
    }
    auto slot = std::make_shared<Slot>();
    shard.inflight.emplace_back(key, slot);
    return {true, std::move(slot)};
  }

  void finish(Key128 key, const std::shared_ptr<Slot>& slot, BlobPtr blob) noexcept {
    {
      Shard& shard = shards_[static_cast<usize>(slot_hash(key)) & (kShards - 1)];
      std::lock_guard lock(shard.mu);
      std::erase_if(shard.inflight, [&](const auto& e) { return e.first == key && e.second == slot; });
    }
    {
      std::lock_guard lock(slot->mu);
      slot->blob = std::move(blob);
      slot->done = true;
    }
    slot->cv.notify_all();
  }

  [[nodiscard]] static BlobPtr wait(const std::shared_ptr<Slot>& slot) {
    std::unique_lock lock(slot->mu);
    slot->cv.wait(lock, [&] { return slot->done; });
    return slot->blob;
  }

 private:
  static constexpr usize kShards = 64;
  struct Shard {
    std::mutex mu;
    std::vector<std::pair<Key128, std::shared_ptr<Slot>>> inflight;
  };
  std::array<Shard, kShards> shards_{};
};

}  // namespace larp::gpu::pso_pack
