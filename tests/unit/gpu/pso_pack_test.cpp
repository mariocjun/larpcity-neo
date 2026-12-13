#include "larp/gpu/pso_pack.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <latch>
#include <map>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/core/hash.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/pipeline_parts.h"

using namespace larp;
namespace pack = larp::gpu::pso_pack;
namespace blobs = larp::gpu::pipeline::blobs;
namespace neo = larp::gpu::neo;
using Hresult = std::remove_cv_t<decltype(blobs::kAbort)>;

namespace {

struct TempDir {
  Path path;
  explicit TempDir(std::string_view tag) {
    static std::atomic<u64> seq{0};
    const u64 id = seq.fetch_add(1, std::memory_order_relaxed);
    const std::string leaf =
        "larp_pso_pack_" + std::string(tag) + "_" + std::to_string(GetCurrentProcessId()) + "_" + std::to_string(id);
    path = std::filesystem::temp_directory_path() / leaf;
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    std::filesystem::create_directories(path, ec);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

std::map<std::string, std::string, std::less<>> g_test_env;

struct ScopedNeoEnv {
  neo::NeoCalls saved = neo::neo_calls();

  explicit ScopedNeoEnv(bool pack_on) {
    g_test_env.clear();
    g_test_env["LARP_NEO_PSO_PACK"] = pack_on ? "1" : "0";
    neo::set_neo_calls(neo::NeoCalls{
        [](std::string_view name) -> std::optional<std::string> {
          const auto it = g_test_env.find(name);
          return it == g_test_env.end() ? std::nullopt : std::optional<std::string>(it->second);
        },
        [](Level, std::string_view, std::string_view) {}});
    blobs::detail::reset();
  }
  ~ScopedNeoEnv() {
    g_test_env.clear();
    neo::set_neo_calls(saved);
    blobs::detail::reset();
  }
};

Key128 make_key(u64 i) noexcept { return Key128{mix64(i + 0x1000ull), mix64((i << 1) ^ 0xbad5eedull)}; }

std::string hex_key(Key128 k) {
  const auto chars = to_hex(k);
  return std::string(chars.data(), chars.size());
}

std::vector<u8> make_blob(u64 seed, usize len) {
  std::vector<u8> out(len);
  u64 s = mix64(seed ^ 0x55aa'55aa'1234'5678ull);
  for (usize i = 0; i < len; ++i) {
    if ((i & 7u) == 0) s = mix64(s + i);
    out[i] = static_cast<u8>((s >> ((i & 7u) * 8)) & 0xffu);
  }
  return out;
}

double median_of(std::vector<double> v) {
  std::ranges::sort(v);
  const usize n = v.size();
  return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double iqr_of(std::vector<double> v) {
  std::ranges::sort(v);
  const usize n = v.size();
  return v[(3 * n) / 4] - v[n / 4];
}

}  // namespace

TEST(gpu_pso_pack_roundtrip_replace_and_zero_key) {
  TempDir dir("roundtrip");
  constexpr usize kCount = 1500;  // Crosses 1024 -> 2048 -> 4096 index growth.

  {
    auto p = pack::PsoPack::open(dir.path);
    REQUIRE(p != nullptr);
    CHECK(!p->has_legacy_dirs());

    const std::vector<u8> zero_blob = make_blob(0, 37);
    const pack::BatchItem zero_item{Key128{0, 0}, zero_blob, false};
    CHECK(p->append_batch(std::span(&zero_item, 1), false) == 1);
    CHECK(p->contains(Key128{0, 0}));

    std::vector<std::vector<u8>> payloads(kCount);
    std::vector<pack::BatchItem> batch;
    batch.reserve(kCount);
    for (usize i = 0; i < kCount; ++i) {
      payloads[i] = make_blob(i + 1, 64 + (i % 113));
      batch.push_back(pack::BatchItem{make_key(i), payloads[i], false});
    }
    CHECK(p->append_batch(batch, true) == kCount);
    CHECK(p->entry_count() == kCount + 1);

    // Non-replace duplicate must be ignored; replace=true must update in place.
    const std::vector<u8> alt = make_blob(999'999, 512);
    const pack::BatchItem keep_old{make_key(7), alt, false};
    CHECK(p->append_batch(std::span(&keep_old, 1), false) == 0);
    const auto r_old = p->read(make_key(7));
    REQUIRE(r_old.kind == pack::ReadResult::Has && r_old.blob != nullptr);
    CHECK(*r_old.blob == payloads[7]);

    const pack::BatchItem do_replace{make_key(7), alt, true};
    CHECK(p->append_batch(std::span(&do_replace, 1), true) == 1);
    CHECK(p->entry_count() == kCount + 1);
    const auto r_new = p->read(make_key(7));
    REQUIRE(r_new.kind == pack::ReadResult::Has && r_new.blob != nullptr);
    CHECK(*r_new.blob == alt);
  }

  // Reopen from persisted pso.idx + read-only mmap view.
  auto reopened = pack::PsoPack::open(dir.path);
  REQUIRE(reopened != nullptr);
  CHECK(reopened->entry_count() == kCount + 1);
  CHECK(reopened->mapped_bytes() == reopened->pack_bytes());
  CHECK(reopened->contains(Key128{0, 0}));
  CHECK(!reopened->contains(make_key(kCount + 500)));

  const auto z = reopened->read(Key128{0, 0});
  REQUIRE(z.kind == pack::ReadResult::Has && z.blob != nullptr);
  CHECK(*z.blob == make_blob(0, 37));

  const auto r7 = reopened->read(make_key(7));
  REQUIRE(r7.kind == pack::ReadResult::Has && r7.blob != nullptr);
  CHECK(*r7.blob == make_blob(999'999, 512));

  for (usize i : {usize{0}, usize{1}, usize{511}, usize{1024}, kCount - 1}) {
    const auto r = reopened->read(make_key(i));
    REQUIRE(r.kind == pack::ReadResult::Has && r.blob != nullptr);
    CHECK(*r.blob == make_blob(i + 1, 64 + (i % 113)));
  }
}

TEST(gpu_pso_pack_heals_missing_idx_and_torn_crash_tail) {
  TempDir dir("crash_heal");
  u64 clean_bytes = 0;

  // Run 1: write 64 entries (including a replacement on key 3).
  {
    auto p = pack::PsoPack::open(dir.path);
    REQUIRE(p != nullptr);
    std::vector<std::vector<u8>> blobs_buf(64);
    std::vector<pack::BatchItem> items;
    for (usize i = 0; i < 64; ++i) {
      blobs_buf[i] = make_blob(100 + i, 128 + i * 3);
      items.push_back(pack::BatchItem{make_key(i), blobs_buf[i], false});
    }
    CHECK(p->append_batch(items, false) == 64);
    const std::vector<u8> replaced3 = make_blob(7777, 300);
    const pack::BatchItem rep{make_key(3), replaced3, true};
    CHECK(p->append_batch(std::span(&rep, 1), true) == 1);
    clean_bytes = p->pack_bytes();
  }

  // Simulate mid-write crash: delete pso.idx and append 23 torn bytes to pso.pack.
  std::error_code ec;
  std::filesystem::remove(dir.path / L"pso.idx", ec);
  {
    const Path pack_file = dir.path / L"pso.pack";
    HANDLE f = CreateFileW(pack_file.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    REQUIRE(f != INVALID_HANDLE_VALUE);
    const std::array<u8, 23> torn = {'L', 'P', 'S', 'O', 'R', 'E', 'C', '1', 1, 2, 3, 4, 5, 6, 7, 8, 9};
    DWORD wrote = 0;
    REQUIRE(WriteFile(f, torn.data(), static_cast<DWORD>(torn.size()), &wrote, nullptr) != 0);
    CloseHandle(f);
  }

  // Run 2: reopen must scan pso.pack, truncate the 23 torn bytes back to clean_bytes,
  // preserve replaced key 3, and cleanly append 16 new entries right after clean_bytes.
  {
    auto p2 = pack::PsoPack::open(dir.path);
    REQUIRE(p2 != nullptr);
    CHECK(p2->pack_bytes() == clean_bytes);
    CHECK(p2->entry_count() == 64);
    const auto r3 = p2->read(make_key(3));
    REQUIRE(r3.kind == pack::ReadResult::Has && r3.blob != nullptr);
    CHECK(*r3.blob == make_blob(7777, 300));

    std::vector<std::vector<u8>> tail_buf(16);
    std::vector<pack::BatchItem> more;
    for (usize i = 0; i < 16; ++i) {
      tail_buf[i] = make_blob(500 + i, 95 + i);
      more.push_back(pack::BatchItem{make_key(64 + i), tail_buf[i], false});
    }
    CHECK(p2->append_batch(more, true) == 16);
    CHECK(p2->entry_count() == 80);
  }

  // Run 3: delete pso.idx once more to verify full scan across Run 1 + Run 2 boundary.
  std::filesystem::remove(dir.path / L"pso.idx", ec);
  auto p3 = pack::PsoPack::open(dir.path);
  REQUIRE(p3 != nullptr);
  CHECK(p3->entry_count() == 80);
  for (usize i = 0; i < 80; ++i) {
    const auto r = p3->read(make_key(i));
    REQUIRE(r.kind == pack::ReadResult::Has && r.blob != nullptr);
    if (i == 3)
      CHECK(*r.blob == make_blob(7777, 300));
    else if (i < 64)
      CHECK(*r.blob == make_blob(100 + i, 128 + i * 3));
    else
      CHECK(*r.blob == make_blob(500 + (i - 64), 95 + (i - 64)));
  }
}

TEST(gpu_pso_pack_detects_corrupted_payload_bytes) {
  TempDir dir("corrupt");
  const Key128 k = make_key(42);
  {
    auto p = pack::PsoPack::open(dir.path);
    REQUIRE(p != nullptr);
    const std::vector<u8> payload = make_blob(42, 256);
    const pack::BatchItem item{k, payload, false};
    CHECK(p->append_batch(std::span(&item, 1), true) == 1);
  }
  {
    const Path pack_file = dir.path / L"pso.pack";
    HANDLE f = CreateFileW(pack_file.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    REQUIRE(f != INVALID_HANDLE_VALUE);
    u8 byte = 0;
    OVERLAPPED ov{};
    ov.Offset = 96;  // Inside first record's payload (payload starts at offset 80).
    DWORD n = 0;
    REQUIRE(ReadFile(f, &byte, 1, &n, &ov) != 0 && n == 1);
    byte ^= 0x5au;
    REQUIRE(WriteFile(f, &byte, 1, &n, &ov) != 0 && n == 1);
    CloseHandle(f);
  }
  auto p = pack::PsoPack::open(dir.path);
  REQUIRE(p != nullptr);
  CHECK(p->contains(k));
  const auto res = p->read(k);
  CHECK(res.kind == pack::ReadResult::Damaged);
}

TEST(gpu_pso_pack_rejects_broken_probe_chain_in_idx_even_with_valid_blake3_and_rebuilds) {
  TempDir dir("broken_probe");
  const Key128 k = make_key(77);
  const std::vector<u8> payload = make_blob(77, 192);
  u64 pack_end = 0;
  {
    auto p = pack::PsoPack::open(dir.path);
    REQUIRE(p != nullptr);
    const pack::BatchItem item{k, payload, false};
    CHECK(p->append_batch(std::span(&item, 1), true) == 1);
    pack_end = p->pack_bytes();
  }
  // Craft Z3 witness BUG3: place `k` one slot AFTER an empty home bucket (broken probe chain),
  // with count==1, valid payload_offset, and a freshly computed valid BLAKE3 digest!
  {
    constexpr u32 kLog2 = pack::kMinCapacityLog2;
    constexpr usize kCap = usize{1} << kLog2;
    std::vector<pack::IdxSlot> bad_slots(kCap);
    const usize home = static_cast<usize>(pack::slot_hash(k)) & (kCap - 1);
    const usize displaced = (home + 2) & (kCap - 1);  // home is empty -> broken linear-probe chain!
    bad_slots[displaced] = pack::IdxSlot{k.lo, k.hi, 80, payload.size()};
    const std::span<const u8> raw_slots(reinterpret_cast<const u8*>(bad_slots.data()),
                                        bad_slots.size() * sizeof(pack::IdxSlot));
    const Key128 digest = blake3_128(raw_slots);
    pack::IdxHeader hdr{};
    hdr.capacity_log2 = kLog2;
    hdr.count = 1;
    hdr.indexed_pack_bytes = pack_end;
    hdr.table_blake3_lo = digest.lo;
    hdr.table_blake3_hi = digest.hi;

    std::vector<u8> raw_idx(sizeof(hdr) + raw_slots.size());
    std::memcpy(raw_idx.data(), &hdr, sizeof(hdr));
    std::memcpy(raw_idx.data() + sizeof(hdr), raw_slots.data(), raw_slots.size());
    REQUIRE(write_file_atomic(dir.path / L"pso.idx", raw_idx).has_value());
  }
  // Reopen MUST detect the broken probe-chain representation invariant, rebuild from pso.pack,
  // and find `k` cleanly via O(1) contains() and read()!
  auto p2 = pack::PsoPack::open(dir.path);
  REQUIRE(p2 != nullptr);
  CHECK(p2->entry_count() == 1);
  CHECK(p2->contains(k));
  const auto r = p2->read(k);
  REQUIRE(r.kind == pack::ReadResult::Has && r.blob != nullptr);
  CHECK(*r.blob == payload);
}

TEST(gpu_pso_pack_store_keeps_legacy_loose_blobs_readable_and_coalesces_single_flight) {
  TempDir dir("store_sf");
  blobs::detail::Scope scope;
  scope.native = false;  // Uses dir.path / "blobs" deterministically.

  const std::string legacy_name = hex_key(make_key(1));
  const std::vector<u8> legacy_payload = make_blob(111, 512);

  // Step 1: write one legacy loose file (00/..ff/) with LARP_NEO_PSO_PACK=0.
  {
    ScopedNeoEnv off(false);
    auto store = blobs::detail::make_store(dir.path, scope, 64ull << 20);
    void* out = nullptr;
    int fake_obj = 7;
    const Hresult hr = blobs::detail::pipeline_in(
        store.get(), legacy_name, "graphics",
        [&](const std::vector<u8>* cached, void** pso) -> Hresult {
          CHECK(cached == nullptr);
          *pso = &fake_obj;
          return 0;
        },
        [&](void*, std::shared_ptr<const std::vector<u8>>* blob) -> Hresult {
          *blob = std::make_shared<const std::vector<u8>>(legacy_payload);
          return 0;
        },
        &out);
    REQUIRE(hr == 0 && out == &fake_obj);
    blobs::end();
  }

  // Step 2: reopen the same cache folder with LARP_NEO_PSO_PACK=1.
  {
    ScopedNeoEnv on(true);
    auto store = blobs::detail::make_store(dir.path, scope, 64ull << 20);
    CHECK(blobs::detail::store_on_disk(*store, legacy_name));

    bool got_legacy_blob = false;
    void* out = nullptr;
    int fake_obj = 9;
    const Hresult hr = blobs::detail::pipeline_in(
        store.get(), legacy_name, "graphics",
        [&](const std::vector<u8>* cached, void** pso) -> Hresult {
          if (cached != nullptr && *cached == legacy_payload) got_legacy_blob = true;
          *pso = &fake_obj;
          return 0;
        },
        [&](void*, std::shared_ptr<const std::vector<u8>>*) -> Hresult { return -1; }, &out);
    REQUIRE(hr == 0 && got_legacy_blob);

    // Step 3: 8 concurrent threads hit a brand-new PsoKey simultaneously (4 live + 4 warming).
    const std::string shared_name = hex_key(make_key(2));
    const std::vector<u8> shared_payload = make_blob(222, 1024);
    std::atomic<u32> uncached_compiles{0};
    std::atomic<u32> cached_loads{0};
    std::atomic<u32> warm_passed{0};
    std::latch ready(8);

    std::vector<std::thread> workers;
    for (int t = 0; t < 8; ++t) {
      const bool warming_worker = (t >= 4);
      workers.emplace_back([&, t, warming_worker] {
        int local_pso = 100 + t;
        ready.arrive_and_wait();
        if (warming_worker) {
          const auto [res, passed] = blobs::unless_on_disk(true, [&] {
            void* p = nullptr;
            return blobs::detail::pipeline_in(
                store.get(), shared_name, "graphics",
                [&](const std::vector<u8>* cached, void** pso) -> Hresult {
                  if (cached == nullptr) {
                    uncached_compiles.fetch_add(1, std::memory_order_relaxed);
                    Sleep(20);
                  } else {
                    cached_loads.fetch_add(1, std::memory_order_relaxed);
                  }
                  *pso = &local_pso;
                  return 0;
                },
                [&](void*, std::shared_ptr<const std::vector<u8>>* blob) -> Hresult {
                  *blob = std::make_shared<const std::vector<u8>>(shared_payload);
                  return 0;
                },
                &p);
          });
          (void)res;
          if (passed) warm_passed.fetch_add(1, std::memory_order_relaxed);
        } else {
          void* p = nullptr;
          const Hresult r = blobs::detail::pipeline_in(
              store.get(), shared_name, "graphics",
              [&](const std::vector<u8>* cached, void** pso) -> Hresult {
                if (cached == nullptr) {
                  uncached_compiles.fetch_add(1, std::memory_order_relaxed);
                  Sleep(20);
                } else {
                  CHECK(*cached == shared_payload);
                  cached_loads.fetch_add(1, std::memory_order_relaxed);
                }
                *pso = &local_pso;
                return 0;
              },
              [&](void*, std::shared_ptr<const std::vector<u8>>* blob) -> Hresult {
                *blob = std::make_shared<const std::vector<u8>>(shared_payload);
                return 0;
              },
              &p);
          CHECK(r == 0 && p == &local_pso);
        }
      });
    }
    for (auto& th : workers) th.join();

    // Exactly 1 thread ran uncached compilation; the remaining 7 either passed
    // over (if warming) or loaded directly from the leader's published blob!
    CHECK(uncached_compiles.load() == 1);
    CHECK(cached_loads.load() + warm_passed.load() == 7);
    blobs::end();
  }
}

TEST(gpu_pso_pack_abba_7x_ntfs_loose_vs_mmapped_pack_benchmark) {
  constexpr usize kBlobs = 192;
  constexpr usize kBlobBytes = 8192;
  constexpr int kBlocks = 7;

  std::vector<Key128> keys(kBlobs * 2);
  std::vector<std::string> hex_keys(kBlobs * 2);
  std::vector<std::vector<u8>> blobs_data(kBlobs);
  for (usize i = 0; i < kBlobs * 2; ++i) {
    keys[i] = make_key(10'000 + i);
    hex_keys[i] = hex_key(keys[i]);
    if (i < kBlobs) blobs_data[i] = make_blob(90'000 + i, kBlobBytes);
  }

  struct Metrics {
    double write_bulk_ms = 0;
    double write_trickle_ms = 0;
    double on_disk_us = 0;
    double read_ms = 0;
  };

  const auto run_legacy = [&](usize salt) -> Metrics {
    TempDir dir("abba_legacy_" + std::to_string(salt));
    using Clock = std::chrono::steady_clock;

    // Legacy 00..ff loose files: 1 temp file + write header + write blob + atomic rename per PSO.
    const auto t0 = Clock::now();
    for (usize i = 0; i < kBlobs; ++i) {
      const std::string_view name = hex_keys[i];
      const Path sub = dir.path / name.substr(0, 2);
      std::error_code ec;
      std::filesystem::create_directories(sub, ec);
      const Path dst = sub / name.substr(2);
      const Path tmp = sub / L"w.tmp";
      const auto head = blobs::header(blobs_data[i]);
      HANDLE f = CreateFileW(tmp.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
      CHECK(f != INVALID_HANDLE_VALUE);
      DWORD w1 = 0, w2 = 0;
      CHECK(WriteFile(f, head.data(), static_cast<DWORD>(head.size()), &w1, nullptr) != 0);
      CHECK(WriteFile(f, blobs_data[i].data(), static_cast<DWORD>(blobs_data[i].size()), &w2, nullptr) != 0);
      CloseHandle(f);
      CHECK(MoveFileExW(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING) != 0);
    }
    const double write_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    // Presence check (kBlobs hits + kBlobs misses).
    const auto t1 = Clock::now();
    usize hits = 0;
    for (usize i = 0; i < kBlobs * 2; ++i) {
      const std::string_view name = hex_keys[i];
      const Path p = dir.path / name.substr(0, 2) / name.substr(2);
      std::error_code ec;
      if (std::filesystem::is_regular_file(p, ec) && !ec && std::filesystem::file_size(p, ec) > blobs::kHeader) ++hits;
    }
    const double on_disk_us = std::chrono::duration<double, std::micro>(Clock::now() - t1).count();
    CHECK(hits == kBlobs);

    // Warm read + BLAKE3 verification.
    const auto t2 = Clock::now();
    std::vector<u8> buf;
    for (usize i = 0; i < kBlobs; ++i) {
      const std::string_view name = hex_keys[i];
      const Path p = dir.path / name.substr(0, 2) / name.substr(2);
      HANDLE f = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                             nullptr);
      CHECK(f != INVALID_HANDLE_VALUE);
      LARGE_INTEGER sz{};
      CHECK(GetFileSizeEx(f, &sz) != 0);
      buf.resize(static_cast<usize>(sz.QuadPart));
      DWORD got = 0;
      CHECK(ReadFile(f, buf.data(), static_cast<DWORD>(buf.size()), &got, nullptr) != 0);
      CloseHandle(f);
      const auto rest = std::span<const u8>(buf).subspan(blobs::kHeader);
      CHECK(std::memcmp(buf.data() + 16, blake3_256(rest).data(), 16) == 0);
      if (i == 0 || i == kBlobs - 1) CHECK(std::ranges::equal(rest, blobs_data[i]));
    }
    const double read_ms = std::chrono::duration<double, std::milli>(Clock::now() - t2).count();
    return {write_ms, write_ms, on_disk_us, read_ms};
  };

  const auto run_pack = [&](usize salt) -> Metrics {
    TempDir dir("abba_pack_" + std::to_string(salt));
    TempDir dir_trickle("abba_pack_trickle_" + std::to_string(salt));
    using Clock = std::chrono::steady_clock;

    std::vector<pack::BatchItem> items;
    items.reserve(kBlobs);
    for (usize i = 0; i < kBlobs; ++i) items.push_back(pack::BatchItem{keys[i], blobs_data[i], false});

    const auto t0 = Clock::now();
    {
      auto p = pack::PsoPack::open(dir.path);
      CHECK(p != nullptr);
      CHECK(p->append_batch(items, true) == kBlobs);
    }
    const double write_bulk_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    // Trickle leg (batch=1, flush_idx=false per PSO + 1 flush_index at end, matching writer loop).
    const auto t_tr = Clock::now();
    {
      auto p_tr = pack::PsoPack::open(dir_trickle.path);
      CHECK(p_tr != nullptr);
      for (usize i = 0; i < kBlobs; ++i) {
        CHECK(p_tr->append_batch(std::span(&items[i], 1), false) == 1);
      }
      CHECK(p_tr->flush_index());
      CHECK(p_tr->entry_count() == kBlobs);
    }
    const double write_trickle_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_tr).count();

    auto warm = pack::PsoPack::open(dir.path);
    CHECK(warm != nullptr);
    CHECK(warm->entry_count() == kBlobs);

    const auto t1 = Clock::now();
    usize hits = 0;
    for (usize i = 0; i < kBlobs * 2; ++i) {
      if (warm->contains(keys[i])) ++hits;
    }
    const double on_disk_us = std::chrono::duration<double, std::micro>(Clock::now() - t1).count();
    CHECK(hits == kBlobs);

    const auto t2 = Clock::now();
    for (usize i = 0; i < kBlobs; ++i) {
      const auto r = warm->read(keys[i]);
      CHECK(r.kind == pack::ReadResult::Has && r.blob != nullptr);
      if (i == 0 || i == kBlobs - 1) CHECK(*r.blob == blobs_data[i]);
    }
    const double read_ms = std::chrono::duration<double, std::milli>(Clock::now() - t2).count();
    return {write_bulk_ms, write_trickle_ms, on_disk_us, read_ms};
  };

  // Warm-up run (unscored) to prime OS filesystem allocator paths equally.
  (void)run_legacy(9990);
  (void)run_pack(9991);

  std::vector<double> w_a, wb_b, wt_b, d_a, d_b, r_a, r_b;
  for (int b = 0; b < kBlocks; ++b) {
    const Metrics a1 = run_legacy(b * 4 + 0);
    const Metrics b1 = run_pack(b * 4 + 1);
    const Metrics b2 = run_pack(b * 4 + 2);
    const Metrics a2 = run_legacy(b * 4 + 3);
    w_a.push_back(0.5 * (a1.write_bulk_ms + a2.write_bulk_ms));
    wb_b.push_back(0.5 * (b1.write_bulk_ms + b2.write_bulk_ms));
    wt_b.push_back(0.5 * (b1.write_trickle_ms + b2.write_trickle_ms));
    d_a.push_back(0.5 * (a1.on_disk_us + a2.on_disk_us));
    d_b.push_back(0.5 * (b1.on_disk_us + b2.on_disk_us));
    r_a.push_back(0.5 * (a1.read_ms + a2.read_ms));
    r_b.push_back(0.5 * (b1.read_ms + b2.read_ms));
  }

  std::printf("  [abba-pso-pack 7x, %zu x %zuB] bulk_write_ms:    A(loose)=%.2f (IQR=%.2f) vs B(pack)=%.2f (IQR=%.2f) [%.1fx]\n",
              kBlobs, kBlobBytes, median_of(w_a), iqr_of(w_a), median_of(wb_b), iqr_of(wb_b),
              median_of(w_a) / (std::max)(0.001, median_of(wb_b)));
  std::printf("  [abba-pso-pack 7x, %zu x %zuB] trickle_write_ms: A(loose)=%.2f (IQR=%.2f) vs B(pack)=%.2f (IQR=%.2f) [%.1fx]\n",
              kBlobs, kBlobBytes, median_of(w_a), iqr_of(w_a), median_of(wt_b), iqr_of(wt_b),
              median_of(w_a) / (std::max)(0.001, median_of(wt_b)));
  std::printf("  [abba-pso-pack 7x, %zu checks] on_disk_us:       A(loose)=%.2f (IQR=%.2f) vs B(pack)=%.2f (IQR=%.2f) [%.1fx]\n",
              kBlobs * 2, median_of(d_a), iqr_of(d_a), median_of(d_b), iqr_of(d_b),
              median_of(d_a) / (std::max)(0.001, median_of(d_b)));
  std::printf("  [abba-pso-pack 7x, %zu x %zuB] read_ms:          A(loose)=%.2f (IQR=%.2f) vs B(pack)=%.2f (IQR=%.2f) [%.1fx]\n",
              kBlobs, kBlobBytes, median_of(r_a), iqr_of(r_a), median_of(r_b), iqr_of(r_b),
              median_of(r_a) / (std::max)(0.001, median_of(r_b)));

  CHECK(wb_b.size() == kBlocks && wt_b.size() == kBlocks && d_b.size() == kBlocks && r_b.size() == kBlocks);
}
