// Unit tests and 7x ABBA Zipf + streaming-scan benchmark for larp::gpu::S3Fifo.
#include "larp/gpu/s3fifo.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <thread>
#include <vector>

#include "check.h"

using namespace larp;
using larp::gpu::S3Fifo;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

struct MipKey {
  u32 path = 0;
  u32 index = 0;
  u32 first = 0;
  friend constexpr bool operator==(const MipKey&, const MipKey&) = default;
  friend constexpr auto operator<=>(const MipKey&, const MipKey&) = default;
};
static_assert(std::has_unique_object_representations_v<MipKey>);
static_assert(S3Fifo<MipKey>::kMaxGhostCapacity <= 16384);
static_assert(S3Fifo<MipKey>::kWindow == 8);
static_assert(S3Fifo<MipKey>::kMaxFreq == 3);
static_assert(S3Fifo<MipKey>::higher_evict_score(16ULL << 20, 0, 256ULL << 10, 2));
static_assert(!S3Fifo<MipKey>::higher_evict_score(256ULL << 10, 0, 256ULL << 10, 0));
static_assert(S3Fifo<MipKey>::higher_evict_score(~u64{0}, 3, ~u64{0} - 4, 3));

constexpr u64 kib(u64 n) noexcept { return n << 10; }
constexpr u64 mib(u64 n) noexcept { return n << 20; }

struct TraceOp {
  MipKey key{};
  u64 bytes = 0;
};

struct PolicyStats {
  u64 hit_ops = 0;
  u64 hit_bytes = 0;
  u64 total_bytes_asked = 0;
  u64 resident_bytes = 0;
};

// Baseline oracle matching Store's legacy kept map (std::map<MipKey, Entry> + std::map<u64, MipKey>).
PolicyStats run_legacy_map(const std::vector<TraceOp>& trace, u64 budget) {
  struct LegacyEntry {
    u64 since = 0;
    u64 bytes = 0;
  };
  std::map<MipKey, LegacyEntry> by_name;
  std::map<u64, MipKey> kept;
  u64 tick = 0;
  u64 kept_bytes = 0;
  PolicyStats out;

  for (const TraceOp& op : trace) {
    out.total_bytes_asked += op.bytes;
    const auto it = by_name.find(op.key);
    if (it != by_name.end()) {
      out.hit_ops += 1;
      out.hit_bytes += op.bytes;
      kept.erase(it->second.since);
      tick += 1;
      it->second.since = tick;
      kept[tick] = op.key;
      continue;
    }
    tick += 1;
    by_name[op.key] = LegacyEntry{tick, op.bytes};
    kept[tick] = op.key;
    kept_bytes += op.bytes;
    while (kept_bytes > budget && !kept.empty()) {
      const MipKey victim = kept.begin()->second;
      kept.erase(kept.begin());
      const auto vit = by_name.find(victim);
      if (vit != by_name.end()) {
        kept_bytes = kept_bytes > vit->second.bytes ? kept_bytes - vit->second.bytes : 0;
        by_name.erase(vit);
      }
    }
  }
  out.resident_bytes = kept_bytes;
  return out;
}

PolicyStats run_s3fifo(const std::vector<TraceOp>& trace, u64 budget) {
  S3Fifo<MipKey> cache;
  PolicyStats out;

  for (const TraceOp& op : trace) {
    out.total_bytes_asked += op.bytes;
    if (cache.touch(op.key)) {
      out.hit_ops += 1;
      out.hit_bytes += op.bytes;
      continue;
    }
    cache.insert_kept(op.key, op.bytes);
    while (cache.total_bytes() > budget) {
      if (!cache.evict_one(budget).has_value()) break;
    }
  }
  out.resident_bytes = cache.total_bytes();
  return out;
}

f64 quantile_sorted(const std::vector<f64>& sorted, f64 q) {
  if (sorted.empty()) return 0.0;
  const f64 pos = q * static_cast<f64>(sorted.size() - 1);
  const usize lo = static_cast<usize>(pos);
  const usize hi = std::min(lo + 1, sorted.size() - 1);
  const f64 frac = pos - static_cast<f64>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

}  // namespace

TEST(gpu_s3fifo_two_bit_frequency_saturates_without_moving_queue_nodes) {
  S3Fifo<MipKey> cache;
  const MipKey a{1, 10, 0};
  const MipKey b{1, 11, 0};
  const MipKey c{1, 12, 0};
  const MipKey missing{9, 99, 0};

  CK(!cache.touch(missing));
  cache.insert_kept(a, mib(2));
  cache.insert_kept(b, mib(2));
  cache.insert_kept(c, mib(2));

  CK(cache.in_small(a) && cache.in_small(b) && cache.in_small(c));
  CK(cache.frequency(a) == u8{0});
  CK(cache.touch(a) && cache.frequency(a) == u8{1});
  CK(cache.touch(a) && cache.frequency(a) == u8{2});
  CK(cache.touch(a) && cache.frequency(a) == u8{3});
  CK(cache.touch(a) && cache.frequency(a) == u8{3});
  CK(cache.touch(a) && cache.frequency(a) == u8{3});

  // `a` remained at Small's tail despite 5 touches (zero queue movement):
  // evict_one pops `a` from Small first, promotes `a` to Main with freq reset
  // to 0, and then evicts `b` (the next oldest in Small, freq == 0) to Ghost.
  const std::optional<MipKey> victim = cache.evict_one(mib(20));
  REQUIRE(victim.has_value());
  CK(*victim == b);
  CK(cache.in_main(a) && cache.frequency(a) == u8{0});
  CK(!cache.contains(b) && cache.in_ghost(b));
  CK(cache.in_small(c));
}

TEST(gpu_s3fifo_concurrent_touch_saturates_safely) {
  S3Fifo<u32> cache;
  for (u32 k = 0; k < 64; ++k) cache.insert_kept(k, kib(64));

  std::array<std::thread, 4> workers;
  for (usize t = 0; t < workers.size(); ++t) {
    workers[t] = std::thread([&cache, t] {
      for (u32 step = 0; step < 4000; ++step) {
        const u32 key = static_cast<u32>((step + t * 7) & 63);
        (void)cache.touch(key);
      }
    });
  }
  for (std::thread& w : workers) w.join();

  for (u32 k = 0; k < 64; ++k) {
    const std::optional<u8> f = cache.frequency(k);
    REQUIRE(f.has_value());
    CK(*f == S3Fifo<u32>::kMaxFreq);
  }
}

TEST(gpu_s3fifo_ghost_ring_promotes_to_main_and_bounds_capacity) {
  S3Fifo<u32> cache;
  CK(cache.ghost_capacity() == S3Fifo<u32>::kDefaultGhostCapacity);

  // Evict 20,000 one-hit wonders through Small (target = 0 -> immediate Small eviction).
  constexpr u32 kStreamed = 20000;
  for (u32 k = 1; k <= kStreamed; ++k) {
    cache.insert_kept(k, kib(256));
    const std::optional<u32> v = cache.evict_one(mib(10));
    REQUIRE(v.has_value() && *v == k);
    CK(cache.total_bytes() == 0);
    CK(cache.ghost_size() <= S3Fifo<u32>::kMaxGhostCapacity);
  }

  CK(cache.ghost_size() == S3Fifo<u32>::kDefaultGhostCapacity);
  // Oldest keys (1 .. 20000 - 16384) fell off the Ghost ring; newest 16384 remain.
  const u32 expired = 1;
  const u32 recent = kStreamed;
  CK(!cache.in_ghost(expired));
  CK(cache.in_ghost(recent));

  // Re-inserting an expired key enters Small; re-inserting a Ghost hit consumes
  // the Ghost mark and admits directly into Main.
  cache.insert_kept(expired, kib(256));
  CK(cache.in_small(expired) && !cache.in_main(expired));

  cache.insert_kept(recent, kib(256));
  CK(!cache.in_ghost(recent));
  CK(cache.in_main(recent) && !cache.in_small(recent));
}

TEST(gpu_s3fifo_budget_cap_and_zero_target_drain_invariants) {
  S3Fifo<u32> cache(512);
  std::mt19937_64 rng(0xC0FFEE1234ULL);
  constexpr u64 kBudget = mib(32);
  static constexpr u64 kSizes[6] = {kib(64), kib(256), kib(512), mib(1), mib(4), mib(8)};

  for (u32 step = 0; step < 5000; ++step) {
    const u32 k = static_cast<u32>(rng() % 600);
    const u64 sz = kSizes[rng() % 6];
    if (!cache.touch(k)) {
      cache.insert_kept(k, sz, static_cast<u8>(step % 3 == 0 ? 1 : 0));
      while (cache.total_bytes() > kBudget) {
        REQUIRE(cache.evict_one(kBudget).has_value());
      }
    }
    CK(cache.total_bytes() <= kBudget);
    CK(cache.small_bytes() + cache.main_bytes() == cache.total_bytes());
    CK(cache.small_size() + cache.main_size() == cache.size());
    CK(cache.ghost_size() <= 512);
  }

  // Draining to target 0 evicts every resident entry cleanly.
  usize guards = cache.size() + 4;
  while (!cache.empty() && guards-- > 0) {
    CK(cache.evict_one(0).has_value());
  }
  CK(cache.empty() && cache.total_bytes() == 0 && !cache.evict_one(0).has_value());
}

TEST(gpu_s3fifo_clear_reuses_allocated_blocks_without_leak_or_overflow_across_cycles) {
  S3Fifo<u32> cache(1024);

  // Run 48 multi-block cycles (> 512 nodes = 3 blocks of 256 nodes), verifying
  // zero block leaks, zero out-of-bounds block table writes, and intact invariants.
  for (u32 cycle = 0; cycle < 48; ++cycle) {
    constexpr u32 kEntries = 640;  // spans 3 blocks (768 node slots)
    for (u32 i = 0; i < kEntries; ++i) {
      const u32 key = cycle * 10000 + i;
      cache.insert_kept(key, kib(64), static_cast<u8>(i & 3));
    }
    CK(cache.size() == kEntries && cache.total_bytes() == u64{kEntries} * kib(64));
    CK(cache.node_capacity() == 768);

    // Evict half the entries and re-insert to exercise free_head_ + Ghost + Main together.
    const u64 half_budget = u64{kEntries / 2} * kib(64);
    while (cache.total_bytes() > half_budget) {
      REQUIRE(cache.evict_one(half_budget).has_value());
    }
    CK(cache.total_bytes() <= half_budget);
    for (u32 i = 0; i < 128; ++i) {
      const u32 key = cycle * 10000 + i;
      cache.insert_kept(key, kib(64));
    }
    CK(cache.node_capacity() == 768);

    cache.clear();
    CK(cache.empty() && cache.total_bytes() == 0 && cache.ghost_size() == 0);
    CK(cache.node_capacity() == 768);
  }

  // Grow past the initial 8-block pointer array capacity (> 2,048 nodes = 10 blocks)
  // after repeated clears, then exercise move-assignment onto a non-empty instance.
  for (u32 i = 0; i < 2400; ++i) cache.insert_kept(i, kib(32));
  CK(cache.size() == 2400 && cache.node_capacity() == 2560);

  S3Fifo<u32> other(256);
  for (u32 i = 0; i < 300; ++i) other.insert_kept(90000 + i, kib(16));
  other = std::move(cache);
  CK(other.size() == 2400 && other.contains(2399));
  CK(cache.empty() && !cache.contains(0) && cache.ghost_size() == 0 && cache.node_capacity() == 0);
}

TEST(gpu_s3fifo_size_aware_window_evicts_large_cold_before_small_warm) {
  S3Fifo<u32> cache;
  constexpr u64 kTarget = mib(64);

  // Admit 7 small entries (256 KiB each) and 1 large cold entry (16 MiB) into Main
  // via Ghost hits (or Small promotion), placing 256 KiB warm entries ahead of
  // the 16 MiB cold entry near Main's tail.
  for (u32 k = 1; k <= 8; ++k) {
    cache.insert_kept(k, kib(256));
    (void)cache.evict_one(0);  // puts 1..8 into Ghost
  }
  // Re-insert into Main in order 1..8 (so 1 is oldest at Main's tail, 8 is newest).
  // Key 1: 256 KiB cold (freq = 0), oldest at Main tail!
  cache.insert_kept(1, kib(256));
  // Keys 2..4: 256 KiB warm (freq = 2).
  for (u32 k = 2; k <= 4; ++k) {
    cache.insert_kept(k, kib(256));
    (void)cache.touch(k);
    (void)cache.touch(k);
  }
  // Key 5: 16 MiB cold (freq = 0), inside the kWindow = 8 tail window!
  cache.insert_kept(5, mib(16));
  // Keys 6..8: 256 KiB cold/warm.
  for (u32 k = 6; k <= 8; ++k) {
    cache.insert_kept(k, kib(256));
    (void)cache.touch(k);
  }

  REQUIRE(cache.main_size() == 8 && cache.small_empty());

  // Evicting one from Main must:
  // 1. Give warm keys 2..4 (freq = 2 -> 1) second-chance rotation to Main's head,
  // 2. Compare cold candidates in the kWindow = 8 tail window (including key 1 at
  //    256 KiB and key 5 at 16 MiB), and evict key 5 (16 MiB cold) first!
  const std::optional<u32> victim1 = cache.evict_one(kTarget);
  REQUIRE(victim1.has_value());
  CK(*victim1 == 5);
  CK(!cache.contains(5));
  CK(cache.contains(1) && cache.contains(2) && cache.contains(3) && cache.contains(4));
  CK(cache.frequency(2) == u8{1} && cache.frequency(3) == u8{1} && cache.frequency(4) == u8{1});

  // Also test bounded second-chance termination when all Main entries have freq > 0:
  // 20 warm 256 KiB entries (freq = 3) + 1 large 16 MiB entry (freq = 1) inside the post-rotation window.
  cache.clear();
  for (u32 k = 100; k < 121; ++k) {
    const u64 sz = (k == 118) ? mib(16) : kib(256);
    const u8 f = (k == 118) ? u8{1} : u8{3};
    cache.insert_main(k, sz, f);
  }
  const std::optional<u32> victim2 = cache.evict_one(kTarget);
  REQUIRE(victim2.has_value());
  CK(*victim2 == 118);
}

TEST(gpu_s3fifo_zipf_and_road_scan_benchmark_7x_abba) {
  // Realistic mixed workload:
  // - 640 reusable world mip textures (~1.5 GiB corpus) sampled via Zipf(alpha = 0.9),
  //   spanning 64 KiB..16 MiB mip pyramids.
  // - Every 240 world accesses, a 48-texture road-streaming scan burst (~72 MiB of
  //   unique one-hit wonders, exceeding the 64 MiB kept budget) sweeps through.
  constexpr usize kWorldCorpus = 640;
  constexpr u64 kBudget = mib(64);
  static constexpr u64 kPyramidSizes[16] = {
      kib(64), kib(128), kib(256), kib(256), kib(512), kib(512), mib(1), mib(1),
      mib(1),  mib(2),   mib(2),   mib(2),   mib(4),   mib(4),   mib(8), mib(16),
  };

  std::vector<u64> corpus_bytes(kWorldCorpus);
  std::vector<f64> cdf(kWorldCorpus);
  f64 weight_sum = 0.0;
  for (usize i = 0; i < kWorldCorpus; ++i) {
    // Mix pyramid sizes across ranks deterministically.
    corpus_bytes[i] = kPyramidSizes[(i * 7 + 3) & 15];
    weight_sum += 1.0 / std::pow(static_cast<f64>(i + 1), 0.9);
    cdf[i] = weight_sum;
  }
  for (f64& w : cdf) w /= weight_sum;

  std::mt19937_64 rng(0x5333'4649'464FULL);
  std::uniform_real_distribution<f64> uni(0.0, 1.0);
  std::vector<TraceOp> trace;
  trace.reserve(64000);

  u32 scan_id = 1;
  while (trace.size() < 64000) {
    for (usize j = 0; j < 240 && trace.size() < 64000; ++j) {
      const f64 u = uni(rng);
      usize idx = static_cast<usize>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
      if (idx >= kWorldCorpus) idx = kWorldCorpus - 1;
      trace.push_back(TraceOp{MipKey{0x1000u, static_cast<u32>(idx), 0}, corpus_bytes[idx]});
    }
    for (usize s = 0; s < 48 && trace.size() < 64000; ++s) {
      const u64 scan_bytes = (s & 1) == 0 ? mib(1) : mib(2);
      trace.push_back(TraceOp{MipKey{0x9000u, scan_id++, 0}, scan_bytes});
    }
  }

  // Warm-up pair (untimed) to stabilise allocator pages and instruction cache.
  const PolicyStats warm_legacy = run_legacy_map(trace, kBudget);
  const PolicyStats warm_s3 = run_s3fifo(trace, kBudget);
  CK(warm_legacy.resident_bytes <= kBudget);
  CK(warm_s3.resident_bytes <= kBudget);
  CK(warm_s3.hit_bytes > warm_legacy.hit_bytes);

  // 7 paired ABBA rounds (each round runs A, B, B, A and records the paired mean ns/op).
  constexpr usize kRounds = 7;
  std::vector<f64> legacy_ns(kRounds);
  std::vector<f64> s3_ns(kRounds);
  usize s3_faster_rounds = 0;

  using Clock = std::chrono::steady_clock;
  const f64 inv_ops = 1.0 / static_cast<f64>(trace.size());

  for (usize r = 0; r < kRounds; ++r) {
    const auto t0 = Clock::now();
    const PolicyStats a1 = run_legacy_map(trace, kBudget);
    const auto t1 = Clock::now();
    const PolicyStats b1 = run_s3fifo(trace, kBudget);
    const auto t2 = Clock::now();
    const PolicyStats b2 = run_s3fifo(trace, kBudget);
    const auto t3 = Clock::now();
    const PolicyStats a2 = run_legacy_map(trace, kBudget);
    const auto t4 = Clock::now();

    CK(a1.hit_bytes == warm_legacy.hit_bytes && a2.hit_bytes == warm_legacy.hit_bytes);
    CK(b1.hit_bytes == warm_s3.hit_bytes && b2.hit_bytes == warm_s3.hit_bytes);

    const f64 a_round =
        0.5 * static_cast<f64>(std::chrono::duration_cast<std::chrono::nanoseconds>((t1 - t0) + (t4 - t3)).count()) *
        inv_ops;
    const f64 b_round =
        0.5 * static_cast<f64>(std::chrono::duration_cast<std::chrono::nanoseconds>((t2 - t1) + (t3 - t2)).count()) *
        inv_ops;
    legacy_ns[r] = a_round;
    s3_ns[r] = b_round;
    if (b_round < a_round) ++s3_faster_rounds;
  }

  std::sort(legacy_ns.begin(), legacy_ns.end());
  std::sort(s3_ns.begin(), s3_ns.end());
  const f64 leg_med = quantile_sorted(legacy_ns, 0.5);
  const f64 leg_iqr = quantile_sorted(legacy_ns, 0.75) - quantile_sorted(legacy_ns, 0.25);
  const f64 s3_med = quantile_sorted(s3_ns, 0.5);
  const f64 s3_iqr = quantile_sorted(s3_ns, 0.75) - quantile_sorted(s3_ns, 0.25);

  const f64 leg_byte_hr =
      100.0 * static_cast<f64>(warm_legacy.hit_bytes) / static_cast<f64>(warm_legacy.total_bytes_asked);
  const f64 s3_byte_hr = 100.0 * static_cast<f64>(warm_s3.hit_bytes) / static_cast<f64>(warm_s3.total_bytes_asked);
  const f64 leg_req_hr = 100.0 * static_cast<f64>(warm_legacy.hit_ops) / static_cast<f64>(trace.size());
  const f64 s3_req_hr = 100.0 * static_cast<f64>(warm_s3.hit_ops) / static_cast<f64>(trace.size());

  std::printf(
      "  [s3fifo 7x ABBA | 64 MiB budget | 64k Zipf(0.9)+scan ops]\n"
      "    legacy std::map : byte_hit=%.2f%% req_hit=%.2f%% median=%.1f ns/op (IQR %.1f)\n"
      "    size-aware S3   : byte_hit=%.2f%% req_hit=%.2f%% median=%.1f ns/op (IQR %.1f) [%zu/%zu rounds faster]\n",
      leg_byte_hr, leg_req_hr, leg_med, leg_iqr, s3_byte_hr, s3_req_hr, s3_med, s3_iqr, s3_faster_rounds, kRounds);

  // S3-FIFO delivers > +30% relative byte and request hits on the fixed-seed Zipf+scan trace.
  CK(warm_s3.hit_bytes * 100 > warm_legacy.hit_bytes * 130);
  CK(warm_s3.hit_ops * 100 > warm_legacy.hit_ops * 130);
}
