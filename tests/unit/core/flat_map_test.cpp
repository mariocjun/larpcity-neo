#include <limits>
#include <random>
#include <string>
#include <unordered_map>

#include "check.h"
#include "larp/core/containers/flat_map.h"

using namespace larp;

TEST(flat_map_capacity_rounding_rejects_overflow) {
  CHECK(flat_map_detail::capacity_for(0) == 8);
  CHECK(flat_map_detail::capacity_for(7) == 8);
  CHECK(flat_map_detail::capacity_for(8) == 16);
  CHECK(flat_map_detail::capacity_for(16, 16) == std::nullopt);
  CHECK(flat_map_detail::capacity_for(std::numeric_limits<usize>::max()) == std::nullopt);
}

TEST(flat_map_basic) {
  FlatMap<u64, int> m;
  CHECK(m.empty() && m.find(1) == nullptr && !m.erase(1));
  auto [v, ins] = m.try_emplace(7, 70);
  CHECK(ins && *v == 70);
  auto [v2, ins2] = m.try_emplace(7, 99);
  CHECK(!ins2 && *v2 == 70);
  m[8] = 80;
  m.insert_or_assign(7, 71);
  CHECK(*m.find(7) == 71 && *m.find(8) == 80 && m.size() == 2);
  CHECK(m.erase(7) && !m.contains(7) && m.contains(8) && m.size() == 1);
  m.clear();
  CHECK(m.empty() && !m.contains(8));
}

TEST(flat_map_matches_unordered_map_under_random_ops) {
  std::mt19937_64 rng(42);
  FlatMap<u32, u64> m;
  std::unordered_map<u32, u64> ref;
  for (int op = 0; op < 400000; ++op) {
    const u32 k = static_cast<u32>(rng() % 5000);  // small key space: many hits, erases and re-inserts
    switch (rng() % 4) {
      case 0:
      case 1: {
        const u64 v = rng();
        m.insert_or_assign(k, v);
        ref[k] = v;
        break;
      }
      case 2:
        CHECK(m.erase(k) == (ref.erase(k) == 1));
        break;
      case 3: {
        const u64* f = m.find(k);
        auto it = ref.find(k);
        CHECK((f != nullptr) == (it != ref.end()));
        if (f && it != ref.end()) CHECK(*f == it->second);
        break;
      }
    }
    if (m.size() != ref.size()) {
      CHECK(m.size() == ref.size());
      return;
    }
  }
  usize seen = 0;
  m.for_each([&](const u32& k, const u64& v) {
    ++seen;
    CHECK(ref.count(k) && ref[k] == v);
  });
  CHECK(seen == ref.size());
  CHECK(m.max_probe() < 32);
}

TEST(flat_map_non_trivial_values_and_move) {
  FlatMap<Key128, std::string> m;
  for (u64 i = 0; i < 2000; ++i) m.try_emplace(Key128{i, ~i}, std::string(40, static_cast<char>('a' + i % 26)));
  for (u64 i = 0; i < 2000; i += 2) CHECK(m.erase(Key128{i, ~i}));
  CHECK(m.size() == 1000);
  FlatMap<Key128, std::string> moved = std::move(m);
  CHECK(moved.size() == 1000 && m.size() == 0);
  const std::string* s = moved.find(Key128{1, ~u64{1}});
  REQUIRE(s != nullptr);
  CHECK(*s == std::string(40, 'b'));
  CHECK(!moved.contains(Key128{2, ~u64{2}}));
}

TEST(flat_map_reserve_avoids_rehash) {
  FlatMap<u64, u64> m(1000);
  const usize cap = m.capacity();
  for (u64 i = 0; i < 1000; ++i) m[i * 0x10000] = i;  // strided keys: the hash must spread them
  CHECK(m.capacity() == cap);
  CHECK(m.max_probe() < 32);
}
