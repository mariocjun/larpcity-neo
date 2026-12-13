// larp core: FlatMap, an open-addressing hash map for hot paths (design §7:
// staged views, table caches, barrier batches).
//
// Robin Hood linear probing with backward-shift deletion: no tombstones, so
// lookups stay short after many erases; probe length is bounded by the
// largest displacement, and a lookup stops as soon as it meets an entry
// closer to its home than the key would be. Capacity is a power of two,
// grown at 7/8 load. One byte of metadata per slot (distance + 1; 0 =
// empty), kept apart from the entries so probes touch few cache lines.
//
// Keys and values must be nothrow-movable. Pointers and references into the
// map are invalidated by insert (rehash or shift) and erase (shift).
#pragma once

#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>

#include "larp/core/base.h"
#include "larp/core/hash.h"

namespace larp {

namespace flat_map_detail {

[[nodiscard]] constexpr std::optional<usize> capacity_for(usize expected, usize max_slots = ~usize{0}) noexcept {
  if (max_slots < 8) return std::nullopt;
  usize capacity = 8;
  while (capacity - capacity / 8 < expected) {
    if (capacity > max_slots / 2) return std::nullopt;
    capacity *= 2;
  }
  return capacity;
}

}  // namespace flat_map_detail

template <class K>
struct FlatHash {
  u64 operator()(const K& k) const noexcept {
    if constexpr (std::is_integral_v<K> || std::is_enum_v<K> || std::is_pointer_v<K>) {
      u64 v;
      if constexpr (std::is_pointer_v<K>)
        v = reinterpret_cast<uptr>(k);
      else
        v = static_cast<u64>(k);
      return mix64(v);
    } else if constexpr (std::is_same_v<K, Key128>) {
      return mix64(k.lo ^ mix64(k.hi));
    } else {
      static_assert(std::has_unique_object_representations_v<K>, "provide a hasher for this key type");
      return fast64(std::span<const u8>(reinterpret_cast<const u8*>(&k), sizeof(K)));
    }
  }
};

template <class K, class V, class Hash = FlatHash<K>>
class FlatMap {
  static_assert(std::is_nothrow_move_constructible_v<K> && std::is_nothrow_move_constructible_v<V>);

 public:
  struct Entry {
    K key;
    V value;
  };

  FlatMap() noexcept = default;
  explicit FlatMap(usize expected) noexcept { reserve(expected); }
  FlatMap(const FlatMap&) = delete;
  FlatMap& operator=(const FlatMap&) = delete;
  FlatMap(FlatMap&& o) noexcept { swap(o); }
  FlatMap& operator=(FlatMap&& o) noexcept {
    if (this != &o) {
      destroy();
      swap(o);
    }
    return *this;
  }
  ~FlatMap() { destroy(); }

  [[nodiscard]] usize size() const noexcept { return size_; }
  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] usize capacity() const noexcept { return cap_; }

  void reserve(usize n) noexcept {
    constexpr usize max_slots = std::numeric_limits<usize>::max() / sizeof(Entry);
    const auto want = flat_map_detail::capacity_for(n, max_slots);
    if (!want) fatal(0, "FlatMap: requested capacity is too large ({})", n);
    if (*want > cap_) rehash(*want);
  }

  [[nodiscard]] V* find(const K& key) noexcept { return const_cast<V*>(std::as_const(*this).find(key)); }
  [[nodiscard]] const V* find(const K& key) const noexcept {
    if (!size_) return nullptr;
    usize i = Hash{}(key) & mask_;
    for (u32 dist = 1;; ++dist, i = (i + 1) & mask_) {
      const u8 m = meta_[i];
      if (m < dist) return nullptr;  // empty, or a richer entry: the key is absent
      if (m == dist && slots_[i].key == key) return &slots_[i].value;
    }
  }
  [[nodiscard]] bool contains(const K& key) const noexcept { return find(key) != nullptr; }

  // Inserts (key, value) if absent. Returns the value slot and whether it
  // was inserted.
  template <class... A>
  std::pair<V*, bool> try_emplace(const K& key, A&&... args) noexcept {
    if (V* v = find(key)) return {v, false};
    if (size_ >= cap_ - cap_ / 8) reserve(size_ + 1);
    place(Entry{key, V(std::forward<A>(args)...)}, Hash{}(key));
    ++size_;
    // Robin Hood swaps may have carried the new entry along: look it up.
    return {find(key), true};
  }

  V& operator[](const K& key) noexcept { return *try_emplace(key).first; }

  void insert_or_assign(const K& key, V value) noexcept {
    auto [v, inserted] = try_emplace(key, std::move(value));
    if (!inserted) *v = std::move(value);
  }

  bool erase(const K& key) noexcept {
    if (!size_) return false;
    usize i = Hash{}(key) & mask_;
    for (u32 dist = 1;; ++dist, i = (i + 1) & mask_) {
      const u8 m = meta_[i];
      if (m < dist) return false;
      if (m == dist && slots_[i].key == key) break;
    }
    std::destroy_at(&slots_[i]);
    // Backward shift: pull each following displaced entry one slot closer.
    for (usize next = (i + 1) & mask_; meta_[next] > 1; i = next, next = (next + 1) & mask_) {
      std::construct_at(&slots_[i], std::move(slots_[next]));
      std::destroy_at(&slots_[next]);
      meta_[i] = static_cast<u8>(meta_[next] - 1);
    }
    meta_[i] = 0;
    --size_;
    return true;
  }

  void clear() noexcept {
    for (usize i = 0; i < cap_; ++i)
      if (meta_[i]) std::destroy_at(&slots_[i]);
    if (meta_) std::memset(meta_, 0, cap_);
    size_ = 0;
  }

  template <class F>
  void for_each(F&& f) noexcept {
    for (usize i = 0; i < cap_; ++i)
      if (meta_[i]) f(slots_[i].key, slots_[i].value);
  }

  // Longest probe in the table (for tests and the perf counters).
  [[nodiscard]] u32 max_probe() const noexcept {
    u32 m = 0;
    for (usize i = 0; i < cap_; ++i) m = meta_[i] > m ? meta_[i] : m;
    return m;
  }

 private:
  // Robin Hood insert of an absent key.
  void place(Entry&& e, u64 h) noexcept {
    usize i = h & mask_;
    u32 dist = 1;
    Entry cur = std::move(e);
    for (;; ++dist, i = (i + 1) & mask_) {
      if (dist > 250) {
        // Pathological clustering (never with a sane hash): grow and retry.
        const u64 ch = Hash{}(cur.key);
        constexpr usize max_slots = std::numeric_limits<usize>::max() / sizeof(Entry);
        if (cap_ > max_slots / 2) fatal(0, "FlatMap: probe overflow at capacity {}", cap_);
        rehash(cap_ * 2);
        place(std::move(cur), ch);
        return;
      }
      if (!meta_[i]) {
        std::construct_at(&slots_[i], std::move(cur));
        meta_[i] = static_cast<u8>(dist);
        return;
      }
      if (meta_[i] < dist) {
        // Take from the rich: swap and carry the displaced entry on.
        std::swap(slots_[i], cur);
        const u8 had = meta_[i];
        meta_[i] = static_cast<u8>(dist);
        dist = had;
      }
    }
  }

  void rehash(usize new_cap) noexcept {
    u8* old_meta = meta_;
    Entry* old_slots = slots_;
    const usize old_cap = cap_;
    meta_ = static_cast<u8*>(std::calloc(new_cap, 1));
    slots_ = static_cast<Entry*>(::operator new(sizeof(Entry) * new_cap, std::align_val_t{alignof(Entry)}, std::nothrow));
    if (!meta_ || !slots_) fatal(0, "FlatMap: out of memory ({} slots)", new_cap);
    cap_ = new_cap;
    mask_ = new_cap - 1;
    for (usize i = 0; i < old_cap; ++i) {
      if (old_meta[i]) {
        const u64 h = Hash{}(old_slots[i].key);
        place(std::move(old_slots[i]), h);
        std::destroy_at(&old_slots[i]);
      }
    }
    std::free(old_meta);
    if (old_slots) ::operator delete(old_slots, std::align_val_t{alignof(Entry)});
  }

  void destroy() noexcept {
    clear();
    std::free(meta_);
    if (slots_) ::operator delete(slots_, std::align_val_t{alignof(Entry)});
    meta_ = nullptr;
    slots_ = nullptr;
    cap_ = mask_ = 0;
  }

  void swap(FlatMap& o) noexcept {
    std::swap(meta_, o.meta_);
    std::swap(slots_, o.slots_);
    std::swap(cap_, o.cap_);
    std::swap(mask_, o.mask_);
    std::swap(size_, o.size_);
  }

  u8* meta_ = nullptr;
  Entry* slots_ = nullptr;
  usize cap_ = 0, mask_ = 0, size_ = 0;
};

}  // namespace larp
