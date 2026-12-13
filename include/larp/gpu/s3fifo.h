// Size-aware 2-bit S3-FIFO eviction policy for kept GPU textures and mips.
// Design: design/ARCHITECTURE.md §4.4(b) and Yang, Zhang, Qiu, Yue, Rashmi
// (SOSP 2023, "FIFO queues are all you need for cache eviction").
//
// Three bounded FIFO queues:
// - Small (10% of the byte target): new entries start at Small's head. Entries
//   reaching Small's tail with frequency > 0 graduate to Main's head with
//   frequency reset to 0; those with frequency 0 are evicted and their keys
//   recorded in Ghost (filtering one-hit streaming scans).
// - Main (90% of the byte target): entries with frequency > 0 at Main's tail
//   receive a bounded second-chance rotation to Main's head with frequency
//   decremented by 1; among up to kWindow = 8 eligible tail candidates, the
//   entry maximising bytes / (1 + freq) is evicted.
// - Ghost: bounded ring buffer of recently evicted Small keys (at most 16,384
//   keys, zero GPU bytes). A Ghost hit on insert_kept consumes the Ghost mark
//   and admits straight to Main's head.
//
// Each resident entry holds a 2-bit saturating atomic frequency (0..3).
// touch() increments frequency atomically in O(1) with zero queue movement.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>

#include "larp/core/base.h"
#include "larp/core/containers/flat_map.h"

namespace larp::gpu {

template <class Key, class Hash = FlatHash<Key>>
class S3Fifo {
  static_assert(std::is_nothrow_move_constructible_v<Key> && std::is_nothrow_copy_constructible_v<Key>);

 public:
  static constexpr usize kDefaultGhostCapacity = 16384;
  static constexpr usize kMaxGhostCapacity = 16384;
  static constexpr usize kWindow = 8;
  static constexpr usize kMaxSecondChance = 2 * kWindow;
  static constexpr u8 kMaxFreq = 3;

  S3Fifo() noexcept = default;
  explicit S3Fifo(usize ghost_capacity) noexcept : ghost_cap_(std::min(ghost_capacity, kMaxGhostCapacity)) {}
  S3Fifo(const S3Fifo&) = delete;
  S3Fifo& operator=(const S3Fifo&) = delete;
  S3Fifo(S3Fifo&& o) noexcept { swap(o); }
  S3Fifo& operator=(S3Fifo&& o) noexcept {
    if (this != &o) {
      destroy();
      swap(o);
    }
    return *this;
  }
  ~S3Fifo() { destroy(); }

  [[nodiscard]] bool empty() const noexcept { return size() == 0; }
  [[nodiscard]] bool small_empty() const noexcept { return small_.count == 0; }
  [[nodiscard]] bool main_empty() const noexcept { return main_.count == 0; }
  [[nodiscard]] usize size() const noexcept { return small_.count + main_.count; }
  [[nodiscard]] usize small_size() const noexcept { return small_.count; }
  [[nodiscard]] usize main_size() const noexcept { return main_.count; }
  [[nodiscard]] usize ghost_size() const noexcept { return ghost_index_.size(); }
  [[nodiscard]] usize ghost_capacity() const noexcept { return ghost_cap_; }
  [[nodiscard]] usize node_capacity() const noexcept { return block_count_ * kBlockSize; }
  [[nodiscard]] u64 small_bytes() const noexcept { return small_.bytes; }
  [[nodiscard]] u64 main_bytes() const noexcept { return main_.bytes; }
  [[nodiscard]] u64 total_bytes() const noexcept { return small_.bytes + main_.bytes; }

  [[nodiscard]] bool contains(const Key& k) const noexcept { return index_.contains(k); }
  [[nodiscard]] bool in_ghost(const Key& k) const noexcept { return ghost_index_.contains(k); }

  [[nodiscard]] bool in_small(const Key& k) const noexcept {
    const u32* idx = index_.find(k);
    return idx != nullptr && node(*idx).queue == QueueId::Small;
  }

  [[nodiscard]] bool in_main(const Key& k) const noexcept {
    const u32* idx = index_.find(k);
    return idx != nullptr && node(*idx).queue == QueueId::Main;
  }

  [[nodiscard]] std::optional<u8> frequency(const Key& k) const noexcept {
    const u32* idx = index_.find(k);
    if (idx == nullptr) return std::nullopt;
    return node(*idx).freq.load(std::memory_order_relaxed);
  }

  [[nodiscard]] std::optional<u64> bytes_of(const Key& k) const noexcept {
    const u32* idx = index_.find(k);
    if (idx == nullptr) return std::nullopt;
    return node(*idx).bytes;
  }

  // O(1) 2-bit atomic saturating frequency bump (0..3) with zero queue node movement.
  bool touch(const Key& k) const noexcept {
    const u32* idx = index_.find(k);
    if (idx == nullptr) return false;
    std::atomic<u8>& f = node(*idx).freq;
    u8 cur = f.load(std::memory_order_relaxed);
    while (cur < kMaxFreq) {
      if (f.compare_exchange_weak(cur, static_cast<u8>(cur + 1), std::memory_order_relaxed,
                                  std::memory_order_relaxed)) {
        break;
      }
    }
    return true;
  }

  // Admits `k` of `bytes`: if `k` hits in Ghost, consumes the Ghost mark and
  // inserts directly into Main's head; otherwise inserts into Small's head.
  void insert_kept(const Key& k, u64 bytes, u8 initial_freq = 0) noexcept {
    (void)erase(k);
    const bool ghost_hit = consume_ghost(k);
    const u32 idx = alloc_node(k, bytes, std::min(initial_freq, kMaxFreq));
    if (ghost_hit) {
      push_head(main_, QueueId::Main, idx);
    } else {
      push_head(small_, QueueId::Small, idx);
    }
    index_.insert_or_assign(k, idx);
  }

  // Re-inserts an entry that had already graduated to Main directly at Main's head.
  void insert_main(const Key& k, u64 bytes, u8 initial_freq = 0) noexcept {
    (void)erase(k);
    (void)consume_ghost(k);
    const u32 idx = alloc_node(k, bytes, std::min(initial_freq, kMaxFreq));
    push_head(main_, QueueId::Main, idx);
    index_.insert_or_assign(k, idx);
  }

  // Removes `k` if resident in Small or Main. Leaves Ghost untouched.
  bool erase(const Key& k) noexcept {
    const u32* found = index_.find(k);
    if (found == nullptr) return false;
    const u32 idx = *found;
    Node& n = node(idx);
    unlink(n.queue == QueueId::Small ? small_ : main_, idx);
    index_.erase(k);
    free_node(idx);
    return true;
  }

  // Exact rational comparison: bytes / (1 + freq) > best_bytes / (1 + best_freq),
  // overflow-free across the entire u64 range.
  [[nodiscard]] static constexpr bool higher_evict_score(u64 bytes, u8 freq, u64 best_bytes, u8 best_freq) noexcept {
    const u64 d = u64{1} + freq;
    const u64 best_d = u64{1} + best_freq;
    const u64 q = bytes / d;
    const u64 best_q = best_bytes / best_d;
    if (q != best_q) return q > best_q;
    return (bytes % d) * best_d > (best_bytes % best_d) * d;
  }

  // Selects and removes one resident victim according to target_bytes.
  // Guaranteed O(1) amortized (and bounded worst-case on Main).
  [[nodiscard]] std::optional<Key> evict_one(u64 target_bytes) noexcept {
    if (empty()) return std::nullopt;
    const u64 small_target = target_bytes / 10;
    while (!small_empty() && (small_.bytes > small_target || main_empty() || target_bytes == 0)) {
      const u32 idx = pop_tail(small_);
      Node& n = node(idx);
      const u8 f = n.freq.load(std::memory_order_relaxed);
      if (f > 0) {
        n.freq.store(0, std::memory_order_relaxed);
        push_head(main_, QueueId::Main, idx);
      } else {
        const Key victim = n.key;
        index_.erase(victim);
        free_node(idx);
        record_ghost(victim);
        return victim;
      }
    }
    if (main_empty()) return std::nullopt;

    u32 candidates[kWindow]{};
    usize cand_count = 0;
    usize rotations = 0;
    usize remaining = main_.count;
    u32 cur = main_.tail;
    while (cur != kNil && cand_count < kWindow && remaining > 0) {
      --remaining;
      Node& n = node(cur);
      const u32 newer = n.prev;
      const u8 f = n.freq.load(std::memory_order_relaxed);
      if (f > 0 && rotations < kMaxSecondChance) {
        n.freq.store(static_cast<u8>(f - 1), std::memory_order_relaxed);
        unlink(main_, cur);
        push_head(main_, QueueId::Main, cur);
        ++rotations;
      } else {
        candidates[cand_count++] = cur;
      }
      cur = newer;
    }

    if (cand_count == 0) {
      for (u32 it = main_.tail; it != kNil && cand_count < kWindow; it = node(it).prev) {
        candidates[cand_count++] = it;
      }
    }

    u32 best_idx = candidates[0];
    u64 best_bytes = node(best_idx).bytes;
    u8 best_freq = node(best_idx).freq.load(std::memory_order_relaxed);
    for (usize i = 1; i < cand_count; ++i) {
      const u32 idx = candidates[i];
      const u64 b = node(idx).bytes;
      const u8 f = node(idx).freq.load(std::memory_order_relaxed);
      if (higher_evict_score(b, f, best_bytes, best_freq)) {
        best_idx = idx;
        best_bytes = b;
        best_freq = f;
      }
    }

    const Key victim = node(best_idx).key;
    unlink(main_, best_idx);
    index_.erase(victim);
    free_node(best_idx);
    return victim;
  }

  void clear() noexcept {
    for (u32 i = 0; i < node_made_; ++i) {
      Node& n = node(i);
      n.key = Key{};
      n.bytes = 0;
      n.prev = kNil;
      n.next = kNil;
      n.freq.store(0, std::memory_order_relaxed);
    }
    node_made_ = 0;
    free_head_ = kNil;
    small_ = {};
    main_ = {};
    index_.clear();
    ghost_index_.clear();
    if (ghost_ring_ != nullptr) {
      const usize used = static_cast<usize>(std::min<u64>(ghost_seq_, ghost_cap_));
      for (usize i = 0; i < used; ++i) {
        ghost_ring_[i].key = Key{};
        ghost_ring_[i].seq = 0;
      }
    }
    ghost_seq_ = 0;
  }

 private:
  static constexpr u32 kNil = ~u32{0};
  static constexpr usize kBlockShift = 8;
  static constexpr usize kBlockSize = usize{1} << kBlockShift;
  static constexpr usize kBlockMask = kBlockSize - 1;

  enum class QueueId : u8 { Small = 0, Main = 1 };

  struct Node {
    Key key{};
    u64 bytes = 0;
    u32 prev = kNil;  // newer (toward head)
    u32 next = kNil;  // older (toward tail)
    QueueId queue = QueueId::Small;
    mutable std::atomic<u8> freq{0};
  };

  struct Block {
    Node nodes[kBlockSize];
  };

  struct FifoQueue {
    u32 head = kNil;
    u32 tail = kNil;
    usize count = 0;
    u64 bytes = 0;
  };

  struct GhostSlot {
    Key key{};
    u64 seq = 0;
  };

  [[nodiscard]] Node& node(u32 idx) noexcept { return blocks_[idx >> kBlockShift]->nodes[idx & kBlockMask]; }
  [[nodiscard]] const Node& node(u32 idx) const noexcept {
    return blocks_[idx >> kBlockShift]->nodes[idx & kBlockMask];
  }

  u32 alloc_node(const Key& k, u64 bytes, u8 initial_freq) noexcept {
    u32 idx = kNil;
    if (free_head_ != kNil) {
      idx = free_head_;
      free_head_ = node(idx).next;
    } else {
      if ((node_made_ & kBlockMask) == 0) {
        const usize need_block = static_cast<usize>(node_made_) >> kBlockShift;
        if (need_block == block_count_) {
          if (block_count_ == block_cap_) {
            const usize new_cap = block_cap_ == 0 ? 8 : block_cap_ * 2;
            auto** grown = static_cast<Block**>(std::realloc(blocks_, new_cap * sizeof(Block*)));
            if (grown == nullptr) fatal(0, "S3Fifo: out of memory ({} blocks)", new_cap);
            blocks_ = grown;
            block_cap_ = new_cap;
          }
          auto* b = new (std::nothrow) Block();
          if (b == nullptr) fatal(0, "S3Fifo: out of memory (node block)");
          blocks_[block_count_++] = b;
        }
      }
      idx = node_made_++;
    }
    Node& n = node(idx);
    n.key = k;
    n.bytes = bytes;
    n.prev = kNil;
    n.next = kNil;
    n.queue = QueueId::Small;
    n.freq.store(initial_freq, std::memory_order_relaxed);
    return idx;
  }

  void free_node(u32 idx) noexcept {
    Node& n = node(idx);
    n.key = Key{};
    n.bytes = 0;
    n.prev = kNil;
    n.next = free_head_;
    n.freq.store(0, std::memory_order_relaxed);
    free_head_ = idx;
  }

  void push_head(FifoQueue& q, QueueId qid, u32 idx) noexcept {
    Node& n = node(idx);
    n.queue = qid;
    n.prev = kNil;
    n.next = q.head;
    if (q.head != kNil) {
      node(q.head).prev = idx;
    } else {
      q.tail = idx;
    }
    q.head = idx;
    q.count += 1;
    q.bytes += n.bytes;
  }

  void unlink(FifoQueue& q, u32 idx) noexcept {
    Node& n = node(idx);
    if (n.prev != kNil) {
      node(n.prev).next = n.next;
    } else {
      q.head = n.next;
    }
    if (n.next != kNil) {
      node(n.next).prev = n.prev;
    } else {
      q.tail = n.prev;
    }
    n.prev = kNil;
    n.next = kNil;
    q.count -= 1;
    q.bytes = q.bytes > n.bytes ? q.bytes - n.bytes : 0;
  }

  u32 pop_tail(FifoQueue& q) noexcept {
    const u32 idx = q.tail;
    LARP_ASSERT(idx != kNil);
    unlink(q, idx);
    return idx;
  }

  bool consume_ghost(const Key& k) noexcept { return ghost_index_.erase(k); }

  void record_ghost(const Key& k) noexcept {
    if (ghost_cap_ == 0) return;
    if (ghost_ring_ == nullptr) {
      ghost_ring_ = new (std::nothrow) GhostSlot[ghost_cap_]();
      if (ghost_ring_ == nullptr) fatal(0, "S3Fifo: out of memory (ghost ring)");
    }
    const u64 seq = ++ghost_seq_;
    const usize pos = static_cast<usize>((seq - 1) % ghost_cap_);
    GhostSlot& slot = ghost_ring_[pos];
    if (slot.seq != 0) {
      if (const u64* cur_seq = ghost_index_.find(slot.key); cur_seq != nullptr && *cur_seq == slot.seq) {
        ghost_index_.erase(slot.key);
      }
    }
    slot.key = k;
    slot.seq = seq;
    ghost_index_.insert_or_assign(k, seq);
  }

  void destroy() noexcept {
    for (usize i = 0; i < block_count_; ++i) delete blocks_[i];
    std::free(blocks_);
    blocks_ = nullptr;
    block_count_ = 0;
    block_cap_ = 0;
    node_made_ = 0;
    free_head_ = kNil;
    small_ = {};
    main_ = {};
    index_.clear();
    delete[] ghost_ring_;
    ghost_ring_ = nullptr;
    ghost_seq_ = 0;
    ghost_index_.clear();
  }

  void swap(S3Fifo& o) noexcept {
    std::swap(blocks_, o.blocks_);
    std::swap(block_count_, o.block_count_);
    std::swap(block_cap_, o.block_cap_);
    std::swap(node_made_, o.node_made_);
    std::swap(free_head_, o.free_head_);
    std::swap(small_, o.small_);
    std::swap(main_, o.main_);
    std::swap(index_, o.index_);
    std::swap(ghost_cap_, o.ghost_cap_);
    std::swap(ghost_ring_, o.ghost_ring_);
    std::swap(ghost_seq_, o.ghost_seq_);
    std::swap(ghost_index_, o.ghost_index_);
  }

  Block** blocks_ = nullptr;
  usize block_count_ = 0;
  usize block_cap_ = 0;
  u32 node_made_ = 0;
  u32 free_head_ = kNil;
  FifoQueue small_{};
  FifoQueue main_{};
  FlatMap<Key, u32, Hash> index_;
  usize ghost_cap_ = kDefaultGhostCapacity;
  GhostSlot* ghost_ring_ = nullptr;
  u64 ghost_seq_ = 0;
  FlatMap<Key, u64, Hash> ghost_index_;
};

}  // namespace larp::gpu
