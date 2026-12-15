#include "larp/gpu/descriptor_stage.h"

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <expected>
#include <format>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>

#include "larp/core/containers/flat_map.h"
#include "larp/core/log.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::descriptor::stage {

struct KeptView;
struct Framed;

namespace {

constexpr std::string_view kModule = "larp_gpu::descriptor::stage";
constexpr u32 kBuffer = 1;
// The flag of an entry's key in the generation's kind bits (0 for a table
// entry): the view is of a texture.
constexpr u32 kTexture = u32{1} << 31;

StageHooks g_hooks;

This object_of(usize resource) noexcept { return reinterpret_cast<This>(resource); }

constexpr u64 sat_add(u64 a, u64 b) noexcept { return a + b < a ? ~u64{0} : a + b; }

std::array<std::atomic<u64>, detail::kNEnd> g_counts{};
void count_n(usize n, u64 by) noexcept { g_counts[n].fetch_add(by, std::memory_order_relaxed); }
void count(usize n) noexcept { count_n(n, 1); }

void retire_release(host::Kept resource) {
  if (!resource) return;
  if (g_hooks.host_retire_release != nullptr) g_hooks.host_retire_release(std::move(resource));
}

// The region of the shader-visible view heap made first.
struct Heap {
  // Held for its slots.
  ID3D12DescriptorHeap* heap = nullptr;
  usize cpu = 0;
  usize step = 0;
  // The heap's slot of staging slot 0, and how many staging slots there are.
  u32 base = 0;
  u32 slots = 0;
  // Slots never handed out start here.
  alignas(64) std::atomic<u32> next{0};
  // The heap's table of raw view shifts.
  std::shared_ptr<host::Shifts> shifts;
  // Slots given back.
  alignas(64) std::mutex free_mu;
  std::vector<u32> free;
  // Of each staging slot, the serial of the set of views of per-frame
  // memory that has it while the view there stands; 0: none.
  std::unique_ptr<std::atomic<u64>[]> owner;
  // Of each staging slot, the view of per-frame memory a set made there
  // (stored before the owner). Null once the slot went back.
  std::unique_ptr<std::atomic<const Framed*>[]> framed;
};

alignas(64) std::atomic<Heap*> g_region{nullptr};

Heap* heap() noexcept { return g_region.load(std::memory_order_acquire); }

// Where staging slot `slot` is.
usize cpu(const Heap& heap, u32 slot) noexcept { return heap.cpu + usize{slot} * heap.step; }

}  // namespace

// A host view in a staging slot, with the host resource it shows. Its slot
// is given back and its resource let go when its kept view is dropped, which
// only the order of lists does (retire).
struct Staged {
  u32 slot = 0;
  // The slot's index in its heap.
  u32 index = 0;
  host::Kept resource;

  Staged(u32 s, u32 i, host::Kept r) noexcept : slot(s), index(i), resource(std::move(r)) {}
  Staged(const Staged&) = delete;
  Staged& operator=(const Staged&) = delete;
  ~Staged() {
    if (Heap* const h = heap()) {
      const std::lock_guard lock(h->free_mu);
      h->free.push_back(slot);
    }
    // A running submission may still read it.
    retire_release(std::move(resource));
  }
};

// A kept view: a record's staged view, the one all threads name.
struct KeptView {
  Staged staged;
  View view;
  // The record's words (generation above, `i` below).
  u64 key = 0;
  // The addresses whose changes the view is made again for.
  std::optional<std::pair<u64, u64>> range;
  // The seq when its making began.
  u64 stamp = 0;
  // Kept by address: a change told since its making met `range`. It answers
  // no more.
  std::atomic<bool> met{false};
  // Of a buffer view: the host copy it reads, resolved at its making after
  // `stamp` was taken.
  std::optional<Resolved> resolved;
  // Of a texture view: what a use of it finds it to be.
  std::optional<host::TextureUse> texture;
  // Kept by address: the frame of its last use plus one.
  std::atomic<u64> used{0};

  KeptView(u32 slot, u32 index, host::Kept resource, View v) : staged(slot, index, std::move(resource)), view(std::move(v)) {}
  // The slot's descriptor still names the resource. It is made null here,
  // while this view holds both: ~Staged then gives the slot to other threads
  // and lets the resource go, and a shader that reads the slot before it is
  // used again would read released memory (upstream larp #5145).
  ~KeptView() {
    Heap* const h = heap();
    if (h == nullptr || !staged.resource) return;
    host::null_for_retired(view, cpu(*h, staged.slot), staged.resource.get());
    host::write_shift(h->shifts.get(), staged.index, 0);
  }
};

// A view of per-frame memory in a slot of a set.
struct Framed {
  View view;
  // Its staging slot, and the slot's index in its heap.
  u32 slot = 0;
  u32 index = 0;
  // The view's memory: a change told that meets it makes the view again.
  std::pair<u64, u64> range{};
  // The seq when its making began.
  u64 stamp = 0;
  // The host copy it reads, resolved at its making after `stamp` was taken.
  std::optional<Resolved> resolved;
};

namespace {

struct SetInner {
  std::vector<u32> slots;
  std::vector<host::Kept> resources;
  // Its views, by their place in the set (what a record carries).
  std::vector<std::shared_ptr<Framed>> framed;
};

// Sets not yet ended, now; (unused); sets given back after they ended and
// slots they held, since the start.
std::array<std::atomic<u64>, 4> g_sets{};
std::atomic<u64> g_serials{1};

// What ended and waits (retire): a kept view (its staged slot and host
// resource go when it is dropped), or a set of views of per-frame memory
// with its slots and resources. Dropped when the last list that may name it
// has ended: the slots are given back and the resources let go then.
class Ended {
 public:
  explicit Ended(std::shared_ptr<KeptView> kept) noexcept : kept_(std::move(kept)) {}
  explicit Ended(SetInner set) noexcept : set_(std::move(set)), is_set_(true) {}
  Ended(Ended&& o) noexcept : kept_(std::move(o.kept_)), set_(std::move(o.set_)), is_set_(std::exchange(o.is_set_, false)) {}
  Ended& operator=(Ended&& o) noexcept {
    if (this != &o) {
      end();
      kept_ = std::move(o.kept_);
      set_ = std::move(o.set_);
      is_set_ = std::exchange(o.is_set_, false);
    }
    return *this;
  }
  ~Ended() { end(); }
  [[nodiscard]] bool is_set() const noexcept { return is_set_; }

 private:
  void end() {
    kept_.reset();
    if (!std::exchange(is_set_, false)) return;
    SetInner inner = std::move(set_);
    set_ = SetInner{};
    g_sets[2].fetch_add(1, std::memory_order_relaxed);
    g_sets[3].fetch_add(inner.slots.size(), std::memory_order_relaxed);
    if (Heap* const h = heap(); h != nullptr && !inner.slots.empty()) {
      for (const std::shared_ptr<Framed>& f : inner.framed) {
        // As ~KeptView. (These views are of placed memory, described in the
        // view itself: no title object is asked.)
        host::null_for(f->view, cpu(*h, f->slot));
        host::write_shift(h->shifts.get(), f->index, 0);
        h->framed[f->slot].store(nullptr, std::memory_order_relaxed);
      }
      const std::lock_guard lock(h->free_mu);
      h->free.insert(h->free.end(), inner.slots.begin(), inner.slots.end());
    }
    inner.framed.clear();
    // A running submission may still read them.
    for (host::Kept& resource : inner.resources) retire_release(std::move(resource));
  }

  std::shared_ptr<KeptView> kept_;
  SetInner set_;
  bool is_set_ = false;
};

std::mutex g_order_mu;
detail::Order<Ended> g_order;

// Lets go the ended views and sets no live list can find any more: a burst
// on the releasing thread, not on the thread that records or submits.
void let_go(std::vector<Ended> ready) {
  if (ready.size() >= kReapedFrom && g_hooks.host_reap_now != nullptr)
    g_hooks.host_reap_now(std::make_shared<std::vector<Ended>>(std::move(ready)));
  // (Else dropped here.)
}

std::atomic<bool> g_said_waiting{false};

// Retire ended sets or detached views under one lock. Move directly into
// the order so the caller can keep just the view references in its batch.
template <class T>
void retire_all(std::span<T> ended) {
  if (ended.empty()) return;
  std::vector<Ended> ready;
  {
    const std::lock_guard lock(g_order_mu);
    const u64 stamp = g_order.serial;
    usize sets = 0;
    for (T& item : ended) {
      const auto& entry = g_order.ended.emplace_back(stamp, std::move(item));
      if (entry.second.is_set()) ++sets;
    }
    if (sets != 0) count_n(detail::kNEndedSets, sets);
    if (ended.size() != sets) count_n(detail::kNEndedViews, ended.size() - sets);
    ready = g_order.ready();
    // (A list that stays live holds back everything that ends after it:
    // said once.)
    if (g_order.ended.size() > kWaitingMost && !g_said_waiting.exchange(true)) {
      const u64 age = g_order.serial - (g_order.live.empty() ? g_order.serial : *g_order.live.begin());
      log_text(Level::Warn, kModule,
               std::format("staged views: ended views and sets wait for a list made live that many lists ago, their "
                           "slots are not given back while it is live waiting={} lists={}",
                           g_order.ended.size(), age));
    }
  }
  let_go(std::move(ready));
}

// `ended`, which answers no more to any look begun from now on (the caller
// made it so before this call), waits from now on: stamped with the last
// serial given, it is given back once no live list has a serial at or below
// the stamp (at once if none has).
void retire(Ended ended) { retire_all(std::span<Ended>(&ended, 1)); }
void retire(std::shared_ptr<KeptView> kept) { retire(Ended(std::move(kept))); }

// The staging slots of the views one thread made of per-frame memory while
// it had this set, the views, and the host resources they show, each once.
// The thread holds its current set (and a change looking through the sets,
// for the while it looks): when it lets go, the set ends, its slots
// answering no more, and its slots, views and resources wait together as a
// staged view does.
struct FrameSet {
  // Its number, never 0 and never another set's.
  const u64 serial;
  std::mutex mu;
  SetInner inner;

  explicit FrameSet(u64 s) noexcept : serial(s) {}
  FrameSet(const FrameSet&) = delete;
  FrameSet& operator=(const FrameSet&) = delete;
  // The set ends: its slots answer no more (their owners cleared), and only
  // then do they wait, with its views and resources.
  ~FrameSet() {
    SetInner taken = std::move(inner);
    g_sets[0].fetch_sub(1, std::memory_order_relaxed);
    if (Heap* const h = heap())
      for (const u32 slot : taken.slots) h->owner[slot].store(0, std::memory_order_release);
    retire(Ended(std::move(taken)));
  }

  // The set has `framed`, in its slot, showing `resource`: its place in the
  // set. The slot is the set's from here on, and the view is found there
  // (stored first: a bind that finds the owner finds the view).
  std::pair<std::shared_ptr<Framed>, u32> add(Heap& h, Framed framed, host::Kept resource);
};

// The sets not ended: what a change looks through.
std::mutex g_open_sets_mu;
std::vector<std::weak_ptr<FrameSet>> g_open_sets;
// The memory every set's views lie in, since the start: from the lowest
// start to the highest end.
std::atomic<u64> g_framed_from{~u64{0}};
std::atomic<u64> g_framed_to{0};

std::shared_ptr<FrameSet> new_set() {
  g_sets[0].fetch_add(1, std::memory_order_relaxed);
  auto set = std::make_shared<FrameSet>(g_serials.fetch_add(1, std::memory_order_relaxed));
  const std::lock_guard lock(g_open_sets_mu);
  std::erase_if(g_open_sets, [](const std::weak_ptr<FrameSet>& s) { return s.expired(); });
  g_open_sets.push_back(set);
  return set;
}

std::pair<std::shared_ptr<Framed>, u32> FrameSet::add(Heap& h, Framed framed, host::Kept resource) {
  const u32 slot = framed.slot;
  // Before it is among the set's views: a change that does not find it
  // there, or that found its memory outside all the sets' views, was told
  // before the making's check. (Each only ever moves outward.)
  // The bounds publication and the final sequence check must be ordered
  // against changed() incrementing the sequence and then checking bounds.
  // Reuse the initial load as the expected value on the uncommon update.
  u64 low = g_framed_from.load();
  while (framed.range.first < low && !g_framed_from.compare_exchange_weak(low, framed.range.first)) {
  }
  u64 high = g_framed_to.load();
  while (framed.range.second > high && !g_framed_to.compare_exchange_weak(high, framed.range.second)) {
  }
  auto shared = std::make_shared<Framed>(std::move(framed));
  h.framed[slot].store(shared.get(), std::memory_order_release);
  h.owner[slot].store(serial, std::memory_order_release);
  const std::lock_guard lock(mu);
  inner.slots.push_back(slot);
  if (resource) {
    bool held = false;
    for (const host::Kept& r : inner.resources) {
      if (r.get() == resource.get()) {
        held = true;
        break;
      }
    }
    if (!held) inner.resources.push_back(std::move(resource));
  }
  inner.framed.push_back(shared);
  return {std::move(shared), static_cast<u32>(inner.framed.size() - 1)};
}

// Changes of the host copies buffer views find by address: a count, and the
// last kLog of them as (count after it, start, end).
std::atomic<u64> g_seq{0};
std::mutex g_changes_mu;
struct Change {
  u64 seq, start, end;
};
std::deque<Change> g_changes;

std::atomic<u64> g_moved{0};
void moved_now() noexcept { g_moved.fetch_add(1, std::memory_order_release); }

// The kept views of table entries, by the entry's index, in pages made at
// their first use.
struct Entry {
  // The record words it answers and its slot: the generation (with kTexture
  // for what it views) above, the heap slot below; 0 none.
  std::atomic<u64> key{0};
  // The frame of its last use plus one (written at most once a frame); 0:
  // it holds no view.
  std::atomic<u64> used{0};
  // Its kept view, made and let go under this lock.
  std::mutex kept_mu;
  std::shared_ptr<KeptView> kept;
  // Where `kept` is, for a bind to read with no lock: stored before the key
  // that names its slot, and cleared or replaced before the view is let go;
  // null none.
  std::atomic<const KeptView*> view{nullptr};
  // Of an entry of the placed table: the generation it is given out at (0:
  // never given), moved when it ends (left).
  std::atomic<u32> generation{0};
};
constexpr usize kPage = detail::kPageEntries;
constexpr usize kPages = usize{1} << 10;

// Entries by index, in pages made at their first use.
struct Table {
  std::array<std::atomic<Entry*>, kPages> pages{};

  // Entry `i`, its page made now if it is not yet; none past the table.
  Entry* entry(u32 i) {
    const usize p = i / kPage;
    if (p >= kPages) return nullptr;
    Entry* page = pages[p].load(std::memory_order_acquire);
    if (page == nullptr) {
      Entry* const made = new Entry[kPage];
      if (pages[p].compare_exchange_strong(page, made, std::memory_order_acq_rel)) {
        page = made;
      } else {
        delete[] made;
      }
    }
    return &page[i % kPage];
  }
  // Entry `i`, if its page is made.
  Entry* made(u32 i) noexcept {
    const usize p = i / kPage;
    if (p >= kPages) return nullptr;
    Entry* const page = pages[p].load(std::memory_order_acquire);
    return page == nullptr ? nullptr : &page[i % kPage];
  }
};

Table g_table;
// The entries of the views of placed memory whose end is told (shader views
// of placed textures and of mip handles, views of the pieces of streamed
// buffers), by the number their records carry.
Table g_placed_table;

using detail::answers;
using detail::Ranged;

// The table's kept views with a range: by entry index, with the generation
// the view answers; the same of the placed table's.
struct RangedEntries {
  std::mutex mu;
  std::optional<Ranged<u32, u32>> ranged;
};
RangedEntries g_ranged;
RangedEntries g_ranged_entries;

// Which records name which entries of the placed table.
using Records = std::unordered_map<u64, std::pair<u32, u32>, KeyHash>;
using Places = std::map<u64, std::vector<std::pair<u32, u64>>>;
// The records the map has buckets for from its start.
constexpr usize kRecordsFirst = usize{1} << 14;
// Nodes of each map kept, at most, for the entries given out next; a place's
// node is kept only if its list never grew past kSpareEntries.
constexpr usize kSpareMost = usize{1} << 13;
constexpr usize kSpareEntries = 8;
struct Named {
  // By the record's words: the entry and the generation it was given out at.
  Records by_record;
  // By the address the view names: the entries given out there, with their
  // records' words.
  Places by_place;
  std::vector<u32> free;
  // Entries never given out start here.
  u32 next = 0;
  // Nodes `left` took out of the two maps, for `named` to put back under
  // another key: no allocation at an entry given out after one ended. (A
  // place's node here has an empty list.)
  std::vector<Records::node_type> spare_records;
  std::vector<Places::node_type> spare_places;

  Named() {
    by_record.reserve(kRecordsFirst);
    spare_records.reserve(kSpareMost);
    spare_places.reserve(kSpareMost);
  }

  // The record of words `key`, added now with no entry if there is none
  // (true then): one lookup.
  std::pair<Records::iterator, bool> add_record(u64 key) {
    if (spare_records.empty()) return by_record.try_emplace(key);
    Records::node_type node = std::move(spare_records.back());
    spare_records.pop_back();
    node.key() = key;
    node.mapped() = std::pair<u32, u32>{};
    auto put = by_record.insert(std::move(node));
    // (Its room is there still: it was taken from there.)
    if (!put.inserted) spare_records.push_back(std::move(put.node));
    return {put.position, put.inserted};
  }

  // The record of words `key` is no more; its node is kept.
  void drop_record(u64 key) {
    Records::node_type node = by_record.extract(key);
    if (!node.empty() && spare_records.size() < kSpareMost) spare_records.push_back(std::move(node));
  }

  // Entry `i` of record words `key` is given out at `at`: last of those
  // there.
  void add_place(u64 at, u32 i, u64 key) {
    auto found = by_place.lower_bound(at);
    if (found == by_place.end() || found->first != at) {
      if (spare_places.empty()) {
        found = by_place.try_emplace(found, at);
      } else {
        Places::node_type node = std::move(spare_places.back());
        spare_places.pop_back();
        node.key() = at;
        found = by_place.insert(found, std::move(node));
      }
    }
    found->second.emplace_back(i, key);
  }

  // A place's node taken out of the map, its entries ended: kept, its list
  // emptied, for another place.
  void keep_place(Places::node_type node) {
    std::vector<std::pair<u32, u64>>& entries = node.mapped();
    if (entries.capacity() > kSpareEntries || spare_places.size() >= kSpareMost) return;
    entries.clear();
    spare_places.push_back(std::move(node));
  }
};
std::mutex g_named_mu;
std::optional<Named> g_named;

// The kept views of placed memory, in kShards maps by the record's hash. A
// record's map is locked while its view is made, so it is made once.
constexpr usize kShards = 64;
using Map = std::unordered_map<u64, std::shared_ptr<KeptView>, KeyHash>;
struct alignas(64) Shard {
  std::shared_mutex mu;
  std::optional<Map> map;
};
std::array<Shard, kShards> g_shared;
// The views of the shards with a range: by the record's words, with the
// view (the map's lock first, then this one; `changed` takes this one
// alone).
std::mutex g_ranged_placed_mu;
std::optional<Ranged<u64, std::shared_ptr<KeptView>>> g_ranged_placed;

// Takes the view kept under record words `key` out of the placed index, for
// the caller to let go. Called with the record's map locked.
std::shared_ptr<KeptView> unranged(u64 key) {
  const std::lock_guard lock(g_ranged_placed_mu);
  if (!g_ranged_placed) return nullptr;
  auto was = g_ranged_placed->remove(key);
  return was ? std::move(*was) : nullptr;
}

Shard& shard(u64 key) noexcept {
  KeyHasher h;
  h.write_u64(key);
  return g_shared[static_cast<usize>(h.finish() >> 40) % kShards];
}

using detail::Carried;

// The slot record `r` carries, if it carries one whose set has it still.
std::optional<Carried> carried(const Record& r) noexcept {
  const u32 slot = r.carried[0], lo = r.carried[1], hi = r.carried[2], position = r.carried[3], check = r.carried[4];
  if (check == 0 || position == detail::kEntry || position == detail::kBytes) return std::nullopt;
  Heap* const h = heap();
  if (h == nullptr) return std::nullopt;
  if (h->base + slot < h->base) return std::nullopt;
  const Carried c{h->base + slot, slot, u64{lo} | u64{hi} << 32, position};
  if (detail::carried_words(r, c)[4] != check || c.serial == 0) return std::nullopt;
  if (slot >= h->slots) return std::nullopt;
  if (h->owner[slot].load(std::memory_order_acquire) != c.serial) return std::nullopt;
  return c;
}

// The view of per-frame memory in carried slot `c` of a record, whose set
// had it at `carried`'s look. That look was a live list's: the slot and the
// view there stay until the list ends, so the view found by the slot is the
// set's.
std::optional<Taken> take_carried(const Carried& c) noexcept {
  Heap* const h = heap();
  if (h == nullptr || c.slot >= h->slots) return std::nullopt;
  const Framed* const framed = h->framed[c.slot].load(std::memory_order_acquire);
  if (framed == nullptr || framed->slot != c.slot) return std::nullopt;
  return Taken(framed, Found::Carried, false);
}

// The frame number a use is noted at.
u64 now_frame() noexcept { return frame::current() + 1; }

// A use at frame `now` noted in `used`: written only if it is another
// frame's.
void touch(std::atomic<u64>& used, u64 now) noexcept {
  if (used.load(std::memory_order_relaxed) != now) used.store(now, std::memory_order_relaxed);
}

// Whether kept view `k` is the one an entry whose key is `key` answers with
// for records of `generation` (`words`: of an entry of the placed table, the
// record's words, whose view it must be).
bool kept_answers(const KeptView& k, u64 key, u32 generation, std::optional<u64> words) noexcept {
  return answers(key, generation) && k.staged.index == static_cast<u32>(key) &&
         (words ? k.key == *words : static_cast<u32>(k.key >> 32) == generation);
}

// The kept view entry `e` answers with, its key being `key`: read from the
// entry's place for it with no lock. For a live list's look.
const KeptView* kept_answering(const Entry& e, u64 key, u32 generation, std::optional<u64> words) noexcept {
  if (!answers(key, generation)) return nullptr;
  const KeptView* const kept = e.view.load(std::memory_order_acquire);
  return kept != nullptr && kept_answers(*kept, key, generation, words) ? kept : nullptr;
}

// Puts `kept`, made under entry `e`'s lock, in the entry under key `fresh`:
// its place first, then the key, so a bind that reads the key finds the
// place. The view it replaces, if any: it answers no more once this returns,
// and the caller retires it.
std::shared_ptr<KeptView> put_kept(Entry& e, const std::shared_ptr<KeptView>& kept, u64 fresh, u64 now) {
  std::shared_ptr<KeptView> old = std::exchange(e.kept, kept);
  e.view.store(kept.get(), std::memory_order_release);
  e.used.store(now, std::memory_order_relaxed);
  const u64 was = e.key.exchange(fresh, std::memory_order_acq_rel);
  if (was != 0 && was != fresh) moved_now();
  return old;
}

Got staged(Taken taken) {
  Got g;
  g.kind = Got::Kind::Staged;
  g.taken = taken;
  return g;
}
Got with_view(Got::Kind kind, View view) {
  Got g;
  g.kind = kind;
  g.view = std::move(view);
  return g;
}
Got gone() { return Got{}; }

// Whether `view` is one the list makes itself.
bool is_other(const View& view) noexcept {
  return std::holds_alternative<Constant>(view) || std::holds_alternative<Sampler>(view) ||
         std::holds_alternative<ConsoleSampler>(view);
}

// What a view whose making was refused views, for the report.
usize refused_kind(const View& view) {
  const auto buffer = [](usize r) { return usize{resource::buffer_bytes(object_of(r)).has_value()}; };
  if (const auto* const s = std::get_if<Shader>(&view)) return buffer(s->resource);
  if (const auto* const u = std::get_if<Unordered>(&view)) return 2 + buffer(u->resource);
  if (const auto* const p = std::get_if<Placed>(&view); p != nullptr && p->resource[0] == kBuffer) return 4;
  return 5;
}

// A change during creation stops later binds from finding this slot, but
// this bind still uses it. Keep its actual copy even if another copy now
// answers at the same address. Only cache lookups covered by the watch.
std::optional<Resolved> resolved_for(host::BufferCopy& copy, std::pair<u64, u64> range) {
  if (!copy.shadow || copy.by.first < range.first ||
      sat_add(copy.by.first, std::max<u64>(copy.by.second, 1)) > range.second)
    return std::nullopt;
  return Resolved{std::move(copy.shadow), copy.address, copy.len};
}

// A thread's own: the staging slots it took and has not used, its set of
// views of per-frame memory, and the views it made at a bind in that set.
struct Mine {
  std::mutex mu;
  std::vector<u32> slots;
  std::shared_ptr<FrameSet> set;
  // The frame it began `set` in.
  u64 framed_in = 0;
  // The views of per-frame memory it made at a bind since it began `set`,
  // by record words.
  FlatMap<u64, std::shared_ptr<Framed>> fallback;
  // The views it made in `set`.
  usize made = 0;
  // The graphics heap's runs, as of `heap_told` reservations told.
  std::vector<std::pair<u64, u64>> heap;
  u64 heap_told = ~u64{0};

  // Before a view of per-frame memory is made or looked for: another set at
  // a new frame, and the graphics heap's runs as told.
  void begin() {
    const u64 frame = frame::current();
    if (frame != framed_in || made >= kFramedMost) next_set(frame);
    const u64 told = g_hooks.regions_told != nullptr ? g_hooks.regions_told() : 0;
    if (told != heap_told) {
      heap_told = told;
      heap = g_hooks.regions_graphics_heap != nullptr ? g_hooks.regions_graphics_heap()
                                                      : std::vector<std::pair<u64, u64>>{};
    }
  }

  // Ends the thread's set of views of per-frame memory and begins another.
  void next_set(u64 frame) {
    framed_in = frame;
    if (made == 0) return;
    made = 0;
    fallback.clear_bounded(usize{256} << 10);
    set = new_set();
    count(detail::kNSets);
  }

  // A staging slot: one of the thread's, or of a block newly taken.
  std::optional<u32> slot(Heap& h) {
    if (!slots.empty()) {
      const u32 s = slots.back();
      slots.pop_back();
      return s;
    }
    {
      const std::lock_guard lock(h.free_mu);
      const usize n = h.free.size() < kBlock ? h.free.size() : kBlock;
      const usize at = h.free.size() - n;
      slots.insert(slots.end(), h.free.begin() + static_cast<std::ptrdiff_t>(at), h.free.end());
      h.free.resize(at);
    }
    if (slots.empty()) {
      const u32 first = h.next.fetch_add(kBlock, std::memory_order_relaxed);
      if (first + kBlock < first || first + kBlock > h.slots) {
        h.next.fetch_sub(kBlock, std::memory_order_relaxed);
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
          log_text(Level::Warn, kModule,
                   std::format("staged views: the staged region is full; views are made at single slots of their "
                               "lists slots={}",
                               h.slots));
        return std::nullopt;
      }
      for (u32 s = first; s < first + kBlock; ++s) slots.push_back(s);
    }
    const u32 s = slots.back();
    slots.pop_back();
    return s;
  }

  // Makes `view`, a placed buffer view of per-frame memory `range`, in a
  // slot of the thread's set: it and its place in the set; what the list's
  // entry is instead if it cannot.
  std::expected<std::pair<std::shared_ptr<Framed>, u32>, Got> frame(Heap& h, View view, std::pair<u64, u64> range) {
    const std::optional<u32> got = slot(h);
    if (!got) {
      count(detail::kNDirect);
      return std::unexpected(with_view(Got::Kind::Direct, std::move(view)));
    }
    const u32 slot = *got;
    // Before the making: a change it does not see comes after.
    const u64 stamp = g_seq.load();
    host::BufferCopy owner;
    std::optional<host::MadeView> made_view = host::make(view, cpu(h, slot), &owner);
    if (!made_view) {
      slots.push_back(slot);
      count(detail::kNRefused + refused_kind(view));
      return std::unexpected(with_view(Got::Kind::Refused, std::move(view)));
    }
    host::write_shift(h.shifts.get(), h.base + slot, made_view->shift);
    Framed framed{std::move(view), slot, h.base + slot, range, stamp, resolved_for(owner, range)};
    auto added = set->add(h, std::move(framed), std::move(made_view->kept));
    ++made;
    // A change told while it was made that meets it: its slot is not its
    // set's. (A change told after this look finds it in its set.)
    if (g_seq.load() != stamp && met_since(stamp, range)) {
      u64 expect = set->serial;
      if (h.owner[slot].compare_exchange_strong(expect, 0, std::memory_order_acq_rel, std::memory_order_relaxed))
        moved_now();
      count(detail::kNMetWhileMade);
    }
    return added;
  }
};

std::mutex g_mines_mu;
std::vector<std::shared_ptr<Mine>> g_mines;

Mine& mine() {
  thread_local const std::shared_ptr<Mine> t_mine = [] {
    auto m = std::make_shared<Mine>();
    m->set = new_set();
    const std::lock_guard lock(g_mines_mu);
    g_mines.push_back(m);
    return m;
  }();
  return *t_mine;
}

// `f` with the calling thread's own locked (by that thread, and by the
// submitting thread's sweep, which only tries).
template <class F>
auto with_mine(F&& f) {
  Mine& m = mine();
  const std::lock_guard lock(m.mu);
  return f(m);
}

// Makes `view`'s host view in a staging slot, as a kept view of record words
// `key`; what the list's entry is instead if it cannot.
std::expected<std::shared_ptr<KeptView>, Got> make_kept(View view, u64 key) {
  Heap* const h = heap();
  if (h == nullptr) {
    count(detail::kNDirect);
    return std::unexpected(with_view(Got::Kind::Direct, std::move(view)));
  }
  const std::optional<u32> got = with_mine([h](Mine& m) { return m.slot(*h); });
  if (!got) {
    count(detail::kNDirect);
    return std::unexpected(with_view(Got::Kind::Direct, std::move(view)));
  }
  const u32 slot = *got;
  const usize at = cpu(*h, slot);
  // Before the making: a change it does not see comes after.
  const u64 stamp = g_seq.load();
  const bool null = of_nothing(view);
  // With the bytes its raw view begins early by, for the slot's entry in the
  // heap's table of shifts.
  host::Kept resource;
  host::BufferCopy owner;
  if (std::optional<host::MadeView> made = host::make(view, at, &owner)) {
    host::write_shift(h->shifts.get(), h->base + slot, made->shift);
    resource = std::move(made->kept);
  } else if (null) {
    // The title's own null view: the host's null view of its kind, staged
    // like any other.
    host::null_for(view, at);
    host::write_shift(h->shifts.get(), h->base + slot, 0);
  } else {
    with_mine([slot](Mine& m) { m.slots.push_back(slot); });
    count(detail::kNRefused + refused_kind(view));
    return std::unexpected(with_view(Got::Kind::Refused, std::move(view)));
  }
  const std::optional<std::pair<u64, u64>> range = detail::range(view);
  const auto* const as_placed = std::get_if<Placed>(&view);
  const bool placed = as_placed != nullptr;
  const bool buffer =
      range.has_value() && !(placed && !as_placed->unordered && as_placed->resource[0] != kBuffer);
  if (null)
    count(detail::kNNulls);
  else
    count(detail::kNMade + usize{placed} * 2 + usize{!buffer});
  std::optional<Resolved> resolved;
  if (range && buffer) resolved = resolved_for(owner, *range);
  // Of a texture view, what a use of it finds it to be, as `readable` would
  // find it now: kept if it holds no host resource but the one the view's
  // own holds.
  std::optional<host::TextureUse> texture;
  if (!buffer && !null) texture = host::texture_use(view);
  if (texture && !(texture->side.twin == nullptr &&
                   (texture->side.copy == nullptr || (resource && texture->side.copy->texture == resource.get()))))
    texture.reset();
  auto kept = std::make_shared<KeptView>(slot, h->base + slot, std::move(resource), std::move(view));
  kept->key = key;
  kept->range = range;
  kept->stamp = stamp;
  kept->resolved = std::move(resolved);
  kept->texture = std::move(texture);
  return kept;
}

// The kept view of table entry `i` at `generation`, found or made now.
Got take_kept(u32 i, u32 generation) {
  const u64 now = now_frame();
  Entry* const e = g_table.entry(i);
  if (e == nullptr) {
    // Past the table: made at a single slot of the list's.
    std::optional<View> view = view_at(i, generation);
    if (!view) return gone();
    if (is_other(*view)) return with_view(Got::Kind::Other, std::move(*view));
    count(detail::kNDirect);
    return with_view(Got::Kind::Direct, std::move(*view));
  }
  if (const KeptView* const kept = kept_answering(*e, e->key.load(std::memory_order_acquire), generation, std::nullopt)) {
    touch(e->used, now);
    return staged(Taken(kept, Found::Table, false));
  }
  // Made here, under the entry's lock (once, whoever asks meanwhile).
  std::unique_lock held(e->kept_mu);
  const u64 key = e->key.load(std::memory_order_acquire);
  if (e->kept != nullptr && kept_answers(*e->kept, key, generation, std::nullopt)) {
    touch(e->used, now);
    return staged(Taken(e->kept.get(), Found::Table, false));
  }
  std::optional<View> view = view_at(i, generation);
  if (!view) {
    count(detail::kNGone);
    return gone();
  }
  if (is_other(*view)) return with_view(Got::Kind::Other, std::move(*view));
  auto made = make_kept(std::move(*view), u64{generation} << 32 | u64{i});
  if (!made) return std::move(made.error());
  const std::shared_ptr<KeptView> kept = std::move(*made);
  u32 flags = 0;
  if (host::is_texture_view(kept->view)) flags |= kTexture;
  const u64 fresh = u64{generation | flags} << 32 | u64{kept->staged.index};
  std::shared_ptr<KeptView> old;
  // The entry lock also protects sweep's removal from the range index.
  // No range to add or remove means no shared index update.
  if (kept->range || (e->kept && e->kept->range)) {
    const std::lock_guard lock(g_ranged.mu);
    if (!g_ranged.ranged) g_ranged.ranged.emplace();
    // A change told while it was made (after the stamp) that meets it: this
    // bind uses it, no other finds it, and it ends now, counted as moved.
    if (kept->range && g_seq.load() != kept->stamp && met_since(kept->stamp, *kept->range)) {
      moved_now();
      count(detail::kNMetWhileMade);
      retire(kept);
      return staged(Taken(kept.get(), Found::Table, true));
    }
    if (kept->range)
      (void)g_ranged.ranged->insert(i, generation, kept->range->first, kept->range->second);
    else
      (void)g_ranged.ranged->remove(i);
    old = put_kept(*e, kept, fresh, now);
  } else {
    old = put_kept(*e, kept, fresh, now);
  }
  held.unlock();
  if (old != nullptr) retire(std::move(old));
  // Its resource released while it was made (`forgot` found its key not yet
  // there): forgotten here.
  if (!view_at(i, generation)) {
    u64 expect = fresh;
    if (e->key.compare_exchange_strong(expect, 0, std::memory_order_acq_rel, std::memory_order_relaxed)) moved_now();
  }
  return staged(Taken(kept.get(), Found::Table, true));
}

// The staged view of placed record `i`, `generation` that carries no slot
// (or one its set has no more): of per-frame memory, the binding thread's
// own view in its set, else a kept view of placed memory; found, or with
// `make` made now.
Got take_placed(u32 i, u32 generation, bool make) {
  const u64 key = u64{generation} << 32 | u64{i};
  std::optional<Got> framed = with_mine([&](Mine& m) -> std::optional<Got> {
    m.begin();
    const std::optional<u64> address = placed_address(i, generation);
    if (!address) return std::nullopt;
    if (!detail::within(m.heap, *address, *address + 1)) return std::nullopt;
    Heap* const h = heap();
    if (h == nullptr) return std::nullopt;
    if (auto* const f = m.fallback.find(key);
        f != nullptr && h->owner[(*f)->slot].load(std::memory_order_acquire) == m.set->serial) {
      count(detail::kNFallbackFound);
      return staged(Taken(f->get(), Found::Fallback, false));
    }
    if (!make) return gone();
    // Made again in another slot if a change met it (the old one stays its
    // set's until the set goes).
    std::optional<View> view = view_at(i, generation);
    if (!view) return std::nullopt;
    const auto range = detail::range(*view);
    if (!range || !detail::within(m.heap, range->first, range->second)) return std::nullopt;
    if (const auto* const p = std::get_if<Placed>(&*view); p == nullptr || p->resource[0] != kBuffer)
      return std::nullopt;
    auto made = m.frame(*h, std::move(*view), *range);
    if (!made) return std::move(made.error());
    count(detail::kNFallbackMade);
    const Taken taken(made->first.get(), Found::Fallback, true);
    m.fallback.insert_or_assign(key, std::move(made->first));
    return staged(taken);
  });
  if (framed) return std::move(*framed);
  // (A placed texture, or a view that runs past the heap: kept across
  // frames, by address.)
  const u64 now = now_frame();
  Shard& s = shard(key);
  {
    const std::shared_lock rd(s.mu);
    if (s.map) {
      if (const auto found = s.map->find(key); found != s.map->end()) {
        if (!found->second->met.load(std::memory_order_acquire)) {
          touch(found->second->used, now);
          return staged(Taken(found->second.get(), Found::Fallback, false));
        }
      } else if (!make) {
        return gone();
      }
    } else if (!make) {
      return gone();
    }
  }
  // Recheck the entry after taking the writer lock. Another binding thread
  // may already have replaced the missing or stale view.
  const std::unique_lock writer(s.mu);
  if (!s.map) s.map.emplace();
  if (const auto found = s.map->find(key); found != s.map->end()) {
    // (A change that met its range said so on it, `changed`.)
    if (!found->second->met.load(std::memory_order_acquire)) {
      touch(found->second->used, now);
      return staged(Taken(found->second.get(), Found::Fallback, false));
    }
    // Out of its map and its index, it ends.
    std::shared_ptr<KeptView> stale = std::move(found->second);
    s.map->erase(found);
    const std::shared_ptr<KeptView> ranged = unranged(key);
    retire(std::move(stale));
    count(detail::kNStale);
  }
  if (!make) return gone();
  std::optional<View> view = view_at(i, generation);
  if (!view) {
    count(detail::kNGone);
    return gone();
  }
  auto made = make_kept(std::move(*view), key);
  if (!made) return std::move(made.error());
  const std::shared_ptr<KeptView> kept = std::move(*made);
  if (kept->range) {
    std::unique_lock ranged(g_ranged_placed_mu);
    // A change told while it was made (after the stamp) that meets it: this
    // bind uses it, no other finds it, and it ends now, counted as moved.
    if (g_seq.load() != kept->stamp && met_since(kept->stamp, *kept->range)) {
      moved_now();
      count(detail::kNMetWhileMade);
      retire(kept);
      return staged(Taken(kept.get(), Found::Fallback, true));
    }
    // (One left in the index under the record's words is in no map: no look
    // finds it.)
    if (!g_ranged_placed) g_ranged_placed.emplace();
    auto was = g_ranged_placed->insert(key, kept, kept->range->first, kept->range->second);
    ranged.unlock();
    if (was && *was != nullptr) retire(std::move(*was));
  }
  kept->used.store(now, std::memory_order_relaxed);
  // (None is there: the map was found without one, under its lock.)
  if (auto [at, fresh] = s.map->try_emplace(key, kept); !fresh) {
    std::shared_ptr<KeptView> was = std::exchange(at->second, kept);
    retire(std::move(was));
  }
  return staged(Taken(kept.get(), Found::Fallback, true));
}

// The staged view of placed record `r`, which carries no slot of a view of
// per-frame memory: the kept view of the entry it carries (the placed
// table), found, or with `make` made now, as take_kept does a table entry's;
// by the record's words (take_placed) if it carries no entry or one that
// ended.
Got take_entry(const Record& r, bool make) {
  const auto carried_e = detail::carried_entry(r);
  if (!carried_e) return take_placed(r.i, r.generation, make);
  const auto [i, generation] = *carried_e;
  Entry* const e = g_placed_table.made(i);
  if (e == nullptr) return take_placed(r.i, r.generation, make);
  const u64 words = u64{r.generation} << 32 | u64{r.i};
  const u64 now = now_frame();
  if (const KeptView* const kept = kept_answering(*e, e->key.load(std::memory_order_acquire), generation, words)) {
    touch(e->used, now);
    return staged(Taken(kept, Found::Table, false));
  }
  // Made here, under the entry's lock (once, whoever asks meanwhile).
  std::unique_lock held(e->kept_mu);
  const u64 key = e->key.load(std::memory_order_acquire);
  if (e->kept != nullptr && kept_answers(*e->kept, key, generation, words)) {
    touch(e->used, now);
    return staged(Taken(e->kept.get(), Found::Table, false));
  }
  // The entry ended since the record was written (left): the record names
  // its view by its words.
  if (e->generation.load(std::memory_order_acquire) != generation) {
    held.unlock();
    count(detail::kNNamedGone);
    return take_placed(r.i, r.generation, make);
  }
  if (!make) return gone();
  std::optional<View> view = view_at(r.i, r.generation);
  if (!view) {
    count(detail::kNGone);
    return gone();
  }
  auto made = make_kept(std::move(*view), words);
  if (!made) return std::move(made.error());
  const std::shared_ptr<KeptView> kept = std::move(*made);
  u32 flags = 0;
  if (host::is_texture_view(kept->view)) flags |= kTexture;
  const u64 fresh = u64{generation | flags} << 32 | u64{kept->staged.index};
  std::shared_ptr<KeptView> old;
  // The entry lock also protects sweep's removal from the range index.
  // No range to add or remove means no shared index update.
  if (kept->range || (e->kept && e->kept->range)) {
    const std::lock_guard lock(g_ranged_entries.mu);
    if (!g_ranged_entries.ranged) g_ranged_entries.ranged.emplace();
    // As take_kept: a change told while it was made that meets it.
    if (kept->range && g_seq.load() != kept->stamp && met_since(kept->stamp, *kept->range)) {
      moved_now();
      count(detail::kNMetWhileMade);
      retire(kept);
      return staged(Taken(kept.get(), Found::Table, true));
    }
    if (kept->range)
      (void)g_ranged_entries.ranged->insert(i, generation, kept->range->first, kept->range->second);
    else
      (void)g_ranged_entries.ranged->remove(i);
    old = put_kept(*e, kept, fresh, now);
  } else {
    old = put_kept(*e, kept, fresh, now);
  }
  held.unlock();
  if (old != nullptr) retire(std::move(old));
  // The entry ended while its view was made (left found its key not yet
  // there): forgotten here.
  if (e->generation.load(std::memory_order_acquire) != generation) {
    u64 expect = fresh;
    if (e->key.compare_exchange_strong(expect, 0, std::memory_order_acq_rel, std::memory_order_relaxed)) moved_now();
  }
  return staged(Taken(kept.get(), Found::Table, true));
}

// Clears the keys of `table`'s entries whose range in `ranged` meets
// [start, end): they answer no more.
void clear_met(RangedEntries& ranged, Table& table, u64 start, u64 end, usize looked_as) {
  const std::lock_guard lock(ranged.mu);
  if (!ranged.ranged) return;
  const auto [looked, searched] = ranged.ranged->meeting(start, end, [&table](u32 i, const u32& generation) {
    if (Entry* const e = table.made(i)) {
      u64 key = e->key.load(std::memory_order_acquire);
      if (answers(key, generation) &&
          e->key.compare_exchange_strong(key, 0, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        moved_now();
        count(detail::kNCleared);
      }
    }
  });
  count_n(looked_as, looked);
  count_n(detail::kNSearched, searched);
}

std::atomic<u64> g_tables_swept{0}, g_swept{0};

}  // namespace

void set_stage_hooks(const StageHooks& hooks) noexcept { g_hooks = hooks; }
const StageHooks& stage_hooks() noexcept { return g_hooks; }

void use_region(ID3D12DescriptorHeap* heap_object, usize cpu_at, u32 step, u32 base, u32 slots,
                const std::shared_ptr<host::Shifts>& shifts) {
  auto made = std::make_unique<Heap>();
  made->heap = heap_object;
  made->cpu = cpu_at + usize{base} * usize{step};
  made->step = step;
  made->shifts = shifts;
  made->base = base;
  made->slots = slots;
  made->owner = std::make_unique<std::atomic<u64>[]>(slots);
  made->framed = std::make_unique<std::atomic<const Framed*>[]>(slots);
  for (u32 s = 0; s < slots; ++s) {
    made->owner[s].store(0, std::memory_order_relaxed);
    made->framed[s].store(nullptr, std::memory_order_relaxed);
  }
  Heap* expect = nullptr;
  if (g_region.compare_exchange_strong(expect, made.get(), std::memory_order_acq_rel)) {
    if (heap_object != nullptr) heap_object->AddRef();
    (void)made.release();
  } else {
    log_text(Level::Warn, kModule,
             "staged views: a second shader-visible view heap, the lists of its tables name single slots, not "
             "staged views");
  }
}

bool region_in(ID3D12DescriptorHeap* heap_object) noexcept {
  const Heap* const h = heap();
  return h != nullptr && h->heap == heap_object;
}

std::optional<usize> numbered(u32 index) noexcept {
  const Heap* const h = heap();
  if (h == nullptr || index < h->base || index - h->base >= h->slots) return std::nullopt;
  return usize{index - h->base};
}

u64 Live::begin() {
  if (serial_ == 0) {
    const std::lock_guard lock(g_order_mu);
    g_order.serial += 1;
    serial_ = g_order.serial;
    g_order.live.insert(serial_);
  }
  return serial_;
}

void Live::end() {
  if (serial_ == 0) return;
  std::vector<Ended> ready;
  {
    const std::lock_guard lock(g_order_mu);
    g_order.live.erase(serial_);
    ready = g_order.ready();
  }
  serial_ = 0;
  let_go(std::move(ready));
}

void changed(u64 start, u64 end) {
  if (end <= start) return;
  {
    const std::lock_guard lock(g_changes_mu);
    // Under the lock: the log's counts are in order. (After the change
    // itself: a making that began after this count saw the change.)
    const u64 seq = g_seq.fetch_add(1) + 1;
    const usize cap = neo::fast_heap_pass_enabled() ? kLog * 16 : kLog;
    while (g_changes.size() >= cap) g_changes.pop_front();
    g_changes.push_back({seq, start, end});
  }
  // The kept views whose range it meets: their entries answer no more.
  clear_met(g_ranged, g_table, start, end, detail::kNLooked);
  // The same for the entries of placed textures and mip handles.
  clear_met(g_ranged_entries, g_placed_table, start, end, detail::kNLookedPlaced);
  // The views kept by address whose range it meets: said on the view, which
  // answers no more, and counted after, as a cleared key is. Once a view.
  {
    const std::lock_guard lock(g_ranged_placed_mu);
    if (g_ranged_placed) {
      const auto [looked, searched] =
          g_ranged_placed->meeting(start, end, [](u64, const std::shared_ptr<KeptView>& kept) {
            if (!kept->met.exchange(true, std::memory_order_acq_rel)) {
              moved_now();
              count(detail::kNMetPlaced);
            }
          });
      count_n(detail::kNLookedPlaced, looked);
      count_n(detail::kNSearched, searched);
    }
  }
  // The views of per-frame memory it meets: their slots are their sets' no
  // more. None lies outside the memory the sets' views have lain in.
  if (g_framed_from.load() >= end || g_framed_to.load() <= start) {
    count(detail::kNPastFrames);
    return;
  }
  Heap* const h = heap();
  if (h == nullptr) return;
  std::vector<std::shared_ptr<FrameSet>> sets;
  {
    const std::lock_guard lock(g_open_sets_mu);
    for (const auto& weak : g_open_sets)
      if (auto set = weak.lock()) sets.push_back(std::move(set));
  }
  for (const auto& set : sets) {
    const std::lock_guard lock(set->mu);
    count_n(detail::kNLookedFramed, set->inner.framed.size());
    for (const auto& f : set->inner.framed) {
      if (!(f->range.first < end && start < f->range.second)) continue;
      u64 expect = set->serial;
      if (h->owner[f->slot].compare_exchange_strong(expect, 0, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        moved_now();
        count(detail::kNCleared);
      }
    }
  }
}

u64 moved() noexcept { return g_moved.load(std::memory_order_acquire); }
u64 seq() noexcept { return g_seq.load(); }

std::optional<std::vector<std::pair<u64, u64>>> changes_in(u64 after, u64 upto) {
  if (upto <= after) return std::vector<std::pair<u64, u64>>{};
  const std::lock_guard lock(g_changes_mu);
  if (g_changes.empty() || g_changes.front().seq > after + 1) return std::nullopt;
  std::vector<std::pair<u64, u64>> out;
  auto it = g_changes.rbegin();
  while (it != g_changes.rend() && it->seq > upto) ++it;
  for (; it != g_changes.rend() && it->seq > after; ++it) out.emplace_back(it->start, it->end);
  return out;
}

bool met_since(u64 stamp, std::pair<u64, u64> range) {
  const std::lock_guard lock(g_changes_mu);
  if (!g_changes.empty() && g_changes.front().seq > stamp + 1) return true;
  for (auto it = g_changes.rbegin(); it != g_changes.rend() && it->seq > stamp; ++it)
    if (it->start < range.second && range.first < it->end) return true;
  return false;
}

void left(u64 start, u64 end) {
  const std::lock_guard lock(g_named_mu);
  if (!g_named) return;
  Named& named = *g_named;
  // The places in [start, end), in their order; each out of the map before
  // its entries end (nothing below looks at the places).
  auto it = named.by_place.lower_bound(start);
  while (it != named.by_place.end() && it->first < end) {
    Places::node_type node = named.by_place.extract(it++);
    for (const auto& [i, key] : node.mapped()) {
      named.drop_record(key);
      if (Entry* const e = g_placed_table.made(i)) {
        // The generation first: a making that stores its view after this
        // looks at it again and clears what it stored (take_entry).
        const u32 generation = e->generation.load(std::memory_order_acquire);
        e->generation.store(generation >= kGenerations ? 1 : generation + 1, std::memory_order_release);
        if (e->key.exchange(0, std::memory_order_acq_rel) != 0) moved_now();
      }
      named.free.push_back(i);
      count(detail::kNNamedEnded);
    }
    named.keep_place(std::move(node));
  }
}

std::optional<Quick> quick(const Record& r) {
  const u32 kind = r.generation >> kKindShift;
  if (kind == 0) {
    Entry* const e = g_table.made(r.i);
    if (e == nullptr) return std::nullopt;
    const u64 key = e->key.load(std::memory_order_acquire);
    if (!answers(key, r.generation)) return std::nullopt;
    return Quick{static_cast<u32>(key), (static_cast<u32>(key >> 32) & kTexture) != 0, false};
  }
  if (kind == kPlaced || kind == kMip) {
    if (kind == kPlaced)
      if (const auto c = carried(r)) return Quick{c->index, false, true};
    const auto carried_e = detail::carried_entry(r);
    if (!carried_e) return std::nullopt;
    Entry* const e = g_placed_table.made(carried_e->first);
    if (e == nullptr) return std::nullopt;
    const u64 key = e->key.load(std::memory_order_acquire);
    if (!answers(key, carried_e->second)) return std::nullopt;
    return Quick{static_cast<u32>(key), (static_cast<u32>(key >> 32) & kTexture) != 0, false};
  }
  return std::nullopt;
}

std::optional<std::pair<u64, u32>> carried_bytes(const Record& r) noexcept {
  const u32 len = r.carried[0], lo = r.carried[1], hi = r.carried[2], position = r.carried[3], check = r.carried[4];
  if (check == 0 || position != detail::kBytes) return std::nullopt;
  const u64 at = u64{lo} | u64{hi} << 32;
  if (detail::bytes_words(r, at, len)[4] != check) return std::nullopt;
  return std::pair<u64, u32>{at, len};
}

u32 Taken::index() const noexcept { return kept_ != nullptr ? kept_->staged.index : framed_->index; }
const View& Taken::view() const noexcept { return kept_ != nullptr ? kept_->view : framed_->view; }
std::optional<Answer> Taken::answer() const noexcept {
  if (kept_ != nullptr) {
    if (!kept_->resolved || !kept_->range) return std::nullopt;
    return Answer{&*kept_->resolved, kept_->stamp, *kept_->range};
  }
  if (!framed_->resolved) return std::nullopt;
  return Answer{&*framed_->resolved, framed_->stamp, framed_->range};
}
const host::TextureUse* Taken::texture() const noexcept {
  return kept_ != nullptr && kept_->texture ? &*kept_->texture : nullptr;
}

Got take(const Record& r, const Live& live) {
  (void)live;
  switch (r.generation >> kKindShift) {
    case 0: return take_kept(r.i, r.generation);
    case kPlaced:
      if (const auto c = carried(r))
        if (const auto taken = take_carried(*c)) return staged(*taken);
      return take_entry(r, true);
    case kMip: return take_entry(r, true);
    default: return gone();
  }
}

std::optional<Taken> find(const Record& r, const Live& live) {
  (void)live;
  const auto as_taken = [](Got got) -> std::optional<Taken> {
    return got.kind == Got::Kind::Staged ? got.taken : std::nullopt;
  };
  switch (r.generation >> kKindShift) {
    case 0: {
      Entry* const e = g_table.made(r.i);
      if (e == nullptr) return std::nullopt;
      const KeptView* const kept =
          kept_answering(*e, e->key.load(std::memory_order_acquire), r.generation, std::nullopt);
      if (kept == nullptr) return std::nullopt;
      return Taken(kept, Found::Table, false);
    }
    case kPlaced:
      if (const auto c = carried(r))
        if (const auto taken = take_carried(*c)) return taken;
      return as_taken(take_entry(r, false));
    case kMip: return as_taken(take_entry(r, false));
    default: return std::nullopt;
  }
}

std::array<u32, 5> carry(const View& view, u32 i, u32 generation) {
  const auto* const p = std::get_if<Placed>(&view);
  if (p == nullptr) return {};
  const Record bare{i, generation, {}};
  const auto entry = [&](u64 place) -> std::array<u32, 5> {
    const auto got = detail::named(u64{generation} << 32 | u64{i}, place);
    return got ? detail::entry_words(bare, got->first, got->second) : std::array<u32, 5>{};
  };
  const u32 kind = generation >> kKindShift;
  if (p->resource[0] != kBuffer) {
    const auto range = detail::range(view);
    if (range && !p->unordered && (kind == kPlaced || kind == kMip)) return entry(range->first);
    return {};
  }
  if (kind != kPlaced) return {};
  const auto range = detail::range(view);
  if (!range) return {};
  // A view of a piece: the piece's release ends it (pieces).
  if (g_hooks.pieces_holds != nullptr && g_hooks.pieces_holds(range->first, 1)) {
    count(detail::kNNamedPieces);
    return entry(range->first);
  }
  // A view of bytes of the fed heap: the record carries where they lie, and
  // no view of them is made here.
  Way way = Way::Unordered;
  if (!p->unordered) {
    const auto fed = host::fed_bytes(p->resource, p->desc);
    if (fed) {
      ways::add(Way::Bytes);
      return detail::bytes_words(bare, fed->first, fed->second);
    }
    way = fed.error() == host::NotFed::Typed ? Way::Typed : Way::Outside;
  }
  ways::add(way);
  Heap* const h = heap();
  if (h == nullptr) return {};
  return with_mine([&](Mine& m) -> std::array<u32, 5> {
    m.begin();
    if (!detail::within(m.heap, range->first, range->second)) return {};
    auto made = m.frame(*h, view, *range);
    if (!made) return {};
    count(detail::kNCarried);
    return detail::carried_words(bare, Carried{made->first->index, made->first->slot, m.set->serial, made->second});
  });
}

void forgot(u32 i, u32 generation) {
  count(detail::kNReleases);
  if (Entry* const e = g_table.made(i)) {
    u64 key = e->key.load(std::memory_order_acquire);
    if (answers(key, generation) &&
        e->key.compare_exchange_strong(key, 0, std::memory_order_acq_rel, std::memory_order_relaxed)) {
      moved_now();
      count(detail::kNCleared);
    }
  }
}

bool of_nothing(const View& view) noexcept {
  if (const auto* const s = std::get_if<Shader>(&view)) return s->resource == 0;
  if (const auto* const u = std::get_if<Unordered>(&view)) return u->resource == 0;
  return false;
}

void sweep() {
  const u64 frame = frame::current();
  u64 last = g_tables_swept.load(std::memory_order_relaxed);
  const auto window = detail::sweep_window(last, frame);
  if (window.count == 0 || !g_tables_swept.compare_exchange_strong(last, frame, std::memory_order_relaxed)) return;
  const u64 now = frame + 1;
  // Upstream #3986: batch retirements outside the entry and range locks.
  // Bound the scratch space even on a full scan. Stamping after removal
  // still covers every live list that could have found the old view.
  std::array<std::shared_ptr<KeptView>, kReapedFrom> retired;
  usize pending = 0;
  struct Pass {
    Table* table;
    RangedEntries* ranged;
    usize let_go;
  };
  for (const Pass& pass : {Pass{&g_table, &g_ranged, detail::kNLetGo},
                           Pass{&g_placed_table, &g_ranged_entries, detail::kNLetGoPlaced}}) {
    for (usize p = 0; p < kPages; ++p) {
      Entry* const page = pass.table->pages[p].load(std::memory_order_acquire);
      if (page == nullptr) continue;
      for (usize offset = 0; offset < window.count; ++offset) {
        const usize n = window.index(offset);
        Entry& e = page[n];
        const u64 used = e.used.load(std::memory_order_relaxed);
        if (used == 0) continue;
        u64 key = e.key.load(std::memory_order_acquire);
        if (key != 0 && (used + kIdleFrames >= now ||
                         !e.key.compare_exchange_strong(key, 0, std::memory_order_acq_rel, std::memory_order_relaxed)))
          continue;
        if (key != 0) moved_now();
        // (Busy: a making; looked at again next time.)
        std::unique_lock held(e.kept_mu, std::try_to_lock);
        if (!held.owns_lock()) continue;
        if (e.key.load(std::memory_order_acquire) != 0) continue;
        e.used.store(0, std::memory_order_relaxed);
        // Its key cleared, then its place: it answers no more, and ends.
        e.view.store(nullptr, std::memory_order_release);
        std::shared_ptr<KeptView> kept = std::move(e.kept);
        if (!kept) continue;
        // A replacement installs its range under this same entry lock.
        if (kept->range) {
          const std::lock_guard lock(pass.ranged->mu);
          if (pass.ranged->ranged) (void)pass.ranged->ranged->remove(static_cast<u32>(p * kPage + n));
        }
        held.unlock();
        count(pass.let_go);
        retired[pending++] = std::move(kept);
        if (pending == retired.size()) {
          retire_all(std::span(retired).first(pending));
          pending = 0;
        }
      }
    }
  }
  retire_all(std::span(retired).first(pending));

  // Keep the original cadence for the shared maps and per-thread sets.
  last = g_swept.load(std::memory_order_relaxed);
  if (last != detail::kSweepAgain && (frame <= last || frame - last < kSweepFrames)) return;
  if (!g_swept.compare_exchange_strong(last, frame, std::memory_order_relaxed)) return;
  for (Shard& s : g_shared) {
    // (Retired and let go after the locks.)
    std::vector<std::shared_ptr<KeptView>> gone_views;
    std::vector<std::shared_ptr<KeptView>> unindexed;
    {
      const std::unique_lock lock(s.mu);
      if (s.map) {
        bool any_ranged = false;
        for (auto it = s.map->begin(); it != s.map->end();) {
          if (it->second->used.load(std::memory_order_relaxed) + kIdleFrames < now) {
            any_ranged = any_ranged || it->second->range.has_value();
            gone_views.push_back(std::move(it->second));
            it = s.map->erase(it);
          } else {
            ++it;
          }
        }
        if (any_ranged) {
          const std::lock_guard ranged(g_ranged_placed_mu);
          if (g_ranged_placed)
            for (const auto& view : gone_views)
              if (view->range)
                if (auto was = g_ranged_placed->remove(view->key); was && *was != nullptr)
                  unindexed.push_back(std::move(*was));
        }
        count_n(detail::kNLetGoPlaced, gone_views.size());
      }
    }
    // Out of their map and its index, they end.
    retire_all(std::span(gone_views));
    unindexed.clear();
  }
  // Only the thread, this registry and sweep snapshots hold a Mine. No
  // weak handles exist. Under the registry lock a sole owner means the
  // thread exited and no other sweep can still be using its slots.
  std::vector<std::shared_ptr<Mine>> mines, exited;
  {
    const std::lock_guard lock(g_mines_mu);
    mines.reserve(g_mines.size());
    for (auto& m : g_mines) {
      if (m.use_count() == 1)
        exited.push_back(std::move(m));
      else
        mines.push_back(m);
    }
    if (!exited.empty()) std::erase_if(g_mines, [](const auto& m) { return !m; });
  }
  // Synchronize with the thread's last use. Only unassigned slots go
  // straight back. FrameSet retires its views in list order as usual,
  // outside both locks, when the snapshot lets the cache go.
  for (const auto& m : exited) {
    const std::lock_guard held(m->mu);
    if (Heap* const h = heap(); h && !m->slots.empty()) {
      const std::lock_guard lock(h->free_mu);
      h->free.insert(h->free.end(), m->slots.begin(), m->slots.end());
    }
  }
  exited.clear();
  for (const auto& m : mines) {
    std::unique_lock held(m->mu, std::try_to_lock);
    if (!held.owns_lock()) continue;
    if (frame >= m->framed_in + 4 * kSweepFrames) m->next_set(frame);
  }
}

namespace ways {
namespace {
constexpr usize kN = 4;
std::array<std::atomic<u64>, kN> g_total{};
struct Local {
  std::array<u64, kN> counts{};
  u32 adds = 0;
};
thread_local Local t_local;

// The counts since the last call with `seen`, per frame, as text.
std::string text(std::mutex& mu, std::array<u64, kN>& seen, f64 frames) {
  std::array<f64, kN> v{};
  {
    const std::lock_guard lock(mu);
    for (usize i = 0; i < kN; ++i) {
      const u64 now = g_total[i].load(std::memory_order_relaxed);
      const u64 n = now - seen[i];
      seen[i] = now;
      v[i] = static_cast<f64>(n) / (frames > 1.0 ? frames : 1.0);
    }
  }
  return std::format("{:.0f} of bytes of the fed heap, no view made (their records carry the bytes' place); made as "
                     "views: {:.0f} typed, {:.0f} unordered, {:.0f} outside the fed heap",
                     v[0], v[1], v[2], v[3]);
}
}  // namespace

void add(Way way) {
  if (g_hooks.cardzones_times == nullptr || !g_hooks.cardzones_times()) return;
  Local& l = t_local;
  ++l.counts[static_cast<usize>(way)];
  if (++l.adds == kTogether) {
    l.adds = 0;
    for (usize i = 0; i < kN; ++i)
      if (const u64 v = std::exchange(l.counts[i], 0); v != 0) g_total[i].fetch_add(v, std::memory_order_relaxed);
  }
}

void report(f64 frames) {
  static std::mutex mu;
  static std::array<u64, kN> seen{};
  log_text(Level::Info, kModule,
           std::format("placed buffer views at the title's making (LARP_CARD_TIMES), per frame over {:.0f} frames: {}",
                       frames, text(mu, seen, frames)));
}

std::array<u64, 4> totals() noexcept {
  std::array<u64, 4> out{};
  for (usize i = 0; i < kN; ++i) out[i] = g_total[i].load(std::memory_order_relaxed);
  return out;
}
}  // namespace ways

void install() {
  DescriptorHooks d = descriptor_hooks();
  d.stage_carry = [](const View& view, u32 i, u32 generation) { return carry(view, i, generation); };
  d.stage_forgot = [](u32 i, u32 generation) { forgot(i, generation); };
  set_descriptor_hooks(d);
  host::HostHooks h = host::host_hooks();
  h.stage_use_region = [](ID3D12DescriptorHeap* heap_object, usize cpu_at, u32 step, u32 first, u32 n,
                          const std::shared_ptr<host::Shifts>& shifts) {
    use_region(heap_object, cpu_at, step, first, n, shifts);
  };
  h.stage_seq = [] { return seq(); };
  host::set_host_hooks(h);
  resource::ResourceHooks r = resource::resource_hooks();
  r.descriptor_stage_changed = [](u64 start, u64 end) { changed(start, end); };
  resource::set_resource_hooks(r);
}

namespace detail {

std::array<u32, 5> carried_words(const Record& r, const Carried& c) noexcept {
  const std::array<u32, 4> words = {c.slot, static_cast<u32>(c.serial), static_cast<u32>(c.serial >> 32), c.position};
  KeyHasher h;
  h.write_u64(u64{r.generation} << 32 | u64{r.i});
  h.write_u64(u64{words[0]} | u64{words[1]} << 32);
  h.write_u64(u64{words[2]} | u64{words[3]} << 32);
  return {words[0], words[1], words[2], words[3], static_cast<u32>(h.finish() >> 32) | 1};
}

std::array<u32, 5> entry_words(const Record& r, u32 i, u32 generation) noexcept {
  return carried_words(r, Carried{0, i, u64{generation}, kEntry});
}

std::array<u32, 5> bytes_words(const Record& r, u64 at, u32 len) noexcept {
  return carried_words(r, Carried{0, len, at, kBytes});
}

std::optional<std::pair<u32, u32>> carried_entry(const Record& r) noexcept {
  const u32 i = r.carried[0], generation = r.carried[1], hi = r.carried[2], position = r.carried[3],
            check = r.carried[4];
  if (check == 0 || position != kEntry || hi != 0) return std::nullopt;
  if (entry_words(r, i, generation)[4] != check) return std::nullopt;
  return std::pair<u32, u32>{i, generation};
}

bool within(std::span<const std::pair<u64, u64>> runs, u64 start, u64 end) noexcept {
  for (const auto& [from, to] : runs)
    if (start >= from && end <= to) return true;
  return false;
}

std::optional<std::pair<u64, u64>> range(const View& view) {
  if (const auto* const p = std::get_if<Placed>(&view)) {
    const u64 address = u64{p->desc[10]} | u64{p->desc[11]} << 32;
    if (p->resource[0] == kBuffer) {
      const u64 len = u64{p->resource[4]} | u64{p->resource[5]} << 32;
      return std::pair<u64, u64>{address, sat_add(address, len > 1 ? len : 1)};
    }
    if (!p->unordered) return std::pair<u64, u64>{address, sat_add(address, 1)};
    return std::nullopt;
  }
  usize r = 0;
  if (const auto* const s = std::get_if<Shader>(&view))
    r = s->resource;
  else if (const auto* const u = std::get_if<Unordered>(&view))
    r = u->resource;
  else
    return std::nullopt;
  const auto bytes = resource::buffer_bytes(object_of(r));
  if (!bytes) return std::nullopt;
  const u64 data = reinterpret_cast<u64>(bytes->first);
  return std::pair<u64, u64>{data, sat_add(data, bytes->second > 1 ? bytes->second : 1)};
}

std::optional<std::pair<u32, u32>> named(u64 key, u64 place) {
  const std::lock_guard lock(g_named_mu);
  if (!g_named) g_named.emplace();
  Named& n = *g_named;
  // Found, or added with no entry yet: one lookup.
  const std::pair<Records::iterator, bool> put = n.add_record(key);
  if (!put.second) {
    count(kNNamedAgain);
    return put.first->second;
  }
  // Until it has its entry the record is none: taken out again if no entry
  // can be given (the table is full).
  struct Undo {
    Records* records;
    Records::iterator at;
    bool keep = false;
    ~Undo() {
      if (!keep) records->erase(at);
    }
  };
  Undo undo{&n.by_record, put.first};
  const bool again = !n.free.empty();
  u32 i = n.next;
  if (again) {
    i = n.free.back();
    n.free.pop_back();
  }
  Entry* const e = g_placed_table.entry(i);
  if (e == nullptr) return std::nullopt;
  if (!again) n.next += 1;
  // (Moved under this lock alone, here and in `left`: 1 at the first.)
  u32 generation = e->generation.load(std::memory_order_acquire);
  if (generation < 1) generation = 1;
  e->generation.store(generation, std::memory_order_release);
  put.first->second = std::pair<u32, u32>{i, generation};
  undo.keep = true;
  n.add_place(place, i, key);
  count(kNNamed);
  return std::pair<u32, u32>{i, generation};
}

u64 counted(usize n) noexcept { return n < kNEnd ? g_counts[n].load(std::memory_order_relaxed) : 0; }

OrderNow order_now() {
  const std::lock_guard lock(g_order_mu);
  return {g_order.ended.size(), g_order.live.size(), g_order.serial};
}

SlotsNow slots_now() {
  Heap* const h = heap();
  if (h == nullptr) return {};
  const std::lock_guard lock(h->free_mu);
  return {h->next.load(std::memory_order_relaxed), h->free.size(), h->slots};
}

void sweep_again() noexcept {
  g_tables_swept.store(kSweepAgain, std::memory_order_relaxed);
  g_swept.store(kSweepAgain, std::memory_order_relaxed);
}

}  // namespace detail

}  // namespace larp::gpu::descriptor::stage
