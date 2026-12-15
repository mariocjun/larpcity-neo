#include "larp/gpu/descriptor.h"

#include <windows.h>
#include <d3d12.h>

#include <emmintrin.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <type_traits>
#include <utility>

#include "larp/core/log.h"
#include "larp/gpu/formats.h"
#include "larp/gpu/list.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/resource.h"

namespace larp::gpu::descriptor {
namespace {

// The tables in use. A replaced one is kept: a call under way may read it.
std::atomic<const HostSide*> g_side{nullptr};
std::atomic<const DescriptorHooks*> g_hooks{nullptr};
const HostSide& side() noexcept {
  static const HostSide none{};
  const HostSide* const s = g_side.load(std::memory_order_acquire);
  return s != nullptr ? *s : none;
}
const DescriptorHooks& hooks() noexcept {
  static const DescriptorHooks none{};
  const DescriptorHooks* const h = g_hooks.load(std::memory_order_acquire);
  return h != nullptr ? *h : none;
}

// A descriptor table can be retired after its heap object has gone.
// Reserve zero for a draw state that has yet to bind a heap.
std::atomic<usize> g_next_heap_key{1};

// The translator's limits where no hook keeps them.
std::atomic<u32> g_view_limit{0}, g_title_limit{0};

}  // namespace

// ---- Heaps ----

class Heap {
 public:
  object::Object header;
  const usize key = g_next_heap_key.fetch_add(1, std::memory_order_relaxed);
  HeapDesc desc;
  // The first descriptor: in `memory`, or in the title's own memory.
  u64 start;
  std::optional<resource::Memory> memory;
  // Shader-visible view and sampler heaps get a host heap with the same
  // descriptor order when a draw first uses them (decision 0007, step 3);
  // slots written before wait in `pending`. `host_set` says the host heap
  // was looked for (and made or not): stored once, after the writes that
  // waited were replayed, under `pending`'s lock.
  mutable std::atomic<bool> host_set{false};
  mutable host::HostHeap* made = nullptr;
  mutable std::mutex pending_mu;
  mutable std::vector<u32> pending;

  Heap(const object::Fn* table, HeapDesc d, u64 first, std::optional<resource::Memory> m) noexcept
      : header(table), desc(d), start(first), memory(std::move(m)) {}
  ~Heap();
  Heap(const Heap&) = delete;
  Heap& operator=(const Heap&) = delete;

  // The host heap if it was looked for: whether it was, and what was found.
  [[nodiscard]] bool host_got(const host::HostHeap*& out) const noexcept {
    if (!host_set.load(std::memory_order_acquire)) return false;
    out = made;
    return true;
  }
};

namespace {

// A shader-visible heap's address range and identity.
struct Range {
  u64 start;
  u64 end;
  const Heap* heap;
  usize key;
};

// Shader-visible heaps by address range, for mirroring descriptor writes.
// Changed when a heap is made or dropped, and held by release_dynamic over
// its use of one.
std::shared_mutex g_shader_heaps_mu;
std::vector<Range> g_shader_heaps;

// g_shader_heaps as of its last change, for shader_slot: every recording
// thread asks at every descriptor the title writes, and a lock's count, even
// one only read, is a line of memory they pass between them. A list is
// published whole and stays for the run (a reader may be in it): one for each
// heap made or dropped, a few a run. A reader in an older list may find a
// heap dropped since, where the lock had the drop wait for it: only for a
// descriptor the title writes into a heap it is releasing, whose callers used
// the heap past the lock as well.
std::atomic<const std::vector<Range>*> g_shader_heaps_read{nullptr};

// Changes g_shader_heaps by `f` and publishes it.
template <class F>
void shader_heaps_change(F&& f) {
  std::unique_lock lock(g_shader_heaps_mu);
  f(g_shader_heaps);
  g_shader_heaps_read.store(new std::vector<Range>(g_shader_heaps), std::memory_order_release);
}

}  // namespace

Heap::~Heap() {
  shader_heaps_change([this](std::vector<Range>& heaps) {
    std::erase_if(heaps, [this](const Range& r) { return r.heap == this; });
  });
  if (made == nullptr) return;
  // Both caches are keyed by the HostHeap's address, which a later heap may
  // reuse. Drop them before this heap's host heap goes.
  const DescriptorHooks& h = hooks();
  if (h.draw_forget_heap != nullptr) h.draw_forget_heap(made);
  if (h.memory_forget_heap != nullptr) h.memory_forget_heap(made);
  if (side().drop != nullptr) side().drop(made);
}

const Heap& heap_of(This self) noexcept { return *reinterpret_cast<const Heap*>(self); }

bool samplers(const Heap& heap) noexcept { return heap.desc.kind == kSamplers; }

usize heap_key(const Heap& heap) noexcept { return heap.key; }

u64 start_of(const Heap& heap) noexcept { return heap.start; }

const host::HostHeap* host_heap(const Heap& heap) {
  const host::HostHeap* got = nullptr;
  if (heap.host_got(got)) return got;
  if ((heap.desc.flags & kShaderVisible) == 0 || (heap.desc.kind != kViews && heap.desc.kind != kSamplers))
    return nullptr;
  std::lock_guard lock(heap.pending_mu);
  if (heap.host_got(got)) return got;
  // A recorder can take the fast path as soon as the host heap is published.
  // Publish only after replaying the queued writes.
  const HostSide& s = side();
  const u64 step = *increment(heap.desc.kind);
  host::HostHeap* const fresh = s.make != nullptr ? s.make(samplers(heap), heap.desc.count) : nullptr;
  if (fresh != nullptr) {
    for (const u32 i : heap.pending)
      if (s.mirror_by != nullptr) s.mirror_by(fresh, i, heap.start + u64{i} * step, host::By::Write);
    heap.pending.clear();
  }
  heap.made = fresh;
  heap.host_set.store(true, std::memory_order_release);
  return fresh;
}

std::optional<u64> handle_of(const Heap& heap, u32 index) noexcept {
  const auto step = increment(heap.desc.kind);
  if (!step || index >= heap.desc.count) return std::nullopt;
  return heap.start + u64{index} * u64{*step};
}

std::optional<u32> index_of(const Heap& heap, u64 handle) noexcept {
  const auto step = increment(heap.desc.kind);
  if (!step || handle < heap.start) return std::nullopt;
  const u64 i = (handle - heap.start) / u64{*step};
  if (i >= u64{heap.desc.count}) return std::nullopt;
  return static_cast<u32>(i);
}

u64 end_of(const Heap& heap) noexcept {
  const auto step = increment(heap.desc.kind);
  return step ? heap.start + u64{*step} * u64{heap.desc.count} : heap.start;
}

namespace detail {

std::optional<Slot> shader_slot(u64 handle) noexcept {
  // Null, or a list published for the run.
  const std::vector<Range>* const heaps = g_shader_heaps_read.load(std::memory_order_acquire);
  if (heaps == nullptr) return std::nullopt;
  const auto found = std::ranges::find_if(*heaps, [&](const Range& r) { return handle >= r.start && handle < r.end; });
  if (found == heaps->end()) return std::nullopt;
  // A heap is in the list until it is dropped, and the title writes no
  // descriptor into a heap it is releasing.
  const auto i = index_of(*found->heap, handle);
  if (!i) return std::nullopt;
  return Slot{found->heap, *i};
}

}  // namespace detail

namespace {

using detail::shader_slot;

// Makes the host descriptor for what the title wrote at `handle`, if it is
// in a shader-visible heap.
void mirror(u64 handle, host::By by) {
  const auto slot = shader_slot(handle);
  if (!slot) return;
  const Heap& heap = *slot->heap;
  const HostSide& s = side();
  const auto make = [&](const host::HostHeap* host) {
    if (host != nullptr && s.mirror_by != nullptr) s.mirror_by(host, slot->index, handle, by);
  };
  // The host heap is there (it is published once, after the writes that
  // waited were replayed, host_heap): nothing waits, and the lock over the
  // waiting writes is not taken.
  const host::HostHeap* host = nullptr;
  if (heap.host_got(host)) {
    make(host);
    return;
  }
  {
    std::lock_guard lock(heap.pending_mu);
    if (!heap.host_got(host)) {
      heap.pending.push_back(slot->index);
      return;
    }
  }
  make(host);
}

// The host heap behind the heap that holds `handle`, if it has one made.
const host::HostHeap* host_made(const detail::Slot& slot) noexcept {
  const host::HostHeap* host = nullptr;
  return slot.heap->host_got(host) ? host : nullptr;
}

}  // namespace

void mirror_now(u64 handle) { mirror(handle, host::By::Drain); }

void view_slot_freeing(u64 handle) {
  if (const auto f = hooks().texevents_slot_freed) f(handle);
}

void view_slot_freed(u64 handle) {
  const auto slot = shader_slot(handle);
  if (!slot) return;
  if (const host::HostHeap* const host = host_made(*slot); host != nullptr && side().buffer_slot_freed != nullptr)
    side().buffer_slot_freed(host, slot->index);
}

void view_slot_returning(u64 handle) {
  const auto slot = shader_slot(handle);
  if (!slot) return;
  const host::HostHeap* const host = host_made(*slot);
  if (host != nullptr && side().keeps != nullptr && side().keeps(host, slot->index)) mirror_now(handle);
}

void remake(u64 handle, host::By by) {
  const auto slot = shader_slot(handle);
  if (!slot) return;
  if (const host::HostHeap* const host = host_made(*slot); host != nullptr && side().remake != nullptr)
    side().remake(host, slot->index, handle, by);
}

bool unmake_shown(u64 handle, ID3D12Resource* texture) {
  const auto slot = shader_slot(handle);
  if (!slot) return false;
  const host::HostHeap* const host = host_made(*slot);
  return host != nullptr && side().unmake_shown != nullptr && side().unmake_shown(host, slot->index, handle, texture);
}

void release_dynamic(usize key, u32 first, u32 n) {
  std::shared_lock lock(g_shader_heaps_mu);
  const auto it = std::ranges::find(g_shader_heaps, key, &Range::key);
  if (it == g_shader_heaps.end()) return;
  const host::HostHeap* host = nullptr;
  if (it->heap->host_got(host) && host != nullptr && side().release != nullptr)
    side().release(host, first, n);
}

u32 increment_size(This, u32 kind) { return increment(kind).value_or(0); }

// ---- Render target and depth views ----

namespace {

constexpr u32 kRtvTag = 0x5654'5276;  // "vRTV"
constexpr u32 kDsvTag = 0x5653'4476;  // "vDSV"

static_assert(sizeof(D3D12_RENDER_TARGET_VIEW_DESC) <= sizeof(std::array<u32, 6>));
static_assert(sizeof(D3D12_DEPTH_STENCIL_VIEW_DESC) <= sizeof(std::array<u32, 6>));

// The description words as the host's, the format as the host has it.
// Without one, a typeless host copy gets a 2D view (`dimension`) in the
// title's format, which the host needs spelled out.
std::optional<std::array<u32, 6>> host_words(const RtvRecord& record, u32 dimension) {
  std::array<u32, 6> words;
  if (record.described != 0) {
    words = record.desc;
  } else {
    const auto format = resource::view_format(record.resource);
    if (!format) return std::nullopt;
    words = {*format, dimension, 0, 0, 0, 0};
  }
  // A target or depth view: of a target, in its stand-in format.
  words[0] = formats::target_format(formats::pc_format(words[0]));
  return words;
}

std::optional<RtvRecord> tagged_record(u64 handle, u32 tag) noexcept {
  if (handle == 0) return std::nullopt;
  // The handle is a descriptor slot the title passes back.
  RtvRecord record;
  std::memcpy(&record, reinterpret_cast<const void*>(handle), sizeof record);
  if (record.tag != tag) return std::nullopt;
  return record;
}

// ListHooks' entries: the record's resource, and its host description if it has one.
template <class Desc>
bool list_record(const std::optional<RtvRecord>& record, bool depth, This* resource, Desc* desc, bool* has_desc) {
  if (!record) return false;
  *resource = record->resource;
  const auto words = depth ? record->depth_words() : record->target_words();
  *has_desc = words.has_value();
  if (words) std::memcpy(desc, words->data(), sizeof(Desc));
  return true;
}
bool list_rtv_record(u64 handle, This* resource, D3D12_RENDER_TARGET_VIEW_DESC* desc, bool* has_desc) {
  return list_record(rtv_record(handle), false, resource, desc, has_desc);
}
bool list_dsv_record(u64 handle, This* resource, D3D12_DEPTH_STENCIL_VIEW_DESC* desc, bool* has_desc) {
  return list_record(dsv_record(handle), true, resource, desc, has_desc);
}

}  // namespace

std::optional<std::array<u32, 6>> RtvRecord::target_words() const {
  constexpr u32 kTexture2d = 4;
  return host_words(*this, kTexture2d);
}

std::optional<std::array<u32, 6>> RtvRecord::depth_words() const {
  constexpr u32 kTexture2d = 3;
  return host_words(*this, kTexture2d);
}

void create_rtv(This, This resource, const std::array<u32, 6>* desc, u64 handle) {
  if (handle == 0) return;
  // The title passes a description or null.
  RtvRecord record{kRtvTag, desc != nullptr ? 1u : 0u, resource, {}};
  if (desc != nullptr) std::memcpy(record.desc.data(), desc, sizeof record.desc);
  // The handle is a descriptor slot, at least 112 bytes.
  std::memcpy(reinterpret_cast<void*>(handle), &record, sizeof record);
}

void create_dsv(This device, This resource, const std::array<u32, 6>* desc, u64 handle) {
  create_rtv(device, resource, desc, handle);
  // Just written by create_rtv.
  if (handle != 0) std::memcpy(reinterpret_cast<void*>(handle), &kDsvTag, sizeof kDsvTag);
}

std::optional<RtvRecord> rtv_record(u64 handle) noexcept { return tagged_record(handle, kRtvTag); }

std::optional<RtvRecord> dsv_record(u64 handle) noexcept { return tagged_record(handle, kDsvTag); }

// ---- Views ----

namespace {

constexpr u32 kBufferDimension = 1;

This object_of(usize resource) noexcept { return reinterpret_cast<This>(resource); }

}  // namespace

bool is_buffer(const View& v) {
  // A shader view of a texture the title placed has its host texture
  // whenever its record is there: the registry's (texevents), or the texture
  // of the object at its memory, whose bytes come at that object's statements
  // or from the card. Its slot is made at the write.
  if (const auto* const p = std::get_if<Placed>(&v)) return p->unordered || p->resource[0] == kBufferDimension;
  if (std::holds_alternative<Constant>(v)) return true;
  if (const auto* const s = std::get_if<Shader>(&v)) return resource::buffer_bytes(object_of(s->resource)).has_value();
  if (const auto* const u = std::get_if<Unordered>(&v))
    return resource::buffer_bytes(object_of(u->resource)).has_value();
  return false;
}

std::array<usize, 2> resources(const View& v) noexcept {
  if (const auto* const s = std::get_if<Shader>(&v)) return {s->resource, 0};
  if (const auto* const u = std::get_if<Unordered>(&v)) return {u->resource, u->counter};
  return {0, 0};
}

std::optional<u64> structure_address(const View& v) noexcept {
  const auto* const s = std::get_if<Shader>(&v);
  if (s == nullptr || !s->desc || (*s->desc)[1] != 11) return std::nullopt;
  return u64{(*s->desc)[4]} | u64{(*s->desc)[5]} << 32;
}

std::optional<usize> waiting_texture(const View& v) {
  const std::array<usize, 2> named = resources(v);
  if (!std::holds_alternative<Shader>(v) && !std::holds_alternative<Unordered>(v)) return std::nullopt;
  if (!resource::host_waits(object_of(named[0]))) return std::nullopt;
  return named[0];
}

namespace {

// Every distinct view in use; a descriptor holds a tag, an index into it and
// the entry's generation, which survive titles copying descriptors as bytes.
// A view of a resource lives as long as the resource: when the title
// releases it, its entries are freed for reuse under a new generation, so
// descriptors (and host slots made from them) naming the old one go stale
// instead of naming whatever is made at the same address next.
//
// Views without a resource object have nothing that releases them, and a
// title copies descriptors as bytes, so nothing says when the last
// descriptor naming an entry is gone: such entries were kept for the run.
// The title writes some 14,000 constant buffer views a frame, each at the
// address its constants have that frame. So the two kinds that carry an
// address are not entries any more: their records name them whole
// (constant_words, placed_words), and the table holds only what is bounded:
// views of resource objects (freed with the resource), samplers (as many as
// there are sampler states), and the shapes of placed views (ShapeTable).
// How many table entries of views without a resource are kept
// (Views::ownerless). Once the shapes of placed views are full (the title
// makes far more of them than it has kinds of textures when their padding is
// left as the stack held it: 4,194,304 after half an hour), every placed view
// it writes becomes such an entry, some 15,000 a second. Kept for the run
// they took 16.7 GB after 70 minutes and the frame time doubled, which is the
// slowdown and the stuttering sound after long play. A descriptor names the
// view it was written with for a frame or a few, so the oldest of a million
// are long out of use. `LARP_OWNERLESS_VIEWS=<n>` keeps `n` (0: all, as
// before).
usize ownerless_cap() {
  static const usize cap = [] {
    char value[64];
    const DWORD n = GetEnvironmentVariableA("LARP_OWNERLESS_VIEWS", value, sizeof value);
    if (n == 0 || n >= sizeof value) return usize{1} << 20;
    std::string_view text(value, n);
    constexpr std::string_view kSpace = " \t\r\n\v\f";
    const usize first = text.find_first_not_of(kSpace);
    if (first == std::string_view::npos) return usize{1} << 20;
    text = text.substr(first, text.find_last_not_of(kSpace) - first + 1);
    if (text.starts_with('+')) text.remove_prefix(1);
    usize parsed = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (error != std::errc{} || end != text.data() + text.size() || text.empty()) return usize{1} << 20;
    return parsed;
  }();
  return cap;
}

struct Views {
  // Each entry's view and generation.
  std::vector<std::pair<View, u32>> list;
  std::map<View, u32> index;
  // Entries naming each resource.
  std::map<usize, std::vector<u32>> by_resource;
  std::vector<u32> free;
  // Table entries of views with no resource, oldest first (entry): entry and
  // generation. A placed view that no longer fits in a record becomes one of
  // these, and nothing else ever frees it.
  std::deque<std::pair<u32, u32>> ownerless;

  // The record words of `view` as a table entry: its entry (a new or a freed
  // one if the view is not there yet) and that entry's generation.
  Words entry(const View& v) { return entry_kept(v, ownerless_cap()); }

  // `entry`, keeping at most `cap` entries of views without a resource (0: all).
  Words entry_kept(const View& v, usize cap) {
    const bool no_owner = resources(v) == std::array<usize, 2>{0, 0} &&
                          (std::holds_alternative<Constant>(v) || std::holds_alternative<Placed>(v));
    const bool fresh = !index.contains(v);
    const Words words = entry_made(v);
    if (no_owner && fresh) {
      ownerless.emplace_back(words[0], words[1]);
      while (cap != 0 && ownerless.size() > cap) {
        const auto [i, generation] = ownerless.front();
        ownerless.pop_front();
        free_ownerless(i, generation);
      }
    }
    return words;
  }

  // Frees entry `i` if it still holds the view it had at `generation` (it may
  // have been freed and made again for another view since). A slot still
  // naming that generation reads as no view. The host descriptor stays until
  // the title writes the slot again: these are the oldest of a million, and
  // a placed view is rewritten within a frame, so telling the heap pass to
  // remake them would null a slot the title has not replaced yet.
  void free_ownerless(u32 i, u32 generation) {
    if (i >= list.size()) return;
    if (list[i].second != generation) return;
    const auto indexed = index.find(list[i].first);
    if (indexed == index.end() || indexed->second != i) return;
    index.erase(indexed);
    list[i].second = std::max((generation + 1) & kGenerations, u32{1});
    free.push_back(i);
  }

  Words entry_made(const View& v) {
    u32 i;
    if (const auto found = index.find(v); found != index.end()) {
      i = found->second;
    } else {
      if (!free.empty()) {
        i = free.back();
        free.pop_back();
        list[i].first = v;
      } else {
        list.emplace_back(v, 1);
        i = static_cast<u32>(list.size() - 1);
      }
      for (const usize r : resources(v))
        if (r != 0) by_resource[r].push_back(i);
      index.emplace(v, i);
    }
    return {i, list[i].second};
  }
};
struct Tables {
  std::shared_mutex views_mu;
  Views views;
  // Title slots (their handles) written with a view of a texture object that
  // had no host copy then, by texture. A title texture gets its host copy on
  // first use, and the title writes each texture's views into its view heap
  // when it creates the texture: making those host slots would make every
  // host copy at once. They are made when the texture is: translated shaders
  // index the heap directly, so a slot is not always made again by the draw
  // that reads it.
  std::mutex waiting_mu;
  std::map<usize, std::vector<u64>> waiting;
  // Textures given their host copy since make_waiting last ran.
  std::mutex made_late_mu;
  std::vector<usize> made_late;
  // Textures the title fills and has stated written whose view a slot made
  // inside a submission's drain was found to hold, with no host copy: the
  // next submission makes their copies.
  std::mutex stated_late_mu;
  std::vector<usize> stated_late;
  // Table entries whose view a release ended (forget): the last kEndedLog of
  // them as (count after it, entry).
  std::mutex ended_mu;
  std::deque<std::pair<u64, u32>> ended;
};
Tables& tables() noexcept {
  static Tables t;
  return t;
}
// How many entries releases have ended.
std::atomic<u64> g_ended_count{0};
// Entries the log keeps: after more releases than this between two asks, the
// asker is told that it does not have them all.
constexpr usize kEndedLog = usize{1} << 14;

// Places of a thread's own list of shape numbers.
constexpr usize kShapeNumbersKept = usize{1} << 9;

// The number of `shape`: from the thread's own list where it is there (the
// numbers of the shapes the thread named last, each at the place its words
// hash to: a shape's number never changes, so the title's creates of placed
// views mostly find it here, with no lock), else from the shapes' index, and
// under their lock only for a shape that has none yet.
std::optional<u32> shape_number(const Shape& shape) {
  thread_local std::vector<std::optional<std::pair<Shape, u32>>> kept;
  const u64 h = shape_hash(shape);
  const usize place = static_cast<usize>(h % kShapeNumbersKept);
  if (place < kept.size() && kept[place] && kept[place]->first == shape) return kept[place]->second;
  const auto n = shapes().number(shape, h);
  if (!n) return std::nullopt;
  if (kept.empty()) kept.resize(kShapeNumbersKept);
  kept[place].emplace(shape, *n);
  return n;
}

// The two words that name `view` in a record: the view itself where its
// kind allows, else its table entry.
Words words_for(const View& v) {
  if (const auto* const c = std::get_if<Constant>(&v)) {
    if (const auto words = constant_words(c->address, c->size)) return *words;
  } else if (const auto* const p = std::get_if<Placed>(&v)) {
    const Shaped shaped = shape_of(p->unordered, p->resource, p->desc);
    if (mip_is_handle(shaped.address))
      if (const auto n = shape_number(shaped.shape)) return mip_words(*n, mip_to_record(shaped.address));
    if (shaped.address >> kPlacedAddressBits == 0)
      if (const auto n = shape_number(shaped.shape)) return placed_words(*n, shaped.address);
  }
  Tables& t = tables();
  std::lock_guard lock(t.views_mu);
  return t.views.entry(v);
}

// The view of placed memory placed_words named, or of a mip handle mip_words named.
std::optional<View> placed_of(u32 i, u32 generation) {
  const PlacedBits bits = placed_bits(i, generation);
  const u64 address = kind_of(generation) == kMip ? mip_from_record(bits.bits) : bits.bits;
  const Shape* const shape = shapes().at(bits.shape);
  if (shape == nullptr) return std::nullopt;
  return View(Placed{shape->unordered, shape->resource, desc_of(*shape, address)});
}

// A slot's record is read by threads other than the one that writes it: the
// title writes records on its threads (view creation, descriptor copies)
// while recording threads make host slots from them at binds and the
// submitting thread at its drain (read_record). A record is several words,
// and a read that met a write half done would take the index of one record
// with the generation of another: a lookup that misses, or names another
// view.
//
// So every write of a record the layer makes is counted in a stripe of
// record addresses (Writing): the low bits of the stripe's word count the
// writes under way, the bits above (kStripeDone) the writes done. A reader
// reads the stripe's word, the record, and the word again, and keeps what it
// read only if no write was under way and none finished meanwhile; else it
// reads again. The reader pays two loads and takes no lock; writers in a
// stripe count with no lock either, and the stripes are a line of memory
// each, so writers of slots apart do not share one (slots in a row lie in
// stripes in a row).
//
// The title's own stores into records are not counted: the pool's push of a
// freed slot (slotfree) stores one word, the free list's link, over the tag,
// and the transient tables' fill copies each record as one 32-byte store. A
// reader reads a record's first 16 bytes, which hold the tag, index and
// generation, as one aligned 16-byte load (read_words), which the processors
// with AVX the title needs carry out whole; against those stores it reads
// the record before or after, never a mix.
struct alignas(128) Stripe {
  std::atomic<u64> word{0};
};
constexpr usize kStripes = 64;
Stripe g_stripes[kStripes];
// A stripe's word: the writes under way below this, the writes done in units of it.
constexpr u64 kStripeDone = u64{1} << 16;

// The stripe of the record at `handle`: by its 32-byte slot.
std::atomic<u64>& stripe_of(u64 handle) noexcept { return g_stripes[static_cast<usize>(handle >> 5) % kStripes].word; }

// The first words at `handle`: at a 16-byte boundary (a slot of the title's
// heaps) by 16-byte loads, each one access.
void read_words(u64 handle, std::span<u32> words) noexcept {
  if (handle % 16 == 0) {
    // View records occupy two complete vectors. Keep both loads inside
    // the stripe check, without a temporary or a variable-size tail copy.
    if (words.size() == 8) {
      const __m128i a = _mm_load_si128(reinterpret_cast<const __m128i*>(handle));
      const __m128i b = _mm_load_si128(reinterpret_cast<const __m128i*>(handle + 16));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(words.data()), a);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(words.data() + 4), b);
      return;
    }
    for (usize k = 0; k * 4 < words.size(); ++k) {
      // Inside the slot (16 bytes at least, 32 for a view's whole record), aligned.
      const __m128i four = _mm_load_si128(reinterpret_cast<const __m128i*>(handle + 16 * k));
      alignas(16) u32 part[4];
      _mm_store_si128(reinterpret_cast<__m128i*>(&part[0]), four);
      const usize n = std::min<usize>(4, words.size() - k * 4);
      std::copy_n(&part[0], n, words.begin() + static_cast<std::ptrdiff_t>(k * 4));
    }
    return;
  }
  // The handle is a descriptor slot the title passes back.
  std::memcpy(words.data(), reinterpret_cast<const void*>(handle), words.size_bytes());
}

// Writes the record words of view entry `i` of `generation` at `handle` (not
// 0); in a view's slot (32 bytes) with the five words `carried` after them.
void write_words(u64 handle, u32 i, u32 generation, const std::optional<std::array<u32, 5>>& carried) {
  const Writing writing(handle);
  if (carried) {
    // The handle is a view's descriptor slot, 32 bytes.
    const u32 words[8] = {kViewTag,      i,             generation,    (*carried)[0],
                          (*carried)[1], (*carried)[2], (*carried)[3], (*carried)[4]};
    std::memcpy(reinterpret_cast<void*>(handle), &words[0], sizeof words);
  } else {
    // The handle is a descriptor slot, at least 16 bytes.
    const u32 words[3] = {kViewTag, i, generation};
    std::memcpy(reinterpret_cast<void*>(handle), &words[0], sizeof words);
  }
}

// Writes `view`'s record at `handle` without making the host slot. False for no slot.
bool write_record(u64 handle, const View& v) {
  if (handle == 0) return false;
  // A sampler's slot is 16 bytes; a view's 32, whose words past the record carry nothing.
  const bool sampler = std::holds_alternative<Sampler>(v) || std::holds_alternative<ConsoleSampler>(v);
  const Words words = words_for(v);
  write_words(handle, words[0], words[1], sampler ? std::nullopt : std::optional<std::array<u32, 5>>(std::in_place));
  return true;
}

void record(u64 handle, const View& v) {
  if (write_record(handle, v)) mirror(handle, host::By::Write);
}

std::array<u32, 5> carry(const View& v, u32 i, u32 generation) {
  const auto f = hooks().stage_carry;
  return f != nullptr ? f(v, i, generation) : std::array<u32, 5>{};
}

// Runs `f`, a write at `handle`, while no making of the slot's host slot
// runs: under its host heap's lock over the slots' records (HostHeap::apart),
// or, before the host heap is made, under the lock its making replays the
// slots written by then under (host_heap). `f` may take the texture
// registry's lock (after those, as every making does) and no lock of this
// module's.
template <class F>
void apart_from_makings(u64 handle, F&& f) {
  const auto run = [](void* context) { (*static_cast<std::remove_reference_t<F>*>(context))(); };
  const auto slot = shader_slot(handle);
  if (!slot) return f();
  const auto apart = [&](const host::HostHeap* host) {
    if (host != nullptr && side().apart != nullptr)
      side().apart(host, slot->index, run, &f);
    else
      f();
  };
  const Heap& heap = *slot->heap;
  const host::HostHeap* host = nullptr;
  if (heap.host_got(host)) return apart(host);
  {
    std::lock_guard lock(heap.pending_mu);
    if (!heap.host_got(host) || host == nullptr) return f();
  }
  apart(host);
}

// The record of a texture event's `view` (a placed texture of texevents,
// create_placed_srv, or a view of a mip handle, write_mip_view) written at
// the title slot `handle`, its slot made at the next drain after the
// texture's copies.
//
// The record is the slot's own (texevents::slot_writing): a making judges a
// record of the registry by whether it is the slot's own or copied into it,
// and so the record it reads and the slot's own record it compares with must
// be of one time. Every making holds its host heap's lock over the slot's
// records from its read of the record to the end of its judgement; the
// record and its note as the slot's own are written under that lock
// (apart_from_makings), so a making reads both before the write or both
// after it.
void event_record(u64 handle, const View& v) {
  const Words words = words_for(v);
  const std::array<u32, 5> carried = carry(v, words[0], words[1]);
  apart_from_makings(handle, [&] {
    if (const auto f = hooks().texevents_slot_writing) f(handle, u64{words[1]} << 32 | u64{words[0]});
    write_words(handle, words[0], words[1], carried);
  });
  if (const auto f = hooks().texevents_slot_written) f(handle);
}

// `record` of a view of placed memory: a view of per-frame memory has its
// host view made now, by the calling thread, and its record carries the
// slot, or it reads bytes of the fed heap and its record carries their place
// (stage.rs's carry).
void placed_record(u64 handle, const View& v) {
  if (handle == 0) return;
  const Words words = words_for(v);
  write_words(handle, words[0], words[1], carry(v, words[0], words[1]));
  // With the padding normalized (normalize_placed_desc) a view of a texture
  // placed where one of the same shape was gets the record that view had, so
  // the slot would be taken for unchanged and keep the old texture's copy,
  // which the old texture's release then makes null (black squares until
  // something makes the slot again, seen at load-in). The title's create
  // always makes the slot, as every create did when the padding made each
  // record new.
  if (const auto slot = shader_slot(handle))
    if (const host::HostHeap* const host = host_made(*slot); host != nullptr) {
      if (side().remake != nullptr) side().remake(host, slot->index, handle, host::By::Write);
      return;
    }
  mirror(handle, host::By::Write);
}

// A description of N words, if the title passes one.
template <usize N>
std::optional<std::array<u32, N>> words_of(const std::array<u32, N>* desc) noexcept {
  if (desc == nullptr) return std::nullopt;
  std::array<u32, N> words;
  std::memcpy(words.data(), desc, sizeof words);
  return words;
}

}  // namespace

namespace {
// Spin iterations in read_record before sleeping 1 ms.
//
// 32 spins (~1 us) caused command-list recording threads to hit 1 ms sleeps
// on ordinary, unpreempted writes to other slots in the same stripe,
// producing periodic 50-100 ms frame-time spikes on Windows. 2048 spins
// (~tens of us) lets normal writers finish without sleeping while still
// backing off to 1 ms when a writer is genuinely preempted.
constexpr u32 kReadSpins = 2048;
}  // namespace

Writing::Writing(u64 handle) noexcept : stripe_(&stripe_of(handle)) {
  stripe_->fetch_add(1, std::memory_order_relaxed);
  // The count is seen before any of the record's words.
  std::atomic_thread_fence(std::memory_order_release);
}

Writing::~Writing() {
  // The record's words are stored before the write counts done.
  stripe_->fetch_add(kStripeDone - 1, std::memory_order_release);
}

void read_record(u64 handle, std::span<u32> words) noexcept {
  const std::atomic<u64>& stripe = stripe_of(handle);
  u32 spins_left = kReadSpins;
  for (;;) {
    const u64 before = stripe.load(std::memory_order_acquire);
    if (before % kStripeDone == 0) {
      read_words(handle, words);
      // The words are read before the stripe is read again.
      std::atomic_thread_fence(std::memory_order_acquire);
      if (stripe.load(std::memory_order_relaxed) == before) return;
    }
    // A preempted lower-priority writer needs a runnable CPU to finish.
    // Yielding only to other runnable peers can keep all cores busy.
    if (spins_left > 0) {
      --spins_left;
      _mm_pause();
    } else {
      Sleep(1);
    }
  }
}

std::optional<View> view_at(u32 i, u32 generation) {
  switch (kind_of(generation)) {
    case 0: {
      Tables& t = tables();
      std::shared_lock lock(t.views_mu);
      if (i >= t.views.list.size() || t.views.list[i].second != generation) return std::nullopt;
      return t.views.list[i].first;
    }
    case kConstant: {
      const ConstantView c = constant_of(i, generation);
      return View(Constant{c.address, c.size});
    }
    default: return placed_of(i, generation);
  }
}

std::optional<View> view(u64 handle) {
  if (handle == 0) return std::nullopt;
  u32 words[3];
  read_record(handle, words);
  if (words[0] != kViewTag) return std::nullopt;
  return view_at(words[1], words[2]);
}

std::optional<u32> entry_at(u64 handle) {
  if (handle == 0) return std::nullopt;
  u32 words[3];
  read_record(handle, words);
  if (words[0] != kViewTag || kind_of(words[2]) != 0) return std::nullopt;
  return words[1];
}

std::optional<u64> placed_address(u32 i, u32 generation) noexcept {
  if (kind_of(generation) != kPlaced) return std::nullopt;
  return placed_bits(i, generation).bits;
}

std::array<u64, 4> capture_slot(u64 handle) noexcept {
  // Most descriptor slots are aligned and have no writer. Check that case
  // once and let the ordinary reader handle contention and backoff.
  if (handle % 16 == 0) {
    const auto& stripe = stripe_of(handle);
    const u64 stamp = stripe.load(std::memory_order_acquire);
    if (stamp % kStripeDone == 0) {
      const __m128i lo = _mm_load_si128(reinterpret_cast<const __m128i*>(handle));
      const __m128i hi = _mm_load_si128(reinterpret_cast<const __m128i*>(handle + 16));
      std::atomic_thread_fence(std::memory_order_acquire);
      if (stripe.load(std::memory_order_relaxed) == stamp) {
        std::array<u64, 4> result;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(result.data()), lo);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(result.data() + 2), hi);
        return result;
      }
    }
  }
  std::array<u32, 8> words;
  read_record(handle, words);
  return std::bit_cast<std::array<u64, 4>>(words);
}

std::optional<View> view_from(std::span<const u32, 8> words) {
  if (words[0] != kViewTag) return std::nullopt;
  return view_at(words[1], words[2]);
}

std::optional<Record> staged_record(u64 handle) {
  // (The handle is a view's descriptor slot the title passes back, 32 bytes.)
  u32 words[8];
  read_record(handle, words);
  return staged_record_from(words);
}

std::optional<u64> structure_view_at(u64 handle) {
  if (!shader_slot(handle)) return std::nullopt;
  const auto v = view(handle);
  return v ? structure_address(*v) : std::nullopt;
}

void write_mip_view(u64 handle, const View& v) { event_record(handle, v); }

// ---- Slots waiting for a texture's host copy ----

void stated_late(usize resource) {
  Tables& t = tables();
  std::lock_guard lock(t.stated_late_mu);
  t.stated_late.push_back(resource);
}

bool waits(usize resource) {
  Tables& t = tables();
  std::lock_guard lock(t.waiting_mu);
  const auto found = t.waiting.find(resource);
  return found != t.waiting.end() && !found->second.empty();
}

void texture_made(usize resource) {
  Tables& t = tables();
  std::lock_guard lock(t.made_late_mu);
  t.made_late.push_back(resource);
}

void wait_for(usize resource, u64 handle) {
  // A texture with more slots waiting than this is in use for all we know
  // (its views are being copied about): its host copy is made.
  constexpr usize kMost = 64;
  bool many;
  {
    Tables& t = tables();
    std::lock_guard lock(t.waiting_mu);
    std::vector<u64>& slots = t.waiting[resource];
    if (std::ranges::find(slots, handle) == slots.end()) slots.push_back(handle);
    many = slots.size() > kMost;
  }
  if (many) {
    // Makes it, and notes it made.
    (void)resource::host_copy(object_of(resource));
  } else if (!resource::host_waits(object_of(resource))) {
    // Made by another thread since the slot was looked at: that making may
    // have been taken by make_waiting before this slot was noted.
    texture_made(resource);
  }
}

void make_waiting() {
  Tables& t = tables();
  // The copies a drain left to this submission (stated_late), first: each
  // making notes its texture made, for the slots below.
  std::vector<usize> stated;
  {
    std::lock_guard lock(t.stated_late_mu);
    stated.swap(t.stated_late);
  }
  for (const usize resource : stated) (void)resource::host_copy_stated(object_of(resource));
  std::vector<usize> made;
  {
    std::lock_guard lock(t.made_late_mu);
    made.swap(t.made_late);
  }
  for (const usize resource : made) {
    std::vector<u64> handles;
    {
      std::lock_guard lock(t.waiting_mu);
      if (const auto found = t.waiting.find(resource); found != t.waiting.end()) {
        handles = std::move(found->second);
        t.waiting.erase(found);
      }
    }
    for (const u64 handle : handles) {
      // Only if the slot still holds a view of that texture: the title may
      // have written it since (and a view of another texture without a host
      // copy must go on waiting). (Looked up first: the handle is read only
      // while its heap is there.)
      const auto slot = shader_slot(handle);
      if (!slot) continue;
      const auto v = view(handle);
      const bool same = v && (std::holds_alternative<Shader>(*v) || std::holds_alternative<Unordered>(*v)) &&
                        resources(*v)[0] == resource;
      if (!same) continue;
      if (const host::HostHeap* const host = host_made(*slot); host != nullptr && side().mirror_by != nullptr)
        side().mirror_by(host, slot->index, handle, host::By::Draw);
    }
  }
}

u64 ended_count() noexcept { return g_ended_count.load(std::memory_order_seq_cst); }

std::optional<std::vector<u32>> ended_in(u64 after, u64 upto) {
  if (upto <= after) return std::vector<u32>{};
  Tables& t = tables();
  std::lock_guard lock(t.ended_mu);
  if (t.ended.empty() || t.ended.front().first > after + 1) return std::nullopt;
  std::vector<u32> entries;
  bool skipping = true;
  for (auto e = t.ended.rbegin(); e != t.ended.rend(); ++e) {
    if (skipping && e->first > upto) continue;
    skipping = false;
    if (e->first <= after) break;
    entries.push_back(e->second);
  }
  return entries;
}

void forget(usize resource) {
  Tables& t = tables();
  {
    std::lock_guard lock(t.waiting_mu);
    t.waiting.erase(resource);
  }
  std::lock_guard lock(t.views_mu);
  Views& views = t.views;
  const auto named = views.by_resource.find(resource);
  if (named == views.by_resource.end()) return;
  const std::vector<u32> entries = std::move(named->second);
  views.by_resource.erase(named);
  // Under the views' lock, after the generation is changed: a record read
  // after a count names no view this release ended at or before it.
  std::lock_guard ended_lock(t.ended_mu);
  for (const u32 i : entries) {
    const View v = views.list[i].first;
    const u32 generation = views.list[i].second;
    // Entries freed through a view's other resource may hold another view by now.
    const auto indexed = views.index.find(v);
    const std::array<usize, 2> of = resources(v);
    if (indexed == views.index.end() || indexed->second != i || (of[0] != resource && of[1] != resource)) continue;
    views.index.erase(indexed);
    // (Below the bits that say a record is no table entry.)
    views.list[i].second = std::max((generation + 1) & kGenerations, u32{1});
    // The view's other resource (a counter) keeps a stale entry, which
    // `forget` of that resource skips.
    views.free.push_back(i);
    const usize cap = neo::fast_heap_pass_enabled() ? kEndedLog * 4 : kEndedLog;
    while (t.ended.size() >= cap) t.ended.pop_front();
    // (The count is given under the log's lock: the log's are in order.)
    t.ended.emplace_back(g_ended_count.fetch_add(1, std::memory_order_seq_cst) + 1, i);
    // Under the lock: a staged view made of the entry after this asks for
    // its generation and finds the new one.
    if (const auto f = hooks().stage_forgot) f(i, generation);
  }
}

// ---- View creation ----

void create_cbv(This, const std::array<u32, 4>* desc, u64 handle) {
  if (const auto words = words_of(desc))
    record(handle, Constant{u64{(*words)[0]} | u64{(*words)[1]} << 32, (*words)[2]});
}

void create_srv(This, This resource, const std::array<u32, 10>* desc, u64 handle) {
  record(handle, Shader{reinterpret_cast<usize>(resource), words_of(desc)});
}

void create_uav(This, This resource, This counter, const std::array<u32, 10>* desc, u64 handle) {
  record(handle, Unordered{reinterpret_cast<usize>(resource), reinterpret_cast<usize>(counter), words_of(desc)});
}

void create_placed_srv(This, const std::array<u32, 14>* resource, const std::array<u32, 16>* desc, u64 handle) {
  auto of = words_of(resource);
  auto words = words_of(desc);
  if (!of || !words) return;
  of = resource::placed_desc_key(*of);
  words = normalize_placed_desc(false, *words);
  const DescriptorHooks& h = hooks();
  // A mip handle where the address was: the view of the handle's texture
  // (mips.rs; the title's view writers call it directly).
  if (mip_is_handle(u64{(*words)[10]} | u64{(*words)[11]} << 32)) {
    if (h.mips_view_of != nullptr) h.mips_view_of(*of, *words, handle, true);
    return;
  }
  const View v = Placed{false, *of, *words};
  // A texture of texevents: its levels go up now, and the slot is made after
  // their copy, at the next submission.
  if (h.texevents_takes != nullptr && h.texevents_takes(v)) {
    if (h.texevents_placed != nullptr) h.texevents_placed(v);
    if (handle != 0) event_record(handle, v);
    return;
  }
  if (h.texevents_left != nullptr) h.texevents_left(v);
  placed_record(handle, v);
}

void create_placed_uav(This, const std::array<u32, 14>* resource, const std::array<u32, 16>* desc, u64 handle) {
  const auto of = words_of(resource);
  const auto words = words_of(desc);
  if (of && words)
    placed_record(handle, Placed{true, resource::placed_desc_key(*of), normalize_placed_desc(true, *words)});
}

void create_sampler(This, const std::array<u32, 13>* desc, u64 handle) {
  if (const auto words = words_of(desc)) record(handle, Sampler{*words});
}

void create_sampler_x(This, const std::array<u32, 27>* desc, u64 handle) {
  if (const auto words = words_of(desc)) record(handle, ConsoleSampler{*words});
}

// ---- Copies ----

void copy_simple(This, u32 count, u64 dst, u64 src, u32 kind) {
  const u64 step = increment(kind).value_or(0);
  const u64 len = u64{count} * step;
  if (dst == 0 || src == 0) return;
  // Slot by slot, each write counted in its stripe (Writing); from the last
  // slot back where the destination overlaps the source past its start, as a
  // copy of the whole range would.
  const bool back = dst > src && dst < src + len;
  for (u64 k = 0; k < u64{count}; ++k) {
    const u64 at = (back ? u64{count} - 1 - k : k) * step;
    const Writing writing(dst + at);
    // Both ranges are descriptor slots the title owns.
    std::memmove(reinterpret_cast<void*>(dst + at), reinterpret_cast<const void*>(src + at), static_cast<usize>(step));
  }
  for (u64 i = 0; i < u64{count}; ++i) mirror(dst + i * step, host::By::Write);
  // The only writes into the title's persistent tables.
  if (kind == kViews)
    if (const auto f = hooks().tablefill_written) f(dst, len);
}

void copy(This, u32 dst_ranges, const u64* dst_starts, const u32* dst_sizes, u32 src_ranges, const u64* src_starts,
          const u32* src_sizes, u32 kind) {
  const auto step = increment(kind);
  if (!step) return;
  if (dst_starts == nullptr || src_starts == nullptr) return;
  // Each range as (start, count); a null size array means one descriptor per
  // range. The title passes that many starts and sizes (or null sizes).
  u32 next = 0;
  u64 to = 0;
  u32 room = 0;
  const auto next_dst = [&] {
    if (next >= dst_ranges) return false;
    to = dst_starts[next];
    room = dst_sizes == nullptr ? 1 : dst_sizes[next];
    ++next;
    return true;
  };
  (void)next_dst();
  for (u32 s = 0; s < src_ranges; ++s) {
    u64 from = src_starts[s];
    u32 left = src_sizes == nullptr ? 1 : src_sizes[s];
    while (left > 0) {
      while (room == 0)
        if (!next_dst()) return;
      const u32 n = std::min(left, room);
      copy_simple(nullptr, n, to, from, kind);
      const u64 bytes = u64{n} * u64{*step};
      to += bytes;
      from += bytes;
      room -= n;
      left -= n;
    }
  }
}

// ---- The heap object ----

namespace {

Hresult heap_query(This self, const Iid* iid, This* out) {
  return object::answer(object::kDescriptorHeap, iid, object::is(iid, kHeapIids) ? self : nullptr, out);
}
u32 heap_release(This self) { return object::release_owned<Heap>(self); }
void heap_desc(This self, HeapDesc* out) {
  // The title passes room for a description.
  if (out != nullptr) *out = heap_of(self).desc;
}
// The same address for the CPU and the GPU start.
u64 heap_start(This self) { return heap_of(self).start; }

template <class F>
object::Fn fn(F f) {
  return reinterpret_cast<object::Fn>(f);
}

// IUnknown 3, object 4, device child 1, heap 3.
const auto kFunctions = [] {
  auto f = object::d3d12_object(object::missing_table<object::kDescriptorHeap, 24>());
  f[0] = fn(&heap_query);
  f[2] = fn(&heap_release);
  f[7] = fn(&object::parent_device);  // 0x38
  f[8] = fn(&heap_desc);              // 0x40
  f[9] = fn(&heap_start);             // 0x48 CPU
  f[10] = fn(&heap_start);            // 0x50 GPU
  return f;
}();

}  // namespace

Hresult create_heap(This, const HeapDesc* desc_ptr, const Iid* iid, This* out) {
  // The title passes a description (null is tolerated).
  if (desc_ptr == nullptr) return object::kInvalidArg;
  const HeapDesc desc = *desc_ptr;
  const auto step = increment(desc.kind);
  if (!step) return object::kInvalidArg;
  const u64 size = u64{*step} * u64{std::max(desc.count, u32{1})};
  // Read only as a hint: a title that passes the plain description has its
  // own stack or data after it.
  Placement placement;
  std::memcpy(&placement, reinterpret_cast<const u8*>(desc_ptr) + sizeof(HeapDesc), sizeof placement);
  // shortcut: a placement is recognised by its size matching the count, since
  // the plain and extended descriptions share the slot and the interface
  // version; find the flag that tells them apart if a title trips over this.
  const bool placed = placement.address != 0 && placement.size == size;
  LARP_LOG(Debug, "gpu", "descriptor heap: created", log_arg("kind", desc.kind), log_arg("count", desc.count),
           log_arg("flags", desc.flags), log_arg("nodes", desc.nodes), log_arg("placed", placed));
  u64 first;
  std::optional<resource::Memory> memory;
  if (placed) {
    first = placement.address;
  } else {
    auto made = resource::Memory::zeroed(size, 64);
    if (!made) return made.error();
    first = made->address();
    memory.emplace(std::move(*made));
  }
  const bool visible = (desc.flags & kShaderVisible) != 0 && (desc.kind == kViews || desc.kind == kSamplers);
  auto* const made = new Heap(kFunctions.data(), desc, first, std::move(memory));
  if (visible)
    shader_heaps_change([&](std::vector<Range>& heaps) { heaps.push_back({first, first + size, made, made->key}); });
  return object::hand_out(object::kDescriptorHeap, made, iid, kHeapIids, out);
}

// ---- Hooks ----

void set_host_side(const HostSide& s) noexcept { g_side.store(new HostSide(s), std::memory_order_release); }
const HostSide& host_side() noexcept { return side(); }

void set_descriptor_hooks(const DescriptorHooks& h) noexcept {
  g_hooks.store(new DescriptorHooks(h), std::memory_order_release);
}
const DescriptorHooks& descriptor_hooks() noexcept { return hooks(); }

void set_view_heap_limit(u32 null_slot) noexcept {
  if (const auto f = hooks().emit_set_view_heap_limit) return f(null_slot);
  g_view_limit.store(null_slot, std::memory_order_relaxed);
}
u32 view_heap_limit() noexcept {
  if (const auto f = hooks().emit_view_heap_limit) return f();
  return g_view_limit.load(std::memory_order_relaxed);
}
void set_view_title_limit(u32 null_slot) noexcept {
  if (const auto f = hooks().emit_set_view_title_limit) return f(null_slot);
  g_title_limit.store(null_slot, std::memory_order_relaxed);
}
u32 view_title_limit() noexcept {
  if (const auto f = hooks().emit_view_title_limit) return f();
  return g_title_limit.load(std::memory_order_relaxed);
}

u32 title_end(u32 size) noexcept {
  // The single slots and the staged views of a view heap, and its two null slots.
  constexpr u32 kSingles = u32{1} << 17, kStaged = u32{1} << 18;
  constexpr u32 kPast = 2 + kSingles + kStaged;
  return size > kPast ? size - kPast : 0;
}

void translate_as_host(u32 null_slot) noexcept {
  set_view_heap_limit(null_slot);
  set_view_title_limit(title_end(null_slot == ~u32{0} ? null_slot : null_slot + 1));
}

void install() noexcept {
  resource::ResourceHooks r = resource::resource_hooks();
  r.descriptor_texture_made = &texture_made;
  r.descriptor_waits = &waits;
  r.descriptor_forget = &forget;
  resource::set_resource_hooks(r);
  list::ListHooks l = list::list_hooks();
  l.descriptor_rtv_record = &list_rtv_record;
  l.descriptor_dsv_record = &list_dsv_record;
  list::set_list_hooks(l);
}

namespace detail {
Words entry_kept(const View& view, usize cap) {
  Tables& t = tables();
  std::lock_guard lock(t.views_mu);
  return t.views.entry_kept(view, cap);
}

void reset() noexcept {
  Tables& t = tables();
  {
    std::lock_guard lock(t.views_mu);
    t.views = Views{};
  }
  {
    std::lock_guard lock(t.waiting_mu);
    t.waiting.clear();
  }
  {
    std::lock_guard lock(t.made_late_mu);
    t.made_late.clear();
  }
  {
    std::lock_guard lock(t.stated_late_mu);
    t.stated_late.clear();
  }
  std::lock_guard lock(t.ended_mu);
  t.ended.clear();
  g_ended_count.store(0, std::memory_order_seq_cst);
}
}  // namespace detail

}  // namespace larp::gpu::descriptor
