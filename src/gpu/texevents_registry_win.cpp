// texevents.rs's registry: the host textures, the entries by address, what
// each title slot shows, the holds, and the uploads with their queue. The
// release's build (no `diagnostics` feature): the counts are not kept.
#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <deque>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>

#include "larp/core/log.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/texevents.h"
#include "larp/gpu/texheap.h"

namespace larp::gpu::texevents {

static_assert(sizeof(PlacedFootprint) == sizeof(D3D12_PLACED_SUBRESOURCE_FOOTPRINT));
static_assert(offsetof(PlacedFootprint, row_pitch) == offsetof(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, Footprint.RowPitch));
static_assert(sizeof(resource::ResourceDesc) == sizeof(D3D12_RESOURCE_DESC));

// ---- ResourceRef ----

ResourceRef ResourceRef::adopt(ID3D12Resource* resource) noexcept {
  ResourceRef r;
  r.p_ = resource;
  return r;
}
ResourceRef ResourceRef::share(ID3D12Resource* resource) noexcept {
  if (resource != nullptr) resource->AddRef();
  return adopt(resource);
}
ResourceRef::ResourceRef(const ResourceRef& other) noexcept : p_(other.p_) {
  if (p_ != nullptr) p_->AddRef();
}
ResourceRef::~ResourceRef() {
  if (p_ != nullptr) p_->Release();
}

namespace {

constexpr std::string_view kModule = "larp_gpu::texevents";
constexpr auto kRelaxed = std::memory_order_relaxed;

const D3D12_RESOURCE_DESC& host_desc_of(const resource::ResourceDesc& d) noexcept {
  return *reinterpret_cast<const D3D12_RESOURCE_DESC*>(&d);
}

ID3D12Device* device() {
  const auto hook = texevents_hooks().host_device;
  return hook != nullptr ? hook() : nullptr;
}
u64 host_finished() {
  const auto hook = texevents_hooks().host_finished;
  return hook != nullptr ? hook() : 0;
}
u64 host_started() {
  const auto hook = texevents_hooks().host_started;
  return hook != nullptr ? hook() : 0;
}

const descriptor::Placed* placed_view(const descriptor::View& view) noexcept {
  const auto* const p = std::get_if<descriptor::Placed>(&view);
  return p != nullptr && !p->unordered ? p : nullptr;
}

// Host textures of the registry alive, and their bytes; by size class; made
// and retired by event kind; made by who needed them first; those the host
// had no memory for; those made with another description than described.
std::atomic<u64> g_alive[2];
std::atomic<u64> g_alive_by[detail::kSizes.size() + 1][2];
std::atomic<u64> g_made[4], g_retired[4], g_made_by[3], g_not_made, g_made_unlike;

// Events numbered in their order.
std::atomic<u64> g_serial{1};

// A texture the title placed, by its start address.
struct Entry {
  resource::Words key{};
  // The first level its last event showed.
  u32 first = 0;
  u64 serial = 0;
  usize kind = 0;
  std::shared_ptr<const Shape> shape;
  std::shared_ptr<Hosted> hosted;
  u64 frame = 0;
};

// What a title slot shows: the address, the description key and the view
// words it was made from.
struct Shown {
  u64 address = 0;
  resource::Words key{};
  std::array<u32, 10> view{};
};

using Slots = std::vector<std::pair<u64, std::shared_ptr<Hosted>>>;

struct Registry {
  std::map<u64, Entry> entries;
  // Title slots whose host slot shows a texture of the registry: by handle
  // the view it was made from, and by address the handles and textures.
  // by_handle, written and lingering are only ever looked up by handle, never
  // walked in order: hashed (a slot's free asks all three on the title's
  // submitting thread).
  std::unordered_map<u64, Shown> by_handle;
  // Title slots whose record a texture event wrote, with that record's key.
  std::unordered_map<u64, u64> written;
  std::map<u64, Slots> by_address;
  // Title slots whose host slot still shows a texture whose memory the title
  // released.
  std::unordered_map<u64, std::pair<Shown, std::shared_ptr<Hosted>>> lingering;
  // By mip handle, in the order exchanged: the entries that wait behind the
  // handle's entry until a drain has sent their texture's copies.
  std::map<u64, std::vector<Entry>> waiting;

  void forget_slot(u64 handle) {
    lingering.erase(handle);
    const auto shown = by_handle.find(handle);
    if (shown == by_handle.end()) return;
    const u64 at = shown->second.address;
    by_handle.erase(shown);
    if (const auto slots = by_address.find(at); slots != by_address.end()) {
      std::erase_if(slots->second, [handle](const auto& s) { return s.first == handle; });
      if (slots->second.empty()) by_address.erase(slots);
    }
  }

  // The title slot at `handle` is made from `view` of the texture `found`
  // has, or (none) shows no texture of the registry.
  void show(u64 handle, const descriptor::View& view, const Found& found) {
    forget_slot(handle);
    const auto* const p = std::get_if<descriptor::Placed>(&view);
    if (!found.ok() || p == nullptr) return;
    const u64 at = detail::address(p->desc);
    Shown shown;
    shown.address = at;
    shown.key = resource::placed_desc_key(p->resource);
    std::copy_n(p->desc.begin(), 10, shown.view.begin());
    by_handle.insert_or_assign(handle, shown);
    by_address[at].emplace_back(handle, found.hosted);
  }

  // The entry at `address` leaves the registry, and those waiting behind it.
  void remove_entry(u64 address) {
    if (const auto e = entries.find(address); e != entries.end()) {
      const std::shared_ptr<Hosted> hosted = std::move(e->second.hosted);
      entries.erase(e);
      hosted->leave();
    }
    if (!waiting.empty()) {
      if (const auto w = waiting.find(address); w != waiting.end()) {
        const std::vector<Entry> behind = std::move(w->second);
        waiting.erase(w);
        for (const Entry& e : behind) e.hosted->leave();
      }
    }
  }

  // No entry at `address` after an event that makes none.
  void unplace(u64 address) {
    remove_entry(address);
    descriptor::stage::left(address, address + 1);
  }

  // The starts of the entries whose range meets [start, end).
  [[nodiscard]] std::vector<u64> meeting(u64 start, u64 end) const {
    std::vector<u64> out;
    if (auto before = entries.lower_bound(start); before != entries.begin()) {
      --before;
      if (before->second.shape->meets(before->first, start, end)) out.push_back(before->first);
    }
    if (start < end)
      for (auto e = entries.lower_bound(start); e != entries.end() && e->first < end; ++e) out.push_back(e->first);
    return out;
  }
};

std::mutex g_registry_mu;
Registry g_registry;

// What an upload's bytes are.
enum class Bytes : u8 {
  // Not read yet.
  Waiting,
  // The texture thread or a drain reads them.
  Reading,
  // Read: detiled into upload memory (none: not detiled, or no memory), and
  // the bytes counted against the bound.
  Read,
  // The texture's memory was released, or a drain took the upload.
  Dropped,
};

// An upload whose bytes are read after its event: by the texture thread, or
// by the drain if that comes first.
struct Late {
  std::shared_ptr<Hosted> hosted;
  std::shared_ptr<const Shape> shape;
  u64 address = 0;
  std::mutex mu;
  std::condition_variable settled;
  Bytes state = Bytes::Waiting;
  ResourceRef buffer;
  u64 offset = 0;
  u64 counted = 0;
};

struct Pending {
  std::shared_ptr<Late> late;
  u64 frame = 0;
};

struct Arena {
  ResourceRef buffer;
  u8* data = nullptr;
  u64 used = 0;
};

// What Queue::cut lacks, and what make_upload makes for it.
struct Want {
  bool own = false;
  u64 len = 0;
};
struct Made {
  bool own = false;
  ResourceRef buffer;
  u8* data = nullptr;
};

struct Queue {
  std::vector<Pending> uploads;
  std::vector<u64> mirrors;
  Slots unbind;
  // The upload bytes that wait, counted against kBound.
  u64 bytes = 0;
  std::optional<Arena> arena;
  // Uploads of texture objects the title fills.
  std::vector<ObjectUpload> objects;

  // `len` bytes of upload memory. `made`: a buffer made for this cut, used
  // if it is the one lacking; what is left of it (or the arena it replaced)
  // stays in `made` for the caller to drop outside the lock. The error: what
  // to make first.
  std::variant<Cut, Want> cut(u64 len, std::optional<Made>& made) {
    if (len > kOwnUpload) {
      if (made && made->own) {
        Cut c{std::move(made->buffer), 0, made->data};
        made.reset();
        return c;
      }
      return Want{true, len};
    }
    len = (len + kPlacement - 1) / kPlacement * kPlacement;
    if (!arena || arena->used + len > kArena) {
      if (!made || made->own) return Want{false, 0};
      std::optional<Arena> old = std::move(arena);
      arena = Arena{std::move(made->buffer), made->data, 0};
      if (old)
        made = Made{false, std::move(old->buffer), old->data};
      else
        made.reset();
    }
    Arena& a = *arena;
    const u64 at = a.used;
    a.used += len;
    return Cut{a.buffer, at, a.data + at};
  }
};

std::mutex g_queue_mu;
Queue g_queue;

std::optional<Made> make_upload(const Want& want) {
  const TexeventsHooks& hooks = texevents_hooks();
  if (device() == nullptr || hooks.host_upload_buffer == nullptr) return std::nullopt;
  ID3D12Resource* buffer = nullptr;
  u8* data = nullptr;
  if (!hooks.host_upload_buffer(want.own ? want.len : kArena, &buffer, &data) || buffer == nullptr) return std::nullopt;
  if (!want.own && hooks.host_name != nullptr) hooks.host_name(buffer, "texture events' upload memory");
  return Made{want.own, ResourceRef::adopt(buffer), data};
}

// `len` bytes of upload memory for `then`, run under the queue's lock, if
// `may` allows it there. None: not allowed, or the host has no memory.
template <typename May, typename Then>
std::optional<Cut> upload_then(u64 len, May&& may, Then&& then) {
  Want want;
  {
    const std::lock_guard lock(g_queue_mu);
    if (!may(g_queue)) return std::nullopt;
    std::optional<Made> none;
    auto cut = g_queue.cut(len, none);
    if (auto* const c = std::get_if<Cut>(&cut)) {
      then(g_queue, *c);
      return std::move(*c);
    }
    want = std::get<Want>(cut);
  }
  // (Made outside the lock; what is left over is let go outside it too.)
  std::optional<Made> made = make_upload(want);
  if (!made) return std::nullopt;
  const std::lock_guard lock(g_queue_mu);
  if (!may(g_queue)) return std::nullopt;
  auto cut = g_queue.cut(len, made);
  auto* const c = std::get_if<Cut>(&cut);
  if (c == nullptr) return std::nullopt;
  then(g_queue, *c);
  return std::move(*c);
}

// descriptor::stage::changed for the address: what a staged view shows there
// is another texture now.
void told(u64 address) { descriptor::stage::changed(address, address + 1); }

// Slots held on what they show (hold): the record's key, the texture waited
// for, whether the drain was told, and whether the slot showed nothing.
struct HeldSlot {
  u64 key = 0;
  std::shared_ptr<Hosted> hosted;
  bool due = false;
  bool nothing = false;
};
std::mutex g_held_mu;
std::map<u64, HeldSlot> g_held;
std::atomic<u64> g_holding{0};

// Released textures a slot still shows: (submission, frame, handle, texture).
struct Lingering {
  u64 number = 0;
  u64 frame = 0;
  u64 handle = 0;
  std::shared_ptr<Hosted> hosted;
};
std::mutex g_linger_mu;
std::vector<Lingering> g_linger;
std::atomic<u64> g_lingering{0};
constexpr u64 kLingerFrames = 2;

// Freed title slots whose host slot keeps the texture it showed until the
// title's pool has the slot back.
std::mutex g_freed_mu;
std::map<u64, std::shared_ptr<Hosted>> g_freed;
std::atomic<u64> g_freed_count{0};

// One event at a time.
std::mutex g_event_mu;

bool give_up_hold(u64 handle) {
  if (g_holding.load(kRelaxed) == 0) return false;
  const std::lock_guard lock(g_held_mu);
  if (g_held.erase(handle) == 0) return false;
  g_holding.fetch_sub(1, kRelaxed);
  return true;
}

Found find(const Registry& r, const descriptor::View& view) {
  Found none;
  const descriptor::Placed* const p = placed_view(view);
  if (p == nullptr) return none;
  const u64 at = detail::address(p->desc);
  if (at == 0) {
    none.miss = Miss::NoMemory;
    return none;
  }
  const resource::Words key = resource::placed_desc_key(p->resource);
  const auto e = r.entries.find(at);
  if (e == r.entries.end()) {
    none.miss = descriptor::mip_is_handle(at) ? Miss::Creation : Miss::NoEntry;
    return none;
  }
  if (e->second.key != key) return none;
  Found found;
  std::copy_n(p->desc.begin(), 10, found.words.begin());
  const Shape& s = *e->second.shape;
  if (s.held > 0 && !detail::from_level(found.words, s.base, s.held, s.levels)) return none;
  found.hosted = e->second.hosted;
  return found;
}

// Whether a list sent before `fresh`'s copy can read a slot made of it now:
// none if its copy is ahead of every reader; true if no submission runs.
std::optional<bool> exposure(const Hosted& fresh) {
  if (fresh.copied_before_any_reader()) return std::nullopt;
  return host_finished() >= host_started();
}

void read_late(Late& late, bool by_drain);

// The texture thread's queue.
struct TextureThread {
  std::mutex mu;
  std::condition_variable wake;
  // Queue::uploads owns the pending reads. A drain may finish one
  // before the worker gets here. Avoid keeping its texture alive.
  std::deque<std::weak_ptr<Late>> work;
  bool running = false;
};

// Hands the upload to the texture thread (started at the first), which reads
// its bytes; with no thread the drains read them.
void send_late(const std::shared_ptr<Late>& late) {
  static TextureThread* const thread = [] {
    auto* const t = new TextureThread;  // lives as long as its thread: the process
    try {
      std::thread([t] {
        SetThreadDescription(GetCurrentThread(), L"larp-textures");
        if (const auto hook = texevents_hooks().host_frame_thread; hook != nullptr) hook();
        for (;;) {
          std::shared_ptr<Late> next;
          {
            std::unique_lock lock(t->mu);
            t->wake.wait(lock, [t] { return !t->work.empty(); });
            next = t->work.front().lock();
            t->work.pop_front();
          }
          if (next) read_late(*next, false);
        }
      }).detach();
      t->running = true;
    } catch (const std::system_error& e) {
      log_text(Level::Warn, kModule,
               std::string("texture events: no texture thread, the drains read the textures' bytes: ") + e.what());
    }
    return t;
  }();
  if (!thread->running) return;
  {
    const std::lock_guard lock(thread->mu);
    thread->work.push_back(late);
  }
  thread->wake.notify_one();
}

// Reads the upload's bytes and detiles them into upload memory, if no one
// has yet. `by_drain`: the drain reads what the texture thread has not
// reached (and waits for one it is reading).
void read_late(Late& late, bool by_drain) {
  {
    std::unique_lock lock(late.mu);
    while (by_drain && late.state == Bytes::Reading) late.settled.wait(lock);
    if (late.state != Bytes::Waiting) return;
    late.state = Bytes::Reading;
  }
  // The state after the read, unless a release dropped the upload meanwhile.
  const auto settle = [&late](Bytes to, ResourceRef buffer = {}, u64 offset = 0, u64 counted = 0) {
    bool kept = false;
    {
      const std::lock_guard lock(late.mu);
      kept = late.state == Bytes::Reading;
      if (kept) {
        late.state = to;
        late.buffer = std::move(buffer);
        late.offset = offset;
        late.counted = counted;
      }
    }
    late.settled.notify_all();
    return kept;
  };
  if (late.hosted->texture(by_drain ? Maker::Drain : Maker::Thread) == nullptr) {
    if (settle(Bytes::Read)) {
      bool gone = false;
      {
        const std::lock_guard lock(g_registry_mu);
        const auto e = g_registry.entries.find(late.address);
        gone = e != g_registry.entries.end() && e->second.hosted == late.hosted;
        if (gone) g_registry.unplace(late.address);
      }
      if (gone) told(late.address);
    }
    return;
  }
  const detail::Footprints* const f = late.shape->footprints(late.hosted->desc());
  std::optional<Cut> memory;
  if (f != nullptr) {
    const u64 total = f->total;
    memory = upload_then(
        total, [by_drain, total](const Queue& q) { return by_drain || q.bytes == 0 || q.bytes + total <= kBound; },
        [by_drain, total](Queue& q, const Cut&) {
          if (!by_drain) q.bytes += total;
        });
  }
  if (f == nullptr || !memory) {
    // (Left to the drain; a drain's uploads nothing.)
    settle(by_drain ? Bytes::Read : Bytes::Waiting);
    return;
  }
  const bool detiled = detail::detile_into(
      late.shape->layout, detail::title_runs(late.address, late.shape->size, late.shape->runs), memory->data, f->parts);
  const u64 counted = by_drain ? 0 : f->total;
  // (Dropped while it was read: the release took nothing from the bound,
  // and the count stays until the next drain.)
  settle(Bytes::Read, detiled ? memory->buffer : ResourceRef{}, memory->offset, counted);
}

// Releases the entries that start in [start, start + len): they leave the
// registry, the slots that show them linger, and their uploads are dropped.
u64 release(u64 start, u64 len) {
  if (len == 0) return 0;
  const u64 end = start + len < start ? ~u64{0} : start + len;
  descriptor::stage::left(start, end);
  const std::lock_guard lock(g_registry_mu);
  Registry& r = g_registry;
  std::vector<u64> gone;
  for (auto e = r.entries.lower_bound(start); e != r.entries.end() && e->first < end; ++e) gone.push_back(e->first);
  for (const u64 a : gone) {
    r.remove_entry(a);
    told(a);
  }
  std::vector<u64> addresses;
  for (auto a = r.by_address.lower_bound(start); a != r.by_address.end() && a->first < end; ++a)
    addresses.push_back(a->first);
  Slots unbind;
  for (const u64 a : addresses) {
    auto node = r.by_address.extract(a);
    if (node.empty()) continue;
    for (auto& [handle, hosted] : node.mapped()) {
      if (const auto shown = r.by_handle.find(handle); shown != r.by_handle.end()) {
        r.lingering.insert_or_assign(handle, std::pair{shown->second, hosted});
        r.by_handle.erase(shown);
      }
      unbind.emplace_back(handle, hosted);
    }
  }
  {
    const std::lock_guard queue(g_queue_mu);
    Queue& q = g_queue;
    u64 freed = 0;
    for (const Pending& p : q.uploads) {
      if (p.late->address < start || p.late->address >= end) continue;
      ResourceRef dropped;
      {
        const std::lock_guard state(p.late->mu);
        if (p.late->state == Bytes::Dropped) continue;
        if (p.late->state == Bytes::Read) freed += p.late->counted;
        p.late->state = Bytes::Dropped;
        dropped = std::move(p.late->buffer);
      }
      p.late->settled.notify_all();
    }
    q.bytes = q.bytes > freed ? q.bytes - freed : 0;
    q.unbind.insert(q.unbind.end(), unbind.begin(), unbind.end());
  }
  return gone.size();
}

std::shared_ptr<Late> new_late(std::shared_ptr<Hosted> hosted, std::shared_ptr<const Shape> shape, u64 address) {
  auto late = std::make_shared<Late>();
  late->hosted = std::move(hosted);
  late->shape = std::move(shape);
  late->address = address;
  return late;
}

}  // namespace

// ---- Shape's footprints ----

const detail::Footprints* Shape::footprints(const resource::ResourceDesc& host) const {
  if (!footprints_cell) return nullptr;
  detail::FootprintsCell& cell = *footprints_cell;
  std::call_once(cell.once, [&] {
    cell.value = detail::footprints(host, held - base, base);
    cell.asked.store(true, std::memory_order_release);
  });
  return cell.value ? &*cell.value : nullptr;
}

const detail::Footprints* Shape::footprints_made() const noexcept {
  if (!footprints_cell || !footprints_cell->asked.load(std::memory_order_acquire)) return nullptr;
  return footprints_cell->value ? &*footprints_cell->value : nullptr;
}

// ---- Hosted ----

std::shared_ptr<Hosted> Hosted::make(const Shape& shape, usize kind) {
  if (device() == nullptr) return nullptr;
  const auto desc = resource::placed_host_desc(shape.desc);
  if (!desc) return nullptr;
  std::shared_ptr<Hosted> h(new Hosted);
  h->desc_ = *desc;
  h->title_ = shape.desc;
  h->kind_ = kind;
  return h;
}

std::shared_ptr<Hosted> Hosted::for_handle(const Shape& shape) { return make(shape, kMipHandle); }

std::shared_ptr<Hosted> Hosted::for_loaded(const Shape& shape) {
  std::shared_ptr<Hosted> h = make(shape, kMipHandle);
  if (h) h->rest_ = kShaderRead | static_cast<u32>(D3D12_RESOURCE_STATE_COPY_SOURCE);
  return h;
}

std::shared_ptr<Hosted> Hosted::moved(ID3D12Resource* texture, u64 bytes) const {
  const u64 heap_id = texheap::heap_of(texture).value_or(0);
  g_alive[0].fetch_add(1, kRelaxed);
  g_alive[1].fetch_add(bytes, kRelaxed);
  auto& sized = g_alive_by[detail::size_class(bytes)];
  sized[0].fetch_add(1, kRelaxed);
  sized[1].fetch_add(bytes, kRelaxed);
  g_made[kind_].fetch_add(1, kRelaxed);
  std::shared_ptr<Hosted> h(new Hosted);
  h->desc_ = desc_;
  h->title_ = title_;
  h->texture_ = texture;
  h->bytes_ = bytes;
  h->kind_ = kind_;
  h->rest_ = rest_;
  h->heap_.store(heap_id, kRelaxed);
  std::call_once(h->once_, [] {});
  h->state_.store(2, std::memory_order_release);
  return h;
}

ID3D12Resource* Hosted::texture(Maker by) {
  if (const u32 settled = state_.load(std::memory_order_acquire); settled != 0) {
    return settled == 2 ? texture_ : nullptr;
  }
  std::call_once(once_, [&] {
    u32 state = 1;
    ID3D12Device* const dev = device();
    if (dev != nullptr) {
      ID3D12Resource* const texture = resource::placed_host_texture(title_);
      if (texture == nullptr) {
        g_not_made.fetch_add(1, kRelaxed);
      } else {
        const D3D12_RESOURCE_DESC made = texture->GetDesc();
        const u64 bytes = dev->GetResourceAllocationInfo(0, 1, &made).SizeInBytes;
        // What the footprints go by.
        const D3D12_RESOURCE_DESC& d = host_desc_of(desc_);
        const bool unlike = made.Dimension != d.Dimension || made.Width != d.Width || made.Height != d.Height ||
                            made.DepthOrArraySize != d.DepthOrArraySize || made.MipLevels != d.MipLevels ||
                            made.Format != d.Format || made.SampleDesc.Count != d.SampleDesc.Count;
        if (unlike && g_made_unlike.fetch_add(1, kRelaxed) == 0) {
          log_text(Level::Error, kModule,
                   "texture events: a host texture was made with another description than the one its levels' "
                   "footprints were worked out from (said once; counted) made=" +
                       std::to_string(made.Width) + "x" + std::to_string(made.Height) + "x" +
                       std::to_string(made.DepthOrArraySize) + " levels " + std::to_string(made.MipLevels) +
                       " format " + std::to_string(static_cast<u32>(made.Format)) + " described=" +
                       std::to_string(d.Width) + "x" + std::to_string(d.Height) + "x" +
                       std::to_string(d.DepthOrArraySize) + " levels " + std::to_string(d.MipLevels) + " format " +
                       std::to_string(static_cast<u32>(d.Format)));
        }
        g_alive[0].fetch_add(1, kRelaxed);
        g_alive[1].fetch_add(bytes, kRelaxed);
        auto& sized = g_alive_by[detail::size_class(bytes)];
        sized[0].fetch_add(1, kRelaxed);
        sized[1].fetch_add(bytes, kRelaxed);
        g_made[kind_].fetch_add(1, kRelaxed);
        g_made_by[static_cast<usize>(by)].fetch_add(1, kRelaxed);
        texture_ = texture;
        bytes_ = bytes;
        heap_.store(texheap::heap_of(texture).value_or(0), kRelaxed);
        state = 2;
      }
    }
    state_.store(state, std::memory_order_release);
  });
  return texture_;
}

ID3D12Resource* Hosted::made() const noexcept {
  return state_.load(std::memory_order_acquire) == 2 ? texture_ : nullptr;
}

std::optional<u64> Hosted::bytes() const noexcept {
  if (state_.load(std::memory_order_acquire) != 2) return std::nullopt;
  return bytes_;
}

void Hosted::set_sent(u64 number) noexcept {
  u64 none = 0;
  sent_.compare_exchange_strong(none, number, kRelaxed, kRelaxed);
  ready_.store(true, kRelaxed);
}

void Hosted::enter() noexcept {
  entries_.fetch_add(1, kRelaxed);
  left_.store(false, kRelaxed);
}

void Hosted::leave() noexcept {
  if (entries_.fetch_sub(1, kRelaxed) <= 1) {
    entries_.store(0, kRelaxed);
    left_.store(true, kRelaxed);
  }
}

bool Hosted::copied_before_any_reader() const noexcept {
  const u64 sent = sent_.load(kRelaxed);
  return sent != 0 && host_finished() + 1 >= sent;
}

Hosted::~Hosted() {
  // (One that left before any needed it was never made.)
  if (state_.load(std::memory_order_acquire) != 2 || texture_ == nullptr) return;
  g_alive[0].fetch_sub(1, kRelaxed);
  g_alive[1].fetch_sub(bytes_, kRelaxed);
  auto& by = g_alive_by[detail::size_class(bytes_)];
  by[0].fetch_sub(1, kRelaxed);
  by[1].fetch_sub(bytes_, kRelaxed);
  g_retired[kind_].fetch_add(1, kRelaxed);
  // A running submission may still read it.
  if (const auto retire = texevents_hooks().host_retire; retire != nullptr)
    retire(texture_);
  else
    texture_->Release();
}

// ---- Events ----

void placed(const descriptor::View& view) {
  const descriptor::Placed* const p = placed_view(view);
  if (p == nullptr) return;
  const std::lock_guard one(g_event_mu);
  const u64 address = detail::address(p->desc);
  if (address == 0) return;
  if (descriptor::mip_is_handle(address)) return;
  const resource::ResourceHooks& rh = resource::resource_hooks();
  if (rh.pager_in_arena != nullptr && rh.pager_in_arena(static_cast<usize>(address), 1) && rh.mips_arena_texture != nullptr)
    rh.mips_arena_texture(address, true, p->resource);
  const resource::Words key = resource::placed_desc_key(p->resource);
  const u32 first = resource::first_mip(p->desc);
  const u64 serial = g_serial.fetch_add(1, kRelaxed);
  const auto refuse = [address] {
    {
      const std::lock_guard lock(g_registry_mu);
      g_registry.unplace(address);
    }
    told(address);
  };
  const std::shared_ptr<const Shape> s = shape(key, first, false);
  if (!s) {
    refuse();
    return;
  }
  usize kind = kNew;
  std::shared_ptr<Hosted> hosted;
  {
    const std::lock_guard lock(g_registry_mu);
    if (const auto e = g_registry.entries.find(address); e != g_registry.entries.end()) {
      if (e->second.key == key && e->second.first == first) {
        kind = kAgain;
        hosted = e->second.hosted;
      } else {
        kind = e->second.key == key ? kLevels : kOther;
      }
    }
  }
  const bool refilled = hosted != nullptr;
  if (!refilled) {
    hosted = Hosted::make(*s, kind);
    if (!hosted) {
      refuse();
      return;
    }
  }
  if (s->footprints(hosted->desc()) == nullptr) {
    refuse();
    return;
  }
  const u64 frame = frame::current();
  const std::lock_guard lock(g_registry_mu);
  Registry& r = g_registry;
  if (!refilled) {
    hosted->enter();
    Entry entry{key, first, serial, kind, s, hosted, frame};
    std::shared_ptr<Hosted> old;
    if (const auto e = r.entries.find(address); e != r.entries.end()) {
      old = std::move(e->second.hosted);
      e->second = std::move(entry);
    } else {
      r.entries.emplace(address, std::move(entry));
    }
    if (old) old->leave();
    told(address);
  } else if (const auto e = r.entries.find(address); e != r.entries.end() && e->second.hosted == hosted) {
    e->second.frame = frame;
    e->second.serial = serial;
    e->second.kind = kind;
  }
  hosted->queued.fetch_add(1, kRelaxed);
  const std::shared_ptr<Late> late = new_late(hosted, s, address);
  {
    const std::lock_guard queue(g_queue_mu);
    g_queue.uploads.push_back(Pending{late, frame});
  }
  send_late(late);
}

void slot_writing(u64 handle, u64 key) {
  const std::lock_guard lock(g_registry_mu);
  g_registry.written.insert_or_assign(handle, key);
}

void slot_written(u64 handle) {
  const std::lock_guard lock(g_queue_mu);
  g_queue.mirrors.push_back(handle);
}

void left(const descriptor::View&) {}

void released(usize start, usize len) { (void)release(start, len); }
void unmapped(usize at, usize len) { (void)release(at, len); }
void handle_released(u64 handle) { (void)release(handle, 1); }

void ours(usize at, usize len) {
  if (len == 0) return;
  const auto alias = texevents_hooks().streamed_alias;
  const usize other = alias != nullptr ? alias(at) : 0;
  const usize froms[2] = {at, other};
  for (usize i = 0; i < (other != 0 ? 2u : 1u); ++i) {
    const u64 start = froms[i], end = start + len < start ? ~u64{0} : start + len;
    const std::lock_guard lock(g_registry_mu);
    const std::vector<u64> hit = g_registry.meeting(start, end);
    if (hit.empty()) continue;
    const std::lock_guard queue(g_queue_mu);
    for (const u64 a : hit) {
      const auto e = g_registry.entries.find(a);
      if (e == g_registry.entries.end()) continue;
      e->second.hosted->queued.fetch_add(1, kRelaxed);
      g_queue.uploads.push_back(Pending{new_late(e->second.hosted, e->second.shape, a), frame::current()});
    }
  }
}

// ---- Lookups and slots ----

std::optional<bool> peek_ready(const descriptor::View& view) {
  const descriptor::Placed* const p = placed_view(view);
  if (p == nullptr) return std::nullopt;
  const resource::Words key = resource::placed_desc_key(p->resource);
  const std::lock_guard lock(g_registry_mu);
  const auto e = g_registry.entries.find(detail::address(p->desc));
  if (e == g_registry.entries.end() || e->second.key != key) return std::nullopt;
  return e->second.hosted->ready();
}

Found lookup(const descriptor::View& view) {
  const std::lock_guard lock(g_registry_mu);
  return find(g_registry, view);
}

void unshown(u64 handle) {
  const std::lock_guard lock(g_registry_mu);
  g_registry.forget_slot(handle);
}

void not_shown(u64 handle) {
  unshown(handle);
  not_held(handle);
}

void not_held(u64 handle) { (void)give_up_hold(handle); }

void slot_made(const Making&) {}
void nulled() {}
void flips_took(u64) {}

Hold hold(u64 handle, u64 key, const descriptor::View& view, bool) {
  const descriptor::Placed* const p = placed_view(view);
  if (p == nullptr) return Hold{false, std::nullopt, Found{}};
  if (g_holding.load(kRelaxed) > 0) {
    const std::lock_guard lock(g_held_mu);
    if (const auto h = g_held.find(handle); h != g_held.end() && h->second.key == key && !h->second.due)
      return Hold{true, std::nullopt, Found{}};
  }
  const u64 address = detail::address(p->desc);
  const resource::Words new_key = resource::placed_desc_key(p->resource);
  Found texture;
  std::shared_ptr<Hosted> fresh;
  bool released = false, keep = false;
  usize showed = kShowedNothing;
  std::optional<bool> early;
  {
    const std::lock_guard lock(g_registry_mu);
    Registry& r = g_registry;
    // What the slot is made of if it is made: read under the lock the
    // decision is taken under.
    texture = find(r, view);
    // What the slot shows: a texture of the registry, or one whose memory
    // the title released since, which the slot shows until it is made again
    // or its lists have finished.
    std::optional<std::pair<Shown, std::shared_ptr<Hosted>>> showing;
    if (const auto s = r.by_handle.find(handle); s != r.by_handle.end()) {
      if (const auto slots = r.by_address.find(s->second.address); slots != r.by_address.end())
        for (const auto& [h, old] : slots->second)
          if (h == handle) {
            showing.emplace(s->second, old);
            break;
          }
    } else {
      released = true;
      if (const auto l = r.lingering.find(handle); l != r.lingering.end()) showing = l->second;
    }
    if (const auto e = r.entries.find(address); e != r.entries.end() && e->second.key == new_key)
      fresh = e->second.hosted;
    if (!fresh) {
      released = released && showing.has_value();
      // (Kept on the released texture; else made null.)
      if (!released) r.show(handle, view, texture);
    } else {
      const auto written = r.written.find(handle);
      const bool own = written != r.written.end() && written->second == key;
      if (!showing) {
        showed = kShowedNothing;
      } else {
        const Shown& s = showing->first;
        // The record names the mip handle the slot shows: the same texture
        // by its name, the slot's own record or not.
        const bool same_mip_handle = s.address == address && descriptor::mip_is_handle(address);
        if (showing->second == fresh)
          showed = kShowedSame;
        else if (!own && !same_mip_handle)
          showed = kShowedCopied;
        else if (detail::same_texture(s.key, s.view, new_key, p->desc) ||
                 detail::same_but_place(s.key, s.view, new_key, p->desc))
          showed = s.address == address ? kShowedInPlace : kShowedMoved;
        else
          showed = kShowedOther;
      }
      // HeldSlot on what it shows (below), or made of `texture` and noted so.
      if (showed != kShowedSame) early = exposure(*fresh);
      keep = early.has_value() && (showed == kShowedInPlace || showed == kShowedMoved || showed == kShowedNothing);
      if (!keep) r.show(handle, view, texture);
    }
  }
  std::unique_lock held(g_held_mu, std::defer_lock);
  if (g_holding.load(kRelaxed) > 0) held.lock();
  if (!fresh) {
    // No texture to show: the making reads null, unless the slot shows a
    // released texture: then it keeps it, as the console's slot names
    // memory with nothing loaded yet, until its lists have finished or a
    // record with a texture comes.
    if (held.owns_lock() && g_held.erase(handle) != 0) g_holding.fetch_sub(1, kRelaxed);
    if (released) return Hold{true, std::nullopt, Found{}};
    return Hold{false, std::nullopt, std::move(texture)};
  }
  if (keep) {
    if (!held.owns_lock()) held.lock();
    if (const auto h = g_held.find(handle); h != g_held.end()) {
      h->second.key = key;
      h->second.hosted = fresh;
      h->second.due = false;
      h->second.nothing = h->second.nothing && showed == kShowedNothing;
    } else {
      g_held.emplace(handle, HeldSlot{key, fresh, false, showed == kShowedNothing});
      g_holding.fetch_add(1, kRelaxed);
    }
    return Hold{true, std::nullopt, Found{}};
  }
  if (held.owns_lock() && g_held.erase(handle) != 0) g_holding.fetch_sub(1, kRelaxed);
  return Hold{false, Making{showed, early}, std::move(texture)};
}

std::vector<u64> due() {
  std::vector<u64> out;
  if (g_holding.load(kRelaxed) > 0) {
    const std::lock_guard lock(g_held_mu);
    for (auto& [handle, h] : g_held) {
      if (h.hosted->has_left() || h.hosted->copied_before_any_reader()) {
        h.due = true;
        out.push_back(handle);
      }
    }
  }
  return out;
}

void linger(u64 handle, std::shared_ptr<Hosted> hosted, u64 number) {
  {
    const std::lock_guard lock(g_linger_mu);
    g_linger.push_back(Lingering{number, frame::current(), handle, std::move(hosted)});
  }
  g_lingering.fetch_add(1, kRelaxed);
}

std::vector<std::pair<u64, std::shared_ptr<Hosted>>> lingered(u64 finished) {
  std::vector<std::pair<u64, std::shared_ptr<Hosted>>> over;
  if (g_lingering.load(kRelaxed) == 0) return over;
  const u64 frame = frame::current();
  {
    std::unique_lock holding(g_held_mu, std::defer_lock);
    if (g_holding.load(kRelaxed) > 0) holding.lock();
    const std::lock_guard all(g_linger_mu);
    std::unique_lock freed(g_freed_mu, std::defer_lock);
    if (g_freed_count.load(kRelaxed) > 0) freed.lock();
    usize i = 0;
    while (i < g_linger.size()) {
      const Lingering& l = g_linger[i];
      if (l.number <= finished && l.frame + kLingerFrames <= frame &&
          !(holding.owns_lock() && g_held.contains(l.handle)) && !(freed.owns_lock() && g_freed.contains(l.handle))) {
        over.emplace_back(l.handle, std::move(g_linger[i].hosted));
        // (swap_remove)
        if (i + 1 != g_linger.size()) g_linger[i] = std::move(g_linger.back());
        g_linger.pop_back();
      } else {
        ++i;
      }
    }
  }
  if (over.empty()) return over;
  g_lingering.fetch_sub(over.size(), kRelaxed);
  const std::lock_guard lock(g_registry_mu);
  Registry& r = g_registry;
  std::erase_if(over, [&r](const auto& o) {
    if (const auto l = r.lingering.find(o.first); l != r.lingering.end() && l->second.second == o.second)
      r.lingering.erase(l);
    return r.by_handle.contains(o.first);
  });
  return over;
}

bool linger_over(u64 handle) {
  const std::lock_guard lock(g_registry_mu);
  if (g_registry.by_handle.contains(handle)) return false;
  if (g_holding.load(kRelaxed) > 0) {
    const std::lock_guard held(g_held_mu);
    if (g_held.contains(handle)) return false;
  }
  if (g_freed_count.load(kRelaxed) > 0) {
    const std::lock_guard freed(g_freed_mu);
    if (g_freed.contains(handle)) return false;
  }
  return true;
}

void record_as_made(u64 handle) { (void)give_up_hold(handle); }

void tried(u64 handle) {
  const std::lock_guard lock(g_held_mu);
  if (const auto h = g_held.find(handle); h != g_held.end() && h->second.due) {
    g_held.erase(h);
    g_holding.fetch_sub(1, kRelaxed);
  }
}

void slot_freed(u64 handle) {
  {
    const std::lock_guard lock(g_registry_mu);
    Registry& r = g_registry;
    r.written.erase(handle);
    std::shared_ptr<Hosted> lingering, shows;
    if (const auto l = r.lingering.find(handle); l != r.lingering.end()) lingering = l->second.second;
    if (const auto s = r.by_handle.find(handle); s != r.by_handle.end())
      if (const auto slots = r.by_address.find(s->second.address); slots != r.by_address.end())
        for (const auto& [h, hosted] : slots->second)
          if (h == handle) {
            shows = hosted;
            break;
          }
    r.forget_slot(handle);
    if (shows) {
      const std::lock_guard queue(g_queue_mu);
      g_queue.unbind.emplace_back(handle, shows);
    }
    const std::shared_ptr<Hosted> showed = shows ? shows : lingering;
    const std::lock_guard freed(g_freed_mu);
    if (!g_freed.contains(handle) && showed) {
      g_freed.emplace(handle, showed);
      g_freed_count.fetch_add(1, kRelaxed);
    }
  }
  (void)give_up_hold(handle);
}

void slot_returning(u64 handle) {
  if (g_freed_count.load(kRelaxed) == 0) return;
  std::shared_ptr<Hosted> showed;
  {
    const std::lock_guard freed(g_freed_mu);
    const auto f = g_freed.find(handle);
    if (f == g_freed.end()) return;
    showed = std::move(f->second);
    g_freed.erase(f);
  }
  g_freed_count.fetch_sub(1, kRelaxed);
  descriptor::mirror_now(handle);
  // (The texture is let go after the slot was made again.)
  showed.reset();
}

bool freed_held(u64 handle, const descriptor::View* view, bool) {
  if (g_freed_count.load(kRelaxed) == 0) return false;
  const std::lock_guard freed(g_freed_mu);
  const auto f = g_freed.find(handle);
  if (f == g_freed.end()) return false;
  if (view != nullptr) {
    g_freed.erase(f);
    g_freed_count.fetch_sub(1, kRelaxed);
    return false;
  }
  return true;
}

// ---- Mip handles ----

void handle_shows(u64 handle, const resource::Words& key, u32 first, std::shared_ptr<const Shape> shape,
                  std::shared_ptr<Hosted> hosted) {
  const u64 serial = g_serial.fetch_add(1, kRelaxed);
  const u64 frame = frame::current();
  bool replaced = false;
  {
    const std::lock_guard lock(g_registry_mu);
    Registry& r = g_registry;
    const auto shown = r.entries.find(handle);
    const bool waits = hosted->sent() == 0 && shown != r.entries.end();
    hosted->enter();
    Entry entry{key, first, serial, kLevels, std::move(shape), std::move(hosted), frame};
    if (waits) {
      r.waiting[handle].push_back(std::move(entry));
    } else {
      if (shown != r.entries.end()) {
        const std::shared_ptr<Hosted> old = std::move(shown->second.hosted);
        shown->second = std::move(entry);
        old->leave();
      } else {
        r.entries.emplace(handle, std::move(entry));
      }
      if (const auto w = r.waiting.find(handle); w != r.waiting.end()) {
        const std::vector<Entry> passed = std::move(w->second);
        r.waiting.erase(w);
        for (const Entry& e : passed) e.hosted->leave();
      }
      replaced = true;
    }
  }
  if (replaced) told(handle);
}

void handle_sent(u64 handle, const std::shared_ptr<Hosted>& hosted) {
  bool made = false;
  {
    const std::lock_guard lock(g_registry_mu);
    Registry& r = g_registry;
    const auto w = r.waiting.find(handle);
    if (w == r.waiting.end()) return;
    std::vector<Entry>& waiting = w->second;
    const auto at = std::find_if(waiting.begin(), waiting.end(), [&](const Entry& e) { return e.hosted == hosted; });
    if (at == waiting.end()) return;
    Entry entry = std::move(*at);
    // (Those ahead of it are passed.)
    const std::vector<Entry> ahead(std::make_move_iterator(waiting.begin()), std::make_move_iterator(at));
    waiting.erase(waiting.begin(), at + 1);
    if (waiting.empty()) r.waiting.erase(w);
    for (const Entry& e : ahead) e.hosted->leave();
    if (const auto shown = r.entries.find(handle); shown == r.entries.end()) {
      entry.hosted->leave();
    } else {
      const std::shared_ptr<Hosted> old = std::move(shown->second.hosted);
      shown->second = std::move(entry);
      old->leave();
      made = true;
    }
  }
  if (made) told(handle);
}

std::vector<u64> slots_showing(u64 address) {
  std::vector<u64> out;
  const std::lock_guard lock(g_registry_mu);
  if (const auto slots = g_registry.by_address.find(address); slots != g_registry.by_address.end())
    for (const auto& s : slots->second) out.push_back(s.first);
  return out;
}

// ---- The drain ----

std::vector<ObjectUpload> take_objects() {
  const std::lock_guard lock(g_queue_mu);
  return std::exchange(g_queue.objects, {});
}

std::optional<Cut> upload_memory(u64 len) {
  return upload_then(len, [](const Queue&) { return true; }, [](Queue&, const Cut&) {});
}

std::optional<std::vector<std::pair<u32, PlacedFootprint>>> Upload::copies() const {
  if (!from || !shape) return std::nullopt;
  const detail::Footprints* const f = shape->footprints_made();
  if (f == nullptr) return std::nullopt;
  std::vector<std::pair<u32, PlacedFootprint>> out;
  out.reserve(f->parts.size());
  for (usize i = 0; i < f->parts.size() && i < f->subresources.size(); ++i) {
    PlacedFootprint footprint = f->parts[i].footprint;
    footprint.offset += offset;
    out.emplace_back(f->subresources[i], footprint);
  }
  return out;
}

std::optional<Drained> take() {
  const auto unread = [](const Pending& p) {
    const std::lock_guard state(p.late->mu);
    return p.late->state == Bytes::Waiting || p.late->state == Bytes::Reading;
  };
  std::vector<Pending> pending;
  Drained out;
  for (;;) {
    // The uploads no one has read are read here, outside the queue's lock;
    // one the texture thread is reading is waited for.
    std::vector<std::shared_ptr<Late>> late;
    {
      const std::lock_guard lock(g_queue_mu);
      for (const Pending& p : g_queue.uploads)
        if (unread(p)) late.push_back(p.late);
    }
    for (const auto& l : late) read_late(*l, true);
    const std::lock_guard lock(g_queue_mu);
    Queue& q = g_queue;
    if (std::any_of(q.uploads.begin(), q.uploads.end(), unread)) continue;
    if (q.uploads.empty() && q.mirrors.empty() && q.unbind.empty()) return std::nullopt;
    q.bytes = 0;
    pending = std::move(q.uploads);
    out.mirrors = std::move(q.mirrors);
    out.unbind = std::move(q.unbind);
    q.uploads.clear();
    q.mirrors.clear();
    q.unbind.clear();
    break;
  }
  out.uploads.reserve(pending.size());
  for (Pending& p : pending) {
    Late& late = *p.late;
    late.hosted->queued.fetch_sub(1, kRelaxed);
    Upload upload;
    {
      const std::lock_guard state(late.mu);
      // A cancelled upload can otherwise make its first allocation at
      // the drain just to retire it. Keep the normal transitions for
      // existing textures, readers, slots and surviving registry entries.
      if (late.state == Bytes::Dropped && p.late.use_count() == 1 && late.hosted.use_count() == 1 &&
          late.hosted->has_left() && !late.hosted->made())
        continue;
      upload.hosted = late.hosted;
      if (late.state == Bytes::Read && late.buffer) {
        upload.from = std::move(late.buffer);
        upload.offset = late.offset;
        upload.shape = late.shape;
      }
      late.buffer = ResourceRef{};
      late.state = Bytes::Dropped;
    }
    out.uploads.push_back(std::move(upload));
  }
  return out;
}

namespace detail {

std::optional<Footprints> footprints(const resource::ResourceDesc& desc, u32 first, u32 base) {
  ID3D12Device* const dev = device();
  if (dev == nullptr) return std::nullopt;
  const D3D12_RESOURCE_DESC& d = host_desc_of(desc);
  const u32 mips = std::max<u32>(d.MipLevels, 1);
  const bool three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
  const u32 slices = three_d ? 1 : std::max<u32>(d.DepthOrArraySize, 1);
  const u32 subresources = mips * slices;
  // The ranges of subresources copied, each (first, count).
  std::vector<std::pair<u32, u32>> ranges;
  if (first == 0 || slices == 1) {
    const u32 from = std::min(first, subresources - 1);
    ranges.emplace_back(from, subresources - from);
  } else {
    const u32 from = std::min(first, mips - 1);
    for (u32 s = 0; s < slices; ++s) ranges.emplace_back(s * mips + from, mips - from);
  }
  Footprints out;
  out.parts.reserve(subresources);
  out.subresources.reserve(subresources);
  for (const auto& [start, count] : ranges) {
    // (A next range starts on the placement alignment; the first at 0.)
    out.total = (out.total + kPlacement - 1) / kPlacement * kPlacement;
    std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> placed_rows(count);
    std::vector<UINT> rows(count);
    UINT64 bytes = 0;
    dev->GetCopyableFootprints(&d, start, count, 0, placed_rows.data(), rows.data(), nullptr, &bytes);
    for (u32 i = 0; i < count; ++i) {
      const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& f = placed_rows[i];
      const u32 sub = start + i;
      Part part;
      part.mip = base + (three_d ? sub : sub % mips);
      part.slice = three_d ? 0 : sub / mips;
      part.footprint = PlacedFootprint{f.Offset + out.total, static_cast<u32>(f.Footprint.Format), f.Footprint.Width,
                                       f.Footprint.Height, f.Footprint.Depth, f.Footprint.RowPitch};
      part.rows = rows[i];
      out.parts.push_back(part);
      out.subresources.push_back(sub);
    }
    out.total += bytes;
  }
  return out;
}

bool detile_into(const tex::Layout& layout, std::span<const u8> tiled, u8* data, std::span<const Part> parts) {
  for (const Part& p : parts) {
    const usize pitch = p.footprint.row_pitch;
    const usize len = pitch * p.rows * p.footprint.depth;
    // The caller's upload memory holds every part's footprint.
    const std::span<u8> linear(data + p.footprint.offset, len);
    if (const auto done = layout.detile(tiled, p.mip, p.slice, linear, pitch, pitch * p.rows); !done) {
      static std::once_flag once;
      std::call_once(once, [&] {
        log_text(Level::Warn, kModule,
                 "texture of a title event not detiled mip=" + std::to_string(p.mip) + " slice=" + std::to_string(p.slice) +
                     " width=" + std::to_string(layout.desc.width) + " height=" + std::to_string(layout.desc.height) +
                     " mips=" + std::to_string(layout.desc.mips) + " swizzle=" + std::to_string(layout.desc.swizzle.value));
      });
      return false;
    }
  }
  return true;
}

std::span<const u8> title_runs(u64 address, usize size, std::span<const std::pair<u64, u64>> runs) {
  thread_local std::vector<u8> read;
  if (read.size() < size) read.resize(size, 0);
  const std::span<u8> bytes(read.data(), size);
  const TexeventsHooks& hooks = texevents_hooks();
  for (const auto& [run_at, run_len] : runs) {
    const usize at = static_cast<usize>(run_at), len = static_cast<usize>(run_len);
    if (at > size || len > size - at) continue;
    u8* const piece = bytes.data() + at;
    const u8* const from = reinterpret_cast<const u8*>(static_cast<usize>(address + at));
    if (hooks.host_read_title == nullptr || !hooks.host_read_title(from, piece, len)) {
      std::memset(piece, 0, len);
      if (hooks.host_copy_mapped != nullptr) hooks.host_copy_mapped(piece, from, len);
    }
  }
  return bytes;
}

void push_object(ObjectUpload upload) {
  const std::lock_guard lock(g_queue_mu);
  g_queue.objects.push_back(std::move(upload));
}

PlacedIn placed_sums(std::span<const std::pair<u64, u64>> placed) {
  const auto pages = [](u64 start, u64 end) {
    const u64 from = (start + 0xFFF) & ~u64{0xFFF}, to = end & ~u64{0xFFF};
    return to > from ? to - from : 0;
  };
  PlacedIn out;
  // The run of textures that touch, so far.
  std::optional<std::pair<u64, u64>> run;
  for (const auto& [at, size] : placed) {
    const u64 end = at + size;
    out.textures += 1;
    out.bytes += size;
    if (run && at <= run->second) {
      run->second = std::max(run->second, end);
      continue;
    }
    if (run) out.pages += pages(run->first, run->second);
    run = std::pair{at, end};
  }
  if (run) out.pages += pages(run->first, run->second);
  return out;
}

Sizes sizes() {
  Sizes s;
  {
    const std::lock_guard lock(g_registry_mu);
    s.entries = g_registry.entries.size();
    for (const auto& w : g_registry.waiting) s.waiting += w.second.size();
    s.shown = g_registry.by_handle.size();
    s.lingering = g_registry.lingering.size();
  }
  {
    const std::lock_guard lock(g_held_mu);
    s.held = g_held.size();
  }
  {
    const std::lock_guard lock(g_freed_mu);
    s.freed = g_freed.size();
  }
  const std::lock_guard lock(g_queue_mu);
  s.uploads = g_queue.uploads.size();
  return s;
}

void reset() {
  reset_objects();
  // (What is dropped is let go outside the locks.)
  Registry registry;
  Queue queue;
  std::map<u64, HeldSlot> held;
  std::vector<Lingering> linger_list;
  std::map<u64, std::shared_ptr<Hosted>> freed;
  {
    const std::lock_guard lock(g_registry_mu);
    std::swap(registry, g_registry);
  }
  {
    const std::lock_guard lock(g_queue_mu);
    std::swap(queue, g_queue);
  }
  {
    const std::lock_guard lock(g_held_mu);
    std::swap(held, g_held);
    g_holding.store(0, kRelaxed);
  }
  {
    const std::lock_guard lock(g_linger_mu);
    std::swap(linger_list, g_linger);
    g_lingering.store(0, kRelaxed);
  }
  const std::lock_guard lock(g_freed_mu);
  std::swap(freed, g_freed);
  g_freed_count.store(0, kRelaxed);
}

}  // namespace detail

PlacedIn placed_in(u64 base, u64 len) {
  const u64 end = base + len < base ? ~u64{0} : base + len;
  std::vector<std::pair<u64, u64>> placed;
  {
    const std::lock_guard lock(g_registry_mu);
    const auto& entries = g_registry.entries;
    for (auto e = entries.lower_bound(base); e != entries.end() && e->first < end; ++e)
      placed.emplace_back(e->first, e->second.shape->size);
  }
  return detail::placed_sums(placed);
}

}  // namespace larp::gpu::texevents
