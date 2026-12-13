// Port of larp-gpu shadow.rs at 06c7b857: the lookup of title buffers' host
// copies, their makers, the windows outside buffers and the uploads of owned
// copies. See gpu/shadow_lookup.h.
#include "larp/gpu/shadow_lookup.h"

#include <algorithm>
#include <cstdio>
#include <format>
#include <map>
#include <mutex>
#include <unordered_set>

#include "larp/gpu/bufobj.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/list.h"
#include "larp/gpu/ownedslab.h"
#include "larp/gpu/poolheap.h"
#include "larp/gpu/regions.h"

namespace larp::gpu::shadow {

namespace {

constexpr auto kRelaxed = std::memory_order_relaxed;
LookupHooks g_hooks;

std::atomic<u64> g_null_asks{0};
std::array<std::atomic<u64>, 2> g_let_go{};
std::array<std::atomic<u64>, 5> g_owned_uploads{};

constexpr u64 lines64(u64 len) noexcept { return (len + 0xffff) & ~u64{0xffff}; }

// Copies of title memory outside buffers, by (start, length).
std::mutex g_loose_lock;
std::map<std::pair<u64, u64>, ShadowRef> g_loose;

// The uploads waiting, and the upload memory they are cut from.
struct Sends {
  std::vector<OwnedSend> sends;
  staging::Staging staging{"upload memory of buffer objects and taken buffers", bufobj::upload_memory};
};
std::mutex g_sends_lock;
Sends g_sends;
std::atomic<bool> g_owned_waiting{false};

void name(const HostRef& buffer, const std::string& text) {
  if (g_hooks.name) g_hooks.name(buffer, text);
}
u64 gpu_of(const HostRef& buffer) { return g_hooks.gpu_address ? g_hooks.gpu_address(buffer) : 0; }
bool regions_owned(u64 at, u64 len) {
  return g_hooks.owned && g_hooks.owned(static_cast<usize>(at), static_cast<usize>(len));
}
bool touches_taken(u64 at, u64 len) {
  return g_hooks.touches_taken && g_hooks.touches_taken(static_cast<usize>(at), static_cast<usize>(len));
}
bool may_place(u64 bytes) { return g_hooks.may_place && g_hooks.may_place(bytes); }
void stage_changed(u64 start, u64 end) {
  if (g_hooks.stage_changed) g_hooks.stage_changed(start, end);
}

// A buffer of `size` bytes in the card's memory for a title buffer's copy, if
// the copy is to be there.
HostRef card_for(u64 size) {
  if (size < kCardLeast || size >= (u64{1} << 30)) return nullptr;
  if (!g_hooks.uav_buffer) return nullptr;
  if (!g_hooks.card_ready || !g_hooks.card_ready()) return nullptr;
  if (!g_hooks.host_ram_ok || !g_hooks.host_ram_ok()) return nullptr;
  if (!may_place(size)) return nullptr;
  auto& bytes = counters().card_bytes[0];
  if (bytes.fetch_add(size, kRelaxed) + size > kCardMost) {
    bytes.fetch_sub(size, kRelaxed);
    return nullptr;
  }
  HostRef buffer = g_hooks.uav_buffer(size);
  if (!buffer) bytes.fetch_sub(size, kRelaxed);
  return buffer;
}

// A buffer of `size` bytes in the card's memory that the CPU maps, for a window.
std::optional<Made> window_mapped_for(u64 size) {
  if (!g_hooks.card_mapped_buffer) return std::nullopt;
  auto& mapped = counters().mapped;
  const bool room = may_place(size);
  if (!room || mapped[0].fetch_add(size, kRelaxed) + size > kWindowMappedMost) {
    if (room) mapped[0].fetch_sub(size, kRelaxed);
    mapped[2].fetch_add(1, kRelaxed);
    return std::nullopt;
  }
  Made made = g_hooks.card_mapped_buffer(size);
  if (!made.buffer) {
    mapped[0].fetch_sub(size, kRelaxed);
    return std::nullopt;
  }
  mapped[1].fetch_add(1, kRelaxed);
  return made;
}

std::string hex(u64 v) { return std::format("{:#x}", v); }

// A mirrored copy of the title buffer `[start, start + len)`.
ShadowRef mirrored(u64 start, u64 len) {
  const u64 size = lines64(len);
  if (!g_hooks.shared_buffer) return nullptr;
  Made made = g_hooks.shared_buffer(size);
  if (!made.buffer) return nullptr;
  name(made.buffer, std::format("title buffer {}+{}", hex(start), hex(len)));
  std::unique_ptr<Card> card;
  HostRef buffer = std::move(made.buffer);
  if (HostRef on_card = card_for(size)) {
    name(on_card, std::format("title buffer {}+{} on the card", hex(start), hex(len)));
    card = std::make_unique<Card>();
    card->staging = std::move(buffer);
    card->size = size;
    buffer = std::move(on_card);
  }
  const u64 gpu = gpu_of(buffer);
  ShadowRef shadow = Shadow::make(std::move(buffer), made.data, gpu, start, len);
  if (!card && size < kCardLeast) counters().small[0].fetch_add(1, kRelaxed);
  shadow->card = std::move(card);
  return shadow;
}

// A copy's place in a heap shared with other copies, held by its buffer (com::ComHold as the buffer's private
// data): let go when the buffer is, after the last reference to it (descriptor slots, lists, retirements), so the
// heaps counted kept (ownedslab) are the heaps alive. False: not held, and let go here.
bool hold_place(const HostRef& buffer, ownedslab::Placed placed) {
  const auto hold = g_hooks.slab_hold;
  if (hold == nullptr || buffer == nullptr) return false;
  return com::ComHold<ownedslab::Placed>::hold(std::move(placed), [&](void* unknown) { return hold(buffer, unknown); });
}

// The copy of memory the GPU owns.
ShadowRef owned_copy(u64 start, u64 len, bool window) {
  const u64 size = lines64(len);
  auto& h = g_hooks;
  // The heap's reference pool_buffer and slab_place hand out, let go once
  // the buffer placed in it holds the heap (or was not made), as the Rust's
  // `heap` is dropped at the end of its closure.
  const auto let_go = [](void*& heap) {
    if (heap != nullptr && g_hooks.heap_release) g_hooks.heap_release(heap);
    heap = nullptr;
  };
  HostRef buffer;
  void* heap = nullptr;
  u64 offset = 0;
  if (!window && h.pool_buffer && h.pool_buffer(static_cast<usize>(start), size, &heap, &offset)) {
    // The Rust's closure returns at `host()?` with no host, before poolheap::refused.
    if (h.owned_title_buffer && (!h.host_present || h.host_present())) {
      buffer = h.owned_title_buffer(size, heap, offset);
      if (buffer && !(h.pool_hold && h.pool_hold(buffer, heap))) buffer = nullptr;
      if (!buffer && h.pool_refused) h.pool_refused();
    }
    let_go(heap);
  }
  if (!buffer && h.slab_place) {
    ownedslab::Placed placed;
    if (h.slab_place(size, &heap, &offset, &placed)) {
      if (h.owned_title_buffer) {
        HostRef made = h.owned_title_buffer(size, heap, offset);
        // Made, holding its heap and its place; else let go with both.
        if (made && h.pool_hold && h.pool_hold(made, heap) && hold_place(made, std::move(placed)))
          buffer = std::move(made);
      }
      let_go(heap);
    }
  }
  if (!buffer) {
    if (!h.owned_title_buffer) return nullptr;
    buffer = h.owned_title_buffer(size, nullptr, 0);
    if (!buffer) return nullptr;
  }
  name(buffer, std::format("title memory {}+{}, the GPU's", hex(start), hex(len)));
  const u64 gpu = gpu_of(buffer);
  ShadowRef s = Shadow::make(std::move(buffer), nullptr, gpu, start, len);
  s->watched.store(kNotWatched, kRelaxed);
  s->window = window;
  s->owned_memory = true;
  s->taken = !window && h.in_taken && h.in_taken(static_cast<usize>(start), static_cast<usize>(len));
  auto& c = counters();
  c.owned_live[0].fetch_add(1, kRelaxed);
  c.owned_live[1].fetch_add(size, kRelaxed);
  if (window) c.owned_live[2].fetch_add(1, kRelaxed);
  if (s->taken) {
    c.taken_live[0].fetch_add(1, kRelaxed);
    c.taken_live[1].fetch_add(size, kRelaxed);
    if (h.readback_of) s->readback_object = h.readback_of(static_cast<usize>(start), static_cast<usize>(len));
    s->readback = s->readback_object != nullptr;
  }
  return s;
}

// The title's graphics heap fed in the card's memory.
ShadowRef fed_copy(u64 start, u64 len) {
  const u64 size = lines64(len);
  if (!g_hooks.uav_buffer_in_heap) return nullptr;
  HostRef heap;
  HostRef buffer = g_hooks.uav_buffer_in_heap(size, kLead, &heap);
  if (!buffer) return nullptr;
  name(buffer, std::format("the title's graphics heap {}+{}, fed in the card's memory", hex(start), hex(len)));
  const u64 gpu = gpu_of(buffer);
  ShadowRef s = Shadow::make(std::move(buffer), nullptr, gpu, start, len);
  s->watched.store(kNotWatched, kRelaxed);
  s->owned_memory = true;
  s->fed_heap = true;
  s->lines = std::make_unique<Lines>();
  s->lines->heap = std::move(heap);
  s->lines->bytes = size;
  return s;
}

// The copy of a buffer object in its class.
ShadowRef uploaded_copy(const bufobj::ObjectRef& object) {
  const u64 start = object->start, len = object->len;
  const u64 size = lines64(len);
  if (!g_hooks.uav_buffer) return nullptr;
  HostRef buffer = g_hooks.uav_buffer(size);
  if (!buffer) return nullptr;
  name(buffer, std::format("buffer object {}+{}, uploaded", hex(start), hex(len)));
  const u64 gpu = gpu_of(buffer);
  ShadowRef s = Shadow::make(std::move(buffer), nullptr, gpu, start, len);
  s->watched.store(kNotWatched, kRelaxed);
  s->owned_memory = true;
  s->uploaded = object;
  counters().uploaded_live[0].fetch_add(1, kRelaxed);
  counters().uploaded_live[1].fetch_add(size, kRelaxed);
  return s;
}

// Small copies asked for this frame, by placement.
void note_small(Shadow& s) {
  if (!s.owned_memory && !s.mapped && lines64(s.len) < kCardLeast) {
    const u64 frame = g_hooks.frame_current ? g_hooks.frame_current() : 0;
    if (s.seen.load(kRelaxed) != frame && s.seen.exchange(frame, kRelaxed) != frame)
      counters().small[s.card ? 1 : 2].fetch_add(1, kRelaxed);
  }
}

void no_upload(const Shadow& s) {
  if (s.uploaded) {
    if (g_hooks.object_no_upload) g_hooks.object_no_upload();
  } else if (g_owned_uploads[4].fetch_add(1, kRelaxed) == 0 && g_hooks.say) {
    g_hooks.say(std::format("taken buffer: its bytes could not go up to its copy, no upload buffer (start {}, len {})",
                            hex(s.start), s.len));
  }
}

bool read_title(u64 start, std::span<u8> into) { return g_hooks.read_title && g_hooks.read_title(start, into); }

// `owned_upload` with the sends' lock held and the piece cut in that section.
void owned_upload_held(std::unique_lock<std::mutex> held, staging::Piece piece, const ShadowRef& s, Upload why) {
  const u64 len = s->len;
  std::span<u8> into(piece.data, static_cast<usize>(len));
  if (s->uploaded) {
    if (!read_title(s->start, into)) std::fill(into.begin(), into.end(), u8{0});
    if (g_hooks.object_sent) g_hooks.object_sent(*s->uploaded, why == Upload::First, into);
  } else {
    if (s->readback_object) {
      std::vector<u8> beside(static_cast<usize>(len));
      if (!read_title(s->start, beside)) std::fill(beside.begin(), beside.end(), u8{0});
      std::copy(beside.begin(), beside.end(), into.begin());
      if (g_hooks.readback_sent_up) g_hooks.readback_sent_up(s->readback_object, beside);
    } else if (!read_title(s->start, into)) {
      std::fill(into.begin(), into.end(), u8{0});
    }
    if (why != Upload::Readback) {
      const usize i = static_cast<usize>(why) * 2;
      g_owned_uploads[i].fetch_add(1, kRelaxed);
      g_owned_uploads[i + 1].fetch_add(len, kRelaxed);
    }
  }
  g_sends.sends.push_back(OwnedSend{s, std::move(piece.buffer), piece.offset, len, piece.arena});
  g_owned_waiting.store(true, std::memory_order_release);
  held.unlock();
}

ShadowRef loose(u64 address, u64 end, bool unsized_ask);

// An ask no registered title buffer holds (the table already let go).
ShadowRef missed(u64 address, u64 end, u64 len) {
  if (in_null_page(address)) {
    g_null_asks.fetch_add(1, kRelaxed);
    return nullptr;
  }
  return loose(address, end, len <= 1);
}

ShadowRef loose(u64 address, u64 end, bool unsized_ask) {
  std::unique_lock map(g_loose_lock);
  const auto window = detail::window_of(address, end, kWindow);
  const u64 start = window.first, len = window.second;
  if (start < kNullPage) {
    map.unlock();
    g_null_asks.fetch_add(1, kRelaxed);
    return nullptr;
  }
  const auto note = [&](Shadow& s) {
    if (g_hooks.note_used) g_hooks.note_used(s.used);
    u64 low = s.asked[0].load(kRelaxed);
    while (address < low && !s.asked[0].compare_exchange_weak(low, address, kRelaxed)) {
    }
    u64 high = s.asked[1].load(kRelaxed);
    while (end > high && !s.asked[1].compare_exchange_weak(high, end, kRelaxed)) {
    }
    if (unsized_ask) s.unsized_asks.fetch_add(1, kRelaxed);
  };
  const auto reaches = [&] {
    const auto [at, bytes] = detail::window_reach(address, end, start + len, unsized_ask);
    if (touches_taken(at, bytes) && g_hooks.ask_reaches_taken)
      g_hooks.ask_reaches_taken(static_cast<usize>(address), static_cast<usize>(bytes), static_cast<usize>(start),
                                static_cast<usize>(len));
  };
  if (auto it = g_loose.find({start, len}); it != g_loose.end()) {
    reaches();
    note(*it->second);
    return it->second;
  }
  if (regions_owned(start, len)) {
    if (g_hooks.refused_window) g_hooks.refused_window(static_cast<usize>(address), static_cast<usize>(end - address));
    ShadowRef s = owned_copy(start, len, true);
    if (!s) return nullptr;
    note(*s);
    g_loose.emplace(std::pair{start, len}, s);
    stage_changed(start, start + len);
    return s;
  }
  if (touches_taken(start, len)) {
    if (g_hooks.window_over_taken)
      g_hooks.window_over_taken(static_cast<usize>(address), static_cast<usize>(end - address),
                                static_cast<usize>(start), static_cast<usize>(len));
    reaches();
  }
  std::optional<Made> mapped = window_mapped_for(len);
  const bool is_mapped = mapped.has_value();
  Made made;
  if (mapped) {
    made = std::move(*mapped);
  } else {
    if (!g_hooks.shared_buffer) return nullptr;
    made = g_hooks.shared_buffer(len);
    if (!made.buffer) return nullptr;
  }
  name(made.buffer, std::format("title memory {}+{}", hex(start), hex(len)));
  const u64 gpu = gpu_of(made.buffer);
  ShadowRef s = Shadow::make(std::move(made.buffer), made.data, gpu, start, len);
  s->window = true;
  s->mapped = is_mapped;
  note(*s);
  g_loose.emplace(std::pair{start, len}, s);
  stage_changed(start, start + len);
  return s;
}

// The fed heap's copy for the title buffer `[start, start + len)` of the
// graphics heap, made and filled if it is not yet as the copy of `[from, to)`.
ShadowRef fed_for(u64 start, u64 len, u64 from, u64 to) {
  static std::mutex making_lock;
  std::unique_lock making(making_lock);
  auto& h = g_hooks;
  if (!h.feeding || !h.feeding(start, len)) return nullptr;
  if (ShadowRef fed = h.feed_holding ? h.feed_holding(start, len) : nullptr) return fed;
  if (h.feed_made && h.feed_made()) {
    if (h.feed_beside) h.feed_beside(start, len);
    return nullptr;
  }
  ShadowRef fed = fed_copy(from, to - from);
  if (fed && h.feed_fill && h.feed_fill(fed)) return fed;
  ShadowRef filled = h.feed_holding ? h.feed_holding(start, len) : nullptr;
  if (!filled && h.feed_refused)
    h.feed_refused(start, len, "its card buffer, or upload memory for its first fill, could not be made");
  making.unlock();
  fed.reset();
  return filled;
}

// What `lookup` read of a table entry when it decided what to make.
struct Seen {
  u64 end = 0;
  bool taken = false;
  bufobj::ObjectRef object;
  bool in_class = false;
  static Seen of(const detail::Entry& e) { return {e.end, e.taken, e.object, e.object && e.object->in_class()}; }
  [[nodiscard]] bool holds(const detail::Entry& e) const {
    if (e.end != end || e.taken != taken) return false;
    if (!e.object && !object) return true;
    return e.object && object && e.object == object && e.object->in_class() == in_class;
  }
};

enum class Plan : u8 { Uploaded, Owned, Fed, Mirrored };

ShadowRef lookup(u64 address, u64 len, u64 end) {
  // Upload memory made for a copy's first upload, carried to the next try.
  std::optional<staging::Made> upload;
  for (;;) {
    detail::Key key;
    Seen seen;
    Plan plan = Plan::Mirrored;
    u64 fed_from = 0, fed_to = 0;
    {
      auto table = detail::buffers();
      const auto span = detail::holding_span(table.map, address, end);
      if (!span) {
        table.guard.unlock();
        return missed(address, end, len);
      }
      key = span->key;
      const detail::Entry& entry = table.map.at(key);
      if (const ShadowRef& shadow = entry.shadow) {
        if (!entry.object && shadow->fed_heap)
          detail::keep(detail::Kept{detail::opened(), span->from, span->until, entry.end, shadow});
        if (entry.object && entry.object->in_class()) return shadow;
        if (!(entry.object && shadow->uploaded)) {
          note_small(*shadow);
          return shadow;
        }
      }
      const u64 bytes = entry.end - key.first;
      if (entry.object && entry.object->in_class()) {
        plan = Plan::Uploaded;
      } else if (regions_owned(key.first, bytes)) {
        plan = Plan::Owned;
      } else if (g_hooks.in_graphics_heap &&
                 g_hooks.in_graphics_heap(static_cast<usize>(key.first), static_cast<usize>(key.first + bytes)) &&
                 g_hooks.feeding && g_hooks.feeding(key.first, bytes)) {
        std::optional<std::pair<u64, u64>> heap;
        if (g_hooks.feed_on && g_hooks.feed_on() && !(g_hooks.feed_made && g_hooks.feed_made()))
          heap = detail::heap_buffer(table.map, key);
        std::tie(fed_from, fed_to) = heap.value_or(std::pair{key.first, key.first + bytes});
        plan = Plan::Fed;
      }
      seen = Seen::of(entry);
    }
    const u64 bytes = seen.end - key.first;
    ShadowRef copy;
    switch (plan) {
      case Plan::Uploaded:
        copy = uploaded_copy(seen.object);
        break;
      case Plan::Owned:
        copy = owned_copy(key.first, bytes, false);
        break;
      case Plan::Fed:
        copy = fed_for(key.first, bytes, fed_from, fed_to);
        if (!copy) copy = mirrored(key.first, bytes);
        break;
      case Plan::Mirrored:
        copy = mirrored(key.first, bytes);
        break;
    }
    if (!copy) return nullptr;
    // A reader can dirty the new copy as soon as the table lock is released.
    // Join before publication, outside the table lock. A losing copy leaves
    // a weak reference that the next card sweep prunes.
    if (copy->card) card_joined(copy);
    bool no_memory = false;
    for (;;) {
      auto table = detail::buffers_mut();
      detail::Entry* entry = nullptr;
      if (const auto k = detail::holding(table.map, address, end); k && *k == key) {
        auto it = table.map.find(key);
        if (it != table.map.end() && seen.holds(it->second)) entry = &it->second;
      }
      if (!entry) {
        table.guard.unlock();
        copy.reset();
        break;  // ask again
      }
      const bool stale = !seen.in_class && entry->shadow && entry->shadow->uploaded;
      if (!stale && entry->shadow) {
        ShadowRef shadow = entry->shadow;
        table.guard.unlock();
        copy.reset();
        note_small(*shadow);
        return shadow;
      }
      const bool first = copy->uploaded || (entry->taken && entry->upload && copy->taken);
      std::optional<std::pair<std::unique_lock<std::mutex>, staging::Piece>> sends;
      if (first && !no_memory) {
        std::unique_lock held(g_sends_lock);
        auto piece = g_sends.staging.cut_from(copy->len, upload);
        if (!piece) {
          const staging::Want want = piece.error();
          held.unlock();
          table.guard.unlock();
          upload.reset();
          upload = want.make();
          if (!upload) no_memory = true;
          continue;
        }
        g_owned_waiting.store(true, std::memory_order_release);
        sends.emplace(std::move(held), std::move(*piece));
      }
      if (copy->uploaded) copy->uploaded->first_use();
      if (copy->readback_object && g_hooks.readback_copy_made) g_hooks.readback_copy_made(copy->readback_object, copy);
      if (first && !copy->uploaded) entry->upload = false;
      ShadowRef old;
      if (stale) {
        old = std::move(entry->shadow);
        entry->shadow = nullptr;
      }
      if (old) stage_changed(key.first, entry->end);
      entry->shadow = copy;
      table.guard.unlock();
      if (sends) {
        owned_upload_held(std::move(sends->first), std::move(sends->second), copy, Upload::First);
      } else if (first) {
        no_upload(*copy);
      }
      if (old && g_hooks.retire) g_hooks.retire(std::move(old));
      note_small(*copy);
      return copy;
    }
  }
}

}  // namespace

void set_lookup_hooks(const LookupHooks& hooks) noexcept { g_hooks = hooks; }
const LookupHooks& lookup_hooks() noexcept { return g_hooks; }

ShadowRef find(u64 address, u64 len) {
  const u64 width = len > 1 ? len : 1;
  if (address > ~u64{0} - width) return nullptr;
  const u64 end = address + width;
  if (g_hooks.pieces_holds && g_hooks.pieces_holds(address, len))
    return g_hooks.pieces_answer ? g_hooks.pieces_answer(address) : nullptr;
  if (ShadowRef copy = detail::kept(address, end)) return copy;
  detail::let_go_ended();
  return lookup(address, len, end);
}

std::optional<u64> zeros() {
  static std::once_flag once;
  static HostRef buffer;
  static std::optional<u64> gpu;
  std::call_once(once, [] {
    if (!g_hooks.shared_buffer) return;
    Made made = g_hooks.shared_buffer(kNullPage);
    if (!made.buffer) return;
    name(made.buffer, "zeros for views at a null address");
    gpu = gpu_of(made.buffer);
    buffer = std::move(made.buffer);
  });
  return gpu;
}

std::string near(u64 va) {
  std::vector<std::tuple<u64, u64, u64>> all;
  {
    const auto table = detail::buffers();
    for (const auto& [k, e] : table.map)
      if (e.shadow) all.emplace_back(e.shadow->gpu_base, e.shadow->start, e.shadow->len);
  }
  {
    std::lock_guard guard(g_loose_lock);
    for (const auto& [k, s] : g_loose) all.emplace_back(s->gpu_base, s->start, s->len);
  }
  const std::tuple<u64, u64, u64>* below = nullptr;
  const std::tuple<u64, u64, u64>* above = nullptr;
  for (const auto& c : all) {
    if (std::get<0>(c) <= va) {
      if (!below || c > *below) below = &c;
    } else if (!above || c < *above) {
      above = &c;
    }
  }
  std::string text;
  if (below) {
    const auto [gpu, start, len] = *below;
    text = std::format("; the nearest title memory copy below it: {}+{} at host {}, offset {}", hex(start), hex(len),
                       hex(gpu), hex(va - gpu));
  } else {
    text = "; no title memory copy below it";
  }
  if (above) {
    const auto [gpu, start, len] = *above;
    text += std::format("; the nearest above: {}+{} at host {} ({} copies in all)", hex(start), hex(len), hex(gpu),
                        all.size());
  }
  return text;
}

void let_go_idle() {
  constexpr u64 kIdleFrames = 4;
  std::vector<ShadowRef> gone;
  {
    std::lock_guard guard(g_loose_lock);
    if (g_loose.empty()) return;
    const u64 idle_ms = g_hooks.ram_idle_ms ? g_hooks.ram_idle_ms() : 0;
    const bool tight = g_hooks.vram_tight && g_hooks.vram_tight();
    const u64 vram_idle_ms = tight ? std::min<u64>(idle_ms, 2'000) : idle_ms;
    for (auto it = g_loose.begin(); it != g_loose.end();) {
      const Shadow& s = *it->second;
      const u64 limit_ms = s.mapped || s.card ? vram_idle_ms : idle_ms;
      // (A count of 1: only the table holds it; ours is not taken yet.)
      const bool idle = !s.owned_memory && it->second.use_count() == 1 &&
                        (g_hooks.long_ago && g_hooks.long_ago(s.used.load(kRelaxed), limit_ms, kIdleFrames)) &&
                        (g_hooks.references ? g_hooks.references(s.buffer) : 1) == 1;
      if (idle) {
        gone.push_back(std::move(it->second));
        it = g_loose.erase(it);
      } else {
        ++it;
      }
    }
  }
  if (!gone.empty() && g_hooks.trail) {
    u64 bytes = 0;
    for (const auto& s : gone) bytes += s->len;
    g_hooks.trail(
        std::format("sweep: {} host copies of windows of title memory let go ({} KiB), held by no list and no slot",
                    gone.size(), bytes >> 10));
  }
  for (auto& s : gone) {
    g_let_go[0].fetch_add(1, kRelaxed);
    g_let_go[1].fetch_add(s->len, kRelaxed);
    const usize bytes = static_cast<usize>(s->len);
    if (g_hooks.retire_release) g_hooks.retire_release(bytes, std::move(s));
  }
}

void memory_line() {
  constexpr u64 kEveryMs = 60'000;
  static std::atomic<u64> next_at{0};
  const u64 now = g_hooks.now_ms ? g_hooks.now_ms() : 0;
  u64 next = next_at.load(kRelaxed);
  if (now < next || !next_at.compare_exchange_strong(next, now + kEveryMs, kRelaxed, kRelaxed)) return;
  detail::memory_line_now();
}

void detail::memory_line_now() {
  std::array<u64, 6> windows;
  {
    std::lock_guard guard(g_loose_lock);
    std::vector<detail::WindowHeld> held;
    held.reserve(g_loose.size());
    for (const auto& [k, s] : g_loose)
      held.push_back(detail::WindowHeld{reinterpret_cast<usize>(s.get()), s->len, static_cast<usize>(s.use_count()),
                                        g_hooks.references ? g_hooks.references(s->buffer) : 1});
    windows = detail::windows_held(held);
  }
  u64 kept = 0;  // the snapshot buffers kept for reuse (shadow.h's pool)
  for (const usize capacity : detail::pool_capacities()) kept += capacity;
  const std::array<u64, 6> numbered = g_hooks.memory_held ? g_hooks.memory_held() : std::array<u64, 6>{};
  const auto [started, finished] = g_hooks.submissions ? g_hooks.submissions() : std::pair<u64, u64>{0, 0};
  const u64 waiting = g_hooks.retired_waiting ? g_hooks.retired_waiting() : 0;
  if (!g_hooks.say) return;
  auto& c = counters();
  // Asked in the Rust's order (a call's arguments are evaluated in no set order).
  u64 committed = 0;
  const u64 resident = g_hooks.private_resident ? g_hooks.private_resident(&committed) : 0;
  const u64 placed = g_hooks.placed_textures ? g_hooks.placed_textures() : 0;
  const auto working_set = resident ? std::format("{} MB private and resident", resident >> 20)
                                    : "private working set unavailable";
  auto line = std::format(
      "memory: process {}; host copies of title memory {} alive {} MB; placed textures kept "
      "{}; snapshot buffers kept {} MB; submissions started and not finished {}; objects waiting for one to finish {}",
      working_set, c.live[0].load(kRelaxed), c.live[1].load(kRelaxed) >> 20, placed, kept >> 20,
      started > finished ? started - finished : 0, waiting);
  if (committed != 0) line += std::format("; process private commit {} MB", committed >> 20);
  g_hooks.say(line);
  g_hooks.say(std::format(
      "  windows of title memory outside buffers {} alive {} MB ({} MB mapped in the card's memory), {} of them {} MB "
      "held beside their table, {} of them {} MB shown by a view slot, {} let go so far {} MB",
      windows[0], windows[1] >> 20, c.mapped[0].load(kRelaxed) >> 20, windows[2], windows[3] >> 20, windows[4],
      windows[5] >> 20, g_let_go[0].load(kRelaxed), g_let_go[1].load(kRelaxed) >> 20));
  g_hooks.say(std::format(
      "  copies numbered for shaders that read title memory by address {} alive {} MB, {} of them {} MB named by "
      "none lately, {} held by nothing else let go so far {} MB",
      numbered[0], numbered[1] >> 20, numbered[2], numbered[3] >> 20, numbered[4], numbered[5] >> 20));
}

void owned_upload(const ShadowRef& copy, Upload why) {
  std::optional<staging::Made> made;
  for (;;) {
    std::unique_lock held(g_sends_lock);
    auto piece = g_sends.staging.cut_from(copy->len, made);
    if (piece) {
      owned_upload_held(std::move(held), std::move(*piece), copy, why);
      made.reset();
      return;
    }
    const staging::Want want = piece.error();
    held.unlock();
    made.reset();
    made = want.make();
    if (!made) {
      no_upload(*copy);
      return;
    }
  }
}

bool owned_sends_waiting() noexcept { return g_owned_waiting.load(std::memory_order_acquire); }

std::vector<OwnedSend> owned_sends(u64 number) {
  std::lock_guard guard(g_sends_lock);
  g_owned_waiting.store(false, std::memory_order_release);
  std::vector<OwnedSend> sends = std::exchange(g_sends.sends, {});
  for (const OwnedSend& send : sends) g_sends.staging.taken(send.arena, number);
  return sends;
}

void trim_uploads(u64 finished, u64 now) {
  std::vector<staging::Kept> released;
  {
    std::unique_lock held(g_sends_lock, std::try_to_lock);
    if (!held) return;
    released = g_sends.staging.trim(finished, now);
  }
}

u64 null_asks() noexcept { return g_null_asks.load(kRelaxed); }
std::array<u64, 2> let_go() noexcept { return {g_let_go[0].load(kRelaxed), g_let_go[1].load(kRelaxed)}; }
std::array<u64, 5> owned_uploads() noexcept {
  std::array<u64, 5> out{};
  for (usize i = 0; i < out.size(); ++i) out[i] = g_owned_uploads[i].load(kRelaxed);
  return out;
}

usize windows_over(u64 start, u64 end) {
  std::lock_guard guard(g_loose_lock);
  const u64 from = start > kWindow ? start - kWindow : 0;
  usize n = 0;
  for (auto it = g_loose.lower_bound({from, 0}); it != g_loose.end() && it->first < std::pair<u64, u64>{end, 0}; ++it)
    if (it->first.first + it->first.second > start) ++n;
  return n;
}

std::vector<std::pair<std::pair<u64, u64>, ShadowRef>> windows_alive() {
  std::lock_guard guard(g_loose_lock);
  return {g_loose.begin(), g_loose.end()};
}

void install() {
  LookupHooks h = g_hooks;
  h.owned = [](usize at, usize len) { return regions::owned(at, len); };
  h.in_taken = [](usize at, usize len) { return regions::in_taken(at, len); };
  h.touches_taken = [](usize at, usize len) { return regions::touches_taken(at, len); };
  h.in_graphics_heap = [](usize at, usize end) { return regions::in_graphics_heap(at, end); };
  h.ask_reaches_taken = [](usize at, usize len, usize start, usize bytes) {
    regions::ask_reaches_taken(at, len, start, bytes);
  };
  h.window_over_taken = [](usize at, usize len, usize start, usize bytes) {
    regions::window_over_taken(at, len, start, bytes);
  };
  h.refused_window = [](usize at, usize len) { regions::refused(regions::Refused::Window, at, len); };
  h.feed_on = [] { return heapfeed::on(); };
  h.feeding = [](u64 start, u64 len) { return heapfeed::feeding(start, len); };
  h.feed_made = [] { return heapfeed::made(); };
  h.feed_beside = [](u64 start, u64 len) { heapfeed::beside(start, len); };
  h.feed_refused = [](u64 start, u64 len, const char* why) { heapfeed::refused(start, len, why); };
  // The feed holds its copy as descriptor_host's opaque Shadow, made here as a ShadowRef.
  h.feed_holding = [](u64 start, u64 len) {
    return std::static_pointer_cast<Shadow>(std::const_pointer_cast<void>(heapfeed::holding(start, len)));
  };
  h.may_place = [](u64 bytes) { return cardmem::may_place(bytes); };
  h.vram_tight = [] {
    const auto f = cardmem::figures();
    if (!f) return false;
    const u64 target = cardmem::effective_target(*f);
    return f->used >= target || f->reserve() >= target - f->used;
  };
  h.pool_buffer = [](usize start, u64 size, void** heap, u64* offset) {
    const auto placed = poolheap::buffer(start, size);
    if (!placed) return false;
    *heap = placed->heap;
    *offset = placed->offset;
    return true;
  };
  h.pool_refused = [] { poolheap::refused(); };
  h.slab_place = [](u64 size, void** heap, u64* at, ownedslab::Placed* placed) {
    auto place = ownedslab::place(size);
    if (!place) return false;
    *heap = place->heap;
    *at = place->at;
    *placed = std::move(place->placed);
    return true;
  };
  h.object_sent = [](const bufobj::Object& object, bool first, std::span<const u8> bytes) {
    bufobj::sent(object, first ? bufobj::Sent::First : bufobj::Sent::Close, bytes);
  };
  h.object_no_upload = [] { bufobj::no_upload(); };
  h.stage_changed = [](u64 start, u64 end) { descriptor::stage::changed(start, end); };
  h.frame_current = [] { return frame::current(); };
  g_hooks = h;
  ShadowHooks table = shadow_hooks();
  table.owned_upload = [](const ShadowRef& copy, Upload why) { owned_upload(copy, why); };
  table.windows_over = [](u64 start, u64 end) { return windows_over(start, end); };
  set_shadow_hooks(table);
  // descriptor::host's and the lists' asks for a copy (shadow::find, the copy opaque there).
  gpu::descriptor::host::HostHooks views = gpu::descriptor::host::host_hooks();
  views.shadow_find = [](u64 address, u64 len) -> gpu::descriptor::host::Shadow { return find(address, len); };
  gpu::descriptor::host::set_host_hooks(views);
  list::ListHooks lists = list::list_hooks();
  lists.shadow_find = [](u64 address, u64 len) -> list::Shadow { return find(address, len); };
  list::set_list_hooks(lists);
  // draw.rs's Memo: its finds, the zeros buffer and a host buffer's GPU address.
  draw::DrawHooks draws = draw::draw_hooks();
  draws.shadow_find = [](u64 address, u64 len) -> ShadowRef { return find(address, len); };
  draws.shadow_zeros = [] { return zeros(); };
  draws.buffer_gpu = [](const HostRef& buffer) { return gpu_of(buffer); };
  draw::set_draw_hooks(draws);
}

namespace detail {
void lookup_reset() {
  std::map<std::pair<u64, u64>, ShadowRef> loose;
  std::vector<OwnedSend> sends;
  {
    std::lock_guard guard(g_loose_lock);
    loose.swap(g_loose);
  }
  {
    std::lock_guard guard(g_sends_lock);
    sends.swap(g_sends.sends);
    g_sends.staging = staging::Staging{"upload memory of buffer objects and taken buffers", bufobj::upload_memory};
  }
  g_owned_waiting.store(false);
  g_null_asks.store(0);
  for (auto& c : g_let_go) c.store(0);
  for (auto& c : g_owned_uploads) c.store(0);
  g_hooks = {};
}
}  // namespace detail

}  // namespace larp::gpu::shadow
