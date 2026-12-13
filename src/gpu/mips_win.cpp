#include "larp/gpu/mips.h"

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <thread>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "larp/core/log.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/formats.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/host.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/neo_card.h"
#include "larp/gpu/s3fifo.h"
#include "larp/gpu/texheap.h"

namespace larp::gpu::mips {

namespace detail {
// A transient buffer's bytes, freed with the last reference to them: the
// map's, and one per storage request that names memory in them.
struct Memory {
  u8* at = nullptr;
  usize len = 0;
  explicit Memory(usize n) : at(new u8[n]()), len(n) {}
  Memory(const Memory&) = delete;
  Memory& operator=(const Memory&) = delete;
  ~Memory() { delete[] at; }
};
}  // namespace detail

u8* Hold::data() const noexcept { return memory ? memory->at + from : nullptr; }

namespace {

using detail::Memory;
using texevents::Hosted;
using texevents::PlacedFootprint;
using texevents::Shape;
using Words = resource::Words;
using namespace detail;

constexpr std::string_view kModule = "larp_gpu::mips";
constexpr u32 kIndexBits = 24;
constexpr u32 kRecordBits = 40;
constexpr u64 kRecordMask = (u64{1} << kRecordBits) - 1;
// D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT.
constexpr u64 kPlacement = 512;
// Frames after a drop when its bytes are taken to be free space of the heaps.
constexpr u64 kGoingFrames = 3;

MipsHooks g_hooks;

std::string fmt(const char* format, ...) {
  char text[1024];
  va_list args;
  va_start(args, format);
  const int n = std::vsnprintf(text, sizeof text, format, args);
  va_end(args);
  return std::string(text, n < 0 ? 0 : std::min<usize>(static_cast<usize>(n), sizeof text - 1));
}

std::string hex_words(std::span<const u32> words) {
  std::string out = "[";
  for (usize i = 0; i < words.size(); ++i) out += fmt(i == 0 ? "%x" : ", %x", words[i]);
  return out + "]";
}

constexpr const char* kPremiseNames[kPremises] = {
    "a handle not known",
    "a handle used after its release",
    "a view or an object of another description than the handle's",
    "bytes landing past a transient buffer, at a handle, or twice in a buffer",
    "a buffer never completed (a view of levels whose reads have not landed, a release with reads to land, a failed "
    "read)",
    "a level's place in the layout disagreeing with a read's or a loaded texture's bytes or size",
    "a read or an issue with no change open",
    "a handle of one kind used as the other (a mip handle's call with a loaded handle, or the reverse)",
    "a resource object at a loaded handle asked for in a layout that writes",
    "a loaded handle's resource object mapped",
    "a texture view or object in a resource's chunk of the streaming arena (must be none: loaded textures are at "
    "their handles)",
    "a CPU reader's loaded texture with a resource object (its state is the title's lists')",
    "a loaded texture's level not read back",
    "loaded textures' pages the system would not take back",
    "a mip texture with no name (no file record for its texinfo, or the texinfo before its file's table): never kept",
    "a name found in the store with another description than the change's (the name does not name one texture)",
    "a read made for a change answered from the store",
    "a piece of a found texture detiled again differs from what filled it (LARP_KEPT_CHECK; expected 0)",
    "no budget reported for the card's memory (nothing is kept)",
};
std::atomic<u64> g_wrong[kPremises];
std::atomic<u64> g_said{0};

// A premise of the design found wrong: counted, said once per kind (with
// `what`), in every build.
template <typename What>
void premise(usize kind, What&& what) {
  if (g_wrong[kind].fetch_add(1, std::memory_order_relaxed) == 0) {
    const std::string text = what();
    log_text(Level::Warn, kModule,
             fmt("mip handles: a premise is wrong: %s: %s (said once; counted in the line \"mip handles: premises\")",
                 kPremiseNames[kind], text.c_str()));
  }
}

constexpr u64 handle_of(u32 index, u16 generation) noexcept {
  return kHandle | u64{generation} << kIndexBits | u64{index};
}

// The index and generation of `value`, if it has a handle's shape.
std::optional<std::pair<u32, u16>> parts(u64 value) noexcept {
  if (!is_handle(value) || (value & ~(kHandle | kRecordMask)) != 0) return std::nullopt;
  return std::pair{static_cast<u32>(value & ((u64{1} << kIndexBits) - 1)), static_cast<u16>(value >> kIndexBits)};
}

// What names a mip handle's texture: its content and the first title level
// it holds.
struct Name {
  u32 path = 0;
  u32 index = 0;
  u32 first = 0;
  friend constexpr auto operator<=>(const Name&, const Name&) = default;
};
static_assert(std::has_unique_object_representations_v<Name>);

// A change of a handle's level set.
struct Change {
  u64 id = 0;
  // The first title level the handle holds once it is complete.
  u32 first = 0;
  // The title levels it brings, [from, to).
  std::pair<u32, u32> fresh{};
  // The texture of its levels; null where the layout library does not know
  // the description, or the host makes no such texture.
  std::shared_ptr<const Shape> shape;
  std::shared_ptr<Hosted> hosted;
  // Its buffers not yet landed and detiled.
  u32 open = 0;
  bool issued = false;
  // The new levels' pieces detiled from its buffers, (level, slice).
  std::set<std::pair<u32, u32>> done;
  std::optional<Name> name;
  // Its texture was found in the store: the change is one of its users and
  // reads nothing.
  bool found = false;
};

// A loaded handle's upload memory, kept until its upload is on the queue.
struct Unsent {
  texevents::ResourceRef buffer;
  // The mapping's start: the footprints' offsets are from there.
  const u8* base = nullptr;
  std::vector<std::pair<u32, PlacedFootprint>> copies;
};

// A loaded handle's own part of its record.
struct Loading {
  bool field = false;
  bool told = false;
  u32 objects = 0;
  std::shared_ptr<const std::vector<u8>> row_prefix;
  std::optional<Unsent> unsent;
  bool sent = false;
};

struct Shown {
  u32 first = 0;
  std::shared_ptr<const Shape> shape;
  std::shared_ptr<Hosted> hosted;
};

// A handle's record.
struct Record {
  Range range;
  // `range.desc` as the views' descriptions are compared.
  Words key{};
  // The texture the handle shows; none before the first change is complete.
  std::optional<Shown> shown;
  // The name under which the store has the texture shown, if it is the
  // store's; whether it holds every piece of its levels.
  std::optional<Name> shown_name;
  bool shown_whole = false;
  // The first level of the last change opened.
  u32 target = 0;
  // Changes not complete, oldest first.
  std::deque<Change> changes;
  u64 next_change = 0;
  // With `range.cpu_read`: level 0's slices detiled so far, and the image
  // once they all are.
  std::map<u32, std::vector<u8>> cpu_slices;
  std::optional<CpuImage> cpu_image;
  std::unique_ptr<Loading> loaded;
  u8 pending_views = 0;
};

// A transient buffer: the destination of one read of a handle.
struct Buffer {
  u64 handle = 0;
  // The change it was asked for; none: its bytes are dropped.
  std::optional<u64> change;
  // Its place in the range's image.
  u64 offset = 0;
  std::shared_ptr<Memory> memory;
  std::map<usize, usize> landed;
  usize covered = 0;
  bool failed = false;
};

struct Slot {
  u16 generation = 1;
  std::optional<Record> record;
};

// A texture of the store.
struct Stored {
  std::shared_ptr<Hosted> hosted;
  Words key{};
  // The handles that show it and the open changes that took it; none: kept,
  // at `since`, of `bytes`.
  u32 users = 0;
  u64 since = 0;
  u64 bytes = 0;
  u8 reuse_freq = 0;
  bool viewed = false;
  bool graduated = false;
};

struct Going {
  u64 started = 0;
  u64 frame = 0;
  u64 bytes = 0;
};

u64 host_finished() {
  const auto f = texevents::texevents_hooks().host_finished;
  return f != nullptr ? f() : 0;
}
u64 host_started() {
  const auto f = texevents::texevents_hooks().host_started;
  return f != nullptr ? f() : 0;
}

// LARP_KEPT_MIPS_MB=<n>: an optional override of kept_limit, in MiB.
std::optional<u64> kept_cap() {
  static const std::optional<u64> cap = [] {
    char value[64];
    const DWORD n = GetEnvironmentVariableA("LARP_KEPT_MIPS_MB", value, sizeof value);
    const std::optional<u64> parsed =
        n > 0 && n < sizeof value ? parse_kept_cap(std::string_view(value, n)) : std::optional<u64>{};
    if (parsed)
      log_text(Level::Info, kModule,
               fmt("kept mip levels: no more than this kept (LARP_KEPT_MIPS_MB) mb=%llu",
                   static_cast<unsigned long long>(*parsed >> 20)));
    return parsed;
  }();
  return cap;
}

// LARP_NEO_MIPS_S3FIFO (off by default): size-aware 2-bit S3-FIFO eviction for
// kept mip levels in place of the release-order std::map.
neo::Switch g_s3fifo_on{0};
std::mutex g_s3fifo_mu;

bool s3fifo_on() {
  if (const u8 v = g_s3fifo_on.load(std::memory_order_acquire); v != 0) return v == 2;
  const std::lock_guard lock(g_s3fifo_mu);
  if (const u8 v = g_s3fifo_on.load(std::memory_order_acquire); v != 0) return v == 2;
  std::optional<std::string> v = neo::var("LARP_NEO_MIPS_S3FIFO");
  if (!v && neo::neo_calls().var == nullptr) {
    char value[64];
    const DWORD n = GetEnvironmentVariableA("LARP_NEO_MIPS_S3FIFO", value, sizeof value);
    if (n > 0 && n < sizeof value) v.emplace(value, n);
  }
  const bool on = neo::asked_on(v ? std::optional<std::string_view>(*v) : std::nullopt);
  neo::say(Level::Info, kModule,
           fmt("neo: size-aware 2-bit S3-FIFO eviction for kept mip levels (LARP_NEO_MIPS_S3FIFO, off unless 1) on=%s",
               on ? "true" : "false"));
  g_s3fifo_on.store(on ? 2 : 1, std::memory_order_release);
  return on;
}

// Every complete mip texture on the card by its name. Under the handles'
// lock.
struct Store {
  std::map<Name, Stored> by_name;
  // The kept side, least recently kept first: by when, the name.
  std::map<u64, Name> kept;
  S3Fifo<Name> s3fifo;
  u64 tick = 0;
  u64 kept_bytes = 0;
  std::deque<Going> going;
  std::optional<u64> looked;
  u64 limit = 0;

  // The texture of `name` for a change of a handle of description `key`,
  // now one of its users; null: not on the card.
  std::shared_ptr<Hosted> find(const Name& name, const Words& key, usize texinfo) {
    const auto it = by_name.find(name);
    if (it == by_name.end()) return nullptr;
    Stored& s = it->second;
    if (s.key != key) {
      premise(kKeptOtherDesc, [&] {
        return fmt("Name { path: %u, index: %u, first: %u } (texinfo %#zx) asked for with description %s; the store's "
                   "is of %s",
                   name.path, name.index, name.first, texinfo, hex_words(key).c_str(), hex_words(s.key).c_str());
      });
      return nullptr;
    }
    if (s.hosted->unmade()) return nullptr;
    if (s3fifo_on()) {
      if (s.users == 0) {
        const u8 had = s3fifo.frequency(name).value_or(0);
        s.graduated = s.graduated || s3fifo.in_main(name);
        s3fifo.erase(name);
        kept_bytes = kept_bytes > s.bytes ? kept_bytes - s.bytes : 0;
        s.reuse_freq = std::min<u8>(static_cast<u8>(had + 1), S3Fifo<Name>::kMaxFreq);
        s.viewed = false;
      } else {
        s.reuse_freq = std::min<u8>(static_cast<u8>(s.reuse_freq + 1), S3Fifo<Name>::kMaxFreq);
      }
    } else if (s.users == 0) {
      kept.erase(s.since);
      kept_bytes = kept_bytes > s.bytes ? kept_bytes - s.bytes : 0;
    }
    s.users += 1;
    return s.hosted;
  }

  // `hosted`, a complete texture of `name` that a handle shows from now on:
  // the store's, with that handle its user, unless a texture of the name has
  // users already. A kept one of the name is dropped for it.
  bool enter(const Name& name, const Words& key, const std::shared_ptr<Hosted>& hosted) {
    if (const auto it = by_name.find(name); it != by_name.end()) {
      if (it->second.users > 0) return false;
      if (s3fifo_on()) {
        s3fifo.erase(name);
      } else {
        kept.erase(it->second.since);
      }
      kept_bytes = kept_bytes > it->second.bytes ? kept_bytes - it->second.bytes : 0;
    }
    by_name[name] = Stored{hosted, key, 1, 0, 0};
    return true;
  }

  // Records a handle view on `name`; repeated views mark multi-use before release.
  void note_view(const Name& name) {
    const auto it = by_name.find(name);
    if (it == by_name.end()) return;
    Stored& s = it->second;
    if (s.users == 0) {
      (void)s3fifo.touch(name);
      return;
    }
    if (!s.viewed) {
      s.viewed = true;
    } else {
      s.reuse_freq = std::min<u8>(static_cast<u8>(s.reuse_freq + 1), S3Fifo<Name>::kMaxFreq);
    }
  }

  // One user of `name`'s texture `hosted` lets it go. With none left it is
  // kept, if the host made it; else it leaves the store.
  void release(const Name& name, const std::shared_ptr<Hosted>& hosted) {
    const auto it = by_name.find(name);
    if (it == by_name.end() || it->second.hosted != hosted) return;
    Stored& s = it->second;
    s.users = s.users > 0 ? s.users - 1 : 0;
    if (s.users > 0) return;
    const std::optional<u64> bytes = s.hosted->bytes();
    if (!bytes) {
      by_name.erase(it);
      return;
    }
    if (s3fifo_on()) {
      s.bytes = *bytes;
      const u8 f = s.reuse_freq;
      s.reuse_freq = 0;
      s.viewed = false;
      if (s.graduated) {
        s3fifo.insert_main(name, *bytes, f);
      } else {
        s3fifo.insert_kept(name, *bytes, f);
        s.graduated = s3fifo.in_main(name);
      }
      kept_bytes += *bytes;
      trim();
      return;
    }
    tick += 1;
    s.since = tick;
    s.bytes = *bytes;
    kept[tick] = name;
    kept_bytes += *bytes;
    trim();
  }

  // Drops kept textures, least recently kept first, until the host textures'
  // heaps have the free space the card's budget asks for. With no budget
  // reported, nothing is kept. The card is queried once a frame.
  void trim() {
    if (kept.empty() && s3fifo.empty()) return;
    const u64 frame = frame::current();
    if (looked == frame) {
      trim_to_limit(frame);
      return;
    }
    looked = frame;
    const u64 finished = host_finished();
    std::erase_if(going, [&](const Going& g) { return !(finished < g.started || frame < g.frame + kGoingFrames); });
    CardFigures f;
    if (g_hooks.cardmem_figures == nullptr || !g_hooks.cardmem_figures(&f)) {
      premise(kKeptNoBudget, [] {
        return std::string("the system reports no budget for the card's memory: nothing is kept, or up to "
                           "LARP_KEPT_MIPS_MB if set");
      });
      limit = kept_limit(std::nullopt, kept_cap());
      trim_to_limit(frame);
      return;
    }
    limit = kept_limit(f.target, kept_cap());
    // LarpCity Neo: nothing kept while the use is over the target (LARP_NEO_CARD_TRIM, common/0002).
    limit = neo::card::kept_limit(limit, kept_cap().has_value(), f.used, f.target);
    trim_to_limit(frame);
    u64 gone = 0;
    for (const Going& g : going) gone += g.bytes;
    const u64 sum = f.used + f.reserve < f.used ? ~u64{0} : f.used + f.reserve;
    const u64 asked = sum > f.target ? sum - f.target : 0;
    if (asked == 0) return;
    u64 heaps = 0, taken = 0;
    if (g_hooks.texheap_bytes == nullptr || !g_hooks.texheap_bytes(&heaps, &taken)) return;
    u64 space = (heaps > taken ? heaps - taken : 0) + gone;
    while (space < asked) {
      const u64 need = asked - space;
      const u64 target = kept_bytes > need ? kept_bytes - need : 0;
      const std::optional<u64> bytes = drop_oldest(frame, std::min(limit, target));
      if (!bytes) break;
      space += *bytes;
    }
  }

  void trim_to_limit(u64 frame) {
    while (limit == 0 || kept_bytes > limit)
      if (!drop_oldest(frame, limit)) break;
  }

  // The least recently kept texture (or S3-FIFO's victim) leaves the store:
  // its bytes, none with nothing kept.
  std::optional<u64> drop_oldest(u64 frame, u64 target_bytes) {
    Name name;
    if (s3fifo_on()) {
      const std::optional<Name> victim = s3fifo.evict_one(target_bytes);
      if (!victim) return std::nullopt;
      name = *victim;
    } else {
      if (kept.empty()) return std::nullopt;
      name = kept.begin()->second;
      kept.erase(kept.begin());
    }
    return drop_named(frame, name);
  }

  std::optional<u64> drop_named(u64 frame, const Name& name) {
    const auto it = by_name.find(name);
    if (it == by_name.end()) return std::nullopt;
    const u64 bytes = it->second.bytes;
    // (The texture goes outside nothing: Hosted's end retires it.)
    by_name.erase(it);
    kept_bytes = kept_bytes > bytes ? kept_bytes - bytes : 0;
    going.push_back(Going{host_started(), frame, bytes});
    if (g_hooks.cardmem_kept_dropped != nullptr) g_hooks.cardmem_kept_dropped(bytes);
    return bytes;
  }

  template <typename Pred>
  u64 drop_where(u64 frame, Pred&& which) {
    std::vector<Name> picked;
    for (const auto& [name, s] : by_name) {
      if (s.users == 0 && which(s)) picked.push_back(name);
    }
    u64 dropped = 0;
    const bool use_s3 = s3fifo_on();
    for (const Name& name : picked) {
      const auto it = by_name.find(name);
      if (it == by_name.end() || it->second.users != 0) continue;
      if (use_s3) {
        s3fifo.erase(name);
      } else {
        kept.erase(it->second.since);
      }
      (void)drop_named(frame, name);
      ++dropped;
    }
    return dropped;
  }
};

struct Mips {
  std::vector<Slot> slots;
  std::deque<u32> free;
  // By the address of their bytes.
  std::map<usize, Buffer> buffers;
  Store store;
};

std::mutex g_mu;
Mips& mips_locked() {
  static Mips* const m = new Mips;
  return *m;
}
// Buffers registered and not landed: with none, a request's destination is
// title memory, with no look at the map.
std::atomic<u64> g_buffers{0};

std::mutex g_ops_mu;
std::vector<Op> g_ops;

constexpr u64 kCompactMostBytes = u64{32} << 20;
constexpr usize kCompactMostTextures = 48;
constexpr usize kCompactHeaps = 64;
constexpr u64 kSparseMilli = 500;
constexpr u64 kCompactEvery = 4;
constexpr u32 kCompactMostRefused = 4;

std::atomic<u64> g_compact_looks{0};
std::atomic<u64> g_compacted[4]{};
CompactGuard g_compact_guard{};

std::optional<u32> single_plane_subresources(const resource::ResourceDesc& raw_desc) noexcept {
  const auto& desc = reinterpret_cast<const D3D12_RESOURCE_DESC&>(raw_desc);
  switch (desc.Format) {
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
    case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
    case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
    case DXGI_FORMAT_NV12:
    case DXGI_FORMAT_P010:
    case DXGI_FORMAT_P016:
    case DXGI_FORMAT_420_OPAQUE:
    case DXGI_FORMAT_NV11:
      return std::nullopt;
    default:
      break;
  }
  if (desc.SampleDesc.Count != 1) return std::nullopt;
  const u32 slices = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1u : u32{desc.DepthOrArraySize};
  return u32{desc.MipLevels} * slices;
}

// Textures made ahead (neo): the submission's mips_send makes an op's textures that are not made yet
// (Hosted::texture, a placed resource on the card) while the GPU waits for that submission. Two threads of ours make
// them as the ops are queued instead; Hosted::texture's once makes each one once whoever asks first, so the
// submission finds them made (or waits for the one being made, no longer than it would have taken itself).
// LARP_NEO_PREMAKE=0: off.
struct Premake {
  std::mutex mu;
  std::condition_variable wake;
  std::deque<std::weak_ptr<Hosted>> work;
};

bool premake_on() {
  static const bool on = [] {
    const char* const v = std::getenv("LARP_NEO_PREMAKE");
    return v == nullptr || std::strcmp(v, "0") != 0;
  }();
  return on;
}

Premake* premake_pool() {
  static Premake* const p = [] {
    auto* const made = new Premake;  // lives as long as its threads: the process
    for (int i = 0; i < 2; ++i) {
      try {
        std::thread([made] {
          SetThreadDescription(GetCurrentThread(), L"larp-premake");
          for (;;) {
            std::shared_ptr<Hosted> h;
            {
              std::unique_lock lock(made->mu);
              made->wake.wait(lock, [made] { return !made->work.empty(); });
              h = made->work.front().lock();
              made->work.pop_front();
            }
            if (h && h->made() == nullptr && !h->unmade()) (void)h->texture(texevents::Maker::Thread);
          }
        }).detach();
      } catch (const std::system_error&) {
      }
    }
    return made;
  }();
  return p;
}

void premake(const std::shared_ptr<Hosted>& h) {
  if (!h || !premake_on() || h->made() != nullptr || h->unmade()) return;
  // Only with the host's device: with none, Hosted::texture would settle the texture as never made.
  if (g_hooks.host_can_premake == nullptr || !g_hooks.host_can_premake()) return;
  Premake* const p = premake_pool();
  {
    const std::lock_guard lock(p->mu);
    p->work.push_back(h);
  }
  p->wake.notify_one();
}

void premake_ops(const std::vector<Op>& ops) {
  for (const Op& op : ops) {
    premake(op.into);
    premake(op.from);
  }
}

std::atomic<u64> g_given_up{0};

// The loaded textures handed out on this thread since its last place ended:
// handle, memory, bytes.
struct Note {
  u64 handle = 0;
  usize memory = 0;
  usize len = 0;
};
thread_local std::vector<Note> t_notes;

// The arena textures a thread notes at most until its next place ends.
constexpr usize kArenaNoted = 256;
// How many distinct textures in a resource's chunk in_chunk says.
constexpr usize kArenaSaid = 64;
struct ArenaNote {
  u64 address = 0;
  bool view = false;
  Words desc{};
};
thread_local std::deque<ArenaNote> t_arena_notes;
std::mutex g_arena_mu;
std::set<std::pair<bool, Words>> g_arena_seen;

// The record of `handle`, or (null) the premise its use breaks in `why`: not
// of a handle's shape or never handed out, or released.
Record* record_in(std::vector<Slot>& slots, u64 handle, usize* why) {
  usize unused = 0;
  usize& w = why != nullptr ? *why : unused;
  const auto p = parts(handle);
  if (!p || p->first >= slots.size() || p->second == 0) {
    w = kUnknown;
    return nullptr;
  }
  Slot& slot = slots[p->first];
  if (slot.generation != p->second || !slot.record) {
    w = kStale;
    return nullptr;
  }
  return &*slot.record;
}

Record* record(Mips& m, u64 handle, usize* why = nullptr) { return record_in(m.slots, handle, why); }

// The record of a mip handle, or the premise its use breaks (record's, or
// kOtherKind for a loaded handle).
Record* mip_record(Mips& m, u64 handle, usize* why) {
  Record* const r = record(m, handle, why);
  if (r != nullptr && r->loaded) {
    *why = kOtherKind;
    return nullptr;
  }
  return r;
}

// Opens a change of `r` to the levels from `first` on, bringing `fresh`: with
// the store's texture of its name if it has one (no read), else a texture of
// its own.
void open_change(Store& store, Record& r, u32 first, std::pair<u32, u32> fresh) {
  std::shared_ptr<const Shape> shape = texevents::handle_shape(r.key, first);
  std::optional<Name> name;
  if (r.range.content && !r.range.cpu_read) name = Name{r.range.content->path, r.range.content->index, first};
  std::shared_ptr<Hosted> hosted;
  bool found = false;
  if (shape && name) hosted = store.find(*name, r.key, r.range.texinfo);
  if (hosted)
    found = true;
  else if (shape)
    hosted = Hosted::for_handle(*shape);
  if (!shape) {
    premise(kPlace, [&] {
      return fmt("the layout library knows no console layout of texinfo %#zx's description (class %#llx): its levels "
                 "are not uploaded",
                 r.range.texinfo, static_cast<unsigned long long>(r.range.cls));
    });
  }
  Change c;
  c.id = r.next_change++;
  c.first = first;
  c.fresh = fresh;
  c.shape = std::move(shape);
  c.hosted = std::move(hosted);
  c.name = name;
  c.found = found;
  r.target = first;
  r.changes.push_back(std::move(c));
}

// The store's textures `r` uses (its found changes', the one it shows) are
// let go: those no other user holds are kept.
void let_go(Store& store, const Record& r) {
  for (const Change& c : r.changes)
    if (c.found && c.name && c.hosted) store.release(*c.name, c.hosted);
  if (r.shown_name && r.shown) store.release(*r.shown_name, r.shown->hosted);
}

// `record` under a handle of its own: kHandle (no record's) when every index
// is in use.
u64 insert(Mips& m, Record&& rec) {
  u32 index = 0;
  if (!m.free.empty()) {
    index = m.free.front();
    m.free.pop_front();
  } else if (m.slots.size() < (usize{1} << kIndexBits)) {
    m.slots.emplace_back();
    index = static_cast<u32>(m.slots.size() - 1);
  } else {
    premise(kUnknown, [] { return std::string("every handle index is in use: a handle of no record is handed out"); });
    let_go(m.store, rec);
    return kHandle;
  }
  Slot& slot = m.slots[index];
  slot.record.emplace(std::move(rec));
  return handle_of(index, slot.generation);
}

// `handle`'s record goes and its index is free: a handle used from now on
// names no record. Its registry entry leaves with it.
void free_handle(Mips& m, u64 handle) {
  const auto p = parts(handle);
  if (!p || p->first >= m.slots.size()) return;
  Slot& slot = m.slots[p->first];
  slot.record.reset();
  slot.generation = static_cast<u16>(slot.generation + 1);
  if (slot.generation == 0) slot.generation = 1;
  m.free.push_back(p->first);
  texevents::handle_released(handle);
}

// The subresource of `hosted` (of `shape`) that holds title level `level` of
// slice `slice`, if it holds it.
std::optional<u32> subresource(const Shape& shape, const Hosted& hosted, u32 level, u32 slice) {
  if (level < std::max(shape.held, shape.base)) return std::nullopt;
  const resource::ResourceDesc& d = hosted.desc();
  const u32 levels = std::max<u32>(d.mip_levels, 1);
  const u32 slices = d.dimension == formats::kTexture3d ? 1 : std::max<u32>(d.depth_or_array_size, 1);
  if (level - shape.base < levels && slice < slices) return slice * levels + level - shape.base;
  return std::nullopt;
}

struct Footprint {
  PlacedFootprint f;
  u32 rows = 0;
  u64 row_bytes = 0;
  u64 bytes = 0;
};

// The footprint of subresource `sub` of a texture of description `d` (from
// `base` bytes on), its rows, the bytes of a row with no padding, and its
// bytes.
std::optional<Footprint> footprint(const resource::ResourceDesc& d, u32 sub, u64 base = 0) {
  const auto device = texevents::texevents_hooks().host_device;
  ID3D12Device* const dev = device != nullptr ? device() : nullptr;
  if (dev == nullptr) return std::nullopt;
  static_assert(sizeof(resource::ResourceDesc) == sizeof(D3D12_RESOURCE_DESC));
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT placed{};
  UINT rows = 0;
  UINT64 row_bytes = 0, bytes = 0;
  dev->GetCopyableFootprints(reinterpret_cast<const D3D12_RESOURCE_DESC*>(&d), sub, 1, base, &placed, &rows, &row_bytes,
                             &bytes);
  if (bytes == ~u64{0} || bytes == 0) return std::nullopt;
  return Footprint{PlacedFootprint{placed.Offset, static_cast<u32>(placed.Footprint.Format), placed.Footprint.Width,
                                   placed.Footprint.Height, placed.Footprint.Depth, placed.Footprint.RowPitch},
                   rows, row_bytes, bytes};
}

// The console layout of the description `key` shifted to start at level
// `first`.
std::optional<tex::Layout> shifted_layout(const Words& key, u32 first) {
  return resource::placed_layout(shifted_key(key, first));
}

// What a buffer's detiling made.
struct Detiled {
  std::optional<Op> upload;
  // The upload memory's mapping, from the start of its buffer: null with no
  // upload.
  const u8* base = nullptr;
  // The pieces detiled, (level, slice).
  std::vector<std::pair<u32, u32>> done;
  // A level the change brings lies partly in the buffer, or none whole.
  bool misplaced = false;
  // Level 0's slices as plain images, for cpu_image.
  std::vector<std::pair<u32, std::vector<u8>>> cpu;
};

// Detiles the levels of `fresh` whose bytes lie whole in a buffer holding the
// range's image from `offset` (`bytes`) into upload memory, as uploads into
// `hosted`, of `shape`. `image`: the layout the range's bytes are in and the
// title level its level 0 is, where that is not the texture's own.
Detiled detile(const Shape& shape, const std::shared_ptr<Hosted>& hosted, std::pair<u32, u32> fresh, u64 offset,
               std::span<const u8> bytes, bool cpu, const std::pair<tex::Layout, u32>* image) {
  Detiled d;
  const tex::Layout& layout = image != nullptr ? image->first : shape.layout;
  const u32 shift = image != nullptr ? image->second : 0;
  const u64 len = bytes.size();
  Pieces cut = pieces_in(layout, shift, fresh, offset, len);
  d.misplaced = cut.misplaced;
  if (cut.pieces.empty()) return d;
  const bool whole = cut.whole;
  const std::vector<std::pair<u32, u32>>& pieces = cut.pieces;
  // Each piece's footprint in the upload memory, from its start.
  struct Piece {
    u32 level, slice, sub;
    PlacedFootprint f;
    u32 rows;
    u64 row_bytes;
  };
  std::vector<Piece> all;
  all.reserve(pieces.size());
  u64 total = 0;
  for (const auto& [level, slice] : pieces) {
    const std::optional<u32> sub = subresource(shape, *hosted, level, slice);
    if (!sub) {
      d.misplaced = true;
      continue;
    }
    std::optional<Footprint> fp = footprint(hosted->desc(), *sub);
    if (!fp) {
      d.misplaced = true;
      continue;
    }
    total = (total + kPlacement - 1) / kPlacement * kPlacement;
    fp->f.offset = total;
    total += fp->bytes;
    all.push_back(Piece{level, slice, *sub, fp->f, fp->rows, fp->row_bytes});
  }
  if (all.empty()) return d;
  std::optional<texevents::Cut> memory = texevents::upload_memory(total);
  if (!memory) return d;
  u8* const data = memory->data;
  const u64 at = memory->offset;
  std::vector<std::pair<u32, PlacedFootprint>> copies;
  copies.reserve(all.size());
  std::set<u32> slices;
  for (const Piece& p : all) slices.insert(p.slice);
  for (const u32 slice : slices) {
    // (The title's slice in the layout as it is; the one slice of a
    // relocated one.)
    std::optional<tex::Layout> moved;
    if (!whole) moved = relocated(layout, slice, offset, len, pieces, shift);
    const tex::Layout& r = whole ? layout : *moved;
    const u32 in_layout = whole ? slice : 0;
    std::vector<const Piece*> these;
    std::vector<texevents::detail::Part> detile_parts;
    for (const Piece& p : all) {
      if (p.slice != slice) continue;
      these.push_back(&p);
      detile_parts.push_back(texevents::detail::Part{p.level - shift, in_layout, p.f, p.rows});
    }
    if (!texevents::detail::detile_into(r, bytes, data, detile_parts)) continue;
    bool level0 = false;
    for (const Piece* p : these) {
      d.done.emplace_back(p->level, p->slice);
      PlacedFootprint f = p->f;
      f.offset += at;
      copies.emplace_back(p->sub, f);
      level0 = level0 || p->level == 0;
    }
    // The title's CPU reads level 0: a plain image of it, tight rows.
    if (cpu && level0 && !layout.mips.empty()) {
      const tex::Mip& m = layout.mips[0];
      const usize row_bytes = usize{m.width} * layout.desc.element_bytes;
      std::vector<u8> plain(row_bytes * m.height);
      const usize slice_bytes = plain.size();
      if (r.detile(bytes, 0, in_layout, plain, row_bytes, slice_bytes).has_value()) d.cpu.emplace_back(slice, std::move(plain));
    }
  }
  if (!copies.empty()) {
    Op op;
    op.kind = Op::Kind::Upload;
    op.into = hosted;
    op.buffer = memory->buffer;
    op.copies = std::move(copies);
    d.upload = std::move(op);
    d.base = data - at;
  }
  return d;
}

// The plain image of level 0 of `r` (of `shape`'s layout), once each of its
// slices was detiled.
std::optional<CpuImage> cpu_image_of(Record& r, const Shape& shape) {
  const tex::Layout& layout = shape.layout;
  if (r.cpu_slices.size() < layout.slices || layout.mips.empty()) return std::nullopt;
  const tex::Mip& m = layout.mips.front();
  std::vector<u8> bytes;
  for (auto& [slice, image] : r.cpu_slices) bytes.insert(bytes.end(), image.begin(), image.end());
  r.cpu_slices.clear();
  return CpuImage{std::make_shared<const std::vector<u8>>(std::move(bytes)),
                  layout.desc.width,
                  layout.desc.height,
                  layout.slices,
                  m.width * layout.desc.element_bytes,
                  m.height};
}

// `hosted` (of `shape`, from title level `first`) is `handle`'s texture from
// now on, after `ops`: the registry's entry and the ops under the queue's
// lock, so a drain takes both or neither.
void exchange(u64 handle, const Record& r, u32 first, std::shared_ptr<const Shape> shape, std::shared_ptr<Hosted> hosted,
              std::vector<Op> ops) {
  Op shows;
  shows.kind = Op::Kind::Shows;
  shows.handle = handle;
  shows.into = hosted;
  ops.push_back(std::move(shows));
  premake_ops(ops);
  const std::lock_guard lock(g_ops_mu);
  texevents::handle_shows(handle, r.key, first, std::move(shape), std::move(hosted));
  for (Op& op : ops) g_ops.push_back(std::move(op));
}

// The change `c` of `handle` is complete: the levels it keeps are copied on
// the card from the texture the handle shows into its own, which the handle
// shows from now on. Its texture enters the store if it holds every piece of
// its levels; the texture shown before is let go. A change found in the store
// shows its texture with no copy.
void complete(Store& store, u64 handle, Record& r, Change c) {
  if (!c.shape || !c.hosted) return;
  const std::shared_ptr<const Shape> shape = c.shape;
  const std::shared_ptr<Hosted> hosted = c.hosted;
  if (c.found) {
    if (!c.name) return;
    // The texture it shows already: the change's hold is let go.
    if (r.shown && r.shown->hosted == hosted) {
      store.release(*c.name, hosted);
      return;
    }
    exchange(handle, r, c.first, shape, hosted, {});
    if (r.shown_name && r.shown) store.release(*r.shown_name, r.shown->hosted);
    r.shown = Shown{c.first, shape, hosted};
    r.shown_name = c.name;
    r.shown_whole = true;
    r.pending_views = 0;
    return;
  }
  const tex::Layout& layout = shape->layout;
  const u32 slices = layout.desc.dimension == tex::Dimension::Tex3d ? 1 : layout.slices;
  usize missing = 0;
  for (u32 level = c.fresh.first; level < std::min(c.fresh.second, layout.desc.mips); ++level)
    for (u32 slice = 0; slice < slices; ++slice)
      if (!c.done.contains({level, slice})) ++missing;
  if (missing > 0) {
    premise(kPlace, [&] {
      return fmt("handle %#llx: %zu of the (level, slice) pieces of levels %u..%u it brings were in no read whole: not "
                 "uploaded",
                 static_cast<unsigned long long>(handle), missing, c.fresh.first, c.fresh.second);
    });
  }
  // The levels it holds already, with nothing brought: no change.
  if (c.fresh.first == c.fresh.second && r.shown && r.shown->first == c.first) return;
  // Whether it will hold every piece of its levels.
  bool whole = missing == 0;
  std::vector<Op> ops;
  std::vector<u32> kept;
  for (u32 level = c.first; level < layout.desc.mips; ++level)
    if (!(level >= c.fresh.first && level < c.fresh.second)) kept.push_back(level);
  if (!kept.empty()) {
    if (r.shown) {
      whole = whole && r.shown_whole;
      std::vector<std::pair<u32, u32>> subresources;
      usize lacking = 0;
      for (const u32 level : kept) {
        for (u32 slice = 0; slice < slices; ++slice) {
          const std::optional<u32> from = subresource(*r.shown->shape, *r.shown->hosted, level, slice);
          const std::optional<u32> to = subresource(*shape, *hosted, level, slice);
          if (from && to)
            subresources.emplace_back(*from, *to);
          else
            ++lacking;
        }
      }
      if (lacking > 0) {
        whole = false;
        premise(kPlace, [&] {
          return fmt("handle %#llx: %zu pieces of the levels it keeps are not in its texture",
                     static_cast<unsigned long long>(handle), lacking);
        });
      }
      if (!subresources.empty()) {
        Op copy;
        copy.kind = Op::Kind::Copy;
        copy.from = r.shown->hosted;
        copy.into = hosted;
        copy.subresources = std::move(subresources);
        ops.push_back(std::move(copy));
      }
    } else {
      whole = false;
      premise(kPlace, [&] {
        return fmt("handle %#llx keeps levels from %u it never held (its first change brought none): not uploaded",
                   static_cast<unsigned long long>(handle), kept.front());
      });
    }
  }
  exchange(handle, r, c.first, shape, hosted, std::move(ops));
  std::optional<Name> indexed;
  if (c.name && whole && store.enter(*c.name, r.key, hosted)) {
    indexed = c.name;
    if (r.pending_views > 0 && s3fifo_on()) {
      for (u8 i = 0; i < r.pending_views; ++i) store.note_view(*c.name);
    }
  }
  if (r.shown_name && r.shown) store.release(*r.shown_name, r.shown->hosted);
  r.shown = Shown{c.first, shape, hosted};
  r.shown_name = indexed;
  r.shown_whole = whole;
  r.pending_views = 0;
}

// Completes `r`'s changes that are complete, oldest first: each only once
// the one before it is.
void advance(Store& store, u64 handle, Record& r) {
  while (!r.changes.empty() && r.changes.front().issued && r.changes.front().open == 0) {
    Change c = std::move(r.changes.front());
    r.changes.pop_front();
    complete(store, handle, r, std::move(c));
  }
}

// A level's subresources, one per slice, and their footprints packed in a
// read-back buffer of `total` bytes; the rows of each depth slice of a
// subresource and the bytes of a row with no padding; the level's size.
struct Plan {
  std::vector<std::pair<u32, PlacedFootprint>> parts;
  u64 total = 0;
  u32 rows = 0;
  u32 row_bytes = 0;
  u32 width = 0;
  u32 height = 0;
  u32 depth = 0;

  [[nodiscard]] CpuImage image(std::vector<u8> bytes) const {
    return CpuImage{std::make_shared<const std::vector<u8>>(std::move(bytes)), width, height, depth, row_bytes, rows};
  }
};

// The Plan of title level `level` of `hosted` (of `shape`).
std::optional<Plan> plan(const Shape& shape, const Hosted& hosted, u32 level) {
  const resource::ResourceDesc& d = hosted.desc();
  const bool three_d = d.dimension == formats::kTexture3d;
  const u32 slices = three_d ? 1 : std::max<u32>(d.depth_or_array_size, 1);
  Plan p;
  u64 row_bytes = 0;
  for (u32 slice = 0; slice < slices; ++slice) {
    const std::optional<u32> sub = subresource(shape, hosted, level, slice);
    if (!sub) return std::nullopt;
    p.total = (p.total + kPlacement - 1) / kPlacement * kPlacement;
    const std::optional<Footprint> fp = footprint(d, *sub, p.total);
    if (!fp) return std::nullopt;
    p.total += fp->bytes;
    p.rows = fp->rows;
    row_bytes = fp->row_bytes;
    p.parts.emplace_back(*sub, fp->f);
  }
  if (level < shape.base) return std::nullopt;
  const u32 host_level = level - shape.base;
  if (row_bytes > 0xFFFF'FFFFull) return std::nullopt;
  const u64 width = std::max<u64>(host_level < 64 ? d.width >> host_level : 0, 1);
  if (width > 0xFFFF'FFFFull) return std::nullopt;
  p.row_bytes = static_cast<u32>(row_bytes);
  p.width = static_cast<u32>(width);
  p.height = std::max<u32>(host_level < 32 ? d.height >> host_level : 0, 1);
  p.depth = three_d ? std::max<u32>(host_level < 32 ? u32{d.depth_or_array_size} >> host_level : 0, 1) : slices;
  return p;
}

// The pieces `parts` (footprints from `base`) as one plain image: per piece,
// per depth slice, `rows` rows of `row_bytes`.
std::vector<u8> tight(const u8* base, std::span<const std::pair<u32, PlacedFootprint>> parts, u32 rows, u32 row_bytes) {
  std::vector<u8> out;
  usize all = 0;
  for (const auto& [sub, f] : parts) all += usize{f.depth} * rows * row_bytes;
  out.reserve(all);
  for (const auto& [sub, f] : parts) {
    for (usize row = 0; row < usize{f.depth} * rows; ++row) {
      const u8* const from = base + f.offset + row * f.row_pitch;
      out.insert(out.end(), from, from + row_bytes);
    }
  }
  return out;
}

// A texture of the title's in a resource's chunk (arena_texture). Beside the
// premise's count, each kind and description is said the first time it is
// seen.
void in_chunk(u64 address, bool is_view, const Words& desc) {
  const char* const kind = is_view ? "view" : "object";
  premise(kArena, [&] {
    return fmt("a texture %s at %#llx, in a resource's chunk, of description %s", kind,
               static_cast<unsigned long long>(address), hex_words(desc).c_str());
  });
  const std::lock_guard lock(g_arena_mu);
  if (g_arena_seen.size() < kArenaSaid && g_arena_seen.insert({is_view, desc}).second) {
    log_text(Level::Debug, kModule,
             fmt("mip handles: a texture %s in a resource's chunk of a description not seen there before (number %zu of "
                 "at most %zu said): at %#llx, description %s",
                 kind, g_arena_seen.size(), kArenaSaid, static_cast<unsigned long long>(address),
                 hex_words(desc).c_str()));
  }
}

unsigned long long ull(u64 v) noexcept { return v; }

}  // namespace

void set_mips_hooks(const MipsHooks& hooks) noexcept { g_hooks = hooks; }
const MipsHooks& mips_hooks() noexcept { return g_hooks; }

namespace detail {

u64 wrong(usize kind) noexcept { return kind < kPremises ? g_wrong[kind].load(std::memory_order_relaxed) : 0; }

std::pair<usize, bool> cover(std::map<usize, usize>& landed, usize from, usize to) {
  usize start = from, end = to, before = 0;
  bool twice = false;
  // The ranges that start at or before `to`, from the last, while they reach
  // `from`.
  auto it = landed.upper_bound(to);
  while (it != landed.begin()) {
    const auto prev = std::prev(it);
    if (prev->second < from) break;
    const usize s = prev->first, e = prev->second;
    twice = twice || (s < to && e > from);
    before += e - s;
    start = std::min(start, s);
    end = std::max(end, e);
    it = landed.erase(prev);
  }
  landed[start] = end;
  return {end - start - before, twice};
}

u64 kept_limit(std::optional<u64> target, std::optional<u64> cap) noexcept {
  if (cap) return *cap;
  if (target) return std::clamp(*target / 24, u64{128} << 20, u64{512} << 20);
  return 0;
}

std::optional<u64> parse_kept_cap(std::optional<std::string_view> value) noexcept {
  if (!value) return std::nullopt;
  std::string_view v = *value;
  const auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
  while (!v.empty() && space(v.front())) v.remove_prefix(1);
  while (!v.empty() && space(v.back())) v.remove_suffix(1);
  if (!v.empty() && v.front() == '+') v.remove_prefix(1);
  if (v.empty()) return std::nullopt;
  u64 mb = 0;
  for (const char c : v) {
    if (c < '0' || c > '9') return std::nullopt;
    const u64 digit = static_cast<u64>(c - '0');
    if (mb > (~u64{0} - digit) / 10) return std::nullopt;
    mb = mb * 10 + digit;
  }
  return std::min(mb, u64{1} << 20) << 20;
}

resource::Words shifted_key(const resource::Words& key, u32 first) noexcept {
  resource::Words k = key;
  const u64 width = ((u64{k[5]} << 32) | u64{k[4]}) >> (first & 0x3F);
  k[4] = static_cast<u32>(width);
  k[5] = static_cast<u32>(width >> 32);
  k[6] >>= first & 0x1F;
  const u16 levels = static_cast<u16>(static_cast<u16>(k[7] >> 16) - static_cast<u16>(first));
  k[7] = (k[7] & 0xFFFF) | (u32{levels} << 16);
  return k;
}

std::pair<u64, u64> place(const tex::Layout& layout, u32 level, u32 slice) noexcept {
  const tex::Mip& m = layout.mips[level];
  const u64 start = u64{slice} * layout.slice_size + m.offset;
  const u64 extent = m.tail ? layout.alignment : u64{m.pitch} * u64{m.rows} * u64{layout.desc.element_bytes};
  return {start, start + extent};
}

tex::Layout relocated(const tex::Layout& layout, u32 slice, u64 offset, u64 len,
                      std::span<const std::pair<u32, u32>> pieces, u32 shift) {
  tex::Layout r = layout;
  r.slices = 1;
  r.slice_size = len;
  r.size = len;
  for (usize level = 0; level < r.mips.size(); ++level) {
    const std::pair<u32, u32> piece{static_cast<u32>(level) + shift, slice};
    const bool named = std::find(pieces.begin(), pieces.end(), piece) != pieces.end();
    r.mips[level].offset = named ? place(layout, static_cast<u32>(level), slice).first - offset : 0;
  }
  return r;
}

Pieces pieces_in(const tex::Layout& layout, u32 shift, std::pair<u32, u32> fresh, u64 offset, u64 len) {
  Pieces out;
  const bool three_d = layout.desc.dimension == tex::Dimension::Tex3d;
  const u64 end = offset + len;
  out.whole = offset == 0 && len >= layout.size;
  if (!out.whole && (layout.thick || three_d || layout.desc.samples != 1)) {
    out.misplaced = true;
    return out;
  }
  const u32 slices = three_d ? 1 : layout.slices;
  const u32 from = std::max(fresh.first, shift);
  const u32 to = std::min(fresh.second, layout.desc.mips + shift);
  for (u32 level = from; level < to; ++level) {
    for (u32 slice = 0; slice < slices; ++slice) {
      if (out.whole) {
        out.pieces.emplace_back(level, slice);
        continue;
      }
      const auto [a, b] = place(layout, level - shift, slice);
      if (a >= offset && b <= end)
        out.pieces.emplace_back(level, slice);
      else if (a < end && b > offset)
        out.misplaced = true;
    }
  }
  if (out.pieces.empty()) out.misplaced = true;
  return out;
}

Sizes sizes() {
  const std::lock_guard lock(g_mu);
  Mips& m = mips_locked();
  Sizes s;
  for (const Slot& slot : m.slots) s.handles += slot.record ? 1 : 0;
  s.buffers = m.buffers.size();
  s.stored = m.store.by_name.size();
  s.kept = m.store.kept.size() + m.store.s3fifo.size();
  return s;
}

void reset() {
  {
    const std::lock_guard lock(g_mu);
    Mips& m = mips_locked();
    m = Mips{};
    g_buffers.store(0, std::memory_order_relaxed);
    g_compact_guard = CompactGuard{};
  }
  {
    const std::lock_guard lock(g_ops_mu);
    g_ops.clear();
  }
  {
    const std::lock_guard lock(g_arena_mu);
    g_arena_seen.clear();
  }
  for (auto& w : g_wrong) w.store(0, std::memory_order_relaxed);
  for (auto& c : g_compacted) c.store(0, std::memory_order_relaxed);
  g_compact_looks.store(0, std::memory_order_relaxed);
  g_said.store(0, std::memory_order_relaxed);
  g_given_up.store(0, std::memory_order_relaxed);
  g_s3fifo_on.store(0, std::memory_order_relaxed);
  t_notes.clear();
  t_arena_notes.clear();
}

}  // namespace detail

std::vector<Op> take() {
  const std::lock_guard lock(g_ops_mu);
  return std::exchange(g_ops, {});
}

u64 hand_out(const Range& range) {
  const Words key = resource::placed_desc_key(range.desc);
  if (!range.content && !range.cpu_read) {
    premise(kKeptUnnamed, [&] { return fmt("texinfo %#zx handed out with no name: its textures are not kept", range.texinfo); });
  }
  Record rec;
  rec.range = range;
  rec.key = key;
  rec.target = range.first;
  const auto full = texevents::handle_shape(key, 0);
  const u32 levels = full ? full->layout.desc.mips : 0;
  const std::lock_guard lock(g_mu);
  Mips& m = mips_locked();
  open_change(m.store, rec, range.first, {range.first, std::max(levels, range.first)});
  return insert(m, std::move(rec));
}

void set_levels(u64 handle, u32 first) {
  const std::lock_guard lock(g_mu);
  Mips& m = mips_locked();
  usize why = 0;
  Record* const r = mip_record(m, handle, &why);
  if (r == nullptr) {
    premise(why, [&] { return fmt("set_levels(%#llx, %u)", ull(handle), first); });
    return;
  }
  const u32 before = r->target;
  open_change(m.store, *r, first, {first, std::max(before, first)});
}

bool wants_reads(u64 handle) {
  const std::lock_guard lock(g_mu);
  usize why = 0;
  const Record* const r = mip_record(mips_locked(), handle, &why);
  if (r == nullptr) return true;
  return !(!r->changes.empty() && !r->changes.back().issued && r->changes.back().found);
}

u8* read_into(u64 handle, u64 offset, u64 len) {
  if (len == 0) return reinterpret_cast<u8*>(usize{1});
  const std::lock_guard lock(g_mu);
  Mips& m = mips_locked();
  std::optional<u64> change;
  usize why = 0;
  Record* const r = mip_record(m, handle, &why);
  const auto call = [&] { return fmt("read_into(%#llx, %#llx, %#llx)", ull(handle), ull(offset), ull(len)); };
  if (r == nullptr) {
    premise(why, call);
  } else {
    const u64 end = offset + len < offset ? ~u64{0} : offset + len;
    if (end > r->range.size) {
      premise(kPlace, [&] {
        return fmt("a read %#llx+%#llx of handle %#llx runs past its range of %#llx bytes", ull(offset), ull(len),
                   ull(handle), ull(r->range.size));
      });
    }
    Change* const c = !r->changes.empty() && !r->changes.back().issued ? &r->changes.back() : nullptr;
    if (c == nullptr) {
      premise(kNoChange, [&] { return call() + " with no change open"; });
    } else if (c->found) {
      // A change answered from the store reads nothing.
      premise(kKeptRead, [&] { return call() + " of a change answered from the store"; });
    } else {
      c->open += 1;
      change = c->id;
    }
  }
  Buffer b;
  b.handle = handle;
  b.change = change;
  b.offset = offset;
  b.memory = std::make_shared<Memory>(static_cast<usize>(len));
  u8* const at = b.memory->at;
  m.buffers[reinterpret_cast<usize>(at)] = std::move(b);
  g_buffers.fetch_add(1, std::memory_order_relaxed);
  return at;
}

void issued(u64 handle) {
  const std::lock_guard lock(g_mu);
  Mips& m = mips_locked();
  usize why = 0;
  Record* const r = mip_record(m, handle, &why);
  if (r == nullptr) {
    premise(why, [&] { return fmt("issued(%#llx)", ull(handle)); });
    return;
  }
  Change* last = nullptr;
  for (auto c = r->changes.rbegin(); c != r->changes.rend(); ++c) {
    if (!c->issued) {
      last = &*c;
      break;
    }
  }
  if (last == nullptr) {
    premise(kNoChange, [&] { return fmt("issued(%#llx) with no change open", ull(handle)); });
    return;
  }
  last->issued = true;
  advance(m.store, handle, *r);
}

bool reads_pending(u64 handle) {
  const std::lock_guard lock(g_mu);
  usize why = 0;
  const Record* const r = mip_record(mips_locked(), handle, &why);
  if (r == nullptr) {
    premise(why, [&] { return fmt("reads_pending(%#llx)", ull(handle)); });
    return false;
  }
  return std::any_of(r->changes.begin(), r->changes.end(), [](const Change& c) { return c.open > 0; });
}

void release(u64 handle) {
  const std::lock_guard lock(g_mu);
  Mips& m = mips_locked();
  usize why = 0;
  Record* const r = mip_record(m, handle, &why);
  if (r == nullptr) {
    premise(why, [&] { return fmt("release(%#llx)", ull(handle)); });
    return;
  }
  if (std::any_of(r->changes.begin(), r->changes.end(), [](const Change& c) { return c.open > 0; })) {
    premise(kUnlanded, [&] {
      return fmt("handle %#llx released with reads still to land (dropped as they land)", ull(handle));
    });
  }
  let_go(m.store, *r);
  free_handle(m, handle);
}

void view(const std::array<u32, 14>* resource, const std::array<u32, 16>* desc, u64 slot) {
  if (resource == nullptr || desc == nullptr) {
    premise(kUnknown, [] { return std::string("a view of a handle with no description"); });
    return;
  }
  std::array<u32, 14> r;
  std::array<u32, 16> d;
  std::memcpy(r.data(), resource, sizeof r);
  std::memcpy(d.data(), desc, sizeof d);
  view_of(r, d, slot, false);
}

void view_of(const std::array<u32, 14>& resource, const std::array<u32, 16>& desc, u64 slot, bool /*via_device*/) {
  const u64 handle = u64{desc[10]} | u64{desc[11]} << 32;
  const u32 first = resource::first_mip(desc);
  {
    const std::lock_guard lock(g_mu);
    Mips& m = mips_locked();
    usize why = 0;
    Record* const r = record(m, handle, &why);
    if (r == nullptr) {
      premise(why, [&] { return fmt("a view of %#llx at slot %#llx", ull(handle), ull(slot)); });
    } else {
      if (resource::placed_desc_key(resource) != r->key) {
        premise(kOtherDesc, [&] {
          return fmt("a view of handle %#llx (texinfo %#zx, class %#llx) with description %s, not the handle's %s",
                     ull(handle), r->range.texinfo, ull(r->range.cls), hex_words(resource).c_str(),
                     hex_words(r->key).c_str());
        });
      }
      // Levels below those shown that a change still on its way brings: the
      // title swapped them in before their reads landed.
      if (r->shown && first < r->shown->first &&
          std::any_of(r->changes.begin(), r->changes.end(), [&](const Change& c) { return c.first <= first; })) {
        premise(kUnlanded, [&] {
          return fmt("a view of handle %#llx from level %u, whose reads have not all landed (shown from %u)", ull(handle),
                     first, r->shown->first);
        });
      }
      if (!r->loaded && s3fifo_on()) {
        if (r->shown_name) {
          m.store.note_view(*r->shown_name);
        } else if (r->pending_views < 4) {
          r->pending_views += 1;
        }
      }
    }
  }
  if (slot != 0) descriptor::write_mip_view(slot, descriptor::View{descriptor::Placed{false, resource, desc}});
}

Destination destination(usize at, usize len) {
  Destination out;
  if (is_handle(at)) {
    premise(kOutside, [&] { return fmt("a read names %#zx+%#zx: a handle, as its destination", at, len); });
    out.kind = Destination::Kind::Refused;
    return out;
  }
  if (g_buffers.load(std::memory_order_relaxed) == 0) return out;
  const usize end = at + len < at ? ~usize{0} : at + len;
  bool found = false;
  {
    const std::lock_guard lock(g_mu);
    Mips& m = mips_locked();
    // The buffer that starts at or before `at` and reaches past it; one that
    // starts inside (at, end).
    auto before = m.buffers.upper_bound(at);
    const Buffer* in = nullptr;
    usize in_at = 0;
    if (before != m.buffers.begin()) {
      const auto prev = std::prev(before);
      if (prev->first + prev->second.memory->len > at) {
        in = &prev->second;
        in_at = prev->first;
      }
    }
    // (`before` is the first buffer that starts after `at`.)
    const bool after = before != m.buffers.end() && before->first < end;
    if (in != nullptr && !after && end <= in_at + in->memory->len) {
      out.kind = Destination::Kind::Buffer;
      out.hold = Hold{in->memory, at - in_at, len};
      found = true;
    } else if (in == nullptr && !after) {
      found = true;
    }
  }
  if (!found) {
    premise(kOutside, [&] { return fmt("a read into %#zx+%#zx runs past a mip handle's buffer", at, len); });
    out.kind = Destination::Kind::Refused;
  }
  return out;
}

void landed(Destination into, bool ok) {
  if (into.kind != Destination::Kind::Buffer || !into.hold.memory) return;
  const Hold& hold = into.hold;
  if (hold.len == 0) return;
  // The buffer, once all its bytes have landed, with what its change needs
  // for the detiling.
  struct Work {
    Buffer buffer;
    u64 id = 0;
    std::shared_ptr<const Shape> shape;
    std::shared_ptr<Hosted> hosted;
    std::pair<u32, u32> fresh{};
    bool cpu = false;
    // The range's bytes are the image of the description shifted to this
    // level (0: its own); the layout, if the library knows it.
    u32 shifted_first = 0;
    std::optional<tex::Layout> shifted;
  };
  std::optional<Work> work;
  {
    const std::lock_guard lock(g_mu);
    Mips& m = mips_locked();
    // The hold keeps the memory, so no other buffer starts at its address:
    // the entry there, if any, is the hold's buffer. None: every byte of it
    // had landed before, all this request's among them.
    const usize start = reinterpret_cast<usize>(hold.memory->at);
    const usize from = hold.from, len = hold.len;
    const auto it = m.buffers.find(start);
    if (it == m.buffers.end()) {
      premise(kOutside, [&] {
        return fmt("a request of %#zx bytes at %#zx of a buffer at %#zx landed after all its bytes had", len, from, start);
      });
      return;
    }
    Buffer& b = it->second;
    const usize size = b.memory->len;
    if (from + len > size) {
      premise(kOutside, [&] {
        return fmt("a request of %#zx bytes at %#zx of handle %#llx's buffer of %#zx runs past it", len, from,
                   ull(b.handle), size);
      });
      return;
    }
    const auto [added, twice] = cover(b.landed, from, from + len);
    b.covered += added;
    b.failed = b.failed || !ok;
    if (twice) {
      premise(kOutside, [&] {
        return fmt("a request of %#zx bytes at %#zx of handle %#llx's buffer of %#zx brings bytes that had landed "
                   "(requests that overlap): counted once",
                   len, from, ull(b.handle), size);
      });
    }
    if (b.covered < size) return;
    Buffer done = std::move(b);
    m.buffers.erase(it);
    g_buffers.fetch_sub(1, std::memory_order_relaxed);
    const u64 handle = done.handle;
    if (done.failed) {
      premise(kUnlanded, [&] {
        return fmt("a read into handle %#llx's buffer failed: its levels are not uploaded", ull(handle));
      });
    }
    Record* const r = record_in(m.slots, handle, nullptr);
    if (r == nullptr || !done.change) return;
    Change* c = nullptr;
    for (Change& each : r->changes)
      if (each.id == *done.change) c = &each;
    if (c == nullptr) return;
    if (c->shape && c->hosted && !done.failed) {
      Work w;
      w.id = c->id;
      w.shape = c->shape;
      w.hosted = c->hosted;
      w.fresh = c->fresh;
      w.cpu = r->range.cpu_read;
      if (r->range.shifted && c->first > 0) {
        w.shifted_first = c->first;
        w.shifted = shifted_layout(r->key, c->first);
      }
      w.buffer = std::move(done);
      work = std::move(w);
    } else {
      // (Nothing to detile: the change goes on without it.)
      c->open -= 1;
      advance(m.store, handle, *r);
      return;
    }
  }
  Work& w = *work;
  const u64 handle = w.buffer.handle;
  std::optional<std::pair<tex::Layout, u32>> image;
  if (w.shifted_first > 0) {
    if (w.shifted) {
      image.emplace(std::move(*w.shifted), w.shifted_first);
    } else {
      premise(kPlace, [&] {
        return fmt("the layout library knows no console layout of handle %#llx's description shifted to level %u: its "
                   "read is detiled by the full one",
                   ull(handle), w.shifted_first);
      });
    }
  }
  // (Every byte of it has landed.)
  const std::span<const u8> bytes(w.buffer.memory->at, w.buffer.memory->len);
  Detiled d = detile(*w.shape, w.hosted, w.fresh, w.buffer.offset, bytes, w.cpu, image ? &*image : nullptr);
  if (d.misplaced) {
    const tex::Layout& l = w.shape->layout;
    premise(kPlace, [&] {
      return fmt("a read %#llx+%#zx of handle %#llx does not hold whole the levels %u..%u it brings where the layout "
                 "puts them (size %#llx, slice size %#llx, %u slices, dimension %u, thick %d, %u samples): what it does "
                 "not hold whole is not uploaded",
                 ull(w.buffer.offset), w.buffer.memory->len, ull(handle), w.fresh.first, w.fresh.second, ull(l.size),
                 ull(l.slice_size), l.slices, static_cast<u32>(l.desc.dimension), l.thick ? 1 : 0, l.desc.samples);
    });
  }
  // The buffer goes here, its bytes in upload memory: the map's reference to
  // its memory with it, which the memory outlives while a request still
  // holds it.
  w.buffer = Buffer{};
  const std::lock_guard lock(g_mu);
  Mips& m = mips_locked();
  Record* const r = record_in(m.slots, handle, nullptr);
  if (r == nullptr) return;
  // Queued under the handles' lock, before a completion it allows.
  if (d.upload) {
    premake(d.upload->into);
    premake(d.upload->from);
    const std::lock_guard ops(g_ops_mu);
    g_ops.push_back(std::move(*d.upload));
  }
  for (auto& [slice, plain] : d.cpu) r->cpu_slices[slice] = std::move(plain);
  if (r->range.cpu_read && !r->cpu_image) r->cpu_image = cpu_image_of(*r, *w.shape);
  for (Change& c : r->changes) {
    if (c.id != w.id) continue;
    c.done.insert(d.done.begin(), d.done.end());
    c.open -= 1;
    advance(m.store, handle, *r);
    break;
  }
}

std::optional<CpuImage> cpu_image(u64 handle) {
  const std::lock_guard lock(g_mu);
  usize why = 0;
  const Record* const r = mip_record(mips_locked(), handle, &why);
  if (r == nullptr) {
    premise(why, [&] { return fmt("cpu_image(%#llx)", ull(handle)); });
    return std::nullopt;
  }
  return r->cpu_image;
}

u64 kept_bytes() {
  const std::lock_guard lock(g_mu);
  return mips_locked().store.kept_bytes;
}

void compact(Mips& m) {
  if (!texheap::compact_enabled()) return;
  if (g_compact_looks.fetch_add(1, std::memory_order_relaxed) % kCompactEvery != 0) return;
  const auto blk = texheap::blocks();
  const auto byt = texheap::bytes();
  if (!blk || !byt) return;
  const u64 pooled = (*blk)[1];
  const u64 all = (*blk)[2];
  const u64 taken_all = (*byt)[1];
  const u64 own_heaps = all > pooled ? all - pooled : 0;
  const u64 taken = taken_all > own_heaps ? taken_all - own_heaps : 0;
  const u64 block = texheap::block_bytes();
  if (!texheap::compaction_wanted(pooled, taken, block)) return;

  const u64 frame = frame::current();
  if (!g_compact_guard.may_run(frame, pooled, taken, block)) return;

  const auto sparse_res = texheap::sparse(kSparseMilli, kCompactHeaps);
  if (!sparse_res || sparse_res->first.empty() || sparse_res->second == 0) return;
  const std::vector<u64>& sparse_heaps = sparse_res->first;

  ID3D12Device* device = texheap::texheap_hooks().host_device != nullptr ? texheap::texheap_hooks().host_device() : nullptr;
  if (device == nullptr) {
    if (host::Host* const h = host::host()) device = h->device;
  }
  if (device == nullptr) return;

  const auto rank = [&](u64 heap_id) -> std::optional<usize> {
    if (heap_id == 0) return std::nullopt;
    for (usize i = 0; i < sparse_heaps.size(); ++i) {
      if (sparse_heaps[i] == heap_id) return i;
    }
    return std::nullopt;
  };

  // Kept textures in sparse heaps leave first: nothing shows them.
  const u64 dropped = m.store.drop_where(frame, [&](const Stored& s) {
    return s.hosted != nullptr && rank(s.hosted->heap()).has_value();
  });
  g_compacted[2].fetch_add(dropped, std::memory_order_relaxed);

  struct Group {
    usize rank = 0;
    std::shared_ptr<Hosted> hosted;
    std::optional<Name> name;
    std::vector<u64> handles;
  };
  std::unordered_map<const Hosted*, Group> groups;
  std::unordered_set<const Hosted*> blocked;

  for (usize index = 0; index < m.slots.size(); ++index) {
    const Slot& slot = m.slots[index];
    if (!slot.record || !slot.record->shown || !slot.record->shown->hosted) continue;
    const Record& r = *slot.record;
    const std::shared_ptr<Hosted>& hosted = r.shown->hosted;
    const std::optional<usize> at = rank(hosted->heap());
    if (!at) continue;
    const Hosted* const key = hosted.get();
    const bool movable = r.changes.empty() && hosted->settled() &&
                         (!r.loaded || (r.loaded->objects == 0 && !r.loaded->unsent.has_value() && r.loaded->sent));
    if (!movable) {
      blocked.insert(key);
      continue;
    }
    const u64 handle = handle_of(static_cast<u32>(index), slot.generation);
    auto [it, inserted] = groups.try_emplace(key, Group{*at, hosted, r.shown_name, {}});
    (void)inserted;
    it->second.handles.push_back(handle);
  }

  std::vector<Group> order;
  order.reserve(groups.size());
  for (auto& [key, g] : groups) {
    if (blocked.contains(key)) continue;
    bool exclusive = false;
    if (g.name) {
      const auto st = m.store.by_name.find(*g.name);
      exclusive = st != m.store.by_name.end() && st->second.hosted == g.hosted &&
                  usize{st->second.users} == g.handles.size();
    } else {
      exclusive = g.handles.size() == 1;
    }
    if (exclusive) order.push_back(std::move(g));
  }
  std::ranges::sort(order, [](const Group& a, const Group& b) { return a.rank < b.rank; });

  usize moved = 0;
  u64 bytes = 0;
  u32 refused = 0;
  for (Group& g : order) {
    if (moved >= kCompactMostTextures || bytes >= kCompactMostBytes || refused >= kCompactMostRefused) break;
    ID3D12Resource* const old_tex = g.hosted->made();
    if (old_tex == nullptr) continue;
    const std::optional<u32> sub_count = single_plane_subresources(g.hosted->desc());
    if (!sub_count || *sub_count == 0) continue;
    const auto relocated_tex = texheap::relocate(device, old_tex);
    if (!relocated_tex) {
      ++refused;
      g_compacted[3].fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    std::shared_ptr<Hosted> next_hosted = g.hosted->moved(relocated_tex->first, relocated_tex->second);
    std::vector<std::pair<u32, u32>> subs;
    subs.reserve(*sub_count);
    for (u32 i = 0; i < *sub_count; ++i) subs.emplace_back(i, i);
    Op copy_op;
    copy_op.kind = Op::Kind::Copy;
    copy_op.from = g.hosted;
    copy_op.into = next_hosted;
    copy_op.subresources = std::move(subs);
    std::vector<Op> ops;
    ops.push_back(std::move(copy_op));

    for (const u64 handle : g.handles) {
      Record* const r = record_in(m.slots, handle, nullptr);
      if (r == nullptr || !r->shown) continue;
      const u32 first = r->shown->first;
      std::shared_ptr<const Shape> shape = r->shown->shape;
      exchange(handle, *r, first, shape, next_hosted, std::exchange(ops, {}));
      r->shown = Shown{first, std::move(shape), next_hosted};
    }
    if (g.name) {
      const auto st = m.store.by_name.find(*g.name);
      if (st != m.store.by_name.end() && st->second.hosted == g.hosted) {
        st->second.hosted = next_hosted;
      }
    }
    ++moved;
    bytes += relocated_tex->second;
  }
  g_compacted[0].fetch_add(static_cast<u64>(moved), std::memory_order_relaxed);
  g_compacted[1].fetch_add(bytes, std::memory_order_relaxed);
  (void)g_compact_guard.observe_pass(frame, pooled, taken, static_cast<u64>(moved), bytes, refused);
}

void submission() {
  const std::lock_guard lock(g_mu);
  Mips& m = mips_locked();
  m.store.trim();
  compact(m);
}

std::array<u64, 4> compacted() noexcept {
  return {g_compacted[0].load(std::memory_order_relaxed), g_compacted[1].load(std::memory_order_relaxed),
          g_compacted[2].load(std::memory_order_relaxed), g_compacted[3].load(std::memory_order_relaxed)};
}

u64 hand_out_loaded(const Loaded& l) {
  const Words key = resource::placed_desc_key(l.desc);
  const std::shared_ptr<const Shape> shape = texevents::handle_shape(key, 0);
  const std::shared_ptr<Hosted> hosted = shape ? Hosted::for_loaded(*shape) : nullptr;
  const std::span<const u8> bytes =
      l.memory == 0 || l.size == 0 ? std::span<const u8>{}
                                   : std::span<const u8>(reinterpret_cast<const u8*>(l.memory), static_cast<usize>(l.size));
  const usize prefix_len = std::min(l.row_prefix_len, bytes.size());
  Record rec;
  rec.range.kind = Kind::Whole;
  rec.range.texinfo = l.texture;
  rec.range.desc = l.desc;
  rec.range.size = l.size;
  rec.key = key;
  rec.loaded = std::make_unique<Loading>();
  if (prefix_len != 0)
    rec.loaded->row_prefix = std::make_shared<const std::vector<u8>>(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(prefix_len));
  std::vector<Op> ops;
  if (shape && hosted && !bytes.empty()) {
    const tex::Layout& layout = shape->layout;
    const u32 levels = layout.desc.mips;
    Detiled d = detile(*shape, hosted, {0, levels}, 0, bytes, false, nullptr);
    const u32 slices = layout.desc.dimension == tex::Dimension::Tex3d ? 1 : layout.slices;
    const usize all = usize{levels} * slices;
    const usize missing = all - std::min(d.done.size(), all);
    if (d.misplaced || missing > 0) {
      premise(kPlace, [&] {
        return fmt("loaded texture %#zx: %zu of its (level, slice) pieces are not in its %#llx bytes where the layout "
                   "puts them (size %#llx): not uploaded",
                   l.texture, missing, ull(l.size), ull(layout.size));
      });
    }
    if (d.upload) {
      rec.loaded->unsent = Unsent{d.upload->buffer, d.base, d.upload->copies};
      ops.push_back(std::move(*d.upload));
    }
    Op shows;
    shows.kind = Op::Kind::Shows;
    shows.into = hosted;
    ops.push_back(std::move(shows));
    rec.shown = Shown{0, shape, hosted};
  } else {
    premise(kPlace, [&] {
      return fmt("the layout library knows no console layout of loaded texture %#zx's description, or it has no bytes: "
                 "it is not uploaded",
                 l.texture);
    });
  }
  u64 handle = 0;
  {
    const std::lock_guard lock(g_mu);
    Mips& m = mips_locked();
    handle = insert(m, std::move(rec));
    if (handle == kHandle) return handle;
    // The entry and the ops under the queue's lock, as at a change's
    // completion: a drain takes both or neither.
    if (!ops.empty()) {
      ops.back().handle = handle;
      premake_ops(ops);
      const std::lock_guard queue(g_ops_mu);
      texevents::handle_shows(handle, key, 0, shape, hosted);
      for (Op& op : ops) g_ops.push_back(std::move(op));
    }
  }
  t_notes.push_back(Note{handle, l.memory, static_cast<usize>(l.size)});
  return handle;
}

bool is_loaded(u64 handle) {
  const std::lock_guard lock(g_mu);
  const Record* const r = record(mips_locked(), handle);
  return r != nullptr && r->loaded != nullptr;
}

void field_names(u64 handle, bool names) {
  const std::lock_guard lock(g_mu);
  Mips& m = mips_locked();
  Record* const r = record(m, handle);
  if (r == nullptr || !r->loaded) return;
  Loading& l = *r->loaded;
  l.told = true;
  l.field = names;
  if (l.field || l.objects > 0) return;
  free_handle(m, handle);
}

resource::AtHandle object_asked(u64 handle, const resource::Words& words, u32 layout) {
  resource::AtHandle answer;
  std::shared_ptr<Hosted> hosted;
  {
    const std::lock_guard lock(g_mu);
    usize why = 0;
    Record* const r = record(mips_locked(), handle, &why);
    if (r == nullptr) {
      premise(why, [&] { return fmt("a resource object asked for at %#llx", ull(handle)); });
      return answer;
    }
    if (!r->loaded) return answer;
    const usize texinfo = r->range.texinfo;
    // The description's layout word (11) names how the memory at the address
    // is tiled. The title leaves it 0 where the place named one: the object
    // is of the same texels, which the handle's texture holds detiled, so a
    // 0 there is the handle's own.
    Words asked = resource::placed_desc_key(words);
    if (asked[11] == 0) asked[11] = r->key[11];
    answer.kind = resource::AtHandle::Refused;
    if (asked != r->key) {
      premise(kOtherDesc, [&] {
        return fmt("a resource object asked for at loaded handle %#llx (texture %#zx) with description %s, not the "
                   "handle's %s: refused",
                   ull(handle), texinfo, hex_words(words).c_str(), hex_words(r->key).c_str());
      });
      return answer;
    }
    // The layouts that write: render target, unordered access, depth write,
    // copy and resolve destination, and the queue-specific unordered access
    // and copy destination ones.
    static constexpr u32 kWrites[9] = {2, 3, 4, 8, 10, 20, 23, 26, 29};
    if (std::find(std::begin(kWrites), std::end(kWrites), layout) != std::end(kWrites)) {
      premise(kLayout, [&] {
        return fmt("a resource object asked for at loaded handle %#llx (texture %#zx) in layout %u, which writes",
                   ull(handle), texinfo, layout);
      });
    }
    if (!r->shown) {
      premise(kPlace, [&] {
        return fmt("a resource object asked for at loaded handle %#llx, which has no texture: refused", ull(handle));
      });
      return answer;
    }
    hosted = r->shown->hosted;
    r->loaded->objects += 1;
  }
  // Made outside the handles' lock (the object names the handle already, so
  // it lives meanwhile).
  ID3D12Resource* const texture = hosted->texture(texevents::Maker::Slot);
  if (texture == nullptr) {
    premise(kPlace, [&] {
      return fmt("a resource object asked for at loaded handle %#llx, whose texture the host did not make: refused",
                 ull(handle));
    });
    object_gone(handle);
    return answer;
  }
  {
    // The reference acquired above pins the record. Invalidate before
    // publishing the object, even if it starts in a read-only layout.
    const std::lock_guard lock(g_mu);
    Record* const r = record(mips_locked(), handle);
    if (r != nullptr && r->loaded) r->loaded->row_prefix.reset();
  }
  texture->AddRef();
  answer.kind = resource::AtHandle::Loaded;
  answer.texture = texture;
  answer.rest = hosted->rest();
  return answer;
}

void object_gone(u64 handle) {
  const std::lock_guard lock(g_mu);
  Mips& m = mips_locked();
  Record* const r = record(m, handle);
  if (r == nullptr || !r->loaded) return;
  Loading& l = *r->loaded;
  l.objects = l.objects > 0 ? l.objects - 1 : 0;
  if (!l.told || l.field || l.objects > 0) return;
  free_handle(m, handle);
}

void object_mapped(u64 handle) {
  premise(kMapped, [&] {
    return fmt("the resource object at loaded handle %#llx was mapped: given the handle", ull(handle));
  });
}

void arena_texture(u64 address, bool is_view, const resource::Words& desc) {
  if (g_hooks.finals_in_streamed != nullptr && g_hooks.finals_in_streamed(static_cast<usize>(address))) {
    in_chunk(address, is_view, desc);
    return;
  }
  if (t_arena_notes.size() == kArenaNoted) t_arena_notes.pop_front();
  t_arena_notes.push_back(ArenaNote{address, is_view, desc});
}

void placed_arena_textures(std::span<const std::pair<usize, usize>> chunks) {
  const std::deque<ArenaNote> notes = std::exchange(t_arena_notes, {});
  for (const ArenaNote& n : notes) {
    const usize at = static_cast<usize>(n.address);
    if (std::any_of(chunks.begin(), chunks.end(), [at](const auto& c) { return at >= c.first && at - c.first < c.second; }))
      in_chunk(n.address, n.view, n.desc);
  }
}

void sent(u64 handle) {
  const std::lock_guard lock(g_mu);
  Record* const r = record(mips_locked(), handle);
  if (r != nullptr && r->loaded) {
    r->loaded->unsent.reset();
    r->loaded->sent = true;
  }
}

std::optional<CpuImage> level_image(u64 handle, u32 level) {
  std::shared_ptr<Hosted> hosted;
  Plan p;
  {
    const std::lock_guard lock(g_mu);
    usize why = 0;
    const Record* const r = record(mips_locked(), handle, &why);
    if (r == nullptr) {
      premise(why, [&] { return fmt("level_image(%#llx, %u)", ull(handle), level); });
      return std::nullopt;
    }
    if (!r->loaded) {
      premise(kOtherKind, [&] { return fmt("level_image(%#llx, %u) of a mip handle", ull(handle), level); });
      return std::nullopt;
    }
    const Loading& l = *r->loaded;
    if (l.objects > 0) {
      premise(kReadObject, [&] {
        return fmt("level %u of loaded texture %#zx (handle %#llx) asked for: it has a resource object", level,
                   r->range.texinfo, ull(handle));
      });
      return std::nullopt;
    }
    if (!r->shown) {
      premise(kNotRead, [&] { return fmt("level %u of loaded handle %#llx asked for: it has no texture", level, ull(handle)); });
      return std::nullopt;
    }
    std::optional<Plan> made = plan(*r->shown->shape, *r->shown->hosted, level);
    if (!made) {
      premise(kNotRead, [&] { return fmt("level %u of loaded handle %#llx asked for: it does not hold it", level, ull(handle)); });
      return std::nullopt;
    }
    p = std::move(*made);
    if (l.unsent) {
      // Each piece where the detiling put it.
      std::vector<std::pair<u32, PlacedFootprint>> at;
      at.reserve(p.parts.size());
      for (const auto& [sub, unused] : p.parts) {
        const auto found = std::find_if(l.unsent->copies.begin(), l.unsent->copies.end(),
                                        [sub](const auto& c) { return c.first == sub; });
        if (found == l.unsent->copies.end()) {
          const u32 lacking = sub;
          premise(kNotRead, [&] {
            return fmt("level %u of loaded handle %#llx asked for: subresource %u was not detiled", level, ull(handle),
                       lacking);
          });
          return std::nullopt;
        }
        at.emplace_back(sub, found->second);
      }
      // (The upload memory's mapping holds each footprint: the buffer is
      // kept under the lock held here.)
      return p.image(tight(l.unsent->base, at, p.rows, p.row_bytes));
    }
    if (!l.sent) {
      premise(kNotRead, [&] { return fmt("level %u of loaded handle %#llx asked for: it had no upload memory", level, ull(handle)); });
      return std::nullopt;
    }
    hosted = r->shown->hosted;
  }
  std::vector<u8> got;
  ID3D12Resource* const texture = hosted->made();
  if (texture == nullptr || g_hooks.host_read_now == nullptr || !g_hooks.host_read_now(texture, p.parts, p.total, &got)) {
    premise(kNotRead, [&] {
      return fmt("level %u of loaded handle %#llx could not be read back from the card", level, ull(handle));
    });
    return std::nullopt;
  }
  return p.image(tight(got.data(), p.parts, p.rows, p.row_bytes));
}

std::shared_ptr<const std::vector<u8>> placed_row_prefix(u64 handle, usize len) {
  const std::lock_guard lock(g_mu);
  const Record* const r = record(mips_locked(), handle);
  if (r == nullptr || !r->loaded || !r->loaded->row_prefix) return nullptr;
  const auto& bytes = r->loaded->row_prefix;
  return bytes->size() >= std::min<u64>(len, r->range.size) ? bytes : nullptr;
}

std::optional<std::vector<u8>> memory_start(u64 handle, usize len) {
  std::optional<tex::Layout> known;
  {
    const std::lock_guard lock(g_mu);
    const Record* const r = record(mips_locked(), handle);
    if (r != nullptr && r->loaded && r->shown) known = r->shown->shape->layout;
  }
  if (!known) {
    premise(kNotRead, [&] { return fmt("the memory of loaded handle %#llx asked for: it has no texture", ull(handle)); });
    return std::nullopt;
  }
  const tex::Layout& layout = *known;
  len = std::min<u64>(len, layout.size);
  const bool three_d = layout.desc.dimension == tex::Dimension::Tex3d;
  const u32 slices = three_d ? 1 : layout.slices;
  std::vector<u8> tiled(static_cast<usize>(layout.size));
  const u32 levels = std::min<u32>(layout.desc.mips, static_cast<u32>(layout.mips.size()));
  for (u32 level = 0; level < levels; ++level) {
    std::optional<CpuImage> image;
    for (u32 slice = 0; slice < slices; ++slice) {
      if (place(layout, level, slice).first >= len) continue;
      if (!image) {
        image = level_image(handle, level);
        if (!image) return std::nullopt;
      }
      const usize slice_bytes = usize{image->row_bytes} * image->rows;
      const usize from = three_d ? 0 : usize{slice} * slice_bytes;
      bool put = false;
      if (from <= image->bytes->size()) {
        const std::span<const u8> rows(image->bytes->data() + from, image->bytes->size() - from);
        put = layout.tile(tiled, level, slice, rows, image->row_bytes, slice_bytes).has_value();
      }
      if (!put) {
        premise(kNotRead, [&] {
          return fmt("the memory of loaded handle %#llx asked for: level %u of slice %u is not put back by its layout",
                     ull(handle), level, slice);
        });
        return std::nullopt;
      }
    }
  }
  tiled.resize(len);
  return tiled;
}

std::vector<std::pair<usize, usize>> placed_pages(std::span<const std::pair<usize, usize>> chunks) {
  constexpr usize kSmall = 4096;
  const std::vector<Note> notes = std::exchange(t_notes, {});
  if (notes.empty()) return {};
  std::vector<bool> live;
  {
    const std::lock_guard lock(g_mu);
    Mips& m = mips_locked();
    for (const Note& n : notes) {
      const Record* const r = record(m, n.handle);
      live.push_back(r != nullptr && r->loaded != nullptr);
    }
  }
  std::vector<std::pair<usize, usize>> ranges;
  for (usize i = 0; i < notes.size(); ++i) {
    const usize at = notes[i].memory, len = notes[i].len;
    if (g_hooks.pager_in_arena == nullptr || !g_hooks.pager_in_arena(at, std::max<usize>(len, 1))) continue;
    if (!live[i] || !std::any_of(chunks.begin(), chunks.end(), [&](const auto& c) {
          return at >= c.first && at + len <= c.first + c.second;
        }))
      continue;
    ranges.emplace_back(at, at + len);
  }
  std::sort(ranges.begin(), ranges.end());
  std::vector<std::pair<usize, usize>> merged;
  for (const auto& [a, b] : ranges) {
    if (!merged.empty() && a <= merged.back().second)
      merged.back().second = std::max(merged.back().second, b);
    else
      merged.emplace_back(a, b);
  }
  std::vector<std::pair<usize, usize>> pages;
  for (const auto& [a, b] : merged) {
    const usize from = (a + kSmall - 1) / kSmall * kSmall, to = b / kSmall * kSmall;
    if (from < to) pages.emplace_back(from, to);
  }
  return pages;
}

void given_up(u64 discarded, u64 reset_bytes, u64 refused) {
  g_given_up.fetch_add(discarded + reset_bytes, std::memory_order_relaxed);
  if (refused > 0) {
    premise(kNotGiven, [&] {
      return fmt("%#llx bytes of loaded textures' pages the system would not take back", ull(refused));
    });
  }
}

u64 given_up_bytes() noexcept { return g_given_up.load(std::memory_order_relaxed); }

void line(f64 /*frames*/) {
  u64 counts[kPremises];
  u64 sum = 0;
  for (usize i = 0; i < kPremises; ++i) {
    counts[i] = g_wrong[i].load(std::memory_order_relaxed);
    sum += counts[i];
  }
  if (sum == g_said.exchange(sum, std::memory_order_relaxed)) return;
  std::string all;
  for (usize i = 0; i < kPremises; ++i) {
    if (counts[i] == 0) continue;
    if (!all.empty()) all += "; ";
    all += fmt("%s %llu", kPremiseNames[i], ull(counts[i]));
  }
  log_text(Level::Warn, kModule, "mip handles: premises found wrong since the start (each said once): " + all);
}

void install() {
  resource::ResourceHooks r = resource::resource_hooks();
  r.mips_object_asked = [](u64 handle, const resource::Words& desc, u32 layout) { return object_asked(handle, desc, layout); };
  r.mips_arena_texture = [](u64 address, bool is_view, const resource::Words& desc) { arena_texture(address, is_view, desc); };
  r.mips_object_gone = [](u64 handle) { object_gone(handle); };
  r.mips_object_mapped = [](u64 handle) { object_mapped(handle); };
  resource::set_resource_hooks(r);

  descriptor::DescriptorHooks d = descriptor::descriptor_hooks();
  d.mips_view_of = [](const std::array<u32, 14>& resource, const std::array<u32, 16>& desc, u64 slot, bool via_device) {
    view_of(resource, desc, slot, via_device);
  };
  descriptor::set_descriptor_hooks(d);
}

}  // namespace larp::gpu::mips
