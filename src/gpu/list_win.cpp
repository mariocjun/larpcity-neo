#include "larp/gpu/list.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_list.h"

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <format>
#include <unordered_set>

#include "larp/core/log.h"
#include "larp/core/prof.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/device.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/perf_flags.h"
#include "larp/gpu/pix.h"
#include "larp/gpu/record_priority.h"
#include "larp/gpu/signature.h"

namespace larp::gpu::list {
namespace {

using queue::ValueWait;
using queue::Written;

static_assert(sizeof(Barrier) == sizeof(D3D12_RESOURCE_BARRIER));
static_assert(sizeof(CopyLocation) == sizeof(D3D12_TEXTURE_COPY_LOCATION));
static_assert(sizeof(resource::PlacedFootprint) == sizeof(D3D12_PLACED_SUBRESOURCE_FOOTPRINT));
static_assert(sizeof(Rect) == sizeof(D3D12_RECT) && sizeof(Viewport) == sizeof(D3D12_VIEWPORT));
static_assert(sizeof(std::array<u32, 6>) == sizeof(D3D12_BOX));

// The table in use. A replaced one is kept: a call under way may read it.
std::atomic<const ListHooks*> g_hooks{nullptr};
const ListHooks& hooks() noexcept {
  static const ListHooks none{};
  const ListHooks* const h = g_hooks.load(std::memory_order_acquire);
  return h != nullptr ? *h : none;
}

bool host_there() {
  const auto f = hooks().host;
  return f != nullptr && f();
}

// A reference to a host object, released when this goes.
template <class T>
class Ref {
 public:
  Ref() = default;
  explicit Ref(T* p) noexcept : p_(p) {}
  Ref(Ref&& o) noexcept : p_(std::exchange(o.p_, nullptr)) {}
  Ref& operator=(Ref&& o) noexcept {
    if (this != &o) {
      reset();
      p_ = std::exchange(o.p_, nullptr);
    }
    return *this;
  }
  Ref(const Ref&) = delete;
  Ref& operator=(const Ref&) = delete;
  ~Ref() { reset(); }
  [[nodiscard]] T* get() const noexcept { return p_; }
  [[nodiscard]] T* release() noexcept { return std::exchange(p_, nullptr); }
  explicit operator bool() const noexcept { return p_ != nullptr; }

 private:
  void reset() noexcept {
    if (p_ != nullptr) p_->Release();
    p_ = nullptr;
  }
  T* p_ = nullptr;
};

// A host list or draw state of another part's, let go through the hook that
// was set when it was made.
template <class T>
class Owned {
 public:
  Owned() = default;
  Owned(T* p, void (*drop)(T*)) noexcept : p_(p), drop_(drop) {}
  Owned(Owned&& o) noexcept : p_(std::exchange(o.p_, nullptr)), drop_(o.drop_) {}
  Owned& operator=(Owned&& o) noexcept {
    if (this != &o) {
      reset();
      p_ = std::exchange(o.p_, nullptr);
      drop_ = o.drop_;
    }
    return *this;
  }
  Owned(const Owned&) = delete;
  Owned& operator=(const Owned&) = delete;
  ~Owned() { reset(); }
  [[nodiscard]] T* get() const noexcept { return p_; }
  explicit operator bool() const noexcept { return p_ != nullptr; }
  void reset() noexcept {
    if (p_ != nullptr && drop_ != nullptr) drop_(p_);
    p_ = nullptr;
  }

 private:
  T* p_ = nullptr;
  void (*drop_)(T*) = nullptr;
};
using Host = Owned<HostList>;
using State = Owned<RecordState>;

// The host list's methods (host.rs's HostList), through the hooks.
namespace hl {
ID3D12GraphicsCommandList* commands(const HostList* l) {
  const auto f = hooks().host_list_commands;
  return f != nullptr ? f(l) : nullptr;
}
void open(const HostList* l) {
  if (const auto f = hooks().host_list_open) f(l);
}
void close(const HostList* l) {
  if (const auto f = hooks().host_list_close) f(l);
}
void reset(const HostList* l) {
  if (const auto f = hooks().host_list_reset) f(l);
}
void release(const HostList* l) {
  if (const auto f = hooks().host_list_release) f(l);
  if (const auto* h = host::host_if_initialized(); h && h->async && l && l->recording)
    async_lane::recycle(*h->async, l->recording);
}
bool untouched(const HostList* l) {
  const auto f = hooks().host_list_untouched;
  return f != nullptr && f(l);
}
u64 scratch_kept(const HostList* l) {
  const auto f = hooks().host_list_scratch_kept;
  return f != nullptr ? f(l) : 0;
}
void end_at_write(const HostList* l) {
  if (const auto f = hooks().host_list_end_at_write) f(l);
}
void noted_barrier(const HostList* l) {
  if (const auto f = hooks().host_list_noted_barrier) f(l);
}
void pix_set_marker(const HostList* l, std::string_view name) {
  if (const auto f = hooks().host_list_pix_set_marker) f(l, name);
}
void pix_begin_event(const HostList* l, std::string_view name) {
  if (const auto f = hooks().host_list_pix_begin_event) f(l, name);
}
void pix_end_event(const HostList* l) {
  if (const auto f = hooks().host_list_pix_end_event) f(l);
}
bool ends_at_write(const HostList* l) {
  const auto f = hooks().host_list_ends_at_write;
  return f != nullptr && f(l);
}
void keep(const HostList* l, ID3D12Resource* object) {
  if (const auto f = hooks().host_list_keep) f(l, object);
}
void defer_write(const HostList* l, u8* dst, Written what, usize bytes) {
  if (const auto f = hooks().host_list_defer_write) f(l, dst, what, bytes);
}
}  // namespace hl

void barriers_wait(const HostList* list, Wait wait) {
  if (const auto f = hooks().barriers_wait) f(list, wait);
}
void regions_refused(Refused kind, usize at, usize len) {
  if (const auto f = hooks().regions_refused) f(kind, at, len);
}
bool regions_owned(usize at, usize len) {
  const auto f = hooks().regions_owned;
  return f != nullptr && f(at, len);
}
bool regions_touches_taken(usize at, usize len) {
  const auto f = hooks().regions_touches_taken;
  return f != nullptr && f(at, len);
}
bool heapfeed_holds(u64 at, u64 len) {
  const auto f = hooks().heapfeed_holds;
  return f != nullptr && f(at, len);
}
bool pieces_holds(u64 at, u64 len) {
  const auto f = hooks().pieces_holds;
  return f != nullptr && f(at, len);
}
void bufobj_destination(usize at, usize len) {
  if (const auto f = hooks().bufobj_destination) f(at, len);
}
Shadow shadow_find(u64 address, u64 len) {
  const auto f = hooks().shadow_find;
  return f != nullptr ? f(address, len) : Shadow();
}
u64 shadow_left(const Shadow& s, u64 address) {
  const auto f = hooks().shadow_left;
  return f != nullptr ? f(s.get(), address) : 0;
}
u64 shadow_offset(const Shadow& s, u64 address) {
  const auto f = hooks().shadow_offset;
  return f != nullptr ? f(s.get(), address) : 0;
}
ID3D12Resource* shadow_buffer(const Shadow& s) {
  const auto f = hooks().shadow_buffer;
  return f != nullptr ? f(s.get()) : nullptr;
}
void shadow_refresh(const Shadow& s, const HostList* list, u64 address, u64 len, Who who) {
  if (const auto f = hooks().shadow_refresh) f(s, list, address, len, who);
}
void shadow_gpu_writes(const Shadow& s, const HostList* list, u64 address, u64 len) {
  if (const auto f = hooks().shadow_gpu_writes) f(s, list, address, len);
}
ID3D12Resource* host_uav_buffer(u64 bytes) {
  const auto f = hooks().host_uav_buffer;
  return f != nullptr ? f(bytes) : nullptr;
}
void texture_host_written(This resource) {
  if (const auto f = hooks().texture_host_written)
    f(resource);
  else
    (void)resource::note_host_written(resource);
}
// Whether `[at, at + len)` is committed memory that can be read
// (texture::committed).
bool texture_committed(const u8* at, usize len) {
  if (const auto f = hooks().texture_committed) return f(at, len);
  if (len == 0) return true;
  constexpr uptr kPage = 4096;
  const uptr start = reinterpret_cast<uptr>(at);
  const uptr last = (start + (len - 1)) & ~(kPage - 1);
  for (uptr page = start & ~(kPage - 1);; page += kPage) {
    u8 byte = 0;
    SIZE_T done = 0;
    const uptr from = page < start ? start : page;
    if (ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(from), &byte, 1, &done) == 0) return false;
    if (page == last) break;
  }
  return true;
}

// The draw state's methods (draw.rs's State), through the hooks: nothing
// without the hook or a state.
template <class F, class... A>
void draw(F f, RecordState* s, A... a) {
  if (f != nullptr && s != nullptr) f(s, a...);
}

struct FreeBlock {
  void operator()(u8* p) const noexcept { std::free(p); }
};
using Upload = std::unique_ptr<u8, FreeBlock>;

struct Allocator {
  object::Object header;
  u32 kind;
};

// One part of a title list cut at its waits: the waits the queue stands at,
// then the host list that runs once they are met.
struct Part {
  std::vector<ValueWait> waits;
  Host host;
};

// The layout the title's inlined code reads.
struct List {
  object::Object header;
  u32 kind;
  // The put pointer, then the plain, draw, API and unbiased API limits: all
  // zero, so every inline check fails.
  u64 put[5]{};
  u32 reserved[64]{};
  // State the inline code keeps for building packets; unused by us.
  u32 graphics_root_headers[128]{};
  u32 compute_root_headers[128]{};
  u32 pipeline_shadow[8]{};
  // Newer titles' lists are larger: the title's state flush copies a
  // pipeline's 32 bytes to +0x544..+0x564 and tests +0x548, so its layout
  // runs past 0x560. Its size is unknown; this keeps our fields clear of
  // whatever the title writes there.
  u32 newer[256]{};
  // Ours, after the console layout: memory handed out by allocate_upload,
  // kept until the list is reset; the host list the calls record into, and
  // the draw state the title set.
  std::mutex uploads_mu;
  std::vector<Upload> uploads;
  Host host;
  std::mutex state_mu;
  State state;
  // The parts of the recording before `host`, in order, each closed: the
  // list is cut at its waits for memory values (cut).
  std::vector<Part> earlier;
  // The waits recorded before the first work of `host`: the queue stands at
  // them before it runs `host`.
  std::vector<ValueWait> gate;
  // A submission took the host side since the title last reset the list;
  // then whether what it took did work besides the title's pipeline syncs.
  std::atomic<bool> taken{false};
  std::atomic<bool> worked{false};
  // The title's waits for earlier work (pipeline sync 0x420) recorded since
  // its last reset (sync_wait).
  std::atomic<u32> syncs{0};
  // The names of the PIX BeginEvents open on this title list and how many
  // more were over the limit (pix::kMaxListEventDepth), kept where markers
  // are forwarded: the host list after a cut (cut, end_at_write) is given
  // the open events again, and an EndEvent first takes one that was over.
  std::mutex open_events_mu;
  std::vector<std::string> open_events;
  u32 open_overflow = 0;

  List(const object::Fn* table, u32 kind_) noexcept : header(table), kind(kind_) {}
  // In the order the Rust drops its fields.
  ~List() {
    if (const auto f = hooks().dlssfg_discard_recording) f(&header);
    uploads.clear();
    host.reset();
    state.reset();
    earlier.clear();
    gate.clear();
  }
};
static_assert(offsetof(List, kind) == 0x10 && offsetof(List, put) == 0x18);
static_assert(offsetof(List, pipeline_shadow) + 32 == 0x560);
static_assert(offsetof(List, uploads_mu) >= 0x560 + 1024);

List& list_of(This self) { return *reinterpret_cast<List*>(const_cast<object::Object*>(self)); }

// The host side of a submitted list, taken from it: a queue that waits for a
// fence runs it later, and the title may reset the list meanwhile. With it
// go the upload memory and the dynamic descriptor slots its commands name,
// kept until it has run.
struct Detached {
  Host host;
  std::vector<Upload> uploads;
  // The recording's draw state; none with an earlier part of a list cut at
  // waits (the state goes with the list's last part).
  State state;

  Detached(Host h, std::vector<Upload> u, State s) noexcept
      : host(std::move(h)), uploads(std::move(u)), state(std::move(s)) {}
  Detached(Detached&&) noexcept = default;
  Detached& operator=(Detached&&) noexcept = default;
  // In the order the Rust drops its fields.
  ~Detached() {
    host.reset();
    uploads.clear();
    state.reset();
  }
};

void drop_detached(void* lists) { delete static_cast<std::vector<Detached>*>(lists); }
queue::Taken taken_of(std::vector<Detached> lists, std::vector<usize> order) {
  return queue::Taken(new std::vector<Detached>(std::move(lists)), std::move(order), &drop_detached);
}

// Host lists that have run, given back (HostList::release: closed, holding
// no allocator), each with the bytes of upload memory it keeps: the host
// side of a list a queue held, or of a part of a list cut at a wait, is
// taken from the title's list at its submission, and the title's list needs
// another. Each was made new and thrown away after its run: a hundred a
// frame in gameplay, each two command allocators and two lists.
//
// And the draw states of lists that have run, cleared (State::clear), for
// the title's lists whose state goes with their submission (detach): a state
// taken new there grew its vectors and maps again in every recording. At
// most kIdleMostLists of them.
//
// And the memory value waits have named, as the 8-byte words they read: a
// bottom-of-pipe value write into one of them ends its host list
// (end_at_write). The title waits for values in slots it keeps for the
// purpose and writes them every frame (its cross-queue fences), so a slot is
// named by the first frame's waits; a write into a slot no wait has named
// yet counts when its flight has run, later than its place, never earlier.
struct Pools {
  std::mutex idle_mu;
  std::vector<std::pair<Host, u64>> idle;
  u64 idle_bytes = 0;
  std::mutex spare_mu;
  std::vector<State> spare;
  std::mutex waited_mu;
  std::unordered_set<u64> waited;
};
// Never destroyed: what it keeps is the other parts', gone by the time
// statics end.
Pools& pools() {
  static Pools* const p = new Pools;
  return *p;
}

std::atomic<u64> g_indirect{0};

// A cleared draw state (the spare ones), or a new one.
State spare_state() {
  {
    Pools& p = pools();
    std::lock_guard lock(p.spare_mu);
    if (!p.spare.empty()) {
      State s = std::move(p.spare.back());
      p.spare.pop_back();
      return s;
    }
  }
  const ListHooks& h = hooks();
  return State(h.draw_state_new != nullptr ? h.draw_state_new() : nullptr, h.draw_state_drop);
}

// A host list that has run and was given back, if one is kept.
Host idle_list() {
  Pools& p = pools();
  std::lock_guard lock(p.idle_mu);
  if (p.idle.empty()) return Host();
  auto [list, bytes] = std::move(p.idle.back());
  p.idle.pop_back();
  p.idle_bytes -= bytes;
  return std::move(list);
}

// Host::new_list of the host, if there is one; null also where it fails.
Host new_list(std::string* error) {
  if (!host_there()) return Host();
  const ListHooks& h = hooks();
  std::string none;
  HostList* const made = h.host_new_list != nullptr ? h.host_new_list(error != nullptr ? error : &none) : nullptr;
  if (made != nullptr && h.host_list_mark_title != nullptr) h.host_list_mark_title(made);
  return Host(made, h.host_list_drop);
}

// A host list open for recording on one of this thread's allocators (for the
// part after a cut): one that has run, or a new one.
void record_compute(const HostList* current, u32 kind) {
  const auto* h = host::host_if_initialized();
  if (!current || !h || !h->async) return;
  if (kind != 2) {
    if (current->recording) async_lane::recycle(*h->async, current->recording);
    return;
  }
  async_lane::begin(*h->async, current->recording, current->list, current->list7);
}

Host fresh_list(u32 kind) {
  if (Host list = idle_list()) {
    hl::open(list.get());
    record_compute(list.get(), kind);
    return list;
  }
  Host list = new_list(nullptr);
  record_compute(list.get(), kind);
  return list;
}

// A closed host list on no allocator, for a title list whose host side a
// submission takes: the title's next call on its list is a reset, which
// opens it on the thread that records (reset). One that has run, or a new
// one.
Host spare_list() {
  if (Host list = idle_list()) return list;
  if (!host_there()) return Host();
  const ListHooks& h = hooks();
  HostList* const made = h.host_new_closed_list != nullptr ? h.host_new_closed_list() : nullptr;
  if (made != nullptr && h.host_list_mark_title != nullptr) h.host_list_mark_title(made);
  return Host(made, h.host_list_drop);
}

void recycle_lists(std::vector<Detached> lists, std::span<const usize> ran) {
  Pools& p = pools();
  if (perf_flags::opt_list_reuse()) {
    // The two pools' locks are taken once each for the whole submission, not
    // once or twice a list.
    std::vector<State> states;
    std::vector<std::pair<Host, u64>> to_idle;
    states.reserve(lists.size());
    to_idle.reserve(lists.size());
    usize projected;
    {
      std::lock_guard idle_lock(p.idle_mu);
      projected = p.idle.size();
    }
    for (usize i = 0; i < lists.size(); ++i) {
      Detached d = std::move(lists[i]);
      if (d.state) {
        draw(hooks().draw_clear, d.state.get());
        states.push_back(std::move(d.state));
      }
      d.uploads.clear();
      if (std::find(ran.begin(), ran.end(), i) == ran.end()) continue;
      if (projected >= detail::kIdleMostLists) continue;
      hl::release(d.host.get());
      const u64 bytes = hl::scratch_kept(d.host.get());
      to_idle.emplace_back(std::move(d.host), bytes);
      ++projected;
    }
    if (!states.empty()) {
      std::lock_guard spare_lock(p.spare_mu);
      for (State& state : states) {
        if (p.spare.size() >= detail::kIdleMostLists) break;
        p.spare.push_back(std::move(state));
      }
    }
    if (!to_idle.empty()) {
      std::lock_guard idle_lock(p.idle_mu);
      for (auto& [host, bytes] : to_idle) {
        if (p.idle.size() < detail::kIdleMostLists && p.idle_bytes + bytes <= detail::kIdleMostBytes) {
          p.idle.emplace_back(std::move(host), bytes);
          p.idle_bytes += bytes;
        }
      }
    }
    return;
  }
  for (usize i = 0; i < lists.size(); ++i) {
    Detached d = std::move(lists[i]);
    // The descriptor slots and the upload memory its commands named (the
    // state cleared as dropping it did, and kept for another).
    if (d.state) {
      draw(hooks().draw_clear, d.state.get());
      State state = std::move(d.state);
      std::lock_guard spare_lock(p.spare_mu);
      if (p.spare.size() < detail::kIdleMostLists) p.spare.push_back(std::move(state));
    }
    d.uploads.clear();
    if (std::find(ran.begin(), ran.end(), i) == ran.end()) continue;
    {
      std::lock_guard idle_lock(p.idle_mu);
      if (p.idle.size() >= detail::kIdleMostLists) continue;
    }
    // As the title's reset does: what the list kept for its commands goes;
    // and its allocators' leases.
    hl::release(d.host.get());
    const u64 bytes = hl::scratch_kept(d.host.get());
    std::lock_guard idle_lock(p.idle_mu);
    if (p.idle.size() < detail::kIdleMostLists && p.idle_bytes + bytes <= detail::kIdleMostBytes) {
      p.idle.emplace_back(std::move(d.host), bytes);
      p.idle_bytes += bytes;
    }
  }
}

// Notes the memory `wait` reads.
void waited_at(const ValueWait& wait) {
  const auto [address, bytes] = wait.place();
  if (address == 0) return;
  Pools& p = pools();
  std::lock_guard lock(p.waited_mu);
  const u64 start = u64{address} & ~u64{7};
  const u64 end = u64{address} + bytes;
  if (start >= end) return;
  const u64 words = (end - start + 7) / 8;
  for (u64 i = 0; i < words; ++i) p.waited.insert(start + i * 8);
}

// Whether a value wait has named any of the `bytes` at `address`.
bool waited(u64 address, usize bytes) {
  Pools& p = pools();
  std::lock_guard lock(p.waited_mu);
  if (p.waited.empty()) return false;
  const u64 start = address & ~u64{7};
  const u64 end = address + bytes;
  if (start >= end) return false;
  const u64 words = (end - start + 7) / 8;
  for (u64 i = 0; i < words; ++i)
    if (p.waited.contains(start + i * 8)) return true;
  return false;
}

// defer_write into host list `list`.
void defer_write_on(const HostList* list, u64 address, Written what, usize bytes) {
  const ListHooks& h = hooks();
  // At a piece's address (pieces.rs): not memory; refused (counted).
  if (pieces_holds(address, bytes)) {
    if (h.pieces_refused_list_write != nullptr) h.pieces_refused_list_write(address, bytes);
    return;
  }
  // Into a buffer object of bufobj's class: it leaves the class (the write
  // lands in title memory).
  bufobj_destination(static_cast<usize>(address), bytes);
  // Into memory the GPU owns: its host copy does not see it (said once,
  // counted).
  if (h.regions_touches_owned != nullptr && h.regions_touches_owned(static_cast<usize>(address), bytes))
    regions_refused(Refused::Write, static_cast<usize>(address), bytes);
  hl::defer_write(list, reinterpret_cast<u8*>(static_cast<uptr>(address)), what, bytes);
}

void defer_write(This self, u64 address, Written what, usize bytes) {
  if (address == 0) return;
  if (const HostList* list = host_list(self)) {
    defer_write_on(list, address, what, bytes);
    return;
  }
  // Without a host GPU nothing runs later: write now.
  what.write(reinterpret_cast<u8*>(static_cast<uptr>(address)), bytes);
}

// What the title set so far, on the host list that continues the recording,
// with the title's queries that were open on the one before.
void continue_on(List& list, void* opened) {
  if (!list.host) return;
  {
    std::lock_guard lock(list.state_mu);
    draw(hooks().draw_replay, list.state.get(), static_cast<const HostList*>(list.host.get()));
  }
  if (const auto f = hooks().query_take_over) f(list.host.get(), opened);
}

// The PIX events open on the title list, begun again on the host list that
// continues it, where markers are forwarded.
void replay_open_pix(List& list, bool forward) {
  if (!forward || !list.host) return;
  std::lock_guard lock(list.open_events_mu);
  for (const std::string& name : list.open_events) hl::pix_begin_event(list.host.get(), name);
}

// A wait for a memory value recorded into list `self`: the list is cut there
// (queue.rs). On the console the queue runs the list up to the wait, stands
// there until the value is in memory, and runs on; the list's bottom-of-pipe
// writes before the wait are done by then, and other queues may be waiting
// for exactly those. So the recording is cut here: the host list so far is
// closed and kept as a part of its own (Part), the title's calls record into
// a new host list from here on, and the wait stands before that one. A
// submission then gives the queue the parts in order (detach_parts).
//
// A wait before any work (the first call after a reset, or a wait right
// after another) cuts nothing: it joins the waits before the current host
// list.
//
// The host list after a wait begins with no barrier: what another queue
// wrote before the value, ordered on the console by the signal and the wait
// alone, ran in an earlier ExecuteCommandLists call, whose completion orders
// it.
//
// A bottom-of-pipe value write that a queue may wait for ends its host list
// too (end_at_write), so that a waiter goes behind what was recorded before
// the write and nothing after it.
void cut(This self, ValueWait wait) {
  const bool forward_pix = pix::forward_enabled();
  waited_at(wait);
  if (self == nullptr) return;
  // The title passes one of our lists; a list is recorded by one thread at a
  // time and is not submitted while it records.
  List& list = list_of(self);
  const HostList* const current = list.host.get();
  if (current == nullptr) return;
  if (hl::untouched(current)) {
    list.gate.push_back(wait);
    return;
  }
  Host fresh = fresh_list(list.kind);
  if (!fresh) {
    // shortcut: without a new host list the wait stands before the part it
    // was recorded in.
    LARP_LOG_ONCE(Warn, "gpu",
                  "command lists: no host list for the part after a wait; the wait moves to the part's start "
                  "(said once)");
    list.gate.push_back(wait);
    return;
  }
  // The title's queries open here go on in the next part.
  void* const opened = hooks().query_hand_over != nullptr ? hooks().query_hand_over(current) : nullptr;
  hl::close(current);
  static std::atomic<u64> cuts{0};
  if (cuts.fetch_add(1, std::memory_order_relaxed) < 4)
    LARP_LOG(Debug, "gpu", "command lists: a list is cut at a wait for a memory value",
             log_arg("parts", list.earlier.size() + 2));
  Host done = std::exchange(list.host, std::move(fresh));
  std::vector<ValueWait> waits = std::exchange(list.gate, std::vector<ValueWait>{wait});
  list.earlier.push_back(Part{std::move(waits), std::move(done)});
  continue_on(list, opened);
  replay_open_pix(list, forward_pix);
}

// A bottom-of-pipe value write into memory a value wait has named, recorded
// into list `self`: on the console it is made when the work recorded before
// it in the queue has run, and a queue waiting for it goes on from there,
// while the work recorded after it runs on. So the host list so far takes
// the write as its last thing, is closed and kept as a part of its own
// (Part, with no wait before the part after it), and the title's calls
// record into a new host list from here on, which takes what the title set
// so far, as at a wait (cut). The submission sends the lists in groups, a
// fence signal behind each list that ends at such a write, and a queue
// waiting for the value goes behind that signal.
//
// With nothing recorded since a part that ended at a write, and no wait
// between, the write joins that part: nothing lies between the two places.
// Without a new host list the write stays in the host list it was recorded
// in and counts when that one has run (said once).
void end_at_write(This self, u64 address, Written what, usize bytes) {
  const bool forward_pix = pix::forward_enabled();
  List& list = list_of(self);
  const HostList* const current = list.host.get();
  if (current == nullptr) return;
  if (list.gate.empty() && hl::untouched(current) && !list.earlier.empty() &&
      hl::ends_at_write(list.earlier.back().host.get())) {
    defer_write_on(list.earlier.back().host.get(), address, what, bytes);
    return;
  }
  defer_write_on(current, address, what, bytes);
  Host fresh = fresh_list(list.kind);
  if (!fresh) {
    LARP_LOG_ONCE(Warn, "gpu",
                  "command lists: no host list for the part after a bottom-of-pipe write; it counts when its list "
                  "has run (said once)");
    return;
  }
  // The title's queries open here go on in the next part.
  void* const opened = hooks().query_hand_over != nullptr ? hooks().query_hand_over(current) : nullptr;
  hl::end_at_write(current);
  hl::close(current);
  static std::atomic<u64> ends{0};
  if (ends.fetch_add(1, std::memory_order_relaxed) < 4)
    LARP_LOG(Debug, "gpu", "command lists: a host list ends at a bottom-of-pipe write a queue may wait for",
             log_arg("parts", list.earlier.size() + 2),
             log_arg("address", reinterpret_cast<const void*>(static_cast<uptr>(address))));
  Host done = std::exchange(list.host, std::move(fresh));
  std::vector<ValueWait> waits = std::exchange(list.gate, {});
  list.earlier.push_back(Part{std::move(waits), std::move(done)});
  continue_on(list, opened);
  replay_open_pix(list, forward_pix);
}

// Whether title list `list` recorded a wait for a memory value: then a
// submission gives it to its queue part by part (detach_parts).
bool waits_in(const List& list) {
  if (!list.gate.empty()) return true;
  for (const Part& p : list.earlier)
    if (!p.waits.empty()) return true;
  return false;
}

// A submission takes `host`, the first host list of title list `list`: it is
// told what the title's list holds that the host lists do not show (Repeat).
// A list submitted again with no reset since (the title's setup lists,
// recorded once) has a host side given back by then, holding nothing (it is
// not run): what its first submission ran is not run again, but its pipeline
// syncs are.
void taking(List& list, const HostList* host) {
  const bool again = list.taken.exchange(true, std::memory_order_relaxed);
  if (!again) list.worked.store(!hl::untouched(host), std::memory_order_relaxed);
  if (const auto f = hooks().host_list_mark)
    f(host, Repeat{.syncs = list.syncs.load(std::memory_order_relaxed) > 0,
                   .again = again,
                   .worked = again && list.worked.load(std::memory_order_relaxed)});
}

// What a submission takes from a title list: its earlier parts, its gate
// (`with_gate`: a submission part by part), its upload memory and its draw
// state (a spare one left in its place).
struct Took {
  std::vector<Part> earlier;
  std::vector<ValueWait> gate;
  std::vector<Upload> uploads;
  State state;
};
Took take_from(List& list, bool with_gate) {
  Took t;
  t.earlier = std::exchange(list.earlier, {});
  if (with_gate) t.gate = std::exchange(list.gate, {});
  {
    std::lock_guard lock(list.uploads_mu);
    t.uploads = std::exchange(list.uploads, {});
  }
  State spare = spare_state();
  {
    std::lock_guard lock(list.state_mu);
    t.state = std::exchange(list.state, std::move(spare));
  }
  return t;
}

// ---- Allocators ----

Hresult allocator_query(This self, const Iid* iid, This* out) {
  return object::answer(object::kAllocator, iid, object::is(iid, kAllocatorIids) ? self : nullptr, out);
}
u32 allocator_release(This self) { return object::release_owned<Allocator>(self); }
// Nothing is recorded, so there is nothing to free.
Hresult allocator_reset(This) { return object::kOk; }

template <class F>
object::Fn fn(F f) {
  return reinterpret_cast<object::Fn>(f);
}

// IUnknown 3, object 4, device child 1, allocator 2.
std::array<object::Fn, 24> allocator_table() {
  auto f = object::d3d12_object(object::missing_table<object::kAllocator, 24>());
  f[0] = fn(&allocator_query);
  f[2] = fn(&allocator_release);
  f[7] = fn(&object::parent_device);  // 0x38
  f[8] = fn(&allocator_reset);        // 0x40
  f[9] = fn(&object::ignore);         // 0x48 allocation callback
  return f;
}
const auto kAllocatorFunctions = allocator_table();

// ---- Lists ----

extern const std::array<object::Fn, 160> kListFunctions;
extern const std::array<object::Fn, 160> kNewerListFunctions;

// Runs `f` with the host list and draw state of a title list, if there is a
// host GPU.
template <class F>
void with_state(This self, F&& f) {
  const HostList* const list = host_list(self);
  if (list == nullptr) return;
  List& l = list_of(self);
  std::lock_guard lock(l.state_mu);
  f(list, l.state.get());
}

// `pipeline` is the list's initial pipeline (null: none), bound until the
// title sets another, as after a reset.
Hresult new_title_list(u32 kind, This allocator, This pipeline, const Iid* iid, This* out) {
  if (allocator == nullptr) return object::kInvalidArg;
  LARP_LOG(Debug, "gpu", "command lists: made", log_arg("kind", kind));
  auto* const list = new List(device::newer() ? kNewerListFunctions.data() : kListFunctions.data(), kind);
  if (host_there()) {
    std::string error;
    list->host = new_list(&error);
    record_compute(list->host.get(), kind);
    if (!list->host) LARP_LOG(Warn, "gpu", "command lists: no host command list", log_arg("error", error));
  }
  {
    const ListHooks& h = hooks();
    list->state = State(h.draw_state_new != nullptr ? h.draw_state_new() : nullptr, h.draw_state_drop);
    draw(h.draw_set_pipeline, list->state.get(), pipeline);
  }
  return object::hand_out(object::kList, list, iid, kListIids, out);
}

Hresult list_query(This self, const Iid* iid, This* out) {
  return object::answer(object::kList, iid, object::is(iid, kListIids) ? self : nullptr, out);
}
u32 list_release(This self) { return object::release_owned<List>(self); }
u32 list_type(This self) { return list_of(self).kind; }

Hresult close(This self) {
  LARP_ZONE("list: close");
  if (const HostList* host = host_list(self)) {
    descriptor::host::clear_list_memo(reinterpret_cast<usize>(host));
    hl::close(host);
  }
  return object::kOk;
}

// A zero handle asks about this worker. The retained handle is used only
// by the meter and teardown to restore the same worker, even while idle.
struct RecordThreads {
  static constexpr int highest = THREAD_PRIORITY_HIGHEST;
  static std::optional<int> priority(usize id) noexcept {
    const int value = GetThreadPriority(id ? reinterpret_cast<HANDLE>(id) : GetCurrentThread());
    if (value == THREAD_PRIORITY_ERROR_RETURN) return std::nullopt;
    return value;
  }
  static usize keep_current() noexcept {
    HANDLE thread = nullptr;
    if (!DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &thread,
                         THREAD_QUERY_INFORMATION | THREAD_SET_INFORMATION | SYNCHRONIZE, FALSE, 0))
      return 0;
    return reinterpret_cast<usize>(thread);
  }
  static bool set(usize id, int value) noexcept {
    return SetThreadPriority(reinterpret_cast<HANDLE>(id), value) != 0;
  }
  static bool ended(usize id) noexcept { return WaitForSingleObject(reinterpret_cast<HANDLE>(id), 0) == WAIT_OBJECT_0; }
  static void close(usize id) noexcept { CloseHandle(reinterpret_cast<HANDLE>(id)); }
};

std::atomic<detail::RecordTiming*> g_record_timing{nullptr};
neo::Switch g_neo_record_priority{0};

void recording_priority() {
  if (auto* timing = g_record_timing.load(std::memory_order_acquire)) {
    thread_local u64 observed = 0;
    RecordThreads threads;
    timing->recording(threads, observed);
    return;
  }
  if (!neo::opt_in(g_neo_record_priority, "LARP_NEO_RECORD_PRIORITY",
                   "permanently raise command list recording threads")) {
    return;
  }
  thread_local bool t_checked = false;
  if (t_checked) return;
  t_checked = true;
  const HANDLE thread = GetCurrentThread();
  const int now = GetThreadPriority(thread);
  if (now != THREAD_PRIORITY_ERROR_RETURN && now < THREAD_PRIORITY_HIGHEST) {
    const bool raised = SetThreadPriority(thread, THREAD_PRIORITY_HIGHEST) != 0;
    LARP_LOG(Info, "gpu", "recording threads: a thread that records the title's lists",
             log_arg("thread", static_cast<u32>(GetCurrentThreadId())), log_arg("priority", now),
             log_arg("status", raised ? "raised to HIGHEST" : "left as it is"));
  }
}

Hresult reset(This self, This allocator, This pipeline) {
  if (allocator == nullptr) return object::kInvalidArg;
  recording_priority();
  LARP_ZONE("list: reset");
  if (const auto f = hooks().dlssfg_discard_recording) f(self);
  // Every submission of the list has run (submissions are waited for).
  List& list = list_of(self);
  {
    std::lock_guard lock(list.uploads_mu);
    list.uploads.clear();
  }
  // The parts of a recording that was cut and never submitted go with it (a
  // submission takes the parts it runs). The title neither records into the
  // list nor submits it during its reset.
  list.earlier.clear();
  list.gate.clear();
  list.taken.store(false, std::memory_order_relaxed);
  list.worked.store(false, std::memory_order_relaxed);
  list.syncs.store(0, std::memory_order_relaxed);
  {
    std::lock_guard lock(list.open_events_mu);
    list.open_events.clear();
    list.open_overflow = 0;
  }
  with_state(self, [&](const HostList* host, RecordState* state) {
    descriptor::host::clear_list_memo(reinterpret_cast<usize>(host));
    hl::reset(host);
    record_compute(host, list.kind);
    if (const auto f = hooks().cardzones_own_start) f(host);
    draw(hooks().draw_reset, state, pipeline);
  });
  return object::kOk;
}

// The barrier on host resources, or none if it names a resource the host GPU
// does not have (buffers so far), or is a transition of a texture: recorded
// here as the texture barrier it stands for (barriers::title_transition).
std::optional<Barrier> host_barrier(const HostList* list, const Barrier& b) {
  if (b.kind == 0) {
    // A split barrier's first half: its second half transitions.
    constexpr u32 kBeginOnly = 1;
    if ((b.flags & kBeginOnly) != 0) return std::nullopt;
    if (resource::host_side(b.first)) {
      const u32 subresource = static_cast<u32>(b.second);
      const u32 before = static_cast<u32>(b.second >> 32);
      if (const auto f = hooks().barriers_title_transition)
        f(list, reinterpret_cast<usize>(b.first), subresource, before, static_cast<u32>(b.last));
    }
    return std::nullopt;
  }
  // A title texture's host texture is named by enhanced barriers alone: a
  // legacy barrier that names one names no resource on the host, which is
  // every resource. A texture of the layer's own (an object at a loaded
  // handle) is named as it is, and a depth texture's unordered access is its
  // colour twin's (the host gives the depth texture none): the barrier is on
  // the texture shaders write. The list holds either until its reset.
  return legacy_barrier(
      b,
      [](This r, bool prefer_twin) -> std::optional<LegacyNamed> {
        resource::Made made = resource::host_side(r);
        if (!made) return std::nullopt;
        if (prefer_twin && made.twin != nullptr) {
          const This named = reinterpret_cast<This>(made.twin->colour->texture);
          return LegacyNamed{named, std::move(made.twin), nullptr};
        }
        if (!made.host->rest().has_value()) return LegacyNamed{};
        const This named = reinterpret_cast<This>(made.host->texture);
        return LegacyNamed{named, nullptr, std::move(made.host)};
      },
      [list](const std::shared_ptr<resource::Twin>& twin) {
        if (const auto f = hooks().host_list_holds_twin) f(list, twin);
      },
      [list](std::shared_ptr<resource::HostTexture> texture) {
        if (const auto f = hooks().host_list_hold) f(list, std::move(texture));
      });
}

// An unordered access barrier on every resource: earlier shader writes
// finish before later work reads or writes.
constexpr Barrier kUavBarrier = {2, 0, nullptr, 0, 0};

// Returns the console's barrier "actions" (none).
u32 barrier(This self, u32 count, const Barrier* barriers) {
  LARP_ZONE_FINE("list: barrier");
  const HostList* const list = host_list(self);
  if (list != nullptr && barriers != nullptr) {
    const std::span<const Barrier> given(barriers, count);
    std::vector<Barrier> host;
    for (const Barrier& b : given)
      if (const auto h = host_barrier(list, b)) host.push_back(*h);
    // Buffers have host copies, not resources the barrier can name: a
    // barrier on one waits for every shader write before it.
    const bool buffers = std::any_of(given.begin(), given.end(), [](const Barrier& b) {
      return b.kind != 1 && b.first != nullptr && resource::buffer_bytes(b.first).has_value();
    });
    if (buffers) host.push_back(kUavBarrier);
    if (!host.empty()) {
      hl::noted_barrier(list);
      // The same layout; borrowed resource pointers, never released through
      // this array.
      if (ID3D12GraphicsCommandList* const commands = hl::commands(list))
        commands->ResourceBarrier(static_cast<UINT>(host.size()),
                                  reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(host.data()));
    }
  }
  return 0;
}

constexpr u32 kCopyDest = 0x400;
constexpr u32 kCopySource = 0x800;

// `len` bytes at `offset` of a title buffer, if they are inside it.
u8* buffer_range(This buffer, u64 offset, u64 len) {
  const auto bytes = resource::buffer_bytes(buffer);
  if (!bytes) return nullptr;
  const auto [data, size] = *bytes;
  const u64 end = offset + len;
  if (end < offset) return nullptr;
  if (end > size) {
    LARP_LOG(Warn, "gpu", "copies: a range reaches outside its buffer", log_arg("offset", offset), log_arg("len", len),
             log_arg("size", size));
    return nullptr;
  }
  return data + offset;
}

D3D12_RESOURCE_BARRIER transition(ID3D12Resource* resource, D3D12_RESOURCE_STATES before,
                                  D3D12_RESOURCE_STATES after) {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
  b.Transition.pResource = resource;
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = before;
  b.Transition.StateAfter = after;
  return b;
}

// A GPU copy of the title's, `len` bytes from title address `src` to `dst`,
// of which a side is memory the GPU owns (regions::owned), or whose source
// lies in a buffer object of bufobj's class: recorded where the list stands,
// on the card, from the source's host copy into the destination's. A side
// the GPU does not own is handled as a shader's read or write of its copy:
// the source brought up to date from title memory before the lists, the
// destination declared written and put back into title memory after the
// submission. A buffer object's copy holds the object's bytes as they were
// at the recording. False otherwise: the copy is done in title memory at
// submission, as before.
bool copy_owned(const HostList* list, u64 dst, u64 src, u64 len) {
  const usize n = static_cast<usize>(len);
  const usize dst_at = static_cast<usize>(dst);
  const usize src_at = static_cast<usize>(src);
  // A buffer object of the class as the destination leaves it first: the
  // copy then finds its mirrored copy.
  bufobj_destination(dst_at, n);
  // The fed heap as either side: its card buffer holds what the card wrote
  // there, and a copy into it made in title memory would not reach it. A
  // piece as either side: its bytes are on the card only.
  const bool owned_side = regions_owned(dst_at, n) || regions_owned(src_at, n) || heapfeed_holds(dst, len) ||
                          heapfeed_holds(src, len) || pieces_holds(dst, len) || pieces_holds(src, len);
  const auto in_one = hooks().bufobj_in_one;
  if (len == 0 || !(owned_side || (in_one != nullptr && in_one(src_at, n)))) {
    // Partly over a taken buffer: made in title memory, whose bytes there
    // are not the GPU's (counted).
    if (len > 0 && (regions_touches_taken(dst_at, n) || regions_touches_taken(src_at, n)))
      regions_refused(Refused::CopyPart, dst_at, n);
    return false;
  }
  const Shadow from = shadow_find(src, len);
  const Shadow to = shadow_find(dst, len);
  const bool host = host_there();
  if (!from || !to || !host || shadow_left(from, src) < len || shadow_left(to, dst) < len) {
    // Only a buffer object's source: done in title memory, which holds its
    // bytes.
    if (!owned_side) return false;
    regions_refused(Refused::Copy, dst_at, n);
    return true;
  }
  shadow_refresh(from, list, src, len, Who::CopySource);
  shadow_refresh(to, list, dst, len, Who::CopyDest);
  shadow_gpu_writes(to, list, dst, len);
  const u64 at = shadow_offset(from, src);
  const u64 into = shadow_offset(to, dst);
  barriers_wait(list, Wait::CopyBefore);
  ID3D12GraphicsCommandList* const commands = hl::commands(list);
  // An open list; the ranges lie in the live buffers (checked above), which
  // the list keeps.
  if (from == to) {
    // One buffer: through one of the list's own.
    const Ref<ID3D12Resource> through(host_uav_buffer(len));
    if (!through) {
      regions_refused(Refused::Copy, dst_at, n);
      return true;
    }
    if (commands != nullptr) {
      commands->CopyBufferRegion(through.get(), 0, shadow_buffer(from), at, len);
      const D3D12_RESOURCE_BARRIER b =
          transition(through.get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
      commands->ResourceBarrier(1, &b);
    }
    barriers_wait(list, Wait::CopyBetween);
    if (commands != nullptr) commands->CopyBufferRegion(shadow_buffer(to), into, through.get(), 0, len);
    hl::keep(list, through.get());
  } else if (commands != nullptr) {
    commands->CopyBufferRegion(shadow_buffer(to), into, shadow_buffer(from), at, len);
  }
  barriers_wait(list, Wait::CopyAfter);
  return true;
}

// Buffer to buffer: both are host memory, copied at submission (on the card
// where a side is memory the GPU owns, copy_owned).
void copy_buffer_region(This self, This dst, u64 dst_offset, This src, u64 src_offset, u64 len) {
  LARP_ZONE_FINE("list: copy buffer region");
  const HostList* const list = host_list(self);
  if (list == nullptr) return;
  u8* const to = buffer_range(dst, dst_offset, len);
  if (to == nullptr) return;
  u8* const from = buffer_range(src, src_offset, len);
  if (from == nullptr) return;
  const ListHooks& h = hooks();
  if (h.rt_size_copied != nullptr &&
      h.rt_size_copied(list, reinterpret_cast<usize>(to), reinterpret_cast<usize>(from), len))
    return;
  if (copy_owned(list, reinterpret_cast<u64>(to), reinterpret_cast<u64>(from), len)) return;
  if (h.host_list_defer_copy != nullptr)
    h.host_list_defer_copy(list, to, from, static_cast<usize>(len), StepFrom::CopyRegion);
}

// Whether one of two resources is a target in a stand-in format and the
// other is not (formats::target_format): their texels differ in size, so the
// host cannot copy between them (logged once).
bool unlike(This dst, This src) {
  const bool differ = resource::stands_in(dst) != resource::stands_in(src);
  if (differ)
    LARP_LOG_ONCE(Warn, "gpu",
                  "copies: a copy between a stand-in target and title-format texels skipped (said once)",
                  log_arg("dst", static_cast<const void*>(dst)), log_arg("src", static_cast<const void*>(src)));
  return differ;
}

void copy_resource(This self, This dst, This src) {
  LARP_ZONE_FINE("list: copy resource");
  const HostList* const list = host_list(self);
  if (list == nullptr) return;
  ID3D12Resource* const to = resource::host_resource(dst);
  ID3D12Resource* const from = resource::host_resource(src);
  if (to != nullptr && from != nullptr) {
    if (unlike(dst, src)) return;
    uses(list, dst, kCopyDest);
    uses(list, src, kCopySource);
    texture_host_written(dst);
    // An open list and live textures.
    if (ID3D12GraphicsCommandList* const commands = hl::commands(list)) commands->CopyResource(to, from);
    return;
  }
  const auto a = resource::buffer_bytes(dst);
  if (!a) return;
  const auto b = resource::buffer_bytes(src);
  if (!b) return;
  const u64 len = std::min(a->second, b->second);
  if (copy_owned(list, reinterpret_cast<u64>(a->first), reinterpret_cast<u64>(b->first), len)) return;
  if (const auto f = hooks().host_list_defer_copy)
    f(list, a->first, b->first, static_cast<usize>(len), StepFrom::CopyResource);
}

void copy_resource_x(This self, This dst, This src, u32) { copy_resource(self, dst, src); }

constexpr u32 kFootprint = 1;

// The buffer and offset a buffer-to-texture copy reads `bytes` of title
// memory at `data` from, memory the GPU owns: its host copy, where the
// offset suits a placed footprint (512 bytes); else a buffer of the list's
// own the bytes are first copied into on the card. None (said once) if there
// is no host copy.
std::optional<std::pair<Ref<ID3D12Resource>, u64>> owned_footprint_source(const HostList* list, u64 data, u64 bytes) {
  const Shadow shadow = shadow_find(data, bytes);
  if (!shadow || shadow_left(shadow, data) < bytes) {
    regions_refused(Refused::Copy, static_cast<usize>(data), static_cast<usize>(bytes));
    return std::nullopt;
  }
  shadow_refresh(shadow, list, data, bytes, Who::CopySource);
  const u64 at = shadow_offset(shadow, data);
  barriers_wait(list, Wait::CopyBefore);
  ID3D12Resource* const copy = shadow_buffer(shadow);
  if (at % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT == 0) {
    if (copy != nullptr) copy->AddRef();
    return std::pair(Ref<ID3D12Resource>(copy), at);
  }
  Ref<ID3D12Resource> through(host_uav_buffer(bytes));
  if (!through) {
    regions_refused(Refused::Copy, static_cast<usize>(data), static_cast<usize>(bytes));
    return std::nullopt;
  }
  // An open list; the range lies in the live copy (checked above); `through`
  // is fresh, so in the common state until this copy.
  if (ID3D12GraphicsCommandList* const commands = hl::commands(list)) {
    commands->CopyBufferRegion(through.get(), 0, copy, at, bytes);
    const D3D12_RESOURCE_BARRIER b =
        transition(through.get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    commands->ResourceBarrier(1, &b);
  }
  hl::keep(list, through.get());
  return std::pair(std::move(through), u64{0});
}

const D3D12_TEXTURE_COPY_LOCATION* host_location(const CopyLocation& l) {
  return reinterpret_cast<const D3D12_TEXTURE_COPY_LOCATION*>(&l);
}
const D3D12_BOX* host_box(const std::array<u32, 6>* source_box) {
  return reinterpret_cast<const D3D12_BOX*>(source_box);
}
This as_this(ID3D12Resource* r) { return reinterpret_cast<This>(r); }

// Records a texture to buffer copy (a read back) of copy_texture_region into
// `list`, or says why not (null: recorded).
const char* read_back(const HostList* list, const CopyLocation& dst, u32 x, u32 y, u32 z, const CopyLocation& src,
                      const std::array<u32, 6>* source_box) {
  if (dst.kind != kFootprint || src.kind == kFootprint) return "not a texture subresource into a placed footprint";
  if (x != 0 || y != 0 || z != 0) return "a destination corner other than the footprint's";
  if (!host_there()) return "no host";
  const auto host_rows = dst.footprint.host_rows();
  if (!host_rows) return "an unknown format";
  const resource::PlacedFootprint footprint = host_rows->host;
  const auto [size, row, rows, pitch] = host_rows->sizes;
  // The title's buffer holds every row at its own pitch.
  const u64 bytes = pitch * (rows - 1) + row;
  u8* const data = buffer_range(dst.resource, dst.footprint.offset, bytes);
  if (data == nullptr) return "a destination outside its buffer";
  const u64 data_at = reinterpret_cast<u64>(data);
  // A buffer object of bufobj's class there leaves it: the texels go to
  // title memory.
  bufobj_destination(static_cast<usize>(data_at), static_cast<usize>(bytes));
  ID3D12Resource* const texture = resource::host_resource(src.resource);
  if (texture == nullptr) return "no host texture";
  ID3D12GraphicsCommandList* const commands = hl::commands(list);
  // Memory the GPU owns: straight into its host copy, on the card, where the
  // title's rows are pitched as the host's and the offset suits a placed
  // footprint; else not made (said once).
  if (regions_owned(static_cast<usize>(data_at), static_cast<usize>(bytes))) {
    resource::PlacedFootprint title = dst.footprint;
    title.offset = 0;
    Shadow copy = shadow_find(data_at, bytes);
    if (copy && shadow_left(copy, data_at) < bytes) copy.reset();
    if (!copy || !(title == footprint) ||
        shadow_offset(copy, data_at) % D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT != 0) {
      regions_refused(Refused::ReadBack, static_cast<usize>(data_at), static_cast<usize>(bytes));
      return "into memory the GPU owns, with rows or an offset the host cannot copy to";
    }
    shadow_refresh(copy, list, data_at, bytes, Who::CopyDest);
    shadow_gpu_writes(copy, list, data_at, bytes);
    title.offset = shadow_offset(copy, data_at);
    uses(list, src.resource, kCopySource);
    CopyLocation from = src;
    from.resource = as_this(texture);
    CopyLocation to = dst;
    to.resource = as_this(shadow_buffer(copy));
    to.footprint = title;
    barriers_wait(list, Wait::CopyBefore);
    // An open list; both locations in the host's layout, naming a live
    // texture and the live host copy, which the list keeps; the footprint
    // lies in the copy (checked above); the box is the title's.
    if (commands != nullptr)
      commands->CopyTextureRegion(host_location(to), 0, 0, 0, host_location(from), host_box(source_box));
    barriers_wait(list, Wait::CopyAfter);
    return nullptr;
  }
  const ListHooks& h = hooks();
  Ref<ID3D12Resource> buffer(h.host_read_back_buffer != nullptr ? h.host_read_back_buffer(size) : nullptr);
  if (!buffer) return "no read-back buffer";
  uses(list, src.resource, kCopySource);
  CopyLocation from = src;
  from.resource = as_this(texture);
  CopyLocation to = dst;
  to.resource = as_this(buffer.get());
  to.footprint = footprint;
  // An open list; both locations in the host's layout, naming a live texture
  // and our buffer, which the list keeps until it is reset; the box is the
  // title's.
  if (commands != nullptr)
    commands->CopyTextureRegion(host_location(to), 0, 0, 0, host_location(from), host_box(source_box));
  if (h.host_list_defer_read_back != nullptr)
    h.host_list_defer_read_back(list, buffer.release(), data,
                                {static_cast<usize>(row), static_cast<usize>(rows), static_cast<usize>(pitch)});
  return nullptr;
}

// Texture to texture on the GPU; buffer to texture through an upload buffer
// filled at submission; texture to buffer a read back.
void copy_texture_region(This self, const CopyLocation* dst_at, u32 x, u32 y, u32 z, const CopyLocation* src_at,
                         const std::array<u32, 6>* source_box) {
  LARP_ZONE_FINE("list: copy texture region");
  // The title passes both locations (null is tolerated).
  const HostList* const list = host_list(self);
  if (list == nullptr || dst_at == nullptr || src_at == nullptr) return;
  const CopyLocation dst = *dst_at;
  const CopyLocation src = *src_at;
  ID3D12Resource* const to = resource::host_resource(dst.resource);
  if (to == nullptr) {
    // Texture to buffer: a read back. The list copies the texels into a host
    // buffer of ours; once it has run they go to the title's buffer
    // (HostList::defer_read_back).
    static std::atomic<u64> count{0};
    const u64 n = count.fetch_add(1, std::memory_order_relaxed) + 1;
    const char* const refused = read_back(list, dst, x, y, z, src, source_box);
    if (n <= 16 || n % 4096 == 0 || refused != nullptr) {
      static std::atomic<u64> refusals{0};
      if (refused != nullptr && refusals.fetch_add(1, std::memory_order_relaxed) >= 16) return;
      std::string source = "None";
      if (ID3D12Resource* const r = resource::host_resource(src.resource)) {
        const D3D12_RESOURCE_DESC d = r->GetDesc();
        source = std::format("Some(\"{}x{} f{} mips {}\")", d.Width, d.Height, static_cast<i32>(d.Format), d.MipLevels);
      }
      const std::string made = refused != nullptr ? std::format("Err(\"{}\")", refused) : std::string("Ok(())");
      const std::string kinds = std::format("{} -> {}", src.kind, dst.kind);
      const auto dst_bytes = dst.footprint.bytes();
      const std::string destination_bytes = dst_bytes ? std::format("Some({})", *dst_bytes) : std::string("None");
      LARP_LOG(Debug, "gpu", "copies: a texture to buffer copy (a read back)", log_arg("copies", n),
               log_arg("made", made), log_arg("source", source), log_arg("source_and_destination_kind", kinds),
               log_arg("destination_offset", dst.footprint.offset), log_arg("destination_bytes", destination_bytes));
    }
    return;
  }
  if (unlike(dst.resource, src.resource)) return;
  CopyLocation from = src;
  Ref<ID3D12Resource> upload;  // keeps the source alive while this call records it
  if (src.kind == kFootprint) {
    const auto bytes = src.footprint.bytes();
    if (!host_there() || !bytes) return;
    u8* const data = buffer_range(src.resource, src.footprint.offset, *bytes);
    if (data == nullptr) return;
    u64 offset = 0;
    // Memory the GPU owns: from its host copy, on the card.
    if (regions_owned(reinterpret_cast<usize>(data), static_cast<usize>(*bytes))) {
      auto placed = owned_footprint_source(list, reinterpret_cast<u64>(data), *bytes);
      if (!placed) return;
      upload = std::move(placed->first);
      offset = placed->second;
    } else {
      const ListHooks& h = hooks();
      ID3D12Resource* buffer = nullptr;
      u8* staging = nullptr;
      if (h.host_list_upload == nullptr || !h.host_list_upload(list, *bytes, &buffer, &staging)) return;
      upload = Ref<ID3D12Resource>(buffer);
      // The list owns this mapped D3D12 upload buffer. Wine can report its
      // address as MEM_FREE, so use the host-upload path.
      if (h.host_list_defer_fill != nullptr)
        h.host_list_defer_fill(list, staging, data, static_cast<usize>(*bytes), StepFrom::FillFootprint);
    }
    from.resource = as_this(upload.get());
    from.footprint.offset = offset;
  } else {
    ID3D12Resource* const texture = resource::host_resource(src.resource);
    if (texture == nullptr) return;
    uses(list, src.resource, kCopySource);
    from.resource = as_this(texture);
  }
  uses(list, dst.resource, kCopyDest);
  texture_host_written(dst.resource);
  CopyLocation to_location = dst;
  to_location.resource = as_this(to);
  // An open list; both locations in the host's layout, naming live
  // resources; the box is the title's (same layout).
  if (ID3D12GraphicsCommandList* const commands = hl::commands(list))
    commands->CopyTextureRegion(host_location(to_location), x, y, z, host_location(from), host_box(source_box));
}

void copy_texture_region_x(This self, const CopyLocation* dst, u32 x, u32 y, u32 z, const CopyLocation* src,
                           const std::array<u32, 6>* source_box, u32) {
  copy_texture_region(self, dst, x, y, z, src, source_box);
}

void resolve(This self, This dst, u32 dst_sub, This src, u32 src_sub, u32 format) {
  LARP_ZONE_FINE("list: resolve");
  const HostList* const list = host_list(self);
  if (list == nullptr) return;
  ID3D12Resource* const to = resource::host_resource(dst);
  ID3D12Resource* const from = resource::host_resource(src);
  if (to == nullptr || from == nullptr) return;
  constexpr u32 kResolveDest = 0x1000;
  constexpr u32 kResolveSource = 0x2000;
  if (unlike(dst, src)) return;
  uses(list, dst, kResolveDest);
  uses(list, src, kResolveSource);
  texture_host_written(dst);
  ID3D12GraphicsCommandList* const commands = hl::commands(list);
  if (commands == nullptr) return;
  // An open list and live textures; the region is inside both.
  const D3D12_RESOURCE_DESC a = to->GetDesc();
  const D3D12_RESOURCE_DESC b = from->GetDesc();
  const DXGI_FORMAT host_format = resource::stands_in(dst) ? a.Format : static_cast<DXGI_FORMAT>(static_cast<i32>(format));
  if (a.Width == b.Width && a.Height == b.Height) {
    commands->ResolveSubresource(to, dst_sub, from, src_sub, host_format);
    return;
  }
  ID3D12GraphicsCommandList1* list1 = nullptr;
  if (SUCCEEDED(commands->QueryInterface(__uuidof(ID3D12GraphicsCommandList1), reinterpret_cast<void**>(&list1)))) {
    // The console clips a larger source to the destination.
    D3D12_RECT rect{};
    rect.right = static_cast<LONG>(static_cast<i32>(std::min(a.Width, b.Width)));
    rect.bottom = static_cast<LONG>(static_cast<i32>(std::min(a.Height, b.Height)));
    list1->ResolveSubresourceRegion(to, dst_sub, 0, 0, from, src_sub, &rect, host_format, D3D12_RESOLVE_MODE_AVERAGE);
    list1->Release();
  }
}

void clear_rtv(This self, u64 handle, const std::array<f32, 4>* color, u32 count, const Rect* rects) {
  LARP_ZONE_FINE("list: clear");
  const ListHooks& h = hooks();
  const HostList* const list = host_list(self);
  This record = nullptr;
  D3D12_RENDER_TARGET_VIEW_DESC desc{};
  bool has_desc = false;
  const bool recorded =
      h.descriptor_rtv_record != nullptr && h.descriptor_rtv_record(handle, &record, &desc, &has_desc);
  if (list == nullptr || !recorded) return;
  ID3D12Resource* const texture = resource::host_resource(record);
  if (texture == nullptr || !host_there()) return;
  // The title passes four floats (null is tolerated).
  if (color == nullptr) return;
  const bool some = count > 0 && rects != nullptr;
  constexpr u32 kRenderTarget = 0x4;
  const usize rtv = h.host_rtv != nullptr ? h.host_rtv(0, texture, has_desc ? &desc : nullptr) : 0;
  // An open list, a fresh view of a live texture.
  uses(list, record, kRenderTarget);
  if (ID3D12GraphicsCommandList* const commands = hl::commands(list))
    commands->ClearRenderTargetView(D3D12_CPU_DESCRIPTOR_HANDLE{rtv}, color->data(), some ? count : 0,
                                    some ? reinterpret_cast<const D3D12_RECT*>(rects) : nullptr);
}

// ClearDepthStencilView(handle, flags, depth, stencil, count, rects); flags:
// 1 depth, 2 stencil.
void clear_dsv(This self, u64 handle, u32 flags, f32 depth, u8 stencil, u32 count, const Rect* rects) {
  LARP_ZONE_FINE("list: clear");
  const ListHooks& h = hooks();
  const HostList* const list = host_list(self);
  This record = nullptr;
  D3D12_DEPTH_STENCIL_VIEW_DESC desc{};
  bool has_desc = false;
  const bool recorded =
      h.descriptor_dsv_record != nullptr && h.descriptor_dsv_record(handle, &record, &desc, &has_desc);
  if (list == nullptr || !recorded) return;
  ID3D12Resource* const texture = resource::host_resource(record);
  if (texture == nullptr || !host_there()) return;
  const bool some = count > 0 && rects != nullptr;
  constexpr u32 kDepthWrite = 0x10;
  uses(list, record, kDepthWrite);
  if (resource::depth_and_unordered(record)) resource::g_depth_unordered[2].fetch_add(1, std::memory_order_relaxed);
  const usize dsv = h.host_dsv != nullptr ? h.host_dsv(texture, has_desc ? &desc : nullptr) : 0;
  // An open list, a fresh view of a live texture.
  if (ID3D12GraphicsCommandList* const commands = hl::commands(list))
    commands->ClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE{dsv},
                                    static_cast<D3D12_CLEAR_FLAGS>(static_cast<i32>(flags) & 3), depth, stencil,
                                    some ? count : 0, some ? reinterpret_cast<const D3D12_RECT*>(rects) : nullptr);
}

// CopyMemoryToMemoryX(destination, source, size, flags): GPU addresses are
// title memory, copied at submission like buffer copies (if mapped).
void copy_memory(This self, u64 dst, u64 src, u64 len, u32) {
  LARP_ZONE_FINE("list: copy memory");
  const HostList* const list = host_list(self);
  if (list == nullptr || dst == 0 || src == 0) return;
  if (copy_owned(list, dst, src, len)) return;
  const auto defer = hooks().host_list_defer;
  if (defer == nullptr) return;
  const usize n = static_cast<usize>(len);
  defer(list, [src, dst, n] {
    const u8* const from = reinterpret_cast<const u8*>(static_cast<uptr>(src));
    u8* const to = reinterpret_cast<u8*>(static_cast<uptr>(dst));
    // Both ranges are committed title memory.
    if (texture_committed(from, n) && texture_committed(to, n)) std::memmove(to, from, n);
  });
}

// DriverHintX(feature, value): no hints for the host.
u64 driver_hint(This, u64, u64) { return 0; }

// (The counts of draws and dispatches asked for, which only the diagnostics
// build's line at a present reads, are not kept.)
void count_draw() {
  if (const auto f = hooks().framewaits_happened_draw) f();
}
void count_dispatch() {}

// COMPUTE_DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS in DispatchX's flags: x,
// y and z count threads, not thread groups; such a dispatch runs the groups
// that hold the threads it counts.
constexpr u32 kUseThreadDimensions = 1u << 5;

// DispatchX(x, y, z, flags): a dispatch with the hardware's
// COMPUTE_DISPATCH_INITIATOR bits in `flags` (the ray-tracing builder
// dispatches this way). Of them kUseThreadDimensions is followed; bit 15,
// waves of 32 lanes, is the program's own.
void dispatch_x(This self, u32 x, u32 y, u32 z, u32 flags) {
  LARP_ZONE_FINE("list: dispatch");
  const bool threads = (flags & kUseThreadDimensions) != 0;
  count_dispatch();
  with_state(self, [&](const HostList* list, RecordState* s) { draw(hooks().draw_dispatch, s, list, x, y, z, threads); });
}

// BeginQuery(heap, type, index): an occlusion query runs on the host.
void begin_query(This self, This heap, u32 kind, u32 index) {
  if (const HostList* host = host_list(self))
    if (const auto f = hooks().query_begin) f(host, heap, kind, index);
}
// EndQuery(heap, type, index), likewise.
void end_query(This self, This heap, u32 kind, u32 index) {
  if (const HostList* host = host_list(self))
    if (const auto f = hooks().query_end) f(host, heap, kind, index);
}

// ResolveQueryData(heap, type, first, count, buffer, offset): writes each
// query's result into the buffer once the list has run. Occlusion counts (0)
// of an occlusion heap are the answers the host counted, each as it is when
// this list has run: the lists that counted them ran before it. Otherwise
// timestamps (type 2) are the GPU clock then; occlusion counts of a heap the
// layer does not answer say a million samples passed and binary occlusion
// (1) visible, so nothing is culled by a query.
// shortcut: timestamps, binary occlusion and pipeline statistics are not run
// on the host GPU; their results are plausible values, not measured ones
// (time spans come out as the submission's length). The title resolves none
// of them.
void resolve_queries(This self, This heap, u32 kind, u32 first, u32 count, This buffer, u64 offset) {
  LARP_ZONE_FINE("list: resolve queries");
  const auto bytes_of = resource::buffer_bytes(buffer);
  if (!bytes_of) return;
  const auto [data, size] = *bytes_of;
  if (auto answered = query::resolved(heap, kind, first, count)) {
    if (offset + u64{answered->at.size()} * 8 > size) return;
    if (const HostList* list = host_list(self))
      if (const auto f = hooks().host_list_hold_answers) f(list, answered->answers);
    for (usize i = 0; i < answered->at.size(); ++i) {
      // Inside the buffer, checked above.
      const u8* const to = data + (offset + u64{i} * 8);
      defer_write(self, reinterpret_cast<u64>(to), Written{Written::Kind::Answer, u64{answered->at[i]}}, 8);
    }
    return;
  }
  Written what{Written::Kind::Value, 0};
  u64 bytes = 16;
  switch (kind) {
    case query::kOcclusion:
      what.value = u64{1} << 20;
      bytes = 8;
      break;
    case query::kBinaryOcclusion:
      what.value = 1;
      bytes = 8;
      break;
    case query::kTimestamp:
      what.kind = Written::Kind::GpuTimestamp;
      bytes = 8;
      break;
    case query::kPipelineStatistics: bytes = 88; break;
    default: break;
  }
  if (offset + u64{count} * bytes > size) return;
  for (u64 i = 0; i < count; ++i) {
    // Wider results are written as 8-byte pieces.
    for (u64 piece = 0; piece < bytes / 8; ++piece) {
      // Inside the buffer, checked above.
      const u8* const at = data + (offset + i * bytes + piece * 8);
      defer_write(self, reinterpret_cast<u64>(at), piece == 0 ? what : Written{Written::Kind::Value, 0}, 8);
    }
  }
}

void set_pipeline(This self, This pipeline) {
  LARP_ZONE_FINE("list: set pipeline");
  if (const auto f = hooks().pipeline_bound) f(pipeline);
  with_state(self, [&](const HostList*, RecordState* s) { draw(hooks().draw_set_pipeline, s, pipeline); });
}

// Pipeline syncs `(flags, control, address, size)`: the cache write-back or
// invalidate (vt+0x418 on newer lists) and the wait for earlier work
// (vt+0x420) of the title's setup lists, and one cache action a list after a
// texture is created. The title orders no shader write before a read with a
// sync (it uses barriers). The cache action records nothing (the host's
// barriers make memory visible).
void sync_cache(This, u32, u32, u64, u64) {}

// The wait for earlier work of the pipeline syncs (sync_cache): a global
// barrier ALL / COMMON to ALL / COMMON (barriers::sync_wait).
void sync_wait(This self, u32, u32, u64, u64) {
  if (self != nullptr) list_of(self).syncs.fetch_add(1, std::memory_order_relaxed);
  if (const HostList* list = host_list(self))
    if (const auto f = hooks().barriers_sync_wait) f(list);
}

// Reset with console flags `(allocator, pipeline, flags)`; the flags only
// tune the console's command memory.
Hresult reset_x(This self, This allocator, This pipeline, u32) { return reset(self, allocator, pipeline); }

// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list owns
// until it is reset, which the CPU writes and the GPU reads at the same
// address; null on failure. The title's BVH builder puts its instance
// descriptions and its per-geometry records there and binds them as root
// views. The block is ours, from our heap: the list's state is told its
// range, and a root view bound inside it takes the block's bytes
// (State::upload_block). (Where the Rust ends the process for want of
// memory, this answers null.)
u8* allocate_upload(This self, u32 size32, u32 alignment) {
  LARP_ZONE_FINE("list: allocate upload");
  // (both 32 bits wide: the upper halves of their registers are not the title's)
  const u64 size = size32;
  const usize align = std::max<usize>(alignment, 16);
  const usize len = static_cast<usize>(size) + align;
  if (self == nullptr || !std::has_single_bit(align)) return nullptr;
  Upload block(static_cast<u8*>(std::calloc(len, 1)));
  if (block == nullptr) return nullptr;
  // The offset is below `align`, so `size` bytes fit after it.
  const uptr start = reinterpret_cast<uptr>(block.get());
  u8* const at = block.get() + (((start + (align - 1)) & ~(uptr{align} - 1)) - start);
  List& list = list_of(self);
  {
    std::lock_guard lock(list.uploads_mu);
    list.uploads.push_back(std::move(block));
  }
  with_state(self, [&](const HostList*, RecordState* s) {
    draw(hooks().draw_upload_block, s, reinterpret_cast<u64>(at), size);
  });
  return at;
}

// Draw state the host has no use for (root signatures: ours come with the
// pipeline; depth order and shading rate hints): any arguments, nothing
// returned.
void ignored_state(This) {}

// ---- The title's draw state, kept for its draws or set on the host list at
// once. Without a host GPU these do nothing. ----

template <class T>
std::span<const T> items(const T* at, u32 count) {
  if (at == nullptr || count == 0) return {};
  return std::span<const T>(at, count);
}

void topology(This self, u32 value) {
  with_state(self, [&](const HostList* list, RecordState* s) { draw(hooks().draw_set_topology, s, list, value); });
}
void viewports(This self, u32 count, const Viewport* at) {
  // (Through the draw state, which keeps them for the host list that
  // continues this one after a cut: State::replay.)
  with_state(self, [&](const HostList* list, RecordState* s) {
    draw(hooks().draw_set_viewports, s, list, items(at, count));
  });
}
void scissors(This self, u32 count, const Rect* rects) {
  with_state(self, [&](const HostList* list, RecordState* s) {
    draw(hooks().draw_set_scissors, s, list, items(rects, count));
  });
}
void blend_factor(This self, const std::array<f32, 4>* factor) {
  with_state(self, [&](const HostList* list, RecordState* s) { draw(hooks().draw_set_blend_factor, s, list, factor); });
}
void stencil_ref(This self, u32 reference) {
  with_state(self, [&](const HostList* list, RecordState* s) { draw(hooks().draw_set_stencil_ref, s, list, reference); });
}
void depth_bounds(This self, f32 min, f32 max) {
  with_state(self, [&](const HostList* list, RecordState* s) { draw(hooks().draw_set_depth_bounds, s, list, min, max); });
}
void quad_mask(This self, u64 mask) {
  with_state(self, [&](const HostList*, RecordState* s) { draw(hooks().draw_set_quad_mask, s, mask); });
}
void heaps(This self, u32 count, const This* at) {
  with_state(self, [&](const HostList*, RecordState* s) { draw(hooks().draw_set_heaps, s, items(at, count)); });
}
void set_table(This self, bool compute, u32 slot, u64 handle) {
  LARP_ZONE_FINE("list: table");
  with_state(self, [&](const HostList*, RecordState* s) { draw(hooks().draw_set_table, s, compute, slot, handle); });
}
void compute_table(This self, u32 slot, u64 handle) { set_table(self, true, slot, handle); }
void graphics_table(This self, u32 slot, u64 handle) { set_table(self, false, slot, handle); }
void set_constants(This self, bool compute, u32 slot, std::span<const u32> values, u32 offset) {
  with_state(self, [&](const HostList*, RecordState* s) {
    draw(hooks().draw_set_constants, s, compute, slot, values, offset);
  });
}
void compute_constant(This self, u32 slot, u32 value, u32 offset) {
  set_constants(self, true, slot, std::span<const u32>(&value, 1), offset);
}
void graphics_constant(This self, u32 slot, u32 value, u32 offset) {
  set_constants(self, false, slot, std::span<const u32>(&value, 1), offset);
}
void compute_constants(This self, u32 slot, u32 count, const u32* values, u32 offset) {
  LARP_ZONE_FINE("list: constants");
  set_constants(self, true, slot, items(values, count), offset);
}
void graphics_constants(This self, u32 slot, u32 count, const u32* values, u32 offset) {
  LARP_ZONE_FINE("list: constants");
  set_constants(self, false, slot, items(values, count), offset);
}
void set_view(This self, bool compute, u32 slot, u64 address, u64 size) {
  LARP_ZONE_FINE("list: root view");
  with_state(self, [&](const HostList*, RecordState* s) { draw(hooks().draw_set_view, s, compute, slot, address, size); });
}
// Root constant buffer views.
void compute_view(This self, u32 slot, u64 address) { set_view(self, true, slot, address, 0); }
void graphics_view(This self, u32 slot, u64 address) { set_view(self, false, slot, address, 0); }
// The size the engine's setter stored for a root view bound now on this
// thread (rootsize::bound; 0: none, and always 0 on a build without the
// hooks): it goes with the view to the draws that use it.
u64 root_size(bool compute, bool uav, u32 slot, u64 address) {
  const auto f = hooks().rootsize_bound;
  return f != nullptr ? f(compute, uav, slot, address).value_or(0) : 0;
}
// Root shader resource and unordered access views have entries of their own:
// bound as the views above, with the size the engine has for a shader
// resource view (rootsize.rs).
void compute_srv(This self, u32 slot, u64 address) {
  set_view(self, true, slot, address, root_size(true, false, slot, address));
}
void graphics_srv(This self, u32 slot, u64 address) {
  set_view(self, false, slot, address, root_size(false, false, slot, address));
}
void compute_uav(This self, u32 slot, u64 address) {
  set_view(self, true, slot, address, root_size(true, true, slot, address));
}
void graphics_uav(This self, u32 slot, u64 address) {
  set_view(self, false, slot, address, root_size(false, true, slot, address));
}
void index_buffer(This self, const IndexView* view) {
  LARP_ZONE_FINE("list: index buffer");
  with_state(self, [&](const HostList*, RecordState* s) { draw(hooks().draw_set_index_buffer, s, view); });
}
void vertex_buffers(This self, u32 start, u32 count, const VertexView* views) {
  LARP_ZONE_FINE("list: vertex buffers");
  with_state(self, [&](const HostList*, RecordState* s) {
    if (views == nullptr)
      draw(hooks().draw_clear_vertex_buffers, s, start, count);
    else
      draw(hooks().draw_set_vertex_buffers, s, start, items(views, count));
  });
}
// `(count, handles, one range, depth)`: with one range, the handles follow
// the first at the render target view size (128 bytes).
void targets(This self, u32 count, const u64* handles, i32 one_range, const u64* depth_at) {
  LARP_ZONE_FINE("list: targets");
  // A copy of the handles, on the stack up to the eight targets a list sets
  // at most.
  std::array<u64, 8> fixed{};
  std::vector<u64> more;
  std::span<const u64> given;
  if (one_range != 0 && handles != nullptr) {
    // The title passes the first handle.
    const u64 first = *handles;
    if (count <= fixed.size()) {
      for (u32 i = 0; i < count; ++i) fixed[i] = first + u64{128} * i;
      given = std::span<const u64>(fixed.data(), count);
    } else {
      more.resize(count);
      for (u32 i = 0; i < count; ++i) more[i] = first + u64{128} * i;
      given = more;
    }
  } else {
    const std::span<const u64> passed = items(handles, count);
    if (passed.size() <= fixed.size()) {
      std::copy(passed.begin(), passed.end(), fixed.begin());
      given = std::span<const u64>(fixed.data(), passed.size());
    } else {
      more.assign(passed.begin(), passed.end());
      given = more;
    }
  }
  // The title passes a handle or null.
  const u64 depth = depth_at != nullptr ? *depth_at : 0;
  with_state(self, [&](const HostList* list, RecordState* s) { draw(hooks().draw_set_targets, s, list, given, depth); });
}
void draw_instanced(This self, u32 vertices, u32 instances, u32 first, u32 first_instance) {
  LARP_ZONE_FINE("list: draw");
  count_draw();
  with_state(self, [&](const HostList* list, RecordState* s) {
    draw(hooks().draw_draw, s, list, vertices, instances, first, first_instance);
  });
}
void dispatch(This self, u32 x, u32 y, u32 z) {
  LARP_ZONE_FINE("list: dispatch");
  count_dispatch();
  with_state(self, [&](const HostList* list, RecordState* s) { draw(hooks().draw_dispatch, s, list, x, y, z, false); });
}
// DispatchMesh(x, y, z) (the PC method of List6); the title's mesh programs
// take `x` groups only.
void dispatch_mesh(This self, u32 x, u32 y, u32 z) {
  LARP_ZONE_FINE("list: mesh dispatch");
  count_draw();
  if (y * z != 1)
    LARP_LOG_ONCE(Warn, "gpu", "mesh dispatches: one with y or z groups; only x is run (said once)", log_arg("x", x),
                  log_arg("y", y), log_arg("z", z));
  with_state(self, [&](const HostList* list, RecordState* s) { draw(hooks().draw_dispatch_mesh, s, list, x); });
}
// DispatchMeshX(x, flags, indirect arguments, payload).
// shortcut: dispatches whose group count is in GPU memory (indirect) are
// dropped; make them ExecuteIndirect when the title uses them.
void dispatch_mesh_x(This self, u32 x, u64, u64 indirect, u64) {
  LARP_ZONE_FINE("list: mesh dispatch");
  count_draw();
  if (indirect != 0) {
    LARP_LOG_ONCE(Warn, "gpu", "mesh dispatches: an indirect one dropped (said once)");
    return;
  }
  with_state(self, [&](const HostList* list, RecordState* s) { draw(hooks().draw_dispatch_mesh, s, list, x); });
}
void draw_indexed(This self, u32 indices, u32 instances, u32 first, i32 base, u32 first_instance) {
  LARP_ZONE_FINE("list: draw");
  count_draw();
  with_state(self, [&](const HostList* list, RecordState* s) {
    draw(hooks().draw_draw_indexed, s, list, indices, instances, first, base, first_instance);
  });
}

// ExecuteIndirect(signature, max count, arguments, offset, count buffer,
// offset). The title's signatures hold one argument each: draw (stride 16),
// indexed draw (20), dispatch (12), mesh dispatch (12), and the console's
// single-pass dispatch, type 105 (stride 12: the three group counts; its
// flags live in the signature, the title passes none), run as a plain
// dispatch. They run through the host's indirect execution
// (State::execute_indirect).
// shortcut: signatures that change root arguments are dropped (logged once
// per signature).
void execute_indirect(This self, This signature, u32 max, This arguments, u64 offset, This count, u64 count_offset) {
  LARP_ZONE_FINE("list: ExecuteIndirect");
  count_draw();
  const auto layout = signature::layout(signature);
  if (!layout) return;
  const u32 stride = layout->stride;
  const auto args = layout->arguments;
  std::optional<u64> address;
  if (const auto b = resource::buffer_bytes(arguments)) address = reinterpret_cast<u64>(b->first) + offset;
  std::optional<u64> counter;
  if (const auto b = resource::buffer_bytes(count)) counter = reinterpret_cast<u64>(b->first) + count_offset;
  bool ran = false;
  if (args.size() == 1 && address && (count == nullptr || counter)) {
    constexpr u32 kDispatch = 2;
    constexpr u32 kDispatchSingle = 105;
    const u32 kind = args[0][0] == kDispatchSingle ? kDispatch : args[0][0];
    with_state(self, [&](const HostList* list, RecordState* s) {
      const auto f = hooks().draw_execute_indirect;
      ran = f != nullptr && s != nullptr && f(s, list, kind, stride, max, *address, counter);
      if (kind != kDispatch) draw(hooks().draw_queried, s, list, ran);
    });
  }
  if (ran) return;
  g_indirect.fetch_add(1, std::memory_order_relaxed);
  static std::mutex seen_mu;
  static std::vector<uptr> seen;
  std::lock_guard lock(seen_mu);
  const uptr key = reinterpret_cast<uptr>(signature);
  if (std::find(seen.begin(), seen.end(), key) != seen.end()) return;
  seen.push_back(key);
  std::string shown = "[";
  for (usize i = 0; i < args.size(); ++i)
    shown += std::format("{}[{}, {}, {}, {}]", i == 0 ? "" : ", ", args[i][0], args[i][1], args[i][2], args[i][3]);
  shown += "]";
  const std::string where = address ? std::format("Some(\"{:#x}\")", *address) : std::string("None");
  LARP_LOG_RATE(Warn, 255, 0xFFFF, "gpu", "indirect execution: dropped (said once per signature)",
                log_arg("stride", stride), log_arg("args", shown), log_arg("max", max), log_arg("address", where),
                log_arg("counted", count != nullptr));
}

void wait_for(This self, u64 address, u32 comparison, u64 reference, std::optional<u32> mask) {
  LARP_ZONE_FINE("list: wait for a memory value");
  const ValueWait wait{.address = address, .comparison = comparison, .reference = reference, .mask = mask};
  static std::atomic<u64> seen{0};
  if (seen.fetch_add(1, std::memory_order_relaxed) < 12)
    LARP_LOG(Debug, "gpu", "command lists: a list waits for a memory value",
             log_arg("address", reinterpret_cast<const void*>(static_cast<uptr>(address))),
             log_arg("comparison", comparison), log_arg("reference", reference),
             log_arg("mask", mask ? std::format("Some({})", *mask) : std::string("None")),
             log_arg("met", wait.met()));
  // The list is cut here, and the wait stands before what follows.
  cut(self, wait);
}
// The 32-bit wait `(address, comparison, reference, mask, flags)`: the word
// read is masked, the reference is not.
void wait_value(This self, u64 address, u32 comparison, u32 reference, u32 mask, u32) {
  wait_for(self, address, comparison, u64{reference}, mask);
}
// The 64-bit wait `(address, comparison, reference, flags)`.
void wait_value64(This self, u64 address, u32 comparison, u64 reference, u32) {
  wait_for(self, address, comparison, reference, std::nullopt);
}

// ---- PIX markers and events ----

// A decoded marker: logged; where markers are forwarded, recorded on the
// list's host list, the events open on the title list kept (replay_open_pix).
void apply_pix_marker(This self, pix::DecodedMarker marker) {
  pix::log_marker("list", marker);
  if (!pix::forward_enabled() || self == nullptr) return;
  List& list = list_of(self);
  const HostList* const host = list.host.get();
  if (host == nullptr) return;
  switch (marker.kind) {
    case pix::EventKind::SetMarker: hl::pix_set_marker(host, marker.name); break;
    case pix::EventKind::BeginEvent: {
      std::lock_guard lock(list.open_events_mu);
      if (list.open_events.size() >= pix::kMaxListEventDepth) {
        if (list.open_overflow != std::numeric_limits<u32>::max()) ++list.open_overflow;
        return;
      }
      hl::pix_begin_event(host, marker.name);
      list.open_events.push_back(std::move(marker.name));
      break;
    }
    case pix::EventKind::EndEvent: {
      std::lock_guard lock(list.open_events_mu);
      if (list.open_overflow > 0) {
        --list.open_overflow;
        return;
      }
      if (!list.open_events.empty()) {
        list.open_events.pop_back();
        hl::pix_end_event(host);
      }
      break;
    }
  }
}

// The caller passes `data` readable for `size` bytes (or null and 0).
void set_marker(This self, u32 metadata, const void* data, u32 size) {
  if (auto decoded = pix::decode_marker_ptr(pix::EventKind::SetMarker, metadata, data, size))
    apply_pix_marker(self, std::move(*decoded));
}
void begin_event(This self, u32 metadata, const void* data, u32 size) {
  if (auto decoded = pix::decode_marker_ptr(pix::EventKind::BeginEvent, metadata, data, size))
    apply_pix_marker(self, std::move(*decoded));
}
void end_event(This self) {
  if (pix::enabled()) apply_pix_marker(self, pix::DecodedMarker::end_event());
}
// The console's InsertGpuMarker(opcode, data, size), in newer lists.
void insert_gpu_marker(This self, u8 opcode, const void* data, u32 size) {
  if (auto decoded = pix::decode_gpu_marker_ptr(opcode, data, size)) apply_pix_marker(self, std::move(*decoded));
}
// The console's InsertTimingMarker(opcode), in newer lists.
void insert_timing_marker(This, u8 opcode) {
  if (pix::enabled()) pix::log_timing_marker("list", opcode);
}

// The enhanced barriers `(group count, groups)`: the title's barrier groups,
// PC D3D12_BARRIER_GROUPs of buffer and texture barriers, passed to the
// host: the buffer barriers as global barriers with their syncs and
// accesses, the texture barriers on the textures' host copies, which are in
// the layouts the title states (barriers.rs).
void barrier_groups(This self, u32 count, const u8* groups) {
  LARP_ZONE_FINE("list: barrier groups");
  if (count == 0) return;
  if (const HostList* list = host_list(self))
    if (const auto f = hooks().barriers_title_groups) (void)f(list, count, groups);
}

// A bottom-of-pipe value write: at its place if a value wait has named its
// memory (end_at_write), else when its flight has run. Only where
// submissions are sent ahead (host::late): a submission that runs at once
// has nothing in the air for a queue to wait behind.
void write_value(This self, u64 address, Written what, usize bytes) {
  const auto late = hooks().host_late;
  if (address != 0 && late != nullptr && late() && host_list(self) != nullptr && waited(address, bytes)) {
    end_at_write(self, address, what, bytes);
    return;
  }
  defer_write(self, address, what, bytes);
}

// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
// 64 bits: made when the work recorded before them has run. Flag 1 writes
// the GPU timestamp instead (64-bit form), flag 2 the system timestamp.
//
// A value write into memory a value wait has named ends its host list there
// (end_at_write): a queue waiting for it goes on when the work recorded
// before it has run. Every write is stored in title memory when its flight
// has run, later than its place and never earlier; for the others that is
// all there is, which none of their readers can tell: no queue waits for
// them, and the title's CPU reads them without a fence.
void write32(This self, u64 address, u32 value, u32, u32) {
  LARP_ZONE_FINE("list: write a value");
  write_value(self, address, Written{Written::Kind::Value, u64{value}}, 4);
}
void write64(This self, u64 address, u64 value, u32, u32 flags) {
  constexpr u32 kGpuTimestamp = 1;
  constexpr u32 kSystemTimestamp = 2;
  if (flags == kGpuTimestamp) {
    defer_write(self, address, Written{Written::Kind::GpuTimestamp, 0}, 8);
  } else if (flags == kSystemTimestamp) {
    defer_write(self, address, Written{Written::Kind::SystemTimestamp, 0}, 8);
  } else {
    LARP_ZONE_FINE("list: write a value");
    write_value(self, address, Written{Written::Kind::Value, value}, 8);
  }
}

// The list methods by their slot in older titles' lists (the 2020-era
// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3 +
// 13): 140 slots.
struct Method {
  usize slot;
  object::Fn method;
};

// Newer titles' lists have two more methods right after SetMarker (56 /
// 0x1c0), BeginEvent (57 / 0x1c8) and EndEvent (58 / 0x1d0) and before
// ExecuteIndirect: slot 59 (0x1d8) InsertGpuMarker and slot 60 (0x1e0)
// InsertTimingMarker. That moves ExecuteIndirect from 0x1d8 to 0x1e8 and
// every slot from 0x1d8 on two later, as inferred from the title's call
// shapes: ExecuteIndirect 0x1e8, bottom-of-pipe writes 0x238/0x240, waits
// 0x248/0x250, depth bounds 0x230, shading rate 0x3f0/0x400, syncs
// 0x418/0x420, ResetX 0x458 (asserts on failure).
constexpr usize newer_slot(usize slot) { return slot >= 59 ? slot + 2 : slot; }

// Every slot up to the limit exists and logs, for the methods newer titles
// add.
std::array<object::Fn, 160> list_table(bool newer) {
  auto f = object::d3d12_object(object::missing_table<object::kList, 160>());
  const Method methods[] = {
      {0, fn(&list_query)},
      {2, fn(&list_release)},
      {7, fn(&object::parent_device)},  // 0x38
      {8, fn(&list_type)},              // 0x40
      {9, fn(&close)},                  // 0x48
      {10, fn(&reset)},                 // 0x50
      {12, fn(&draw_instanced)},        // 0x60 instanced
      {13, fn(&draw_indexed)},          // 0x68 indexed
      {14, fn(&dispatch)},              // 0x70
      {15, fn(&copy_buffer_region)},    // 0x78
      {16, fn(&copy_texture_region)},   // 0x80
      {17, fn(&copy_resource)},         // 0x88
      {19, fn(&resolve)},               // 0x98
      {20, fn(&topology)},              // 0xa0
      {21, fn(&viewports)},             // 0xa8
      {22, fn(&scissors)},              // 0xb0
      {23, fn(&blend_factor)},          // 0xb8
      {24, fn(&stencil_ref)},           // 0xc0
      {25, fn(&set_pipeline)},          // 0xc8
      {26, fn(&barrier)},               // 0xd0
      {28, fn(&begin_query)},           // 0xe0 BeginQuery
      {29, fn(&end_query)},             // 0xe8 EndQuery
      {30, fn(&resolve_queries)},       // 0xf0
      {32, fn(&heaps)},                 // 0x100
      {33, fn(&ignored_state)},         // 0x108 compute root signature
      {34, fn(&ignored_state)},         // 0x110 graphics root signature
      {35, fn(&compute_table)},         // 0x118
      {36, fn(&graphics_table)},        // 0x120
      {37, fn(&compute_constant)},      // 0x128
      {38, fn(&graphics_constant)},     // 0x130
      {39, fn(&compute_constants)},     // 0x138
      {40, fn(&graphics_constants)},    // 0x140
      {41, fn(&compute_view)},          // 0x148 CBV
      {42, fn(&graphics_view)},         // 0x150 CBV
      {43, fn(&compute_srv)},           // 0x158 SRV
      {44, fn(&graphics_srv)},          // 0x160 SRV
      {45, fn(&compute_uav)},           // 0x168 UAV
      {46, fn(&graphics_uav)},          // 0x170 UAV
      {47, fn(&index_buffer)},          // 0x178
      {48, fn(&vertex_buffers)},        // 0x180
      {50, fn(&targets)},               // 0x190
      {51, fn(&clear_dsv)},             // 0x198
      {52, fn(&clear_rtv)},             // 0x1a0
      {56, fn(&set_marker)},            // 0x1c0 PIX SetMarker
      {57, fn(&begin_event)},           // 0x1c8 PIX BeginEvent
      {58, fn(&end_event)},             // 0x1d0 PIX EndEvent
      {59, fn(&execute_indirect)},      // 0x1d8 indirect
      {60, fn(&copy_memory)},           // 0x1e0
      {68, fn(&depth_bounds)},          // 0x220 depth bounds
      {69, fn(&write32)},               // 0x228
      {70, fn(&write64)},               // 0x230
      {71, fn(&wait_value)},            // 0x238, 32 bits
      {72, fn(&wait_value64)},          // 0x240, 64 bits
      {73, fn(&ignored_state)},         // 0x248 pixel shader depth order
      {78, fn(&dispatch_x)},            // 0x270
      {83, fn(&copy_texture_region_x)},  // 0x298
      {84, fn(&copy_resource_x)},       // 0x2a0
      {98, fn(&dispatch_mesh_x)},       // 0x310
      {99, fn(&driver_hint)},           // 0x318
      {124, fn(&ignored_state)},        // 0x3e0 shading rate
      {127, fn(&dispatch_mesh)},        // 0x3f8 mesh dispatch
      // Pipeline syncs, 0x408 and 0x410 (0x418 and 0x420 on newer lists): a
      // cache action, a wait for earlier work.
      {129, fn(&sync_cache)},
      {130, fn(&sync_wait)},
      {137, fn(&reset_x)},  // 0x448
  };
  for (const Method& m : methods) f[newer ? newer_slot(m.slot) : m.slot] = m.method;
  if (newer) {
    // Methods only newer titles' lists have. Slots 59 and 60 (0x1d8, 0x1e0)
    // are the console's InsertGpuMarker and InsertTimingMarker. 0x490: the enhanced barrier
    // `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
    // and 40-byte buffer barriers. 0x470 `(u64)`: the quad sample mask,
    // sixteen bits of sample enables for each pixel of a 2 x 2 quad, in
    // place of the pipeline's sample mask until the next pipeline set; the
    // title sends it from its state flush before a draw, and fades entities
    // and cross-fades levels of detail with it. Kept by the draw state
    // (State::set_quad_mask), which draws with a pipeline's variant that
    // kills the pixels it leaves out.
    f[59] = fn(&insert_gpu_marker);
    f[60] = fn(&insert_timing_marker);
    f[142] = fn(&quad_mask);
    f[146] = fn(&barrier_groups);
    f[148] = fn(&allocate_upload);
  }
  return f;
}
const std::array<object::Fn, 160> kListFunctions = list_table(false);
const std::array<object::Fn, 160> kNewerListFunctions = list_table(true);

}  // namespace

void set_list_hooks(const ListHooks& h) noexcept { g_hooks.store(new ListHooks(h), std::memory_order_release); }

ListHooks list_hooks() noexcept { return hooks(); }

Hresult create_allocator(This, u32 kind, const Iid* iid, This* out) {
  auto* const allocator = new Allocator{object::Object(kAllocatorFunctions.data()), kind};
  return object::hand_out(object::kAllocator, allocator, iid, kAllocatorIids, out);
}

Hresult create_list(This, u32, u32 kind, This allocator, This pipeline, const Iid* iid, This* out) {
  return new_title_list(kind, allocator, pipeline, iid, out);
}

Hresult create_list_x(This, const ListDesc* desc, This allocator, This pipeline, const Iid* iid, This* out) {
  // The title passes a description (null is tolerated).
  if (desc == nullptr) return object::kInvalidArg;
  LARP_LOG(Debug, "gpu", "command lists: console command list made", log_arg("kind", desc->kind),
           log_arg("flags", desc->flags), log_arg("nodes", desc->nodes),
           log_arg("barrier_batch", desc->barrier_batch));
  return new_title_list(desc->kind, allocator, pipeline, iid, out);
}

const HostList* host_list(This self) {
  if (self == nullptr) return nullptr;
  // The title passes one of our lists.
  return list_of(self).host.get();
}

std::vector<const HostList*> host_lists_of(This self) {
  std::vector<const HostList*> all;
  if (self == nullptr) return all;
  // The title passes one of our lists, closed: nothing records into it.
  const List& list = list_of(self);
  for (const Part& p : list.earlier) all.push_back(p.host.get());
  if (list.host) all.push_back(list.host.get());
  return all;
}

std::optional<Recording> state_of(This self) {
  const HostList* const host = host_list(self);
  if (host == nullptr) return std::nullopt;
  List& list = list_of(self);
  std::unique_lock lock(list.state_mu);
  return Recording{host, list.state.get(), std::move(lock)};
}

std::optional<Recording> recording(This self) {
  if (self == nullptr) return std::nullopt;
  // The title passes a command list, ours or not: an object whose first
  // field is its function table.
  const object::Fn* const table = self->table();
  if (table != kListFunctions.data() && table != kNewerListFunctions.data()) return std::nullopt;
  return state_of(self);
}

void uses(const HostList* list, This resource, u32 state) {
  const resource::Made made = resource::host_side(resource);
  if (!made) return;
  if (const auto f = hooks().host_list_uses) (void)f(list, resource, made.host, state);
}

bool copy_into_block(This self, This resource, u32 subresource, ID3D12Resource* buffer,
                     const resource::PlacedFootprint& footprint) {
  const HostList* const list = host_list(self);
  ID3D12Resource* const texture = resource::host_resource(resource);
  if (list == nullptr || texture == nullptr) return false;
  uses(list, resource, kCopySource);
  // An open list; a live texture and our buffer, which the list keeps until
  // it is reset; the footprint lies in the buffer.
  if (ID3D12GraphicsCommandList* const commands = hl::commands(list)) {
    D3D12_TEXTURE_COPY_LOCATION to{};
    to.pResource = buffer;
    to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    std::memcpy(&to.PlacedFootprint, &footprint, sizeof footprint);
    D3D12_TEXTURE_COPY_LOCATION from{};
    from.pResource = texture;
    from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    from.SubresourceIndex = subresource;
    commands->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
  }
  hl::keep(list, buffer);
  return true;
}

u64 take_indirect() noexcept { return g_indirect.exchange(0, std::memory_order_relaxed); }

void tables_done(std::span<const This> lists) {
  for (const This self : lists) {
    if (self == nullptr) continue;
    // The title passes our lists.
    List& list = list_of(self);
    if (waits_in(list)) continue;
    std::lock_guard lock(list.state_mu);
    draw(hooks().draw_tables_done, list.state.get());
  }
}

bool cut_list(This self) {
  if (self == nullptr) return false;
  // One of our lists, closed and submitted: nothing records into it.
  return waits_in(list_of(self));
}

std::vector<queue::Part> detach_parts(std::span<const This> lists) {
  struct Entry {
    std::vector<ValueWait> waits;
    std::vector<Detached> taken;
    std::vector<usize> order;
  };
  std::vector<Entry> parts(1);
  // The lists taken: where its host lists are (entry, places), or none for a
  // list with a wait.
  struct Seen {
    This list;
    bool single;
    usize entry;
    std::vector<usize> places;
  };
  std::vector<Seen> seen;
  for (const This self : lists) {
    if (self == nullptr) continue;
    const auto before = std::find_if(seen.begin(), seen.end(), [self](const Seen& s) { return s.list == self; });
    if (before != seen.end()) {
      if (before->single && before->entry + 1 == parts.size()) {
        auto& order = parts[before->entry].order;
        order.insert(order.end(), before->places.begin(), before->places.end());
      } else {
        LARP_LOG_ONCE(Warn, "gpu",
                      "command lists: a list named twice by a submission that waits for memory values runs once "
                      "(said once)");
      }
      continue;
    }
    Host fresh = spare_list();
    if (!fresh) continue;
    // One of our lists, closed and submitted: nothing records into it until
    // the title resets it.
    List& list = list_of(self);
    Host host = std::exchange(list.host, std::move(fresh));
    if (!host) continue;
    taking(list, list.earlier.empty() ? host.get() : list.earlier.front().host.get());
    Took took = take_from(list, true);
    bool single = took.gate.empty();
    for (const Part& part : took.earlier) single = single && part.waits.empty();
    std::vector<std::pair<std::vector<ValueWait>, Detached>> pieces;
    for (Part& part : took.earlier)
      pieces.emplace_back(std::move(part.waits), Detached(std::move(part.host), {}, State()));
    pieces.emplace_back(std::move(took.gate), Detached(std::move(host), std::move(took.uploads), std::move(took.state)));
    std::vector<usize> places;
    for (auto& [waits, detached] : pieces) {
      if (!waits.empty()) parts.push_back(Entry{std::move(waits), {}, {}});
      Entry& entry = parts.back();
      const usize place = entry.taken.size();
      entry.order.push_back(place);
      entry.taken.push_back(std::move(detached));
      places.push_back(place);
    }
    seen.push_back(Seen{self, single, parts.size() - 1, std::move(places)});
  }
  // (The first entry is empty if the first list begins with a wait.)
  std::vector<queue::Part> out;
  for (Entry& e : parts) {
    if (e.taken.empty()) continue;
    out.push_back(queue::Part{std::move(e.waits), taken_of(std::move(e.taken), std::move(e.order))});
  }
  return out;
}

queue::Taken detach(std::span<const This> lists) {
  std::vector<Detached> taken;
  // The lists taken, with the places of their host lists in `taken`.
  std::vector<std::pair<This, std::vector<usize>>> seen;
  std::vector<usize> order;
  for (const This self : lists) {
    if (self == nullptr) continue;
    const auto before = std::find_if(seen.begin(), seen.end(), [self](const auto& s) { return s.first == self; });
    if (before != seen.end()) {
      order.insert(order.end(), before->second.begin(), before->second.end());
      continue;
    }
    Host fresh = spare_list();
    if (!fresh) continue;
    // One of our lists, closed and submitted: nothing records into it until
    // the title resets it.
    List& list = list_of(self);
    Host host = std::exchange(list.host, std::move(fresh));
    if (!host) continue;
    taking(list, list.earlier.empty() ? host.get() : list.earlier.front().host.get());
    Took took = take_from(list, false);
    std::vector<usize> places;
    places.reserve(took.earlier.size() + 1);
    for (Part& part : took.earlier) {
      places.push_back(taken.size());
      taken.emplace_back(std::move(part.host), std::vector<Upload>{}, State());
    }
    places.push_back(taken.size());
    taken.emplace_back(std::move(host), std::move(took.uploads), std::move(took.state));
    order.insert(order.end(), places.begin(), places.end());
    seen.emplace_back(self, std::move(places));
  }
  return taken_of(std::move(taken), std::move(order));
}

void recycle(queue::Taken taken) {
  const std::vector<usize> ran = taken.order();
  const std::unique_ptr<std::vector<Detached>> lists(static_cast<std::vector<Detached>*>(taken.release()));
  if (lists == nullptr) return;
  recycle_lists(std::move(*lists), ran);
}

std::vector<const HostList*> hosts_of(const queue::Taken& taken) {
  std::vector<const HostList*> hosts;
  const auto* const lists = static_cast<const std::vector<Detached>*>(taken.lists());
  if (lists == nullptr) return hosts;
  for (const Detached& d : *lists) hosts.push_back(d.host.get());
  return hosts;
}

void install() noexcept {
  queue::QueueHooks h = queue::queue_hooks();
  h.list_cut = &cut_list;
  h.list_detach = &detach;
  h.list_detach_parts = &detach_parts;
  h.list_tables_done = &tables_done;
  h.list_recycle = &recycle;
  queue::set_queue_hooks(h);
}

RecordPriorityRun::RecordPriorityRun() {
  char value[64];
  const DWORD n = GetEnvironmentVariableA("LARP_OPT_RECORD_PRIORITY", value, sizeof value);
  if (n == 0 || n >= sizeof value || !perf_flags::record_priority_ab(std::string_view(value, n))) return;
  // A worker that observed the pointer just before shutdown can arrive late.
  // Keep the stopped object for the process lifetime, with its handles closed.
  static auto* const timing = new (std::nothrow) detail::RecordTiming;
  if (!timing) {
    LARP_LOG(Warn, "gpu", "recording threads: no memory for the priority measurement");
    return;
  }
  detail::RecordTiming* expected = nullptr;
  active_ = g_record_timing.compare_exchange_strong(expected, timing, std::memory_order_release);
}

RecordPriorityRun::~RecordPriorityRun() {
  if (!active_) return;
  RecordThreads threads;
  if (auto* timing = g_record_timing.exchange(nullptr, std::memory_order_acq_rel)) {
    if (!timing->finish(threads))
      LARP_LOG(Warn, "gpu", "recording threads: could not restore every saved thread priority on exit");
  }
}

void record_priority_line() {
  auto* const timing = g_record_timing.load(std::memory_order_acquire);
  if (!timing) return;
  RecordThreads threads;
  const auto window = timing->advance(threads);
  if (window == detail::RecordWindow::RestoreFailed)
    LARP_LOG(Warn, "gpu", "recording threads: priority restoration failed, measurement stopped, retrying restoration");
  else if (window == detail::RecordWindow::Invalid)
    LARP_LOG(Warn, "gpu", "recording threads: skipped a window with an unverified priority change");
  else if (const auto line = detail::record_line(window); !line.empty())
    log_text(Level::Info, "larp_gpu::list", line);
}

namespace detail {
std::pair<usize, u64> idle() noexcept {
  Pools& p = pools();
  std::lock_guard lock(p.idle_mu);
  return {p.idle.size(), p.idle_bytes};
}
usize spare_states() noexcept {
  Pools& p = pools();
  std::lock_guard lock(p.spare_mu);
  return p.spare.size();
}
void reset() noexcept {
  Pools& p = pools();
  std::vector<std::pair<Host, u64>> lists;
  std::vector<State> states;
  {
    std::lock_guard lock(p.idle_mu);
    lists = std::exchange(p.idle, {});
    p.idle_bytes = 0;
  }
  {
    std::lock_guard lock(p.spare_mu);
    states = std::exchange(p.spare, {});
  }
  {
    std::lock_guard lock(p.waited_mu);
    p.waited.clear();
  }
  g_indirect.store(0);
  g_neo_record_priority.store(0, std::memory_order_relaxed);
}
}  // namespace detail

}  // namespace larp::gpu::list
