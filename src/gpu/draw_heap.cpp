// draw.rs's pass over the view heap's buffer views (gpu-draw-7b) with the
// layer's modules. See draw_heap.h.
#include "larp/gpu/draw_heap.h"

#include <span>
#include <variant>

#include "larp/core/log.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/list.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/perf_flags.h"
#include "larp/gpu/shadow_copy.h"

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";
// An Ask (askwhy.rs): zero-sized outside diagnostics builds.
constexpr u32 kAsk = 0;

void* as_list(const HostList* list) noexcept { return const_cast<void*>(static_cast<const void*>(list)); }

ShadowRef shadow_of(const descriptor::host::Shadow& s) {
  return std::static_pointer_cast<shadow::Shadow>(std::const_pointer_cast<void>(s));
}

template <class T>
std::string words_debug(std::span<const T> words) {
  std::string out = "[";
  for (usize i = 0; i < words.size(); ++i) out += std::format("{}{}", i == 0 ? "" : ", ", words[i]);
  return out + "]";
}
std::string desc_debug(const std::optional<std::array<u32, 10>>& desc) {
  return desc ? std::format("Some({})", words_debug<u32>(*desc)) : std::string("None");
}

// A view as Rust's `{:?}` prints descriptor::View.
std::string view_debug_text(const descriptor::View& view) {
  using descriptor::Constant, descriptor::Shader, descriptor::Unordered, descriptor::Sampler, descriptor::ConsoleSampler;
  if (const auto* c = std::get_if<Constant>(&view)) return std::format("Constant({}, {})", c->address, c->size);
  if (const auto* s = std::get_if<Shader>(&view)) return std::format("Shader({}, {})", s->resource, desc_debug(s->desc));
  if (const auto* u = std::get_if<Unordered>(&view))
    return std::format("Unordered({}, {}, {})", u->resource, u->counter, desc_debug(u->desc));
  if (const auto* s = std::get_if<Sampler>(&view)) return std::format("Sampler({})", words_debug<u32>(s->desc));
  if (const auto* s = std::get_if<ConsoleSampler>(&view))
    return std::format("ConsoleSampler({})", words_debug<u32>(s->desc));
  const auto& p = std::get<descriptor::Placed>(view);
  return std::format("Placed({}, {}, {})", p.unordered, words_debug<u32>(p.resource), words_debug<u32>(p.desc));
}

// The asks of the pass, of the layer's modules, for `list`.
struct HeapReal {
  const HostList* list = nullptr;
  using Host = descriptor::host::HostHeap;

  u64 list_id() const {
    const auto f = draw_hooks().host_list_id;
    return f != nullptr ? list::draw_query<list::draw_id>(f, list) : 0;
  }
  // HostList::first_use (none filled: every use is the first).
  bool first_use(usize key) const {
    const auto f = draw_hooks().host_list_first_use;
    return f == nullptr || f(list, key);
  }
  void keep(usize buffer) const {
    if (const auto f = list::list_hooks_view().host_list_keep) f(list, reinterpret_cast<ID3D12Resource*>(buffer));
  }
  static bool fast() { return fast_heap_tables(); }
  static bool fast_heap_pass() { return neo::fast_heap_pass_enabled(); }
  static u64 frame() { return frame::current(); }
  static const descriptor::Heap* heap(usize h) { return &descriptor::heap_of(reinterpret_cast<object::This>(h)); }
  static bool samplers(const descriptor::Heap* h) { return descriptor::samplers(*h); }
  static const Host* host(const descriptor::Heap* h) { return descriptor::host_heap(*h); }
  static std::optional<u64> shifts_gpu(const Host& h) { return h.shifts_gpu(); }
  static std::optional<usize> raw(ID3D12Resource* buffer) {
    return buffer != nullptr ? std::optional<usize>(reinterpret_cast<usize>(buffer)) : std::nullopt;
  }
  static std::optional<usize> shifts_buffer(const Host& h) { return raw(h.shifts_buffer()); }
  static std::optional<u64> strides_gpu(const Host& h) { return h.strides_gpu(); }
  static std::optional<usize> strides_buffer(const Host& h) { return raw(h.strides_buffer()); }
  static usize host_key(const Host& h) { return reinterpret_cast<usize>(&h); }
  static u64 seq() { return descriptor::stage::seq(); }
  static u64 ended_count() { return descriptor::ended_count(); }
  static std::optional<std::vector<std::pair<u64, u64>>> changes_in(u64 after, u64 upto) {
    return descriptor::stage::changes_in(after, upto);
  }
  static std::optional<std::vector<u32>> ended_in(u64 after, u64 upto) { return descriptor::ended_in(after, upto); }
  static std::vector<u32> buffer_changes(const Host& h) { return h.buffer_changes(); }
  static std::vector<u32> buffer_slots(const Host& h) { return h.buffer_slots(); }
  static std::optional<u64> handle(const descriptor::Heap* h, u32 index) { return descriptor::handle_of(*h, index); }
  static std::optional<descriptor::View> mirror(const Host& h, u32 index, u64 handle) {
    return h.mirror_by(index, handle,
                       fast_heap_pass() ? descriptor::host::By::HeapPass : descriptor::host::By::Draw);
  }
  static std::optional<std::string> device_removed() { return descriptor::host::device_removed(); }
  static std::optional<descriptor::View> view(u64 handle) { return descriptor::view(handle); }
  static std::string view_debug(const descriptor::View& v) { return view_debug_text(v); }
  static void removed(const std::string& why, u32 slot, const std::string& text) {
    log_text(Level::Error, kModule, std::format("{} why={:?} slot={}", text, why, slot));
  }
  static void log_removal_context() { host::log_removal_context(); }
  static std::optional<HeapWatched> buffer_copy_watched(const descriptor::View& v) {
    std::optional<descriptor::host::Watched> w = descriptor::host::buffer_copy_watched(v);
    if (!w) return std::nullopt;
    HeapWatched out;
    out.watch = w->watch;
    if (w->copy) out.copy = std::tuple<ShadowRef, u64, u64>{shadow_of(w->copy->shadow), w->copy->address, w->copy->len};
    return out;
  }
  static std::optional<u32> entry_at(u64 handle) { return descriptor::entry_at(handle); }
  static bool unwatched(const ShadowRef& s) { return s->unwatched(); }
  static bool only_held(const ShadowRef& s) { return s->only_held(); }
  static u64 copy_id(const ShadowRef& s) { return s->id; }
  void hold_only_held(std::span<const ShadowRef* const> copies) const {
    if (copies.empty() || list == nullptr) return;
    list->hold_copies(copies);
    for (const ShadowRef* entry : copies) {
      const ShadowRef& s = *entry;
      if (s->uploaded && s->uploaded->lock_open()) (void)list->note_open_use(s->uploaded);
    }
  }
  void refresh(const ShadowRef& s, u64 address, u64 len) const {
    shadow::Shadow::refresh(s, as_list(list), address, len, kAsk);
  }
  static void debug_log(usize slots, u32 views, usize copies, u64 mb, u64 ms) {
    log_text(Level::Debug, kModule,
             std::format("buffer views picked by index: those of the heap made ready slots={} views={} copies={} "
                         "mb={} ms={}",
                         slots, views, copies, mb, ms));
  }
};

}  // namespace

bool fast_heap_tables() { return perf_flags::fast_heap_tables(); }

HeapPass& heap_pass() noexcept {
  static HeapPass pass;
  return pass;
}

std::optional<u64> view_shifts(State& state, const HostList* list) {
  HeapReal a{list};
  return view_shifts_by(a, state);
}

std::optional<u64> heap_buffers(State& state, const HostList* list) {
  HeapReal a{list};
  return heap_buffers_by(a, state, heap_pass());
}

}  // namespace larp::gpu::draw
