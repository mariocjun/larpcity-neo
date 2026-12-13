// draw.rs's views made ready before a draw is recorded (gpu-draw-5b):
// half_twins, bytes_word and readable with the layer's modules, and the draw
// prepared (State::prepare_for). See draw_ready.h.
#include "larp/gpu/draw_ready.h"

#include <memory>
#include <mutex>
#include <string>

#include "larp/core/log.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/skinstat.h"
#include "larp/shader/emit/shader.h"

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";
// An Ask (askwhy.rs): zero-sized outside diagnostics builds.
constexpr u32 kAsk = 0;

void* as_list(const HostList* list) noexcept { return const_cast<void*>(static_cast<const void*>(list)); }
object::This as_this(usize p) noexcept { return reinterpret_cast<object::This>(p); }

void once(std::once_flag& flag, const char* text) {
  std::call_once(flag, [&] { log_text(Level::Warn, kModule, text); });
}

ShadowRef shadow_of(const descriptor::host::Shadow& s) {
  return std::static_pointer_cast<shadow::Shadow>(std::const_pointer_cast<void>(s));
}

// What the walks ask, of the layer's modules.
struct Real {
  const descriptor::Heap* heap = nullptr;
  const descriptor::stage::Live* live = nullptr;
  const descriptor::host::HostHeap* host = nullptr;

  // half_twins
  bool in_heap(u64 handle) const { return descriptor::index_of(*heap, handle).has_value(); }
  std::optional<View> staged_view(u64 handle) const {
    if (const std::optional<descriptor::Record> r = descriptor::staged_record(handle)) {
      if (const std::optional<descriptor::stage::Taken> taken = descriptor::stage::find(*r, *live)) {
        return taken->view();
      }
    }
    return std::nullopt;
  }
  std::optional<View> view(u64 handle) const { return descriptor::view(handle); }
  std::optional<View> looked(const View* view) const {
    const auto hook = draw_hooks().halves_looked;
    return hook != nullptr ? hook(view) : std::nullopt;
  }
  // bytes_word
  std::optional<std::pair<u64, u32>> carried_bytes(u64 handle) const {
    const std::optional<descriptor::Record> r = descriptor::staged_record(handle);
    return r ? descriptor::stage::carried_bytes(*r) : std::nullopt;
  }
  std::optional<u32> heap_view(u64 at, u32 len) const { return host->heap_view(at, len); }
  ShadowRef copy_holding(u64 at, u64 len) const {
    const heapfeed::Shadow* fed = heapfeed::copy_holding(at, len);
    return fed != nullptr && *fed ? shadow_of(*fed) : ShadowRef{};
  }
  // readable
  std::optional<View> placed_texture(const View& view) const { return descriptor::host::placed_texture(view); }
  std::optional<std::tuple<ShadowRef, u64, u64>> buffer_copy(const View& view) const {
    std::optional<descriptor::host::BufferCopy> c = descriptor::host::buffer_copy_by(view);
    if (!c) return std::nullopt;
    return std::tuple<ShadowRef, u64, u64>{shadow_of(c->shadow), c->address, c->len};
  }
  void used_again(const ShadowRef& s) const { s->used_again(); }
  bool writes_stay(const ShadowRef& s) const { return s->writes_stay(); }
  bool only_held(const ShadowRef& s) const { return s->only_held(); }
  bool uploaded(const ShadowRef& s) const { return s->is_uploaded(); }
  bool owned_use(const ShadowRef& s, const HostList* list, u64 address, u64 len) const {
    return shadow::Shadow::owned_use(s, as_list(list), address, len, kAsk);
  }
  void refresh(const ShadowRef& s, const HostList* list, u64 address, u64 len) const {
    shadow::Shadow::refresh(s, as_list(list), address, len, kAsk);
  }
  void gpu_writes(const ShadowRef& s, const HostList* list, u64 address, u64 len) const {
    shadow::Shadow::gpu_writes(s, as_list(list), address, len);
  }
  descriptor::host::TextureSide side(const View& view, bool placed) const {
    return descriptor::host::TextureSide::of(view, placed);
  }
  u32 flags(const std::shared_ptr<resource::HostTexture>& copy) const { return copy->flags(); }
  bool alias(const HostList* list, usize texture, usize source) const {
    const auto hook = draw_hooks().texture_alias;
    return hook != nullptr && hook(list, texture, source);
  }
  void uses(const HostList* list, usize resource, const std::shared_ptr<resource::HostTexture>& copy,
            u32 state) const {
    const auto hook = list::list_hooks().host_list_uses;
    if (hook == nullptr) return;
    (void)hook(list, as_this(resource), copy, state);
#ifdef _WIN32
    if (const u32 id = copy->skin_candidate()) {
      if (state == kShaderRead) skinstat::read(id);
      if (state == kUnorderedAccess) skinstat::written(id);
    }
#endif
  }
  void holds_twin(const HostList* list, const std::shared_ptr<resource::Twin>& twin) const {
    const auto hook = draw_hooks().host_list_holds_twin;
    if (hook != nullptr) hook(list, twin);
  }
};

}  // namespace

bool& stores() noexcept {
  thread_local bool now = true;
  return now;
}

CastUse& cast_use() noexcept {
  thread_local CastUse now;
  return now;
}

std::vector<HalfTwin> half_twins(const descriptor::Heap& heap, const descriptor::stage::Live& live, u64 table,
                                 std::span<const u32> halves) {
  Real a{&heap, &live, nullptr};
  return half_twins_by(a, table, halves);
}

std::optional<u32> bytes_word(const HostList* list, const descriptor::host::HostHeap& host, u64 handle) {
  Real a{nullptr, nullptr, &host};
  return bytes_word_by(a, list, handle, larp::shader::emit::shader::kBytesInHeap);
}

std::optional<Steady> readable(const HostList* list, ViewKind kind, const View& view,
                               const descriptor::stage::Taken* staged) {
  Real a;
  const descriptor::host::TextureUse* kept = staged != nullptr ? staged->texture() : nullptr;
  std::optional<std::tuple<ShadowRef, u64, u64>> answered;
  if (staged != nullptr) {
    if (const std::optional<descriptor::stage::Answer> answer = staged->answer()) {
      const descriptor::stage::Resolved& r = *answer->resolved;
      answered.emplace(shadow_of(r.copy), r.at, r.len);
    }
  }
  return readable_by(a, list, kind, view, kept, std::move(answered));
}

bool State::prepare(const HostList* list, bool indexed) { return prepare_for(list, indexed, false); }

bool State::prepare_for(const HostList* list, bool indexed, bool mesh) {
  if (pipeline::is_skipped(as_this(pipeline))) return false;
  return prepare_with(list, pipeline::host_pipeline(as_this(pipeline)), indexed, mesh,
                      [this] { return pipeline::quad_pipeline(as_this(pipeline)); });
}

bool State::prepare_kind(const pipeline::HostPipeline* p, bool mesh) const {
  if (p == nullptr) return false;
  if (p->compute || p->mesh != mesh) {
    static std::once_flag flag;
    once(flag, mesh ? "draw: a draw or mesh dispatch with another kind of pipeline is dropped mesh=true"
                    : "draw: a draw or mesh dispatch with another kind of pipeline is dropped mesh=false");
    return false;
  }
  if (p->rects && topology != kRectangles) {
    // Its geometry stage would turn each triangle into a rectangle.
    static std::once_flag flag;
    once(flag, "rectangle pipeline: drawn with another topology");
  }
  return true;
}

bool State::prepare_bound(const HostList* list, const pipeline::HostPipeline& p, bool indexed) {
  const auto bind = draw_hooks().bind;
  if (bind == nullptr || !bind(*this, list, p, false)) return false;
  if (!input_buffers(list, p.slots, indexed)) return false;
  targets_used(list);
  return true;
}

}  // namespace larp::gpu::draw
