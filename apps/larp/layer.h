// What the title hooks (hooks.cpp, pieces.cpp, copyback.cpp) tell and ask
// the GPU layer: one switch point, as gpu.h is for device creation.
//
// - `LARP_RUST_GPU`: each is the Rust layer's function behind its C
//   interface (larp/ffi/gpu_rust.h, gpu_rust_hooks.h), or, with
//   `LARP_CPP_GPU` and LARP_GPU=cpp, the C++ layer's of the same signature
//   (LARP_RS, layer_cpp.h).
// - Otherwise (the C++ `larp_gpu`, whose parts these belong to are not
//   ported; also the unit tests): each does nothing and answers as a layer
//   with nothing to say. A function moves by replacing its body here.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "larp/core/base.h"

#if defined(LARP_GPU_LAYER)
#include "larp/ffi/gpu_rust.h"
#include "larp/ffi/gpu_rust_hooks.h"
#if defined(LARP_FLAVOR_AMD)
#include "larp/ffi/gpu_rust_amd.h"
#endif
#include "layer_cpp.h"
#define LARP_LAYER(...) __VA_ARGS__
#define LARP_LAYER_OR(rust, other) rust
#else
#define LARP_LAYER(...)
#define LARP_LAYER_OR(rust, other) other
#endif

namespace larp::app::layer {

// Whether a layer answers these at all (false: the hooks that only feed the
// layer are still placed, and tell nobody).
inline constexpr bool kPresent = LARP_LAYER_OR(true, false);

// larp_gpu::streamed::Windows.
struct Windows {
  uptr cpu = 0;
  usize size = 0;
  uptr gpu = 0;
};
// larp_gpu::wcheap::Resource.
struct Resource {
  u16 mem_flags = 0;
  u16 bind = 0;
  uptr memory = 0;
  usize len = 0;
};
// larp_gpu::wcheap::Lock.
struct Lock {
  uptr ptr = 0;
  usize size = 0;
  u8 mode = 0;
  std::optional<Resource> resource;
};
// larp_gpu::pager::Title.
struct PagerTitle {
  uptr lock, lock_fn, unlock_fn, used, budget, starved, peak, categories;
};
// larp_gpu::dlssfg::Camera.
struct Camera {
  float matrix[4][4];
  float near_plane, far_plane, fov_degrees, aspect;
};
// larp_gpu::copyback::buffers::Case.
enum class Case : u8 { RegionMap = 0, QueryTarget = 1, WaterTarget = 2, Item = 3, ReadMap = 4 };
// larp_gpu::texevents::VideoSkip.
enum class VideoSkip : u8 { NoTextures = 0, NotPlaying = 1, SetIndex = 2 };
// A Result<usize, &str>.
struct Address {
  bool ok = false;
  uptr at = 0;
  std::string why;
};

#if defined(LARP_GPU_LAYER)
namespace detail {
inline larp_rs_windows_t c(Windows w) { return {w.cpu, w.size, w.gpu}; }
inline larp_rs_wcheap_resource_t c(Resource r) { return {r.memory, r.len, r.mem_flags, r.bind}; }
inline larp_rs_wcheap_lock_t c(const Lock& l) {
  return {l.ptr, l.size, l.resource ? c(*l.resource) : larp_rs_wcheap_resource_t{}, l.mode, l.resource.has_value()};
}
}  // namespace detail
#endif

// ---- memory
inline void title_wc_heap([[maybe_unused]] uptr allocator) { LARP_LAYER(LARP_RS(title_wc_heap)(allocator);) }
inline void wcdemand_arm([[maybe_unused]] uptr allocator) { LARP_LAYER(LARP_RS(wcdemand_arm)(allocator);) }
inline void wcdemand_allocated([[maybe_unused]] uptr allocator, [[maybe_unused]] uptr at, [[maybe_unused]] usize len) {
  LARP_LAYER(LARP_RS(wcdemand_allocated)(allocator, at, len);)
}
inline void wcdemand_freeing([[maybe_unused]] uptr allocator, [[maybe_unused]] uptr at) {
  LARP_LAYER(LARP_RS(wcdemand_freeing)(allocator, at);)
}

// ---- the streaming pager
inline void pager_install([[maybe_unused]] const PagerTitle& t, [[maybe_unused]] bool (*in_flight)(uptr, usize),
                          [[maybe_unused]] std::optional<u64> budget) {
#if defined(LARP_GPU_LAYER)
  const larp_rs_pager_title_t title{t.lock, t.lock_fn, t.unlock_fn, t.used, t.budget, t.starved, t.peak, t.categories};
  LARP_RS(pager_install)(&title, in_flight, budget.has_value(), budget.value_or(0));
#endif
}
inline void pager_open([[maybe_unused]] uptr base, [[maybe_unused]] usize len) {
  LARP_LAYER(LARP_RS(pager_open)(base, len);)
}
inline void pager_not_reserved([[maybe_unused]] usize len) { LARP_LAYER(LARP_RS(pager_not_reserved)(len);) }
[[nodiscard]] inline bool pager_alloc_map([[maybe_unused]] u8* map) {
  return LARP_LAYER_OR(LARP_RS(pager_alloc_map)(map), false);
}
inline void pager_free_map([[maybe_unused]] u8* map) { LARP_LAYER(LARP_RS(pager_free_map)(map);) }

// ---- streamed chunks
inline void streamed_placed([[maybe_unused]] Windows w, [[maybe_unused]] std::span<const std::pair<uptr, usize>> chunks) {
#if defined(LARP_GPU_LAYER)
  static_assert(sizeof(std::pair<uptr, usize>) == sizeof(uintptr_t[2]));
  LARP_RS(streamed_placed)(detail::c(w), reinterpret_cast<const uintptr_t (*)[2]>(chunks.data()), chunks.size());
#endif
}
inline void streamed_filled([[maybe_unused]] Windows w, [[maybe_unused]] uptr memory, [[maybe_unused]] usize len) {
  LARP_LAYER(LARP_RS(streamed_filled)(detail::c(w), memory, len);)
}
inline void streamed_released([[maybe_unused]] Windows w, [[maybe_unused]] uptr title, [[maybe_unused]] usize size,
                              [[maybe_unused]] bool in_map) {
  LARP_LAYER(LARP_RS(streamed_released)(detail::c(w), title, size, in_map);)
}

// ---- pieces
inline void pieces_open([[maybe_unused]] uptr base, [[maybe_unused]] usize len) {
  LARP_LAYER(LARP_RS(pieces_open)(base, len);)
}
inline void pieces_not_reserved([[maybe_unused]] usize len) { LARP_LAYER(LARP_RS(pieces_not_reserved)(len);) }
[[nodiscard]] inline bool pieces_holds([[maybe_unused]] u64 at, [[maybe_unused]] u64 len) {
  return LARP_LAYER_OR(LARP_RS(pieces_holds)(at, len), false);
}
inline void pieces_classes([[maybe_unused]] uptr placed, [[maybe_unused]] uptr vertex) {
  LARP_LAYER(LARP_RS(pieces_classes)(placed, vertex);)
}
[[nodiscard]] inline std::optional<u64> pieces_make([[maybe_unused]] uptr object, [[maybe_unused]] uptr vtable,
                                                    [[maybe_unused]] uptr system, [[maybe_unused]] usize len,
                                                    [[maybe_unused]] u16 bind) {
#if defined(LARP_GPU_LAYER)
  uint64_t out = 0;
  if (LARP_RS(pieces_make)(object, vtable, system, len, bind, &out)) return out;
#endif
  return std::nullopt;
}
inline void pieces_unmade([[maybe_unused]] u64 address) { LARP_LAYER(LARP_RS(pieces_unmade)(address);) }
inline void pieces_ended([[maybe_unused]] uptr object, [[maybe_unused]] uptr system) {
  LARP_LAYER(LARP_RS(pieces_ended)(object, system);)
}
[[nodiscard]] inline std::optional<u64> pieces_system([[maybe_unused]] u64 address) {
#if defined(LARP_GPU_LAYER)
  uint64_t out = 0;
  if (LARP_RS(pieces_system)(address, &out)) return out;
#endif
  return std::nullopt;
}
[[nodiscard]] inline std::optional<u64> pieces_alias_source([[maybe_unused]] uptr object, [[maybe_unused]] u64 size) {
#if defined(LARP_GPU_LAYER)
  uint64_t out = 0;
  if (LARP_RS(pieces_alias_source)(object, size, &out)) return out;
#endif
  return std::nullopt;
}
inline void rootsize_hooked() { LARP_LAYER(LARP_RS(rootsize_hooked)();) }
inline void rootsize_learned([[maybe_unused]] bool compute, [[maybe_unused]] u64 address, [[maybe_unused]] u64 size) {
  LARP_LAYER(LARP_RS(rootsize_learned)(compute, address, size);)
}

// ---- the write-combined heap
inline void wcheap_ring_filling([[maybe_unused]] bool entering) { LARP_LAYER(LARP_RS(wcheap_ring_filling)(entering);) }
inline void wcheap_taken_rings_making([[maybe_unused]] bool entering) {
  LARP_LAYER(LARP_RS(wcheap_taken_rings_making)(entering);)
}
inline void wcheap_object_rings_making([[maybe_unused]] bool entering) {
  LARP_LAYER(LARP_RS(wcheap_object_rings_making)(entering);)
}
inline void wcheap_creating([[maybe_unused]] u16 bind, [[maybe_unused]] u16 mem_flags, [[maybe_unused]] bool allocates,
                            [[maybe_unused]] bool initial_data) {
  LARP_LAYER(LARP_RS(wcheap_creating)(bind, mem_flags, allocates, initial_data);)
}
inline void wcheap_create_ended([[maybe_unused]] bool ok) { LARP_LAYER(LARP_RS(wcheap_create_ended)(ok);) }
inline void wcheap_created([[maybe_unused]] Resource r, [[maybe_unused]] bool initial_data) {
  LARP_LAYER(LARP_RS(wcheap_created)(detail::c(r), initial_data);)
}
inline void wcheap_created_borrowed([[maybe_unused]] Resource r) {
  LARP_LAYER(LARP_RS(wcheap_created_borrowed)(detail::c(r));)
}
inline void wcheap_buffer_releasing([[maybe_unused]] Resource r) {
  LARP_LAYER(LARP_RS(wcheap_buffer_releasing)(detail::c(r));)
}
inline void wcheap_borrowed_releases_seen() { LARP_LAYER(LARP_RS(wcheap_borrowed_releases_seen)();) }
inline void wcheap_released([[maybe_unused]] uptr memory, [[maybe_unused]] u8 cpu_kind) {
  LARP_LAYER(LARP_RS(wcheap_released)(memory, cpu_kind);)
}
inline void wcheap_locked([[maybe_unused]] const Lock& l) {
#if defined(LARP_GPU_LAYER)
  const larp_rs_wcheap_lock_t lock = detail::c(l);
  LARP_RS(wcheap_locked)(&lock);
#endif
}
inline void wcheap_unlocking([[maybe_unused]] const Lock& l) {
#if defined(LARP_GPU_LAYER)
  const larp_rs_wcheap_lock_t lock = detail::c(l);
  LARP_RS(wcheap_unlocking)(&lock);
#endif
}

// ---- texture events
inline void texevents_unlocking([[maybe_unused]] std::optional<u8> mode) {
  LARP_LAYER(LARP_RS(texevents_unlocking)(mode.has_value(), mode.value_or(0));)
}
inline void texevents_video_skipped([[maybe_unused]] VideoSkip why) {
  LARP_LAYER(LARP_RS(texevents_video_skipped)(static_cast<u8>(why));)
}
struct VideoPlane {
  uptr at;
  u32 plane;
};
inline void texevents_video_written([[maybe_unused]] Windows w, [[maybe_unused]] uptr player, [[maybe_unused]] u32 set,
                                    [[maybe_unused]] std::span<const VideoPlane> planes) {
#if defined(LARP_GPU_LAYER)
  static_assert(sizeof(VideoPlane) == sizeof(larp_rs_video_plane_t));
  LARP_RS(texevents_video_written)(detail::c(w), player, set,
                                  reinterpret_cast<const larp_rs_video_plane_t*>(planes.data()), planes.size());
#endif
}

// ---- frames, tables, view slots
inline void wait_until_all_made() { LARP_LAYER(LARP_RS(wait_until_all_made)();) }
// The AMD flavor's layer alone has it (larp_gpu::antilag of the AMD line); nothing in any other build.
inline void antilag_tick_start() {
#if defined(LARP_RUST_GPU) && defined(LARP_FLAVOR_AMD)
  larp_rs_antilag_tick_start();
#endif
}
inline void reflex_tick_begin() { LARP_LAYER(LARP_RS(reflex_tick_begin)();) }
inline void reflex_tick_end() { LARP_LAYER(LARP_RS(reflex_tick_end)();) }
inline void reflex_frame_posted([[maybe_unused]] u64 token) { LARP_LAYER(LARP_RS(reflex_frame_posted)(token);) }
inline void tablefill_filled([[maybe_unused]] u64 table, [[maybe_unused]] u64 layout) {
  LARP_LAYER(LARP_RS(tablefill_filled)(table, layout);)
}
inline void tablefill_persistent_tables([[maybe_unused]] uptr array, [[maybe_unused]] usize count,
                                        [[maybe_unused]] uptr made, [[maybe_unused]] uptr layout_at,
                                        [[maybe_unused]] uptr table_at) {
  LARP_LAYER(LARP_RS(tablefill_persistent_tables)(array, count, made, layout_at, table_at);)
}
inline void view_slot_freeing([[maybe_unused]] u64 slot) { LARP_LAYER(LARP_RS(view_slot_freeing)(slot);) }
inline void view_slot_freed([[maybe_unused]] u64 slot) { LARP_LAYER(LARP_RS(view_slot_freed)(slot);) }
inline void slotfree_placed([[maybe_unused]] uptr push) { LARP_LAYER(LARP_RS(slotfree_placed)(push);) }
// Without a layer nothing would push the slot later: the caller pushes it.
inline void slotfree_defer([[maybe_unused]] u64 slot) { LARP_LAYER(LARP_RS(slotfree_defer)(slot);) }
[[nodiscard]] inline u32 cardmem_texture_drop() { return LARP_LAYER_OR(LARP_RS(cardmem_texture_drop)(), 0); }
[[nodiscard]] inline u32 cardmem_band_drop([[maybe_unused]] u32 band) {
#if defined(LARP_GPU_LAYER) && defined(LARP_CPP_GPU)
  if (cpp()) return cpp_gpu::cardmem_band_drop(band);
#endif
  return cardmem_texture_drop();
}
inline void cardmem_texture_drop_placed() { LARP_LAYER(LARP_RS(cardmem_texture_drop_placed)();) }

// ---- the upscaler
// pipeline::render_phases_hooked: the build of the render phases is held
// until every pipeline is made (the released layer only).
inline void render_phases_hooked() { LARP_LAYER(LARP_RS(render_phases_hooked)();) }
inline void dlss_render_thread_hooked() { LARP_LAYER(LARP_RS(dlss_render_thread_hooked)();) }
inline void dlss_render_frame_begins() { LARP_LAYER(LARP_RS(dlss_render_frame_begins)();) }
[[nodiscard]] inline bool dlss_answers() { return LARP_LAYER_OR(LARP_RS(dlss_answers)(), false); }
inline void dlss_mode_picked([[maybe_unused]] u32 picked, [[maybe_unused]] u32 answered) {
  LARP_LAYER(LARP_RS(dlss_mode_picked)(picked, answered);)
}
inline void dlss_resetting() { LARP_LAYER(LARP_RS(dlss_resetting)();) }
inline void dlss_reset_hooked([[maybe_unused]] uptr request) { LARP_LAYER(LARP_RS(dlss_reset_hooked)(request);) }
inline void dlss_not_used([[maybe_unused]] std::string_view why) {
  LARP_LAYER(LARP_RS(dlss_not_used)(reinterpret_cast<const uint8_t*>(why.data()), why.size());)
}
// The output size itself without a layer.
[[nodiscard]] inline std::pair<i32, i32> dlss_render_size(i32 width, i32 height) {
#if defined(LARP_GPU_LAYER)
  int32_t out[2] = {width, height};
  LARP_RS(dlss_render_size)(width, height, out);
  return {out[0], out[1]};
#else
  return {width, height};
#endif
}
inline void dlssfg_set_camera_source([[maybe_unused]] bool (*source)(Camera* out)) {
#if defined(LARP_GPU_LAYER)
  static_assert(sizeof(Camera) == sizeof(larp_rs_camera_t));
  LARP_RS(dlssfg_set_camera_source)(reinterpret_cast<bool (*)(larp_rs_camera_t*)>(source));
#endif
}

// ---- the ray-tracing structures' memory
// The title's own block without a layer.
[[nodiscard]] inline u64 bvh_structure_block(u64 size, void* ctx, u64 (*title)(void* ctx, u64 size)) {
  return LARP_LAYER_OR(LARP_RS(bvh_structure_block)(size, ctx, title), title(ctx, size));
}
// True: the title's free runs.
[[nodiscard]] inline bool bvh_structure_freed([[maybe_unused]] u64 at) {
  return LARP_LAYER_OR(LARP_RS(bvh_structure_freed)(at), true);
}
inline void bvh_arena_at([[maybe_unused]] uptr global, [[maybe_unused]] std::optional<uptr> failures) {
  LARP_LAYER(LARP_RS(bvh_arena_at)(global, failures.has_value(), failures.value_or(0));)
}

// ---- copies back
[[nodiscard]] inline Address copyback_texture_buffer([[maybe_unused]] uptr resource, [[maybe_unused]] Case which) {
  Address a;
#if defined(LARP_GPU_LAYER)
  uint8_t err[160];
  size_t n = 0;
  a.ok = LARP_RS(copyback_texture_buffer)(resource, static_cast<u8>(which), &a.at, err, sizeof err, &n);
  if (!a.ok) a.why.assign(reinterpret_cast<const char*>(err), n < sizeof err ? n : sizeof err);
#else
  a.why = "no GPU layer makes readback buffers in this build";
#endif
  return a;
}
[[nodiscard]] inline bool copyback_card_written([[maybe_unused]] uptr resource) {
  return LARP_LAYER_OR(LARP_RS(copyback_card_written)(resource), false);
}
[[nodiscard]] inline Address copyback_item_block([[maybe_unused]] uptr resource, [[maybe_unused]] u32 level,
                                                 [[maybe_unused]] u32 slice, [[maybe_unused]] u32 pitch,
                                                 [[maybe_unused]] u32 size) {
  Address a;
#if defined(LARP_GPU_LAYER)
  uint8_t err[160];
  size_t n = 0;
  a.ok = LARP_RS(copyback_item_block)(resource, level, slice, pitch, size, &a.at, err, sizeof err, &n);
  if (!a.ok) a.why.assign(reinterpret_cast<const char*>(err), n < sizeof err ? n : sizeof err);
#else
  a.why = "no GPU layer makes readback blocks in this build";
#endif
  return a;
}
[[nodiscard]] inline bool copyback_item_copy([[maybe_unused]] uptr list, [[maybe_unused]] uptr block) {
  return LARP_LAYER_OR(LARP_RS(copyback_item_copy)(list, block), false);
}
[[nodiscard]] inline bool copyback_item_free([[maybe_unused]] uptr block) {
  return LARP_LAYER_OR(LARP_RS(copyback_item_free)(block), false);
}

}  // namespace larp::app::layer

#undef LARP_LAYER
#undef LARP_LAYER_OR
