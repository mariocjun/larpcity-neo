// The front end over either GPU layer (host-21, design/PROGRESS.md). Every call of the front end into the GPU layer
// goes through the C interface of the Rust one (larp/ffi/gpu_rust*.h), spelled LARP_RS(name) for larp_rs_<name>:
//
// - a build without LARP_CPP_GPU: that function, as before;
// - with it: that function, or, when this process runs on the C++ layer (cpp(): LARP_GPU=cpp), cpp_gpu::<name>,
//   a function of the very same C signature (layer_cpp.cpp) calling the C++ module.
//
// Not switched (they are no part of the GPU layer): the Opus decoder, the XMem heap (larp_rs_opus_*, larp_rs_alloc,
// larp_rs_free, larp_rs_heap), and the AMD line's own functions, which a C++ build does not have.
#pragma once

#if !defined(LARP_CPP_GPU)

#define LARP_RS(name) ::larp_rs_##name

#else

#include "larp/ffi/gpu_rust.h"
#include "larp/ffi/gpu_rust_heap.h"
#include "larp/ffi/gpu_rust_hooks.h"
#include "larp/ffi/gpu_rust_mips.h"
#include "larp/ffi/gpu_rust_mods.h"
#include "larp/ffi/gpu_rust_runtime.h"
#include "larp/gpu/switch_on.h"

namespace larp::app::layer {

// Whether this process's GPU layer is the C++ one: what install_gpu goes by, read once (the switch file is read
// before anything asks).
[[nodiscard]] inline bool cpp() noexcept {
#if defined(LARP_RUST_GPU)
  static const bool selected = gpu::cpp_gpu_selected();
  return selected;
#else
  return true;  // no Rust library: the C++ layer is the only one
#endif
}

}  // namespace larp::app::layer

namespace larp::app::cpp_gpu {

// Each declared with the type of its larp_rs_ function; a definition of another type does not link.
// clang-format off
#define LARP_CPP_GPU_CALLS(X) \
  X(title_wc_heap) X(wcdemand_arm) X(wcdemand_allocated) X(wcdemand_freeing) \
  X(pager_install) X(pager_open) X(pager_not_reserved) X(pager_alloc_map) X(pager_free_map) \
  X(streamed_placed) X(streamed_filled) X(streamed_released) \
  X(pieces_open) X(pieces_not_reserved) X(pieces_holds) X(pieces_classes) X(pieces_make) X(pieces_unmade) \
  X(pieces_ended) X(pieces_system) X(pieces_alias_source) X(rootsize_hooked) X(rootsize_learned) \
  X(wcheap_ring_filling) X(wcheap_taken_rings_making) X(wcheap_object_rings_making) X(wcheap_creating) \
  X(wcheap_create_ended) X(wcheap_created) X(wcheap_created_borrowed) X(wcheap_buffer_releasing) \
  X(wcheap_borrowed_releases_seen) X(wcheap_released) X(wcheap_locked) X(wcheap_unlocking) \
  X(texevents_unlocking) X(texevents_video_skipped) X(texevents_video_written) \
  X(wait_until_all_made) X(render_phases_hooked) \
  X(reflex_set) X(reflex_tick_begin) X(reflex_tick_end) X(reflex_frame_posted) X(reflex_frame_built) \
  X(tablefill_filled) X(tablefill_persistent_tables) X(view_slot_freeing) X(view_slot_freed) \
  X(slotfree_placed) X(slotfree_defer) \
  X(cardmem_texture_drop) X(cardmem_texture_drop_placed) X(cardmem_ask_texture_drop) \
  X(dlss_wanted) X(dlss_render_thread_hooked) X(dlss_render_frame_begins) X(dlss_answers) X(dlss_mode_picked) \
  X(dlss_resetting) X(dlss_reset_hooked) X(dlss_not_used) X(dlss_missing) X(dlss_render_size) X(dlss_live) \
  X(dlss_ask_upscaler) X(dlss_ask_scale) X(dlss_ffx_functions) X(upscaler_prepare) \
  X(dlssfg_set_camera_source) X(dlssfg_ask) X(dlssfg_ask_generator) X(dlssfg_prepare) \
  X(sharpen_ask) X(exposure_ask) X(status) X(overlay_show) X(overlay_hide) \
  X(bvh_functions) X(bvh_now_hooked) X(bvh_structure_block) X(bvh_structure_freed) X(bvh_arena_at) \
  X(copyback_texture_buffer) X(copyback_card_written) X(copyback_item_block) X(copyback_item_copy) \
  X(copyback_item_free) \
  X(heapfeed_on) X(heapfeed_written) X(heapfeed_cards_own) X(heapfeed_regions) X(heapfeed_transient_pool) \
  X(heapfeed_flipped) X(heapfeed_hooked) \
  X(mips_hand_out) X(mips_hand_out_loaded) X(mips_is_handle) X(mips_is_loaded) X(mips_set_levels) \
  X(mips_wants_reads) X(mips_not_read) X(mips_read_into) X(mips_issued) X(mips_reads_pending) X(mips_release) \
  X(mips_field_names) X(mips_view) X(mips_cpu_image) X(mips_level_image) X(mips_memory_start) \
  X(mips_placed_row_prefix) X(mips_bytes_free) \
  X(mfg_arch) X(mfg_external_loaded) X(mfg_set_external_loaded) X(slfg_find_runtime) X(slfg_prefer)
// clang-format on
#define LARP_CPP_GPU_DECLARE(name) decltype(::larp_rs_##name) name;
LARP_CPP_GPU_CALLS(LARP_CPP_GPU_DECLARE)
#undef LARP_CPP_GPU_DECLARE

uint32_t cardmem_band_drop(uint32_t band);

}  // namespace larp::app::cpp_gpu

// The function of the layer that runs, at the call; without the Rust library, the C++ one's (the larp_rs_
// declarations above give only the types).
#if defined(LARP_RUST_GPU)
#define LARP_RS(name) (*(::larp::app::layer::cpp() ? &::larp::app::cpp_gpu::name : &::larp_rs_##name))
#else
#define LARP_RS(name) (::larp::app::cpp_gpu::name)
#endif

#endif
