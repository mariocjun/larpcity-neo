// gpu::switch_on (gpu/switch_on.h), in a process of its own (larp_switch_test, one test per CTest run): every table
// switch_on is meant to fill is process-global, so it is never called inside larp_unit. With LARP_GPU unset or
// rust (the default, the Rust layer) nothing is filled; with LARP_GPU=cpp every entry of the translator's table and
// of the runtime's that has a C++ counterpart is set, and so is an entry of each install()/fill_*() it runs.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/switch_on.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/allocators.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/sharpen.h"
#include "larp/gpu/tablefill.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_adapter.h"
#include "larp/gpu/hudless.h"
#include "larp/gpu/list.h"
#include "larp/gpu/ownedslab.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/pix.h"
#include "larp/gpu/poolheap.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_table.h"
#include "larp/gpu/staging.h"
#include "larp/gpu/texevents.h"
#include "larp_build_name.h"  // generated: LARP_BUILD_NAME (CMakeLists.txt)
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/draw_lists.h"
#include "larp/gpu/fence.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/heaps.h"
#include "larp/gpu/host_batch.h"
#include "larp/gpu/host_land.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_present.h"
#include "larp/gpu/host_relay.h"
#include "larp/gpu/host_retire.h"
#include "larp/gpu/list.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/mvfg.h"
#include "larp/gpu/object.h"
#include "larp/gpu/pieces.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/present_hooks.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/rt.h"
#include "larp/gpu/rt_jobs.h"
#include "larp/gpu/rt_map.h"
#include "larp/gpu/rt_memory.h"
#include "larp/gpu/rt_ready.h"
#include "larp/gpu/rt_record.h"
#include "larp/gpu/bvh.h"
#include "larp/gpu/shader_cache.h"
#include "larp/gpu/shadow_table.h"
#include "larp/gpu/sharpen.h"
#include "larp/gpu/slfg.h"
#include "larp/gpu/texevents.h"
#include "larp/gpu/titleviews.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/host_show.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/neo_blobs.h"
#include "larp/gpu/neo_card.h"
#include "larp/hle/gpu_hooks.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/shader.h"

using namespace larp;
namespace lg = larp::gpu;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

// Part j section 4 (switch_hooks_win.cpp): what the modules ask of host.rs (fill_switch_hooks, items 24-26).
#define SWITCH_ON_HOST_BOUND(X)                                     \
  X(lg::frame::frame_hooks().host_tick)                             \
  X(lg::shadow::lookup_hooks().card_ready)                          \
  X(lg::shadow::lookup_hooks().retire)                              \
  X(lg::shadow::lookup_hooks().retire_release)                      \
  X(lg::shadow::lookup_hooks().references)                          \
  X(lg::shadow::lookup_hooks().retired_waiting)                     \
  X(lg::shadow::lookup_hooks().trail)                               \
  X(lg::shadow::lookup_hooks().private_resident)                    \
  X(lg::shadow::shadow_hooks().retire)                              \
  X(lg::heapfeed::heapfeed_hooks().host_retire)                     \
  X(lg::resource::resource_hooks().host_device)                     \
  X(lg::resource::resource_hooks().host_device10)                   \
  X(lg::resource::resource_hooks().host_uav_buffer)                 \
  X(lg::resource::resource_hooks().host_note_texture)               \
  X(lg::resource::resource_hooks().host_retire)                     \
  X(lg::texevents::texevents_hooks().host_device)                   \
  X(lg::texevents::texevents_hooks().host_retire)                   \
  X(lg::texevents::texevents_hooks().host_finished)                 \
  X(lg::texevents::texevents_hooks().host_started)                  \
  X(lg::texevents::texevents_hooks().host_upload_buffer)            \
  X(lg::texevents::texevents_hooks().host_name)                     \
  X(lg::texevents::texevents_hooks().host_frame_thread)             \
  X(lg::descriptor::host::host_hooks().device)                      \
  X(lg::descriptor::host::host_hooks().log_video_memory)            \
  X(lg::descriptor::host::host_hooks().card_mapped_buffer)          \
  X(lg::descriptor::host::host_hooks().upload_buffer)               \
  X(lg::descriptor::host::host_hooks().name)                        \
  X(lg::descriptor::host::host_hooks().retire)                      \
  X(lg::descriptor::stage::stage_hooks().host_retire_release)       \
  X(lg::descriptor::stage::stage_hooks().host_reap_now)             \
  X(lg::staging::staging_hooks().host_finished)                     \
  X(lg::staging::staging_hooks().host_upload_buffer)                \
  X(lg::staging::staging_hooks().host_name)                         \
  X(lg::allocators::allocators_hooks().host_device)                 \
  X(lg::allocators::allocators_hooks().host_fail)                   \
  X(lg::barriers::barriers_hooks().host_fail)                       \
  X(lg::poolheap::poolheap_hooks().host_device)                     \
  X(lg::poolheap::poolheap_hooks().host_name)                       \
  X(lg::ownedslab::ownedslab_hooks().host_device)                   \
  X(lg::ownedslab::ownedslab_hooks().host_name)                     \
  X(lg::pipeline::pipeline_hooks().host_device)                     \
  X(lg::pipeline::pipeline_hooks().host_mesh_shaders)               \
  X(lg::pipeline::pipeline_hooks().host_depth_bounds)               \
  X(lg::pipeline::pipeline_hooks().host_name)                       \
  X(lg::pipeline::pipeline_hooks().host_trail)                      \
  X(lg::pipeline::pipeline_hooks().host_private_resident)           \
  X(lg::pipeline::pipeline_hooks().host_is_amd)                     \
  X(lg::pipeline::pipeline_hooks().host_nvidia_driver_version)      \
  X(lg::pipeline::pipeline_hooks().host_is_nvidia_blackwell)        \
  X(lg::list::list_hooks().host_uav_buffer)                         \
  X(lg::list::list_hooks().host_read_back_buffer)                   \
  X(lg::pager::pager_hooks().host_adapter_memory)                   \
  X(lg::hudless::hudless_hooks().host_swap_format)                  \
  X(lg::present::present_hooks().host_upload_buffer)                \
  X(lg::present::present_hooks().host_video_memory_groups)          \
  X(lg::present::present_hooks().host_device)                       \
  X(lg::queue::queue_hooks().host)                                  \
  X(lg::queue::queue_hooks().host_frame_thread)                     \
  X(lg::queue::queue_hooks().host_present)                          \
  X(lg::queue::queue_hooks().resource_host_side)                    \
  X(lg::queue::queue_hooks().resource_host_copy)                    \
  X(lg::shadow::wide_hooks().frame_thread)                          \
  X(lg::host::adapter_calls().exit)                                 \
  X(lg::host::adapter_calls().frame)
// Part j items 27-28 (fill_switch_shadow_hooks): what the modules ask of shadow.rs and regions.rs.
#define SWITCH_ON_SHADOW_REGIONS(X)                                 \
  X(lg::descriptor::host::host_hooks().shadow_found)                \
  X(lg::descriptor::host::host_hooks().shadow_offset)               \
  X(lg::descriptor::host::host_hooks().shadow_gpu)                  \
  X(lg::descriptor::host::host_hooks().shadow_buffer)               \
  X(lg::descriptor::host::host_hooks().shadow_host_shape)           \
  X(lg::descriptor::host::host_hooks().shadow_on_element)           \
  X(lg::descriptor::host::host_hooks().shadow_has_grids)            \
  X(lg::descriptor::host::host_hooks().shadow_view_extent)          \
  X(lg::descriptor::host::host_hooks().shadow_used_again)           \
  X(lg::list::list_hooks().shadow_left)                             \
  X(lg::list::list_hooks().shadow_offset)                           \
  X(lg::list::list_hooks().shadow_buffer)                           \
  X(lg::list::list_hooks().shadow_refresh)                          \
  X(lg::list::list_hooks().shadow_gpu_writes)                       \
  X(lg::list::list_hooks().regions_owned)                           \
  X(lg::list::list_hooks().regions_touches_owned)                   \
  X(lg::list::list_hooks().regions_touches_taken)                   \
  X(lg::list::list_hooks().regions_refused)                         \
  X(lg::resource::resource_hooks().shadow_register)                 \
  X(lg::resource::resource_hooks().shadow_unregister)               \
  X(lg::shadow::lookup_hooks().feed_fill)                           \
  X(lg::shadow::lookup_hooks().pool_hold)                           \
  X(lg::shadow::lookup_hooks().placed_textures)                     \
  X(lg::regions::regions_hooks().owned_copies)                      \
  X(lg::descriptor::stage::stage_hooks().regions_told)              \
  X(lg::descriptor::stage::stage_hooks().regions_graphics_heap)     \
  X(lg::poolheap::poolheap_hooks().regions_pool_range_of)           \
  X(lg::poolheap::poolheap_hooks().regions_pool_placements)         \
  X(lg::poolheap::poolheap_hooks().regions_pool_ranges)             \
  X(lg::poolheap::poolheap_hooks().regions_pool_pages)
// Part j item 29 (fill_switch_module_hooks): what the modules ask of the other ported modules.
#define SWITCH_ON_MODULES(X)                                        \
  X(lg::frame::frame_hooks().reflex_submit_begin)                   \
  X(lg::frame::frame_hooks().slept)                                 \
  X(lg::queue::queue_hooks().reflex_present_begin)                  \
  X(lg::queue::queue_hooks().reflex_present_end)                    \
  X(lg::pipeline::pipeline_hooks().rt_is_positions_slot)            \
  X(lg::pipeline::pipeline_hooks().overlay_show_at_top)             \
  X(lg::pipeline::pipeline_hooks().overlay_hide_top)                \
  X(lg::list::list_hooks().bufobj_destination)                      \
  X(lg::list::list_hooks().bufobj_in_one)                           \
  X(lg::dlssfg::dlssfg_calls().card_times)                          \
  X(lg::dlssfg::dlssfg_calls().zones_begin)                         \
  X(lg::dlssfg::dlssfg_calls().zones_close)                         \
  X(lg::dlssfg::dlssfg_calls().zones_not_sent)                      \
  X(lg::dlssfg::dlssfg_calls().zones_landed)                        \
  X(lg::dlssfg::dlssfg_calls().zones_mark)                          \
  X(lg::tablefill::tablefill_calls().times)                         \
  X(lg::present::present_hooks().hostmem_card)                      \
  X(lg::present::present_hooks().cardmem_target)                    \
  X(lg::sharpen::sharpen_calls().upscaler)                          \
  X(lg::host::show_calls().native_output)                           \
  X(lg::host::show_calls().capture_wanted)                          \
  X(lg::host::show_calls().capture_listed)                          \
  X(lg::host::show_calls().capture_read_back)                       \
  X(lg::host::show_calls().capture_save_read_back)                  \
  X(lg::host::batch_calls().watch_kept)                             \
  X(lg::host::batch_calls().watch_ask_ahead)                        \
  X(lg::host::batch_calls().watch_ask_ahead_done)                   \
  X(lg::host::batch_calls().watch_wrote)                            \
  X(lg::host::batch_calls().watch_ask_once_end)                     \
  X(lg::pix::pix_hooks().capturing)                                 \
  X(lg::pix::pix_hooks().enabled)                                   \
  X(lg::pix::pix_hooks().forward_enabled)                           \
  X(lg::pix::pix_hooks().decode_marker_ptr)                         \
  X(lg::pix::pix_hooks().decode_gpu_marker_ptr)                     \
  X(lg::pix::pix_hooks().log_marker)                                \
  X(lg::pix::pix_hooks().log_timing_marker)                         \
  X(lg::pipeline::pipeline_hooks().pix_capturing)                   \
  X(lg::pager::pager_hooks().texevents_placed_in)
// Each entry switch_on is meant to fill: (its table and name, whether it is set now).
#define SWITCH_ON_OWN(X) SWITCH_ON_HOST_BOUND(X) SWITCH_ON_SHADOW_REGIONS(X) SWITCH_ON_MODULES(X) \
  /* the translator's table */                                                  \
  X(lg::shader_cache::translator_hooks().translate)                             \
  X(lg::shader_cache::translator_hooks().translate_quad_masked)                 \
  X(lg::shader_cache::translator_hooks().build)                                 \
  X(lg::shader_cache::translator_hooks().host_uses_wave32)                      \
  X(lg::shader_cache::translator_hooks().differs_by_diagnostics)                \
  X(lg::shader_cache::translator_hooks().rules_for)                             \
  X(lg::shader_cache::translator_hooks().live_quads_fell_back)                  \
  X(lg::shader_cache::translator_hooks().quad_mask_ps)                          \
  X(lg::shader_cache::translator_hooks().rect_list_gs)                          \
  X(lg::shader_cache::translator_hooks().sites_listed)                          \
  X(lg::descriptor::descriptor_hooks().emit_set_view_heap_limit)                \
  X(lg::descriptor::descriptor_hooks().emit_view_heap_limit)                    \
  X(lg::descriptor::descriptor_hooks().emit_set_view_title_limit)               \
  X(lg::descriptor::descriptor_hooks().emit_view_title_limit)                   \
  X(lg::pipeline::pipeline_hooks().descriptor_probe_view_limit)                 \
  /* the runtime's table */                                                     \
  X(hle::gpu_hooks().kernel_write_begins)                                       \
  X(hle::gpu_hooks().kernel_wrote)                                              \
  X(hle::gpu_hooks().title_memory_reading)                                      \
  X(hle::gpu_hooks().title_memory_read_done)                                    \
  X(hle::gpu_hooks().title_sleep)                                               \
  X(hle::gpu_hooks().alt_enter)                                                 \
  X(hle::gpu_hooks().save_pipeline_cache)                                       \
  X(hle::gpu_hooks().capture_key)                                               \
  X(hle::gpu_hooks().overlay_perf_toggle)                                       \
  X(hle::gpu_hooks().holding_input)                                             \
  X(hle::gpu_hooks().frame_current)                                             \
  X(hle::gpu_hooks().mips_destination)                                          \
  X(hle::gpu_hooks().mips_landed)                                               \
  X(hle::gpu_hooks().mips_dropped)                                              \
  X(hle::gpu_hooks().on_frame_thread)                                           \
  X(hle::gpu_hooks().on_report)                                                 \
  X(hle::gpu_hooks().regions_reserved)                                          \
  X(hle::gpu_hooks().title_memory_remapping)                                    \
  X(hle::gpu_hooks().title_memory_remapping_done)                               \
  X(hle::gpu_hooks().title_memory_remapped)                                     \
  X(hle::gpu_hooks().title_memory_view_again)                                   \
  X(hle::gpu_hooks().title_memory_view)                                         \
  X(hle::gpu_hooks().hdr_display_info)
// One entry of each install()/fill_*() switch_on runs, in its order.
#define SWITCH_ON_INSTALLS(X)                                                   \
  X(lg::object::object_hooks().device)                        /* device */      \
  X(lg::fence::fence_hooks().queue_release_held)              /* queue */       \
  X(lg::queue::queue_hooks().list_cut)                        /* list */        \
  X(lg::list::list_hooks().pipeline_bound)                    /* pipeline */    \
  X(lg::list::list_hooks().barriers_title_transition)         /* barriers */    \
  X(lg::resource::resource_hooks().descriptor_texture_made)   /* descriptor */  \
  X(lg::descriptor::descriptor_hooks().stage_carry)           /* stage */       \
  X(lg::queue::queue_hooks().framewaits_call)                 /* framewaits */  \
  X(lg::heaps::heaps_hooks().heap_of_pieces)                  /* hostmem */     \
  X(lg::mips::mips_hooks().cardmem_figures)                   /* cardmem */     \
  X(lg::resource::resource_hooks().texheap_texture)           /* texheap */     \
  X(lg::resource::resource_hooks().poolheap_texture)          /* poolheap */    \
  X(lg::texevents::texevents_hooks().streamed_alias)          /* streamed */    \
  X(lg::resource::resource_hooks().pager_in_arena)            /* pager */       \
  X(lg::resource::resource_hooks().texevents_object_created)  /* texevents */   \
  X(lg::resource::resource_hooks().mips_object_asked)         /* mips */        \
  X(lg::list::list_hooks().texture_host_written)              /* texture */     \
  X(lg::resource::resource_hooks().formatviews_pair)          /* formatviews */ \
  X(lg::resource::resource_hooks().copyback_buffers_forget)   /* copyback */    \
  X(lg::draw::draw_hooks().title_memory_reading)              /* watch */       \
  X(lg::titleviews::titleviews_calls().views_mapped)          /* titleviews */  \
  X(lg::draw::draw_hooks().safecopy_copy_known)               /* safecopy */    \
  X(lg::shadow::lookup_hooks().owned)                         /* shadow */      \
  X(lg::shadow::shadow_hooks().registering)                   /* wcheap */      \
  X(lg::draw::draw_hooks().pieces_readable_unwritten)         /* pieces */      \
  X(lg::pieces::pieces_calls().sparse_new)                    /* sparse */      \
  X(lg::draw::draw_hooks().tablefill_add)                     /* tablefill */   \
  X(lg::host::host_list_calls().cardzones_own)                /* cardzones */   \
  X(lg::host::batch_calls().at_close_empty)                   /* fillclose */   \
  X(lg::draw::draw_hooks().indirect_bounded)                  /* indirect */    \
  X(lg::pipeline::pipeline_hooks().replace_apply)             /* replace */     \
  X(lg::rt::rt_calls().read_into)                             /* rt's own */    \
  X(lg::bvh::bvh_calls().read_into)                           /* bvh's own */   \
  X(lg::rt::pool_calls().ready)                               /* pool */        \
  X(lg::rt::ready_calls().host_device)                        /* ready */       \
  X(lg::rt::map_calls().first)                                /* map */         \
  X(lg::rt::job_calls().made)                                 /* jobs */        \
  X(lg::rt::record_calls().buffer)                            /* record */      \
  X(lg::bvh::bvh_calls().rt_prebuild)                         /* rt */          \
  X(lg::rt::job_calls().record_jobs)                          /* rt record */   \
  X(lg::draw::draw_hooks().root_argument)                     /* defaults */    \
  X(lg::draw::lists_hooks().list_entry)                       /* entries */     \
  X(lg::list::list_hooks().draw_state_new)                    /* draw */        \
  X(lg::draw::draw_hooks().host_present)                      /* host */        \
  X(lg::shadow::lookup_hooks().shared_buffer)                 /* buffers */     \
  X(lg::shadow::lookup_hooks().host_ram_ok)                   /* clock */       \
  X(lg::shadow::lookup_hooks().read_title)                    /* memory */      \
  X(lg::list::list_hooks().host_list_mark_title)              /* list */        \
  X(lg::host::present_calls().new_list)                       /* lists */       \
  X(lg::draw::draw_hooks().host_list_defer_fill)              /* backs */       \
  X(lg::draw::draw_hooks().host_late)                         /* flights */     \
  X(lg::draw::draw_hooks().host_card_constants)               /* plan */        \
  X(lg::queue::queue_hooks().host_late_signal)                /* settle */      \
  X(lg::host::relay_calls().card_sent)                        /* sends */       \
  X(lg::host::land_calls().relay_land)                        /* relay */       \
  X(lg::host::gone_hooks().attach)                            /* gone */        \
  X(lg::host::host_list_calls().record_twin_copy)             /* planes */      \
  X(lg::present::present_hooks().host_shown_client_size)      /* present */     \
  X(lg::dlss::ngx_calls().host_device)                        /* dlss */        \
  X(lg::sharpen::sharpen_calls().host_device)                 /* sharpen */     \
  X(lg::mvfg::mvfg_calls().env)                               /* mvfg */        \
  X(lg::list::list_hooks().dlssfg_discard_recording)          /* dlssfg */      \
  X(lg::slfg::slfg_calls().env)                               /* slfg */        \
  X(lg::queue::queue_hooks().capture_frame_drew)              /* capture */
// Part j section 3 (h21d): the fills that landed after switch_on.
#define SWITCH_ON_LATER(X)                                                      \
  X(lg::list::list_hooks().query_begin)                       /* query */       \
  X(lg::list::list_hooks().host_list_hold_answers)                              \
  X(lg::draw::draw_hooks().query_drawn)                                         \
  X(lg::draw::draw_hooks().memory_ready)                      /* memory */      \
  X(lg::shadow::lookup_hooks().memory_held)                                     \
  X(lg::descriptor::descriptor_hooks().memory_forget_heap)                      \
  X(lg::hostmem::hostmem_hooks().wcdemand_figures)            /* wcdemand */    \
  X(hle::gpu_hooks().wcdemand_on_demand)                                        \
  X(hle::gpu_hooks().wcdemand_reserved)                                         \
  X(lg::neo::card::card_calls().query)                        /* neo */         \
  X(lg::neo::card::card_calls().host_adapter_luid)                              \
  X(lg::neo::blobs::blobs_calls().set_priority)                                 \
  X(lg::host::create_calls().adapter_found)                   /* adapter */     \
  X(lg::present::present_hooks().dlssfg_running)              /* dlssfg */      \
  X(lg::hudless::hudless_hooks().dlssfg_generated_each)                         \
  X(lg::dlss::ngx_calls().dlssfg_dispatched)                                    \
  X(lg::host::show_calls().dlssfg_present)                                      \
  X(lg::slfg::slfg_calls().for_streamline)
#define SWITCH_ON_ENTRIES(X) SWITCH_ON_OWN(X) SWITCH_ON_INSTALLS(X) SWITCH_ON_LATER(X)

// Whether each entry is set now, in the lists' order.
std::vector<bool> states() {
  std::vector<bool> out;
#define SWITCH_ON_STATE(e) out.push_back((e) != nullptr);
  SWITCH_ON_ENTRIES(SWITCH_ON_STATE)
#undef SWITCH_ON_STATE
  return out;
}
// How many of switch_on's own entries (the translator's and the runtime's) are set.
int own_set() {
  int set = 0;
#define SWITCH_ON_OWN_SET(e)  \
  if ((e) != nullptr) {       \
    ++set;                    \
    std::printf("  %s: set\n", #e); \
  }
  SWITCH_ON_OWN(SWITCH_ON_OWN_SET)
#undef SWITCH_ON_OWN_SET
  return set;
}

// How many entries are set; each one not as `want` says.
int count_set(bool want) {
  int set = 0;
#define SWITCH_ON_COUNT(e)                                                              \
  if ((e) != nullptr) ++set;                                                            \
  if (((e) != nullptr) != want) std::printf("  %s: %s\n", #e, want ? "not set" : "set");
  SWITCH_ON_ENTRIES(SWITCH_ON_COUNT)
#undef SWITCH_ON_COUNT
  return set;
}
int count_all() {
  int n = 0;
#define SWITCH_ON_ONE(e) ++n;
  SWITCH_ON_ENTRIES(SWITCH_ON_ONE)
#undef SWITCH_ON_ONE
  return n;
}

// host.rs's build_name as the C++ layer gives it: the exe's LARP_BUILD_NAME trimmed, else "dev".
std::string_view exe_build_name() {
  std::string_view name = LARP_BUILD_NAME;
  while (!name.empty() && (name.front() == ' ' || name.front() == '\t')) name.remove_prefix(1);
  while (!name.empty() && (name.back() == ' ' || name.back() == '\t')) name.remove_suffix(1);
  return name.empty() ? std::string_view{"dev"} : name;
}

}  // namespace

TEST(switch_on_rust_default_fills_nothing) {
  const std::vector<bool> before = states();
  CK(own_set() == 0);
  CK(_putenv("LARP_GPU=") == 0);  // unset
  CK(!lg::cpp_gpu_selected());
  CK(!lg::switch_on_if_selected());
  for (const char* other : {"LARP_GPU=rust", "LARP_GPU=CPP", "LARP_GPU=c++", "LARP_GPU=cpp "}) {
    CK(_putenv(other) == 0);
    CK(!lg::cpp_gpu_selected());
    CK(!lg::switch_on_if_selected());
  }
  CK(!lg::switched_on());
  CK(own_set() == 0);
  CK(states() == before);
  CK(lg::host::create_calls().build_name() == "dev");  // the real table's, unset
  CK(_putenv("LARP_GPU=") == 0);
}

TEST(switch_on_cpp_fills_every_entry) {
  CK(own_set() == 0);  // a process of its own: nothing filled before
  CK(_putenv("LARP_GPU=cpp") == 0);
  CK(lg::cpp_gpu_selected());
  CK(lg::switch_on_if_selected());
  CK(lg::switched_on());
  CK(count_set(true) == count_all());
  CK(lg::host::create_calls().build_name() == exe_build_name());
  // Left null by design: passrec (diagnostics only).
  CK(hle::gpu_hooks().passrec_key == nullptr && hle::gpu_hooks().passrec_on == nullptr);
  // Two entries switch_null_entries listed without a fallback (h21f): list.rs's host_there() and heapfeed's send.
  CK(lg::list::list_hooks().host != nullptr);
  CK(lg::heapfeed::heapfeed_hooks().host_copy_send != nullptr);

  // Once per process: a second call keeps the tables as they are.
  const lg::shader_cache::TranslatorHooks before = lg::shader_cache::translator_hooks();
  lg::switch_on();
  CK(lg::shader_cache::translator_hooks().translate == before.translate);
  CK(count_set(true) == count_all());

  // The translator answers through the table: a container that is not one is the emit's error, not a crash.
  const auto& t = lg::shader_cache::translator_hooks();
  const std::array<u8, 8> junk{1, 2, 3, 4, 5, 6, 7, 8};
  const auto r = t.translate(std::span<const u8>(junk));
  CK(!r.has_value() && !r.error().empty());
  CK(!t.differs_by_diagnostics(std::span<const u8>(junk)));
  (void)t.live_quads_fell_back();
  std::array<u8, 32> id{}, again{};
  // The first request can also choose the adapter while probing its heap.
  CK(t.build(&id));
  const auto selected = shader::emit::host_vendor();
  CK(t.build(&again));
  CK(shader::emit::host_vendor() == selected);
  CK(id == again && id != std::array<u8, 32>{});
  CK(id == lg::switch_on_detail::build_digest());

  const auto saved = shader::emit::host_vendor();
  using Vendor = shader::emit::HostVendor;
  shader::emit::set_host_vendor(saved == Vendor::Intel ? Vendor::Other : Vendor::Intel);
  CK(t.build(&again) && again != id);
  shader::emit::set_host_vendor(saved);
  CK(t.build(&again) && again == id);

  // The adapter identity may arrive before its wave limits. A failed
  // probe and a confirmed 64-lane device both lower without wave32.
  const u32 old_wave = shader::emit::host_max_wave();
  shader::emit::set_host_vendor(Vendor::Nvidia);
  std::array<u8, 32> unknown{}, narrow{}, wide{};
  shader::emit::set_host_max_wave(0);
  CK(t.build(&unknown));
  shader::emit::set_host_max_wave(32);
  CK(t.build(&narrow));
  shader::emit::set_host_max_wave(64);
  CK(t.build(&wide));
  CK(unknown != narrow && unknown != wide && narrow != wide);
  shader::emit::set_host_max_wave(0);
  CK(t.build(&again) && again == unknown);
  shader::emit::set_host_max_wave(old_wave);
  shader::emit::set_host_vendor(saved);
  CK(t.build(&again) && again == id);

  // descriptor's view limits are emit's now.
  const u32 old_heap = lg::descriptor::view_heap_limit();
  const u32 old_title = lg::descriptor::view_title_limit();
  lg::descriptor::set_view_heap_limit(1234);
  CK(shader::emit::shader::view_heap_limit() == 1234 && lg::descriptor::view_heap_limit() == 1234);
  lg::descriptor::set_view_title_limit(567);
  CK(shader::emit::shader::view_title_limit() == 567 && lg::descriptor::view_title_limit() == 567);
  if (old_heap != 1234 || old_title != 567) {
    CK(t.build(&again) && again != id);
  }
  lg::descriptor::set_view_heap_limit(old_heap);
  lg::descriptor::set_view_title_limit(old_title);
  CK(t.build(&again) && again == id);

  // The runtime's entries answer as the modules do.
  const hle::GpuHooks& h = hle::gpu_hooks();
  CK(h.frame_current() == lg::frame::current());
  CK(h.holding_input() == lg::pipeline::holding_input());
  f32 info[3] = {-1, -1, -1};
  (void)h.hdr_display_info(info);
  // A token for title memory is the title's (no hold), given back unrun.
  const hle::MipDestination d = h.mips_destination(0x10000, 16);
  CK(d.kind == hle::MipDestination::Kind::Title && d.token == 0);
  h.mips_dropped(d);
  CK(_putenv("LARP_GPU=") == 0);
}
