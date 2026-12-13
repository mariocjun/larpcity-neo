cmake_minimum_required(VERSION 3.28)
project(larpcity LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(LARP_TESTS "Build unit tests" ON)

# Inlining (neo): CMake's RelWithDebInfo default, which the step build also passes, is /O2 /Ob1, so the
# compiler inlines only functions declared inline: small accessors (a lock's constructor, an atomic load, a
# vector's size) stay calls on the per-draw paths. /Ob2 lets it inline any function it judges worth it, as
# Release builds do. LARP_INLINE_ANY=OFF keeps the flags as given.
option(LARP_INLINE_ANY "Inline any suitable function in RelWithDebInfo (/Ob2 in place of /Ob1)" ON)
# (applied below, once C is enabled: before enable_language(C) the C flags are still empty, and the REPLACE
# would leave C files with no optimization at all when the flags are not given on the command line)

# Zydis 4.1.1 (MIT, third_party/zydis): x86-64 decoding for the loader
# (relocate, replay, console_insn), in place of iced-x86. Added before our
# warning flags so they do not apply to it.
enable_language(C)
if(MSVC AND LARP_INLINE_ANY)
  foreach(lang CXX C)
    string(REPLACE "/Ob1" "/Ob2" CMAKE_${lang}_FLAGS_RELWITHDEBINFO "${CMAKE_${lang}_FLAGS_RELWITHDEBINFO}")
  endforeach()
endif()
if(MSVC)
  enable_language(ASM_MASM)  # loader/replay_thunk.asm
endif()
set(ZYDIS_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_DOXYGEN OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_MAN OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_SHARED_LIB OFF CACHE BOOL "" FORCE)
set(ZYDIS_FEATURE_ENCODER OFF CACHE BOOL "" FORCE)
set(ZYCORE_BUILD_SHARED_LIB OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/zydis EXCLUDE_FROM_ALL SYSTEM)
# Added before the tree's own flags below, so it is given the release ones here: optimized, no asserts, and no
# path of the build machine in what it builds (its asserts named every source file by its full path).
if(MSVC)
  foreach(t Zydis Zycore)
    target_compile_options(${t} PRIVATE "$<$<NOT:$<CONFIG:Debug>>:/O2>" "/d1trimfile:${PROJECT_SOURCE_DIR}/")
    target_compile_definitions(${t} PRIVATE "$<$<NOT:$<CONFIG:Debug>>:NDEBUG>")
  endforeach()
endif()

# D3D12 Memory Allocator 3.3.0 (MIT, third_party/d3d12ma, as the release's larp-gpu builds it): the heaps of
# gpu/texheap.h. Added before our warning flags, as Zydis; its namespace is renamed so that it links beside the
# Rust layer's own copy of it.
if(WIN32)
  add_library(larp_d3d12ma STATIC third_party/d3d12ma/D3D12MemAlloc.cpp)
  target_include_directories(larp_d3d12ma SYSTEM PUBLIC third_party/d3d12ma)
  target_compile_definitions(larp_d3d12ma PUBLIC D3D12MA=larp_d3d12ma NOMINMAX WIN32_LEAN_AND_MEAN)
  if(MSVC)
    target_compile_options(larp_d3d12ma PRIVATE /w)
  endif()
endif()

if(MSVC)
  # C++ only: MASM (loader/replay_thunk.asm) takes none of these.
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/W4;/WX;/permissive-;/Zc:__cplusplus;/Zc:preprocessor;/utf-8;/EHsc;/GR-;/wd4324>")
  # 4324: padding from alignas, intended
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
  # No path of the build machine in what is built: `__FILE__`, `std::source_location` and `assert` name a file
  # from the tree's root (`src\core\log.cpp`), and the program names its .pdb by file name alone, not by the
  # folder it was linked in. (cmake/RustGpu.cmake does the same for the Rust layer.)
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/d1trimfile:${PROJECT_SOURCE_DIR}/>")
  add_link_options("$<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:/PDBALTPATH:%_PDB%>")
else()
  add_compile_options(-Wall -Wextra -Werror -fno-rtti)
endif()

include(cmake/LarpTarget.cmake)

larp_library(larp_core
  src/core/counters.cpp
  src/core/base.cpp
  src/core/arena.cpp
  src/core/hash.cpp
  src/core/hash_avx2.cpp
  src/core/cpu.cpp
  src/core/crc32.cpp
  src/core/log.cpp
  src/core/perf_log.cpp
  src/core/config.cpp
  src/core/i18n.cpp
  $<IF:$<PLATFORM_ID:Windows>,src/core/platform_win.cpp,src/core/platform_posix.cpp>)

# The BCPack table file becomes a C array (larp_bcpack_tables).
set(LARP_BCPACK_BIN ${PROJECT_SOURCE_DIR}/src/formats/bcpack_tables.bin)
set(LARP_BCPACK_CPP ${CMAKE_BINARY_DIR}/gen/bcpack_tables.cpp)
add_custom_command(OUTPUT ${LARP_BCPACK_CPP}
  COMMAND ${CMAKE_COMMAND} -DIN=${LARP_BCPACK_BIN} -DOUT=${LARP_BCPACK_CPP} -DNAME=larp_bcpack_tables
          -P ${PROJECT_SOURCE_DIR}/cmake/Embed.cmake
  DEPENDS ${LARP_BCPACK_BIN} ${PROJECT_SOURCE_DIR}/cmake/Embed.cmake)

larp_library(larp_formats
  src/formats/deflate.cpp
  src/formats/bcpack.cpp
  src/formats/xma.cpp
  src/formats/texture.cpp
  src/formats/gfx.cpp
  ${LARP_BCPACK_CPP})
target_link_libraries(larp_formats PUBLIC larp_core)
# Issue #28: MSVC 19.50 and later (Visual Studio 18) at /O2 build a deflate.cpp that cannot decode
# fixed-Huffman blocks (the empty fixed block and the fixed "aaaaa" stream are refused). Its SSA optimizer
# off for this one file makes it right; `larp run` checks the decoder at its start either way (run.cpp).
if(MSVC AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 19.50)
  set_source_files_properties(src/formats/deflate.cpp TARGET_DIRECTORY larp_formats PROPERTIES
    COMPILE_OPTIONS "/d2SSAOptimizer-")
endif()

# The tree this binary was built from, for `ensure_outside_repo`'s first rule (a developer's cache folder below
# the tree). Not in a test release (-DNEO_RELEASE=ON): the path of the build machine does not go into a
# published program, and the second rule (a `.larp-root` in any folder above) still holds there.
if(NOT NEO_RELEASE)
  target_compile_definitions(larp_core PRIVATE LARP_SOURCE_ROOT="${PROJECT_SOURCE_DIR}")
endif()

larp_library(larp_pe
  src/pe/image.cpp)
target_link_libraries(larp_pe PUBLIC larp_core)

larp_library(larp_game
  src/game/sgd5.cpp
  src/game/hooks.cpp
  src/game/mips.cpp
  src/game/subrender.cpp
  src/game/settings.cpp
  src/game/prompts.cpp
  $<$<PLATFORM_ID:Windows>:src/game/prompts_font_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/game/prompts_hook_win.cpp>
  src/game/debug.cpp)
target_link_libraries(larp_game PUBLIC larp_formats $<$<PLATFORM_ID:Windows>:gdi32>)

# larp-pipeline: content-addressed conversion cache.
larp_library(larp_pipeline
  src/pipeline/cache.cpp
)
target_link_libraries(larp_pipeline PUBLIC larp_core)

larp_library(larp_loader
  src/loader/image/prepare.cpp
  src/loader/console_insn.cpp
  src/loader/relocate.cpp
  $<$<PLATFORM_ID:Windows>:src/loader/relocate_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/loader/tls_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/loader/detour_win.cpp>
  src/loader/hooks.cpp
  $<$<PLATFORM_ID:Windows>:src/loader/thunks_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/loader/crash_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/loader/crash_report_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/loader/stacks_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/loader/image_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/loader/threads_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/loader/after_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/loader/callhook_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/loader/replay_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/loader/replay_thunk.asm>
  $<$<PLATFORM_ID:Windows>:src/loader/tls_watch_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/loader/console_insn_win.cpp>)
target_link_libraries(larp_loader PUBLIC larp_pe PRIVATE Zydis $<$<PLATFORM_ID:Windows>:ntdll>)

# larp-gpu: the graphics layer (pure parts so far).
larp_library(larp_gpu
  src/gpu/primitive.cpp
  src/gpu/sampler.cpp
  src/gpu/frame.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/object_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/dxgi_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/root_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/device_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/fence_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/signature_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/resource_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/heaps_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/residency_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/perf_flags_win.cpp>
  # skinstat.rs: the peds' sun-tan textures.
  $<$<PLATFORM_ID:Windows>:src/gpu/skinstat_win.cpp>
  src/gpu/pix.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/queue_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/list_win.cpp>
  src/gpu/query.cpp
  src/gpu/formats.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/descriptor_record_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/descriptor_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/descriptor_host_win.cpp>)
target_link_libraries(larp_gpu PUBLIC larp_core larp_formats)
# pipeline.rs and pipeline/*.rs, shader_cache.rs: pipelines, their lists and blobs on disk, the workers.
target_sources(larp_gpu PRIVATE src/gpu/shader_cache.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/pipeline_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/pipeline_state_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/pipeline_created_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/pipeline_blobs_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/pso_pack_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/pipeline_translate_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/pipeline_host_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/pipeline_make_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/pipeline_samplers_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/pipeline_manifest_win.cpp>)
target_link_libraries(larp_gpu PUBLIC larp_shader larp_pipeline)
# The leaves the release added and what is ported after them (design/PROGRESS.md rows 17t on).
target_sources(larp_gpu PRIVATE src/gpu/output_mode.cpp src/gpu/dof.cpp src/gpu/submitzones.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/hdr_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/hud_layout_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/tdr_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/nvapi_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/ownedslab_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/barriers_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/hudless_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/descriptor_stage_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/texevents_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/texevents_registry_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/texevents_objects_win.cpp>
  src/gpu/shadow.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/mips_win.cpp>
  src/gpu/regions.cpp src/gpu/bufobj.cpp src/gpu/shadow_table.cpp src/gpu/shadow_copy.cpp
  src/gpu/shadow_lookup.cpp)

# larp-gpu's draw.rs (design/PROGRESS.md row 17zo on), in steps.
# fsr.rs (gpu-mods-b fsr-1): FSR and DittoSR in place of the title's FidelityFX upscaler.
target_sources(larp_gpu PRIVATE src/gpu/fsr.cpp)
# fsrfg.rs (gpu-mods-b fsrfg, frame generation f4): FSR's and DittoSR's frame generation contexts.
target_sources(larp_gpu PRIVATE src/gpu/fsrfg.cpp)
# dlss.rs part 1 (gpu-mods-b dlss-1): which upscaler answers the title's, and its texts.
target_sources(larp_gpu PRIVATE src/gpu/dlss.cpp)
# dlss.rs part 2 (gpu-mods-b dlss-2): NGX and the title's FidelityFX contexts answered by DLSS or FSR.
target_sources(larp_gpu PRIVATE src/gpu/dlss_ngx.cpp $<$<PLATFORM_ID:Windows>:src/gpu/dlss_install.cpp>)
# sharpen.rs part 1 (gpu-mods-b sharpen-1): the strength, NIS's constants and source (third_party/nis), the status.
target_sources(larp_gpu PRIVATE src/gpu/sharpen.cpp src/gpu/sharpen_nis.cpp)
# sharpen.rs part 2 (gpu-mods-b sharpen-2): the NIS pass on DLSS's picture (Pass, usable, record), install().
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/sharpen_pass.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/sharpen_win.cpp>)
# mvfg.rs (gpu-mods-b mvfg, frame generation f5): the layer's own frame generation (mvfg.hlsl embedded).
target_sources(larp_gpu PRIVATE src/gpu/mvfg_hlsl.cpp $<$<PLATFORM_ID:Windows>:src/gpu/mvfg.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/mvfg_win.cpp>)
# slfg.rs part 1 (gpu-mods-b slfg1, frame generation f6a): Streamline's load, slInit and the device hand-over.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/slfg.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/slfg_win.cpp>)
# The C++ GPU layer behind the runtime (host-21, gpu-mods-c-h21a): its GpuEntry and the runtime's callbacks; larp
# calls it only when built with LARP_CPP_GPU and started with LARP_GPU=cpp (cmake/RustGpu.cmake).
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/switch_entry_win.cpp>)
# The C++ GPU layer's switch-on (gpu-mods-b-sw): part a's install order, the translator's table, the runtime's;
# called only with LARP_GPU=cpp (nothing in the app calls it yet: host-21).
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/switch_on_win.cpp>)
# SWITCH-ON part j section 4 (gpu-mods-b sw2*): the entries the modules leave for host-21, filled by switch_on.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/switch_hooks_win.cpp>)
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/switch_shadow_hooks_win.cpp>)
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/switch_create_hooks_win.cpp>)
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/switch_module_hooks_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/pix_module.cpp $<$<PLATFORM_ID:Windows>:src/gpu/pix_module_win.cpp>)
# tablefill.rs (gpu-mods-b tablefill).
target_sources(larp_gpu PRIVATE src/gpu/tablefill.cpp $<$<PLATFORM_ID:Windows>:src/gpu/tablefill_install.cpp>)
# sparse.rs (gpu-mods-b sparse-1).
target_sources(larp_gpu PRIVATE src/gpu/sparse.cpp)
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/sparse_win.cpp>)
# titleviews.rs (gpu-mods-b titleviews).
target_sources(larp_gpu PRIVATE src/gpu/titleviews.cpp $<$<PLATFORM_ID:Windows>:src/gpu/titleviews_win.cpp>)
# watch.rs (gpu-mods-b watch-1).
target_sources(larp_gpu PRIVATE src/gpu/watch.cpp)
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/watch_win.cpp>)
# pieces.rs (gpu-mods-b pieces-1).
target_sources(larp_gpu PRIVATE src/gpu/pieces.cpp)
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/pieces_install.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/draw.cpp src/gpu/draw_copies.cpp src/gpu/draw_set.cpp src/gpu/draw_prep.cpp src/gpu/draw_ready.cpp $<$<PLATFORM_ID:Windows>:src/gpu/draw_lists.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/draw_tables.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/draw_entries.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/draw_heap.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/draw_roots.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/draw_bind.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/draw_dispatch.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/draw_draw.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/draw_rects.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/draw_indirect.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/draw_install.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/draw_win.cpp>)

# larp-gpu's host.rs (design/PROGRESS.md, the gpu-host rows), in steps.
target_sources(larp_gpu PRIVATE src/gpu/host_copies.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_pure.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_clock.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_retire.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_retire_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_report.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_report_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_device.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_device_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_adapter.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_adapter_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_answers.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_buffers.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_buffers_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_shared.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_card.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_hooks.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_memory.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_memory_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_list.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_list_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_list_hooks.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_scratch.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_scratch_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_defer.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_defer_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_batch.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_touch.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_flights.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_plan.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_backs.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_backs_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_settle.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_cardwork.cpp src/gpu/host_cardwork_hlsl.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/host_cardwork_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_relay.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_relay_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_relayback.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_relayback_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_relayland.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_relayland_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_order.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_order_win.cpp>)
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/async_lane_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_execute.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_execute_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/pix_events.cpp src/gpu/host_pix.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_pix_win.cpp>)
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/host_removal.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/host_removal_win.cpp>)
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/host_submit.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/host_submit_win.cpp>)
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/host_wire_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_late.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_land.cpp)
target_sources(larp_gpu PRIVATE src/gpu/host_lists.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/host_lists_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_sends.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/host_sends_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/scatter_win.cpp>)
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/i18n_wiring_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/meter_wiring.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/meter_wiring_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/halves.cpp src/gpu/rootsize.cpp src/gpu/byteviews.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/byteviews_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/made.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/made_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/stall.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/stall_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/wcdemand.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/wcdemand_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/query_record.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/query_record_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/memory.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/memory_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_texsends.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/host_texsends_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_meter.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_meter_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_planes.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_planes_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_present.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_present_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_show.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_show_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_window.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_window_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/host_gone.cpp $<$<PLATFORM_ID:Windows>:src/gpu/host_gone_win.cpp>)

# larp-gpu's queues.rs and slotfree.rs (gpu-mods-c), in steps.
target_sources(larp_gpu PRIVATE src/gpu/queues.cpp src/gpu/slotfree.cpp $<$<PLATFORM_ID:Windows>:src/gpu/slotfree_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/cardzones.cpp src/gpu/cardzones_list.cpp src/gpu/cardzones_install.cpp $<$<PLATFORM_ID:Windows>:src/gpu/cardzones_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/copyback_buffers.cpp $<$<PLATFORM_ID:Windows>:src/gpu/copyback_buffers_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/copyback_readbacks.cpp $<$<PLATFORM_ID:Windows>:src/gpu/copyback_readbacks_win.cpp>)
target_sources(larp_gpu PRIVATE src/gpu/copyback.cpp $<$<PLATFORM_ID:Windows>:src/gpu/copyback_win.cpp>)
# dlssfg.rs part 1 (gpu-mods-c f1): frame generation's pure side.
target_sources(larp_gpu PRIVATE src/gpu/dlssfg.cpp $<$<PLATFORM_ID:Windows>:src/gpu/dlssfg_win.cpp>)
# dlssfg.rs part 2 (gpu-mods-c f2): the frame's inputs.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/dlssfg_inputs.cpp>)
# dlssfg.rs part 3a (gpu-mods-c f3a): prepare, each generator asked whether it is there.
target_sources(larp_gpu PRIVATE src/gpu/dlssfg_prepare.cpp)
# dlssfg.rs part 3b (gpu-mods-c f3b): the generators' features, their making and NGX's evaluation.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/dlssfg_feature.cpp>)
# dlssfg.rs part 3c (gpu-mods-c f3c): the presenting side.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/dlssfg_presenting.cpp>)
# dlssfg.rs part 3d1 (gpu-mods-c f3d1): the switch, before_resize and the pacer.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/dlssfg_switch.cpp>)
# dlssfg.rs's install() (gpu-mods-c f7): the entries into frame generation.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/dlssfg_install.cpp>)
# dlssfg.rs part 3e (gpu-mods-c f3e, with Neo patch 0110): the frame given to Streamline.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/dlssfg_streamline.cpp>)
# dlssfg.rs part 3d2 (gpu-mods-c f3d2): the title's present.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/dlssfg_present.cpp>)
# indirect.rs (gpu-mods-a-1): the argument clamp.
target_sources(larp_gpu PRIVATE src/gpu/indirect.cpp $<$<PLATFORM_ID:Windows>:src/gpu/indirect_win.cpp>)
# safecopy.rs (gpu-mods-a-2): reads of title memory in place.
target_sources(larp_gpu PRIVATE src/gpu/safecopy.cpp $<$<PLATFORM_ID:Windows>:src/gpu/safecopy_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/safecopy_read.asm>)
# texture.rs (gpu-mods-a-3): what the host writes into the title's textures, and whether title memory is there.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/texture_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/texture_alias.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/texture_alias_win.cpp>)
# fillclose.rs (gpu-mods-a-5): fills of table constant views done at the list's close.
target_sources(larp_gpu PRIVATE src/gpu/fillclose.cpp)
# formatviews.rs (gpu-mods-a-6): views of a texture in another format.
target_sources(larp_gpu PRIVATE src/gpu/formatviews.cpp $<$<PLATFORM_ID:Windows>:src/gpu/formatviews_win.cpp>)
# shader_replace.rs (gpu-mods-d-1): the replacements' declarations (.views, .interface, keys, texts).
target_sources(larp_gpu PRIVATE src/gpu/shader_replace.cpp $<$<PLATFORM_ID:Windows>:src/gpu/shader_replace_win.cpp>)
# shader_replace.rs's folder (gpu-mods-d-2): paths, reading and checks, identity, open.
target_sources(larp_gpu PRIVATE src/gpu/shader_replace_folder.cpp)
# shader_replace.rs's use of it (gpu-mods-d-3): apply, without_translation, install().
target_sources(larp_gpu PRIVATE src/gpu/shader_replace_apply.cpp)
# wcheap.rs (gpu-mods-d-4): the title's write-combined heap, taken buffers, install().
target_sources(larp_gpu PRIVATE src/gpu/wcheap.cpp)
# capture.rs (gpu-mods-d-5): presented frames saved as PNG files, install().
target_sources(larp_gpu PRIVATE src/gpu/capture.cpp $<$<PLATFORM_ID:Windows>:src/gpu/capture_win.cpp>)
# bvh.rs (gpu-mods-a-7): the console's ray-tracing structure builder at its API boundary.
target_sources(larp_gpu PRIVATE src/gpu/bvh.cpp $<$<PLATFORM_ID:Windows>:src/gpu/bvh_win.cpp>)
# rt.rs (gpu-mods-a-8..): host ray-tracing structures in place of the console's; rt-2, the description side.
target_sources(larp_gpu PRIVATE src/gpu/rt.cpp $<$<PLATFORM_ID:Windows>:src/gpu/rt_win.cpp>)
# rt-3: the positions' pool, the prebuilt structures' slabs, the title's structure memory's blocks.
target_sources(larp_gpu PRIVATE src/gpu/rt_memory.cpp $<$<PLATFORM_ID:Windows>:src/gpu/rt_memory_win.cpp>)
# rt-4: Ready (made once), the pool's passes, the empty top level, buffers and our passes' HLSL.
target_sources(larp_gpu PRIVATE src/gpu/rt_ready.cpp src/gpu/rt_ready_hlsl.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/rt_ready_win.cpp>)
# rt-5a: the map of host structures, the post-build slots, the bottom levels alive and the records' ends.
target_sources(larp_gpu PRIVATE src/gpu/rt_map.cpp $<$<PLATFORM_ID:Windows>:src/gpu/rt_map_win.cpp>)
# rt-5b: structure views bound, the view-heap slots shown and remade, the per-program counts.
target_sources(larp_gpu PRIVATE src/gpu/rt_show.cpp $<$<PLATFORM_ID:Windows>:src/gpu/rt_show_win.cpp>)
# rt-6: the builder's build, rehydrate and copy calls answered by host structures (the jobs).
target_sources(larp_gpu PRIVATE src/gpu/rt_jobs.cpp $<$<PLATFORM_ID:Windows>:src/gpu/rt_jobs_win.cpp>)
# rt-7: a call's host structure builds recorded on the title's list (record_jobs, instance arrays, sizes).
target_sources(larp_gpu PRIVATE src/gpu/rt_record.cpp $<$<PLATFORM_ID:Windows>:src/gpu/rt_record_win.cpp>)

# LarpCity Neo's patches common/0002 and 0003 (gpu-mods-a-cm): neo.rs's switches, neo/card.rs, neo/advisor.rs.
target_sources(larp_gpu PRIVATE src/gpu/neo.cpp src/gpu/neo_card.cpp src/gpu/neo_advisor.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/neo_card_win.cpp>)

# LarpCity Neo's patch common/0005 (gpu-mods-a-n5): neo/blobs.rs, the pipeline blobs' writer keeps up.
target_sources(larp_gpu PRIVATE src/gpu/neo_blobs.cpp $<$<PLATFORM_ID:Windows>:src/gpu/neo_blobs_win.cpp>)

# larp-gpu's memory-management cluster (design/PROGRESS.md rows 17zc on): hostmem.rs, cardmem.rs and texheap.rs.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/hostmem_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/cardmem_win.cpp> $<$<PLATFORM_ID:Windows>:src/gpu/texheap_win.cpp>)
if(WIN32)
  target_link_libraries(larp_gpu PRIVATE larp_d3d12ma)
endif()

# The frame-presentation modules (mfg, framewaits, planes, the overlay, reflex, the upscalers, the frame generators).
target_sources(larp_gpu PRIVATE src/gpu/mfg.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/mfg_win.cpp>
  src/gpu/present_hooks.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/framewaits_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/planes_win.cpp>
  src/gpu/overlay.cpp
  $<$<PLATFORM_ID:Windows>:src/gpu/overlay_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/overlay_font_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/overlay_perf_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/reflex_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/ffx_win.cpp>
  )  # larp_gpu: presentation
# The overlay's text beyond its own font and the small performance panel are drawn with GDI; F9 is polled.
target_link_libraries(larp_gpu PUBLIC $<$<PLATFORM_ID:Windows>:gdi32> $<$<PLATFORM_ID:Windows>:user32>)

# finals.rs and streamed.rs.
target_sources(larp_gpu PRIVATE src/gpu/finals.cpp $<$<PLATFORM_ID:Windows>:src/gpu/streamed_win.cpp>)

# pager.rs.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/pager_win.cpp>)
target_link_libraries(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:synchronization>)

# allocators.rs and poolheap.rs.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/allocators_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/poolheap_win.cpp>)

# staging.rs and heapfeed.rs.
target_sources(larp_gpu PRIVATE $<$<PLATFORM_ID:Windows>:src/gpu/staging_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/gpu/heapfeed_win.cpp>)

# larp-shader: the console shader translator (the GFX10 decoder so far).
larp_library(larp_shader
  src/shader/gfx10.cpp
  src/shader/gfx10_fields.cpp
  src/shader/gfx10_sp3.cpp
  src/shader/dxbc.cpp
  src/shader/native.cpp
  src/shader/spill.cpp
  src/shader/ir.cpp
  src/shader/structure.cpp
  src/shader/resource.cpp
  src/shader/emit/bitcode.cpp
  src/shader/emit/pairs.cpp
  src/shader/emit/container.cpp
  src/shader/emit/validator_win.cpp)
target_link_libraries(larp_shader PUBLIC larp_core larp_formats)
# larp-shader emit/wave.rs, counted.rs and threading.rs.
target_sources(larp_shader PRIVATE src/shader/emit/wave.cpp src/shader/emit/counted.cpp src/shader/emit/threading.cpp)
# larp-shader emit/by_hash.rs with its tables, emit/sites.rs (the table and the synthetic instructions) and the
# switches of emit/mod.rs and lower.rs around them.
target_sources(larp_shader PRIVATE src/shader/emit/by_hash.cpp src/shader/emit/sites.cpp src/shader/emit/sites_plan.cpp
  src/shader/emit/emit.cpp)
# by_hash::rules_for's scoped sources (Neo patches upstream/0107 and 0108): the BLAKE3 of each of the eight Rust
# source texts the Rust keys a program's translation on when their subsystem applies to it (lib.rs SCOPED_*), made
# by a host tool from the patched release's copies of them (third_party/larp-scoped: blobs of the release with
# patches/rust/series.release, kept LF by its .gitattributes) into gen/larp/shader/emit/scoped_digests.h, so a C++
# and a Rust build key a translation alike. The order is by_hash.h's `Scoped`.
add_executable(larp_scoped_digests tools/scoped_digests.cpp)
target_link_libraries(larp_scoped_digests PRIVATE larp_core)
set(LARP_SCOPED_ROOT ${PROJECT_SOURCE_DIR}/third_party/larp-scoped/crates/larp-shader/src)
set(LARP_SCOPED_FILES emit/rayquery.rs emit/sites/plan.rs emit/alike.rs emit/own_bits.rs emit/bitcode/pairs.rs
  emit/intersect.rs emit/lower/perm.rs emit/counted.rs)
list(TRANSFORM LARP_SCOPED_FILES PREPEND ${LARP_SCOPED_ROOT}/ OUTPUT_VARIABLE LARP_SCOPED_PATHS)
add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/gen/larp/shader/emit/scoped_digests.h
  COMMAND larp_scoped_digests ${CMAKE_BINARY_DIR}/gen/larp/shader/emit/scoped_digests.h ${LARP_SCOPED_ROOT}
          ${LARP_SCOPED_FILES}
  DEPENDS larp_scoped_digests ${LARP_SCOPED_PATHS})
target_sources(larp_shader PRIVATE ${CMAKE_BINARY_DIR}/gen/larp/shader/emit/scoped_digests.h)
target_include_directories(larp_shader PRIVATE ${CMAKE_BINARY_DIR}/gen)
# shader::sources(): the library's own sources but the tables of the rules by hash (lib.rs `sources`).
file(GLOB_RECURSE LARP_SHADER_SOURCES RELATIVE ${PROJECT_SOURCE_DIR} CONFIGURE_DEPENDS
  src/shader/*.cpp src/shader/*.h src/shader/*.inc include/larp/shader/*.h)
list(REMOVE_ITEM LARP_SHADER_SOURCES src/shader/emit/by_hash_tables.inc src/shader/emit/sites_table.inc)
list(SORT LARP_SHADER_SOURCES)
list(JOIN LARP_SHADER_SOURCES "\n" LARP_SHADER_SOURCE_LINES)
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/gen/shader_sources.txt CONTENT "${LARP_SHADER_SOURCE_LINES}\n" @ONLY)
list(TRANSFORM LARP_SHADER_SOURCES PREPEND ${PROJECT_SOURCE_DIR}/ OUTPUT_VARIABLE LARP_SHADER_SOURCE_PATHS)
add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/gen/shader_sources.cpp
  COMMAND ${CMAKE_COMMAND} -DROOT=${PROJECT_SOURCE_DIR} -DLIST=${CMAKE_BINARY_DIR}/gen/shader_sources.txt
          -DOUT=${CMAKE_BINARY_DIR}/gen/shader_sources.cpp -P ${PROJECT_SOURCE_DIR}/cmake/ShaderSources.cmake
  DEPENDS ${LARP_SHADER_SOURCE_PATHS} ${CMAKE_BINARY_DIR}/gen/shader_sources.txt
          ${PROJECT_SOURCE_DIR}/cmake/ShaderSources.cmake)
target_sources(larp_shader PRIVATE ${CMAKE_BINARY_DIR}/gen/shader_sources.cpp)
# The lowering and the translate driver: larp-shader io.rs, emit/shader.rs, bitcode/opt.rs, made.rs, alike.rs,
# own_bits.rs, rect.rs, host.rs's stub shaders, emit/lower.rs with its submodules (the lower_*.cpp files, in the
# Rust's order), and the driver of emit/mod.rs (translate.cpp).
target_sources(larp_shader PRIVATE src/shader/io.cpp src/shader/emit/shader.cpp src/shader/emit/opt.cpp
  src/shader/emit/made.cpp src/shader/emit/alike.cpp src/shader/emit/own_bits.cpp src/shader/emit/rect.cpp
  src/shader/emit/host_stubs.cpp src/shader/emit/translate.cpp
  src/shader/emit/lower_free_a.cpp src/shader/emit/lower_free_b.cpp src/shader/emit/lower_free_c.cpp
  src/shader/emit/lower_run_a.cpp src/shader/emit/lower_run_b.cpp src/shader/emit/lower_run_c.cpp
  src/shader/emit/lower_values_a.cpp src/shader/emit/lower_values_b.cpp
  src/shader/emit/lower_inst_a.cpp src/shader/emit/lower_inst_b.cpp src/shader/emit/lower_inst_c.cpp
  src/shader/emit/lower_valu_a.cpp src/shader/emit/lower_valu_b.cpp src/shader/emit/lower_valu_c.cpp
  src/shader/emit/lower_valu_d.cpp
  src/shader/emit/lower_io_a.cpp src/shader/emit/lower_io_b.cpp src/shader/emit/lower_io_c.cpp
  src/shader/emit/lower_rayquery.cpp src/shader/emit/lower_intersect.cpp src/shader/emit/lower_halves.cpp
  src/shader/emit/lower_perm.cpp)

# larp-hle: the console system API.
larp_library(larp_hle
  src/hle/gpu_hooks.cpp
  src/hle/registry.cpp
  $<$<PLATFORM_ID:Windows>:src/hle/host_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/runtime_win.cpp>
  src/hle/resolver.cpp
  src/hle/pending.cpp
  src/hle/modules/all.cpp
  $<$<PLATFORM_ID:Windows>:src/hle/modules/kernel_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/files_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/placement_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/waits_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/gameinput_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/gameinput/sdl_win.cpp>
  src/hle/modules/gameinput/script.cpp
  $<$<PLATFORM_ID:Windows>:src/hle/modules/dstorage_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/dstorage/store_win.cpp>
  src/hle/modules/gameinput/stats.cpp
  $<$<PLATFORM_ID:Windows>:src/hle/modules/gameinput/mouse_win.cpp>
  src/hle/modules/gameinput/controls.cpp
  src/hle/modules/gameinput/actions.cpp
  src/hle/modules/gameinput/bound_keys.cpp
  $<$<PLATFORM_ID:Windows>:src/hle/mapmouse_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/mousehook_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/vehicle_win.cpp>
  src/hle/inputnames.cpp
  $<$<PLATFORM_ID:Windows>:src/hle/modules/media_win.cpp>
  src/hle/rainrange.cpp
  src/hle/settings_file.cpp
  src/hle/settings_menu.cpp
  $<$<PLATFORM_ID:Windows>:src/hle/modules/net_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/dsp_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/audio_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/xsystem_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/xgame_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/lifecycle_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/storage_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/display_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/xgamesave_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/xstore_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/xgameruntime_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/xasync_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/xuser_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/xgameui_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/xpackage_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/xnetworking_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/speech_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/xmem_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/d3d12x_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/xg_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/modules/apu_win.cpp>
  $<$<PLATFORM_ID:Windows>:src/hle/settings_win.cpp>
)
target_link_libraries(larp_hle PUBLIC larp_loader larp_pe larp_core larp_game larp_formats)

# Keep the editable profile and the fallback embedded in the binary identical.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/config/controls.ini")
file(READ "${PROJECT_SOURCE_DIR}/config/controls.ini" LARP_NEO_CONTROLS)
file(CONFIGURE OUTPUT "${PROJECT_BINARY_DIR}/generated/neo_controls.inc"
     CONTENT [=[R"NEO_INI(@LARP_NEO_CONTROLS@)NEO_INI"]=] @ONLY)
target_include_directories(larp_hle PRIVATE "${PROJECT_BINARY_DIR}/generated")

# larp: the command-line front end (`run`, `config`). apps/larp/gpu.cpp is the
# one place the GPU layer behind the runtime is chosen.
if(WIN32)
  add_executable(larp apps/larp/main.cpp apps/larp/cli.cpp apps/larp/run.cpp apps/larp/gpu.cpp)
  target_link_libraries(larp PRIVATE larp_hle larp_gpu larp_loader larp_game larp_core)
  # The title hooks of hooks.rs, pieces.rs and copyback.rs (apps/larp/hooks.h).
  target_sources(larp PRIVATE apps/larp/hooks.cpp apps/larp/pieces.cpp apps/larp/copyback.cpp)
  # The Opus decoder, the layer's options, the upscaler's and the ray-tracing builder's import hooks.
  target_sources(larp PRIVATE apps/larp/imports.cpp)
  # What the settings menu over the game takes from the program (F10).
  target_sources(larp PRIVATE apps/larp/menu_host.cpp)
  # `larp inspect` (inspect.rs) and `larp translate` (translate.rs).
  target_sources(larp PRIVATE apps/larp/inspect.cpp apps/larp/translate_cmd.cpp)
  # The title hooks of mips.rs, subrender.rs and heap_events.rs.
  target_sources(larp PRIVATE apps/larp/mips.cpp apps/larp/mips_layer_rust.cpp apps/larp/subrender.cpp
    apps/larp/subrender_thunks.asm apps/larp/heap_events.cpp)
  # Keyboard key caps for the title's button prompts (LARP_PROMPTS): the style's choice and the hook's placing.
  target_sources(larp PRIVATE apps/larp/prompts.cpp apps/larp/prompts_style.cpp)
  # What `larp run` reads and decides before the title's image is touched (run.rs, main.rs).
  target_sources(larp PRIVATE apps/larp/start.cpp)
  # `larp nv-profile` (nvprofile.rs).
  target_sources(larp PRIVATE apps/larp/nvprofile.cpp)
  # `larp zip-logs` (ziplogs.rs).
  target_sources(larp PRIVATE apps/larp/ziplogs.cpp)
  target_link_libraries(larp PRIVATE setupapi)
  # The build's name in the log's `larp build` line (the Rust's LARP_BUILD): -DLARP_BUILD=<name>, else
  # `cpp-<commit>` of the checkout when it was configured (build.ps1 configures at every build), else `dev`.
  # A release also names itself for people: its title ("Test 2") comes after the edition's name in the window
  # title, and its name (neo-t2) is handed to the Rust layer's build too (cmake/RustGpu.cmake), so its caption
  # and its log line carry the same name. The commit is in the log's first line either way.
  #
  # The test release's number is NEO_TEST, the one place it is written: -DNEO_RELEASE=ON names the build
  # `neo-t<NEO_TEST>` with the title `Test <NEO_TEST>`, and Test N is -DNEO_TEST=N (or the default below)
  # with no other edit. LARP_BUILD and LARP_BUILD_TITLE, when given, are taken instead.
  set(NEO_TEST "2" CACHE STRING "The number of LarpCity Neo's test release (Test N, neo-tN)")
  option(NEO_RELEASE "Name this build as the test release NEO_TEST: neo-t<N>, \"Test <N>\"" OFF)
  set(LARP_BUILD "" CACHE STRING "The build's name in the log")
  set(LARP_BUILD_TITLE "" CACHE STRING "A release's name in the window title, after the edition's (ASCII)")
  if(NOT NEO_TEST MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR "NEO_TEST: `${NEO_TEST}` is not a test release's number")
  endif()
  # The names in effect (also read by cmake/RustGpu.cmake).
  set(LARP_BUILD_IN_EFFECT "${LARP_BUILD}")
  set(LARP_BUILD_TITLE_IN_EFFECT "${LARP_BUILD_TITLE}")
  if(NEO_RELEASE)
    if(LARP_BUILD_IN_EFFECT STREQUAL "")
      set(LARP_BUILD_IN_EFFECT "neo-t${NEO_TEST}")
    endif()
    if(LARP_BUILD_TITLE_IN_EFFECT STREQUAL "")
      set(LARP_BUILD_TITLE_IN_EFFECT "Test ${NEO_TEST}")
    endif()
  endif()
  execute_process(COMMAND git -C "${PROJECT_SOURCE_DIR}" rev-parse --short HEAD
    OUTPUT_VARIABLE larp_commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE larp_commit_rc)
  if(NOT larp_commit_rc EQUAL 0 OR larp_commit STREQUAL "")
    set(larp_commit "unknown")
  endif()
  set(larp_build_name "${LARP_BUILD_IN_EFFECT}")
  if(larp_build_name STREQUAL "")
    if(larp_commit STREQUAL "unknown")
      set(larp_build_name "dev")
    else()
      set(larp_build_name "cpp-${larp_commit}")
    endif()
  endif()
  file(CONFIGURE OUTPUT "${PROJECT_BINARY_DIR}/generated/larp_build_name.h"
    CONTENT "#define LARP_BUILD_NAME \"@larp_build_name@\"
#define LARP_BUILD_COMMIT \"@larp_commit@\"
#define LARP_BUILD_TITLE \"@LARP_BUILD_TITLE_IN_EFFECT@\"
" @ONLY)
  target_include_directories(larp PRIVATE "${PROJECT_BINARY_DIR}/generated")
  # The C++ layer's CreateCalls::build_name is the exe's LARP_BUILD_NAME (switch_hooks_win.cpp, gpu-mods-b sw2a).
  set_source_files_properties(src/gpu/switch_hooks_win.cpp PROPERTIES INCLUDE_DIRECTORIES "${PROJECT_BINARY_DIR}/generated")
endif()

if(LARP_TESTS)
  enable_testing()
  if(WIN32)
    add_executable(shader_index tools/shader_index.cpp)
    target_link_libraries(shader_index PRIVATE larp_shader)
    add_executable(pipeline_index EXCLUDE_FROM_ALL tools/pipeline_index.cpp)
    target_link_libraries(pipeline_index PRIVATE larp_gpu larp_shader larp_hle larp_game larp_loader larp_pe larp_pipeline larp_formats larp_core Zydis)
    add_executable(mesh_pack EXCLUDE_FROM_ALL tools/mesh_pack.cpp)
    target_link_libraries(mesh_pack PRIVATE larp_gpu larp_shader larp_hle larp_game larp_loader larp_pe larp_pipeline larp_formats larp_core Zydis)
    find_program(LARP_DXC dxc)
    if(LARP_DXC)
      add_custom_command(OUTPUT minmax.dxil minmax.asm
        COMMAND "${LARP_DXC}" -T cs_6_2 -E main -Gis -Fo minmax.dxil -Fc minmax.asm
                "${PROJECT_SOURCE_DIR}/tools/minmax.hlsl"
        DEPENDS tools/minmax.hlsl VERBATIM)
      add_custom_command(OUTPUT half_probe.dxil half_probe.asm
        COMMAND "${LARP_DXC}" -T cs_6_2 -E main -Gis -enable-16bit-types -Fo half_probe.dxil -Fc half_probe.asm
                "${PROJECT_SOURCE_DIR}/tools/half_probe.hlsl"
        DEPENDS tools/half_probe.hlsl VERBATIM)
      add_executable(half_probe tools/half_probe.cpp half_probe.dxil)
      target_link_libraries(half_probe PRIVATE d3d12 dxgi)
      add_test(NAME half_probe COMMAND half_probe)
      set_tests_properties(half_probe PROPERTIES SKIP_RETURN_CODE 77)
      add_executable(minmax_probe tools/minmax_probe.cpp minmax.dxil)
      target_link_libraries(minmax_probe PRIVATE d3d12 dxgi)
      add_test(NAME minmax_probe COMMAND minmax_probe)
      set_tests_properties(minmax_probe PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  endif()
  add_executable(larp_unit
    tests/unit/main.cpp
    tests/unit/core/base_test.cpp
    tests/unit/core/arena_test.cpp
    tests/unit/core/hash_test.cpp
    tests/unit/core/platform_test.cpp
    tests/unit/core/log_test.cpp
    tests/unit/core/config_test.cpp
    tests/unit/core/flat_map_test.cpp
    tests/unit/core/hier_bitset_test.cpp
    tests/unit/core/interval_map_test.cpp
    tests/unit/core/spsc_ring_test.cpp
    tests/unit/core/counters_test.cpp
    tests/unit/core/zydis_smoke_test.cpp
    tests/unit/core/crc32_test.cpp
    tests/unit/core/perf_log_test.cpp
    tests/unit/core/i18n_test.cpp
    tests/unit/loader/console_insn_test.cpp
    tests/unit/loader/tls_relocate_test.cpp
    tests/unit/loader/detour_test.cpp
    tests/unit/loader/crash_test.cpp
    tests/unit/loader/crash_report_test.cpp
    tests/unit/loader/loader_test.cpp
    tests/unit/pipeline/cache_test.cpp
    tests/unit/hle/hle1_test.cpp
    tests/unit/hle/hle2_test.cpp
    tests/unit/hle/hle3_test.cpp
    tests/unit/hle/hle4_test.cpp
    tests/unit/hle/hle5_test.cpp
    tests/unit/hle/hle6a_test.cpp
    tests/unit/hle/hle6b_test.cpp
    tests/unit/hle/input_release_test.cpp
    tests/unit/hle/vehicle_test.cpp
    tests/unit/hle/hle7_test.cpp
    tests/unit/hle/hle8_test.cpp
    tests/unit/hle/xmem_release_test.cpp
    tests/unit/hle/dstorage_release_test.cpp
    tests/unit/hle/hle9_test.cpp
    tests/unit/hle/release_config_test.cpp
    tests/unit/hle/settings_menu_test.cpp
    apps/larp/cli.cpp
    tests/unit/gpu/leaf_test.cpp
    tests/unit/gpu/frame_test.cpp
    tests/unit/gpu/object_test.cpp
    tests/unit/gpu/dxgi_test.cpp
    tests/unit/gpu/root_test.cpp
    tests/unit/gpu/device_test.cpp
    tests/unit/gpu/fence_test.cpp
    tests/unit/gpu/heaps_test.cpp
    tests/unit/gpu/skinstat_test.cpp
    tests/unit/gpu/residency_test.cpp
    tests/unit/gpu/record_priority_test.cpp
    tests/unit/gpu/queue_test.cpp
    tests/unit/gpu/list_test.cpp
    tests/unit/gpu/pipeline_test.cpp
    tests/unit/gpu/query_test.cpp
    tests/unit/gpu/resource_test.cpp
    tests/unit/gpu/formats_test.cpp
    tests/unit/gpu/descriptor_record_test.cpp
    tests/unit/gpu/descriptor_test.cpp
    tests/unit/gpu/descriptor_host_test.cpp
    tests/unit/shader/gfx10_test.cpp
    tests/unit/shader/dxbc_test.cpp
    tests/unit/shader/native_test.cpp
    tests/unit/shader/ir_test.cpp
    tests/unit/shader/spill_test.cpp
    tests/unit/shader/structure_test.cpp
    tests/unit/shader/resource_test.cpp
    tests/unit/shader/emit_test.cpp
    tests/unit/shader/opt_soundness_test.cpp
    tests/unit/shader/translation_options_test.cpp
    tests/unit/pe/image_test.cpp
    tests/unit/formats/bcpack_test.cpp
    tests/unit/formats/xma_test.cpp
    tests/unit/formats/texture_test.cpp
    tests/unit/formats/deflate_test.cpp
    tests/unit/formats/gfx_test.cpp
    tests/unit/game/prompts_test.cpp)
  target_include_directories(larp_unit PRIVATE tests/unit)
  target_compile_definitions(larp_unit PRIVATE LARP_SOURCE_ROOT="${PROJECT_SOURCE_DIR}")
  target_link_libraries(larp_unit PRIVATE larp_core larp_pe larp_formats larp_loader larp_game larp_pipeline larp_hle larp_gpu larp_shader Zydis)
  # larp-gpu: the release's small leaves and the modules ported after them.
  target_sources(larp_unit PRIVATE tests/unit/gpu/small_leaves_test.cpp tests/unit/gpu/ownedslab_test.cpp
    tests/unit/gpu/barriers_test.cpp tests/unit/gpu/hudless_test.cpp
    tests/unit/gpu/descriptor_stage_test.cpp tests/unit/gpu/texevents_test.cpp
    tests/unit/gpu/texevents_registry_test.cpp tests/unit/gpu/shadow_test.cpp
    tests/unit/gpu/mips_test.cpp tests/unit/gpu/s3fifo_test.cpp tests/unit/gpu/regions_test.cpp
    tests/unit/gpu/bufobj_test.cpp tests/unit/gpu/shadow_table_test.cpp
    tests/unit/gpu/shadow_copy_test.cpp tests/unit/gpu/shadow_lookup_test.cpp)
  # larp-gpu: host.rs.
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_copies_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_pure_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_clock_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_retire_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_report_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_device_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_adapter_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_answers_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_buffers_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_shared_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_card_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_hooks_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_memory_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_list_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_list_open_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_list_hooks_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_scratch_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_defer_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_batch_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_touch_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_flights_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_plan_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_backs_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_settle_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_late_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_cardwork_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_relay_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_relayback_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_relayland_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_order_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/pix_module_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_execute_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_pix_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_removal_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_submit_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_wire_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_hand_back_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_land_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_lists_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_sends_test.cpp)
  target_sources(larp_unit PRIVATE $<$<PLATFORM_ID:Windows>:tests/unit/gpu/i18n_wiring_test.cpp>)
  target_sources(larp_unit PRIVATE tests/unit/gpu/meter_wiring_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/halves_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/made_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/stall_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/wcdemand_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/query_record_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/memory_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_texsends_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_meter_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_planes_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_present_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_show_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_window_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/host_gone_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/indirect_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/safecopy_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/texture_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/texture_alias_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/fillclose_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/formatviews_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/shader_replace_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/shader_replace_apply_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/wcheap_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/capture_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/bvh_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/rt_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/rt_memory_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/rt_ready_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/rt_decode_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/rt_map_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/rt_show_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/rt_jobs_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/rt_record_test.cpp)
  # larp-gpu's memory-management cluster.
  target_sources(larp_unit PRIVATE tests/unit/gpu/cardmem_test.cpp)
  target_sources(larp_unit PRIVATE $<$<PLATFORM_ID:Windows>:tests/unit/gpu/pipeline_ahead_test.cpp>)
  target_sources(larp_unit PRIVATE $<$<PLATFORM_ID:Windows>:tests/unit/gpu/pipeline_async_test.cpp>)
  target_sources(larp_unit PRIVATE tests/unit/gpu/neo_blobs_test.cpp)
  target_sources(larp_unit PRIVATE $<$<PLATFORM_ID:Windows>:tests/unit/gpu/pso_pack_test.cpp>)
  target_sources(larp_unit PRIVATE $<$<PLATFORM_ID:Windows>:tests/unit/gpu/samplers_places_test.cpp>)
  target_sources(larp_unit PRIVATE $<$<PLATFORM_ID:Windows>:tests/unit/gpu/manifest_neo_test.cpp>)
  target_sources(larp_unit PRIVATE tests/unit/gpu/neo_card_test.cpp)
  # larp-gpu: draw.rs.
  target_sources(larp_unit PRIVATE tests/unit/gpu/fsr_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/fsrfg_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/dlss_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/dlss_ngx_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/sharpen_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/sharpen_pass_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/mvfg_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/slfg_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/tablefill_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/sparse_test.cpp)
  target_sources(larp_unit PRIVATE $<$<PLATFORM_ID:Windows>:tests/unit/gpu/sparse_install_test.cpp>)
  target_sources(larp_unit PRIVATE tests/unit/gpu/titleviews_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/watch_test.cpp $<$<PLATFORM_ID:Windows>:tests/unit/gpu/watch_install_test.cpp>)
  target_sources(larp_unit PRIVATE tests/unit/gpu/pieces_test.cpp $<$<PLATFORM_ID:Windows>:tests/unit/gpu/pieces_install_test.cpp>)
  target_sources(larp_unit PRIVATE tests/unit/gpu/draw_test.cpp tests/unit/gpu/draw_copies_test.cpp tests/unit/gpu/draw_set_test.cpp tests/unit/gpu/draw_prep_test.cpp tests/unit/gpu/draw_ready_test.cpp tests/unit/gpu/draw_lists_test.cpp tests/unit/gpu/draw_tables_test.cpp tests/unit/gpu/draw_entries_test.cpp tests/unit/gpu/draw_heap_test.cpp tests/unit/gpu/draw_roots_test.cpp tests/unit/gpu/draw_bind_test.cpp tests/unit/gpu/draw_dispatch_test.cpp tests/unit/gpu/draw_draw_test.cpp tests/unit/gpu/draw_rects_test.cpp tests/unit/gpu/draw_indirect_test.cpp tests/unit/gpu/draw_install_test.cpp)
  # larp-gpu: the frame-presentation modules.
  target_sources(larp_unit PRIVATE tests/unit/gpu/mfg_test.cpp
    tests/unit/gpu/framewaits_test.cpp tests/unit/gpu/planes_test.cpp
    tests/unit/gpu/overlay_test.cpp
    tests/unit/gpu/reflex_test.cpp
    tests/unit/gpu/ffx_test.cpp
    )  # larp_unit: presentation
  target_sources(larp_unit PRIVATE tests/unit/gpu/finals_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/streamed_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/pager_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/poolheap_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/heapfeed_test.cpp)
  # apps/larp title hooks (no GPU layer behind them here: apps/larp/layer.h).
  target_sources(larp_unit PRIVATE tests/unit/app/hooks_test.cpp apps/larp/hooks.cpp apps/larp/pieces.cpp apps/larp/copyback.cpp)
  # `larp inspect` on made images, and `larp translate` on synthetic containers and catalogs.
  target_sources(larp_unit PRIVATE tests/unit/apps/inspect_test.cpp apps/larp/inspect.cpp
    tests/unit/apps/translate_test.cpp apps/larp/translate_cmd.cpp)
  # apps/larp mips, subrender and heap_events (a stand-in layer in the tests).
  target_sources(larp_unit PRIVATE tests/unit/apps/title_hooks_test.cpp tests/unit/apps/heap_events_test.cpp
    apps/larp/mips.cpp apps/larp/subrender.cpp apps/larp/subrender_thunks.asm apps/larp/heap_events.cpp)
  # The prompt style's choice and the keys the key caps show.
  target_sources(larp_unit PRIVATE tests/unit/apps/prompts_test.cpp apps/larp/prompts_style.cpp)
  target_sources(larp_unit PRIVATE tests/unit/apps/start_test.cpp apps/larp/start.cpp)
  # Regressions taken from pull requests of the public repository (larpcity-neo#7, #9, #10), a file each.
  target_sources(larp_unit PRIVATE tests/unit/hle/script_press_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/hle/async_pending_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/hle/taskqueue_delay_test.cpp)
  # `.` and `..` in a path of a virtual drive (larpcity-neo#6).
  target_sources(larp_unit PRIVATE tests/unit/hle/files_paths_test.cpp)
  # The `exposure` option and the layer's part for it (larpcity-neo#8).
  target_sources(larp_unit PRIVATE tests/unit/hle/settings_exposure_test.cpp)
  # `larp zip-logs` on made folders.
  target_sources(larp_unit PRIVATE tests/unit/apps/ziplogs_test.cpp apps/larp/ziplogs.cpp)
  # What agility.cpp reads from a D3D12Core.dll (not agility.cpp itself: it exports D3D12SDKVersion).
  target_sources(larp_unit PRIVATE tests/unit/apps/agility_test.cpp apps/larp/agility_pe.cpp)
  # `larp nv-profile` on a driver of the test's own: none reaches nvapi64.dll.
  target_sources(larp_unit PRIVATE tests/unit/apps/nvprofile_test.cpp apps/larp/nvprofile.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/slotfree_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/cardzones_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/cardzones_install_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/copyback_buffers_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/copyback_readbacks_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/copyback_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/dlssfg_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/dlssfg_inputs_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/dlssfg_prepare_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/dlssfg_feature_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/dlssfg_presenting_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/dlssfg_switch_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/dlssfg_install_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/dlssfg_streamline_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/dlssfg_present_test.cpp)
  target_sources(larp_unit PRIVATE tests/unit/gpu/shader_trace_cache_test.cpp)
  add_test(NAME larp_unit COMMAND larp_unit)
  if(WIN32)
    # gpu::switch_on fills process-global tables: a process of its own per test, never inside larp_unit.
    add_executable(larp_switch_test tests/unit/main.cpp tests/unit/gpu/switch_on_test.cpp
      tests/unit/gpu/switch_entry_test.cpp tests/unit/gpu/switch_nulls_test.cpp)
    target_include_directories(larp_switch_test PRIVATE tests/unit)
    target_include_directories(larp_switch_test PRIVATE "${PROJECT_BINARY_DIR}/generated")
    target_compile_definitions(larp_switch_test PRIVATE LARP_SOURCE_ROOT="${PROJECT_SOURCE_DIR}")
    target_link_libraries(larp_switch_test PRIVATE larp_core larp_pe larp_formats larp_loader larp_game larp_pipeline
      larp_hle larp_gpu larp_shader Zydis)
    add_test(NAME switch_on_rust_default COMMAND larp_switch_test switch_on_rust_default_fills_nothing --exact)
    add_test(NAME switch_on_cpp COMMAND larp_switch_test switch_on_cpp_fills_every_entry --exact)
    add_test(NAME switch_null_entries COMMAND larp_switch_test switch_on_null_entries --exact)
    add_test(NAME switch_entry_table COMMAND larp_switch_test switch_entry_table_without_device --exact)
    add_test(NAME switch_entry_text COMMAND larp_switch_test switch_entry_error_text --exact)
    add_test(NAME switch_entry_install COMMAND larp_switch_test switch_entry_install_cpp --exact)
  endif()

  add_executable(pe_inspect tools/pe_inspect.cpp)
  target_link_libraries(pe_inspect PRIVATE larp_pe)

  # The refdiff tests below run cmake/RefdiffGolden.cmake, which splits ARGS at spaces as a command line: a
  # path of the source tree in ARGS is written in quotes, so a checkout at a path with a space in it is one
  # argument still.
  add_executable(refdiff tools/refdiff.cpp tools/refdiff_emit.cpp tools/refdiff_rules.cpp)
  # `refdiff translate`, `emit lower|io|analyses`, `translate-cache` (tools/refdiff_lower.cpp).
  target_sources(refdiff PRIVATE tools/refdiff_lower.cpp)
  # The translator end to end against the Rust (tools/refdiff_lower.cpp; cases of the Rust's `refdiff translate-gen`):
  # whole containers translated (the host shader's fields and its DXIL by hash, or the error), then `io::raise` and
  # `lower::lower` on their own, on 500 of the 20,000 cases; the module passes on the first 130 bitcode cases.
  add_test(NAME refdiff_translate COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=translate "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/translate_cases_500.txt\""
    -DOUT=${PROJECT_BINARY_DIR}/translate_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/translate_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # The same 500 cases lowered as on an NVIDIA host (Neo patch upstream/0105: graphics stages add the host's zero
  # dword to their user-data rows), against the patched Rust.
  # Preserve the original container layout for the Rust comparison.
  add_test(NAME refdiff_translate_nvidia COMMAND ${CMAKE_COMMAND} -E env LARP_REFDIFF_HOST_NVIDIA=1 LARP_DXIL_LAYOUT=original ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=translate "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/translate_cases_500.txt\""
    -DOUT=${PROJECT_BINARY_DIR}/translate_nvidia_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/translate_nvidia_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # Run the same cases with the native layout policy, including the mixed 64-lane profile.
  add_test(NAME refdiff_translate_nvidia_wave64 COMMAND ${CMAKE_COMMAND} -E env LARP_REFDIFF_HOST_NVIDIA=1 --unset=LARP_DXIL_LAYOUT ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=translate "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/translate_cases_500.txt\""
    -DOUT=${PROJECT_BINARY_DIR}/translate_nvidia_wave64_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/translate_nvidia_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffWave64.cmake)
  # Neo patch upstream/0101's shapes (the Rust's `refdiff translate-gen-rcp 400 1`, gpu-switch's harness): a v_rcp_f32
  # with 0-2 float operations, selects, an if or a loop, then a rounding or not, so lower's rcp_quantized and
  # rcp_rounded are reached; translated and lowered against the patched Rust.
  add_test(NAME refdiff_translate_rcp COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=translate "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/translate_rcp_cases_400.txt\""
    -DOUT=${PROJECT_BINARY_DIR}/translate_rcp_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/translate_rcp_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_emit_lower_rcp COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=emit "-DARGS=lower \"${PROJECT_SOURCE_DIR}/tests/unit/translate_rcp_cases_400.txt\""
    -DOUT=${PROJECT_BINARY_DIR}/emit_lower_rcp_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/emit_lower_rcp_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_emit_lower COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=emit "-DARGS=lower \"${PROJECT_SOURCE_DIR}/tests/unit/translate_cases_500.txt\""
    -DOUT=${PROJECT_BINARY_DIR}/emit_lower_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/emit_lower_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_emit_opt COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=emit "-DARGS=opt 130"
    -DOUT=${PROJECT_BINARY_DIR}/emit_opt_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/emit_opt_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # io.rs `raise` and the analyses the lowering starts from (lower.rs's regions, made.rs, alike.rs, own_bits.rs)
  # on the 1,500 emit-gen programs.
  add_test(NAME refdiff_emit_io COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=emit "-DARGS=io \"${PROJECT_SOURCE_DIR}/tests/unit/emit_programs_1500.txt\""
    -DOUT=${PROJECT_BINARY_DIR}/emit_io_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/emit_io_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_emit_analyses COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=emit "-DARGS=analyses \"${PROJECT_SOURCE_DIR}/tests/unit/emit_programs_1500.txt\""
    -DOUT=${PROJECT_BINARY_DIR}/emit_analyses_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/emit_analyses_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  target_link_libraries(refdiff PRIVATE larp_formats larp_loader larp_game larp_hle larp_gpu larp_shader Zydis)
  # SGD5 + DEFLATE against zlib-rs: the first 300 cases the Rust harness printed.
  add_test(NAME refdiff_sgd5 COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=sgd5
    "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/formats/sgd5_corpus.bin\" 300"
    -DOUT=${PROJECT_BINARY_DIR}/sgd5_out.txt
    -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/formats/sgd5_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-formats xma.rs as released (06c7b857) on made packet streams (packets without frames, the 0x7fff
  # sentinel, short lengths, skipped packets, cut buffers; carry/resume): 1,500 cases of `refdiff xma-stream`.
  add_test(NAME refdiff_xma_stream COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=xma-stream -DARGS=1500
    -DOUT=${PROJECT_BINARY_DIR}/xma_stream_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/xma_stream_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # console_insn::classify vs larp-loader (iced-x86): 5,000 windows; and the SSE4a/loop math.
  add_test(NAME refdiff_insn COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=insn "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/loader_insn_corpus.bin\""
    -DOUT=${PROJECT_BINARY_DIR}/insn_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/loader_insn_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_insn_math COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=insn-math "-DARGS=3000"
    -DOUT=${PROJECT_BINARY_DIR}/insn_math_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/loader_insn_math_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-shader gfx10/mod.rs's decoder vs the Rust on synthetic programs: 3,000 of 50,000.
  add_test(NAME refdiff_gfx10 COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gfx10 -DARGS=3000
    -DOUT=${PROJECT_BINARY_DIR}/gfx10_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gfx10_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-shader gfx10/fields.rs vs the Rust on synthetic instructions: 5,000 of 400,000.
  add_test(NAME refdiff_gfx10_fields COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gfx10-fields -DARGS=5000
    -DOUT=${PROJECT_BINARY_DIR}/gfx10_fields_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gfx10_fields_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-shader gfx10/sp3.rs vs the Rust on synthetic instructions: 5,000 of 400,000.
  add_test(NAME refdiff_gfx10_text COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gfx10-text -DARGS=5000
    -DOUT=${PROJECT_BINARY_DIR}/gfx10_text_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gfx10_text_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-shader dxbc.rs + dxil.rs vs the Rust on synthetic containers: 4,000 of 200,000.
  add_test(NAME refdiff_dxbc COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=dxbc -DARGS=4000
    -DOUT=${PROJECT_BINARY_DIR}/dxbc_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/dxbc_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-shader native.rs vs the Rust on synthetic XDAT/XBCH/FSSM data: 2,000 of 50,000.
  add_test(NAME refdiff_native COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=native -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/native_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/native_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-shader ir.rs (SSA form and its transforms) vs the Rust on synthetic programs: 2,000 of 20,000.
  add_test(NAME refdiff_ir COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=ir "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/ir_programs_20000.txt\" 2000"
    -DOUT=${PROJECT_BINARY_DIR}/ir_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/ir_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-shader spill.rs (spilled user-data table) vs the Rust: 1,500 programs of the Rust's `refdiff spill-gen`.
  add_test(NAME refdiff_spill COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=spill "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/spill_programs_1500.txt\""
    -DOUT=${PROJECT_BINARY_DIR}/spill_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/spill_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-shader structure.rs (per-lane form, lane booleans) vs the Rust: 1,000 of the 20,000 ir programs,
  # and 1,500 of 3,000 lane-mask programs (the Rust's `refdiff structure-gen`).
  add_test(NAME refdiff_structure COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=structure "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/ir_programs_20000.txt\" 1000"
    -DOUT=${PROJECT_BINARY_DIR}/structure_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/structure_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_structure_masks COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=structure "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/structure_programs_1500.txt\""
    -DOUT=${PROJECT_BINARY_DIR}/structure_masks_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/structure_masks_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-shader resource.rs (descriptor and address tracking) vs the Rust: 800 of 20,000 descriptor programs
  # (the Rust's `refdiff resource-gen`), and 600 of the 20,000 ir programs.
  add_test(NAME refdiff_resource COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=resource "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/resource_programs_800.txt\""
    -DOUT=${PROJECT_BINARY_DIR}/resource_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/resource_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_resource_ir COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=resource "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/ir_programs_20000.txt\" 600"
    -DOUT=${PROJECT_BINARY_DIR}/resource_ir_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/resource_ir_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-shader emit/bitcode.rs, container.rs and sampler.rs vs the Rust on synthetic cases: 2,000 of 50,000
  # modules, 1,000 of 50,000 containers, 1,000 of 100,000 samplers.
  add_test(NAME refdiff_emit_bitcode COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=emit "-DARGS=bitcode 2000"
    -DOUT=${PROJECT_BINARY_DIR}/emit_bitcode_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/emit_bitcode_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_emit_container COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=emit "-DARGS=container 1000"
    -DOUT=${PROJECT_BINARY_DIR}/emit_container_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/emit_container_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_emit_sampler COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=emit "-DARGS=sampler 1000"
    -DOUT=${PROJECT_BINARY_DIR}/emit_sampler_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/emit_sampler_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-shader emit/bitcode/pairs.rs (lane pairs) vs the Rust: 1,500 of 300,000 synthetic modules.
  add_test(NAME refdiff_emit_pairs COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=emit "-DARGS=pairs 1500"
    -DOUT=${PROJECT_BINARY_DIR}/emit_pairs_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/emit_pairs_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-shader emit/wave.rs (whole-wave sections), counted.rs (loops that count to a literal) and threading.rs
  # (constant edges of uniform diamonds) vs the Rust: 1,500 of 30,000 programs of the Rust's `refdiff emit-gen`.
  target_sources(larp_unit PRIVATE tests/unit/shader/emit_wave_test.cpp)
  foreach(module wave counted threading)
    add_test(NAME refdiff_emit_${module} COMMAND ${CMAKE_COMMAND}
      -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=emit "-DARGS=${module} \"${PROJECT_SOURCE_DIR}/tests/unit/emit_programs_1500.txt\""
      -DOUT=${PROJECT_BINARY_DIR}/emit_${module}_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/emit_${module}_golden.txt
      -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  endforeach()
  # larp-shader emit/by_hash.rs (the rules by hash and their digest), the switches of emit/mod.rs and the table and
  # synthetic instructions of emit/sites.rs vs the Rust: every table, and 400 of 24,000 cases of the Rust's
  # `refdiff by-hash-gen`.
  target_sources(larp_unit PRIVATE tests/unit/shader/emit_rules_test.cpp tests/unit/shader/emit_sites_test.cpp)
  # larp-shader tests/sources_completeness.rs (Neo patch upstream/0109): shader::sources() lists every file of the
  # library but the two tables, and third_party/larp-scoped the eight scoped texts of by_hash::scoped_digests().
  target_sources(larp_unit PRIVATE tests/unit/shader/sources_test.cpp)
  add_test(NAME refdiff_emit_by_hash COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=emit "-DARGS=by-hash \"${PROJECT_SOURCE_DIR}/tests/unit/by_hash_cases_400.txt\""
    -DOUT=${PROJECT_BINARY_DIR}/emit_by_hash_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/emit_by_hash_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-shader emit/sites.rs's checks and substitution vs the Rust: 1,500 of 80,000 cases of the Rust's
  # `refdiff sites-gen`; and what the checks read of each instruction (ir::operand_reads among it) on 1,500 of
  # the 20,000 ir-gen programs.
  add_test(NAME refdiff_emit_sites COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=emit "-DARGS=sites \"${PROJECT_SOURCE_DIR}/tests/unit/sites_cases_1500.txt\""
    -DOUT=${PROJECT_BINARY_DIR}/emit_sites_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/emit_sites_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_emit_reads COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=emit "-DARGS=reads \"${PROJECT_SOURCE_DIR}/tests/unit/ir_programs_20000.txt\" 1500"
    -DOUT=${PROJECT_BINARY_DIR}/emit_reads_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/emit_reads_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-gpu descriptor.rs's record codecs and shape hash vs the Rust: 2,000 of 30,000 cases.
  add_test(NAME refdiff_gpu_records COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-records -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_records_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_records_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-gpu resource.rs's format tables (every format number) and mip_count vs the Rust: 2,000 of 20,000 cases.
  add_test(NAME refdiff_gpu_formats COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-formats -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_formats_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_formats_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-gpu primitive.rs (rectangle lists, half floats) and sampler.rs vs the Rust: 2,000 of 20,000 cases.
  add_test(NAME refdiff_gpu_leaf COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-leaf -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_leaf_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_leaf_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-gpu output_mode.rs, hdr.rs, hud_layout.rs, tdr.rs, nvapi.rs, dof.rs and ownedslab.rs vs the Rust:
  # 1,000 of 25,000 cases (tools/refdiff_gpu.cpp).
  target_sources(refdiff PRIVATE tools/refdiff_gpu.cpp)
  # queues.rs's one-queue flag and slotfree.rs's freed view slots (tools/refdiff_gpu_queues_slotfree.cpp), 2,000
  # of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_queues_slotfree.cpp)
  add_test(NAME refdiff_gpu_queues_slotfree COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-queues-slotfree -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_queues_slotfree_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_queues_slotfree_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # cardzones.rs's sums (tools/refdiff_gpu_cardzones_sums.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_cardzones_sums.cpp)
  add_test(NAME refdiff_gpu_cardzones_sums COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-cardzones-sums -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_cardzones_sums_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_cardzones_sums_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # cardzones.rs's list side (tools/refdiff_gpu_cardzones_list.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_cardzones_list.cpp)
  add_test(NAME refdiff_gpu_cardzones_list COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-cardzones-list -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_cardzones_list_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_cardzones_list_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # copyback/buffers.rs (tools/refdiff_gpu_copyback_buffers.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_copyback_buffers.cpp)
  add_test(NAME refdiff_gpu_copyback_buffers COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-copyback-buffers -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_copyback_buffers_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_copyback_buffers_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # copyback/readbacks.rs (tools/refdiff_gpu_copyback_readbacks.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_copyback_readbacks.cpp)
  add_test(NAME refdiff_gpu_copyback_readbacks COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-copyback-readbacks -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_copyback_readbacks_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_copyback_readbacks_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # copyback.rs (tools/refdiff_gpu_copyback.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_copyback.cpp)
  add_test(NAME refdiff_gpu_copyback COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-copyback -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_copyback_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_copyback_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # dlssfg.rs's pure side (tools/refdiff_gpu_dlssfg_pure.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_dlssfg_pure.cpp)
  add_test(NAME refdiff_gpu_dlssfg_pure COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-dlssfg-pure -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_dlssfg_pure_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_dlssfg_pure_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # dlssfg.rs's inputs (tools/refdiff_gpu_dlssfg_inputs.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_dlssfg_inputs.cpp)
  add_test(NAME refdiff_gpu_dlssfg_inputs COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-dlssfg-inputs -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_dlssfg_inputs_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_dlssfg_inputs_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # dlssfg.rs's prepare (tools/refdiff_gpu_dlssfg_prepare.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_dlssfg_prepare.cpp)
  add_test(NAME refdiff_gpu_dlssfg_prepare COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-dlssfg-prepare -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_dlssfg_prepare_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_dlssfg_prepare_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # dlssfg.rs's feature (tools/refdiff_gpu_dlssfg_feature.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_dlssfg_feature.cpp)
  add_test(NAME refdiff_gpu_dlssfg_feature COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-dlssfg-feature -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_dlssfg_feature_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_dlssfg_feature_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # dlssfg.rs's presenting side (tools/refdiff_gpu_dlssfg_presenting.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_dlssfg_presenting.cpp)
  add_test(NAME refdiff_gpu_dlssfg_presenting COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-dlssfg-presenting -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_dlssfg_presenting_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_dlssfg_presenting_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # dlssfg.rs's switch, forget_inputs, before_resize and pacer (tools/refdiff_gpu_dlssfg_switch.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_dlssfg_switch.cpp)
  add_test(NAME refdiff_gpu_dlssfg_switch COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-dlssfg-switch -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_dlssfg_switch_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_dlssfg_switch_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # dlssfg.rs's frame for Streamline, with Neo patch 0110 (tools/refdiff_gpu_dlssfg_streamline.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_dlssfg_streamline.cpp)
  add_test(NAME refdiff_gpu_dlssfg_streamline COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-dlssfg-streamline -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_dlssfg_streamline_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_dlssfg_streamline_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # dlssfg.rs's present (tools/refdiff_gpu_dlssfg_present.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_dlssfg_present.cpp)
  add_test(NAME refdiff_gpu_dlssfg_present COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-dlssfg-present -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_dlssfg_present_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_dlssfg_present_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # The frame-presentation modules' modes (tools/refdiff_gpu_present.cpp), 2,000 of 30,000 cases each.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_present.cpp)
  # larp-gpu mfg.rs (the switch, the architectures, the policy and its notes, PE images and their gates) vs the Rust.
  add_test(NAME refdiff_gpu_mfg COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-mfg -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_mfg_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_mfg_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-gpu framewaits.rs (the lines of a report from sums of every magnitude) vs the Rust.
  add_test(NAME refdiff_gpu_framewaits COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-framewaits -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_framewaits_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_framewaits_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-gpu planes.rs (the exposure and its figures, the viewport that keeps the aspect, a plane's draw) vs the Rust.
  add_test(NAME refdiff_gpu_planes COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-planes -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_planes_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_planes_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-gpu overlay.rs and overlay/ (a panel's fit, its drawing, the encodings, the squeeze, the frame lows, the panels' settings, the small panel) vs the Rust.
  add_test(NAME refdiff_gpu_overlay COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-overlay -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_overlay_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_overlay_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-gpu reflex.rs (the frames' numbers from tick to present, the markers NVAPI is given, the line) vs the Rust.
  add_test(NAME refdiff_gpu_reflex COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-reflex -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_reflex_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_reflex_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-gpu ffx.rs (a DXGI format as FidelityFX names it, a texture's description, the library's path, a loaded library's text) vs the Rust.
  add_test(NAME refdiff_gpu_ffx COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-ffx -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_ffx_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_ffx_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # refdiff: presentation
  add_test(NAME refdiff_gpu_leaves COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-leaves -DARGS=1000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_leaves_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_leaves_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-gpu barriers.rs with no host (sides, layouts, brackets, global barriers, title calls read) vs the Rust:
  # 2,000 of 20,000 cases.
  add_test(NAME refdiff_gpu_barriers COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-barriers -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_barriers_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_barriers_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-gpu descriptor/stage.rs with no host (the index of ranges, the words a record carries, the order of
  # lists, the log of changes) vs the Rust: 2,000 of 20,000 cases.
  add_test(NAME refdiff_gpu_stage COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-stage -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_stage_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_stage_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_gpu_texevents COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-texevents -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_texevents_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_texevents_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_gpu_shadow COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-shadow -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_shadow_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_shadow_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_gpu_mips COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-mips -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_mips_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_mips_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_gpu_regions COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-regions -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_regions_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_regions_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_gpu_bufobj COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-bufobj -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_bufobj_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_bufobj_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  add_test(NAME refdiff_gpu_shadow_table COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-shadow-table -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_shadow_table_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_shadow_table_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # shadow.rs's copies (tools/refdiff_gpu_copy.cpp), 2,000 of 30,000 cases.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_copy.cpp)
  add_test(NAME refdiff_gpu_shadow_copy COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-shadow-copy -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_shadow_copy_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_shadow_copy_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # shadow.rs's pool of threads and its work (tools/refdiff_gpu_wide.cpp), 2,000 of 30,000 cases.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_wide.cpp)
  add_test(NAME refdiff_gpu_shadow_wide COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-shadow-wide -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_shadow_wide_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_shadow_wide_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # shadow.rs's lookup of title buffers' copies (tools/refdiff_gpu_lookup.cpp), 2,000 of 30,000 cases.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_lookup.cpp)
  add_test(NAME refdiff_gpu_shadow_lookup COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-shadow-lookup -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_shadow_lookup_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_shadow_lookup_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's copy queue runs (tools/refdiff_gpu_host_runs.cpp), 2,000 of 30,000 cases.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_runs.cpp)
  add_test(NAME refdiff_gpu_host_runs COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-runs -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_runs_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_runs_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's clock and RAM statics (tools/refdiff_gpu_host_clock.cpp), 2,000 of 30,000 cases.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_clock.cpp)
  add_test(NAME refdiff_gpu_host_clock COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-clock -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_clock_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_clock_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's pure helpers (tools/refdiff_gpu_host_pure.cpp), 2,000 of 30,000 cases.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_pure.cpp)
  add_test(NAME refdiff_gpu_host_pure COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-pure -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_pure_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_pure_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's retirement, trail and submitting phase (tools/refdiff_gpu_host_retire.cpp), 2,000 of 30,000 cases.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_retire.cpp)
  add_test(NAME refdiff_gpu_host_retire COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-retire -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_retire_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_retire_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's report lines and failure reporting (tools/refdiff_gpu_host_report.cpp), 2,000 of 30,000 cases.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_report.cpp)
  add_test(NAME refdiff_gpu_host_report COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-report -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_report_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_report_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's device choice, barrier checks and features (tools/refdiff_gpu_host_device.cpp), 2,000 of 30,000 cases.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_device.cpp)
  add_test(NAME refdiff_gpu_host_device COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-device -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_device_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_device_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's device checks at its making and its adapter's answers (tools/refdiff_gpu_host_adapter.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_adapter.cpp)
  add_test(NAME refdiff_gpu_host_adapter COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-adapter -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_adapter_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_adapter_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's struct Host, host() and create() (tools/refdiff_gpu_host_create.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_create.cpp)
  add_test(NAME refdiff_gpu_host_create COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-create -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_create_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_create_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's Host answers asked once and the hooks they fill (tools/refdiff_gpu_host_answers.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_answers.cpp)
  add_test(NAME refdiff_gpu_host_answers COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-answers -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_answers_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_answers_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's notes and names of host objects, Counted, read-back and upload buffers
  # (tools/refdiff_gpu_host_buffers.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_buffers.cpp)
  add_test(NAME refdiff_gpu_host_buffers COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-buffers -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_buffers_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_buffers_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's shared and card-mapped host buffers (tools/refdiff_gpu_host_shared.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_shared.cpp)
  add_test(NAME refdiff_gpu_host_shared COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-shared -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_shared_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_shared_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's buffers in the card's memory shaders write (tools/refdiff_gpu_host_card.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_card.cpp)
  add_test(NAME refdiff_gpu_host_card COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-card -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_card_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_card_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's part of shadow's hook tables (tools/refdiff_gpu_host_hooks.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_hooks.cpp)
  add_test(NAME refdiff_gpu_host_hooks COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-hooks -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_hooks_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_hooks_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's reads and writes of title memory (tools/refdiff_gpu_host_memory.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_memory.cpp)
  add_test(NAME refdiff_gpu_host_memory COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-memory -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_memory_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_memory_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's HostList: the textures a list names, its twins and marks (tools/refdiff_gpu_host_list.cpp),
  # 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_list.cpp)
  add_test(NAME refdiff_gpu_host_list COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-list -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_list_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_list_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's HostList opened, closed, reset and released, its prelude and markers
  # (tools/refdiff_gpu_host_list2.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_list2.cpp)
  add_test(NAME refdiff_gpu_host_list2 COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-list2 -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_list2_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_list2_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's lists' scratch chunks, uploads, indirect budget and indirect scratch
  # (tools/refdiff_gpu_host_scratch.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_scratch.cpp)
  add_test(NAME refdiff_gpu_host_scratch COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-scratch -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_scratch_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_scratch_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's Deferred, a list's submission-time work (tools/refdiff_gpu_host_defer.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_defer.cpp)
  add_test(NAME refdiff_gpu_host_defer COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-defer -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_defer_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_defer_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's Batch and HostList::run_deferred, a submission's steps and refreshes (tools/refdiff_gpu_host_batch.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_batch.cpp)
  add_test(NAME refdiff_gpu_host_batch COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-batch -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_batch_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_batch_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's touch algebra, the order between the host queues' submissions (tools/refdiff_gpu_host_touch.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_touch.cpp)
  add_test(NAME refdiff_gpu_host_touch COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-touch -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_touch_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_touch_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's line of flights, the submissions the card has not run yet (tools/refdiff_gpu_host_flights.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_flights.cpp)
  add_test(NAME refdiff_gpu_host_flights COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-flights -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_flights_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_flights_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's plan of a submission's card work in queue order (tools/refdiff_gpu_host_plan.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_plan.cpp)
  add_test(NAME refdiff_gpu_host_plan COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-plan -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_plan_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_plan_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's card constants, defer_fill and copyback's parts of the Deferred (tools/refdiff_gpu_host_backs.cpp),
  # 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_backs.cpp)
  add_test(NAME refdiff_gpu_host_backs COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-backs -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_backs_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_backs_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's checks of a submission against the line of flights (tools/refdiff_gpu_host_settle.cpp), 2,000 of
  # 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_settle.cpp)
  add_test(NAME refdiff_gpu_host_settle COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-settle -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_settle_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_settle_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's own work on copies in the card's memory: the two shaders' text, the root signatures, the fetch
  # inside flights' marks and tickets (tools/refdiff_gpu_host_cardwork.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_cardwork.cpp)
  add_test(NAME refdiff_gpu_host_cardwork COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-cardwork -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_cardwork_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_cardwork_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's card work before and after a submission: make_card_work, make_card_inflight, card_before,
  # card_results_low, card_done on stand-ins (tools/refdiff_gpu_host_relay.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_relay.cpp)
  add_test(NAME refdiff_gpu_host_relay COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-relay -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_relay_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_relay_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's relay fetches and read_now: make_relay_fetch, read_now, relay_card_back, relay_card_inflight on
  # stand-ins (tools/refdiff_gpu_host_relayback.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_relayback.cpp)
  add_test(NAME refdiff_gpu_host_relayback COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-relayback -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_relayback_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_relayback_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's landing of flights and card_back on stand-ins (tools/refdiff_gpu_host_relayland.cpp), 2,000 of
  # 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_relayland.cpp)
  add_test(NAME refdiff_gpu_host_relayland COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-relayland -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_relayland_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_relayland_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's ordering of the host queues and its sends on stand-ins (tools/refdiff_gpu_host_order.cpp), 2,000
  # of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_order.cpp)
  add_test(NAME refdiff_gpu_host_order COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-order -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_order_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_order_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's submissions up to Host::submit (0104-patched) on stand-ins (tools/refdiff_gpu_host_execute.cpp),
  # 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_execute.cpp)
  add_test(NAME refdiff_gpu_host_execute COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-execute -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_execute_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_execute_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffPresent.cmake)
  # pix/events.rs and host.rs's PIX events on the host queues on stand-ins (tools/refdiff_gpu_host_pix.cpp), 2,000
  # of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_pix.cpp)
  add_test(NAME refdiff_gpu_host_pix COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-pix -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_pix_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_pix_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's device-removed report, debug layer messages and target views on stand-ins
  # (tools/refdiff_gpu_host_removal.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_removal.cpp)
  add_test(NAME refdiff_gpu_host_removal COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-removal -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_removal_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_removal_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's Host::submit on stand-ins (tools/refdiff_gpu_host_submit.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_submit.cpp)
  add_test(NAME refdiff_gpu_host_submit COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-submit -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_submit_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_submit_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffSubmit.cmake)
  # These four references encode two distinct host queues. Exercise the
  # shared route separately in a fresh process because routing is cached.
  set_tests_properties(refdiff_gpu_queues_slotfree refdiff_gpu_host_order refdiff_gpu_host_pix
    refdiff_gpu_host_submit PROPERTIES ENVIRONMENT "LARP_ONE_QUEUE=0")
  add_test(NAME gpu_shared_route COMMAND larp_unit gpu_queues_one_queue_flag_trims_unicode_white_space --exact)
  add_test(NAME gpu_shared_events COMMAND larp_unit gpu_host_pix_queue_events --exact)
  add_test(NAME gpu_shared_submit COMMAND larp_unit gpu_host_submit_single_queue_preserves_fences --exact)
  set_tests_properties(gpu_shared_route gpu_shared_events gpu_shared_submit
    PROPERTIES ENVIRONMENT "LARP_ONE_QUEUE=1;LARP_TEST_SHARED_ROUTE=1")
  # host.rs's landing of what flights did: late_line's texts, declared_writes, hand_back, relay_hand_back,
  # read_backs (tools/refdiff_gpu_host_late.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_late.cpp)
  add_test(NAME refdiff_gpu_host_late COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-late -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_late_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_late_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's lists of the host: lists made, own pairs, closed lists, the card's clock, the lists sent ahead
  # and their pools (tools/refdiff_gpu_host_lists.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_lists.cpp)
  add_test(NAME refdiff_gpu_host_lists COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-lists -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_lists_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_lists_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's sends ahead of a submission: small/heap/pieces sends, the copy queue's lists, runs, signal and
  # waits, the card's clock told (tools/refdiff_gpu_host_sends.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_sends.cpp)
  add_test(NAME refdiff_gpu_host_sends COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-sends -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_sends_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_sends_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-core i18n.rs as the GPU layer runs it (English): lookup, text, format, format_template, language
  # (tools/refdiff_gpu_i18n.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_i18n.cpp)
  add_test(NAME refdiff_gpu_i18n COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-i18n -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_i18n_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_i18n_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's copy_line: the copy queue's line beside the frame line (tools/refdiff_gpu_copyline.cpp),
  # 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_copyline.cpp)
  add_test(NAME refdiff_gpu_copyline COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-copyline -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_copyline_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_copyline_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # halves.rs: the unsigned twins of 16-bit buffer views, looked and translated (tools/refdiff_gpu_halves.cpp),
  # 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_halves.cpp)
  add_test(NAME refdiff_gpu_halves COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-halves -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_halves_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_halves_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # rootsize.rs: root view sizes carried from the setters to the binds (tools/refdiff_gpu_rootsize.cpp),
  # 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_rootsize.cpp)
  add_test(NAME refdiff_gpu_rootsize COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-rootsize -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_rootsize_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_rootsize_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # byteviews.rs: buffer views by byte offset, the description and LARP_BYTE_VIEWS (tools/refdiff_gpu_byteviews.cpp),
  # 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_byteviews.cpp)
  add_test(NAME refdiff_gpu_byteviews COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-byteviews -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_byteviews_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_byteviews_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # made.rs: host objects made, counted by who asked, and the line of them (tools/refdiff_gpu_made.cpp),
  # 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_made.cpp)
  add_test(NAME refdiff_gpu_made COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-made -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_made_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_made_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # stall.rs: the threads' wait notes in their slots, the locks' takers, the stall said (and into stalls.log),
  # the stacks once, LARP_STALL_S (tools/refdiff_gpu_stall.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_stall.cpp)
  add_test(NAME refdiff_gpu_stall COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-stall -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_stall_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_stall_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # wcdemand.rs: the write-combined heap committed as it is used, pages given back on frees, the access
  # handler (tools/refdiff_gpu_wcdemand.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_wcdemand.cpp)
  add_test(NAME refdiff_gpu_wcdemand COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-wcdemand -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_wcdemand_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_wcdemand_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # query.rs's recording half: the title's occlusion queries in segments on host lists, hand-overs at cuts,
  # the old answer where the host cannot count (tools/refdiff_gpu_queries.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_queries.cpp)
  add_test(NAME refdiff_gpu_queries COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-queries -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_queries_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_queries_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # memory.rs's title memory by address: the directory of numbered copies, the view heaps' runs, the faults,
  # the orphans let go (tools/refdiff_gpu_memory.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_memory.cpp)
  add_test(NAME refdiff_gpu_memory COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-memory -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_memory_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_memory_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's texture sends ahead of a submission: the mip handles' copies, the texture events' drain and
  # lingers, the uploads into texture objects, card_ready (tools/refdiff_gpu_host_texsends.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_texsends.cpp)
  add_test(NAME refdiff_gpu_host_texsends COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-texsends -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_texsends_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_texsends_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's frame meter: plots, headline, the second's and the report's lines, the caption
  # (tools/refdiff_gpu_host_meter.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_meter.cpp)
  add_test(NAME refdiff_gpu_host_meter COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-meter -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_meter_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_meter_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's plane pass and twin copies: heap, compiles, pipelines per twin kind and format, the pass's
  # commands, the copies through a stencil twin's buffer (tools/refdiff_gpu_host_planes.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_planes.cpp)
  add_test(NAME refdiff_gpu_host_planes COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-planes -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_planes_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_planes_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's swap chain and shown window: the presenter's making, the swap chain's statics and flags, the shown
  # window's size and DPI, Present results (tools/refdiff_gpu_host_present.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_present.cpp)
  add_test(NAME refdiff_gpu_host_present COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-present -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_present_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_present_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's Host::present: the presenter made again or resized, frame generation's turn, the copy or draw into
  # the back buffer, the capture, the overlay, Present (tools/refdiff_gpu_host_present2.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_present2.cpp)
  add_test(NAME refdiff_gpu_host_present2 COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-present2 -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_present2_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_present2_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's presenter window: its messages, Alt+Enter, the borderless switch, make_window and pump, last_notes
  # (tools/refdiff_gpu_host_window.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_window.cpp)
  add_test(NAME refdiff_gpu_host_window COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-window -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_window_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_window_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # host.rs's Gone (a host object's end said through its private data) and the LET_GO diagnostics
  # (tools/refdiff_gpu_host_gone.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_host_gone.cpp)
  add_test(NAME refdiff_gpu_host_gone COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-host-gone -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_host_gone_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_host_gone_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # Neo's common/0002 and 0003: neo.rs's switches, neo/card.rs, neo/advisor.rs (tools/refdiff_gpu_neo_card.cpp),
  # 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_neo_card.cpp)
  add_test(NAME refdiff_gpu_neo_card COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-neo-card -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_neo_card_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_neo_card_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # Neo's common/0006: the warm manifest's runtime-only variables (tools/refdiff_gpu_manifest_neo.cpp), 2,000 of
  # 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_manifest_neo.cpp)
  add_test(NAME refdiff_gpu_manifest_neo COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-manifest-neo -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_manifest_neo_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_manifest_neo_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # Neo's upstream/0102: the static samplers' places in blob names (tools/refdiff_gpu_samplers_places.cpp), 2,000
  # of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_samplers_places.cpp)
  add_test(NAME refdiff_gpu_samplers_places COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-samplers-places -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_samplers_places_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_samplers_places_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # Neo's common/0005: neo/blobs.rs (tools/refdiff_gpu_neo_blobs.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_neo_blobs.cpp)
  add_test(NAME refdiff_gpu_neo_blobs COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-neo-blobs -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_neo_blobs_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_neo_blobs_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # upstream-open/0208: make.rs's `ready` with the in-play skip, and the gameplay frame counters
  # (tools/refdiff_gpu_pipeline_async.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_pipeline_async.cpp)
  add_test(NAME refdiff_gpu_pipeline_async COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-pipeline-async -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_pipeline_async_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_pipeline_async_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # Neo common/0001: pipeline/make/ahead.rs's budget, cap, threads, keeps, misses, tiers, candidates and
  # scan (tools/refdiff_gpu_pipeline_ahead.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_pipeline_ahead.cpp)
  add_test(NAME refdiff_gpu_pipeline_ahead COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-pipeline-ahead -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_pipeline_ahead_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_pipeline_ahead_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # indirect.rs's bounded, layouts and clamp recording (tools/refdiff_gpu_indirect.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_indirect.cpp)
  add_test(NAME refdiff_gpu_indirect COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-indirect -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_indirect_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_indirect_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # bvh.rs's packed index lengths, structure views, arena entries and hooks (tools/refdiff_gpu_bvh.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_bvh.cpp)
  add_test(NAME refdiff_gpu_bvh COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-bvh -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_bvh_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_bvh_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # rt.rs's description side and prebuild (tools/refdiff_gpu_rt_prebuild.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_rt_prebuild.cpp)
  add_test(NAME refdiff_gpu_rt_prebuild COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-rt-prebuild -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_rt_prebuild_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_rt_prebuild_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # rt.rs's pool, slabs and blocks (tools/refdiff_gpu_rt_memory.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_rt_memory.cpp)
  add_test(NAME refdiff_gpu_rt_memory COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-rt-memory -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_rt_memory_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_rt_memory_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # rt.rs's Ready, passes, buffers and empty top level (tools/refdiff_gpu_rt_ready.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_rt_ready.cpp)
  add_test(NAME refdiff_gpu_rt_ready COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-rt-ready -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_rt_ready_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_rt_ready_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # rt.rs's map of host structures (tools/refdiff_gpu_rt_map.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_rt_map.cpp)
  add_test(NAME refdiff_gpu_rt_map COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-rt-map -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_rt_map_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_rt_map_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # rt.rs's map and binding side together (tools/refdiff_gpu_rt_show.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_rt_show.cpp)
  add_test(NAME refdiff_gpu_rt_show COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-rt-show -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_rt_show_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_rt_show_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # rt.rs's calls in place of the builder's (tools/refdiff_gpu_rt_jobs.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_rt_jobs.cpp)
  add_test(NAME refdiff_gpu_rt_jobs COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-rt-jobs -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_rt_jobs_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_rt_jobs_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # rt.rs's recording of host structure builds (tools/refdiff_gpu_rt_record.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_rt_record.cpp)
  add_test(NAME refdiff_gpu_rt_record COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-rt-record -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_rt_record_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_rt_record_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # capture.rs (tools/refdiff_gpu_capture.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_capture.cpp)
  add_test(NAME refdiff_gpu_capture COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-capture -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_capture_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_capture_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # wcheap.rs (tools/refdiff_gpu_wcheap.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_wcheap.cpp)
  add_test(NAME refdiff_gpu_wcheap COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-wcheap -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_wcheap_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_wcheap_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # shader_replace.rs's use of the folder (tools/refdiff_gpu_shader_replace_apply.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_shader_replace_apply.cpp)
  add_test(NAME refdiff_gpu_shader_replace_apply COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-shader-replace-apply -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_shader_replace_apply_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_shader_replace_apply_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # shader_replace.rs's folder (tools/refdiff_gpu_shader_replace_folder.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_shader_replace_folder.cpp)
  add_test(NAME refdiff_gpu_shader_replace_folder COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-shader-replace-folder -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_shader_replace_folder_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_shader_replace_folder_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # shader_replace.rs's declarations' side (tools/refdiff_gpu_shader_replace.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_shader_replace.cpp)
  add_test(NAME refdiff_gpu_shader_replace COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-shader-replace -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_shader_replace_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_shader_replace_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # formatviews.rs's pair table, casts_for, casting and counts (tools/refdiff_gpu_formatviews.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_formatviews.cpp)
  add_test(NAME refdiff_gpu_formatviews COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-formatviews -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_formatviews_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_formatviews_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # fillclose.rs's AtClose (tools/refdiff_gpu_fillclose.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_fillclose.cpp)
  add_test(NAME refdiff_gpu_fillclose COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-fillclose -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_fillclose_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_fillclose_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # texture.rs's alias (tools/refdiff_gpu_texture_alias.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_texture_alias.cpp)
  add_test(NAME refdiff_gpu_texture_alias COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-texture-alias -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_texture_alias_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_texture_alias_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # texture.rs's host_written, placed_in_host_written, forget, committed and readable
  # (tools/refdiff_gpu_texture.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_texture.cpp)
  add_test(NAME refdiff_gpu_texture COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-texture -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_texture_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_texture_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # safecopy.rs's read and copy_known (tools/refdiff_gpu_safecopy.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_safecopy.cpp)
  add_test(NAME refdiff_gpu_safecopy COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-safecopy -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_safecopy_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_safecopy_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's State::execute_indirect (tools/refdiff_gpu_draw_indirect.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_indirect.cpp)
  add_test(NAME refdiff_gpu_draw_indirect COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-indirect -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_indirect_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_indirect_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # fsrfg.rs (tools/refdiff_gpu_fsrfg.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_fsrfg.cpp)
  add_test(NAME refdiff_gpu_fsrfg COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-fsrfg -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_fsrfg_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_fsrfg_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # fsr.rs (tools/refdiff_gpu_fsr.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_fsr.cpp)
  add_test(NAME refdiff_gpu_fsr COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-fsr -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_fsr_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_fsr_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # slfg.rs part 2 (tools/refdiff_gpu_slfg_init.cpp's gpu-slfg-present), 2,000 of 30,000.
  add_test(NAME refdiff_gpu_slfg_present COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-slfg-present -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_slfg_present_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_slfg_present_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # pix/wire.rs, pix/format.rs and texevents.rs's placed_in (tools/refdiff_gpu_pix.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_pix.cpp)
  add_test(NAME refdiff_gpu_pix COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-pix -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_pix_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_pix_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # slfg.rs part 1 (tools/refdiff_gpu_slfg_init.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_slfg_init.cpp)
  add_test(NAME refdiff_gpu_slfg_init COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-slfg-init -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_slfg_init_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_slfg_init_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # mvfg.rs (tools/refdiff_gpu_mvfg.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_mvfg.cpp)
  add_test(NAME refdiff_gpu_mvfg COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-mvfg -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_mvfg_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_mvfg_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # sharpen.rs part 2 (tools/refdiff_gpu_sharpen_pass.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_sharpen_pass.cpp)
  add_test(NAME refdiff_gpu_sharpen_pass COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-sharpen-pass -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_sharpen_pass_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_sharpen_pass_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # sharpen.rs part 1 (tools/refdiff_gpu_sharpen.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_sharpen.cpp)
  add_test(NAME refdiff_gpu_sharpen COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-sharpen -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_sharpen_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_sharpen_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # dlss.rs part 2 (tools/refdiff_gpu_dlss_ngx.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_dlss_ngx.cpp)
  add_test(NAME refdiff_gpu_dlss_ngx COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-dlss-ngx -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_dlss_ngx_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_dlss_ngx_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # dlss.rs part 1 (tools/refdiff_gpu_dlss.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_dlss.cpp)
  add_test(NAME refdiff_gpu_dlss COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-dlss -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_dlss_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_dlss_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # tablefill.rs (tools/refdiff_gpu_tablefill.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_tablefill.cpp)
  add_test(NAME refdiff_gpu_tablefill COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-tablefill -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_tablefill_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_tablefill_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # sparse.rs (tools/refdiff_gpu_sparse.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_sparse.cpp)
  add_test(NAME refdiff_gpu_sparse COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-sparse -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_sparse_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_sparse_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # titleviews.rs (tools/refdiff_gpu_titleviews.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_titleviews.cpp)
  add_test(NAME refdiff_gpu_titleviews COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-titleviews -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_titleviews_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_titleviews_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # watch.rs (tools/refdiff_gpu_watch.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_watch.cpp)
  add_test(NAME refdiff_gpu_watch COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-watch -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_watch_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_watch_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # pieces.rs (tools/refdiff_gpu_pieces.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_pieces.cpp)
  add_test(NAME refdiff_gpu_pieces COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-pieces -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_pieces_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_pieces_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's State::rectangles (tools/refdiff_gpu_draw_rects.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_rects.cpp)
  add_test(NAME refdiff_gpu_draw_rects COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-rects -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_rects_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_rects_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's State::draw and draw_indexed (tools/refdiff_gpu_draw_draw.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_draw.cpp)
  add_test(NAME refdiff_gpu_draw_draw COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-draw -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_draw_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_draw_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's State::dispatch and dispatch_mesh (tools/refdiff_gpu_draw_dispatch.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_dispatch.cpp)
  add_test(NAME refdiff_gpu_draw_dispatch COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-dispatch -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_dispatch_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_dispatch_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's State::bind (tools/refdiff_gpu_draw_bind.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_bind.cpp)
  add_test(NAME refdiff_gpu_draw_bind COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-bind -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_bind_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_bind_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's root views made at a bind and host command signatures (tools/refdiff_gpu_draw_roots.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_roots.cpp)
  add_test(NAME refdiff_gpu_draw_roots COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-roots -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_roots_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_roots_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's pass over the view heap's buffer views (tools/refdiff_gpu_draw_heap.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_heap.cpp)
  add_test(NAME refdiff_gpu_draw_heap COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-heap -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_heap_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_heap_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's entries of a table's list made at a bind (tools/refdiff_gpu_draw_entries.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_entries.cpp)
  add_test(NAME refdiff_gpu_draw_entries COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-entries -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_entries_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_entries_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's view tables of a stage put together for a bind (tools/refdiff_gpu_draw_tables.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_tables.cpp)
  add_test(NAME refdiff_gpu_draw_tables COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-tables -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_tables_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_tables_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's lists of a table's view slots (tools/refdiff_gpu_draw_lists.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_lists.cpp)
  add_test(NAME refdiff_gpu_draw_lists COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-lists -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_lists_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_lists_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's views made ready before a draw (tools/refdiff_gpu_draw_ready.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_ready.cpp)
  add_test(NAME refdiff_gpu_draw_ready COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-ready -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_ready_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_ready_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's asks before a draw is recorded (tools/refdiff_gpu_draw_prep.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_prep.cpp)
  add_test(NAME refdiff_gpu_draw_prep COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-prep -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_prep_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_prep_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's setters and quad class (tools/refdiff_gpu_draw_set.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_set.cpp)
  add_test(NAME refdiff_gpu_draw_set COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-set -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_set_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_set_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's host copies by address and constant views (tools/refdiff_gpu_draw_copies.cpp), 2,000 of 30,000.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw_copies.cpp)
  add_test(NAME refdiff_gpu_draw_copies COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-copies -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_copies_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_copies_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # draw.rs's state that needs no host (tools/refdiff_gpu_draw.cpp), 2,000 of 30,000 cases.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_draw.cpp)
  add_test(NAME refdiff_gpu_draw_state COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-draw-state -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_draw_state_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_draw_state_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-gpu's memory-management cluster (tools/refdiff_gpu_mem.cpp), 2,000 of 30,000 cases each.
  target_sources(refdiff PRIVATE tools/refdiff_gpu_mem.cpp)
  # cardmem.rs and hostmem.rs: the figures, the classes, the account and its line.
  add_test(NAME refdiff_gpu_cardmem COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-cardmem -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_cardmem_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_cardmem_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # finals.rs and streamed.rs: the table of final ranges, a host copy's parts, the pager's windows.
  add_test(NAME refdiff_gpu_finals COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-finals -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_finals_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_finals_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # pager.rs: the shapes, the refusals' line, the allocator over resource maps.
  add_test(NAME refdiff_gpu_pager COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-pager -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_pager_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_pager_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # poolheap.rs: the alias pool's layout.
  add_test(NAME refdiff_gpu_poolheap COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-poolheap -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_poolheap_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_poolheap_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # heapfeed.rs and staging.rs: the fed heap's ranges, copies and lines, the upload arenas.
  add_test(NAME refdiff_gpu_heapfeed COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=gpu-heapfeed -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/gpu_heapfeed_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/gpu_heapfeed_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # zlib inflate into a fixed buffer (dstorage's inflate_into) vs zlib-rs: 1,500 of 6,000 cases.
  add_test(NAME refdiff_zlib COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=zlib "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/formats_zlib_corpus.bin\""
    -DOUT=${PROJECT_BINARY_DIR}/zlib_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/formats_zlib_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # The settings file (larp-hle settings/file.rs) vs the Rust: defaults, every setting, 500 of 3,000 files.
  add_test(NAME refdiff_settings_file COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=settings-file "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/hle_settings_corpus.bin\""
    -DOUT=${PROJECT_BINARY_DIR}/settings_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/hle_settings_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # crash.rs's clwb_len / clwb_loop / cmp_flags vs the Rust: 3,000 of 80,000 cases.
  add_test(NAME refdiff_crash_pure COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=crash-pure "-DARGS=\"${PROJECT_SOURCE_DIR}/tests/unit/loader_clwb_corpus.bin\""
    -DOUT=${PROJECT_BINARY_DIR}/clwb_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/loader_clwb_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # larp-hle vehicle.rs (the seat, the cinematic camera, the weapon, the auto-centre's hold on built memory) vs
  # the Rust: 2,000 of 40,000 cases (tools/refdiff_input.cpp, refdiff-rs src/input_vehicle.rs).
  target_sources(refdiff PRIVATE tools/refdiff_input.cpp)
  add_test(NAME refdiff_input_vehicle COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=input-vehicle -DARGS=2000
    -DOUT=${PROJECT_BINARY_DIR}/input_vehicle_out.txt -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/input_vehicle_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
  # Every larp-game table and lookup, printed as Rust's {:?} (refdiff-rs game-dump).
  add_test(NAME refdiff_game_dump COMMAND ${CMAKE_COMMAND}
    -DREFDIFF=$<TARGET_FILE:refdiff> -DMODE=game-dump "-DARGS="
    -DOUT=${PROJECT_BINARY_DIR}/game_dump_out.txt
    -DGOLDEN=${PROJECT_SOURCE_DIR}/tests/unit/game_dump_golden.txt
    -P ${PROJECT_SOURCE_DIR}/cmake/RefdiffGolden.cmake)
endif()

# The Rust GPU layer behind a C ABI for larp.exe (LARP_RUST_GPU, design/HYBRID.md).
include(cmake/RustGpu.cmake)

# The mods loader of `larp run` (apps/larp/mods.h), after the Rust source is known.
include(cmake/Mods.cmake)

# larp_bench, the micro-benchmarks (built on request only).
include(cmake/Bench.cmake)

# Micro-benchmarks of the runtime's own optimisations (larp/hle/perf_switch.h), built only when asked for.
include(cmake/HlePerf.cmake)

# LarpNeo.exe, the launcher of the package (apps/launcher), and its tests.
include(cmake/Launcher.cmake)
