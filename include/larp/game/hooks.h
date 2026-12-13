// The hooks we place in the title's own code, by build: where each function
// is, what its first instructions are (the signature a detour checks before
// it writes, and what it moves), and what the function means to us. Offsets
// are for one exact executable.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include "larp/core/base.h"
#include "larp/game/builds.h"

namespace larp::game::subrender {
struct Subrender;
}

// `mips::CallSite` is declared here (mips.h includes this header for
// `hooks::Function`; the Rust modules import each other).
namespace larp::game::mips {

/// A direct call in title code: where it is and its five bytes.
#define LARP_GAME_MIPS_CALL_SITE_FIELDS(F) \
  F(rva, usize)                            \
  F(bytes, std::array<u8, 5>)
LARP_GAME_STRUCT(CallSite, LARP_GAME_MIPS_CALL_SITE_FIELDS);

}  // namespace larp::game::mips

namespace larp::game::hooks {

using mips::CallSite;

/// A title function to detour.
#define LARP_GAME_HOOKS_FUNCTION_FIELDS(F)                                    \
  /* Its offset in the image. */                                              \
  F(rva, usize)                                                               \
  /* Its first whole instructions, five bytes or more: what the detour's   */ \
  /* jump displaces. None is a relative branch or a branch's target.       */ \
  F(entry, std::span<const u8>)                                               \
  /* Offsets in `entry` of the 32-bit displacements of RIP-relative        */ \
  /* operands.                                                              */ \
  F(rip_relative, std::span<const usize>)
LARP_GAME_STRUCT(Function, LARP_GAME_HOOKS_FUNCTION_FIELDS);

/// A load in title code rewritten in place: its bytes and what they become
/// (the same length). `new_` is Rust's `new`.
#define LARP_GAME_HOOKS_LOAD_FIELDS(F) \
  F(rva, usize)                        \
  F(old, std::span<const u8>)          \
  F(new_, std::span<const u8>)
LARP_GAME_STRUCT(Load, LARP_GAME_HOOKS_LOAD_FIELDS);

/// Title functions the pieces' replacements call, by offset in the image.
#define LARP_GAME_HOOKS_PIECES_CALLS_FIELDS(F)                                \
  /* xmem_alloc_gpu_memory(gpu_kind, cpu_kind, size, align) -> memory. */     \
  F(alloc_gpu_memory, usize)                                                  \
  /* xmem_free_gpu_memory(cpu_kind, memory). */                               \
  F(free_gpu_memory, usize)                                                   \
  /* gbuf_wants_d3d_resource(buf) -> byte. */                                 \
  F(wants_d3d_resource, usize)                                                \
  /* rdev_check_hresult_fatal_q(hr). */                                       \
  F(check_hresult, usize)                                                     \
  /* desc_view_pool_alloc_thunk(out): a slot of the view pool, its         */ \
  /* record's address at out+0 (56 bytes of room).                         */ \
  F(view_pool_alloc, usize)                                                   \
  /* gctx_transient_page_release_ref(context, page) -> byte. */               \
  F(transient_page_release, usize)                                            \
  /* tex_get_plane_layout_cached(out, desc, bind, swizzle, plane): a       */ \
  /* plane's layout (0x6C8 bytes): +0x10 an array slice's bytes; per mip   */ \
  /* from +0x38, 0x70 apart: +0 size, +8 offset, +0x10 the dword the lock  */ \
  /* takes at +0xC, +0x1C the one it takes at +8 (the pitches).            */ \
  F(plane_layout, usize)                                                      \
  /* d3dx_format_bits_per_element_q(format) -> bits. */                       \
  F(bits_per_element, usize)                                                  \
  /* gbuf_new_rw(count, stride, cpu_kind, init, bind, gpu_kind, format,    */ \
  /* format2, owner) -> buffer.                                            */ \
  F(new_rw, usize)                                                            \
  /* gbuf_uav_alias_slot_make_views_q(views, buffer); the views' release   */ \
  /* sub_141190230(views); gbuf_release_q(buffer).                         */ \
  F(alias_make_views, usize)                                                  \
  F(alias_views_release, usize)                                               \
  F(buffer_release, usize)
LARP_GAME_STRUCT(PiecesCalls, LARP_GAME_HOOKS_PIECES_CALLS_FIELDS);

/// Title globals the pieces' replacements read, by offset in the image.
#define LARP_GAME_HOOKS_PIECES_GLOBALS_FIELDS(F)                              \
  /* g_rdev_device (its method +0x428 makes a resource at an address) and  */ \
  /* g_rdev_device_main (byte +0x18: its method +0x88 writes a             */ \
  /* constant-view record; else the record is written inline).             */ \
  F(device, usize)                                                            \
  F(device_main, usize)                                                       \
  /* The resource interface's identifier the creation passes, and the      */ \
  /* qword of the buffer description's format, sample count, quality and   */ \
  /* layout (qword_14615C080).                                             */ \
  F(resource_iid, usize)                                                      \
  F(buffer_desc, usize)                                                       \
  /* The pager's windows: A's base, their size, B's base. */                  \
  F(window_a, usize)                                                          \
  F(window_size, usize)                                                       \
  F(window_b, usize)                                                          \
  /* The vtables a buffer object has at its creation when placed in a      */ \
  /* streamed resource and when a vertex buffer (a vertex copy's).         */ \
  F(placed_vtable, usize)                                                     \
  F(vertex_vtable, usize)
LARP_GAME_STRUCT(PiecesGlobals, LARP_GAME_HOOKS_PIECES_GLOBALS_FIELDS);

/// Streamed buffers on the card as pieces of the layer's buffers: the title
/// functions that give a buffer object its GPU address or read one, replaced
/// whole (each with its first instructions, compared before the replacement's
/// jump is written), the loads of +0x18 as a GPU address rewritten to read
/// +0x38, and the title functions, globals and offsets the replacements use.
#define LARP_GAME_HOOKS_PIECES_FIELDS(F)                                      \
  /* gbuf_create_resource(buf, init) -> byte: the buffer's memory, a       */ \
  /* resource object at its GPU address for a buffer that wants one,       */ \
  /* +0x18 the memory, +0x38 the GPU address or, for bind & 4, a           */ \
  /* constant-view record made from it.                                    */ \
  F(create, Function)                                                         \
  /* tex_lock(lock) -> byte: points the lock at a texture's or a buffer's  */ \
  /* memory (rage_tex_lock: +0 pointer, +8 and +0xC pitches, +0x10 the     */ \
  /* resource to unmap, +0x18 size, +0x30 resource, +0x38 subresource).    */ \
  F(lock, Function)                                                           \
  /* gctx_set_root_srv(context, address, size) -> size and                 */ \
  /* cctx_set_root_srv: store a root shader resource view's address and    */ \
  /* size in the recording context.                                        */ \
  F(graphics_root_view, Function)                                             \
  F(compute_root_view, Function)                                              \
  /* xmem_bvh_title_geometry_from_drawable_q(out, geometry, opaque,        */ \
  /* own_format): a 48-byte ray-tracing geometry from a drawable's.        */ \
  F(bvh_geometry, Function)                                                   \
  /* gbuf_uav_alias_slot_create_q(slot, key, source) -> byte: an           */ \
  /* unordered-access buffer over the compute graph's constants.           */ \
  F(uav_alias, Function)                                                      \
  /* The thirteen `mov rdx, [reg+18h]` that load a buffer's memory as the  */ \
  /* address given to a root view setter.                                  */ \
  F(loads, std::span<const Load>)                                             \
  F(calls, PiecesCalls)                                                       \
  F(globals, PiecesGlobals)                                                   \
  /* In the graphics context: the root view's address and size, the dirty  */ \
  /* byte (bit 0x10), the transient page whose reference the setter lets   */ \
  /* go. In the compute context: the address, the size, the dirty byte.    */ \
  F(graphics_address_at, usize)                                               \
  F(graphics_size_at, usize)                                                  \
  F(graphics_dirty_at, usize)                                                 \
  F(graphics_page_at, usize)                                                  \
  F(compute_address_at, usize)                                                \
  F(compute_size_at, usize)                                                   \
  F(compute_dirty_at, usize)
LARP_GAME_STRUCT(Pieces, LARP_GAME_HOOKS_PIECES_FIELDS);

/// The streaming pager's statements about its physical chunks, the bytes the
/// GPU reads of a streamed resource.
#define LARP_GAME_HOOKS_STREAMED_CHUNKS_FIELDS(F)                             \
  /* xmem_pager_writeback_ranges_if_unaliased_q(map): every store's place  */ \
  /* function ends with it, once the resource is built: the title's own    */ \
  /* point at which the map's physical chunks are final. The map: byte +0  */ \
  /* the virtual chunks' count, +1 the physical chunks', chunks of 24      */ \
  /* bytes {source, destination, size} from +16, the physical after the    */ \
  /* virtual; a destination is an address in window A.                     */ \
  F(place, Function)                                                          \
  /* xmem_stream_free_single_chunk_q(address, size, is_physical): gives    */ \
  /* one chunk's range back to the pager.                                  */ \
  F(release, Function)                                                        \
  /* xmem_resource_map_release_q(manager, map): releases a resource's      */ \
  /* chunks, the last first. Chunks under 0x801 bytes go back to the tiny  */ \
  /* slab, and a map with a page count at +2 goes back whole, neither      */ \
  /* through `release`.                                                    */ \
  F(release_map, Function)                                                    \
  /* Offsets in the image of the title's globals: window A's base (the     */ \
  /* CPU's), the windows' size, window B's base (the GPU's).               */ \
  F(window_a, usize)                                                          \
  F(window_size, usize)                                                       \
  F(window_b, usize)                                                          \
  /* The three functions that write the vertices of a vertex-buffer        */ \
  /* editor copy, each fn(owner, ...) of at most four integer arguments.   */ \
  /* The bytes are final when the function returns, with the copy at       */ \
  /* owner +32 and its memory at copy +24.                                 */ \
  F(vertex_copy_fills, std::array<Function, 3>)
LARP_GAME_STRUCT(StreamedChunks, LARP_GAME_HOOKS_STREAMED_CHUNKS_FIELDS);

/// The two rings whose write lock stays open while the render side records
/// and submits, and what the ring functions read of the calling thread to
/// choose a member.
#define LARP_GAME_HOOKS_WATCHED_RINGS_FIELDS(F)                               \
  /* Offsets in the image of the globals that hold them                    */ \
  /* (rage_gpu_buffer_ring pointers: members +0, flags +0x18, counter      */ \
  /* +0x20).                                                               */ \
  F(rings, std::span<const usize>)                                            \
  /* The thread's flags byte in the title's static TLS block, and the bits */ \
  /* tested: set, the snapshot count is used, else the live one.           */ \
  F(thread_flags, usize)                                                      \
  F(thread_mask, u8)                                                          \
  /* Offsets of the live game tick count (a dword) and of the pointer to   */ \
  /* the snapshot count.                                                   */ \
  F(live_counter, usize)                                                      \
  F(snapshot_counter, usize)
LARP_GAME_STRUCT(WatchedRings, LARP_GAME_HOOKS_WATCHED_RINGS_FIELDS);

/// The write-combined heap's write windows: where a buffer there is written
/// by the CPU and where it stops being written. The lock (rage_tex_lock, 64
/// bytes): +0 pointer, +0x18 size (four bytes), +0x30 resource, +0x3C mode
/// (1 read, 2 write, 3 read-write, 4 discard, 5 no-overwrite). The buffer
/// (rage_gpu_buffer): +8 count, +0xC stride (low 12 bits of two bytes),
/// +0x10 mem_flags (cpu_kind bits 0-1, bit 2 memory it owns, & 0x1F80 is
/// 0x980 for a texture), +0x18 the memory.
#define LARP_GAME_HOOKS_WC_HEAP_WRITES_FIELDS(F)                              \
  /* gbuf_ring_lock_write(ring, lock) -> bool: sets the lock's resource to */ \
  /* the ring's member for this frame and mode 2, then jumps to tex_lock.  */ \
  /* Detoured in diagnostics builds only, for the watched rings.           */ \
  F(ring_lock, Function)                                                      \
  /* tex_unlock(lock): the end of every write window; called even when the */ \
  /* lock failed (the caller zeroed the lock).                             */ \
  F(unlock, Function)                                                         \
  /* gbuf_release_parts(parts): gives a buffer's memory back (+0x18 the    */ \
  /* memory if the buffer owns it, else 0; +0x10 cpu_kind, a byte).        */ \
  F(release, Function)                                                        \
  /* gbuf_ring_fill(ring, flags, factory) -> bool: makes the ring's two or */ \
  /* three members through factory->make, synchronously on the calling     */ \
  /* thread; every buffer ring makes its members here.                     */ \
  F(ring_fill, Function)                                                      \
  /* The functions that make rings whose members are the GPU's from their  */ \
  /* creation (each at most three arguments): ring members with a          */ \
  /* GPU-write bind made while one runs on its thread are taken; a write   */ \
  /* lock's close sends the whole member up, and shader writes stay on     */ \
  /* the card.                                                             */ \
  F(taken_rings, std::array<Function, 4>)                                     \
  /* The functions that make rings whose members are buffer objects of the */ \
  /* CPU-written class despite a copy-destination bind: the whole member   */ \
  /* goes up at each close of a write lock on it.                          */ \
  F(object_rings, std::array<Function, 1>)                                    \
  /* gbuf_release(buf): what a buffer object's destructor calls while its  */ \
  /* memory or resource is set; a buffer on borrowed memory is named here  */ \
  /* only.                                                                 */ \
  F(buffer_release, Function)                                                 \
  /* The rings and the thread state of the open-lock diagnostic. */           \
  F(watched_rings, WatchedRings)
LARP_GAME_STRUCT(WcHeapWrites, LARP_GAME_HOOKS_WC_HEAP_WRITES_FIELDS);

/// The title's viewport records (g_frame_viewports_q), from which its
/// post-processing pass takes the planes and the field of view it gives its
/// upscaler: the camera of the frame being drawn, for frame generation.
#define LARP_GAME_HOOKS_VIEWPORTS_FIELDS(F)                                   \
  /* Offset in the image of the records, and the size of one. */              \
  F(table, usize)                                                             \
  F(record, usize)                                                            \
  /* Offsets in the image of the two indices of the record in use (two     */ \
  /* dwords): the first for a thread whose flags have none of thread_mask, */ \
  /* the second for the others (the threads that draw).                    */ \
  F(index, std::array<usize, 2>)                                              \
  /* The thread's flags in the title's static TLS block. */                   \
  F(thread_flags, usize)                                                      \
  F(thread_mask, u32)                                                         \
  /* In a record: the camera matrix (sixteen floats: rows right, up, back  */ \
  /* and position in the world), and the near and far distance, the        */ \
  /* vertical field of view in degrees and the aspect (four floats).       */ \
  F(camera, usize)                                                            \
  F(perspective, usize)
LARP_GAME_STRUCT(Viewports, LARP_GAME_HOOKS_VIEWPORTS_FIELDS);

/// The title's two stores of render-target memory sized for the console it
/// sees, each fixed at start and never grown, each ending the title at a
/// break when a set of targets does not fit. Offsets in the image.
#define LARP_GAME_HOOKS_CAPACITIES_FIELDS(F)                                  \
  /* The write-combined heap's size (memtype 2) in the two rows of         */ \
  /* g_mem_memtype_size_table, Series S then Series X: the u64's offset    */ \
  /* and its value. The heap's allocator keeps offsets and lengths as u32: */ \
  /* under 4 GiB.                                                          */ \
  F(wc_heap, std::array<Tuple2<usize, u64>, 2>)                               \
  /* g_mem_wc_heap_allocator: +48 the heap's size, +88 the bytes handed    */ \
  /* out, +128 the largest allocation made.                                */ \
  F(wc_heap_allocator, usize)                                                 \
  /* xmem_extheap_alloc_vfn(allocator, size, align) -> address (0 when no  */ \
  /* range fits) and xmem_extheap_free_vfn(allocator, address).            */ \
  F(wc_heap_alloc, Function)                                                  \
  F(wc_heap_free, Function)                                                   \
  /* The alias pool's count of 64 KiB pages, Series S then Series X: the   */ \
  /* instruction that loads it (mov eax/esi, imm32), its opcode byte and   */ \
  /* the count. The count goes through a 32-bit shl 16: under 0x10000.     */ \
  F(alias_pages, std::array<Tuple3<usize, u8, u32>, 2>)                       \
  /* g_mem_aliaspool_pages, the pool's page numbers: a u64 a page, with    */ \
  /* room for 0x4000 before the next global.                               */ \
  F(alias_page_table, usize)                                                  \
  /* The four instructions that address that table, each `lea reg,         */ \
  /* [rip + disp32]` of seven bytes: its offset and its first three bytes. */ \
  F(alias_page_table_uses, std::array<Tuple2<usize, std::array<u8, 3>>, 4>)
LARP_GAME_STRUCT(Capacities, LARP_GAME_HOOKS_CAPACITIES_FIELDS);

/// The title's 16-bit range allocator, whose two defects are issue #395's:
/// the slot ensure reads a slot's two sizes outside the allocator's lock and
/// only then runs helpers that each lock around themselves, so two workers
/// can both pass the size test on one slot and overwrite a live node (the
/// lists take a cycle: a walker spins, or a link becomes -1); and
/// `is_free_node` accepts -1 as an index, which the merge then scales by the
/// node's 20 bytes into a write far outside the array. Both fixes are ported
/// from Victory-xmem (`crates/victory-loader/src/range_allocator.rs`,
/// upstream PR #466, by vMohammad24, GPL-3.0-or-later; ported 2026-12-06):
/// same sites, same mechanism, with the detour's relay and copy of the
/// displaced instructions built by `loader::detour` (apps/larp hooks.cpp
/// `range_allocator`).
#define LARP_GAME_HOOKS_RANGE_ALLOCATOR_FIELDS(F)                             \
  /* slot_ensure(this, size, slot) -> usize (+0xBC0380, one caller at      */ \
  /* +0x82CD41): reads slot A's and slot B's sizes, then frees and         */ \
  /* allocates on whichever is short, and ends in a tail call that reads   */ \
  /* the slot again. Wrapped whole so the read, the four helper calls and  */ \
  /* the tail call are one step under the allocator's lock.                */ \
  F(slot_ensure, Function)                                                    \
  /* Offset in the image of the allocator's recursive critical section:    */ \
  /* the lock object, its lock entry (which counts its owner's re-entries) */ \
  /* and its unlock entry. The helpers the slot ensure calls take the same */ \
  /* object, so the wrapper's lock nests.                                  */ \
  F(lock_object, usize)                                                       \
  F(lock, usize)                                                              \
  F(unlock, usize)                                                            \
  /* is_free_node's head check (+0xAD52DB), je -> jbe: the two list heads  */ \
  /* are the array's last two nodes (capacity-2, capacity-1), so "from the */ \
  /* lower head up" is exactly the out-of-range half, -1 included, and     */ \
  /* every legal node index means what it did.                             */ \
  F(is_free_node_head, Load)                                                  \
  /* Offsets in the image of the allocator's globals: the node array's     */ \
  /* capacity (u32), the free-range watermark (u16) and the two reserved   */ \
  /* list heads (u16), which the init sets to the capacity's last two      */ \
  /* nodes. Logged once at the first slot ensure.                          */ \
  F(capacity, usize)                                                          \
  F(watermark, usize)                                                         \
  F(head_a, usize)                                                            \
  F(head_b, usize)
LARP_GAME_STRUCT(RangeAllocator, LARP_GAME_HOOKS_RANGE_ALLOCATOR_FIELDS);

/// The title's pick of its upscaler (LARP_UPSCALER).
#define LARP_GAME_HOOKS_UPSCALER_MODE_FIELDS(F)                               \
  /* frame_upscaler_pick_mode() -> u32: 7 (FidelityFX) when the device     */ \
  /* class is 6 (a Series S) and the caps have 0x40, else 6 (the title's   */ \
  /* own temporal upscaler). It fills the caps on first use.               */ \
  F(pick, Function)                                                           \
  /* Offset in the image of g_frame_upscaler_caps (a byte is enough). */      \
  F(caps, usize)                                                              \
  /* frame_upscaler_fsr_render_size(fsr, *width, *height, output width,    */ \
  /* output height): the output size times 0.6667 when the device class is */ \
  /* 6, times 1.0 otherwise.                                               */ \
  F(render_size, Function)                                                    \
  /* frame_reset_cb_output_render_size(): the frame reset's callback that  */ \
  /* sets the output and the render size from the current settings and     */ \
  /* the upscaler's answer; called only by the reset.                      */ \
  F(reset_sizes, Function)                                                    \
  /* Offset in the image of g_frame_reset_request, the byte the title's    */ \
  /* settings set to 1 to have the frame reset run.                        */ \
  F(reset_request, usize)
LARP_GAME_STRUCT(UpscalerMode, LARP_GAME_HOOKS_UPSCALER_MODE_FIELDS);

/// Title functions the copy-back replacements call, by offset in the image.
#define LARP_GAME_HOOKS_COPY_BACK_CALLS_FIELDS(F)                             \
  /* d3dx_format_bits_per_element_q(format) -> bits. */                       \
  F(bits_per_element, usize)                                                  \
  /* sub_1400063F0() -> thread id (GetCurrentThreadId, zero-extended),     */ \
  /* which the title keeps in its TLS block.                               */ \
  F(thread_id, usize)                                                         \
  /* tex_water_uav_target_create_q(object, format, width, height,          */ \
  /* lifetime, cpu, _).                                                    */ \
  F(uav_target_create, usize)                                                 \
  /* tex_water_uav_target_create_square_q(object, format, size, lifetime,  */ \
  /* bind).                                                                */ \
  F(uav_target_create_square, usize)                                          \
  /* sub_141FB66C0(buffer, layout): one of a query item's two plain CPU    */ \
  /* buffers.                                                              */ \
  F(query_item_buffer, usize)                                                 \
  /* The three CPU sampler view fills the query setup calls first. */         \
  F(fill_watersystemheightmap, usize)                                         \
  F(fill_heightmap_bc7, usize)                                                \
  F(fill_rgba8_256x128, usize)                                                \
  /* tex_get_gpu_address(texture) -> address. */                              \
  F(gpu_address, usize)                                                       \
  /* gctx_cmdlist_begin(context + list_begin_at). */                          \
  F(cmdlist_begin, usize)                                                     \
  /* j_j_xmem_free_any_allocator_0(memory). */                                \
  F(free, usize)
LARP_GAME_STRUCT(CopyBackCalls, LARP_GAME_HOOKS_COPY_BACK_CALLS_FIELDS);

/// Title globals and offsets the copy-back replacements read.
#define LARP_GAME_HOOKS_COPY_BACK_GLOBALS_FIELDS(F)                           \
  /* g_tex_region_map_layout_q: the region views' layout object. */           \
  F(region_map_layout, usize)                                                 \
  /* The three sampler views the query setup needs filled (their first     */ \
  /* qword: the view's address field is tested).                           */ \
  F(views, std::array<usize, 3>)                                              \
  /* qword_147EC8678: what the setup puts at query+0xD0; and the float at  */ \
  /* qword_14A91D740 it puts at query+0xD8.                                */ \
  F(query_sampler, usize)                                                     \
  F(query_scale, usize)                                                       \
  /* In the graphics context: its command list (+0x127C8) and what         */ \
  /* gctx_cmdlist_begin takes (+0x12780).                                  */ \
  F(context_list, usize)                                                      \
  F(context_begin, usize)                                                     \
  /* In the calling thread's TLS block 0: the thread id cached (+0x1438)   */ \
  /* and its flag (+0x1440).                                               */ \
  F(tls_thread_id, usize)                                                     \
  F(tls_thread_id_set, usize)
LARP_GAME_STRUCT(CopyBackGlobals, LARP_GAME_HOOKS_COPY_BACK_GLOBALS_FIELDS);

/// Water set B as tex_water_set_b_sample_cpu reads it: a ring of three slots
/// of records {+0x10 CPU pointer, +0x28 CPU pointer, +0x30 written flag};
/// the GPU writes slot [slot], the CPU reads (slot + 1) % 3.
#define LARP_GAME_HOOKS_WATER_SET_B_FIELDS(F)                                 \
  /* Offset in the image of g_tex_water_set_b_slot. */                        \
  F(slot, usize)                                                              \
  /* Per kind (0, 1, 2; a kind past 1 reads as 2): offset in the image of  */ \
  /* slot 0's first record, the stride of the slots, and the records a     */ \
  /* slot has, `record` apart.                                             */ \
  F(kinds, std::array<Tuple3<usize, usize, usize>, 3>)                        \
  F(record, usize)                                                            \
  /* Offsets in a record of its targets' CPU pointers and of its written   */ \
  /* flag (1 once the slot's write is recorded).                           */ \
  F(pointers, std::array<usize, 2>)                                           \
  F(written, usize)
LARP_GAME_STRUCT(WaterSetB, LARP_GAME_HOOKS_WATER_SET_B_FIELDS);

/// The textures the card writes and the title's CPU reads by address: the
/// title functions replaced whole, the query step's call that is retargeted,
/// the title functions and globals the replacements use, and the points
/// where the diagnostics check judges the water's reads.
#define LARP_GAME_HOOKS_COPY_BACK_FIELDS(F)                                   \
  /* tex_rtgt_cpu_view_init_q(view, rtgt, _): a region map's CPU view. */     \
  F(view_init, Function)                                                      \
  /* tex_water_query_cpu_views_setup_q(query, slots, f, f, f) -> byte. */     \
  F(views_setup, Function)                                                    \
  /* tex_water_uav_target_create_cpu_view_q(object, format, width, height, */ \
  /* cpu): a water set target with its CPU pointer (+0x10).                */ \
  F(target_create, Function)                                                  \
  /* tex_water_targets_a_clear_cpu_q(): set A's ten targets zeroed through */ \
  /* their pointers.                                                       */ \
  F(targets_a_clear, Function)                                                \
  /* gctx_copy_from_texture_memory_q(context, item): a readback item's     */ \
  /* copy into its destination (+0x50).                                    */ \
  F(copy_from_texture, Function)                                              \
  /* tex_readback_item_free_copy_dest_q(item): frees +0x50. */                \
  F(free_copy_dest, Function)                                                 \
  /* tex_water_query_item_create(item, layout): one of the 32 water query  */ \
  /* items (+0x278 the target object, +0x288 its texture).                 */ \
  F(query_item_create, Function)                                              \
  /* The call of tex_cpu_address_of_q(memory, resource) in                 */ \
  /* tex_water_query_readback_step_q (state 3): a query target's address,  */ \
  /* read right after.                                                     */ \
  F(query_read, CallSite)                                                     \
  F(calls, CopyBackCalls)                                                     \
  F(globals, CopyBackGlobals)                                                 \
  /* tex_water_region_map_sample_q(query, out, xy): the query holds the    */ \
  /* views' count at +12 and their CPU addresses at +24 and +120, 32 bytes */ \
  /* apart.                                                                */ \
  F(region_sample, Function)                                                  \
  /* tex_water_set_b_sample_cpu(kind, cells, count, out) reads set B's     */ \
  /* slot (slot + 1) % 3; tex_water_query_sample_set_a_q(entry, xy, out,   */ \
  /* out) reads set A through the CPU pointers in `entry` at               */ \
  /* set_a_pointers (current and previous slot of its three samplers).     */ \
  F(set_b_sample, Function)                                                   \
  F(set_b, WaterSetB)                                                         \
  F(set_a_sample, Function)                                                   \
  F(set_a_pointers, std::span<const usize>)
LARP_GAME_STRUCT(CopyBack, LARP_GAME_HOOKS_COPY_BACK_FIELDS);

/// The rain collision volume's height range, read by the height map's build
/// after the next tick may have rewritten it: where the layer copies it and
/// the two reads it points at the copy.
#define LARP_GAME_HOOKS_RAIN_HEIGHT_RANGE_FIELDS(F)                           \
  /* pass_rain_collision_render_prepare_q(phase) -> byte, the phase's      */ \
  /* vt+0x88, run for every phase at the update/render sync.               */ \
  F(prepare, Function)                                                        \
  /* The two calls of pass_rain_collision_phase_get() in                   */ \
  /* pass_weathering_heightmap_build, each followed by one load: the top   */ \
  /* ([rax+range_at]), then the bottom ([rax+range_at+4]).                 */ \
  F(reads, std::array<CallSite, 2>)                                           \
  /* In the phase object: the top, then the bottom (two floats, world      */ \
  /* heights), written only by the phase's update.                         */ \
  F(range_at, usize)
LARP_GAME_STRUCT(RainHeightRange, LARP_GAME_HOOKS_RAIN_HEIGHT_RANGE_FIELDS);

/// The video player's statement that a decoded frame is complete, which the
/// texture events hear for the movie's planes: the decoder writes them
/// through pointers it keeps, with no lock.
#define LARP_GAME_HOOKS_VIDEO_PLANES_FIELDS(F)                                \
  /* tex_bink_writeback_frame_planes(player): called at the end of         */ \
  /* tex_bink_decode_frame; covers every present plane of the set just     */ \
  /* decoded. One argument in rcx.                                         */ \
  F(writeback, Function)                                                      \
  /* Offsets in the player: a byte that is 0 when the player has plane     */ \
  /* textures of its own, the state byte and its value while playing, the  */ \
  /* set just decoded (a dword), and the sets' planes: plane p of set i at */ \
  /* sets_at + set_stride * i + plane_stride * p, its pointer (window A)   */ \
  /* at +0 and, present when not 0, its Allocate dword at +8.              */ \
  F(no_textures_at, usize)                                                    \
  F(state_at, usize)                                                          \
  F(playing, u8)                                                              \
  F(set_at, usize)                                                            \
  F(sets_at, usize)                                                           \
  F(set_stride, usize)                                                        \
  F(plane_stride, usize)                                                      \
  /* Sets and planes a set the player has at most. */                         \
  F(sets, u32)                                                                \
  F(planes, u32)
LARP_GAME_STRUCT(VideoPlanes, LARP_GAME_HOOKS_VIDEO_PLANES_FIELDS);

/// Mip streaming's decisions, for the diagnostics counts that follow each
/// mip slot. A mip slot is named by the u16 at texinfo+6, the index into the
/// slot array.
#define LARP_GAME_HOOKS_MIP_COUNTS_FIELDS(F)                                  \
  /* tex_mip_job_add_entry_q(job, texinfo, target, prio) -> u32: adds one  */ \
  /* entry to the job (cur = the slot's +13 byte, wanted = r8b). Returns 0 */ \
  /* added, 1 the job's page budget passed, 2 its ring full.               */ \
  F(add_entry, Function)                                                      \
  /* tex_mip_request_eligible_q(class, slot, job, target, force) -> u8:    */ \
  /* ecx the class key, dx the slot, r8 the job, r9b the target, force on  */ \
  /* the stack; 0 when a job limit is reached or the texture has a job.    */ \
  F(eligible, Function)                                                       \
  /* tex_stream_budget_lower_caps(&saved, shortfall, lo, hi) -> u32:       */ \
  /* lowers the lowest-priority owners' caps one band until the shortfall  */ \
  /* (bytes) is covered.                                                   */ \
  F(lower_caps, Function)                                                     \
  /* tex_stream_records_expire_q(map): ages every record and releases the  */ \
  /* handle of each whose age reached its timeout, through `release`.      */ \
  F(expire, Function)                                                         \
  /* tex_stream_handle_release(&handle): a live handle (low 29 bits        */ \
  /* nonzero) leaves its owner's band; the handle := 0x80000000.           */ \
  F(release, Function)                                                        \
  /* tex_stream_record_init_q(record, handle, band, ...): a stream record  */ \
  /* made (seven arguments, three on the stack, the sixth a float).        */ \
  F(record_init, Function)                                                    \
  /* tex_stream_owner_set_band(owner, band): the owner's band (byte +13    */ \
  /* bits 4-6) moves to dl (0..3, 3 the finest; 4 none).                   */ \
  F(set_band, Function)                                                       \
  /* Offsets in the image: g_tex_mip_slots (a pointer to the 16-byte       */ \
  /* slots: +0 texture, +10 load / +11 drop counters, +12 requested, +13   */ \
  /* last queued, +14 resident), g_tex_mip_class_table (56-byte classes),  */ \
  /* the three job limits (u32 each, 4 apart), g_mem_stream_starved        */ \
  /* (byte). Then g_mem_stream_pressure (byte), its reserve, the pool's    */ \
  /* used and budget (u64 bytes each), g_frame_step_ms_q (u32). Then       */ \
  /* `view`, the streaming tick's viewport (f32 fov, f32 aspect, u32       */ \
  /* width); `scales`, four f32; `mip_bias`, the samplers' global mip bias */ \
  /* (f32); `motion`, the streaming motion state (+0x10 speed, +0x1D the   */ \
  /* demote byte, +0x30 the speed threshold).                              */ \
  F(slots, usize)                                                             \
  F(classes, usize)                                                           \
  F(limits, usize)                                                            \
  F(starved, usize)                                                           \
  F(pressure, usize)                                                          \
  F(reserve, usize)                                                           \
  F(used, usize)                                                              \
  F(budget, usize)                                                            \
  F(step, usize)                                                              \
  F(view, usize)                                                              \
  F(scales, usize)                                                            \
  F(mip_bias, usize)                                                          \
  F(motion, usize)
LARP_GAME_STRUCT(MipCounts, LARP_GAME_HOOKS_MIP_COUNTS_FIELDS);

/// The title's settings manager, through which the layer's settings reach
/// it: at every apply of a settings block, and for a change made while the
/// game runs, by the route the title's own changes take.
#define LARP_GAME_HOOKS_SETTINGS_MANAGER_FIELDS(F)                            \
  /* frame_settings_mgr_apply(manager, settings, flag): copies a settings  */ \
  /* block (0x6F8 bytes) over the manager's current one and applies it.    */ \
  /* The only writer of the current block.                                 */ \
  F(apply, Function)                                                          \
  /* frame_settings_mgr_update(manager), the manager's vt+0x18: commits    */ \
  /* the pending block when its flag is set and clears the flag.           */ \
  F(update, Function)                                                         \
  /* frame_settings_mgr_needs_update(manager) -> bool, vt+0x20: the        */ \
  /* condition of the update's node in a job graph begun every frame.      */ \
  F(needs_update, Function)                                                   \
  /* Offsets in the manager: the current block, the pending block's flag   */ \
  /* (a byte) and the restart-pending flag (a byte; while it is 1 the      */ \
  /* update commits nothing).                                              */ \
  F(current_at, usize)                                                        \
  F(pending_flag_at, usize)                                                   \
  F(restart_flag_at, usize)                                                   \
  /* The manager's vtable slot of frame_settings_mgr_set(manager,          */ \
  /* settings) -> bool: a copy of a changed block becomes the              */ \
  /* restart-pending block when a field of the title's restart list        */ \
  /* differs, the pending block otherwise.                                 */ \
  F(set_slot, usize)
LARP_GAME_STRUCT(SettingsManager, LARP_GAME_HOOKS_SETTINGS_MANAGER_FIELDS);

/// The title's own globals for the world LOD scale and the distance made of
/// it (hle settings `lod_scale_once`): the scale is a f32 at +0xa15e200,
/// reset to 1.0 by the LOD start-up (+0x1df504d) and to 0.0 by a subsystem
/// init (+0x5c7c855), while the layer's `lod_scale` option wanted another
/// value for the whole session. The hold puts that value back where the
/// title's per-frame consumer divides by it. The metres global at +0x6b520b0
/// is written only by the title's settings apply and never clobbered, so the
/// hold never writes it.
///
/// The places and globals are ToLIManl/VIctory-Hydra's (ecbd78be7, "Stage 14"); the code here is ours.
#define LARP_GAME_HOOKS_LOD_SCALE_FIELDS(F)                                   \
  /* Offset in the image of the world LOD scale (a f32). */                   \
  F(scale, usize)                                                             \
  /* Offset in the image of the distance made of it (a f32). */               \
  F(metres, usize)
LARP_GAME_STRUCT(LodScale, LARP_GAME_HOOKS_LOD_SCALE_FIELDS);

/// Title functions xmem_readback_item_alloc_dest_q calls, by offset.
#define LARP_GAME_HOOKS_READBACK_CALLS_FIELDS(F)                              \
  /* fn(format) -> format, for formats 20, 40, 55 and 118. */                 \
  F(substitute, usize)                                                        \
  /* fn(dimension, format, 0) -> blocks. */                                   \
  F(blocks, usize)                                                            \
  /* d3dx_format_bits_per_element_q(format). */                               \
  F(bits, usize)                                                              \
  /* fn(&block) -> getter and fn(item, getter). */                            \
  F(getter, usize)                                                            \
  F(set_getter, usize)                                                        \
  /* tex_readback_copy_wanted_q(attributes, flags). */                        \
  F(copy_wanted, usize)                                                       \
  /* xmem_new16(size). */                                                     \
  F(new16, usize)                                                             \
  /* fn(&item.desc) -> bytes. */                                              \
  F(plain_size, usize)
LARP_GAME_STRUCT(ReadbackCalls, LARP_GAME_HOOKS_READBACK_CALLS_FIELDS);

/// The streaming pager's entry points, which the layer's allocator replaces
/// whole: every call the rest of the title makes into the pager for memory,
/// and the readback's destination. Each `entry` is compared before the
/// replacement's jump is written over it.
#define LARP_GAME_HOOKS_STREAM_PAGER_FIELDS(F)                                \
  /* xmem_pager_init(window_size, pool_size) -> bool: reserves (or takes   */ \
  /* the prereserved) windows, the pool's pages, its view and the copy     */ \
  /* queue; 0 if window A is already set.                                  */ \
  F(init, Function)                                                           \
  /* xmem_pager_alloc_resource_map(cmds, map) -> bool and                  */ \
  /* xmem_pager_free_resource_map(cmds, map), under g_xmem_pager_lock.     */ \
  F(alloc_map, Function)                                                      \
  F(free_map, Function)                                                       \
  /* xmem_pager_span_encode(address, size) -> u64: a read's destination as */ \
  /* a span of pool pages, 0 for none.                                     */ \
  F(span_encode, Function)                                                    \
  /* xmem_readback_item_alloc_dest_q(item) -> i64, and the title functions */ \
  /* it calls.                                                             */ \
  F(readback_dest, Function)                                                  \
  F(readback_calls, ReadbackCalls)                                            \
  /* Offsets in the image of g_xmem_pager_lock and the functions that take */ \
  /* and give it.                                                          */ \
  F(lock, usize)                                                              \
  F(lock_fn, usize)                                                           \
  F(unlock_fn, usize)                                                         \
  /* g_mem_stream_pool_used, g_mem_stream_pool_budget,                     */ \
  /* g_mem_stream_starved, the used count's peak.                          */ \
  F(used, usize)                                                              \
  F(budget, usize)                                                            \
  F(starved, usize)                                                           \
  F(peak, usize)                                                              \
  /* g_mem_stream_category_budgets: ten budgets of eight bytes each. */       \
  F(categories, usize)                                                        \
  /* The windows the boot reserved, whose size overrides the init's        */ \
  /* argument.                                                             */ \
  F(prereserved, usize)                                                       \
  F(prereserved_size, usize)                                                  \
  /* The windows' bases and size. */                                          \
  F(window_a, usize)                                                          \
  F(window_size, usize)                                                       \
  F(window_b, usize)
LARP_GAME_STRUCT(StreamPager, LARP_GAME_HOOKS_STREAM_PAGER_FIELDS);

/// The title's shared tables of views, one per global shader block and frame
/// half (g_desc_global_tables): the first bind of a block in a frame rewrites
/// every entry of its table, then sets the block's byte in
/// g_desc_global_table_written. Nothing orders the threads that record. The
/// console reads the entries when the card runs the draws; we read them when
/// a draw is recorded.
#define LARP_GAME_HOOKS_GLOBAL_TABLES_FIELDS(F)                               \
  /* desc_global_table_bind_gfx_q(context, block) and                      */ \
  /* desc_global_table_bind_compute_q(context, block).                     */ \
  F(binds, std::array<Function, 2>)                                           \
  /* Offset in the image of g_desc_global_table_written, a byte per block  */ \
  /* (bit 0: written this frame), and the number of blocks.                */ \
  F(written, usize)                                                           \
  F(blocks, usize)
LARP_GAME_STRUCT(GlobalTables, LARP_GAME_HOOKS_GLOBAL_TABLES_FIELDS);

/// What describes the title's descriptor tables to the layer. A transient
/// table is filled whole by one of two functions and bound right after; the
/// persistent tables of the global blocks are objects made once at init.
#define LARP_GAME_HOOKS_DESCRIPTOR_TABLES_FIELDS(F)                           \
  /* descriptor_table_fill(binding block, layout, table) (graphics) and    */ \
  /* cctx_descriptor_table_fill_impl (async compute); each writes every    */ \
  /* entry the layout names into the table, which nothing writes after.    */ \
  F(fills, std::array<Function, 2>)                                           \
  /* Offset in the image of g_desc_global_tables, `count` pointers to the  */ \
  /* table objects; of the byte set when all are made; in an object, the   */ \
  /* layout pointer (low two bits the root table index) and the table's    */ \
  /* address.                                                              */ \
  F(objects, usize)                                                           \
  F(count, usize)                                                             \
  F(made, usize)                                                              \
  F(layout_at, usize)                                                         \
  F(table_at, usize)
LARP_GAME_STRUCT(DescriptorTables, LARP_GAME_HOOKS_DESCRIPTOR_TABLES_FIELDS);

/// The render phases of a frame: the stretches the title's render thread and
/// its recording workers record one after another, each a numbered kind of
/// work.
#define LARP_GAME_HOOKS_RENDER_PHASES_FIELDS(F)                               \
  /* frame_render_phase_invoke(phase): calls a phase's function with its   */ \
  /* arguments, on the thread that records the phase into its contexts.    */ \
  F(invoke, Function)                                                         \
  /* The offset of the phase's number (32 bits) in the record it is called */ \
  /* with.                                                                 */ \
  F(id, usize)                                                                \
  /* Our names for the numbers we know. */                                    \
  F(names, std::span<const Tuple2<u32, std::string_view>>)
LARP_GAME_STRUCT(RenderPhases, LARP_GAME_HOOKS_RENDER_PHASES_FIELDS);

/// The instance lists a view's finish job fills on the CPU
/// (HeapEvents::view_finish), as the title's structures hold them.
#define LARP_GAME_HOOKS_VIEW_ITEMS_FIELDS(F)                                  \
  /* Offset in `vis` of the view's id (an i32). */                            \
  F(view_at, usize)                                                           \
  /* g_frameheap_view_cpu_instance_lists (offset in the image): per view,  */ \
  /* list_stride bytes apart, a u32 count at count_at and the address of   */ \
  /* the entries at entries_at.                                            */ \
  F(lists, usize)                                                             \
  F(list_stride, usize)                                                       \
  F(count_at, usize)                                                          \
  F(entries_at, usize)                                                        \
  /* An entry's size, and where it holds its entity. */                       \
  F(entry, usize)                                                             \
  F(entry_entity_at, usize)                                                   \
  /* An entity is passed over when the byte at skip_at has skip_bit. */       \
  F(skip_at, usize)                                                           \
  F(skip_bit, u8)                                                             \
  /* An entity's drawpacket items: a u32 count at item_count_at, their     */ \
  /* addresses from items_at, at most items_most stored; 0 is no item.     */ \
  F(item_count_at, usize)                                                     \
  F(items_at, usize)                                                          \
  F(items_most, usize)                                                        \
  /* The u32 of an item that names its view (the bits from view_shift up)  */ \
  /* and its sub-item (sub_mask at sub_shift).                             */ \
  F(item_key_at, usize)                                                       \
  F(view_shift, u32)                                                          \
  F(sub_shift, u32)                                                           \
  F(sub_mask, u32)                                                            \
  /* An item's per-LOD lists: `lods` addresses from lod_lists_at (0: no    */ \
  /* list), each of as many list_entry-byte entries as the u32 at          */ \
  /* record_count_at of the item's draw record says.                       */ \
  F(lod_lists_at, usize)                                                      \
  F(lods, usize)                                                              \
  F(list_entry, usize)                                                        \
  F(record_count_at, usize)                                                   \
  /* The frame's instance map, which the finish job asks for the slot of   */ \
  /* each listed object whose entity has an item, and asks without an end: */ \
  /* its probe goes on to the next group until it finds the key, so an     */ \
  /* object the map does not hold keeps the job (and with it the frame)    */ \
  /* turning for ever. Offset in the image of the map's u32 count of       */ \
  /* groups (a power of two); its u32 count of entries follows, its        */ \
  /* groups' address at map + 8. A group is map_group bytes: 16 control    */ \
  /* bytes (the hash's low 7 bits, 0x80 empty), then 16 slots of 8 bytes   */ \
  /* whose u32 key comes first.                                            */ \
  F(map, usize)                                                               \
  F(map_group, usize)                                                         \
  /* Where an entry holds the object whose key the job asks for (the       */ \
  /* entity is at entry_entity_at).                                        */ \
  F(entry_object_at, usize)                                                   \
  /* The object's key: its pool's index is the byte at pool_at; the pools' */ \
  /* descriptors are eight bytes apart from `pools` (offset in the image), */ \
  /* each with the pool's base at 0, its u32 stride at pool_stride_at and  */ \
  /* the address of its u32 generations at pool_generations_at. The key is */ \
  /* the object's index in the pool (17 bits), the pool's index (5 bits)   */ \
  /* above it and the index's generation shifted left by five in the top   */ \
  /* ten bits; an entry without an object has key 0x1FFFF.                 */ \
  F(pool_at, usize)                                                           \
  F(pools, usize)                                                             \
  F(pool_stride_at, usize)                                                    \
  F(pool_generations_at, usize)
LARP_GAME_STRUCT(ViewItems, LARP_GAME_HOOKS_VIEW_ITEMS_FIELDS);

/// The frame heaps as the title's globals hold them (offsets in the image),
/// valid once frameheap_init_layout has run.
#define LARP_GAME_HOOKS_FRAME_HEAP_GLOBALS_FIELDS(F)                          \
  /* g_frameheap_base: per heap (index 0 to 5) the current buffer's base,  */ \
  /* eight bytes.                                                          */ \
  F(base, usize)                                                              \
  /* g_frameheap_state: per heap eight bytes, the low dword the bottom     */ \
  /* cursor and the high dword the top cursor (byte offsets from base).    */ \
  F(state, usize)                                                             \
  /* g_frameheap_buffers: per heap buffer_slots buffers of eight bytes,    */ \
  /* buffer_stride apart; a slot past the heap's count is 0.               */ \
  F(buffers, usize)                                                           \
  F(buffer_stride, usize)                                                     \
  F(buffer_slots, usize)                                                      \
  /* Per heap its size in bytes and its count of buffers (u32 each). */       \
  F(sizes, usize)                                                             \
  F(counts, usize)                                                            \
  /* The heaps the CPU writes bottom up and the write-back job writes back */ \
  /* (1 to 3, in R4), and the one only the card writes (4, in R3).         */ \
  F(written_back, std::array<usize, 3>)                                       \
  F(cards, std::array<usize, 1>)                                              \
  /* The gpupool region (in R4): its address and its size in bytes (u64    */ \
  /* each).                                                                */ \
  F(gpupool, usize)                                                           \
  F(gpupool_size, usize)
LARP_GAME_STRUCT(FrameHeapGlobals, LARP_GAME_HOOKS_FRAME_HEAP_GLOBALS_FIELDS);

/// The transient pool (R2) and what the enqueues read of its pages.
#define LARP_GAME_HOOKS_TRANSIENT_PAGES_FIELDS(F)                             \
  /* Offsets in the image: g_transient_pool_base (u64, page 0's address),  */ \
  /* g_transient_pool_size (u64 bytes), g_transient_page_count and         */ \
  /* g_transient_page_size (u32 each).                                     */ \
  F(pool_base, usize)                                                         \
  F(pool_size, usize)                                                         \
  F(page_count, usize)                                                        \
  F(page_size, usize)                                                         \
  /* In a submit batch: its first entry. In an entry: the next entry and   */ \
  /* the head of its freed page chain (both chains end at 0). In a page    */ \
  /* record: the next record and the page's memory.                        */ \
  F(batch_entries_at, usize)                                                  \
  F(entry_next_at, usize)                                                     \
  F(entry_freed_at, usize)                                                    \
  F(page_next_at, usize)                                                      \
  F(page_memory_at, usize)                                                    \
  /* In an entry: the head of the chain of pages first taken while it was  */ \
  /* its context's newest entry; in a page record: the next on that chain. */ \
  F(entry_taken_at, usize)                                                    \
  F(page_next_taken_at, usize)                                                \
  /* In a context's page state (cmdbuf): the current page record (0 none), */ \
  /* the top-down cursor (a pointer) and the bytes left (u32).             */ \
  F(page_at, usize)                                                           \
  F(cursor_at, usize)                                                         \
  F(left_at, usize)                                                           \
  /* The granule of the trim before a keep-enqueue: the cursor is lowered  */ \
  /* by min(cursor % trim, bytes left).                                    */ \
  F(trim, usize)                                                              \
  /* In a graphics context: its page state, and the byte                   */ \
  /* gctx_end_phase_submit acts on when it is submit_flag.                 */ \
  F(context_cmdbuf_at, usize)                                                 \
  F(submit_flag_at, usize)                                                    \
  F(submit_flag, u8)
LARP_GAME_STRUCT(TransientPages, LARP_GAME_HOOKS_TRANSIENT_PAGES_FIELDS);

/// A material's constant instances in the matcb pool. P = *material, S = *P;
/// the handles H at handles_at in the material (16 bytes each, {ptr, stamp};
/// 0 none): block i at H[i], the texture-index table at H[n] when the table
/// has slots.
#define LARP_GAME_HOOKS_MATERIAL_INSTANCES_FIELDS(F)                          \
  F(handles_at, usize)                                                        \
  F(handle, usize)                                                            \
  F(stamp_at, usize)                                                          \
  /* In S: n, the count of constant blocks (a byte); the pointer to their  */ \
  /* sizes (u16 each); the pointer to the parameter table, whose entry for */ \
  /* parameter p (from 1) is at param_stride * (p - 1) and holds its       */ \
  /* block's index (u16) at param_block_at.                                */ \
  F(block_count_at, usize)                                                    \
  F(block_sizes_at, usize)                                                    \
  F(params_at, usize)                                                         \
  F(param_stride, usize)                                                      \
  F(param_block_at, usize)                                                    \
  /* In a parameter's record: its kind (a byte) at param_kind_at;          */ \
  /* param_constant is a constant parameter, whose bytes lie in a block.   */ \
  F(param_kind_at, usize)                                                     \
  F(param_constant, u8)                                                       \
  /* In P: t, the texture-index table's slots (a byte; 4 bytes each). */      \
  F(table_slots_at, usize)                                                    \
  F(table_slot, usize)                                                        \
  /* g_desc_view_index_base: the record of view slot 0, from which a       */ \
  /* table's slot numbers count in records.                                */ \
  F(view_index_base, usize)                                                   \
  /* In the bind descriptor (bytes): the table's root constant             */ \
  /* (no_root_constant: none) and its view flag; then the count c of       */ \
  /* texture indices, the c indices, the count m of blocks and the m block */ \
  /* indices.                                                              */ \
  F(bind_root_at, usize)                                                      \
  F(bind_view_at, usize)                                                      \
  F(bind_textures_at, usize)                                                  \
  F(no_root_constant, u8)
LARP_GAME_STRUCT(MaterialInstances, LARP_GAME_HOOKS_MATERIAL_INSTANCES_FIELDS);

/// The record pool (R3) as gpupool_record48_rebuild_q writes it.
#define LARP_GAME_HOOKS_RECORD_POOL_FIELDS(F)                                 \
  /* In the set: the word that is negative when a record is to be written  */ \
  /* (i64).                                                                */ \
  F(rebuild_at, usize)                                                        \
  /* The bits of the return value that are the record's index. */             \
  F(index_mask, u64)                                                          \
  /* Offset in the image of the pool's descriptor Q (a pointer); in Q the  */ \
  /* records' base (a pointer) and their stride (u32); a record's size.    */ \
  F(pool, usize)                                                              \
  F(records_at, usize)                                                        \
  F(stride_at, usize)                                                         \
  F(record, usize)
LARP_GAME_STRUCT(RecordPool, LARP_GAME_HOOKS_RECORD_POOL_FIELDS);

/// The title's statements that a range of its graphics heap (regions R2 to
/// R4) is written, for the heap as a card buffer. Each function is reached
/// only by direct calls, a function pointer or a jump to its entry, and none
/// has an inlined copy, so a detour at the entry sees every call.
#define LARP_GAME_HOOKS_HEAP_EVENTS_FIELDS(F)                                 \
  /* xmem_cache_writeback_range(address, len) -> u64: the only cache       */ \
  /* write-back form for R4; [address, address + len) is final at the      */ \
  /* call.                                                                 */ \
  F(writeback, Function)                                                      \
  /* frameheap_flip(): moves each frame heap to its next buffer; at its    */ \
  /* entry base and cursors of the ending frame still stand.               */ \
  F(flip, Function)                                                           \
  /* frame_gpuqueue_enqueue_lists(batch, ...) -> u64: the graphics queue's */ \
  /* enqueue. At its entry the pages on the freed chains of the batch's    */ \
  /* entries are final.                                                    */ \
  F(enqueue_lists, Function)                                                  \
  /* frame_gpuqueue_enqueue_batch(queue, batch, ...) -> u64: the compute   */ \
  /* queues' enqueue; the same chains.                                     */ \
  F(enqueue_batch, Function)                                                  \
  /* frame_gpuqueue_discard_batch_items_q(queue, batch) -> u64: a batch    */ \
  /* that is never executed; its pages go back to the free list.           */ \
  F(discard_batch, Function)                                                  \
  /* gctx_kick_q(cmdbuf, &token, ctx) -> u64: a graphics context's         */ \
  /* mid-frame enqueue that keeps its page; then calls enqueue_lists.      */ \
  F(kick, Function)                                                           \
  /* cctx_kick_async_q(cmdbuf, &token, cctx) -> u64: an async compute      */ \
  /* context's enqueue that keeps its page; the batch may be enqueued      */ \
  /* later on another thread.                                              */ \
  F(kick_async, Function)                                                     \
  /* gctx_end_phase_submit(ctx): when the context's flag byte at           */ \
  /* submit_flag_at is 1, closes its lists and calls enqueue_lists.        */ \
  F(end_phase_submit, Function)                                               \
  /* The writers of material constants in the matcb pool (R3), each        */ \
  /* fn(material, ...), whose bytes are final at their return: the         */ \
  /* instances' create, set of one constant parameter, copy of one         */ \
  /* parameter from another material, set of one texture index, rebuild    */ \
  /* of the texture-index table.                                           */ \
  F(material_create, Function)                                                \
  F(material_set_param, Function)                                             \
  F(material_copy_param, Function)                                            \
  F(material_set_texture, Function)                                           \
  F(material_rebuild_textures, Function)                                      \
  /* gbuf_material_bind_instances_q(material, ctx, descriptor): binds the  */ \
  /* table and the blocks the descriptor names and stamps each named       */ \
  /* handle with the frame counter. Once per draw.                         */ \
  F(material_bind, Function)                                                  \
  /* sub_144EE0570(geometry, record, ..): writes one 116-byte ray-tracing  */ \
  /* hit record; the record's dword at hit_table_at is not 0 when it names */ \
  /* the material's texture-index table. Diagnostics builds only.          */ \
  F(hit_record, Function)                                                     \
  F(hit_table_at, usize)                                                      \
  /* gpupool_record48_rebuild_q(set) -> u64: writes one 48-byte record of  */ \
  /* the record pool (R3) when the set's word at rebuild_at is negative.   */ \
  F(record_rebuild, Function)                                                 \
  /* drawpacket_build(item, model, u8, u32, u8 on the stack) -> u64:       */ \
  /* writes the 92-byte draw record (heap 1, top down); nothing writes it  */ \
  /* back.                                                                 */ \
  F(drawpacket_build, Function)                                            \
  /* frameheap_view_finish_fill_items(vis) -> u64: the first call of a     */ \
  /* view's finish job; at its return the view's per-LOD instance lists    */ \
  /* (frame heap 5) are final. It ends in a jump to another function.      */ \
  F(view_finish, Function)                                                    \
  F(view_items, ViewItems)                                                    \
  F(frame_heaps, FrameHeapGlobals)                                            \
  F(transient, TransientPages)                                                \
  F(materials, MaterialInstances)                                             \
  F(record_pool, RecordPool)                                                  \
  /* Offset in the drawpacket item of the 92-byte record's address, and    */ \
  /* the record's size.                                                    */ \
  F(draw_record_at, usize)                                                    \
  F(draw_record, usize)
LARP_GAME_STRUCT(HeapEvents, LARP_GAME_HOOKS_HEAP_EVENTS_FIELDS);

/// TEMPORARY (phone audio): the title's speech functions, detoured in a
/// diagnostics build to log each line played and each change of a speech
/// sound's prepare result.
#define LARP_GAME_HOOKS_SPEECH_FIELDS(F)                                      \
  /* aud_speech_line_play_q(line, params) -> byte; 0 is failure. */           \
  F(line_play, Function)                                                      \
  /* aud_speech_prepare_sound_q(owner, slot, a3) and its override          */ \
  /* aud_speech_prepare_with_dsp_q: 0 ready, 1 pending, 2 failed.          */ \
  F(prepare_sound, Function)                                                  \
  F(prepare_with_dsp, Function)
LARP_GAME_STRUCT(Speech, LARP_GAME_HOOKS_SPEECH_FIELDS);

/// The audio mixer's lock leak, and the title's mode without an audio output
/// (apps/larp hooks.cpp `audio_mix_unlock`).
///
/// `aud_mix_output_streams_q(manager, params)` (title+0x526_7720) takes the
/// stream manager's lock and, when the manager has no output stream
/// (`manager+0x52C` is 0), returns at once without giving it back. Every
/// engine update (on a job worker) calls it last. The manager has no stream
/// when the title's setup of the default playback device failed: the engine
/// then runs in its mode without an output. Its first update leaves the lock
/// held by the job worker, the audio thread waits for it forever, nothing
/// empties the effect command buffers the game thread fills each tick, and
/// the title breaks once one is full, about 15 s in. On the console the setup
/// does not fail, so the path is not taken. The early return is pointed at
/// the function's own unlocking exit, which ends the same way otherwise: the
/// title then runs, without sound, and the layer says so when it enters that
/// mode. SpatialAudioInit (hle spatial_fallback in the Rust) diagnoses the
/// failing COM call and recovers; AudioMixUnlock remains the last-resort
/// deadlock guard if no endpoint supports spatial audio.
#define LARP_GAME_HOOKS_AUDIO_MIX_UNLOCK_FIELDS(F)                            \
  /* Offset in the image of the early return's `je rel32` (after the lock  */ \
  /* and `cmp dword [rdi+52Ch], 0`), with its bytes.                       */ \
  F(rva, usize)                                                               \
  F(bytes, std::array<u8, 6>)                                                 \
  /* Offset in the image of the function's unlocking exit (`mov rcx, rdi`, */ \
  /* the epilogue, `vzeroupper` and a jump to the unlock), with all its    */ \
  /* bytes. The early return's epilogue is the same but for the unlock, so */ \
  /* the frame is as the exit expects it.                                  */ \
  F(tail, usize)                                                              \
  F(tail_bytes, std::array<u8, 30>)                                           \
  /* aud_engine_set_no_output_q(engine, on): `on` (dl) 1 when the title    */ \
  /* gives up on an output, 0 when it has one again; hooked to say so,     */ \
  /* every register kept.                                                  */ \
  F(no_output, Function)
struct AudioMixUnlock {
  LARP_GAME_STRUCT_BODY(AudioMixUnlock, LARP_GAME_HOOKS_AUDIO_MIX_UNLOCK_FIELDS)

  /// The `je rel32` that goes to `tail` in place of `bytes`; nullopt if the
  /// distance does not fit.
  [[nodiscard]] constexpr std::optional<std::array<u8, 6>> patched() const noexcept {
    const i64 d = static_cast<i64>(tail) - (static_cast<i64>(rva) + 6);
    if (d < INT32_MIN || d > INT32_MAX) return std::nullopt;
    const u32 rel = static_cast<u32>(static_cast<i32>(d));
    return std::array<u8, 6>{0x0F, 0x84, static_cast<u8>(rel), static_cast<u8>(rel >> 8),
                             static_cast<u8>(rel >> 16), static_cast<u8>(rel >> 24)};
  }
};

/// The title's spatial audio endpoint initializer (title+0x1E7_F580), called
/// from the engine's device setup with the selected `IMMDevice*`. When the
/// byte at `force_stereo_rva` is non-zero, the initializer forces stereo
/// format selection. Detoured by the Rust's hle `spatial_fallback` to
/// diagnose COM failures and fall back to a working endpoint.
#define LARP_GAME_HOOKS_SPATIAL_AUDIO_INIT_FIELDS(F)                          \
  /* aud_spatial_init_q(this, device, headphones, device_changed, config)  */ \
  /* -> u32 (rcx, rdx, r8d, r9d, [rsp+0x28]; 1 on success, 0 on failure).  */ \
  F(init, Function)                                                           \
  /* Offset in the image of the title's u8 force-stereo flag. */              \
  F(force_stereo_rva, usize)
LARP_GAME_STRUCT(SpatialAudioInit, LARP_GAME_HOOKS_SPATIAL_AUDIO_INIT_FIELDS);

/// The title's first-person view, which no control of its reaches (the
/// Rust's hle `firstperson`). Its field of view stays the title's (issue
/// #490): the hook holds a view mode and reaches nothing of the camera
/// picked.
#define LARP_GAME_HOOKS_FIRST_PERSON_FIELDS(F)                                \
  /* The camera selector, on the title's camera thread: it picks the       */ \
  /* first-person camera when the title's own test finds the view mode 2.  */ \
  /* Its arguments are not known: the hook keeps every register.           */ \
  F(select, Function)                                                         \
  /* Offset in the image of the accessor (no arguments) of the object that */ \
  /* holds the view mode, a u32 at view_mode_at in it.                     */ \
  F(view_state, usize)                                                        \
  F(view_mode_at, usize)
LARP_GAME_STRUCT(FirstPerson, LARP_GAME_HOOKS_FIRST_PERSON_FIELDS);

/// The title's fence wait and its default comparison helper.
#define LARP_GAME_HOOKS_FENCE_WAIT_FIELDS(F) \
  F(wait, Function)                          \
  F(default_compare, usize)
LARP_GAME_STRUCT(FenceWait, LARP_GAME_HOOKS_FENCE_WAIT_FIELDS);

/// The hooks of one build. A part the build has none of is nullopt/nullptr.
#define LARP_GAME_HOOKS_HOOKS_FIELDS(F)                                       \
  /* BLAKE3 of the original executable, hex. */                               \
  F(blake3, std::string_view)                                                 \
  F(pieces, std::optional<Pieces>)                                            \
  F(streamed, std::optional<StreamedChunks>)                                  \
  F(stream_pager, std::optional<StreamPager>)                                 \
  F(render_phases, std::optional<RenderPhases>)                               \
  /* frame_render_phases_create(): builds every render phase once, in the  */ \
  /* session start; ends by waiting for all its pipeline jobs.             */ \
  F(render_phases_create, std::optional<Function>)                            \
  /* frame_game_state_ingame_tick_q(state): one frame of the game in play, */ \
  /* on the title's update thread. The loading screen does not come        */ \
  /* through it.                                                           */ \
  F(ingame_tick, std::optional<Function>)                                     \
  /* frame_post_frame_token(token): the render thread, at the start of     */ \
  /* each of its frames, posts the frame's token item to the submit        */ \
  /* thread; token 0 runs the item as WaitFrameEventX(origin).             */ \
  F(post_frame_token, std::optional<Function>)                                \
  F(fence_wait, std::optional<FenceWait>)                                     \
  F(global_tables, std::optional<GlobalTables>)                               \
  F(descriptor_tables, std::optional<DescriptorTables>)                       \
  F(wcheap, std::optional<WcHeapWrites>)                                      \
  F(upscaler_mode, std::optional<UpscalerMode>)                               \
  F(capacities, std::optional<Capacities>)                                    \
  /* The title's 16-bit range allocator: its slot ensure wrapped in the    */ \
  /* allocator's own lock, and its free-node check made to reject the -1   */ \
  /* link (issue #395, apps/larp hooks.cpp `range_allocator`).             */ \
  F(range_allocator, std::optional<RangeAllocator>)                           \
  /* More recording threads than the build's five (subrender.h). */           \
  F(subrender, const ::larp::game::subrender::Subrender*)                     \
  F(viewports, std::optional<Viewports>)                                      \
  /* xmem_alloc_wc_256_or_break(size) -> address: a block of ray-tracing   */ \
  /* structure memory from the write-combined heap. Detoured with          */ \
  /* bvh_free, or neither is.                                              */ \
  F(bvh_alloc, std::optional<Function>)                                       \
  /* xmem_free_bvh(memory): gives the memory of a ray-tracing structure    */ \
  /* back; every caller delays it past the GPU's last use.                 */ \
  F(bvh_free, std::optional<Function>)                                        \
  /* Offset in the image of g_mem_bvh_arena_q: the structure arena, an     */ \
  /* allocator object whose vtable entry +0x48 (this, address) returns the */ \
  /* size of the range handed out there (0 for none) and entry +0xC0       */ \
  /* whether the address lies in its block.                                */ \
  F(bvh_arena, std::optional<usize>)                                          \
  /* Offset in the image of g_mem_bvh_alloc_fail_count_q: two qwords       */ \
  /* counting the title's failed allocations of structure memory.          */ \
  F(bvh_alloc_fail, std::optional<usize>)                                     \
  /* desc_view_pool_free(slot): gives a slot of the view heap's pool of    */ \
  /* single views back by storing the free list's link into the first      */ \
  /* dword of the slot's 32-byte record; no device call.                   */ \
  F(view_pool_free, std::optional<Function>)                                  \
  /* tex_stream_band_from_thresholds(d2, thresholds, n, scale) -> band     */ \
  /* (xmm0, rdx, r8d, xmm3; the band in eax): the one place every streamed */ \
  /* texture's band is chosen. Replaced whole.                             */ \
  F(stream_band, std::optional<Function>)                                     \
  F(settings, std::optional<SettingsManager>)                                 \
  /* The title's world LOD scale and the metres global beside it, which    */ \
  /* the layer's `lod_scale` option holds (apps/larp hooks.cpp             */ \
  /* `lod_scale`).                                                         */ \
  F(lod_scale, std::optional<LodScale>)                                       \
  F(copy_back, std::optional<CopyBack>)                                       \
  F(mip_counts, std::optional<MipCounts>)                                     \
  F(video_planes, std::optional<VideoPlanes>)                                 \
  F(heap_events, std::optional<HeapEvents>)                                   \
  F(rain_height_range, std::optional<RainHeightRange>)                        \
  F(speech, std::optional<Speech>)                                            \
  F(audio_mix_unlock, std::optional<AudioMixUnlock>)                          \
  F(spatial_audio_init, std::optional<SpatialAudioInit>)                      \
  F(first_person, std::optional<FirstPerson>)                                 \
  /* Offsets in the image of `mov r8d, 10h` (41 B8 10 00 00 00), the       */ \
  /* alignment each function that uploads a constant buffer passes to the  */ \
  /* transient pool's allocator. With 100h the constants lie on 256 bytes, */ \
  /* which a constant buffer view on the PC must.                          */ \
  F(constant_alignments, std::span<const usize>)
LARP_GAME_STRUCT(Hooks, LARP_GAME_HOOKS_HOOKS_FIELDS);

/// The hooks of the build with this BLAKE3 hash (ASCII case-insensitive), or
/// nullptr if we have none for it.
[[nodiscard]] const Hooks* hooks(std::string_view blake3_hex) noexcept;

}  // namespace larp::game::hooks
