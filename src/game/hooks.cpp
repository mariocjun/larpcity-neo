// The hooks of each build we know (hooks.rs). Every rva, byte and offset is
// as in the Rust table; the members are in declaration order.
#include "larp/game/hooks.h"

#include <array>
#include <optional>
#include <span>
#include <string_view>

#include "larp/core/base.h"
#include "larp/game/builds.h"
#include "larp/game/subrender.h"

// Non-empty static slices of bytes and of offsets (an empty one is `{}`).
#define B(...) (::larp::game::detail::slice<::larp::u8, __VA_ARGS__>())
#define U(...) (::larp::game::detail::slice<::larp::usize, __VA_ARGS__>())
#define CALL(rva_, ...) \
  CallSite { .rva = rva_, .bytes = {{__VA_ARGS__}} }

namespace larp::game::hooks {
namespace {

constexpr Function fn(usize rva, std::span<const u8> entry,
                      std::span<const usize> rip_relative = {}) noexcept {
  return Function{.rva = rva, .entry = entry, .rip_relative = rip_relative};
}

constexpr Load LOADS[] = {
    // sub_140033CC0, twice.
    {0x003'3EF9, B(0x48, 0x8B, 0x50, 0x18), B(0x48, 0x8B, 0x50, 0x38)},
    {0x003'433E, B(0x49, 0x8B, 0x51, 0x18), B(0x49, 0x8B, 0x51, 0x38)},
    // sub_1409D3540.
    {0x09D'3995, B(0x48, 0x8B, 0x50, 0x18), B(0x48, 0x8B, 0x50, 0x38)},
    // xmem_vglass_draw_vertex_copy_q.
    {0x0EF'5F6F, B(0x48, 0x8B, 0x50, 0x18), B(0x48, 0x8B, 0x50, 0x38)},
    // sub_14141F930.
    {0x142'01C5, B(0x48, 0x8B, 0x56, 0x18), B(0x48, 0x8B, 0x56, 0x38)},
    // sub_1439DAA00.
    {0x39D'B069, B(0x49, 0x8B, 0x57, 0x18), B(0x49, 0x8B, 0x57, 0x38)},
    // xmem_vglass_entry_draw_vertex_copy_q.
    {0x39D'B2F6, B(0x48, 0x8B, 0x57, 0x18), B(0x48, 0x8B, 0x57, 0x38)},
    // gbuf_thread_ring_draw_all_q.
    {0x3A0'0EFC, B(0x48, 0x8B, 0x50, 0x18), B(0x48, 0x8B, 0x50, 0x38)},
    // pass_geom_draw_vb_override_q (displacement at +4).
    {0x43C'5937, B(0x49, 0x8B, 0x54, 0x24, 0x18), B(0x49, 0x8B, 0x54, 0x24, 0x38)},
    // gctx_bind_vpull_vb_and_ib_q.
    {0x4B9'5C27, B(0x48, 0x8B, 0x57, 0x18), B(0x48, 0x8B, 0x57, 0x38)},
    // pass_vfxvbuffer_draw_geom_cb.
    {0x4E9'6CBB, B(0x48, 0x8B, 0x50, 0x18), B(0x48, 0x8B, 0x50, 0x38)},
    // sub_144F80120.
    {0x4F8'01C6, B(0x48, 0x8B, 0x50, 0x18), B(0x48, 0x8B, 0x50, 0x38)},
    // The compute setter's one caller.
    {0x325'A33B, B(0x48, 0x8B, 0x50, 0x18), B(0x48, 0x8B, 0x50, 0x38)},
};

constexpr Tuple2<u32, std::string_view> PHASE_NAMES[] = {
    {1, "lighting"},
    {2, "radar"},
    {6, "video"},
    {7, "script"},
    {9, "trees"},
    {10, "scene"},
    {11, "scene, water"},
    {15, "scene, post effects"},
    {17, "water surface"},
    {18, "reflection map"},
    {19, "indirect lighting"},
    {21, "paraboloid shadows"},
    {22, "cascade shadows"},
    {23, "cascade shadows 0"},
    {24, "cascade shadows 1"},
    {25, "cascade shadows 2"},
    {26, "cascade shadows 3"},
    {29, "phone"},
    {30, "hud"},
    {31, "front end"},
    {32, "preamble"},
    {33, "terrain virtual texture"},
    {34, "height map"},
    {35, "g-buffer"},
    {38, "ped damage"},
    {40, "rain update"},
    {41, "rain collision map"},
    {43, "mirror reflection"},
    {44, "trail map"},
    {45, "meshlet flush"},
    {46, "ray-traced local shadows"},
    {47, "ray-traced directional shadows"},
    {48, "hair cascade shadows"},
    {59, "lens distortion"},
    {62, "begin of the frame's draws"},
    {64, "end of the frame's draws"},
    {65, "g-buffer, depth prepass"},
    {66, "g-buffer, first"},
    {69, "g-buffer, batch lod"},
    {70, "g-buffer, lod"},
    {73, "g-buffer, cutout"},
    {74, "g-buffer, decals"},
    {76, "g-buffer, trees"},
    {77, "g-buffer, grass"},
    {79, "g-buffer, hair"},
    {82, "g-buffer, last"},
};

constexpr Hooks HOOKS[] = {Hooks{
    .blake3 = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    .pieces = Pieces{
        // Three pushes.
        .create = fn(0x006'DC20, B(0x41, 0x57, 0x41, 0x56, 0x56)),
        // Three pushes.
        .lock = fn(0x512'1690, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        // Three pushes and the frame's allocation.
        .graphics_root_view = fn(0x4F8'0240, B(0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20)),
        // The load of window A's base, RIP-relative.
        .compute_root_view = fn(0x248'FF90, B(0x4C, 0x8B, 0x0D, 0x29, 0xDB, 0x98, 0x07), U(3)),
        // Three pushes.
        .bvh_geometry = fn(0x4EE'0430, B(0x41, 0x57, 0x41, 0x56, 0x56)),
        // Four pushes.
        .uav_alias = fn(0x06E'B570, B(0x41, 0x56, 0x56, 0x57, 0x53)),
        .loads = LOADS,
        .calls = PiecesCalls{
            .alloc_gpu_memory = 0x247'4690,
            .free_gpu_memory = 0x010'86B0,
            .wants_d3d_resource = 0x55A'C2B0,
            .check_hresult = 0x4E9'B660,
            .view_pool_alloc = 0x006'DE60,
            .transient_page_release = 0x4DA'9F50,
            .plane_layout = 0x512'1980,
            .bits_per_element = 0x4D9'F3C0,
            .new_rw = 0x06E'BAA0,
            .alias_make_views = 0x06E'B6B0,
            .alias_views_release = 0x119'0230,
            .buffer_release = 0x4FA'F600,
        },
        .globals = PiecesGlobals{
            .device = 0x75D'F048,
            .device_main = 0x875'9D00,
            .resource_iid = 0x63F'A690,
            .buffer_desc = 0x615'C080,
            .window_a = 0x9E1'DAC0,
            .window_size = 0x9E1'DAC8,
            .window_b = 0x9E1'DAD0,
            .placed_vtable = 0x61E'0350,
            .vertex_vtable = 0x65F'6FB0,
        },
        .graphics_address_at = 0xDA40,
        .graphics_size_at = 0xDA60,
        .graphics_dirty_at = 0x24,
        .graphics_page_at = 0x4'7A00,
        .compute_address_at = 0xDAC0,
        .compute_size_at = 0xDAE0,
        .compute_dirty_at = 0x1'252C,
    },
    .streamed = StreamedChunks{
        // The load of window A's base, RIP-relative (then the compare with
        // window B's, a short branch and a return).
        .place = fn(0x50F'75C0, B(0x48, 0x8B, 0x05, 0xF9, 0x64, 0xD2, 0x04), U(3)),
        // The frame's allocation.
        .release = fn(0x4F8'EB60, B(0x48, 0x81, 0xEC, 0x98, 0x00, 0x00, 0x00)),
        // Five pushes.
        .release_map = fn(0x4F8'EA40, B(0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53)),
        .window_a = 0x9E1'DAC0,
        .window_size = 0x9E1'DAC8,
        .window_b = 0x9E1'DAD0,
        // Each begins with four pushes (r15, r14, r13, r12).
        .vertex_copy_fills = {{
            fn(0x9B'1CC0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54)),
            fn(0xF8'33E0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54)),
            fn(0x336'1680, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54)),
        }},
    },
    .stream_pager = StreamPager{
        // Four pushes (r15, r14, r13, r12).
        .init = fn(0x1E6'C110, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54)),
        // Four pushes (r14, rsi, rdi, rbx).
        .alloc_map = fn(0x14'C640, B(0x41, 0x56, 0x56, 0x57, 0x53)),
        // Three pushes (r15, r14, r13).
        .free_map = fn(0x4F8'ED40, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        // Four pushes (r14, rsi, rdi, rbx).
        .span_encode = fn(0x4FF'D920, B(0x41, 0x56, 0x56, 0x57, 0x53)),
        // Six pushes (r15, r14, rsi, rdi, rbp, rbx).
        .readback_dest = fn(0x97'99E0, B(0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53)),
        .readback_calls = ReadbackCalls{
            .substitute = 0x248'4B20,
            .blocks = 0x515'1F10,
            .bits = 0x4D9'F3C0,
            .getter = 0x97'9BC0,
            .set_getter = 0x19'C380,
            .copy_wanted = 0x4F6'68F0,
            .new16 = 0x4F9'7130,
            .plain_size = 0x97'9820,
        },
        .lock = 0x71B'FAD8,
        .lock_fn = 0x4B40,
        .unlock_fn = 0x4D9'DAB0,
        .used = 0x98D'26D8,
        .budget = 0x9C3'E060,
        .starved = 0x98D'26D0,
        .peak = 0x75D'DB98,
        .categories = 0x98D'26E0,
        .prereserved = 0x71B'F970,
        .prereserved_size = 0x71B'F980,
        .window_a = 0x9E1'DAC0,
        .window_size = 0x9E1'DAC8,
        .window_b = 0x9E1'DAD0,
    },
    .render_phases = RenderPhases{
        // Two loads from the record (`mov edx, [rcx+18h]`, `mov rax,
        // [rcx+8]`); a third and a jump follow.
        .invoke = fn(0x43C'3890, B(0x8B, 0x51, 0x18, 0x48, 0x8B, 0x41, 0x08)),
        .id = 0x1C,
        .names = PHASE_NAMES,
    },
    // `push r15`, `push r14`, `push rsi`, `push rdi`; `push rbx` and
    // `sub rsp, 40h` follow.
    .render_phases_create = fn(0x1D8'7EF0, B(0x41, 0x57, 0x41, 0x56, 0x56, 0x57)),
    // `push rsi`, `sub rsp, 30h`; `mov rsi, rcx` and a call follow.
    .ingame_tick = fn(0x81'2620, B(0x56, 0x48, 0x83, 0xEC, 0x30)),
    // `sub rsp, 58h`, `mov rax, cs:g_frame_index`.
    .post_frame_token = fn(0x248'44D0,
                           B(0x48, 0x83, 0xEC, 0x58, 0x48, 0x8B, 0x05, 0x2D, 0x9E, 0x86, 0x04),
                           U(7)),
    .fence_wait = FenceWait{
        // Eight pushes and `sub rsp, 58h`.
        .wait = fn(0x4FB'0AD0,
                   B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x58)),
        .default_compare = 0x10'A330,
    },
    .global_tables = GlobalTables{
        // Each begins with four pushes (r15, r14, r13, r12).
        .binds = {{
            fn(0x4D'5880, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54)),
            fn(0x10'2830, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54)),
        }},
        .written = 0x765'1190,
        .blocks = 62,
    },
    .descriptor_tables = DescriptorTables{
        // Each begins with eight pushes and the frame's allocation; the
        // first four pushes (r15, r14, r13, r12) are displaced.
        .fills = {{
            fn(0x4D9'EFD0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54)),
            fn(0x4EE'C8E0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54)),
        }},
        .objects = 0x765'0D90,
        .count = 124,
        .made = 0x765'118C,
        .layout_at = 8,
        .table_at = 0x10,
    },
    .wcheap = WcHeapWrites{
        // Three pushes and the frame's allocation.
        .ring_lock = fn(0x512'1550, B(0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20)),
        // The lock kept in r8, the load of its unmap resource.
        .unlock = fn(0x4E8'ABE0, B(0x49, 0x89, 0xC8, 0x48, 0x8B, 0x49, 0x10)),
        // A push and the frame's allocation.
        .release = fn(0x4FA'FE10, B(0x56, 0x48, 0x83, 0xEC, 0x20)),
        // Three pushes.
        .ring_fill = fn(0x249'59D0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x54)),
        .taken_rings = {{
            // sub_145D158A0(sim), the shallow-water simulation's two rings.
            // Three pushes and the frame's allocation.
            fn(0x5D1'58A0, B(0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00)),
            // gbuf_rtobj_create_instance_rings_q(object).
            // Four pushes (r15, r14, r13, r12).
            fn(0x22'C990, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54)),
            // gbuf_ring_create_rw_uav3_q(ring, count, stride).
            // Three pushes and the frame's allocation.
            fn(0x15E'1170, B(0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x60)),
            // `gbuf_ring_1498FB580_create`: ring 1498FB580's three members
            // and nothing else; one caller. Its window opens in the game
            // tick and closes before the frame that names the member is
            // recorded. Three pushes and the frame's allocation.
            fn(0xCB'C970, B(0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x50)),
        }},
        .object_rings = {{
            // `gbuf_rec64_ring_create`: the rec64 ring's two members.
            // Two pushes and the frame's allocation.
            fn(0xCB'BFE0, B(0x56, 0x57, 0x48, 0x83, 0xEC, 0x58)),
        }},
        // A push and the frame's allocation.
        .buffer_release = fn(0x4FA'FDB0, B(0x56, 0x48, 0x83, 0xEC, 0x40)),
        .watched_rings = WatchedRings{
            // ymmword_147BE0328 (per-entity slots), g_gbuf_ring_14AB56208_q
            // (fire voxel records).
            .rings = U(0x7BE'0328, 0xAB5'6208),
            .thread_flags = 0x12D8,
            .thread_mask = 6,
            // g_frame_game_tick_count, g_frame_tick_count_render_ptr.
            .live_counter = 0xABC'E29C,
            .snapshot_counter = 0xABC'E2A8,
        },
    },
    .upscaler_mode = UpscalerMode{
        // The frame's allocation and the compare of the caps' guard byte,
        // RIP-relative (an 8-bit immediate after it).
        .pick = fn(0x7E'93F0,
                   B(0x48, 0x83, 0xEC, 0x28, 0x80, 0x3D, 0x6D, 0xF0, 0x3A, 0x07, 0x00), U(6)),
        .caps = 0x7B9'846C,
        // push r14, rsi, rdi, rbx.
        .render_size = fn(0x28E'F680, B(0x41, 0x56, 0x56, 0x57, 0x53)),
        // push rsi; sub rsp, 0x210.
        .reset_sizes = fn(0x261'92A0, B(0x56, 0x48, 0x81, 0xEC, 0x10, 0x02, 0x00, 0x00)),
        .reset_request = 0x75D'E420,
    },
    .capacities = Capacities{
        .wc_heap = {{{0x618'6268, 0x4FD0'0000}, {0x618'62B8, 0x8970'0000}}},
        .wc_heap_allocator = 0x71C'2808,
        // Four pushes and the frame's allocation.
        .wc_heap_alloc = fn(0x221'A620, B(0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28)),
        // Three pushes and the frame's allocation.
        .wc_heap_free = fn(0x53E'A000, B(0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20)),
        .alias_pages = {{{0x1D4'88AC, 0xB8, 0x1290}, {0x1D4'88B1, 0xBE, 0x2C60}}},
        .alias_page_table = 0x75E'AEE0,
        .alias_page_table_uses = {{
            {0x247'3FA1, {{0x4C, 0x8D, 0x1D}}},
            {0x247'4079, {{0x4C, 0x8D, 0x1D}}},
            {0x247'40EC, {{0x4C, 0x8D, 0x1D}}},
            {0x5EB'278D, {{0x4C, 0x8D, 0x05}}},
        }},
    },
    // push rsi, rdi, rbp, rbx; sub rsp, 28h; mov ebp, [r8+4]; mov rdi, r8.
    .range_allocator = RangeAllocator{
        .slot_ensure = fn(0xBC'0380, B(0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x41, 0x8B,
                                       0x68, 0x04, 0x4C, 0x89, 0xC7)),
        .lock_object = 0x76B'8E70,
        .lock = 0x4B40,
        .unlock = 0x4D9'DAB0,
        // cmp word [908F030h], cx; je short (the free node's head check).
        .is_free_node_head = Load{0xAD'52DB,
                                  B(0x66, 0x39, 0x0D, 0x4E, 0x9D, 0x5B, 0x08, 0x74, 0x0A),
                                  B(0x66, 0x39, 0x0D, 0x4E, 0x9D, 0x5B, 0x08, 0x76, 0x0A)},
        .capacity = 0x908'F01C,
        .watermark = 0x908'F02E,
        .head_a = 0x908'F030,
        .head_b = 0x908'F032,
    },
    .subrender = &::larp::game::subrender::SUBRENDER,
    .viewports = Viewports{
        // g_frame_viewports_q; g_frame_render_thread +0x58 and +0x5C, as
        // pass_postfx_chain_q picks between them.
        .table = 0xA94'BBB0,
        .record = 0x730,
        .index = {{0xA21'0D10, 0xA21'0D14}},
        .thread_flags = 0x12D8,
        .thread_mask = 0x26,
        .camera = 0xC0,
        .perspective = 0x6D0,
    },
    // sub rsp, 28h; mov dl, 1.
    .bvh_alloc = fn(0x56A'BF90, B(0x48, 0x83, 0xEC, 0x28, 0xB2, 0x01)),
    // A push and the frame's allocation.
    .bvh_free = fn(0xBF'AFB0, B(0x56, 0x48, 0x83, 0xEC, 0x20)),
    .bvh_arena = usize{0x842'0808},
    .bvh_alloc_fail = usize{0x840'DB20},
    // mov rax, rcx; sub rax, [the pool's base], RIP-relative.
    .view_pool_free = fn(0x4FB'0580,
                         B(0x48, 0x89, 0xC8, 0x48, 0x2B, 0x05, 0x5E, 0x6F, 0x63, 0x02), U(6)),
    // test r8d, r8d; jz short (compared only: the function is replaced, not
    // run).
    .stream_band = fn(0x4F5'0520, B(0x45, 0x85, 0xC0, 0x74, 0x2C)),
    .settings = SettingsManager{
        // push r15, r14, r13, r12, rsi, rdi, rbp, rbx.
        .apply = fn(0x1D7'0C40,
                    B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53)),
        // push rsi; sub rsp, 20h.
        .update = fn(0xCA'B420, B(0x56, 0x48, 0x83, 0xEC, 0x20)),
        // mov edx, [rcx+840h]; mov al, 1.
        .needs_update = fn(0x4F'6C90, B(0x8B, 0x91, 0x40, 0x08, 0x00, 0x00, 0xB0, 0x01)),
        .current_at = 0x848,
        .pending_flag_at = 0x2488,
        .restart_flag_at = 0x248B,
        .set_slot = 0x40,
    },
    // The world LOD scale (a f32, reset to 1.0 at +0x1df504d and zeroed at
    // +0x5c7c855) and the metres global it is made into. The latter is
    // never clobbered: the hold does not write it.
    .lod_scale = LodScale{.scale = 0x0A15'E200, .metres = 0x06B5'20B0},
    .copy_back = CopyBack{
        // push rsi, rdi, rbx; sub rsp, 20h.
        .view_init = fn(0x1FE'2E30, B(0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20)),
        // push r15, r14, rsi, rdi, rbp, rbx.
        .views_setup = fn(0x4F4'1850, B(0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53)),
        // push rsi, rdi; sub rsp, 38h.
        .target_create = fn(0x291'3410, B(0x56, 0x57, 0x48, 0x83, 0xEC, 0x38)),
        // sub rsp, 28h; movsxd rax, [rip+disp] (never run again: its
        // displacement needs no fixing).
        .targets_a_clear = fn(0x5EB'EA10,
                              B(0x48, 0x83, 0xEC, 0x28, 0x48, 0x63, 0x05, 0xBD, 0x57, 0x7F, 0x01)),
        // push rsi, rdi, rbx; sub rsp, 30h.
        .copy_from_texture = fn(0x97'9650, B(0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30)),
        // push rsi; sub rsp, 20h.
        .free_copy_dest = fn(0x1F7'9130, B(0x56, 0x48, 0x83, 0xEC, 0x20)),
        // push rsi, rdi, rbx; sub rsp, 30h.
        .query_item_create = fn(0x292'60E0, B(0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30)),
        .query_read = CALL(0x149'1356, 0xE8, 0xE5, 0x15, 0xB4, 0x03),
        .calls = CopyBackCalls{
            .bits_per_element = 0x4D9'F3C0,
            .thread_id = 0x63F0,
            .uav_target_create = 0x291'34E0,
            .uav_target_create_square = 0x291'34B0,
            .query_item_buffer = 0x1FB'66C0,
            .fill_watersystemheightmap = 0xB'4760,
            .fill_heightmap_bc7 = 0xB'46E0,
            .fill_rgba8_256x128 = 0xB'4670,
            .gpu_address = 0x4EC'C8F0,
            .cmdlist_begin = 0x18'8430,
            .free = 0x4D9'C130,
        },
        .globals = CopyBackGlobals{
            .region_map_layout = 0x7EC'8940,
            .views = {{0x7ED'03D0, 0x7EC'8950, 0x7ED'0410}},
            .query_sampler = 0x7EC'8678,
            .query_scale = 0xA91'D740,
            .context_list = 0x1'27C8,
            .context_begin = 0x1'2780,
            .tls_thread_id = 0x1438,
            .tls_thread_id_set = 0x1440,
        },
        // push r15, r14, r13, r12.
        .region_sample = fn(0x51D'CFF0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54)),
        // push r14, rsi, rdi, rbp, rbx.
        .set_b_sample = fn(0x4'7640, B(0x41, 0x56, 0x56, 0x57, 0x55, 0x53)),
        .set_b = WaterSetB{
            .slot = 0x7B9'9A38,
            .kinds = {{{0x7B9'96B0, 0x40, 1}, {0x7B9'9770, 0x78, 2}, {0x7B9'98D8, 0x40, 1}}},
            .record = 0x38,
            .pointers = {{0x10, 0x28}},
            .written = 0x30,
        },
        // push r15, r14, r13.
        .set_a_sample = fn(0x124'E100, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        .set_a_pointers = U(0x20, 0x38, 0x60, 0x78, 0xA0, 0xB8),
    },
    .mip_counts = MipCounts{
        // push r15, r14, r13.
        .add_entry = fn(0xF'CFB0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        // push rsi; push rdi; and ecx, 0FFFh.
        .eligible = fn(0xF'CF00, B(0x56, 0x57, 0x81, 0xE1, 0xFF, 0x0F, 0x00, 0x00)),
        // push r15, r14, r13.
        .lower_caps = fn(0x3E4'5000, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        // push r15, r14, r13.
        .expire = fn(0x4E4'63F0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        // push rsi; sub rsp, 20h.
        .release = fn(0x4E3'AF50, B(0x56, 0x48, 0x83, 0xEC, 0x20)),
        // push r14, rsi, rdi, rbp.
        .record_init = fn(0x51A'C1F0, B(0x41, 0x56, 0x56, 0x57, 0x55)),
        // push r15, r14, rsi, rdi.
        .set_band = fn(0x4DA'C230, B(0x41, 0x57, 0x41, 0x56, 0x56, 0x57)),
        .slots = 0x9C3'E108,
        .classes = 0x9C3'E1D0,
        .limits = 0x9C3'E1C0,
        .starved = 0x98D'26D0,
        .pressure = 0x98C'C2A6,
        .reserve = 0x98C'C298,
        .used = 0x98D'26D8,
        .budget = 0x9C3'E060,
        .step = 0xAB5'D020,
        .view = 0x712'8818,
        .scales = 0x712'8834,
        .mip_bias = 0x75B'3120,
        .motion = 0x98D'7800,
    },
    .video_planes = VideoPlanes{
        // push rsi, rdi, rbx; sub rsp, 20h.
        .writeback = fn(0x532'F140, B(0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20)),
        .no_textures_at = 408,
        .state_at = 452,
        .playing = 9,
        .set_at = 108,
        .sets_at = 112,
        .set_stride = 80,
        .plane_stride = 16,
        .sets = 3,
        .planes = 5,
    },
    .heap_events = HeapEvents{
        // lea rax, [rdx+rcx-1].
        .writeback = fn(0x4E4'B670, B(0x48, 0x8D, 0x44, 0x0A, 0xFF)),
        // movzx eax, byte [rip+...] (a buffer index), RIP-relative.
        .flip = fn(0x267'84B0, B(0x0F, 0xB6, 0x05, 0x4D, 0x5E, 0x13, 0x05), U(3)),
        // push r15, r14, r13.
        .enqueue_lists = fn(0x2A'42D0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        // push r15, r14, r13.
        .enqueue_batch = fn(0x60'7530, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        // push r15, r14, r13.
        .discard_batch = fn(0x1F'6130, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        // push r15, r14, rsi.
        .kick = fn(0x5'7300, B(0x41, 0x57, 0x41, 0x56, 0x56)),
        // push r15, r14, rsi.
        .kick_async = fn(0x9'4460, B(0x41, 0x57, 0x41, 0x56, 0x56)),
        // push rsi, rbx; sub rsp, 28h.
        .end_phase_submit = fn(0x6'0780, B(0x56, 0x53, 0x48, 0x83, 0xEC, 0x28)),
        // push r15, r14, r13.
        .material_create = fn(0x4F9'66A0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        // push r15, r14, r13.
        .material_set_param = fn(0x4F9'6890, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        // push r15, r14, r12.
        .material_copy_param = fn(0x128'08C0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x54)),
        // push r15, r14, r12.
        .material_set_texture = fn(0x4F6'69B0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x54)),
        // push rbp, r15, r14.
        .material_rebuild_textures = fn(0x249'A790, B(0x55, 0x41, 0x57, 0x41, 0x56)),
        // push r15, r14, r13.
        .material_bind = fn(0x4DA'8BD0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        // push r15, r14, r13.
        .hit_record = fn(0x4EE'0570, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        .hit_table_at = 64,
        // push r14, rsi, rdi, rbx.
        .record_rebuild = fn(0x4F3'F640, B(0x41, 0x56, 0x56, 0x57, 0x53)),
        // push r15, r14, r13.
        .drawpacket_build = fn(0x35A'3B80, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        // push r15, r14, r13.
        .view_finish = fn(0x3'1890, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        .view_items = ViewItems{
            .view_at = 0x184,
            .lists = 0x856'3F08,
            .list_stride = 16,
            .count_at = 4,
            .entries_at = 8,
            .entry = 24,
            .entry_entity_at = 8,
            .skip_at = 0x33C,
            .skip_bit = 4,
            .item_count_at = 0x2B0,
            .items_at = 0x160,
            .items_most = 23,
            .item_key_at = 0xA0,
            .view_shift = 25,
            .sub_shift = 23,
            .sub_mask = 3,
            .lod_lists_at = 0x28,
            .lods = 4,
            .list_entry = 4,
            .record_count_at = 32,
            .map = 0x876'FC48,
            .map_group = 0x90,
            .entry_object_at = 0,
            .pool_at = 0x30,
            .pools = 0xABB'E7C0,
            .pool_stride_at = 8,
            .pool_generations_at = 0x28,
        },
        .frame_heaps = FrameHeapGlobals{
            .base = 0x77A'E310,
            .state = 0x77A'E340,
            .buffers = 0x77A'E1D0,
            .buffer_stride = 0x18,
            .buffer_slots = 3,
            .sizes = 0x77A'E260,
            .counts = 0x77A'E280,
            .written_back = {{1, 2, 3}},
            .cards = {{4}},
            .gpupool = 0x77A'E390,
            .gpupool_size = 0x77A'E398,
        },
        .transient = TransientPages{
            .pool_base = 0x75D'F1B8,
            .pool_size = 0x75D'F1D0,
            .page_count = 0x75D'F1C8,
            .page_size = 0x75D'F1CC,
            .batch_entries_at = 0x58,
            .entry_next_at = 0x70,
            .entry_freed_at = 0x68,
            .page_next_at = 0x38,
            .page_memory_at = 0x10,
            .entry_taken_at = 0x60,
            .page_next_taken_at = 0x30,
            .page_at = 0x88,
            .cursor_at = 0x90,
            .left_at = 0x98,
            .trim = 0x80,
            .context_cmdbuf_at = 0x1'2780,
            .submit_flag_at = 0xC,
            .submit_flag = 1,
        },
        .materials = MaterialInstances{
            .handles_at = 0x30,
            .handle = 16,
            .stamp_at = 8,
            .block_count_at = 0,
            .block_sizes_at = 24,
            .params_at = 80,
            .param_stride = 16,
            .param_block_at = 8,
            .param_kind_at = 12,
            .param_constant = 3,
            .table_slots_at = 3325,
            .table_slot = 4,
            .view_index_base = 0xA94'3AA8,
            .bind_root_at = 0,
            .bind_view_at = 1,
            .bind_textures_at = 2,
            .no_root_constant = 0xFF,
        },
        .record_pool = RecordPool{
            .rebuild_at = 16,
            .index_mask = 0x3F'FFFF,
            .pool = 0x8F2'37C8,
            .records_at = 16,
            .stride_at = 32,
            .record = 48,
        },
        .draw_record_at = 0x60,
        .draw_record = 92,
    },
    .rain_height_range = RainHeightRange{
        // push rsi, rdi; sub rsp, 38h.
        .prepare = fn(0x200'E050, B(0x56, 0x57, 0x48, 0x83, 0xEC, 0x38)),
        .reads = {{
            CALL(0x359'DEFD, 0xE8, 0x2E, 0xB5, 0xC0, 0xFD),
            CALL(0x359'DF10, 0xE8, 0x1B, 0xB5, 0xC0, 0xFD),
        }},
        .range_at = 0xF50,
    },
    .speech = Speech{
        // push r15, r14, r13 / push r15, r14, r12 / push r14, rsi, rdi, rbp, rbx.
        .line_play = fn(0x1AA'9BB0, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x55)),
        .prepare_sound = fn(0x2A9'B810, B(0x41, 0x57, 0x41, 0x56, 0x41, 0x54)),
        .prepare_with_dsp = fn(0x2A9'C100, B(0x41, 0x56, 0x56, 0x57, 0x55, 0x53)),
    },
    .audio_mix_unlock = AudioMixUnlock{
        // je title+0x526_7CFB (the epilogue and ret that skip the unlock).
        .rva = 0x526'7747,
        .bytes = {{0x0F, 0x84, 0xAE, 0x05, 0x00, 0x00}},
        // mov rcx, rdi; add rsp, 468h; pop rbx, rbp, rdi, rsi, r12, r13,
        // r14, r15; vzeroupper; jmp title+0x4D9_DAB0 (the unlock).
        .tail = 0x526'7C7F,
        .tail_bytes = {{0x48, 0x89, 0xF9, 0x48, 0x81, 0xC4, 0x68, 0x04, 0x00, 0x00,
                        0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E,
                        0x41, 0x5F, 0xC5, 0xF8, 0x77, 0xE9, 0x13, 0x5E, 0xB3, 0xFF}},
        // push rsi, rdi, rbx; sub rsp, 20h.
        .no_output = fn(0x5A6'5430, B(0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20)),
    },
    .spatial_audio_init = SpatialAudioInit{
        // push rbp; push r15; push r14; push r13; push r12; push rsi; push rdi; push rbx.
        .init = fn(0x1E7'F580,
                   B(0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53)),
        .force_stereo_rva = 0x9AE'A534,
    },
    .first_person = FirstPerson{
        // push r15, r14, rsi, rdi, rbx.
        .select = fn(0x83'17A0, B(0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53)),
        .view_state = 0x507'3C20,
        .view_mode_at = 0x98,
    },
    .constant_alignments = U(0x4D9'F530, 0x4EE'CCD0, 0x3'78DD, 0x4'C11D, 0x248'D6ED, 0x248'D79D),
}};

}  // namespace

const Hooks* hooks(std::string_view blake3_hex) noexcept {
  for (const Hooks& h : HOOKS) {
    if (eq_ignore_ascii_case(h.blake3, blake3_hex)) return &h;
  }
  return nullptr;
}

}  // namespace larp::game::hooks
