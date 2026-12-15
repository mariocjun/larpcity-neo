// Draws on the host GPU (port of larp-gpu draw.rs at 06c7b857, in steps; see
// design/GPU-PORT-ORDER.md). A list keeps the state the title sets for its
// draws (pipeline, descriptor heaps, root arguments, vertex and index
// buffers, targets); each draw then brings the host list up to date: the host
// pipeline and the root signature, the user data the translated shaders read,
// the host copies of the buffers and descriptors they read, and the states of
// the textures involved. State the host keeps across draws (viewports,
// scissors, blend factor, stencil reference, topology, targets) is set on the
// host list as the title sets it.
//
// Here so far (gpu-draw-2, the state that needs no host): the root arguments
// as set (`Root`), the vertex and index views, the per-list `State` with its
// fixed-function caches (`cache_*`, set on the host list through `DrawHooks`),
// the root arguments the host list has (`Sent`, `constant_span`), the
// ledger of a table's list (`Built`, `Counts`, `Own`, `Lasts`, `SlotTable`),
// the bits of the staged slots a list made readable (`Bits`, `Seen`,
// `Steady`), the pass's slots by host heap (`Picks`, `forget_heap`), the
// ranges joined (`joined`, `meets`), the counters and the HUD's projected
// scissors. The host list is opaque (`list::HostList`); what this asks of it
// and of host.rs goes through `DrawHooks`, whose commands default to the
// D3D12 calls on the list's command list.
//
// Not ported: what only the Rust's `diagnostics` feature builds (the quad
// counters, the views' keys, the frame's trace, the input counts, the sweep's
// findings, `count_view`).
#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <span>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "larp/core/base.h"
#include "larp/core/containers/flat_map.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/list.h"

struct ID3D12Resource;
struct ID3D12DescriptorHeap;
struct ID3D12RootSignature;
struct ID3D12PipelineState;
struct ID3D12GraphicsCommandList6;
namespace larp::gpu::shadow {
struct Shadow;
}
namespace larp::gpu::pipeline {
struct HostPipeline;
}
namespace larp::shader {
enum class RootType : u32;
}
namespace larp::gpu::descriptor::host {
class HostHeap;
}
namespace larp::gpu::resource {
struct Twin;
}

namespace larp::gpu::draw {

using list::HostList;
using list::IndexView;
using list::Rect;
using list::VertexView;
using list::Viewport;

struct Described;

// A root argument as the title set it: none; a descriptor table's first
// descriptor (an address in a heap); constants; a root view's GPU address
// and the size the engine's setter stored for it right before the bind
// (rootsize.rs; 0: none).
struct RootTable {
  u64 handle = 0;
};
struct RootConstants {
  std::vector<u32> words;
};
struct RootView {
  u64 address = 0;
  u64 size = 0;
};
using Root = std::variant<std::monostate, RootTable, RootConstants, RootView>;

// What a depth view does with its texture: writes it or only tests it, as
// the legacy state of each (host.rs, HostList::uses).
inline constexpr u32 kDepthWrite = 0x10;
inline constexpr u32 kDepthRead = 0x20;

// The pixel shaders of the title's decoration bake and its one-time LUT
// passes, by the first 16 hex digits of their hash as the frame listings
// print it.
inline constexpr std::array<const char*, 12> kBakePixelShaders = {
    "c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b",
    "fcee612943c008e0", "d126bcae5d5d8d26", "a467d848ace5810d", "8992ac65c3b6b5eb",
    "f9b6e2728e0628b0", "1b86ffadd1d70850", "8919e24c5ce2816a", "2a0d503ba0532798",
};

// What the quad sample mask does to a draw (State::quad_class): every pixel
// of the quad as the pipeline's own sample mask has it (`whole`); else bit
// `(x & 1) | (y & 1) << 1` of `pixels` set: the pixel at window position
// (x, y) has a sample enabled, and `partial`: whether a pixel has some of its
// samples but not all.
struct Quad {
  bool whole = true;
  u32 pixels = 0;
  bool partial = false;
};

// The console's own primitive topologies.
inline constexpr u32 kTriangleFan = 6;
inline constexpr u32 kRectangles = 17;
inline constexpr u32 kLineLoop = 18;
inline constexpr u32 kQuads = 19;
inline constexpr u32 kQuadStrip = 20;

// A kind of root argument a bind sends a host list (Sent).
enum class Arg : u8 { Srv = 1, Cbv, Uav, Table, Constants };

// tablefill.rs's counters this module adds to (`N`, release build order).
namespace counted {
inline constexpr u32 kRootTables = 18;
inline constexpr u32 kRootTablesSame = 19;
inline constexpr u32 kRootViews = 20;
inline constexpr u32 kRootViewsSame = 21;
inline constexpr u32 kRootConstants = 22;
inline constexpr u32 kRootConstantsSame = 23;
}  // namespace counted

// tablefill.rs's layout words: the entry's index, its class at
// kTableClassShift (SRV, UAV, else CBV).
inline constexpr u32 kTableSrv = 0;
inline constexpr u32 kTableUav = 1;
inline constexpr u32 kTableClassShift = 16;
inline constexpr u32 kTableIndex = 0xFFFF;

using ShadowRef = std::shared_ptr<shadow::Shadow>;
// A buffer of the host's (shadow.h's HostRef).
using HostRef = std::shared_ptr<void>;

// host.rs's StepFrom: what a deferred fill is for.
enum class StepFrom : u8 { CopyRegion, CopyResource, FillTable, FillRoot, FillUpload, FillFootprint };

// Memory of the list's scratch for a view (HostList::scratch_view): the
// buffer, the offset there, its host address and where the CPU writes it.
struct ScratchView {
  HostRef buffer;
  u64 offset = 0;
  u64 gpu = 0;
  u8* to = nullptr;
};

// memory.rs's `Ready`: for a shader that reads title memory by address, its
// directory, fault notes and the view heap slot of the null view (copy
// `n`'s view is `n` further).
struct MemoryReady {
  u64 directory = 0;
  u64 faults = 0;
  u32 base = 0;
};

struct State;

// What draw.rs asks of modules not ported yet, and the commands it records.
// `install_defaults` fills the commands with the D3D12 calls on the host
// list's command list (`ListHooks::host_list_commands`).
struct DrawHooks {
  // --- host.rs: HostList ---
  u64 (*host_list_id)(const HostList* list) = nullptr;
  // HostList::refresh_key: (list, the refreshes' epoch).
  std::pair<u64, u64> (*host_list_refresh_key)(const HostList* list) = nullptr;
  u64 (*host_list_texture_writes)(const HostList* list) = nullptr;
  // HostList::first_use: whether the list is first used for `key` (a texture, a buffer, a pass) now; none
  // filled: every use is the first.
  bool (*host_list_first_use)(const HostList* list, usize key) = nullptr;
  // Host::depth_bounds: the device supports depth bounds.
  bool (*host_depth_bounds)() = nullptr;
  // --- the commands ---
  void (*root_argument)(const HostList* list, bool compute, u32 param, Arg kind, u64 value) = nullptr;
  void (*root_constants)(const HostList* list, bool compute, u32 param, std::span<const u32> words,
                         u32 offset) = nullptr;
  void (*viewports)(const HostList* list, std::span<const Viewport> viewports) = nullptr;
  void (*scissors)(const HostList* list, std::span<const Rect> rects) = nullptr;
  void (*blend_factor)(const HostList* list, const std::array<f32, 4>* factor) = nullptr;
  void (*stencil_ref)(const HostList* list, u32 reference) = nullptr;
  // Only when the device supports depth bounds.
  void (*depth_bounds)(const HostList* list, f32 min, f32 max) = nullptr;
  void (*topology)(const HostList* list, u32 host_topology) = nullptr;
  // --- tablefill.rs ---
  void (*tablefill_add)(u32 counter, u64 by) = nullptr;
  // --- bufobj ---
  u64 (*bufobj_opened)() = nullptr;
  // --- shadow.rs's lookup (gpu-draw-1b fills these) ---
  // shadow::find(address, len): the host copy that answers for the bytes.
  ShadowRef (*shadow_find)(u64 address, u64 len) = nullptr;
  // shadow::zeros: the buffer of zeros' host address (none: not made).
  std::optional<u64> (*shadow_zeros)() = nullptr;
  // A host buffer's GPU address (ID3D12Resource::GetGPUVirtualAddress).
  u64 (*buffer_gpu)(const HostRef& buffer) = nullptr;
  // --- host.rs ---
  // HostList::scratch_view, scratch, defer_fill, card_constants and
  // card_constants_at.
  std::optional<ScratchView> (*host_list_scratch_view)(const HostList* list, u64 len) = nullptr;
  std::optional<std::pair<u64, u8*>> (*host_list_scratch)(const HostList* list, u64 len) = nullptr;
  void (*host_list_defer_fill)(const HostList* list, u8* to, u64 from, usize len, StepFrom step) = nullptr;
  std::optional<u64> (*host_list_card_constants)(const HostList* list, const ShadowRef& copy, u64 address,
                                                 u64 len) = nullptr;
  std::optional<std::pair<HostRef, u64>> (*host_list_card_constants_at)(const HostList* list, const ShadowRef& copy,
                                                                       u64 address, u64 len) = nullptr;
  // host::read_title (false: not there), late, flights_write, flights_write_only.
  bool (*host_read_title)(u64 from, std::span<u8> into) = nullptr;
  bool (*host_late)() = nullptr;
  bool (*host_flights_write)(usize start, usize end) = nullptr;
  bool (*host_flights_write_only)(const ShadowRef& copy, usize start, usize end) = nullptr;
  // host::CARD_CONSTANTS[index] and CONSTANTS_IN_PLACE, each by one.
  void (*host_card_constants)(u32 index) = nullptr;
  void (*host_constants_in_place)() = nullptr;
  // --- pieces.rs ---
  // pieces::readable_unwritten(address, len, Reader::Constants): the system
  // copy's address; pieces::holds.
  std::optional<u64> (*pieces_readable_unwritten)(u64 address, u64 len) = nullptr;
  bool (*pieces_holds)(u64 address, u64 len) = nullptr;
  // --- gpu-draw-4 ---
  // host::host() is there (the host device was made).
  bool (*host_present)() = nullptr;
  // Host::rtv(slot, texture or none, description) and Host::dsv: the CPU
  // handle of a host view made in this thread's target slots.
  usize (*host_rtv)(u32 slot, ID3D12Resource* texture, const std::array<u32, 6>* desc) = nullptr;
  usize (*host_dsv)(ID3D12Resource* texture, const std::array<u32, 6>* desc) = nullptr;
  // A texture's own format (GetDesc().Format).
  u32 (*texture_format)(ID3D12Resource* texture) = nullptr;
  // tablefill::noted(handle) (a layout) and tablefill::unfilled(handle).
  std::optional<u64> (*tablefill_noted)(u64 handle) = nullptr;
  Described (*tablefill_unfilled)(u64 handle) = nullptr;
  // cardzones::own(list, cardzones::START).
  void (*cardzones_own_start)(const HostList* list) = nullptr;
  // The command OMSetRenderTargets (render target views, depth view or none).
  void (*targets)(const HostList* list, std::span<const usize> rtvs, const usize* dsv) = nullptr;
  // --- gpu-draw-5 ---
  // The title address of the view recorded at `handle` (descriptor::view):
  // its buffer range's start (host::buffer_range), else the ray-tracing
  // structure it names (bvh::structure_view); none with no view.
  std::optional<u64> (*view_address)(u64 handle) = nullptr;
  // descriptor::view(handle) and the structure it names (bvh::structure_view).
  std::optional<u64> (*structure_view)(u64 handle) = nullptr;
  // memory.rs: memory::ready with the host heap of the bound view heap
  // `heap` (none where it has none), the root views' addresses and the root
  // constants.
  std::optional<MemoryReady> (*memory_ready)(const HostList* list, usize heap, std::span<const u64> addresses,
                                             std::span<const u32> constants, bool writes) = nullptr;
  // A title texture's host texture (resource::host_resource) and its
  // width and height (GetDesc).
  std::optional<std::pair<u64, u32>> (*texture_size)(usize resource) = nullptr;
  // HostList::uses_key: (list, the epoch of its last uses).
  std::pair<u64, u64> (*host_list_uses_key)(const HostList* list) = nullptr;
  // list::uses: a command about to be recorded uses `resource` in `state`.
  void (*list_uses)(const HostList* list, usize resource, u32 state) = nullptr;
  // The commands IASetVertexBuffers (from slot 0; `address` is the host
  // location) and IASetIndexBuffer.
  void (*vertex_buffers)(const HostList* list, std::span<const VertexView> views) = nullptr;
  void (*index_buffer)(const HostList* list, const IndexView& view) = nullptr;
  // --- gpu-draw-5b ---
  // State::bind (a later step of the port fills it): the pipeline's
  // resources made ready and bound on the list; false: the draw is
  // dropped. None: every draw is dropped.
  bool (*bind)(State& state, const HostList* list, const pipeline::HostPipeline& p, bool compute) = nullptr;
  // halves.rs: halves::looked: a half place's view (null: none) counted by
  // its format, and its unsigned twin if it has one.
  std::optional<descriptor::View> (*halves_looked)(const descriptor::View* view) = nullptr;
  // texture.rs: texture::alias(list, texture, source): a view the title
  // placed in the memory of a texture the host writes shows its texels.
  bool (*texture_alias)(const HostList* list, usize texture, usize source) = nullptr;
  // HostList::holds_twin: the list holds a depth texture's colour twin.
  void (*host_list_holds_twin)(const HostList* list, const std::shared_ptr<resource::Twin>& twin) = nullptr;
  // --- gpu-draw-8b: State::bind ---
  // HostList::pass_state_left: the pass that gave a depth plane what shaders
  // wrote to its twin left the list with state of its own (the answer is
  // taken: true once). Null: false.
  bool (*host_list_pass_state_left)(const HostList* list) = nullptr;
  // HostList::used_pipeline: the list ran the pipeline of this name.
  void (*host_list_used_pipeline)(const HostList* list, std::string_view name) = nullptr;
  // The commands SetDescriptorHeaps, Set{Compute,Graphics}RootSignature and
  // SetPipelineState.
  void (*descriptor_heaps)(const HostList* list, std::span<ID3D12DescriptorHeap* const> heaps) = nullptr;
  void (*root_signature)(const HostList* list, bool compute, ID3D12RootSignature* root) = nullptr;
  void (*pipeline_state)(const HostList* list, ID3D12PipelineState* pso) = nullptr;
  // rt.rs: walks_bound(hash) (a listed program bound with its walks),
  // heap_structures(list, hash) (the structures it picks from the view heap
  // kept for the list; null: false, the draw is dropped), walks_unbuilt(hash),
  // structure(list, title, hash, view) (the host top level of a structure
  // view and its instance array), pool() and counters() (none: not made).
  void (*rt_walks_bound)(std::string_view hash) = nullptr;
  bool (*rt_heap_structures)(const HostList* list, std::string_view hash) = nullptr;
  void (*rt_walks_unbuilt)(std::string_view hash) = nullptr;
  std::optional<std::pair<u64, u64>> (*rt_structure)(const HostList* list, std::optional<u64> title,
                                                     std::string_view hash, u32 view) = nullptr;
  std::optional<u64> (*rt_pool)() = nullptr;
  std::optional<u64> (*rt_counters)() = nullptr;
  // cardzones.rs: draws_by_pipeline() (null: false); mark(list, what, name)
  // (`name(context)` asked only where the list's mark changes);
  // pipeline(p), a pipeline's name in a mark (null: its name).
  bool (*cardzones_draws_by_pipeline)() = nullptr;
  void (*cardzones_mark)(const HostList* list, u64 what, std::string (*name)(const void* context),
                         const void* context) = nullptr;
  std::string (*cardzones_pipeline)(const pipeline::HostPipeline& p) = nullptr;
  // --- gpu-draw-8c: State::dispatch, State::dispatch_mesh ---
  // The commands SetComputeRoot32BitConstant(param, value, dword) and
  // Dispatch; the list's ID3D12GraphicsCommandList6 (null: it has none, the
  // mesh dispatch is dropped; the list's own reference keeps it) and its
  // DispatchMesh.
  void (*compute_root_constant)(const HostList* list, u32 param, u32 value, u32 dword) = nullptr;
  void (*dispatch)(const HostList* list, u32 x, u32 y, u32 z) = nullptr;
  ID3D12GraphicsCommandList6* (*mesh_commands)(const HostList* list) = nullptr;
  void (*dispatch_mesh)(ID3D12GraphicsCommandList6* list, u32 x, u32 y, u32 z) = nullptr;
  // HostList::note_program: with device-removed data on, the program a
  // draw or dispatch about to be recorded runs noted as a marker
  // (`what(context)` asked only then). Null: nothing noted.
  void (*host_list_note_program)(const HostList* list, std::string (*what)(const void* context),
                                 const void* context) = nullptr;
  // HostList::queries().open() (null: false) and query.rs's drawn(list,
  // ran): a draw counted by the title's queries open on the list.
  bool (*host_list_queries_open)(const HostList* list) = nullptr;
  void (*query_drawn)(const HostList* list, bool ran) = nullptr;
  // --- gpu-draw-9a: State::draw, State::draw_indexed ---
  // State::rectangles(list, count, first): the rectangles of vertices
  // first..first + count bound as triangles in vertex buffers of their own
  // (gpu-draw-9b fills it). Null: false, the draw is dropped.
  bool (*rectangles)(const State& state, const HostList* list, u32 count, u32 first) = nullptr;
  // A host texture's width, height and format (GetDesc). Null: zeros.
  std::array<u64, 3> (*texture_desc)(ID3D12Resource* texture) = nullptr;
  // host::read_into: title memory at `from` into `into` (reads inside
  // buffers the card owns counted); false where a page is not readable.
  // Null: false.
  bool (*host_read_into)(u64 from, std::span<u8> into) = nullptr;
  // The commands DrawInstanced(count, instances, first vertex, first
  // instance) and DrawIndexedInstanced(count, instances, first index, base
  // vertex, first instance).
  void (*draw_instanced)(const HostList* list, u32 count, u32 instances, u32 first, u32 first_instance) = nullptr;
  void (*draw_indexed_instanced)(const HostList* list, u32 count, u32 instances, u32 first, i32 base,
                                 u32 first_instance) = nullptr;
  // --- gpu-draw-9b: State::rectangles ---
  // pieces::readable(address, len, Reader::Rects): where a piece's bytes
  // are read (its system copy), else the address itself. Null: the address.
  u64 (*pieces_readable_rects)(u64 address, u64 len) = nullptr;
  // pieces::rects_gone: a piece's system copy was gone at the read. Null:
  // not counted.
  void (*pieces_rects_gone)() = nullptr;
  // HostList::defer_host_read(src, len, read): `read` run when the list is
  // submitted (it may be run more than once). Null: run at once.
  void (*host_list_defer_host_read)(const HostList* list, const u8* src, usize len,
                                    std::move_only_function<void()> read) = nullptr;
  // watch::title_memory_reading(at, len) (waits until no change of mapping
  // meets the bytes and holds that) and the end of its guard. Null: not
  // waited.
  void (*title_memory_reading)(usize at, usize len) = nullptr;
  void (*title_memory_read_done)(usize at, usize len) = nullptr;
  // safecopy::copy_known(src, dst, len): a read that fails instead of
  // faulting. Null: false (a piece's vertices read as zeros).
  bool (*safecopy_copy_known)(const u8* src, u8* dst, usize len) = nullptr;
  // The command IASetVertexBuffers(slot, one view); `address` is the GPU
  // address.
  void (*vertex_buffer_at)(const HostList* list, u32 slot, const VertexView& view) = nullptr;
  // --- gpu-draw-9c: State::execute_indirect ---
  // indirect.rs's bounded(hash): the program bounds its records itself (a
  // dispatch of it is not clamped in parts). Null: false.
  bool (*indirect_bounded)(std::string_view hash) = nullptr;
  // indirect.rs's bound_split(list, (buffer, offset)): one dispatch record
  // clamped into SPLIT parts in a scratch buffer: where they are. Null:
  // none (the execution is dropped).
  std::optional<std::pair<HostRef, u64>> (*indirect_bound_split)(const HostList* list, const HostRef& buffer,
                                                                 u64 offset) = nullptr;
  // The command ExecuteIndirect(signature, max, buffer, at, count buffer
  // (null: none), count offset).
  void (*execute_indirect)(const HostList* list, const HostRef& signature, u32 max, const HostRef& buffer, u64 at,
                           const HostRef* count, u64 count_offset) = nullptr;
};
void set_draw_hooks(const DrawHooks& hooks) noexcept;
[[nodiscard]] const DrawHooks& draw_hooks() noexcept;
// Tables may pack their words more tightly only for the standard host allocator.
// Respect a custom scratch hook even when the caller copied the defaults.
[[nodiscard]] std::optional<ScratchView> table_scratch_view(const HostList* list, u64 len);
// The commands as D3D12 calls, bufobj's count; the rest left as it is.
void install_defaults() noexcept;
// draw.rs in the tables of the modules that ask it (draw_install.cpp):
// ListHooks' draw_* entries (a list's State as its RecordState),
// QueueHooks::draw_drawn, DescriptorHooks::draw_forget_heap; each table
// read first, its other entries kept.
void install() noexcept;

// tablefill.rs's `Described`: what describes a view table (nothing; a
// fill's, with the layout it was given; persistent table `index`).
struct Described {
  enum class Kind : u8 { None, Transient, Persistent };
  Kind kind = Kind::None;
  u64 value = 0;
  bool operator==(const Described&) const = default;
};

// ---- A table's list of host view slots (draw.rs's `Built`; see there) ----

using TableSlot = u16;

// The counts a list's entries were walked under: stage::moved, and Seen's of
// the bits of buffer views, of texture views and of buffer objects' views
// emptied.
struct Counts {
  u64 moved = 0;
  u64 buffers = 0;
  u64 textures = 0;
  u64 objects = 0;
  bool operator==(const Counts&) const = default;
};

// The allocation behind an Own::Place word. Retain the actual allocation
// across table reuse, including list uploads filled only at submission.
// An in-heap word supplies the buffer and offset itself.
struct TableConstants {
  HostRef buffer;
  u64 offset = 0;
  u32 size = 0;
};

struct Built {
  FlatMap<u32, TableConstants> constants;
  bool made = false;
  u64 part = 0;
  u64 list = 0;
  u64 live = 0;
  usize heap = 0;
  u64 writes = 0;
  Counts counts;
  u32 count = 0;
  std::vector<u32> entries;
  u32 owed = 0;
  std::vector<u64> owing;
  std::vector<u16> at;
  std::vector<u32> words;
  std::vector<TableSlot> bytes;
  usize chunk = 0;
  u64 offset = 0;
  bool prior = false;
  u64 layout = 0;
  std::vector<std::optional<std::array<u64, 4>>> records;
  std::vector<u32> before;
  std::vector<TableSlot> before_bytes;
  std::vector<u64> found;

  // Empties the built list and drops oversized per-vector capacities.
  void reuse();
  // Sets `owed` and `owing` by the entries that are kOwed.
  void owe();
  // Whether the entry at slot `k` of the table is owed.
  [[nodiscard]] bool owes(u32 k) const noexcept;
};

// Max capacity kept per vector inside a Built across list resets, and the
// most recycled Builts an idle State keeps.
inline constexpr usize kBuiltKeepBytes = usize{4} << 10;
inline constexpr usize kBuiltPoolMost = 8;

template <class T>
void reuse_built_vec(std::vector<T>& v) {
  if (v.capacity() > kBuiltKeepBytes / sizeof(T)) {
    std::vector<T>().swap(v);
  } else {
    v.clear();
  }
}

// The view table a root parameter has, as the title last bound it there.
struct SlotTable {
  u64 table = 0;
  Described described;
  std::unique_ptr<Built> built = std::make_unique<Built>();
  void forget();
};

// What an entry's word in a list is (at kOwnShift).
enum class Own : u32 { None = 0, View = 1, Refused = 2, Place = 3 };
inline constexpr u32 kOwnShift = 30;
// In an entry of Built::entries: making its memory readable is owed.
inline constexpr u32 kOwed = u32{1} << 29;
// In an entry of Built::entries: where its Lasts is (two bits).
inline constexpr u32 kLastsShift = 27;

// How long the work of making an entry's memory readable stands in its list.
enum class Lasts : u32 { Counts = 0, Opening = 1, List = 2 };

[[nodiscard]] constexpr Lasts lasts_of(u32 entry) noexcept {
  switch ((entry >> kLastsShift) & 3) {
    case 1: return Lasts::Opening;
    case 2: return Lasts::List;
    default: return Lasts::Counts;
  }
}
[[nodiscard]] constexpr Own own_of(u32 entry) noexcept {
  switch (entry >> kOwnShift) {
    case 1: return Own::View;
    case 2: return Own::Refused;
    case 3: return Own::Place;
    default: return Own::None;
  }
}

// An entry of a list: its word, whether its work is owed again at its next
// use, how long the work done stands, and what the word is.
struct Entry {
  u32 word = 0;
  bool owed = false;
  Lasts lasts = Lasts::Counts;
  Own own = Own::None;
  TableConstants constants{};
};

// Where a table's list is: in the root slot, or the state's for persistent
// table `index`.
struct At {
  bool persistent = false;
  u32 index = 0;  // the root slot (u8) or the persistent table
};

// Where a stage's bind reads a table's list: the table's (`table`), or the
// stage's own from word `own` of the scratch words on.
struct Source {
  bool own = false;
  At table;
  usize from = 0;
};
struct Placed {
  u8 slot = 0;
  Source source;
  usize len = 0;
  usize chunk = 0;
  u64 offset = 0;
};

// Bits by number, grown as set; emptied by the words set since.
struct Bits {
  std::vector<u64> words;
  std::vector<u32> set_at;

  [[nodiscard]] bool test(usize n) const noexcept {
    return n / 64 < words.size() && (words[n / 64] & (u64{1} << (n % 64))) != 0;
  }
  void set(usize n);
  void clear() noexcept;
};

// What a later use of a view made readable needs in the same list.
struct Steady {
  enum class Kind : u8 { Read, Any, Held, Object, Texture };
  Kind kind = Kind::Read;
  bool writes = false;  // Held: the fed heap's
  [[nodiscard]] Lasts lasts() const noexcept {
    switch (kind) {
      case Kind::Held: return Lasts::List;
      case Kind::Object: return Lasts::Opening;
      default: return Lasts::Counts;
    }
  }
};

// larp_shader's ResourceType as Seen::ready takes it.
enum class ViewKind : u8 { Srv, Uav, Cbv, Sampler };

// The staged slots a draw state's tables named in its host list, a bit each
// (draw.rs's `Seen`; see there).
struct Seen {
  u64 live = 0;
  u64 list = 0;
  u64 refresh = 0;
  u64 textures = 0;
  u64 opened = 0;
  Bits named;
  Bits read;
  Bits write;
  Bits texture;
  Bits owned_read;
  Bits owned_write;
  Bits object_read;
  u64 buffers_emptied = 0;
  u64 textures_emptied = 0;
  u64 objects_emptied = 0;

  void clear();
  // Every made-readable bit, at another host list or serial.
  void empty_list_bits();
  // Before a bind of `list`'s tables, the state live with serial `live`.
  void begin(const HostList* list, u64 live_now);
  // Whether slot `n`'s view was made readable for a use of `kind` in `list`,
  // with nothing left to do now, and how long that stands.
  std::optional<Lasts> ready(const HostList* list, usize n, ViewKind kind, bool is_texture);
  // Slot `n`'s view was made readable in `list`, `steady` so.
  void made_ready(const HostList* list, usize n, Steady steady);
  void refreshes_now(const HostList* list);
  void textures_now(const HostList* list);
  // Before a bind's first entry.
  void objects_now();
};

// Single dynamic slots a list takes at a time, and the most entries a
// table's list has.
inline constexpr u32 kSinglesAtOnce = 16;
inline constexpr u32 kListMost = u32{1} << 14;

// ---- The root arguments the host list has (draw.rs's `Sent`) ----

// One root parameter's argument as the host list has it: 0 while not known,
// else the Arg; a view's address or a table's handle; a block of constants.
struct Had {
  u8 kind = 0;
  u64 value = 0;
  std::vector<u32> words;
};

// A word range [begin, end).
struct Span32 {
  usize begin = 0;
  usize end = 0;
  [[nodiscard]] bool empty() const noexcept { return begin >= end; }
  bool operator==(const Span32&) const = default;
};

// D3D12 preserves untouched root constants: the words from the first
// changed to the last changed (all of `next` where `prev` is not known or of
// another length; none where they are equal).
[[nodiscard]] Span32 constant_span(const std::vector<u32>* prev, std::span<const u32> next);

struct Sent {
  std::array<std::vector<Had>, 2> had;

  // A root signature was set at the bind point: none of its arguments is
  // known.
  void begin(bool compute);
  void forget(bool compute, u32 param);
  Had& at(bool compute, u32 param);
  // Sets the view at address `value`, or the table at handle `value`, at root
  // parameter `param`, unless the list has it there.
  void set(const HostList* list, bool compute, u32 param, Arg kind, u64 value);
  // The word range the caller must write at this bind point.
  Span32 update_constants(bool compute, u32 param, std::span<const u32> values);
  // Sets the constants `values`, the whole of root parameter `param`, unless
  // the list has them there.
  void constants(const HostList* list, bool compute, u32 param, std::span<const u32> values);
};

// ---- The pass over a heap's buffer views (draw.rs's `Picks`) ----

struct PickedCopy {
  ShadowRef shadow;
  u64 from = 0;
  u64 to = 0;
};
struct Picked {
  std::optional<PickedCopy> copy;
  std::pair<u64, u64> watch;
  std::optional<u32> entry;
};
struct Span {
  ShadowRef shadow;
  std::map<u64, u32> from;
  std::map<u64, u32> to;
};
struct PairHash {
  usize operator()(const std::pair<u64, u64>& p) const noexcept {
    return static_cast<usize>(mix64(p.first * 0x9e37'79b9'7f4a'7c15ull ^ p.second));
  }
};
using ListViews = FlatMap<std::pair<u64, u64>, u32, PairHash>;
struct Picks {
  u64 passes = 0;
  u64 seq = 0;
  u64 ended = 0;
  std::unordered_map<u32, Picked> slots;
  std::set<std::pair<u32, u32>> by_entry;
  // One entry per distinct interval. The common one-slot case needs
  // no tree. Extra slots remain ordered and unique when many views alias.
  struct Watch {
    std::pair<u64, u64> range;
    u32 first;
    std::unique_ptr<std::set<u32>> extra;
    void append(std::vector<u32>& out) const {
      out.push_back(first);
      if (extra) out.insert(out.end(), extra->begin(), extra->end());
    }
  };
  struct Bucket {
    u64 end = 0;
    std::vector<Watch> watches;
  };
  // Group by start address. A watch spanning multiple pages is stored
  // once. The high-water end may overestimate, never underestimate.
  static constexpr u64 kPage = u64{1} << 21;
  std::map<u64, Bucket> pages;
  std::unordered_map<std::pair<u64, u64>, usize, PairHash> by_watch;
  void changed_slots(std::span<const std::pair<u64, u64>> changes, std::vector<u32>& out) const;
  std::unordered_map<usize, Span> spans;
  // Sorted (copy, from, to) snapshot reused by heap_buffers when
  // LARP_NEO_FAST_HEAP_PASS is enabled and span membership/bounds are unchanged.
  bool spans_dirty = true;
  std::shared_ptr<const std::vector<std::tuple<ShadowRef, u64, u64>>> cached_spans;
  u32 views = 0;

  std::optional<Picked> take(u32 slot);
  void put(u32 slot, Picked picked);
};

// Drops the per-heap buffer-view cache when a title heap's HostHeap goes.
void forget_heap(const descriptor::host::HostHeap* host);
void forget_heap_at(usize host_ptr);
// The cache: lock it for the time of a use.
std::mutex& heap_picks_lock() noexcept;
std::unordered_map<usize, Picks>& heap_picks() noexcept;

// `ranges` in order, those that meet joined (in place).
void joined(std::vector<std::pair<u64, u64>>& ranges);
// Whether one of the ranges of `joined` meets [start, end).
[[nodiscard]] bool meets(std::span<const std::pair<u64, u64>> joined, std::pair<u64, u64> range);

// ---- Counters ----

// Draws run on the host so far; draws, mesh dispatches and dispatches not run
// (no host pipeline) since the last take; dispatches run.
[[nodiscard]] u64 drawn() noexcept;
[[nodiscard]] u64 take_dropped() noexcept;
[[nodiscard]] u64 dropped_now() noexcept;
[[nodiscard]] u64 dispatched() noexcept;
namespace counters {
extern std::atomic<u64> drawn;
extern std::atomic<u64> dropped;
extern std::atomic<u64> dispatched;
// Passes over the view heap's buffer views and the microseconds they took;
// views looked at and copies refreshed; views by what named them.
extern std::atomic<u64> heap_buffer_passes;
extern std::atomic<u64> heap_buffer_micros;
extern std::array<std::atomic<u64>, 2> heap_pass_views;
extern std::array<std::atomic<u64>, 5> heap_pass_why;
}  // namespace counters

// ---- Fixed-function state and small helpers ----

// rects * factor * stride, none where it overflows.
[[nodiscard]] std::optional<u64> rects_scratch_len(u64 rects, u64 factor, u64 stride) noexcept;
void set_root(std::vector<Root>& roots, u32 slot, Root root);

[[nodiscard]] bool f32_array_eq(std::span<const f32> a, std::span<const f32> b) noexcept;
[[nodiscard]] bool viewports_eq(std::span<const Viewport> a, std::span<const Viewport> b) noexcept;
[[nodiscard]] bool rects_eq(std::span<const Rect> a, std::span<const Rect> b) noexcept;
// The HUD's scissors (in 3840x2160) projected onto `viewport`, into `output`.
void map_hud_scissors_into(std::vector<Rect>& output, std::span<const Rect> source, const Viewport& viewport);

// Fixed-function state, straight onto the host list.
void viewports(const HostList* list, std::span<const Viewport> viewports);
void scissors(const HostList* list, std::span<const Rect> rects);
void blend_factor(const HostList* list, const std::array<f32, 4>* factor);
void stencil_ref(const HostList* list, u32 reference);
void depth_bounds(const HostList* list, f32 min, f32 max);
// The title's topology on the host: rectangles and the console's other own
// topologies as triangle lists.
void emit_topology(const HostList* list, u32 topology);

// ---- Host copies by address, upload blocks, constant views (gpu-draw-3) ----

// A list's vertex or index input as last made: ((list, epoch), address,
// bytes, stride or format).
using InputKey = std::tuple<std::pair<u64, u64>, u64, u64, u32>;

// Who asks the bind path for a host copy by address (diagnostics' counts).
enum class Asker : u8 { Vertex, Index, RootCbv, ViewBias, Constants, Indirect, TableView, RootSrv };

inline constexpr usize kMemoSlots = 64;

// The host copies `shadow::find` gave a list's draws, by (address, length),
// one per slot by a hash of the two (a later answer takes the slot); bytes of
// the fed heap are answered ahead of it. An answer stands while no change was
// told (`descriptor::stage::seq`), in the frame it was given in: emptied when
// the count moves or the frame changes (at the next ask), and when the list's
// tables are done or its state cleared.
struct Memo {
  struct Slot {
    u64 address = 0;
    u64 len = 0;
    ShadowRef shadow;
  };
  std::vector<std::optional<Slot>> slots;
  // Slots that hold an answer.
  usize filled = 0;
  // The count of changes and the frame the answers were given at.
  u64 seq = 0;
  u64 frame = 0;

  void clear();
  // The copy `shadow::find(address, len)` gives now: kept, or found and kept.
  [[nodiscard]] ShadowRef find(u64 address, u64 len, Asker asker);
};
// The slot of (address, len).
[[nodiscard]] usize memo_slot(u64 address, u64 len) noexcept;

// host.rs's KEEP_BYTES: a container reused keeps no more room than this.
inline constexpr usize kKeepBytes = usize{256} << 10;
template <class T>
void reuse_vec(std::vector<T>& v) {
  if (v.capacity() > kKeepBytes / sizeof(T)) {
    std::vector<T>().swap(v);
  } else {
    v.clear();
  }
}
template <class M>
void reuse_map(M& m) {
  if (m.bucket_count() * sizeof(typename M::value_type) > kKeepBytes) {
    M().swap(m);
  } else {
    m.clear();
  }
}

// What one bind puts together, kept for its room.
struct Scratch {
  // A stage's user-data dwords (bind).
  std::vector<u32> values;
  // The tables' user-data dwords of a stage that reads its tables through
  // lists, by root parameter (table_lists).
  std::vector<std::pair<u8, u32>> made;
  // memory_ready: the root views' addresses and the root constants.
  std::vector<u64> addresses;
  std::vector<u32> constants;
  // set_targets: the host's render target views.
  std::vector<usize> rtvs;
  // table_lists: the words of the stage's own lists, where the stage reads
  // each table's list, and the entries one table selects.
  std::vector<u32> words;
  std::vector<Placed> starts;
  std::vector<u32> selected;
  void clear();
};

// Memory the list handed out for the CPU to write and the GPU to read at
// the same address, the list's until its reset: ours, not title memory. A
// root view bound inside it shows the block's bytes as they are when the
// list is submitted, in the host list's upload memory.
struct UploadBlock {
  u64 start = 0;
  u64 len = 0;
  // The block's bytes in the host list's upload memory: the buffer, the
  // offset there and the host GPU address. Made at the first bind.
  struct Copy {
    HostRef buffer;
    u64 offset = 0;
    u64 gpu = 0;
  };
  std::optional<Copy> copy;
};
[[nodiscard]] bool in_blocks(std::span<const UploadBlock> blocks, u64 address) noexcept;

// Where a draw reads the constants of a table's constant view: in the heap
// view (HostHeap::heap_view) at `units` of 16 bytes; or at byte `offset` of
// a buffer of the host's, on 256 bytes with room for the view.
struct Constants {
  enum class Kind : u8 { InHeap, At };
  Kind kind = Kind::At;
  u32 units = 0;
  HostRef buffer;
  u64 offset = 0;
};

// A table's constant view of `size` bytes at `address` inside a piece, not
// on 256 bytes of its buffer: its system copy's bytes read into the list's
// scratch memory now. None where a program was declared to write the piece
// or with no scratch memory.
[[nodiscard]] std::optional<Constants> piece_constants(const HostList* list, u64 address, u32 size);
// Where a table's constant view of `size` bytes at `address` reads its
// constants for a draw of `list` (`host`: the title's graphics heap).
[[nodiscard]] std::optional<Constants> table_constants(const HostList* list, const descriptor::host::HostHeap* host,
                                                       Memo& memo, u64 address, u32 size);
// The host address of a root constant buffer view (`size`: what the
// engine's setter stored for it, 0: nothing).
[[nodiscard]] std::optional<u64> root_view(const HostList* list, Memo& memo, u64 address, u64 size);
// USER_VIEW_BIAS of a root view in a host copy: the bytes it begins past 16.
[[nodiscard]] u32 bias_in(const shadow::Shadow& copy, u64 address);
// The user-data dword `USER_VIEW_BIAS` of the root view at `slot` of `roots`.
template <class F>
[[nodiscard]] u32 view_bias(std::span<const Root> roots, std::span<const UploadBlock> blocks, u8 slot, F&& find) {
  if (slot >= roots.size()) return 0;
  const auto* view = std::get_if<RootView>(&roots[slot]);
  if (view == nullptr) return 0;
  const u64 address = view->address;
  if (in_blocks(blocks, address)) return static_cast<u32>(address & 15);
  const ShadowRef s = find(address);
  return s ? bias_in(*s, address) : 0;
}
// Brings a root shader resource view at `address` in `copy` up to date for
// a draw (`size` from the engine's setter: that many bytes, exactly).
void refresh_root_srv(const HostList* list, const ShadowRef& copy, u64 address, u64 size, u64 len);
// Binds host address `gpu` as the root SRV at `param`, or with none the
// buffer of zeros. False if there is nothing to bind.
bool root_srv_at(Sent& sent, const HostList* list, std::optional<u64> gpu, u32 param, bool compute);

// A root UAV's slot of the list's own and the copy it shows.
using RootSlot = std::pair<u32, ShadowRef>;
struct RootUavKey {
  usize heap = 0;
  u64 address = 0;
  u64 len = 0;
  bool operator==(const RootUavKey&) const = default;
};
struct RootUavHash {
  usize operator()(const RootUavKey& k) const noexcept {
    return std::hash<u64>{}((k.heap * 0x9e37'79b9'7f4a'7c15ull ^ k.address) * 0x9e37'79b9'7f4a'7c15ull ^ k.len);
  }
};

// ---- What one title list has set, and what its host list was last given ----
//
// Fields of the later steps (the targets' views, the dynamic slots, the held
// resources, the order of lists, the root UAV slots, the singles, the list
// views, the upload blocks, the scratch, the memo, the input buffers) come
// with the functions that use them.
struct State {
  u8 hud_radar_group = 0;
  usize pipeline = 0;
  std::array<usize, 2> heaps{};
  std::vector<Root> graphics;
  std::vector<Root> compute;
  std::array<VertexView, 32> vertex{};
  IndexView index{};
  std::vector<usize> targets;
  usize depth = 0;
  u64 targets_key = 0;
  u32 depth_state = 0;
  std::optional<std::pair<std::pair<u64, u64>, u32>> targets_noted;
  u32 topology = 0;
  bool topology_set = false;
  std::vector<u64> target_handles;
  u64 depth_handle = 0;
  bool targets_set = false;
  std::vector<descriptor::RtvRecord> target_views;
  std::optional<descriptor::RtvRecord> depth_view;
  std::vector<Viewport> viewports;
  std::vector<Rect> scissors;
  std::vector<Rect> hud_scissors;
  std::optional<std::array<f32, 4>> blend;
  std::optional<u32> stencil;
  std::optional<std::array<f32, 2>> depth_bounds;
  std::optional<u64> quad_mask;
  std::optional<std::pair<usize, Quad>> quad_classed;
  u32 quad_bits = 0;
  usize host_pipeline = 0;
  std::array<usize, 2> host_roots{};
  Sent sent;
  std::array<usize, 2> host_heaps{};
  std::array<std::tuple<u64, std::array<usize, 2>, u64>, 2> heap_tables{};
  // Dynamic slots taken: (heap, first, count).
  std::vector<std::tuple<usize, u32, u32>> dynamic;
  // The host resources of views made at single slots of the list's own.
  std::vector<HostRef> held;
  descriptor::stage::Live live;
  Seen seen;
  std::unordered_map<RootUavKey, RootSlot, RootUavHash> root_uav_slots;
  std::array<std::vector<SlotTable>, 2> table_slots;
  FlatMap<u32, std::unique_ptr<Built>> persistent;
  std::vector<std::unique_ptr<Built>> built_pool;
  std::unique_ptr<Built> lent;
  std::pair<usize, std::vector<u32>> singles;
  ListViews list_views;
  bool tables_gone = false;
  std::vector<UploadBlock> upload_blocks;
  u64 part = 0;
  Scratch scratch;
  Memo memo;
  std::optional<InputKey> input_vertex;
  std::optional<InputKey> input_index;
  struct InputCopy {
    bool index = false;
    ShadowRef copy;
    u64 address = 0;
    u64 len = 0;
  };
  std::vector<InputCopy> input_copies;

  State() = default;
  State(const State&) = delete;
  State& operator=(const State&) = delete;
  // The dynamic slots go back.
  ~State();

  template <class F>
  void bind_root_if_changed(bool compute, usize root, F&& set) {
    if (host_roots[compute ? 1 : 0] != root) {
      set();
      host_roots[compute ? 1 : 0] = root;
      sent.begin(compute);
    }
  }
  // The list's submission has run: the dynamic slots its lists and root
  // views took, and what those slots show, are given back.
  void tables_done();
  void upload_block(u64 at, u64 len);
  [[nodiscard]] bool in_upload_block(u64 address) const noexcept;
  // The block's bytes in the list's upload memory at `address`: (buffer,
  // offset, host address, bytes left).
  [[nodiscard]] std::optional<std::tuple<HostRef, u64, u64, u64>> upload_view(const HostList* list, u64 address);
  // Same, returning only the host GPU virtual address without copying HostRef.
  [[nodiscard]] std::optional<u64> upload_view_gpu(const HostList* list, u64 address);
  void reset(usize pipeline_now);
  // What dropping it and taking a new State did, keeping the containers'
  // room: each field in the order of its declaration.
  void clear();

  [[nodiscard]] bool cache_topology(u32 topology_now);
  void set_topology(const HostList* list, u32 topology_now);
  void set_pipeline(usize pipeline_now);
  [[nodiscard]] bool cache_viewports(std::span<const Viewport> now);
  void set_viewports(const HostList* list, std::span<const Viewport> now);
  [[nodiscard]] bool cache_scissors(std::span<const Rect> rects);
  void set_scissors(const HostList* list, std::span<const Rect> rects);
  [[nodiscard]] bool cache_blend_factor(const std::array<f32, 4>* factor);
  void set_blend_factor(const HostList* list, const std::array<f32, 4>* factor);
  [[nodiscard]] bool cache_stencil_ref(u32 reference);
  void set_stencil_ref(const HostList* list, u32 reference);
  [[nodiscard]] bool cache_depth_bounds(f32 min, f32 max);
  void set_depth_bounds(const HostList* list, f32 min, f32 max);
  // Work of the layer's recorded on the host list set its own compute root
  // signature and pipeline: the next dispatch sets the title's again.
  void host_compute_lost() noexcept;

  // ---- gpu-draw-4: what the title sets, what a host list is given again ----
  // The title's quad sample mask (slot 142): sixteen sample enables for each
  // pixel of a 2 x 2 quad, in place of the pipeline's until the next
  // pipeline set.
  void set_quad_mask(u64 mask);
  // What the quad sample mask does to a draw with `p` (kept by p's address).
  [[nodiscard]] Quad quad_class(const pipeline::HostPipeline& p);
  // A draw with the bound pipeline whose quad sample mask enables no pixel
  // and whose first stage stores nothing: not recorded. `masked_out_of`:
  // with the bound pipeline's host pipeline `p` (none: false).
  [[nodiscard]] bool masked_out();
  [[nodiscard]] bool masked_out_of(const pipeline::HostPipeline* p);
  // The host pipeline a draw with `p` runs with: its quad mask variant
  // (`variant()`, pipeline::quad_pipeline) when the mask leaves out pixels
  // of the quad, with their bits kept for the pixel stage; else `p`.
  [[nodiscard]] const pipeline::HostPipeline& quad_pipeline(const pipeline::HostPipeline& p);
  template <class F>
  [[nodiscard]] const pipeline::HostPipeline& quad_pipeline_by(const pipeline::HostPipeline& p, F&& variant) {
    const Quad c = quad_class(p);
    if (c.whole) return p;
    return quad_take(p, c, variant());
  }
  const pipeline::HostPipeline& quad_take(const pipeline::HostPipeline& p, const Quad& c,
                                          const pipeline::HostPipeline* v);
  void set_heaps(std::span<const object::This> now);
  [[nodiscard]] std::vector<Root>& roots(bool compute) noexcept;
  [[nodiscard]] const std::vector<Root>& roots_ref(bool compute) const noexcept;
  // The title binds the view table at `handle` at root parameter `slot`:
  // the slot takes what describes it (tablefill).
  void set_table(bool compute, u32 slot, u64 handle);
  void set_view(bool compute, u32 slot, u64 address, u64 size);
  void set_constants(bool compute, u32 slot, std::span<const u32> values, u32 offset);
  void set_vertex_buffers(u32 start, std::span<const VertexView> views);
  void clear_vertex_buffers(u32 start, u32 count);
  void set_index_buffer(const IndexView* view);
  // Render targets and depth, set on the host list at once.
  void set_targets(const HostList* list, std::span<const u64> handles, u64 depth_now);
  // The targets the title set last, set on `list`.
  void targets_viewed(const HostList* list);
  // `list` is a new host list that continues the title's list (cut at a
  // wait): what the title set so far is set again.
  void replay(const HostList* list);
  // Something not of ours recorded into `list`: as for a new list.
  void after_foreign(const HostList* list);
  void set_again(const HostList* list);
  // The user-data value of a root argument, as translated shaders read it:
  // a table's byte offset in its heap, a constant's value.
  [[nodiscard]] u32 user_value(bool compute, u8 slot, shader::RootType root, u32 dword) const;
  // The first descriptor of the bound heap holding `handle` (heap_of).
  [[nodiscard]] std::optional<u64> heap_start_of(u64 handle) const;

  // ---- gpu-draw-5: what a draw asks before it is recorded ----
  // The title address of the ray-tracing structure the view at dword
  // `dword` of the table at root parameter `slot` names.
  [[nodiscard]] std::optional<u64> structure_view_address(bool compute, u8 slot, u32 dword) const;
  // A user-data dword the host computes for a translated shader (kinds
  // kUserGroupBase, kUserQuadMask, kUserMemoryBase, kUserViewBias,
  // sites::kUserRtas.., kUserViewAddress and + 1).
  [[nodiscard]] u32 host_word(bool compute, u32 kind, u8 slot, u32 dword, const MemoryReady* memory) const;
  // Inline fast path for the host-only user-data kinds every translated shader
  // carries: kUserMemoryBase 0x100, kUserGroupBase 0x104, kUserRtas 0x105..0x108,
  // kUserQuadMask 0x109, kUserZero 0x10a.
  [[nodiscard]] u32 host_word_fast(bool cs, u32 kind, u8 slot, u32 dword, const MemoryReady* memory) const {
    if (kind == 0x10a || kind == 0x104 || (kind >= 0x105 && kind < 0x109)) return 0;
    if (kind == 0x109) return quad_bits;
    if (kind == 0x100) return memory != nullptr ? memory->base : 0;
    return host_word(cs, kind, slot, dword, memory);
  }
  // For a shader that reads title memory by address: memory::ready with
  // the root views' addresses and the root constants (none with no view
  // heap bound, or where memory.rs gives none).
  [[nodiscard]] std::optional<MemoryReady> memory_ready(const HostList* list, bool compute, bool writes);
  // The bound targets for a zone's name: the first one's size (the depth
  // texture's with none) and how many there are.
  [[nodiscard]] std::string targets_name() const;
  // The vertex buffers the input layout reads (`slots`) and, indexed, the
  // index buffer, set on the host list unless they stand as recorded.
  // False if the index buffer has no host copy.
  [[nodiscard]] bool input_buffers(const HostList* list, u32 slots, bool indexed);
  // The render targets and depth texture noted as the draw uses them,
  // unless the list's last uses are as the last note left them.
  void targets_used(const HostList* list);

  // ---- gpu-draw-5b: a draw prepared (draw_ready.cpp) ----
  // A draw (or, `mesh`, a mesh dispatch) with the bound pipeline made
  // ready on `list`: its quad variant bound (DrawHooks::bind), the input
  // buffers set and the targets' uses noted. False: the draw is dropped
  // (a skipped pipeline, none, one of another kind, or what bind or
  // input_buffers refuse).
  [[nodiscard]] bool prepare(const HostList* list, bool indexed);
  [[nodiscard]] bool prepare_for(const HostList* list, bool indexed, bool mesh);
  // As prepare_for with the bound pipeline's host pipeline `p` and its
  // quad variant `variant()`.
  template <class F>
  [[nodiscard]] bool prepare_with(const HostList* list, const pipeline::HostPipeline* p, bool indexed, bool mesh,
                                  F&& variant) {
    if (!prepare_kind(p, mesh)) return false;
    return prepare_bound(list, quad_pipeline_by(*p, variant), indexed);
  }
  [[nodiscard]] bool prepare_kind(const pipeline::HostPipeline* p, bool mesh) const;
  [[nodiscard]] bool prepare_bound(const HostList* list, const pipeline::HostPipeline& p, bool indexed);
};

// What the quad sample mask `mask` does to a draw with `samples` samples
// and sample mask `sample_mask`.
[[nodiscard]] Quad quad_class_of(u64 mask, u32 samples, u32 sample_mask) noexcept;
// What a depth view (description words, D3D12_DEPTH_STENCIL_VIEW_DESC's
// layout; none: the texture's own) does with its texture.
[[nodiscard]] u32 depth_state(ID3D12Resource* texture, const std::array<u32, 6>* desc);
// A dispatch counted in threads, as groups of the program's thread-group size.
[[nodiscard]] std::array<u32, 3> groups_of(const pipeline::HostPipeline& p, std::array<u32, 3> threads);
// Where a compute pipeline's program takes the number of its first thread
// group: the root parameter of its user data and the dword in it.
[[nodiscard]] std::optional<std::pair<u32, u32>> group_base(const pipeline::HostPipeline& p);
// The kind a list's entry is made readable as: its class in the layout.
[[nodiscard]] ViewKind entry_kind(u32 entry) noexcept;
// A list's entry with what a walk found.
[[nodiscard]] u32 walked(u32 entry, const Entry& found) noexcept;
// How long a readable answer stands; with none, owed at every read.
[[nodiscard]] inline Lasts lasts_of(const std::optional<Steady>& steady) noexcept {
  return steady ? steady->lasts() : Lasts::Counts;
}

}  // namespace larp::gpu::draw
