// draw.rs's view tables of a stage put together for a bind (gpu-draw-6b)
// with the layer's modules. See draw_tables.h.
#include "larp/gpu/draw_tables.h"

#include <d3d12.h>

#include <format>
#include <mutex>

#include "larp/core/log.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/draw_ready.h"

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";

void warn_once(std::once_flag& flag, const std::string& text) {
  std::call_once(flag, [&] { log_text(Level::Warn, kModule, text); });
}

struct TablesReal {
  State* st = nullptr;

  static const descriptor::Heap* heap(usize h) {
    return &descriptor::heap_of(reinterpret_cast<object::This>(h));
  }
  static std::optional<u32> index(const descriptor::Heap& heap, u64 handle) {
    return descriptor::index_of(heap, handle);
  }
  static const descriptor::host::HostHeap* host(const descriptor::Heap& heap) { return descriptor::host_heap(heap); }
  static bool samplers(const descriptor::Heap& heap) { return descriptor::samplers(heap); }
  static u32 count(const descriptor::host::HostHeap& host) { return host.count(); }
  static std::optional<View> mirror(const descriptor::host::HostHeap& host, u32 index, u64 handle) {
    return host.mirror(index, handle, true);
  }
  static void readable(const HostList* list, ViewKind kind, const View& view) {
    (void)draw::readable(list, kind, view, nullptr);
  }
  static usize key(const descriptor::Heap& heap) { return descriptor::heap_key(heap); }
  static bool region_in(const descriptor::host::HostHeap& host) { return descriptor::stage::region_in(host.heap()); }
  Counts counts_now(const HostList* list) const {
    const u64 live = st->live.begin();
    st->seen.begin(list, live);
    // The counts the lists stand under, before any record's slot is loaded.
    const u64 moved = descriptor::stage::moved();
    st->seen.refreshes_now(list);
    st->seen.textures_now(list);
    st->seen.objects_now();
    return Counts{moved, st->seen.buffers_emptied, st->seen.textures_emptied, st->seen.objects_emptied};
  }
  // halves.rs's counts are the diagnostics build's.
  static void halves_add(u32, u64) {}
  u32 user_value(bool compute, u8 slot, u32 dword) const {
    return st->user_value(compute, slot, shader::RootType::Constants, dword);
  }
  bool stand(const HostList* list, const descriptor::host::HostHeap& host, const descriptor::Heap& heap,
             usize heap_key, bool staged_here, u64 table, u32 first, const Described& described, const Counts& now,
             const Reads& reads, Built& built) const {
    return draw::stand(*st, list, host, heap, heap_key, staged_here, table, first, described, now, reads, built);
  }
  std::vector<HalfTwin> half_twins(const descriptor::Heap& heap, u64 table, std::span<const u32> dwords) const {
    return draw::half_twins(heap, st->live, table, dwords);
  }
  static u32 title_null(const descriptor::host::HostHeap& host) { return host.title_null(); }
  std::optional<u32> twin_entry(const HostList* list, const descriptor::host::HostHeap& host, usize heap_key,
                                const View& view, const View& twin, ViewKind kind) const {
    const auto hook = lists_hooks().twin_entry;
    return hook != nullptr ? hook(*st, list, host, heap_key, view, twin, kind) : std::nullopt;
  }
  std::optional<u32> view_entry(const HostList* list, const descriptor::host::HostHeap& host, usize heap_key,
                                u64 handle, ViewKind kind) const {
    const auto hook = lists_hooks().view_entry;
    return hook != nullptr ? hook(*st, list, host, heap_key, handle, kind) : std::nullopt;
  }
  std::optional<std::pair<usize, u64>> put(const HostList* list, usize heap_key,
                                           const descriptor::host::HostHeap& host, std::span<const u32> words) const {
    return draw::put(*st, list, heap_key, host, words);
  }
  std::optional<Place> place(const HostList* list, usize heap_key, const descriptor::host::HostHeap& host,
                             usize n) const {
    return draw::place(*st, list, heap_key, host, n);
  }
  static void add(u32 counter, u64 by) {
    if (draw_hooks().tablefill_add != nullptr) draw_hooks().tablefill_add(counter, by);
  }
  static u64 gpu_handle(const descriptor::host::HostHeap& host, u32 view) { return host.gpu_handle(view); }
  static void no_view_heap() {
    static std::once_flag flag;
    warn_once(flag, "draw: dropped, a stage reads its tables through lists without a bound view heap");
  }
  static void undescribed(u8 slot, u64 table) {
    static std::once_flag flag;
    warn_once(flag, std::format("descriptor table: a draw or dispatch reads one nothing described (not the table of "
                                "its thread's last fill, not a persistent table), it is dropped slot={} table={:#x}",
                                slot, table));
  }
  static void past_most(u8 slot) {
    static std::once_flag flag;
    warn_once(flag, std::format("table entry: one selected past the most a list holds is not written slot={}", slot));
  }
  static void past_size(u8 slot, u32 reach, u32 count) {
    static std::once_flag flag;
    warn_once(flag, std::format("table entry: a stage names or selects one at or past the table's size, it reads the "
                                "null slot slot={} reach={} count={}",
                                slot, reach, count));
  }
  static void not_one_chunk() {
    static std::once_flag flag;
    warn_once(flag, "draw: dropped, a stage's table lists could not be put in one scratch chunk");
  }
};

}  // namespace

void table_entry(const State& st, const HostList* list, const shader::UsedResource& u, bool compute) {
  TablesReal a;
  table_entry_by(a, st, list, u, compute);
}

bool past_host(const State& st, const shader::UsedResource& u, bool compute) {
  TablesReal a;
  return past_host_by(a, st, u, compute);
}

void sampler_tables(const State& st, const HostList* list, std::span<const shader::UsedResource> used, bool compute) {
  TablesReal a;
  sampler_tables_by(a, st, list, used, compute);
}

std::optional<u64> table_lists(State& st, const HostList* list, const pipeline::Translated& t,
                               const pipeline::Plan& plan, bool compute, std::vector<std::pair<u8, u32>>& made) {
  TablesReal a{&st};
  return table_lists_by(a, st, list, !t.host.half_views.empty(), plan, compute, made);
}

}  // namespace larp::gpu::draw
