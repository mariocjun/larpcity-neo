// The C++ GPU layer behind the front end's calls (layer_cpp.h): each function is its larp_rs_ namesake
// (ffi/larp-gpu-ffi lib.rs, heap_events.rs, mods.rs, overlay.rs, title_mips.rs, upscale.rs) on the C++ port of the
// module it calls. Compiled into a `larp` with LARP_CPP_GPU; called only when the C++ layer runs.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#include "layer_cpp.h"

#include <array>
#include <atomic>
#include <cstring>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <windows.h>

#include "larp/gpu/bvh.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/copyback.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/dlss.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/ffx.h"
#include "larp/gpu/fsr.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/mfg.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/overlay.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/pieces.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/planes.h"
#include "larp/gpu/reflex.h"
#include "larp/gpu/resource.h"
#include "larp/gpu/rootsize.h"
#include "larp/gpu/sharpen.h"
#include "larp/gpu/slfg.h"
#include "larp/gpu/slotfree.h"
#include "larp/gpu/streamed.h"
#include "larp/gpu/tablefill.h"
#include "larp/gpu/texevents.h"
#include "larp/gpu/wcdemand.h"
#include "larp/gpu/wcheap.h"

namespace larp::app::cpp_gpu {

namespace {

std::string_view text_of(const uint8_t* at, size_t len) {
  return at == nullptr ? std::string_view() : std::string_view(reinterpret_cast<const char*>(at), len);
}
// What fits of `text` into the caller's buffer; the whole length (gpu_rust.h's convention).
size_t give_text(std::string_view text, uint8_t* buf, size_t cap) {
  const size_t n = text.size() < cap ? text.size() : cap;
  if (buf != nullptr && n != 0) std::memcpy(buf, text.data(), n);
  return text.size();
}
bool give_u64(std::optional<u64> value, uint64_t* out) {
  if (!value) return false;
  if (out != nullptr) *out = *value;
  return true;
}
bool give_address(const std::expected<usize, std::string_view>& result, uintptr_t* out, uint8_t* err, size_t cap,
                  size_t* err_len) {
  if (result) {
    if (out != nullptr) *out = *result;
    return true;
  }
  const size_t n = give_text(result.error(), err, cap);
  if (err_len != nullptr) *err_len = n;
  return false;
}
template <class F>
uintptr_t address_of(F* f) {
  return reinterpret_cast<uintptr_t>(f);
}
std::wstring wide(std::string_view text) {
  if (text.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
  std::wstring out(static_cast<usize>(n > 0 ? n : 0), L'\0');
  if (n > 0) MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), n);
  return out;
}

gpu::streamed::Windows windows_of(larp_rs_windows_t w) { return {.cpu = w.cpu, .size = w.size, .gpu = w.gpu}; }
gpu::wcheap::Resource resource_of(larp_rs_wcheap_resource_t r) {
  return {.mem_flags = r.mem_flags, .bind = r.bind, .memory = r.memory, .len = r.len};
}
gpu::wcheap::Lock lock_of(const larp_rs_wcheap_lock_t& l) {
  gpu::wcheap::Lock out;
  out.ptr = l.ptr, out.size = l.size, out.mode = l.mode;
  if (l.has_resource) out.resource = resource_of(l.resource);
  return out;
}

}  // namespace

// ---- memory

void title_wc_heap(uintptr_t allocator) { gpu::hostmem::title_wc_heap(allocator); }
void wcdemand_arm(uintptr_t allocator) { gpu::wcdemand::arm(allocator); }
void wcdemand_allocated(uintptr_t allocator, uintptr_t at, size_t len) {
  gpu::wcdemand::allocated(allocator, at, len);
}
void wcdemand_freeing(uintptr_t allocator, uintptr_t at) { gpu::wcdemand::freeing(allocator, at); }

// ---- the streaming pager

void pager_install(const larp_rs_pager_title_t* t, bool (*in_flight)(uintptr_t at, size_t len), bool has_budget,
                   uint64_t budget) {
  gpu::pager::install({.lock = t->lock,
                       .lock_fn = t->lock_fn,
                       .unlock_fn = t->unlock_fn,
                       .used = t->used,
                       .budget = t->budget,
                       .starved = t->starved,
                       .peak = t->peak,
                       .categories = t->categories},
                      in_flight, has_budget ? std::optional<u64>(budget) : std::nullopt);
}
void pager_open(uintptr_t base, size_t len) { gpu::pager::open(base, len); }
void pager_not_reserved(size_t len) { gpu::pager::not_reserved(len); }
bool pager_alloc_map(uint8_t* map) { return gpu::pager::alloc_map(map); }
void pager_free_map(uint8_t* map) { gpu::pager::free_map(map); }

// ---- streamed chunks

void streamed_placed(larp_rs_windows_t w, const uintptr_t (*chunks)[2], size_t count) {
  std::vector<std::pair<usize, usize>> list;
  if (chunks != nullptr) {
    list.reserve(count);
    for (size_t i = 0; i < count; ++i) list.emplace_back(chunks[i][0], chunks[i][1]);
  }
  gpu::streamed::placed(windows_of(w), list);
}
void streamed_filled(larp_rs_windows_t w, uintptr_t memory, size_t len) {
  gpu::streamed::filled(windows_of(w), memory, len);
}
void streamed_released(larp_rs_windows_t w, uintptr_t title, size_t size, bool in_map) {
  using gpu::streamed::Release;
  gpu::streamed::released(windows_of(w), title, size, in_map ? Release::InMap : Release::Chunk);
}

// ---- pieces, root sizes

void pieces_open(uintptr_t base, size_t len) { gpu::pieces::open(base, len); }
void pieces_not_reserved(size_t len) { gpu::pieces::not_reserved(len); }
bool pieces_holds(uint64_t at, uint64_t len) { return gpu::pieces::holds(at, len); }
void pieces_classes(uintptr_t placed, uintptr_t vertex) { gpu::pieces::classes(placed, vertex); }
bool pieces_make(uintptr_t object, uintptr_t vtable, uintptr_t system, size_t len, uint16_t bind, uint64_t* out) {
  return give_u64(gpu::pieces::make(object, vtable, system, len, bind), out);
}
void pieces_unmade(uint64_t address) { gpu::pieces::unmade(address); }
void pieces_ended(uintptr_t object, uintptr_t system) { gpu::pieces::ended(object, system); }
bool pieces_system(uint64_t address, uint64_t* out) { return give_u64(gpu::pieces::system(address), out); }
bool pieces_alias_source(uintptr_t object, uint64_t size, uint64_t* out) {
  return give_u64(gpu::pieces::alias_source(object, size), out);
}
void rootsize_hooked() { gpu::rootsize::hooked(); }
void rootsize_learned(bool compute, uint64_t address, uint64_t size) {
  gpu::rootsize::learned(compute, address, size);
}

// ---- the write-combined heap

void wcheap_ring_filling(bool entering) { gpu::wcheap::ring_filling(entering); }
void wcheap_taken_rings_making(bool entering) { gpu::wcheap::taken_rings_making(entering); }
void wcheap_object_rings_making(bool entering) { gpu::wcheap::object_rings_making(entering); }
void wcheap_creating(uint16_t bind, uint16_t mem_flags, bool allocates, bool initial_data) {
  gpu::wcheap::creating(bind, mem_flags, allocates, initial_data);
}
void wcheap_create_ended(bool ok) { gpu::wcheap::create_ended(ok); }
void wcheap_created(larp_rs_wcheap_resource_t r, bool initial_data) {
  gpu::wcheap::created(resource_of(r), initial_data);
}
void wcheap_created_borrowed(larp_rs_wcheap_resource_t r) { gpu::wcheap::created_borrowed(resource_of(r)); }
void wcheap_buffer_releasing(larp_rs_wcheap_resource_t r) { gpu::wcheap::buffer_releasing(resource_of(r)); }
void wcheap_borrowed_releases_seen() { gpu::wcheap::borrowed_releases_seen(); }
void wcheap_released(uintptr_t memory, uint8_t cpu_kind) { gpu::wcheap::released(memory, cpu_kind); }
void wcheap_locked(const larp_rs_wcheap_lock_t* l) { gpu::wcheap::locked(lock_of(*l)); }
void wcheap_unlocking(const larp_rs_wcheap_lock_t* l) { gpu::wcheap::unlocking(lock_of(*l)); }

// ---- texture events

void texevents_unlocking(bool has, uint8_t mode) {
  gpu::texevents::unlocking(has ? std::optional<u8>(mode) : std::nullopt);
}
void texevents_video_skipped(uint8_t why) {
  using gpu::texevents::VideoSkip;
  gpu::texevents::video_skipped(why == 0   ? VideoSkip::NoTextures
                                : why == 1 ? VideoSkip::NotPlaying
                                           : VideoSkip::SetIndex);
}
void texevents_video_written(larp_rs_windows_t w, uintptr_t player, uint32_t set, const larp_rs_video_plane_t* planes,
                             size_t count) {
  std::vector<std::pair<u32, usize>> list;
  if (planes != nullptr) {
    list.reserve(count);
    for (size_t i = 0; i < count; ++i) list.emplace_back(planes[i].plane, planes[i].at);
  }
  const gpu::streamed::Windows windows = windows_of(w);
  gpu::texevents::video_written([windows](usize at) { return windows.bound(at); }, player, set, list);
}

// ---- frames, tables, view slots

void wait_until_all_made() { gpu::pipeline::wait_until_all_made(); }
void render_phases_hooked() { gpu::pipeline::render_phases_hooked(); }
void reflex_set(uint8_t mode) {
  using gpu::reflex::Mode;
  gpu::reflex::set(mode == 0 ? Mode::Off : mode == 1 ? Mode::On : Mode::Boost);
}
void reflex_tick_begin() { gpu::reflex::tick_begin(); }
void reflex_tick_end() { gpu::reflex::tick_end(); }
void reflex_frame_posted(uint64_t token) { gpu::reflex::frame_posted(token); }
void reflex_frame_built() { gpu::reflex::frame_built(); }
void tablefill_filled(uint64_t table, uint64_t layout) { gpu::tablefill::filled(table, layout); }
void tablefill_persistent_tables(uintptr_t array, size_t count, uintptr_t made, uintptr_t layout_at,
                                 uintptr_t table_at) {
  gpu::tablefill::persistent_tables(array, count, made, layout_at, table_at);
}
void view_slot_freeing(uint64_t handle) { gpu::descriptor::view_slot_freeing(handle); }
void view_slot_freed(uint64_t handle) { gpu::descriptor::view_slot_freed(handle); }
void slotfree_placed(uintptr_t push) { gpu::slotfree::placed(push); }
void slotfree_defer(uint64_t slot) { gpu::slotfree::defer(slot); }
uint32_t cardmem_texture_drop() { return gpu::cardmem::texture_drop(); }
uint32_t cardmem_band_drop(uint32_t band) { return gpu::cardmem::band_drop(band); }
void cardmem_texture_drop_placed() { gpu::cardmem::texture_drop_placed(); }
void cardmem_ask_texture_drop(uint32_t levels) { gpu::cardmem::ask_texture_drop(levels); }

// ---- the upscaler, frame generation, the picture

bool dlss_wanted() { return gpu::dlss::wanted(); }
void dlss_render_thread_hooked() { gpu::dlss::render_thread_hooked(); }
void dlss_render_frame_begins() { gpu::dlss::render_frame_begins(); }
bool dlss_answers() { return gpu::dlss::answers(); }
void dlss_mode_picked(uint32_t picked, uint32_t answered) { gpu::dlss::mode_picked(picked, answered); }
void dlss_resetting() { gpu::dlss::resetting(); }
void dlss_reset_hooked(uintptr_t request) { gpu::dlss::reset_hooked(request); }
void dlss_not_used(const uint8_t* why, size_t len) { gpu::dlss::not_used(text_of(why, len)); }
void dlss_missing(uint32_t upscaler, const uint8_t* why, size_t len) {
  gpu::dlss::missing(upscaler, text_of(why, len));
}
void dlss_render_size(int32_t width, int32_t height, int32_t out[2]) {
  const std::pair<i32, i32> size = gpu::dlss::render_size(width, height);
  out[0] = size.first, out[1] = size.second;
}
bool dlss_live() { return gpu::dlss::live(); }
void dlss_ask_upscaler(bool has, uint32_t which) {
  gpu::dlss::ask_upscaler(has ? std::optional<u32>(which) : std::nullopt);
}
void dlss_ask_scale(double scale) { gpu::dlss::ask_scale(scale); }
void dlss_ffx_functions(uintptr_t out[4]) {
  out[0] = address_of(&gpu::dlss::create_context);
  out[1] = address_of(&gpu::dlss::destroy_context);
  out[2] = address_of(&gpu::dlss::query);
  out[3] = address_of(&gpu::dlss::dispatch);
}
size_t upscaler_prepare(uint32_t which, bool* ok, uint8_t* buf, size_t cap) {
  std::expected<std::string, std::string> result = std::unexpected(std::string("no such upscaler"));
  switch (which) {
    case 0: result = gpu::dlss::prepare(); break;
    case 1: result = gpu::fsr::prepare(gpu::ffx::Library::Amd); break;
    case 2: result = gpu::ffx::prepare(gpu::ffx::Library::Amd); break;
    case 3: result = gpu::fsr::prepare(gpu::ffx::Library::Ditto); break;
    default: break;
  }
  if (ok != nullptr) *ok = result.has_value();
  return give_text(result ? *result : result.error(), buf, cap);
}

namespace {
std::atomic<bool (*)(larp_rs_camera_t*)> g_camera_source{nullptr};
std::optional<gpu::dlssfg::Camera> camera_source() {
  const auto source = g_camera_source.load(std::memory_order_acquire);
  larp_rs_camera_t c{};
  if (source == nullptr || !source(&c)) return std::nullopt;
  gpu::dlssfg::Camera out;
  static_assert(sizeof out.matrix == sizeof c.matrix);
  std::memcpy(out.matrix.data(), c.matrix, sizeof c.matrix);
  out.near_plane = c.near_plane, out.far_plane = c.far_plane;
  out.fov_degrees = c.fov_degrees, out.aspect = c.aspect;
  return out;
}
}  // namespace
void dlssfg_set_camera_source(bool (*source)(larp_rs_camera_t* out)) {
  bool (*none)(larp_rs_camera_t*) = nullptr;
  if (g_camera_source.compare_exchange_strong(none, source, std::memory_order_acq_rel))  // first call wins
    gpu::dlssfg::set_camera_source(&camera_source);
}
uint32_t dlssfg_ask(uint32_t count) { return gpu::dlssfg::ask(count); }
void dlssfg_ask_generator(bool has, uint32_t which) {
  gpu::dlssfg::ask_generator(has ? std::optional<u32>(which) : std::nullopt);
}
size_t dlssfg_prepare(uint8_t* buf, size_t cap) {
  std::string text;
  bool first = true;
  for (const std::string& line : gpu::dlssfg::prepare()) {
    if (!std::exchange(first, false)) text += '\n';
    text += line;
  }
  return give_text(text, buf, cap);
}
void sharpen_ask(double strength) { gpu::sharpen::ask(strength); }
void exposure_ask(double ev) { gpu::planes::ask_exposure(ev); }
size_t status(uint32_t which, uint8_t* buf, size_t cap) {
  std::string text;
  switch (which) {
    case 0: text = gpu::reflex::status(); break;
    case 1: text = gpu::dlss::status(); break;
    case 2: text = gpu::dlssfg::status(); break;
    case 3: text = gpu::sharpen::status(); break;
    case 4: text = gpu::cardmem::texture_drop_status(); break;
    default: break;
  }
  return give_text(text, buf, cap);
}
void overlay_show(uint16_t columns, const larp_rs_overlay_row_t* rows, size_t count) {
  namespace ov = gpu::overlay;
  // The interface's numbers (gpu_rust_runtime.h); any other is the plain text or row.
  const auto tone_of = [](uint8_t tone) -> ov::Tone {
    switch (tone) {
      case 0: return ov::Tone::Heading;
      case 2: return ov::Tone::Dim;
      case 3: return ov::Tone::Value;
      case 4: return ov::Tone::Fixed;
      case 5: return ov::Tone::Now;
      case 6: return ov::Tone::Later;
      default: return ov::Tone::Text;
    }
  };
  const auto band_of = [](uint8_t band) -> ov::Band {
    switch (band) {
      case 1: return ov::Band::Title;
      case 2: return ov::Band::Selected;
      case 3: return ov::Band::Rule;
      default: return ov::Band::Plain;
    }
  };
  ov::Panel panel;
  panel.columns = columns;
  for (size_t i = 0; rows != nullptr && i < count; ++i) {
    ov::Row row;
    row.band = band_of(rows[i].band);
    for (size_t k = 0; rows[i].spans != nullptr && k < rows[i].count; ++k) {
      const larp_rs_overlay_span_t& s = rows[i].spans[k];
      ov::Span span;
      span.column = s.column;
      span.text = text_of(s.text, s.len);
      span.tone = tone_of(s.tone);
      row.spans.push_back(std::move(span));
    }
    panel.rows.push_back(std::move(row));
  }
  ov::show(std::move(panel));
}
void overlay_hide() { gpu::overlay::hide(); }

// ---- the ray-tracing structures

void bvh_functions(uintptr_t out[4]) {
  out[0] = address_of(&gpu::bvh::prebuild);
  out[1] = address_of(&gpu::bvh::build);
  out[2] = address_of(&gpu::bvh::rehydrate);
  out[3] = address_of(&gpu::bvh::copy);
}
void bvh_now_hooked(uintptr_t console_prebuild) { gpu::bvh::now_hooked(console_prebuild); }
uint64_t bvh_structure_block(uint64_t size, void* ctx, uint64_t (*title)(void* ctx, uint64_t size)) {
  return gpu::bvh::structure_block(size, ctx, title);
}
bool bvh_structure_freed(uint64_t at) { return gpu::bvh::structure_freed(at); }
void bvh_arena_at(uintptr_t global, bool has_failures, uintptr_t failures) {
  gpu::bvh::arena_at(global, has_failures ? std::optional<usize>(failures) : std::nullopt);
}

// ---- copies back

bool copyback_texture_buffer(uintptr_t resource, uint8_t which, uintptr_t* out, uint8_t* err, size_t cap,
                             size_t* err_len) {
  using gpu::copyback::Case;
  const Case c = which < 4 ? static_cast<Case>(which) : Case::ReadMap;
  if (c == Case::WaterTarget) {
    // Validate before even a cache hit. Keep the object alive through the
    // lookup, host copy and registration, without holding a table lock.
    gpu::resource::TextureHold hold(resource);
    if (!hold)
      return give_address(std::unexpected("the water target resource is not a live layer texture"), out, err, cap,
                          err_len);
    auto result = gpu::copyback::texture_buffer(resource, c);
    // Another setup hold alone cannot keep the returned CPU pointer valid.
    if (!hold.release() && result)
      result = std::unexpected("the water target resource was released during readback setup");
    return give_address(result, out, err, cap, err_len);
  }
  return give_address(gpu::copyback::texture_buffer(resource, c), out, err, cap, err_len);
}
bool copyback_card_written(uintptr_t resource) { return gpu::copyback::card_written(resource); }
bool copyback_item_block(uintptr_t resource, uint32_t level, uint32_t slice, uint32_t pitch, uint32_t size,
                         uintptr_t* out, uint8_t* err, size_t cap, size_t* err_len) {
  return give_address(gpu::copyback::item_block(resource, level, slice, pitch, size), out, err, cap, err_len);
}
bool copyback_item_copy(uintptr_t list, uintptr_t block) { return gpu::copyback::item_copy(list, block); }
bool copyback_item_free(uintptr_t block) { return gpu::copyback::item_free(block); }

// ---- the heap feed

bool heapfeed_on() { return gpu::heapfeed::on(); }
void heapfeed_written(uintptr_t address, size_t len, uint8_t event) {
  if (event >= gpu::heapfeed::kEvents) return;
  gpu::heapfeed::written(address, len, static_cast<gpu::heapfeed::Event>(event));
}
void heapfeed_cards_own(const larp_rs_heap_range_t* ranges, size_t count) {
  std::vector<std::pair<usize, usize>> own;
  for (size_t i = 0; ranges != nullptr && i < count; ++i) own.emplace_back(ranges[i].from, ranges[i].to);
  gpu::heapfeed::cards_own(own);
}
void heapfeed_regions(const larp_rs_heap_region_t* regions, size_t count) {
  std::vector<gpu::heapfeed::Region> named;
  // The names are the hooks' literals (heap_events.h), NUL-terminated.
  for (size_t i = 0; regions != nullptr && i < count; ++i)
    named.push_back({.name = regions[i].name == nullptr ? "" : reinterpret_cast<const char*>(regions[i].name),
                     .from = regions[i].from,
                     .to = regions[i].to});
  gpu::heapfeed::regions(named);
}
void heapfeed_transient_pool(uintptr_t from, uintptr_t to) { gpu::heapfeed::transient_pool(from, to); }
void heapfeed_flipped() { gpu::heapfeed::flipped(); }
void heapfeed_hooked() { gpu::heapfeed::hooked(); }

// ---- the mip handles

uint64_t mips_hand_out(const larp_rs_mip_range_t* r) {
  gpu::mips::Range range;
  range.kind = r->kind == 0 ? gpu::mips::Kind::Whole : gpu::mips::Kind::InPlace;
  range.texinfo = r->texinfo;
  range.cls = r->klass;
  std::memcpy(range.desc.data(), r->desc, sizeof r->desc);
  range.first = r->first;
  range.size = r->size;
  range.cpu_read = r->cpu_read;
  range.shifted = r->shifted;
  if (r->has_content) range.content = gpu::mips::Content{.path = r->content_path, .index = r->content_index};
  return gpu::mips::hand_out(range);
}
uint64_t mips_hand_out_loaded(const larp_rs_mip_loaded_t* l) {
  gpu::mips::Loaded loaded;
  loaded.texture = l->texture;
  std::memcpy(loaded.desc.data(), l->desc, sizeof l->desc);
  loaded.memory = l->memory;
  loaded.size = l->size;
  loaded.row_prefix_len = l->row_prefix_len;
  return gpu::mips::hand_out_loaded(loaded);
}
bool mips_is_handle(uint64_t value) { return gpu::mips::is_handle(value); }
bool mips_is_loaded(uint64_t handle) { return gpu::mips::is_loaded(handle); }
void mips_set_levels(uint64_t handle, uint32_t first) { gpu::mips::set_levels(handle, first); }
bool mips_wants_reads(uint64_t handle) { return gpu::mips::wants_reads(handle); }
void mips_not_read(uint64_t len) { gpu::mips::not_read(len); }
uint8_t* mips_read_into(uint64_t handle, uint64_t offset, uint64_t len) {
  return gpu::mips::read_into(handle, offset, len);
}
void mips_issued(uint64_t handle) { gpu::mips::issued(handle); }
bool mips_reads_pending(uint64_t handle) { return gpu::mips::reads_pending(handle); }
void mips_release(uint64_t handle) { gpu::mips::release(handle); }
void mips_field_names(uint64_t handle, bool names) { gpu::mips::field_names(handle, names); }
void mips_view(const uint32_t* resource, const uint32_t* desc, uint64_t slot) {
  gpu::mips::view(reinterpret_cast<const std::array<u32, 14>*>(resource),
                  reinterpret_cast<const std::array<u32, 16>*>(desc), slot);
}

namespace {
// What a token keeps: the bytes given out, until mips_bytes_free.
using Kept = std::shared_ptr<const std::vector<u8>>;
void give_bytes(Kept bytes, larp_rs_mip_bytes_t given, larp_rs_mip_bytes_t* out) {
  given.at = bytes->data();
  given.len = bytes->size();
  given.token = new Kept(std::move(bytes));
  *out = given;
}
bool give_image(std::optional<gpu::mips::CpuImage> image, larp_rs_mip_bytes_t* out) {
  if (!image || image->bytes == nullptr) return false;
  larp_rs_mip_bytes_t given{};
  given.width = image->width, given.height = image->height, given.depth = image->depth;
  given.row_bytes = image->row_bytes, given.rows = image->rows;
  give_bytes(std::move(image->bytes), given, out);
  return true;
}
}  // namespace
bool mips_cpu_image(uint64_t handle, larp_rs_mip_bytes_t* out) {
  return give_image(gpu::mips::cpu_image(handle), out);
}
bool mips_level_image(uint64_t handle, uint32_t level, larp_rs_mip_bytes_t* out) {
  return give_image(gpu::mips::level_image(handle, level), out);
}
bool mips_memory_start(uint64_t handle, size_t len, larp_rs_mip_bytes_t* out) {
  std::optional<std::vector<u8>> bytes = gpu::mips::memory_start(handle, len);
  if (!bytes) return false;
  give_bytes(std::make_shared<const std::vector<u8>>(std::move(*bytes)), {}, out);
  return true;
}
bool mips_placed_row_prefix(uint64_t handle, size_t len, larp_rs_mip_bytes_t* out) {
  Kept bytes = gpu::mips::placed_row_prefix(handle, len);
  if (bytes == nullptr) return false;
  give_bytes(std::move(bytes), {}, out);
  return true;
}
void mips_bytes_free(void* token) { delete static_cast<Kept*>(token); }

// ---- what the mods loader asks

uint8_t mfg_arch() { return static_cast<uint8_t>(gpu::mfg::arch()); }  // the interface's numbers are Arch's order
bool mfg_external_loaded() { return gpu::mfg::external_loaded(); }
void mfg_set_external_loaded(bool loaded) { gpu::mfg::set_external_loaded(loaded); }
size_t slfg_find_runtime(uint16_t* buf, size_t cap, bool* found) {
  // Mods load before the GPU layer starts. Probe files without installing the renderer's hooks.
  const auto dir = gpu::slfg::find_runtime(gpu::slfg::runtime_lookup());
  std::wstring text;
  if (dir) {
    text = wide(*dir);
  } else {
    text = wide(dir.error().file);
    for (const std::string& folder : dir.error().searched) text += L'\n' + wide(folder);
  }
  if (found != nullptr) *found = dir.has_value();
  const size_t n = text.size() < cap ? text.size() : cap;
  if (buf != nullptr && n != 0) std::memcpy(buf, text.data(), n * sizeof(wchar_t));
  return text.size();
}
void slfg_prefer() { gpu::slfg::prefer(); }

}  // namespace larp::app::cpp_gpu
