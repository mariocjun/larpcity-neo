// See gpu/draw.h. Port of larp-gpu draw.rs at 06c7b857, gpu-draw-2: the
// state that needs no host.
#include "larp/gpu/draw.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/tablefill.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>

#include "larp/core/log.h"
#include "larp/gpu/bufobj.h"

namespace larp::gpu::draw {

namespace {

constexpr const char* kModule = "larp_gpu::draw";
constexpr auto kRelaxed = std::memory_order_relaxed;

DrawHooks g_hooks;

usize side(bool compute) noexcept { return compute ? 1 : 0; }

void add(u32 counter, u64 by) {
  const auto fn = g_hooks.tablefill_add;
  if (fn == tablefill::draw_add) [[likely]]
    tablefill::draw_add(counter, by);
  else if (fn)
    fn(counter, by);
}

}  // namespace

void set_draw_hooks(const DrawHooks& hooks) noexcept { g_hooks = hooks; }
const DrawHooks& draw_hooks() noexcept { return g_hooks; }

namespace counters {
std::atomic<u64> drawn{0};
std::atomic<u64> dropped{0};
std::atomic<u64> dispatched{0};
std::atomic<u64> heap_buffer_passes{0};
std::atomic<u64> heap_buffer_micros{0};
std::array<std::atomic<u64>, 2> heap_pass_views{};
std::array<std::atomic<u64>, 5> heap_pass_why{};
}  // namespace counters

u64 drawn() noexcept { return counters::drawn.load(kRelaxed); }
u64 take_dropped() noexcept { return counters::dropped.exchange(0, kRelaxed); }
u64 dropped_now() noexcept { return counters::dropped.load(kRelaxed); }
u64 dispatched() noexcept { return counters::dispatched.load(kRelaxed); }

// ---- Built, SlotTable ----

void Built::reuse() {
  constants.clear_bounded(kKeepBytes);
  made = false;
  prior = false;
  owed = 0;
  reuse_built_vec(entries);
  reuse_built_vec(owing);
  reuse_built_vec(at);
  reuse_built_vec(words);
  reuse_built_vec(bytes);
  reuse_built_vec(records);
  reuse_built_vec(before);
  reuse_built_vec(before_bytes);
  reuse_built_vec(found);
}

void SlotTable::forget() {
  table = 0;
  described = Described{};
  built->reuse();
}

// ---- Bits, Seen ----

void Bits::set(usize n) {
  const usize k = n / 64;
  if (k >= words.size()) words.resize(k + 1, 0);
  if (words[k] == 0) set_at.push_back(static_cast<u32>(k));
  words[k] |= u64{1} << (n % 64);
}

void Bits::clear() noexcept {
  for (const u32 k : set_at) words[k] = 0;
  set_at.clear();
}

void Seen::clear() {
  live = list = refresh = textures = 0;
  named.clear();
  empty_list_bits();
}

void Seen::empty_list_bits() {
  read.clear();
  write.clear();
  texture.clear();
  owned_read.clear();
  owned_write.clear();
  object_read.clear();
  buffers_emptied += 1;
  textures_emptied += 1;
  objects_emptied += 1;
}

void Seen::begin(const HostList* host, u64 live_now) {
  if (live != live_now) {
    clear();
    live = live_now;
  }
  const u64 id = list::draw_query<list::draw_id>(g_hooks.host_list_id, host);
  if (list != id) {
    list = id;
    empty_list_bits();
    refresh = list::draw_query<list::draw_refresh_key>(g_hooks.host_list_refresh_key, host).second;
    textures = list::draw_query<list::draw_texture_writes>(g_hooks.host_list_texture_writes, host);
  }
}

std::optional<Lasts> Seen::ready(const HostList* host, usize n, ViewKind kind, bool is_texture) {
  if (is_texture) {
    if (kind != ViewKind::Srv) return std::nullopt;
    textures_now(host);
    return texture.test(n) ? std::optional{Lasts::Counts} : std::nullopt;
  }
  if (kind == ViewKind::Uav) {
    if (owned_write.test(n)) return Lasts::List;
    refreshes_now(host);
    return write.test(n) ? std::optional{Lasts::Counts} : std::nullopt;
  }
  if (owned_read.test(n)) return Lasts::List;
  if (object_read.test(n)) return Lasts::Opening;
  refreshes_now(host);
  return read.test(n) ? std::optional{Lasts::Counts} : std::nullopt;
}

void Seen::made_ready(const HostList* host, usize n, Steady steady) {
  switch (steady.kind) {
    case Steady::Kind::Held:
      owned_read.set(n);
      if (steady.writes) owned_write.set(n);
      break;
    case Steady::Kind::Object: object_read.set(n); break;
    case Steady::Kind::Read:
    case Steady::Kind::Any:
      refreshes_now(host);
      read.set(n);
      if (steady.kind == Steady::Kind::Any) {
        // (A view of nothing is a texture view to `quick` too.)
        textures_now(host);
        write.set(n);
        texture.set(n);
      }
      break;
    case Steady::Kind::Texture:
      textures_now(host);
      texture.set(n);
      break;
  }
}

void Seen::refreshes_now(const HostList* host) {
  const u64 epoch = list::draw_query<list::draw_refresh_key>(g_hooks.host_list_refresh_key, host).second;
  if (epoch != refresh) {
    refresh = epoch;
    read.clear();
    write.clear();
    buffers_emptied += 1;
  }
}

void Seen::textures_now(const HostList* host) {
  const u64 writes = list::draw_query<list::draw_texture_writes>(g_hooks.host_list_texture_writes, host);
  if (writes != textures) {
    textures = writes;
    texture.clear();
    textures_emptied += 1;
  }
}

void Seen::objects_now() {
  const u64 now = g_hooks.bufobj_opened != nullptr ? g_hooks.bufobj_opened() : bufobj::opened();
  if (now != opened) {
    opened = now;
    object_read.clear();
    objects_emptied += 1;
  }
}

// ---- Sent ----

void Sent::begin(bool compute) {
  for (Had& h : had[side(compute)]) h.kind = 0;
}

void Sent::forget(bool compute, u32 param) {
  auto& v = had[side(compute)];
  if (param < v.size()) v[param].kind = 0;
}

Had& Sent::at(bool compute, u32 param) {
  auto& v = had[side(compute)];
  if (v.size() <= param) v.resize(usize{param} + 1);
  return v[param];
}

void Sent::set(const HostList* list, bool compute, u32 param, Arg kind, u64 value) {
  const bool table = kind == Arg::Table;
  Had& h = at(compute, param);
  if (h.kind == static_cast<u8>(kind) && h.value == value) {
    add(table ? counted::kRootTablesSame : counted::kRootViewsSame, 1);
    return;
  }
  h.kind = static_cast<u8>(kind);
  h.value = value;
  add(table ? counted::kRootTables : counted::kRootViews, 1);
  if (kind == Arg::Constants) fatal_message(0, "constants use Sent::constants");
  g_hooks.root_argument(list, compute, param, kind, value);
}

Span32 Sent::update_constants(bool compute, u32 param, std::span<const u32> values) {
  Had& h = at(compute, param);
  const std::vector<u32>* previous = h.kind == static_cast<u8>(Arg::Constants) ? &h.words : nullptr;
  const Span32 range = constant_span(previous, values);
  if (range.empty()) return range;
  h.kind = static_cast<u8>(Arg::Constants);
  if (h.words.size() == values.size()) {
    std::copy(values.begin() + static_cast<std::ptrdiff_t>(range.begin),
              values.begin() + static_cast<std::ptrdiff_t>(range.end),
              h.words.begin() + static_cast<std::ptrdiff_t>(range.begin));
  } else {
    h.words.assign(values.begin(), values.end());
  }
  return range;
}

void Sent::constants(const HostList* list, bool compute, u32 param, std::span<const u32> values) {
  const Span32 range = update_constants(compute, param, values);
  if (range.empty()) {
    add(counted::kRootConstantsSame, 1);
    return;
  }
  add(counted::kRootConstants, 1);
  // Words outside the span are already set on this list for this signature
  // and bind point.
  g_hooks.root_constants(list, compute, param, values.subspan(range.begin, range.end - range.begin),
                         static_cast<u32>(range.begin));
}

Span32 constant_span(const std::vector<u32>* prev, std::span<const u32> next) {
  if (prev == nullptr || prev->size() != next.size()) return {0, next.size()};
  const usize n = next.size();
  const u32* const a = prev->data();
  const u32* const b = next.data();
  const auto mismatch = std::mismatch(prev->begin(), prev->end(), next.begin());
  const usize first = static_cast<usize>(mismatch.first - prev->begin());
  if (first == n) return {0, 0};
  usize tail = 0;
  // Rust: old[first + 1..] reversed, zipped with new reversed.
  while (tail < n - (first + 1) && a[n - 1 - tail] == b[n - 1 - tail]) ++tail;
  return {first, n - tail};
}

// ---- Picks ----

std::optional<Picked> Picks::take(u32 slot) {
  const auto it = slots.find(slot);
  if (it == slots.end()) return std::nullopt;
  Picked was = std::move(it->second);
  slots.erase(it);
  if (was.entry) by_entry.erase({*was.entry, slot});
  if (was.copy) {
    const usize key = reinterpret_cast<usize>(was.copy->shadow.get());
    if (const auto s = spans.find(key); s != spans.end()) {
      Span& span = s->second;
      const bool had_bounds = !span.from.empty() && !span.to.empty();
      const u64 min_before = had_bounds ? span.from.begin()->first : 0;
      const u64 max_before = had_bounds ? span.to.rbegin()->first : 0;
      const std::pair<std::map<u64, u32>*, u64> ends[2] = {{&span.from, was.copy->from}, {&span.to, was.copy->to}};
      for (const auto& [m, k] : ends) {
        if (const auto e = m->find(k); e != m->end()) {
          e->second -= 1;
          if (e->second == 0) m->erase(e);
        }
      }
      if (span.from.empty() || span.to.empty()) {
        spans.erase(s);
        spans_dirty = true;
      } else if (!had_bounds || span.from.begin()->first != min_before || span.to.rbegin()->first != max_before) {
        spans_dirty = true;
      }
      views -= 1;
    }
  }
  if (const auto w = by_watch.find(was.watch); w != by_watch.end()) {
    const auto page = pages.find(was.watch.first / kPage);
    auto& group = page->second.watches;
    Watch& old = group[w->second];
    if (old.first != slot) {
      if (old.extra) old.extra->erase(slot);
    } else if (old.extra && !old.extra->empty()) {
      old.first = *old.extra->begin();
      old.extra->erase(old.extra->begin());
    } else {
      if (&old != &group.back()) {
        old = std::move(group.back());
        by_watch.at(old.range) = w->second;
      }
      group.pop_back();
      by_watch.erase(w);
      if (group.empty()) pages.erase(page);
    }
  }
  return was;
}

void Picks::put(u32 slot, Picked picked) {
  if (picked.entry) by_entry.insert({*picked.entry, slot});
  if (picked.copy) {
    const usize key = reinterpret_cast<usize>(picked.copy->shadow.get());
    auto [s, fresh] = spans.try_emplace(key);
    const bool had_bounds = !fresh && !s->second.from.empty() && !s->second.to.empty();
    const u64 min_before = had_bounds ? s->second.from.begin()->first : 0;
    const u64 max_before = had_bounds ? s->second.to.rbegin()->first : 0;
    if (fresh) s->second.shadow = picked.copy->shadow;
    s->second.from[picked.copy->from] += 1;
    s->second.to[picked.copy->to] += 1;
    if (fresh || !had_bounds || s->second.from.begin()->first != min_before ||
        s->second.to.rbegin()->first != max_before) {
      spans_dirty = true;
    }
    views += 1;
  }
  Bucket& bucket = pages[picked.watch.first / kPage];
  auto [where, added] = by_watch.try_emplace(picked.watch, bucket.watches.size());
  if (added) {
    bucket.end = std::max(bucket.end, picked.watch.second);
    bucket.watches.push_back(Watch{picked.watch, slot, {}});
  } else {
    Watch& watch = bucket.watches[where->second];
    if (watch.first != slot) {
      if (!watch.extra) watch.extra = std::make_unique<std::set<u32>>();
      watch.extra->insert(slot);
    }
  }
  slots.insert_or_assign(slot, std::move(picked));
}

// Changes are joined and sorted. Skip expired changes once per page,
// then test only the slice that could overlap any watch in this page.
// The caller sorts and deduplicates the resulting slots before use.
void Picks::changed_slots(std::span<const std::pair<u64, u64>> changes, std::vector<u32>& out) const {
  for (const auto& [page, bucket] : pages) {
    const u64 start = page * kPage;
    while (!changes.empty() && changes.front().second <= start) changes = changes.subspan(1);
    if (changes.empty()) break;
    if (changes.front().first >= bucket.end) continue;
    const auto stop = std::lower_bound(changes.begin(), changes.end(), bucket.end,
                                       [](const auto& r, u64 limit) { return r.first < limit; });
    const auto possible = changes.first(static_cast<usize>(stop - changes.begin()));
    for (const Watch& watch : bucket.watches) {
      if (meets(possible, watch.range)) watch.append(out);
    }
  }
}

namespace {
std::mutex g_heap_picks_lock;
std::unordered_map<usize, Picks>* g_heap_picks = nullptr;
}  // namespace

std::mutex& heap_picks_lock() noexcept { return g_heap_picks_lock; }
std::unordered_map<usize, Picks>& heap_picks() noexcept {
  if (g_heap_picks == nullptr) g_heap_picks = new std::unordered_map<usize, Picks>();
  return *g_heap_picks;
}

void forget_heap(const descriptor::host::HostHeap* host) { forget_heap_at(reinterpret_cast<usize>(host)); }

void forget_heap_at(usize host_ptr) {
  // Taken out under the lock and dropped after: a large view heap's Picks
  // holds tens of thousands of entries and copies.
  std::optional<Picks> gone;
  {
    const std::lock_guard lock(g_heap_picks_lock);
    if (g_heap_picks != nullptr) {
      if (const auto it = g_heap_picks->find(host_ptr); it != g_heap_picks->end()) {
        gone.emplace(std::move(it->second));
        g_heap_picks->erase(it);
      }
    }
  }
}

void joined(std::vector<std::pair<u64, u64>>& ranges) {
  std::sort(ranges.begin(), ranges.end());
  usize write = 0;
  for (usize read = 0; read < ranges.size(); ++read) {
    const auto [start, end] = ranges[read];
    if (write > 0 && start <= ranges[write - 1].second) {
      ranges[write - 1].second = std::max(ranges[write - 1].second, end);
    } else {
      ranges[write] = {start, end};
      write += 1;
    }
  }
  ranges.resize(write);
}

bool meets(std::span<const std::pair<u64, u64>> joined_ranges, std::pair<u64, u64> range) {
  // The first that ends past `start`: they are apart, so in order by their
  // ends too.
  const auto it = std::partition_point(joined_ranges.begin(), joined_ranges.end(),
                                       [&](const std::pair<u64, u64>& r) { return r.second <= range.first; });
  return it != joined_ranges.end() && it->first < range.second;
}

// ---- Fixed-function state, helpers ----

std::optional<u64> rects_scratch_len(u64 rects, u64 factor, u64 stride) noexcept {
  constexpr u64 kMax = ~u64{0};
  if (factor != 0 && rects > kMax / factor) return std::nullopt;
  const u64 a = rects * factor;
  if (stride != 0 && a > kMax / stride) return std::nullopt;
  return a * stride;
}

void set_root(std::vector<Root>& roots, u32 slot, Root root) {
  if (roots.size() <= slot) roots.resize(usize{slot} + 1);
  roots[slot] = std::move(root);
}

namespace {
u32 bits(f32 x) noexcept {
  u32 b = 0;
  std::memcpy(&b, &x, 4);
  return b;
}
}  // namespace

bool f32_array_eq(std::span<const f32> a, std::span<const f32> b) noexcept {
  for (usize i = 0; i < a.size() && i < b.size(); ++i)
    if (bits(a[i]) != bits(b[i])) return false;
  return true;
}

bool viewports_eq(std::span<const Viewport> a, std::span<const Viewport> b) noexcept {
  if (a.size() != b.size()) return false;
  for (usize i = 0; i < a.size(); ++i) {
    const Viewport& x = a[i];
    const Viewport& y = b[i];
    if (bits(x.x) != bits(y.x) || bits(x.y) != bits(y.y) || bits(x.width) != bits(y.width) ||
        bits(x.height) != bits(y.height) || bits(x.min_depth) != bits(y.min_depth) ||
        bits(x.max_depth) != bits(y.max_depth))
      return false;
  }
  return true;
}

bool rects_eq(std::span<const Rect> a, std::span<const Rect> b) noexcept {
  if (a.size() != b.size()) return false;
  for (usize i = 0; i < a.size(); ++i)
    if (a[i].left != b[i].left || a[i].top != b[i].top || a[i].right != b[i].right || a[i].bottom != b[i].bottom)
      return false;
  return true;
}

namespace {
// Rust's `f32 as i32`: saturating, NaN to 0.
i32 to_i32(f32 x) noexcept {
  if (std::isnan(x)) return 0;
  if (x >= 2147483648.0f) return 2147483647;
  if (x <= -2147483648.0f) return -2147483647 - 1;
  return static_cast<i32>(x);
}
}  // namespace

void map_hud_scissors_into(std::vector<Rect>& output, std::span<const Rect> source, const Viewport& viewport) {
  output.clear();
  for (const Rect& r : source) {
    // Each product and quotient rounded as the Rust's are (f32 throughout).
    const f32 left = viewport.x + static_cast<f32>(r.left) * viewport.width / 3840.0f;
    const f32 right = viewport.x + static_cast<f32>(r.right) * viewport.width / 3840.0f;
    const f32 top = viewport.y + static_cast<f32>(r.top) * viewport.height / 2160.0f;
    const f32 bottom = viewport.y + static_cast<f32>(r.bottom) * viewport.height / 2160.0f;
    // Rounding outward must not reopen a zero-width or zero-height clip.
    const i32 x = to_i32(std::floor(left));
    const i32 y = to_i32(std::floor(top));
    output.push_back(Rect{x, y, r.left == r.right ? x : to_i32(std::ceil(right)),
                          r.top == r.bottom ? y : to_i32(std::ceil(bottom))});
  }
}

void viewports(const HostList* list, std::span<const Viewport> now) { g_hooks.viewports(list, now); }
void scissors(const HostList* list, std::span<const Rect> rects) { g_hooks.scissors(list, rects); }
void blend_factor(const HostList* list, const std::array<f32, 4>* factor) { g_hooks.blend_factor(list, factor); }
void stencil_ref(const HostList* list, u32 reference) { g_hooks.stencil_ref(list, reference); }

void depth_bounds(const HostList* list, f32 min, f32 max) {
  if (g_hooks.host_depth_bounds != nullptr && g_hooks.host_depth_bounds()) g_hooks.depth_bounds(list, min, max);
}

void emit_topology(const HostList* list, u32 topology) {
  u32 host = topology;
  switch (topology) {
    case kRectangles: host = 4; break;
    case kTriangleFan:
    case kLineLoop:
    case kQuads:
    case kQuadStrip: {
      static std::once_flag once;
      std::call_once(once,
                     [] { log_text(Level::Warn, kModule, "topology: a console topology is drawn as a triangle list"); });
      host = 4;
      break;
    }
    default: break;
  }
  g_hooks.topology(list, host);
}

// ---- State ----

void State::reset(usize pipeline_now) {
  clear();
  pipeline = pipeline_now;
}

void State::clear() {
  for (const auto& [heap, first, n] : dynamic) descriptor::release_dynamic(heap, first, n);
  hud_radar_group = 0;
  pipeline = 0;
  heaps = {};
  reuse_vec(graphics);
  reuse_vec(compute);
  vertex = {};
  index = {};
  reuse_vec(targets);
  depth = 0;
  targets_key = 0;
  depth_state = 0;
  targets_noted.reset();
  topology = 0;
  topology_set = false;
  reuse_vec(target_handles);
  depth_handle = 0;
  targets_set = false;
  reuse_vec(target_views);
  depth_view.reset();
  reuse_vec(viewports);
  reuse_vec(scissors);
  reuse_vec(hud_scissors);
  blend.reset();
  stencil.reset();
  depth_bounds.reset();
  quad_mask.reset();
  quad_classed.reset();
  quad_bits = 0;
  host_pipeline = 0;
  host_roots = {};
  host_heaps = {};
  heap_tables = {};
  reuse_vec(dynamic);
  reuse_vec(held);
  live.end();
  seen.clear();
  reuse_map(root_uav_slots);
  // (Kept with bounded vectors' room: a list reset forgets them.)
  for (auto& slots : table_slots)
    for (SlotTable& t : slots) t.forget();
  persistent.for_each([&](const u32&, std::unique_ptr<Built>& b) {
    b->reuse();
    if (built_pool.size() < kBuiltPoolMost) built_pool.push_back(std::move(b));
  });
  persistent.clear_bounded(kKeepBytes);
  if (lent) lent->reuse();
  singles.first = 0;
  reuse_vec(singles.second);
  list_views.clear_bounded(kKeepBytes);
  tables_gone = false;
  reuse_vec(upload_blocks);
  part = 0;
  scratch.clear();
  memo.clear();
  input_vertex.reset();
  input_index.reset();
  reuse_vec(input_copies);
}

bool State::cache_topology(u32 topology_now) {
  if (topology_set && topology == topology_now) return false;
  topology = topology_now;
  topology_set = true;
  return true;
}

void State::set_topology(const HostList* list, u32 topology_now) {
  if (cache_topology(topology_now)) emit_topology(list, topology_now);
}

void State::set_pipeline(usize pipeline_now) {
  pipeline = pipeline_now;
  // A pipeline set puts its own sample mask back on the four pixels of the
  // quad.
  quad_mask.reset();
  quad_classed.reset();
}

bool State::cache_viewports(std::span<const Viewport> now) {
  if (!viewports.empty() && viewports_eq(viewports, now)) return false;
  viewports.assign(now.begin(), now.end());
  return true;
}

void State::set_viewports(const HostList* list, std::span<const Viewport> now) {
  if (cache_viewports(now)) draw::viewports(list, now);
}

bool State::cache_scissors(std::span<const Rect> rects) {
  if (!scissors.empty() && rects_eq(scissors, rects)) return false;
  scissors.assign(rects.begin(), rects.end());
  return true;
}

void State::set_scissors(const HostList* list, std::span<const Rect> rects) {
  if (cache_scissors(rects)) draw::scissors(list, rects);
}

bool State::cache_blend_factor(const std::array<f32, 4>* factor) {
  if (blend && factor != nullptr && f32_array_eq(*blend, *factor)) return false;
  if (factor != nullptr) {
    blend = *factor;
  } else {
    blend.reset();
  }
  return true;
}

void State::set_blend_factor(const HostList* list, const std::array<f32, 4>* factor) {
  if (cache_blend_factor(factor)) draw::blend_factor(list, factor);
}

bool State::cache_stencil_ref(u32 reference) {
  if (stencil == reference) return false;
  stencil = reference;
  return true;
}

void State::set_stencil_ref(const HostList* list, u32 reference) {
  if (cache_stencil_ref(reference)) draw::stencil_ref(list, reference);
}

bool State::cache_depth_bounds(f32 min, f32 max) {
  const std::array<f32, 2> now = {min, max};
  if (depth_bounds && f32_array_eq(*depth_bounds, now)) return false;
  depth_bounds = now;
  return true;
}

void State::set_depth_bounds(const HostList* list, f32 min, f32 max) {
  if (cache_depth_bounds(min, max)) draw::depth_bounds(list, min, max);
}

void State::host_compute_lost() noexcept {
  host_pipeline = 0;
  host_roots[1] = 0;
}

}  // namespace larp::gpu::draw
