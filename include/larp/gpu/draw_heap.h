// draw.rs's pass over the view heap's buffer views (gpu-draw-7b):
// State::view_shifts (the GPU address of the bound view heap's table of raw
// view shifts by host slot, its buffer kept by the list at its first use
// there) and State::heap_buffers (the heap's table of element strides, every
// buffer view of the heap given its host slot and its memory brought up to
// date: once per list, the pass itself once per frame). The pass keeps per
// host heap what each slot's view reads (`Picks`, draw.h) and looks again at
// the slots something named since the last pass: the title wrote the slot,
// a release ended its view, or the host copies of its memory changed; at a
// heap's first pass, and after more releases or changes than their logs
// keep, at all of them. Then each host copy the picked views read is
// refreshed over the span they cover; a copy of memory that is not
// write-watched at most once a frame.
//
// The walks are templates over what they ask (`A`) and the state's fields
// (`St`: heaps, heap_tables), so the refdiff runs the same code with
// stand-ins; draw_heap.cpp instantiates them with the layer's modules.
// heap_buffers' statics (draw.rs's fn-local FRAME, GONE, WHOLE, LOGGED) are
// one `HeapPass` the walk is given, so the refdiff starts each case afresh.
//
// The copies are refreshed in the order of their numbers (Shadow::id). The
// Rust walks `picks.spans`, a HashMap, whose order is unspecified; nothing
// else in the pass depends on that order.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <concepts>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "larp/gpu/draw.h"

namespace larp::gpu::draw {

// heap_buffers' key of first use, one per list, as textures have: no title
// resource is there.
inline constexpr usize kHeapPassOnce = ~usize{0} - 0x5e;

// What heap_buffers keeps from call to call (draw.rs's fn-local statics):
// the frame of the last pass (FRAME), whether the host device was found
// removed during a pass (GONE), per copy number the frame of its last whole
// refresh (WHOLE) and the views counted at the last log line (LOGGED).
struct HeapPass {
  std::atomic<u64> frame{~u64{0}};
  std::atomic<bool> gone{false};
  std::mutex whole_lock;
  std::unordered_map<usize, u64> whole;
  std::atomic<u64> logged{0};
};

// What buffer_copy_watched answers for a view: the copy the slot shows and
// the range [from, from + len) it reads there, none while its memory has no
// copy; the title memory whose copies decide it.
struct HeapWatched {
  std::optional<std::tuple<ShadowRef, u64, u64>> copy;
  std::pair<u64, u64> watch{};
};

// A list of texts as Rust's `{:#?}` prints a Vec<String>.
inline std::string pretty_texts(const std::vector<std::string>& texts) {
  if (texts.empty()) return "[]";
  std::string out = "[\n";
  for (const std::string& t : texts) {
    out += "    \"";
    for (const char c : t) {
      if (c == '"' || c == '\\') out += '\\';
      out += c;
    }
    out += "\",\n";
  }
  out += "]";
  return out;
}

// The first bound heap that is not a sampler heap. `a`: heap(h), samplers.
template <class A>
[[nodiscard]] auto view_heap_by(A& a, const std::array<usize, 2>& heaps)
    -> std::optional<decltype(a.heap(usize{}))> {
  for (const usize h : heaps) {
    if (h == 0) continue;
    auto heap = a.heap(h);
    if (!a.samplers(heap)) return heap;
  }
  return std::nullopt;
}

// view_shifts: the GPU address of the bound view heap's table of raw view
// shifts by host slot (larp_shader::emit::SLOT_SHIFTS), held by the list.
// `a`: list_id, fast, heap/samplers/host, shifts_gpu, shifts_buffer,
// first_use, keep.
template <class A, class St>
[[nodiscard]] std::optional<u64> view_shifts_by(A& a, St& st) {
  const u64 id = a.list_id();
  auto& table = st.heap_tables[1];
  if (a.fast() && std::get<0>(table) == id && std::get<1>(table) == st.heaps && std::get<2>(table) != 0)
    return std::get<2>(table);
  const auto heap = view_heap_by(a, st.heaps);
  if (!heap) return std::nullopt;
  const auto* host = a.host(*heap);
  if (host == nullptr) return std::nullopt;
  const std::optional<u64> gpu = a.shifts_gpu(*host);
  if (!gpu) return std::nullopt;
  const std::tuple<u64, std::array<usize, 2>, u64> asked{id, st.heaps, *gpu};
  if (table == asked) return gpu;
  table = asked;
  // The list may outlive the title's heap object, which owns the table.
  if (const std::optional<usize> buffer = a.shifts_buffer(*host); buffer && a.first_use(*buffer)) a.keep(*buffer);
  return gpu;
}

// heap_buffers: the GPU address of the bound view heap's table of element
// strides, with every buffer view of the heap given its host slot and its
// memory brought up to date when the list is submitted (see the top).
// `a`: as view_shifts (strides_gpu, strides_buffer) and frame, host_key,
// seq, ended_count, changes_in, ended_in, buffer_changes, buffer_slots,
// device_removed, handle, mirror, view, view_debug, removed,
// log_removal_context, buffer_copy_watched, entry_at, unwatched, copy_id,
// refresh, debug_log. The cache of picks is draw.h's heap_picks().
template <class A, class St>
[[nodiscard]] std::optional<u64> heap_buffers_by(A& a, St& st, HeapPass& s) {
  const u64 id = a.list_id();
  auto& table = st.heap_tables[0];
  if (a.fast() && std::get<0>(table) == id && std::get<1>(table) == st.heaps && std::get<2>(table) != 0)
    return std::get<2>(table);
  const auto heap = view_heap_by(a, st.heaps);
  if (!heap) return std::nullopt;
  const auto* host = a.host(*heap);
  if (host == nullptr) return std::nullopt;
  const std::optional<u64> gpu = a.strides_gpu(*host);
  if (!gpu) return std::nullopt;
  const std::tuple<u64, std::array<usize, 2>, u64> asked{id, st.heaps, *gpu};
  if (table == asked) return gpu;
  table = asked;
  // The sweep is once per list, but every bound table must live until
  // execution, including a second heap bound after the first sweep.
  if (const std::optional<usize> buffer = a.strides_buffer(*host)) a.keep(*buffer);
  if (!a.first_use(kHeapPassOnce)) return gpu;
  // The pass itself once per frame. shortcut: what the title writes into
  // such buffers between lists of one frame is seen a frame late.
  const u64 frame = a.frame();
  if (s.frame.exchange(frame, std::memory_order_relaxed) == frame) return gpu;
  const auto started = std::chrono::steady_clock::now();

  std::unique_lock kept(heap_picks_lock());
  Picks& picks = heap_picks()[a.host_key(*host)];
  // The counts before anything is resolved: what this pass finds shows every
  // change and release up to them, and a later one names its slots at the
  // next pass.
  const u64 seq = a.seq();
  const u64 ended = a.ended_count();
  std::optional<std::vector<std::pair<u64, u64>>> changes = a.changes_in(picks.seq, seq);
  const std::optional<std::vector<u32>> entries = a.ended_in(picks.ended, ended);
  std::vector<u32> slots = a.buffer_changes(*host);
  std::array<u64, 5> why{};
  bool all = true;
  if (picks.passes >= 1 && changes && entries) {
    const usize written = slots.size();
    for (const u32 entry : *entries) {
      for (auto it = picks.by_entry.lower_bound({entry, 0}); it != picks.by_entry.end() && it->first == entry; ++it)
        slots.push_back(it->second);
    }
    const usize released = slots.size();
    if (!changes->empty()) {
      joined(*changes);
      picks.changed_slots(*changes, slots);
    }
    why[0] = written;
    why[1] = released - written;
    why[2] = slots.size() - released;
    all = false;
  } else {
    const std::vector<u32> every = a.buffer_slots(*host);
    slots.insert(slots.end(), every.begin(), every.end());
    for (const auto& [slot, picked] : picks.slots) slots.push_back(slot);
  }
  std::ranges::sort(slots);
  slots.erase(std::unique(slots.begin(), slots.end()), slots.end());
  if (all) why[3] = slots.size();
  picks.seq = seq;
  picks.ended = ended;
  ++picks.passes;
  for (usize i = 0; i < why.size(); ++i) counters::heap_pass_why[i].fetch_add(why[i], std::memory_order_relaxed);

  // Whether the device was there before the pass: a view that removes it is
  // named below.
  bool alive = !s.gone.load(std::memory_order_relaxed) && !a.device_removed().has_value();
  for (usize n = 0; n < slots.size(); ++n) {
    const u32 index = slots[n];
    // Kept to the end of the look, as the Rust keeps it.
    [[maybe_unused]] const std::optional<Picked> before = picks.take(index);
    const std::optional<u64> handle = a.handle(*heap, index);
    decltype(a.mirror(*host, index, u64{})) view;
    if (handle) view = a.mirror(*host, index, *handle);
    std::optional<Picked> now;
    if (view && handle) {
      // Every 64 views while the device lives (a cheap query).
      if (alive && n % 64 == 63) {
        if (const std::optional<std::string> gone_why = a.device_removed()) {
          alive = false;
          s.gone.store(true, std::memory_order_relaxed);
          std::vector<std::string> last;
          for (usize k = n - 63; k <= n; ++k) {
            const u32 i = slots[k];
            const std::optional<u64> h = a.handle(*heap, i);
            if (!h) continue;
            const auto v = a.view(*h);
            if (!v) continue;
            std::string text = std::format("{}: {}", i, a.view_debug(*v));
            if (text.size() > 200) text.resize(200);
            last.push_back(std::move(text));
          }
          a.removed(*gone_why, index,
                    std::format("host device: removed while buffer views of the heap were made; one of: {}",
                                pretty_texts(last)));
          a.log_removal_context();
        }
      }
      // The copy the slot shows (buffer_copy), not the one the view's range
      // alone would find.
      if (std::optional<HeapWatched> watched = a.buffer_copy_watched(*view)) {
        Picked p;
        if (watched->copy) {
          auto& [shadow, address, len] = *watched->copy;
          p.copy = PickedCopy{std::move(shadow), address, address + len};
        }
        p.watch = watched->watch;
        p.entry = a.entry_at(*handle);
        now = std::move(p);
      }
    }
    if (now) picks.put(index, std::move(*now));
  }

  // Per host copy, the span its picked views cover (Picks' own).
  const u32 views = picks.views;
  bool use_fast = false;
  if constexpr (requires { a.fast_heap_pass(); }) use_fast = a.fast_heap_pass();
  using SpanEntry = std::tuple<ShadowRef, u64, u64>;
  std::shared_ptr<const std::vector<SpanEntry>> cached_snapshot;
  std::shared_ptr<const std::vector<SpanEntry>> old_cached;
  std::vector<SpanEntry> local_spans;
  const auto sort_spans = [&a](std::vector<SpanEntry>& list) {
    std::ranges::sort(list, [&a](const auto& x, const auto& y) {
      return std::tuple{a.copy_id(std::get<0>(x)), std::get<1>(x), std::get<2>(x)} <
             std::tuple{a.copy_id(std::get<0>(y)), std::get<1>(y), std::get<2>(y)};
    });
  };
  if (use_fast) {
    if (picks.spans_dirty || !picks.cached_spans) {
      auto built = std::make_shared<std::vector<SpanEntry>>();
      built->reserve(picks.spans.size());
      for (const auto& [key, span] : picks.spans) {
        if (span.from.empty() || span.to.empty()) continue;
        built->emplace_back(span.shadow, span.from.begin()->first, span.to.rbegin()->first);
      }
      sort_spans(*built);
      old_cached = std::exchange(picks.cached_spans, std::move(built));
      picks.spans_dirty = false;
    }
    cached_snapshot = picks.cached_spans;
  } else {
    old_cached = std::move(picks.cached_spans);
    picks.spans_dirty = true;
    local_spans.reserve(picks.spans.size());
    for (const auto& [key, span] : picks.spans) {
      if (span.from.empty() || span.to.empty()) continue;
      local_spans.emplace_back(span.shadow, span.from.begin()->first, span.to.rbegin()->first);
    }
  }
  kept.unlock();
  old_cached.reset();
  // In the order of the copies' numbers (the Rust's is a HashMap's).
  if (!use_fast) sort_spans(local_spans);
  const std::vector<SpanEntry>& spans = use_fast ? *cached_snapshot : local_spans;
  // Memory that is not write-watched is copied whole by every refresh: at
  // most one whole refresh of such a copy a frame, by the copy's number (a
  // copy made where one let go was has never been refreshed).
  const auto refresh_one = [&](const ShadowRef& shadow, u64 from, u64 to) {
    if (a.unwatched(shadow)) {
      const usize key = static_cast<usize>(a.copy_id(shadow));
      constexpr u64 kEvery = 1;
      if (const auto it = s.whole.find(key); it != s.whole.end() && frame < it->second + kEvery) return;
      s.whole[key] = frame;
    }
    a.refresh(shadow, from, to - from);
  };
  bool batched = false;
  if constexpr (requires(const ShadowRef& sr, std::span<const ShadowRef* const> batch) {
                  { a.only_held(sr) } -> std::convertible_to<bool>;
                  a.hold_only_held(batch);
                }) {
    if (use_fast) {
      batched = true;
      std::vector<const ShadowRef*> held_batch;
      held_batch.reserve(spans.size());
      std::vector<usize> refresh_indices;
      for (usize i = 0; i < spans.size(); ++i) {
        const ShadowRef& shadow = std::get<0>(spans[i]);
        if (a.only_held(shadow))
          held_batch.push_back(&shadow);
        else
          refresh_indices.push_back(i);
      }
      if (!held_batch.empty()) a.hold_only_held(held_batch);
      if (!refresh_indices.empty()) {
        const std::lock_guard whole_lock(s.whole_lock);
        for (const usize i : refresh_indices) {
          const auto& [shadow, from, to] = spans[i];
          refresh_one(shadow, from, to);
        }
      }
    }
  }
  if (!batched) {
    const std::lock_guard whole_lock(s.whole_lock);
    for (const auto& [shadow, from, to] : spans) refresh_one(shadow, from, to);
  }
  counters::heap_pass_views[0].fetch_add(slots.size(), std::memory_order_relaxed);
  counters::heap_pass_views[1].fetch_add(spans.size(), std::memory_order_relaxed);
  counters::heap_buffer_passes.fetch_add(1, std::memory_order_relaxed);
  const auto took = std::chrono::steady_clock::now() - started;
  counters::heap_buffer_micros.fetch_add(
      static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(took).count()),
      std::memory_order_relaxed);
  // The first pass and every growth of the set by half.
  const u64 seen = s.logged.load(std::memory_order_relaxed);
  if (u64{views} > seen + seen / 2) {
    s.logged.store(views, std::memory_order_relaxed);
    u64 bytes = 0;
    for (const auto& [shadow, from, to] : spans) bytes += to - from;
    a.debug_log(slots.size(), views, spans.size(), bytes >> 20,
                static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(took).count()));
  }
  return gpu;
}

// LARP_FAST_HEAP_TABLES=0 turns off the early (list, heaps) cache check of
// heap_buffers and view_shifts (default: on).
[[nodiscard]] bool fast_heap_tables();
// The pass's statics of the running program.
[[nodiscard]] HeapPass& heap_pass() noexcept;
// With the layer's modules, on the state's bound heaps.
[[nodiscard]] std::optional<u64> view_shifts(State& state, const HostList* list);
[[nodiscard]] std::optional<u64> heap_buffers(State& state, const HostList* list);

}  // namespace larp::gpu::draw
