// draw.rs's State::draw and State::draw_indexed (gpu-draw-9a): a title draw
// recorded on a host list, with what they ask before it: before_shown_target
// (frame generation's copy before the title's interface composite),
// completes_rects, and the interface's own viewport and scissors where the
// interface is laid out anew (hud_viewport, set_hud_scissors,
// native_frontend_viewport).
//
// A draw: not recorded where the quad mask leaves no pixel; prepared
// (State::prepare); rectangles the bound pipeline does not complete itself
// are expanded into vertex buffers of their own (State::rectangles, a
// DrawHooks entry gpu-draw-9b fills) and drawn as triangles. Recorded, it is
// counted and noted (the program it runs, for the device-removed report);
// with the interface laid out anew its viewport and scissors are set for it
// alone and the title's set back after. A draw of the front end's 4K
// projection uses a 3840x2160 viewport, centered when the draw pass
// handles layout on an ultrawide interface plane. The
// title's open queries count it (State::queried); one not recorded is
// counted as dropped. An indexed draw of rectangles the pipeline does not
// complete is not recorded (said once).
//
// The templates run over what they ask (`A`) and the state (`St`), so the
// refdiff runs the same code with stand-ins; draw_draw.cpp instantiates
// them with the layer's modules. The commands DrawInstanced and
// DrawIndexedInstanced, host.rs's read_into and a host texture's
// description are DrawHooks.
//
// Not ported: what only the Rust's `diagnostics` feature builds (trace,
// note_op, draw_bytes, cells_before/after, record_before, passrec::after,
// note_views, dropped).
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <variant>

#include "larp/gpu/descriptor.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/draw_dispatch.h"
#include "larp/gpu/hud_layout.h"

namespace larp::gpu::draw {

// Programs the interface's layout knows by the first 16 hex digits of their
// hash: the stencil quad that begins the radar's group, the radar texture's
// two stages, the front end's two stages.
inline constexpr std::string_view kRadarQuad = "2372f66e8b65736f";
inline constexpr std::string_view kRadarTexture[2] = {"67e814f3c3be6dac", "46447d58f4954cd1"};
inline constexpr std::string_view kFrontend[2] = {"0602c2384acbb3b2", "a78d088fa55aa495"};

// A host pipeline with a stage of the program of `hash`.
template <class P>
[[nodiscard]] bool has_program(const P& p, std::string_view hash) {
  return std::ranges::any_of(p.stages, [&](const auto& s) { return s.shader->hash == hash; });
}

[[nodiscard]] inline f32 f32_at(std::span<const u8> bytes, usize at) {
  u32 w = 0;
  std::memcpy(&w, bytes.data() + at, 4);
  return std::bit_cast<f32>(w);
}

// State::before_shown_target: with frame generation, before a draw into one
// colour target without depth by a graphics pipeline (not mesh), the target
// is told to hudless (`triangle`: one triangle, one instance).
// `a`: host_pipeline, before_target_draw. `st`: depth, targets, pipeline.
template <class A, class St>
void before_shown_target_by(A& a, const St& st, const HostList* list, bool triangle) {
  if (st.depth != 0) return;
  if (st.targets.size() != 1) return;
  const usize target = st.targets[0];
  const auto* p = a.host_pipeline(st.pipeline);
  if (p == nullptr) return;
  if (p->compute || p->mesh) return;
  a.before_target_draw(list, target, *p, triangle);
}

// State::completes_rects: the bound pipeline has the rectangle geometry stage.
template <class A, class St>
[[nodiscard]] bool completes_rects_by(A& a, const St& st) {
  const auto* p = a.host_pipeline(st.pipeline);
  return p != nullptr && p->rects;
}

// State::set_hud_scissors: the title's scissors (in 3840x2160) onto the
// interface's viewport, set on the list. `a`: scissors.
template <class A, class St>
void set_hud_scissors_by(A& a, St& st, const HostList* list, const Viewport& viewport, bool full_frontend = false) {
  constexpr Rect full[] = {{0, 0, 3840, 2160}};
  const auto source = full_frontend ? std::span<const Rect>(full) : std::span<const Rect>(st.scissors);
  map_hud_scissors_into(st.hud_scissors, source, viewport);
  a.scissors(list, st.hud_scissors);
}

template <class A, class St>
[[nodiscard]] bool legacy_hud_target_by(A& a, const St& st) {
  if (st.targets.size() != 1) return false;
  const auto resource = a.host_copy_made(st.targets[0]);
  if (!resource) return false;
  const std::array<u64, 3> desc = a.texture_desc(*resource);
  return hud_layout::draw_target(desc[0], desc[1], desc[2]);
}

// State::hud_viewport: with the interface laid out anew (hud_layout), a draw
// on the 4K target's full viewport gets the interface's viewport. The radar's
// stencil quad (its constants' x and translation) begins the radar group; its
// texture (994x624) and what follows it until the next group go by the
// minimap's. `a`: hud_layout_active, host_copy_made, texture_desc,
// host_pipeline, view, read_into, hud_layout_viewport. `st`: targets,
// viewports, pipeline, roots_ref, hud_radar_group. The optional flag also
// identifies the target when a front-end draw still has its native viewport.
template <class A, class St>
[[nodiscard]] std::optional<Viewport> hud_viewport_by(A& a, St& st, bool* layout_target = nullptr) {
  if (layout_target) *layout_target = false;
  if (!a.hud_layout_active()) return std::nullopt;
  if (!legacy_hud_target_by(a, st) || st.viewports.size() != 1) return std::nullopt;
  const Viewport viewport = st.viewports[0];
  if (layout_target) *layout_target = true;
  if (!(viewport.x == 0.0f && viewport.y == 0.0f && viewport.width == 3840.0f && viewport.height == 2160.0f)) {
    return std::nullopt;
  }
  const auto* pipeline = a.host_pipeline(st.pipeline);
  if (pipeline == nullptr) return std::nullopt;
  if (has_program(*pipeline, kRadarQuad)) {
    const std::optional<bool> matched = [&]() -> std::optional<bool> {
      const auto& roots = st.roots_ref(false);
      if (roots.empty()) return std::nullopt;
      const auto* table = std::get_if<RootTable>(&roots.front());
      if (table == nullptr) return std::nullopt;
      const std::optional<descriptor::View> view = a.view(table->handle);
      if (!view) return std::nullopt;
      const auto* c = std::get_if<descriptor::Constant>(&*view);
      if (c == nullptr || c->size != 768) return std::nullopt;
      std::array<u8, 16> bytes{};
      if (!a.read_into(c->address, std::span<u8>(bytes))) return std::nullopt;
      const f32 x = f32_at(bytes, 0);
      const f32 translation = f32_at(bytes, 12);
      return std::abs(x - 0.3229167f) < 0.0001f && std::abs(translation + 0.97083336f) < 0.0001f;
    }();
    st.hud_radar_group = matched.value_or(false) ? 1 : 0;
  }
  const bool minimap = [&]() -> std::optional<bool> {
                         if (!has_program(*pipeline, kRadarTexture[0]) || !has_program(*pipeline, kRadarTexture[1])) {
                           return std::nullopt;
                         }
                         const auto& roots = st.roots_ref(false);
                         if (roots.empty()) return std::nullopt;
                         const auto* table = std::get_if<RootTable>(&roots.front());
                         if (table == nullptr) return std::nullopt;
                         const std::optional<descriptor::View> view = a.view(table->handle);
                         if (!view) return std::nullopt;
                         const auto* s = std::get_if<descriptor::Shader>(&*view);
                         if (s == nullptr) return std::nullopt;
                         const auto source = a.host_copy_made(s->resource);
                         if (!source) return std::nullopt;
                         const std::array<u64, 3> d = a.texture_desc(*source);
                         return d[0] == 994 && d[1] == 624 && d[2] == 87;
                       }()
                           .value_or(false);
  const bool radar_group = st.hud_radar_group != 0;
  // What follows the radar texture until the next group goes with it.
  if (minimap) st.hud_radar_group = 2;
  return a.hud_layout_viewport(viewport, minimap || radar_group);
}

// State::native_frontend_viewport: on a native output, a draw of the front
// end's two programs on the output's full viewport without depth whose
// second constant view of 480 bytes holds the legacy 4K projection at 64
// is drawn on a 3840x2160 viewport (said once). `a`: native_output,
// host_pipeline, view, read_into, once_frontend. `st`: depth, viewports,
// pipeline, roots_ref.
template <class A, class St>
[[nodiscard]] std::optional<Viewport> native_frontend_viewport_by(A& a, const St& st) {
  const std::optional<std::pair<u32, u32>> output = a.native_output();
  if (!output) return std::nullopt;
  const auto [width, height] = *output;
  if (st.depth != 0) return std::nullopt;
  if (st.viewports.size() != 1) return std::nullopt;
  const Viewport viewport = st.viewports[0];
  if (!(viewport.x == 0.0f && viewport.y == 0.0f && viewport.width == static_cast<f32>(width) &&
        viewport.height == static_cast<f32>(height))) {
    return std::nullopt;
  }
  const auto* pipeline = a.host_pipeline(st.pipeline);
  if (pipeline == nullptr) return std::nullopt;
  if (!has_program(*pipeline, kFrontend[0]) || !has_program(*pipeline, kFrontend[1])) return std::nullopt;
  const auto& roots = st.roots_ref(false);
  if (roots.empty()) return std::nullopt;
  const auto* table = std::get_if<RootTable>(&roots.front());
  if (table == nullptr) return std::nullopt;
  if (table->handle > ~u64{0} - 64) return std::nullopt;
  const std::optional<descriptor::View> view = a.view(table->handle + 64);
  if (!view) return std::nullopt;
  const auto* c = std::get_if<descriptor::Constant>(&*view);
  if (c == nullptr || c->size != 480) return std::nullopt;
  if (c->address > ~u64{0} - 64) return std::nullopt;
  std::array<u8, 64> matrix{};
  if (!a.read_into(c->address + 64, std::span<u8>(matrix))) return std::nullopt;
  constexpr std::array<f32, 16> kLegacyProjection = {
      2.0f / 3840.0f, 0.0f, 0.0f, 0.0f,  //
      0.0f, -2.0f / 2160.0f, 0.0f, 0.0f,  //
      0.0f, 0.0f, -1.0f, 0.0f,            //
      -1.0f, 1.0f, 0.0f, 1.0f,
  };
  for (usize k = 0; k < kLegacyProjection.size(); ++k) {
    if (!(f32_at(matrix, k * 4) == kLegacyProjection[k])) return std::nullopt;
  }
  a.once_frontend();
  Viewport out = viewport;
  out.width = 3840.0f;
  out.height = 2160.0f;
  return out;
}

// State::draw. `a`: hudless_wanted, host_pipeline, before_target_draw,
// rectangles, note_program, the hud asks, native_output, once_frontend,
// viewports, scissors, draw_instanced, drawn, queried, dropped. `st`:
// masked_out, prepare, topology, input_vertex, the hud fields.
template <class A, class St>
void draw_by(A& a, St& st, const HostList* list, u32 vertices, u32 instances, u32 first, u32 first_instance) {
  if (st.masked_out()) return;
  if (a.hudless_wanted()) before_shown_target_by(a, st, list, vertices == 3 && instances == 1);
  const bool ready = st.prepare(list, false);
  // A pipeline with the rectangle geometry stage draws the title's vertices
  // as they are; any other gets its rectangles expanded.
  const bool rects = st.topology == kRectangles && !completes_rects_by(a, st);
  const bool ran = ready && (!rects || a.rectangles(st, list, vertices, first));
  // (the expansion set vertex buffers of its own on the host list)
  if (rects) st.input_vertex = std::nullopt;
  if (ran) {
    // Rectangles were expanded into their own vertex buffers.
    const u32 count = rects ? vertices / 3 * 6 : vertices;
    const u32 from = rects ? 0 : first;
    note_program_by(a, st, list, "draw");
    bool layout_target = false;
    auto hud = hud_viewport_by(a, st, &layout_target);
    std::optional<Viewport> frontend;
    bool full_frontend = false;
    if (!hud && count == 3 && instances == 1) {
      frontend = native_frontend_viewport_by(a, st);
      if (frontend && st.viewports[0].width * 9.0f > st.viewports[0].height * 16.0f) {
        // With radar layout the presenter blends this target at full width.
        if (layout_target) hud = a.hud_layout_viewport(*frontend, false);
        // An exact full-output clip must cover the replacement viewport too.
        // Keeping its 1440 native rows would crop the 2160-row interface.
        // Partial clips retain the existing authored coordinates.
        if (st.scissors.size() == 1) {
          const Rect& r = st.scissors[0];
          full_frontend = r.left == 0 && r.top == 0 && static_cast<f32>(r.right) == st.viewports[0].width &&
                          static_cast<f32>(r.bottom) == st.viewports[0].height &&
                          (layout_target || legacy_hud_target_by(a, st));
        }
      }
    }
    const auto& applied = hud ? hud : frontend;
    if (hud || full_frontend) set_hud_scissors_by(a, st, list, *applied, full_frontend);
    if (applied) a.viewports(list, std::span<const Viewport>(&*applied, 1));
    a.draw_instanced(list, count, instances, from, first_instance);
    if (hud || full_frontend) a.scissors(list, st.scissors);
    if (applied) a.viewports(list, st.viewports);
    a.drawn();
  }
  a.queried(st, list, ran);
  if (!ran) a.dropped();
}

// State::draw_indexed. Indexed rectangles are drawn by the rectangle
// geometry stage alone (nothing expands them on the CPU). `a`: as draw_by,
// with once_indexed_rects and draw_indexed_instanced.
template <class A, class St>
void draw_indexed_by(A& a, St& st, const HostList* list, u32 indices, u32 instances, u32 first, i32 base,
                     u32 first_instance) {
  if (st.masked_out()) return;
  const bool lost = st.topology == kRectangles && !completes_rects_by(a, st);
  if (lost) a.once_indexed_rects();
  if (a.hudless_wanted()) before_shown_target_by(a, st, list, false);
  const bool ran = !lost && st.prepare(list, true);
  if (ran) {
    note_program_by(a, st, list, "indexed");
    const std::optional<Viewport> hud = hud_viewport_by(a, st);
    if (hud) {
      set_hud_scissors_by(a, st, list, *hud);
      a.viewports(list, std::span<const Viewport>(&*hud, 1));
    }
    a.draw_indexed_instanced(list, indices, instances, first, base, first_instance);
    if (hud) {
      a.scissors(list, st.scissors);
      a.viewports(list, st.viewports);
    }
    a.drawn();
  }
  a.queried(st, list, ran);
  if (!ran) a.dropped();
}

// With the layer's modules (draw_draw.cpp).
void draw(State& state, const HostList* list, u32 vertices, u32 instances, u32 first, u32 first_instance);
void draw_indexed(State& state, const HostList* list, u32 indices, u32 instances, u32 first, i32 base,
                  u32 first_instance);

}  // namespace larp::gpu::draw
