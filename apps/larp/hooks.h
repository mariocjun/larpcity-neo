// Hooks in the title's own code, placed before it runs (port of apps/larp
// hooks.rs, pieces.rs, copyback.rs): the table for the build is
// `game::hooks`, the detours are the loader's, and what a hook learns goes
// to the GPU layer (layer.h).
//
// Each function takes the executable's BLAKE3 in hex and where its image is
// mapped, and is called once, before the title runs, in run.cpp's order
// (the Rust's run.rs). Those that return a text failed in a way that stops
// the run: the text says why.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/base.h"
#include "larp/game/hooks.h"
#include "layer.h"

namespace larp::app::title_hooks {

// ---- hooks.cpp
void constant_uploads(std::string_view blake3_hex, uptr base);
void fence_wait(std::string_view blake3_hex, uptr base);
// The audio mix's early return gives the stream lock back, and the title's
// mode without an audio output is said.
void audio_mix_unlock(std::string_view blake3_hex, uptr base);
// The Rust detours the title's spatial audio initializer here (larp-hle
// spatial_fallback.rs, not ported): says so, places nothing.
void spatial_audio_init(std::string_view blake3_hex, uptr base);
void capacities(std::string_view blake3_hex, uptr base);
// The 16-bit range allocator's slot ensure under the allocator's own lock,
// and its free-node check made to reject the -1 link.
void range_allocator(std::string_view blake3_hex, uptr base);
// The UI memory pool's size for a custom output resolution (run.rs places it
// right after the settings are loaded, where a resolution is asked for and
// it is not one of the native ultrawide ones).
void ui_pool_for_resolution(std::string_view blake3_hex, uptr base, bool series_s, std::pair<u32, u32> size);
// The native ultrawide output profile: the display mode, the temporal scale,
// the UI pool and the settings copy's three values, all checked before the
// first is written. A text when refused (nothing is changed then).
[[nodiscard]] std::optional<std::string> ultrawide_output(std::string_view blake3_hex, uptr base, bool series_s,
                                                          std::pair<u32, u32> output, std::pair<u32, u32> legacy);
// `budget`: the pool budget the launch asked for in the title's place, bytes.
[[nodiscard]] std::optional<std::string> stream_pager(std::string_view blake3_hex, uptr base,
                                                      std::optional<u64> budget);
void streamed_final(std::string_view blake3_hex, uptr base);
// Only in a build that is a profiler's client; nothing otherwise.
void render_phases(std::string_view blake3_hex, uptr base);
void render_phases_create(std::string_view blake3_hex, uptr base);
void reflex(std::string_view blake3_hex, uptr base);
void global_tables(std::string_view blake3_hex, uptr base);
void descriptor_tables(std::string_view blake3_hex, uptr base);
void wcheap_final(std::string_view blake3_hex, uptr base);
void view_pool_free(std::string_view blake3_hex, uptr base);
void stream_band_choice(std::string_view blake3_hex, uptr base);
void settings(std::string_view blake3_hex, uptr base);
// After `settings`: the world LOD scale held at the option's value.
void lod_scale(std::string_view blake3_hex, uptr base);
// The camera selector: the first-person option then switches the view.
void first_person(std::string_view blake3_hex, uptr base);
// The first-person option's value (larp-hle firstperson.rs `set`, `on`).
void first_person_set(bool on) noexcept;
[[nodiscard]] bool first_person_on() noexcept;
void rain_height_range(std::string_view blake3_hex, uptr base);
void video_planes(std::string_view blake3_hex, uptr base);
// For run.cpp's upscaler and ray-tracing builder import hooks (the Rust's
// run.rs `dlss` and `bvh_builder`): each says whether its detours are in.
[[nodiscard]] bool upscaler_mode(uptr base, const game::hooks::UpscalerMode& mode);
// Only the pick: a console's FidelityFX pick (7) falls back to the title's
// own upscaler (6) while no PC upscaler answers. True when it is in.
bool upscaler_mode_pick_only(uptr base, const game::hooks::UpscalerMode& mode);
[[nodiscard]] bool camera_source(std::string_view blake3_hex, uptr base);
[[nodiscard]] bool bvh_memory(std::string_view blake3_hex, uptr base);

namespace detail {
// Whether a change of the title's audio output (`was` to `no_output`) is
// said: only a change, and not while the program is ending (upstream
// 948acdd9: the title's suspend at the end lets its output go).
[[nodiscard]] constexpr bool audio_change_reported(bool was, bool no_output, bool ending) noexcept {
  return was != no_output && !ending;
}
}  // namespace detail

// ---- pieces.cpp, copyback.cpp
namespace pieces {
[[nodiscard]] std::optional<std::string> install(std::string_view blake3_hex, uptr base);
// The write-combined heap's release and unlock are hooked: the lock's event
// is told; with the ring fill hooked too (`creates`), the creation's.
void wcheap_hooked(bool creates) noexcept;
}  // namespace pieces
namespace copyback {
// After the mips' hooks.
[[nodiscard]] std::optional<std::string> install(std::string_view blake3_hex, uptr base);
// Resolve a newly created water target before publishing its CPU address.
[[nodiscard]] layer::Address water_target_buffer(uptr target, layer::Address (*lookup)(uptr, layer::Case));
// For `readback_dest`: whether the item's texture (its resource object) is
// one the card writes, and the block such an item reads; returns its size.
[[nodiscard]] bool card_written(uptr resource);
[[nodiscard]] u64 item_block(uptr item, uptr resource, uptr layout);
}  // namespace copyback

// ---- the layer's settings (larp-hle settings.rs), filled by its port.
// Until `set_settings_calls` is called the settings hooks are not placed
// (the title's settings are its own).
struct SettingsCalls {
  // Not read by the hooks any more (the released build sizes the UI pool
  // from the asked resolution at the start: `ui_pool_for_resolution`).
  std::optional<std::pair<u32, u32>> (*output_size)() = nullptr;
  void (*on_output)(void (*f)(u32 w, u32 h)) = nullptr;
  // settings::live, lod_scale_at(address), lod_scale_once: the hold of the
  // world LOD scale (`lod_scale`). Null: the settings of this build hold none.
  bool (*live)() = nullptr;
  void (*lod_scale_at)(uptr at) = nullptr;
  void (*lod_scale_once)() = nullptr;
  // settings::applying(block), asking(manager), hooked(table, live).
  void (*applying)(u8* settings) = nullptr;
  void (*asking)(uptr manager) = nullptr;
  void (*hooked)(const game::hooks::SettingsManager& table, bool live) = nullptr;
};
void set_settings_calls(const SettingsCalls& calls) noexcept;

// ---- shared with pieces.cpp and copyback.cpp
// A title buffer's fields the write-combined heap's events need
// (`rage_gpu_buffer`: count +8, stride +0xC, bind +0xE, mem_flags +0x10,
// memory +0x18). `resource` is alive for the call.
[[nodiscard]] layer::Resource resource_at(const u8* resource) noexcept;
// A title lock as it is now (`rage_tex_lock`).
[[nodiscard]] layer::Lock lock_at(const u8* lock) noexcept;
// The calling thread's block of the title's static thread-local data.
[[nodiscard]] uptr title_tls_block() noexcept;

// ---- pure parts, for the unit tests
// The 2 MiB-aligned UI memory pool for two 3840x2160 legacy UI surfaces plus
// two `w` x `h` RGBA8 targets of 64 KiB tiles (128x128 texels a tile).
[[nodiscard]] u32 ui_pool_bytes_for(u32 w, u32 h) noexcept;
[[nodiscard]] u32 ui_pool_bytes_for_layout(std::pair<u32, u32> legacy, std::pair<u32, u32> output) noexcept;
// The code for the settings copy's cave (`ultrawide_output`); none when a
// displacement does not fit or the code is longer than the cave.
[[nodiscard]] std::optional<std::vector<u8>> settings_cave_bytes(uptr base, std::pair<u32, u32> output,
                                                                 std::pair<u32, u32> legacy,
                                                                 std::optional<uptr> stage);
// Offset in the image of the settings copy's cave.
inline constexpr u32 kSettingsCave = 0x055f'f285;
// The title's upscaler pick, by its caps byte and whether a PC upscaler answers.
[[nodiscard]] u32 map_upscaler_mode(u32 picked, u8 caps, bool pc_upscaler_answers) noexcept;
// At the entry of the title's camera selector: the view mode at `mode` is
// made first person while the option is on, and the title's own again once
// it is off (larp-hle firstperson.rs `selecting`).
void first_person_selecting(u32* mode) noexcept;
// (destination, size) of each physical chunk of a title resource map.
[[nodiscard]] std::vector<std::pair<uptr, usize>> physical_chunks(const u8* map);
// The title's band of a streamed texture less `drop` levels, at least 0.
[[nodiscard]] u32 stream_band_of(float d2, const float* thresholds, u32 n, float scale, u32 drop) noexcept;
// A 7-byte instruction `head` + rel32 at `at` that addresses `to`; none out of reach.
[[nodiscard]] std::optional<std::array<u8, 7>> lea_to(uptr at, std::array<u8, 3> head, uptr to) noexcept;

}  // namespace larp::app::title_hooks
