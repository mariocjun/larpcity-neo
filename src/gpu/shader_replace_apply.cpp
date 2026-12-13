// shader_replace.rs's use of the folder (gpu-mods-d-3): apply, untranslated, without_translation, heap_structures,
// counts, the heap variant picked, and install() filling the pipelines' and descriptor::host's hook entries. See
// gpu/shader_replace.h. Every outside call is a ReplaceCalls entry (shader_replace_win.cpp's real ones).
#include <algorithm>
#include <atomic>
#include <format>
#include <mutex>

#include "larp/core/hash.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/shader_replace.h"
#include "larp/shader/emit/sampler.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/spill.h"

namespace larp::gpu::shader_replace {

namespace {

// Programs replaced; files whose program does not translate; programs replaced without a translation. (Files
// refused: refused_count(), the folder's counter.)
std::atomic<u64> g_replaced{0};
std::atomic<u64> g_untranslated{0};
std::atomic<u64> g_without{0};

// The replacements in use whose `.views` file has a `heap` line.
std::mutex g_heap_mutex;
std::vector<u64> g_heap;

// The tiled cascades' shadow compute program (nvidia_shadow_policy's).
constexpr std::string_view kShadowHash = "191ecaed66eea3b1";

void info(std::string_view text) { replace_calls().log(false, text); }
void warn(std::string_view text) { replace_calls().log(true, text); }

std::string driver_text(u32 v) { return std::format("{}.{:02}", v / 100, v % 100); }

bool ieq_ascii(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (usize i = 0; i < a.size(); ++i) {
    const auto low = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; };
    if (low(a[i]) != low(b[i])) return false;
  }
  return true;
}

// Rust's Debug of a ResourceType.
std::string resource_debug(shader::ResourceType kind) {
  switch (kind) {
    case shader::ResourceType::Srv: return "Srv";
    case shader::ResourceType::Sampler: return "Sampler";
    case shader::ResourceType::Cbv: return "Cbv";
    case shader::ResourceType::Uav: return "Uav";
    default: return std::format("Other({})", static_cast<u32>(kind));
  }
}

}  // namespace

bool reads_positions(const File& file) noexcept {
  return std::ranges::any_of(file.bindings, [](const Binding& b) {
    return b.kind == 7 && b.space == kRootCbvSpace && b.lower <= u32{kSlotPool} &&
           u32{kSlotPool} <= b.upper;
  });
}

const File* pick_heap_variant(const File& file) noexcept {
  if (descriptor::view_heap_limit() == (u32{1} << 21) - 1) return file.wide.get();
  return &file;
}

const File* file(std::string_view hash, std::string_view stage) {
  const File* base = entry(hash, stage);
  return base == nullptr ? nullptr : pick_heap_variant(*base);
}

const std::string* apply(std::string_view hash, std::string_view stage, HostShader& host) {
  const File* base = entry(hash, stage);
  if (base == nullptr) return nullptr;
  const File* o3_variant = pick_heap_variant(*base);
  const File* od_variant = base->od ? pick_heap_variant(*base->od) : nullptr;
  // std::env::var(..).ok(): only a value that is text.
  std::optional<std::string> env = replace_calls().env("LARP_NVIDIA_SHADOW_REPLACE");
  if (env && !wpath::is_str(*env)) env.reset();
  const File* f = nullptr;
  if (stage == "compute" && hash == kShadowHash) {
    const auto [ver, blackwell] = replace_calls().nvidia_shadow_info();
    const std::optional<std::string_view> over = env ? std::optional<std::string_view>(*env) : std::nullopt;
    switch (nvidia_shadow_policy(hash, stage, over, ver, blackwell, od_variant != nullptr)) {
      case NvidiaShadowPolicy::SkipByOverride:
        warn(std::format("shader replacement skipped by LARP_NVIDIA_SHADOW_REPLACE override hash={}", hash));
        return nullptr;
      case NvidiaShadowPolicy::SkipMissingOd:
        if (ver) {
          warn(std::format("shader replacement skipped on NVIDIA Blackwell 616-620 driver (nvidia-od sidecar missing; "
                           "set LARP_NVIDIA_SHADOW_REPLACE=1 to force) hash={} driver={}",
                           hash, driver_text(*ver)));
        } else {
          warn(std::format("shader replacement skipped (nvidia-od sidecar missing) hash={}", hash));
        }
        return nullptr;
      case NvidiaShadowPolicy::UseOd: {
        const std::string driver = ver ? driver_text(*ver) : std::string("override");
        info(std::format("shader replacement using -Od variant for 191ecaed66eea3b1 on NVIDIA Blackwell 616-620 driver "
                         "to avoid compiler OOM (#249) while keeping shadow fixes (#1201/#1215) hash={} driver={}",
                         hash, driver));
        if (od_variant == nullptr) return nullptr;
        f = od_variant;
        break;
      }
      case NvidiaShadowPolicy::UseO3:
        if (env && ieq_ascii(detail::trim_text(*env), "od") && od_variant == nullptr) {
          warn(std::format("LARP_NVIDIA_SHADOW_REPLACE=od requested, but nvidia-od variant is missing; falling back to "
                           "default replacement hash={} stage={}",
                           hash, stage));
        }
        if (o3_variant == nullptr) return nullptr;
        f = o3_variant;
        break;
    }
  } else {
    if (o3_variant == nullptr) return nullptr;
    f = o3_variant;
  }
  auto with = with_views(host, f->views);
  if (!with) {
    detail::count_refused();
    warn(std::format("shader replacement refused: {}; the translation is used hash={} stage={} file={}", with.error(),
                     hash, stage, wpath::display(f->path)));
    return nullptr;
  }
  const Binding* undeclared = nullptr;
  for (const Binding& b : f->bindings) {
    bool bad = b.upper < b.lower || b.upper - b.lower >= 256;
    for (u32 r = b.lower; !bad; ++r) {
      bad = !declared(*with, b, r);
      if (r == b.upper) break;
    }
    if (bad) {
      undeclared = &b;
      break;
    }
  }
  if (undeclared != nullptr) {
    detail::count_refused();
    warn(std::format("shader replacement refused: it binds {}, which the host does not declare for this program (it "
                     "declares: {}); the translation is used hash={} stage={} file={}",
                     binding_text(*undeclared), interface(*with), hash, stage, wpath::display(f->path)));
    return nullptr;
  }
  host = std::move(*with);
  host.dxil = f->bytes;
  // The replacement's own code says how it reads its views: no place is shown an unsigned twin for it.
  host.half_views.clear();
  host.half_accesses = 0;
  // The translator's constant access ranges describe the original code.
  // The replacement has no such analysis, just like an interface-only load.
  host.constant_reads.clear();
  // And it takes every entry of its tables as a view's slot alone (sorted, once each: the Rust's BTreeSet).
  host.slot_views.clear();
  for (const UserData& u : host.user_data) {
    if (u.root == shader::RootType::Table) host.slot_views.emplace_back(u.slot, kEveryEntry);
  }
  std::ranges::sort(host.slot_views);
  host.slot_views.erase(std::unique(host.slot_views.begin(), host.slot_views.end()), host.slot_views.end());
  // (nor are the translation's meetings its)
  host.lds_meetings = {0, 0};
  g_replaced.fetch_add(1, std::memory_order_relaxed);
  if (f->heap) {
    const auto parsed = parse_hash(hash);
    LARP_ASSERT(parsed.has_value());  // entry validated the replacement hash
    const std::lock_guard lock(g_heap_mutex);
    if (std::ranges::find(g_heap, *parsed) == g_heap.end()) g_heap.push_back(*parsed);
  }
  Blake3 b3;
  b3.update(f->bytes);
  const std::array<u8, 32> digest = b3.finish256();
  std::string blake3;
  for (usize i = 0; i < 8; ++i) blake3 += std::format("{:02x}", digest[i]);
  info(std::format("shader replaced hash={} stage={} file={} size={} blake3={} vkd3d_hash={:016x} digest={} "
                   "structure_views={} heap_structures={} positions={} interface={}",
                   hash, stage, wpath::display(f->path), f->bytes.size(), blake3, fnv1(f->bytes),
                   f->digest_set ? "set (the file's did not match)" : "kept", views_text(f->views),
                   f->heap ? "true" : "false", reads_positions(*f) ? "read" : "not read", interface(host)));
  return &f->path;
}

void untranslated(std::string_view hash, std::string_view stage) {
  const File* f = file(hash, stage);
  if (f == nullptr) return;
  // Its interface from the layout was refused: said there.
  if (f->interface) return;
  g_untranslated.fetch_add(1, std::memory_order_relaxed);
  warn(std::format("shader replacement not used: the program does not translate, and its binding interface comes "
                   "from the translation hash={} stage={} file={}",
                   hash, stage, wpath::display(f->path)));
}

std::optional<HostShader> without_translation(std::string_view hash, std::string_view stage,
                                              const shader::NativeProgram& native) {
  const File* f = file(hash, stage);
  if (f == nullptr || !f->interface) return std::nullopt;
  const Interface& face = *f->interface;
  const auto refuse = [&](const std::string& why) -> std::optional<HostShader> {
    detail::count_refused();
    warn(std::format("shader replacement refused: {} hash={} stage={} file={}", why, hash, stage,
                     wpath::display(f->path)));
    return std::nullopt;
  };
  if (shader::spill::is_spilled(native)) {
    return refuse("the program does not translate and has a spilled user-data table");
  }
  HostShader host;
  host.stage = native.stage;
  for (const shader::RootParam& p : native.layout) {
    switch (p.root) {
      case shader::RootType::Constants:
      case shader::RootType::Table:
        for (u32 dword = 0; dword < std::max<u32>(p.sgprs, 1); ++dword) {
          const u32 index = u32{p.user_data} + dword;
          if (std::ranges::none_of(host.user_data, [&](const UserData& u) { return u.index == index; })) {
            host.user_data.push_back(UserData{index, p.slot, p.root, dword});
          }
        }
        break;
      case shader::RootType::Descriptor: {
        std::vector<shader::ResourceType> kinds;
        for (const shader::UsedResource& u : native.used) {
          if (u.slot == p.slot && u.root == p.root) kinds.push_back(u.kind);
        }
        std::vector<u8>* list = nullptr;
        if (!kinds.empty() && kinds[0] == shader::ResourceType::Cbv) list = &host.root_cbvs;
        if (!kinds.empty() && kinds[0] == shader::ResourceType::Srv) list = &host.root_srvs;
        if (!kinds.empty() && kinds[0] == shader::ResourceType::Uav) list = &host.root_uavs;
        if (list == nullptr) {
          std::string text = "[";
          for (usize i = 0; i < kinds.size(); ++i) text += (i > 0 ? ", " : "") + resource_debug(kinds[i]);
          text += ']';
          return refuse(std::format("root descriptor parameter {} is read as {}", u32{p.slot}, text));
        }
        if (std::ranges::find(*list, p.slot) == list->end()) list->push_back(p.slot);
        break;
      }
      case shader::RootType::ImmediateSampler:
      case shader::RootType::ResourceHeap:
      case shader::RootType::SamplerHeap:
        break;
      default:
        return refuse(std::format("a layout parameter of kind {}", static_cast<u32>(p.root)));
    }
  }
  const bool views_in_tables = std::ranges::any_of(native.used, [](const shader::UsedResource& u) {
    return u.root == shader::RootType::Table && u.kind != shader::ResourceType::Sampler;
  });
  if (views_in_tables) host.root_srvs.push_back(kSlotTables);
  if (face.strides) host.root_srvs.push_back(shader::emit::shader::kSlotStrides);
  // The bytes each raw buffer view of the heap begins early by, as the translation binds them for a program that
  // reads views from tables or the heap.
  if (views_in_tables || face.strides) host.root_srvs.push_back(shader::emit::shader::kSlotShifts);
  if (face.group_base) {
    const u32 index = *face.group_base;
    if (std::ranges::any_of(host.user_data, [&](const UserData& u) { return u.index == index; })) {
      return refuse(std::format("user-data dword {} is the layout's and the group base's", index));
    }
    const auto group_base = static_cast<shader::RootType>(shader::emit::shader::kUserGroupBase);
    host.user_data.push_back(UserData{index, 0, group_base, 0});
  }
  for (const auto& [words, compare] : face.samplers) {
    shader::emit::StaticSampler s = shader::emit::StaticSampler::from_words(words);
    if (compare) s.filter |= 0x80;
    host.samplers.push_back(words);
    host.static_samplers.push_back(s);
  }
  std::ranges::stable_sort(host.user_data, {}, &UserData::index);
  g_without.fetch_add(1, std::memory_order_relaxed);
  replace_calls().log_debug(std::format(
      "shader replacement: the program does not translate, the replacement's interface is made from the console "
      "layout and its .interface file hash={} stage={} file={} interface={}",
      hash, stage, wpath::display(f->path), interface(host)));
  return host;
}

bool heap_structures(std::string_view hash) {
  const auto parsed = parse_hash(hash);
  if (!parsed) return false;
  const std::lock_guard lock(g_heap_mutex);
  return std::ranges::find(g_heap, *parsed) != g_heap.end();
}

std::array<u64, 3> counts() noexcept {
  return {g_replaced.load(std::memory_order_relaxed), refused_count(), g_untranslated.load(std::memory_order_relaxed)};
}

u64 without_count() noexcept { return g_without.load(std::memory_order_relaxed); }

void install() {
  pipeline::PipelineHooks p = pipeline::pipeline_hooks();
  p.replace_present = [](std::string_view hash, std::string_view stage) { return entry(hash, stage) != nullptr; };
  p.replace_apply = [](std::string_view hash, std::string_view stage, HostShader* host) {
    return apply(hash, stage, *host) != nullptr;
  };
  p.replace_untranslated = &untranslated;
  p.replace_without_translation = &without_translation;
  p.replace_heap_structures = &heap_structures;
  p.replace_identity = &identity;
  pipeline::set_pipeline_hooks(p);
  descriptor::host::HostHooks h = descriptor::host::host_hooks();
  h.shader_replace_missing_wide_variants = &missing_wide_variants;
  descriptor::host::set_host_hooks(h);
}

namespace detail {
void forget_heap_for_tests() {
  const std::lock_guard lock(g_heap_mutex);
  g_heap.clear();
}
}  // namespace detail

}  // namespace larp::gpu::shader_replace
