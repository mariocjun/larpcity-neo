// shader_replace.rs's use of the folder (gpu/shader_replace.h, gpu-mods-d-3): apply, untranslated, heap_structures
// and counts on a stand-in folder (set_files_for_tests; the calls table, the view heap limit and the folder are put
// back), and install()'s wiring (the hook tables are saved and put back). The refdiff mode gpu-shader-replace-apply
// runs these against the Rust's lines.
#include "larp/gpu/shader_replace.h"

#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/descriptor.h"
#include "larp/shader/emit/emit.h"

using namespace larp;
namespace sr = larp::gpu::shader_replace;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_lines;

void log_of(bool warn, std::string_view text) { g_lines.push_back((warn ? "W:" : "I:") + std::string(text)); }
std::optional<std::string> no_env(std::string_view) { return std::nullopt; }
std::pair<std::optional<u32>, bool> no_host() { return {std::nullopt, false}; }

sr::Files one_file(bool heap, bool with_interface) {
  sr::File f;
  f.path = "C:\\sr\\0123456789abcdef.compute.dxil";
  f.bytes = {1, 2, 3, 4};
  f.heap = heap;
  if (with_interface) f.interface = sr::Interface{};
  sr::Files files;
  files.emplace(std::pair{u64{0x0123456789abcdef}, sr::kStages[2].name}, std::move(f));
  return files;
}

}  // namespace

TEST(gpu_shader_replace_apply) {
  const sr::ReplaceCalls saved = sr::replace_calls();
  const u32 limit = gpu::descriptor::view_heap_limit();
  sr::ReplaceCalls c = saved;
  c.log = &log_of;
  c.env = &no_env;
  c.nvidia_shadow_info = &no_host;
  sr::set_replace_calls(c);
  gpu::descriptor::set_view_heap_limit(0);
  sr::detail::forget_heap_for_tests();
  sr::detail::set_files_for_tests(one_file(true, false));
  const auto before = sr::counts();

  gpu::HostShader host;
  host.half_accesses = 7;
  host.constant_reads.push_back({1, 2, 24, 3});
  host.lds_meetings = {1, 2};
  const std::string* path = sr::apply("0123456789abcdef", "compute", host);
  CK(path != nullptr && *path == "C:\\sr\\0123456789abcdef.compute.dxil");
  CK(host.dxil == std::vector<u8>{1, 2, 3, 4} && host.half_accesses == 0 && host.lds_meetings[1] == 0);
  CK(host.constant_reads.empty());
  CK(sr::heap_structures("0123456789abcdef") && !sr::heap_structures("fedcba9876543210"));
  CK(sr::apply("fedcba9876543210", "compute", host) == nullptr);
  CK(!g_lines.empty() && g_lines.back().starts_with("I:shader replaced hash=0123456789abcdef stage=compute"));
  sr::untranslated("0123456789abcdef", "compute");
  CK(!sr::without_translation("0123456789abcdef", "compute", shader::NativeProgram{}).has_value());
  const auto after = sr::counts();
  CK(after[0] == before[0] + 1 && after[1] == before[1] && after[2] == before[2] + 1);

  // The 2M-slot heap takes the wide variant only: there is none.
  gpu::descriptor::set_view_heap_limit((u32{1} << 21) - 1);
  host.constant_reads.push_back({2, 1, 32, 0});
  const auto unmodified = host;
  CK(sr::apply("0123456789abcdef", "compute", host) == nullptr);
  CK(host == unmodified);
  CK(sr::file("0123456789abcdef", "compute") == nullptr);

  sr::detail::forget_heap_for_tests();
  sr::detail::forget_folder_for_tests();
  gpu::descriptor::set_view_heap_limit(limit);
  sr::set_replace_calls(saved);
  g_lines.clear();
}

TEST(gpu_shader_replace_intel_compute_build_tracks_the_adapter_and_heap_after_open) {
  namespace em = shader::emit;
  using Vendor = em::HostVendor;
  struct Restore {
    sr::ReplaceCalls calls = sr::replace_calls();
    u32 limit = gpu::descriptor::view_heap_limit();
    Vendor vendor = em::host_vendor();
    ~Restore() {
      sr::detail::forget_heap_for_tests();
      sr::detail::forget_folder_for_tests();
      gpu::descriptor::set_view_heap_limit(limit);
      em::set_host_vendor(vendor);
      sr::set_replace_calls(calls);
      g_lines.clear();
    }
  } restore;
  struct Folder {
    bool native = true;
    bool supplied = true;
    bool wide = true;
    bool mismatch = false;
    bool corrupt = false;
    u32 wide_marker = 4;
  };
  static Folder folder;
  folder = {};
  sr::ReplaceCalls c;
  c.committed_guard = [] { return em::committed_guard_for(em::host_vendor(), !folder.native, ""); };
  c.env = [](std::string_view name) -> std::optional<std::string> {
    return name == "LARP_SHADER_REPLACE" ? std::optional<std::string>("C:\\sr") : std::nullopt;
  };
  c.log = &log_of;
  c.log_debug = [](std::string_view) {};
  c.nvidia_shadow_info = &no_host;
  c.is_dir = [](std::string_view p) { return p == "C:\\sr" || (p == "C:\\sr\\intel" && folder.supplied); };
  c.read_dir = [](std::string_view p) -> std::expected<std::vector<std::string>, std::string> {
    if (p == "C:\\sr") {
      return std::vector<std::string>{"0123456789abcdef.compute.dxil", "0123456789abcdef.compute.views",
                                      "0123456789abcdef.compute.interface"};
    }
    if (p == "C:\\sr\\heap-2097152") return std::vector<std::string>{"0123456789abcdef.compute.dxil"};
    return std::unexpected(std::string("missing"));
  };
  c.is_file = [](std::string_view p) {
    if (p.starts_with("C:\\sr\\nvidia-od\\")) return false;
    if (p.starts_with("C:\\sr\\intel\\")) return folder.supplied && (folder.wide || !p.contains("heap-"));
    return p.starts_with("C:\\sr\\");
  };
  c.read_text = [](std::string_view p) -> std::expected<std::string, std::string> {
    return std::string(p.ends_with(".views") ? "0 2 8\nheap\n" : "strides\n");
  };
  c.read = [](std::string_view p) -> std::expected<std::vector<u8>, sr::ReplaceCalls::ReadError> {
    const bool intel = p.starts_with("C:\\sr\\intel\\");
    const bool wide = p.contains("heap-");
    if (intel && folder.corrupt) return std::vector<u8>{0};
    // Parser fixture only. The last bitcode word identifies the build. PSV0 declares one structure at t248.
    const u32 marker = intel ? (wide ? folder.wide_marker : 3u) : (wide ? 2u : 1u);
    const u32 slot = intel && folder.mismatch ? 249u : 248u;
    const u32 words[] = {
        0x43425844, 0, 0, 0, 0, 1, 124, 2, 40, 80,
        0x4c495844, 32, 0x50066, 8, 0x4c495844, 0x106, 16, 8, 0xdec04342, marker,
        0x30565350, 36, 0, 1, 24, 4, 1, slot, slot, sr::kKindStructure, 0};
    std::vector<u8> bytes;
    for (u32 word : words)
      for (u32 i = 0; i < 4; ++i) bytes.push_back(static_cast<u8>(word >> (8 * i)));
    return bytes;
  };
  sr::set_replace_calls(c);
  const auto load = [] {
    sr::detail::forget_folder_for_tests();
    em::set_host_vendor(Vendor::Other);  // Startup reads replacements before device creation.
    const auto opened = sr::open();
    return opened.has_value() && sr::files().size() == 1;
  };
  const auto selected = [](Vendor vendor, bool wide, u8 marker) {
    em::set_host_vendor(vendor);
    gpu::descriptor::set_view_heap_limit(wide ? (1u << 21) - 1 : 999'999u);
    const auto* file = sr::file("0123456789abcdef", "compute");
    REQUIRE(file && file->bytes.size() == 124);
    CK(file->bytes[76] == marker && file->heap && file->interface && file->interface->strides);
    CK(file->views == std::vector<sr::View>{{0, 2, 8, false}});
    gpu::HostShader host;
    CK(sr::apply("0123456789abcdef", "compute", host) == &file->path && host.dxil == file->bytes);
  };

  const bool opened = load();
  REQUIRE(opened);
  const auto portable = sr::identity();
  for (Vendor v : {Vendor::Other, Vendor::Nvidia, Vendor::Amd}) {
    selected(v, false, 1);
    selected(v, true, 2);
    CK(sr::identity() == portable);
  }
  selected(Vendor::Intel, false, 3);
  selected(Vendor::Intel, true, 4);
  const auto guarded = sr::identity();
  CK(guarded != portable && sr::missing_wide_variants() == 0);
  folder.native = false;
  selected(Vendor::Intel, true, 2);
  CK(sr::identity() == portable);

  folder.native = true;
  folder.wide_marker = 5;
  const bool changed = load();
  REQUIRE(changed);
  selected(Vendor::Intel, true, 5);
  CK(sr::identity() != guarded);
  folder.wide = false;
  const bool narrow = load();
  REQUIRE(narrow);
  selected(Vendor::Intel, false, 3);
  CK(sr::missing_wide_variants() == 1);
  gpu::descriptor::set_view_heap_limit((1u << 21) - 1);
  CK(!sr::file("0123456789abcdef", "compute"));
  selected(Vendor::Amd, true, 2);
  CK(sr::missing_wide_variants() == 0);

  for (const auto& fallback : {Folder{.supplied = false}, Folder{.mismatch = true}, Folder{.corrupt = true}}) {
    folder = fallback;
    const auto refused = sr::refused_count();
    const bool loaded = load();
    REQUIRE(loaded);
    selected(Vendor::Intel, true, 2);
    CK(sr::identity() == portable && sr::refused_count() == refused + (folder.supplied ? 1 : 0));
  }
}

TEST(gpu_shader_replace_install) {
  const gpu::pipeline::PipelineHooks pipeline_saved = gpu::pipeline::pipeline_hooks();
  const gpu::descriptor::host::HostHooks host_saved = gpu::descriptor::host::host_hooks();
  sr::install();
  const gpu::pipeline::PipelineHooks& p = gpu::pipeline::pipeline_hooks();
  CK(p.replace_apply != nullptr && p.replace_untranslated == &sr::untranslated);
  CK(p.replace_without_translation == &sr::without_translation && p.replace_heap_structures == &sr::heap_structures);
  CK(p.replace_identity == &sr::identity);
  CK(gpu::descriptor::host::host_hooks().shader_replace_missing_wide_variants == &sr::missing_wide_variants);
  // The entries that are not shader_replace's are as they were.
  CK(p.host_device == pipeline_saved.host_device && p.halves_translated == pipeline_saved.halves_translated);
  gpu::pipeline::set_pipeline_hooks(pipeline_saved);
  gpu::descriptor::host::set_host_hooks(host_saved);
}
