// The C++ GPU layer's switch-on (gpu/switch_on.h): part a's install order, the translator's table from larp_shader's
// emit, and the runtime's table from the C++ modules.
// Before any header that brings in the Windows SDK's `small`/`interface` macros (as pieces_install_test does).
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/shader_replace.h"
#include "larp/gpu/switch_on.h"
#include "larp/gpu/switch_hooks.h"

#include <windows.h>
#include <d3d12.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "larp/core/hash.h"
#include "larp/core/log.h"
#include "larp/gpu/barriers.h"
#include "larp/gpu/bvh.h"
#include "larp/gpu/byteviews.h"
#include "larp/gpu/capture.h"
#include "larp/gpu/cardmem.h"
#include "larp/gpu/cardzones.h"
#include "larp/gpu/copyback.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/descriptor_host.h"
#include "larp/gpu/descriptor_stage.h"
#include "larp/gpu/device.h"
#include "larp/gpu/dlss_ngx.h"
#include "larp/gpu/dlssfg.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/draw_entries.h"
#include "larp/gpu/fillclose.h"
#include "larp/gpu/formatviews.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/framewaits.h"
#include "larp/gpu/halves.h"
#include "larp/gpu/hdr.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/formats.h"
#include "larp/gpu/host.h"
#include "larp/gpu/host_backs.h"
#include "larp/gpu/host_clock.h"
#include "larp/gpu/host_flights.h"
#include "larp/gpu/host_gone.h"
#include "larp/gpu/host_land.h"
#include "larp/gpu/host_list.h"
#include "larp/gpu/host_lists.h"
#include "larp/gpu/host_memory.h"
#include "larp/gpu/host_plan.h"
#include "larp/gpu/host_planes.h"
#include "larp/gpu/host_present.h"
#include "larp/gpu/host_relayland.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/host_sends.h"
#include "larp/gpu/host_settle.h"
#include "larp/gpu/host_shader.h"
#include "larp/gpu/host_window.h"
#include "larp/gpu/host_wire.h"
#include "larp/gpu/hostmem.h"
#include "larp/gpu/i18n_wiring.h"
#include "larp/gpu/indirect.h"
#include "larp/gpu/list.h"
#include "larp/gpu/memory.h"
#include "larp/gpu/meter_wiring.h"
#include "larp/gpu/mesh_pair.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/mvfg.h"
#include "larp/gpu/neo_blobs.h"
#include "larp/gpu/neo_card.h"
#include "larp/gpu/overlay_perf.h"
#include "larp/gpu/pager.h"
#include "larp/gpu/pieces.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/poolheap.h"
#include "larp/gpu/query_record.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/regions.h"
#include "larp/gpu/rootsize.h"
#include "larp/gpu/rt.h"
#include "larp/gpu/rt_jobs.h"
#include "larp/gpu/rt_map.h"
#include "larp/gpu/rt_memory.h"
#include "larp/gpu/rt_ready.h"
#include "larp/gpu/rt_record.h"
#include "larp/gpu/rt_show.h"
#include "larp/gpu/safecopy.h"
#include "larp/gpu/shader_cache.h"
#include "larp/gpu/sharpen.h"
#include "larp/gpu/slfg.h"
#include "larp/gpu/sparse_install.h"
#include "larp/gpu/streamed.h"
#include "larp/gpu/tablefill.h"
#include "larp/gpu/texevents.h"
#include "larp/gpu/texheap.h"
#include "larp/gpu/texture.h"
#include "larp/gpu/titleviews.h"
#include "larp/gpu/watch.h"
#include "larp/gpu/watch_install.h"
#include "larp/gpu/wcdemand.h"
#include "larp/gpu/wcheap.h"
#include "larp/gpu/stall.h"
#include "larp/gpu/made.h"
#include "larp/hle/gpu_hooks.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/mesh_link.h"
#include "larp/shader/emit/rect.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/emit/sites.h"

namespace larp::gpu {
namespace {

// formats::target_format's question (resource.rs's target_format): the host refuses `format` as a target when it
// does not both render to it and write it as typed unordered access (NVIDIA: B5G5R5A1, B4G4R4A4, R9G9B9E5), and a
// stand-in is made instead. Unset, every format was taken as is and the first such render target view removed the
// device (DXGI_ERROR_INVALID_CALL).
bool host_refuses_format(u32 format) {
  const host::Host* const h = host::host();
  if (h == nullptr || h->device == nullptr) return false;
  D3D12_FEATURE_DATA_FORMAT_SUPPORT support{};
  support.Format = static_cast<DXGI_FORMAT>(format);
  const HRESULT hr = h->device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &support, sizeof support);
  const u32 both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
  return FAILED(hr) || (static_cast<u32>(support.Support1) & both) != both;
}

namespace em = shader::emit;
using shader_cache::Translation;

std::atomic<bool> g_switched_on{false};
std::once_flag g_once;

// emit's HostShader as the shader cache keeps it (the same fields; UserData is the cache's own type).
HostShader as_kept(const em::HostShader& s) {
  HostShader out;
  out.stage = s.stage;
  out.dxil = s.dxil;
  out.user_data.reserve(s.user_data.size());
  for (const em::UserData& u : s.user_data) out.user_data.push_back({u.index, u.slot, u.root, u.dword});
  out.samplers = s.samplers;
  out.static_samplers = s.static_samplers;
  out.root_cbvs = s.root_cbvs;
  out.table_cbvs = s.table_cbvs;
  out.root_srvs = s.root_srvs;
  out.root_uavs = s.root_uavs;
  out.root_indexed_views = s.root_indexed_views;
  out.half_views = s.half_views;
  out.half_accesses = s.half_accesses;
  out.lds_meetings = s.lds_meetings;
  out.constant_reads.reserve(s.constant_reads.size());
  for (const auto& [a, b, c, d] : s.constant_reads) out.constant_reads.push_back({u32{a}, b, c, d});
  out.slot_views = s.slot_views;
  return out;
}

// shader_cache.rs: `emit::translate(c).map_err(|e| e.to_string())`, and so for the others.
Translation translated(std::expected<em::HostShader, shader::ShaderError> r) {
  if (!r) return std::unexpected(r.error().message());
  return as_kept(*r);
}

bool translator_build(std::array<u8, 32>* out) {
  *out = switch_on_detail::build_digest();
  return true;
}

// VariantEnvironmentDigest for LARP_NEO_TRACE_CACHE=1: hashes all runtime
// options, wave32, nvidia, switches, shader_opt, and view limits WITHOUT
// hashing shader::sources() text.
bool translator_variant_environment(std::array<u8, 32>* out) {
  static const std::array<u8, 32> switches_id = [] {
    descriptor::host::probe_view_limit();
    Blake3 h;
    for (const std::string_view name : shader::kSwitches) {
      h.update(name.data(), name.size());
      h.update("=", 1);
      // NOLINTNEXTLINE(concurrency-mt-unsafe)
      if (const char* value = std::getenv(std::string(name).c_str())) h.update(value, std::strlen(value));
      h.pod(u8{0});
    }
    return h.finish256();
  }();
  Blake3 hash;
  hash.update(switches_id);
  hash.pod(em::loop_limit());
  hash.pod(static_cast<u8>(em::loop_report()));
  hash.pod(em::table_cbv_limit());
  hash.pod(em::corner_index_mask());
  hash.pod(em::shader::view_heap_limit());
  hash.pod(em::shader::view_title_limit());
  hash.pod(static_cast<u8>(em::host_uses_wave32()));
  hash.pod(static_cast<u8>(em::host_nvidia()));
  const auto opts = em::translation_options();
  const u32 opt_bits = (u32{opts.fast_minmax} << 0) | (u32{opts.mesh_counts} << 1) | (u32{opts.native_f16} << 2) |
                       (u32{opts.supports_f16} << 3) | (u32{opts.convert_half} << 4) | (u32{opts.sdk_layout} << 5) |
                       (u32{opts.table_bounds} << 6) | (u32{opts.wide_smem} << 7) | (u32{opts.compact_half} << 8) |
                       (u32{opts.fixed_cbv} << 9) | (u32{opts.direct_words} << 10);
  hash.pod(opt_bits);
  hash.pod(em::shader_opt());
  *out = hash.finish256();
  return true;
}

// The mips request a token stands for: the Rust's Box<Destination> given to the runtime and back once.
hle::MipDestination mips_destination(uptr at, usize len) {
  mips::Destination d = mips::destination(at, len);
  switch (d.kind) {
    case mips::Destination::Kind::Title:
      return {hle::MipDestination::Kind::Title, 0};
    case mips::Destination::Kind::Buffer:
      return {hle::MipDestination::Kind::Buffer, reinterpret_cast<u64>(new mips::Destination(std::move(d)))};
    case mips::Destination::Kind::Refused:
      break;
  }
  return {hle::MipDestination::Kind::Refused, 0};
}
mips::Destination destination_of(hle::MipDestination into) {
  mips::Destination d;
  if (into.kind == hle::MipDestination::Kind::Title) return d;
  if (into.kind == hle::MipDestination::Kind::Buffer && into.token != 0) {
    const std::unique_ptr<mips::Destination> held(reinterpret_cast<mips::Destination*>(into.token));
    return std::move(*held);
  }
  d.kind = mips::Destination::Kind::Refused;
  return d;
}

}  // namespace

std::optional<mesh_pair::Fitted> mesh_pair::fit(Bytes mesh, Bytes pixel, bool quad,
                                                  const HostShader& ms, const HostShader& ps) {
  if (ms.stage != shader::HwStage::Ms || ps.stage != shader::HwStage::Ps || mesh.empty() || pixel.empty())
    return std::nullopt;
  // Omit only whole fields whose matching pixel declaration has no reads.
  // Never pack columns or change group size for this compatibility path.
  auto pair = em::link_mesh(mesh, pixel, false, quad);
  if (!pair || !pair->removed) return std::nullopt;
  const auto bytes = em::declared_mesh_bytes(pair->mesh.dxil);
  if (!bytes || *bytes > em::container::kMeshOutputLimit) return std::nullopt;
  Fitted out{std::exchange(pair->mesh.dxil, std::vector<u8>{}), std::exchange(pair->pixel.dxil, std::vector<u8>{}),
             pair->removed};
  // Compare every binding exactly as the host sees it, including dynamic
  // table views, static samplers, user data and the variant's quad word.
  const auto same = [](const HostShader& original, const em::HostShader& candidate) {
    HostShader live = original;
    live.dxil.clear();
    return live == as_kept(candidate);
  };
  if (!same(ms, pair->mesh) || !same(ps, pair->pixel)) return std::nullopt;
  return out;
}

bool cpp_gpu_selected() noexcept {
  const char* v = std::getenv("LARP_GPU");  // NOLINT(concurrency-mt-unsafe): read before any thread of the layer
  return v != nullptr && std::string_view(v) == "cpp";
}

std::array<u8, 32> switch_on_detail::build_digest() {
  // Probing the view heap may create the first device. Resolve the adapter
  // before selecting a digest slot, including on the very first request.
  static std::once_flag probed;
  std::call_once(probed, descriptor::host::probe_view_limit);
  const auto vendor = em::host_vendor();
  const auto options = em::translation_options();
  struct Target {
    em::HostVendor vendor;
    u32 wave, heap, title;
    bool wave32, supports_f16;
    bool operator==(const Target&) const = default;
  };
  const Target target{vendor, em::host_max_wave(), em::shader::view_heap_limit(), em::shader::view_title_limit(),
                      em::host_uses_wave32(), options.supports_f16};
  const auto build = [&] {
    if (em::table_cbv_limit() != 0) {
      LARP_LOG(Info, "gpu", "LARP_ROOT_CBV: table constant views as root CBVs", log_arg("limit", em::table_cbv_limit()));
    }
    const u32 limit = em::loop_limit();
    if (limit != em::kDefaultLoopLimit) {
      LARP_LOG(Info, "gpu", "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner", log_arg("limit", limit));
    }
    // Source text is independent of the adapter. Reuse the prefix if the
    // device supplies its capabilities after the first cache query.
    static const Blake3 sources = [] {
      Blake3 prefix;
      for (const shader::Source& source : shader::sources()) {
        prefix.pod(u64{source.text.size()});
        prefix.update(source.text.data(), source.text.size());
      }
      return prefix;
    }();
    Blake3 hash = sources;
    hash.pod(limit);
    hash.pod(target.heap);
    hash.pod(target.title);
    hash.pod(static_cast<u8>(target.wave32));
    hash.pod(static_cast<u8>(vendor));
    em::hash_wave_profile(hash, vendor, target.wave);
    for (const std::string_view name : shader::kSwitches) {
      hash.update(name.data(), name.size());
      hash.update("=", 1);
      // NOLINTNEXTLINE(concurrency-mt-unsafe)
      if (const char* value = std::getenv(std::string(name).c_str())) hash.update(value, std::strlen(value));
      hash.pod(u8{0});
    }
    if (options.sdk_layout) LARP_LOG(Info, "gpu", "shader containers use SDK layout");
    if (const auto& q = em::no_live_quads(); q.all || !q.named.empty())
      LARP_LOG(Info, "gpu", "LARP_NO_LIVE_QUADS: early pixel discard", log_arg("all", q.all),
               log_arg("named", q.named.size()));
    if (options.compact_half) LARP_LOG(Info, "gpu", "LARP_COMPACT_HALF enabled");
    if (options.fast_minmax) LARP_LOG(Info, "gpu", "LARP_FAST_MINMAX enabled");
    if (options.mesh_counts) LARP_LOG(Info, "gpu", "LARP_MESH_COUNTS enabled");
    if (em::host_amd())
      LARP_LOG(Info, "gpu", "LARP_HEAP_FIRST_LANE: uniform pixel shader heap indices",
               log_arg("on", options.heap_first_lane));
    if (options.native_f16) {
      LARP_LOG(Info, "gpu", "LARP_NATIVE_F16 requested", log_arg("supported", options.supports_f16));
      hash.pod(static_cast<u8>(options.supports_f16));
    }
    em::hash_intel_forms(hash, em::intel_forms_for(vendor));
    hash.pod(em::shader_opt());
    return hash.finish256();
  };
  // The normal single-device case shares one immutable digest. A later
  // probe can change wave width or heap limits without changing PCI vendor.
  // Keep at most one alternate target per thread, with no shared mutation.
  struct Digest {
    Target target;
    std::array<u8, 32> id;
  };
  static const Digest first{target, build()};
  if (first.target == target) return first.id;
  static thread_local std::optional<Digest> alternate;
  if (!alternate || !(alternate->target == target)) alternate = Digest{target, build()};
  return alternate->id;
}

void fill_translator_hooks() {
  shader_cache::TranslatorHooks t = shader_cache::translator_hooks();
  t.translate = [](std::span<const u8> c) { return translated(em::translate(c)); };
  t.translate_quad_masked = [](std::span<const u8> c) { return translated(em::translate_quad_masked(c)); };
  t.build = &translator_build;
  t.variant_environment = &translator_variant_environment;
  t.host_uses_wave32 = [] { return em::host_uses_wave32(); };
  t.differs_by_diagnostics = [](std::span<const u8> c) { return em::differs_by_diagnostics(c); };
  t.rules_for = [](std::span<const u8> c) { return em::rules_for(c); };
  t.live_quads_fell_back = []() -> std::optional<std::string> {
    if (const std::optional<shader::ShaderError> e = em::live_quads_fell_back()) return e->message();
    return std::nullopt;
  };
  t.quad_mask_ps = [](std::span<const u8> first) { return translated(em::quad_mask_ps(first)); };
  t.rect_list_gs = [](std::span<const u8> vs,
                      const std::span<const u8>* ps) -> std::expected<std::vector<u8>, std::string> {
    auto r = em::rect_list_gs(vs, ps != nullptr ? std::optional<std::span<const u8>>(*ps) : std::nullopt);
    if (!r) return std::unexpected(r.error().message());
    return std::move(*r);
  };
  t.sites_listed = [](u64 hash) { return em::sites::listed(hash); };
  shader_cache::set_translator_hooks(t);

  descriptor::DescriptorHooks d = descriptor::descriptor_hooks();
  d.emit_set_view_heap_limit = [](u32 null_slot) { em::shader::set_view_heap_limit(null_slot); };
  d.emit_view_heap_limit = [] { return em::shader::view_heap_limit(); };
  d.emit_set_view_title_limit = [](u32 null_slot) { em::shader::set_view_title_limit(null_slot); };
  d.emit_view_title_limit = [] { return em::shader::view_title_limit(); };
  descriptor::set_descriptor_hooks(d);

  pipeline::PipelineHooks p = pipeline::pipeline_hooks();
  p.descriptor_probe_view_limit = [] { descriptor::host::probe_view_limit(); };
  pipeline::set_pipeline_hooks(p);
}

void fill_runtime_hooks(hle::GpuHooks& h) {
  watch::fill_gpu_hooks(h);
  capture::fill_gpu_hooks(h);
  h.alt_enter = [](void* hwnd, u32 message, uptr wparam, iptr lparam) {
    return host::alt_enter(hwnd, message, wparam, lparam);
  };
  h.title_sleep = [](uptr at, u32 ms, void (*sleep)(u32 ms)) { framewaits::title_sleep(at, ms, sleep); };
  h.save_pipeline_cache = [] { pipeline::save_pipeline_cache(); };
  h.overlay_perf_toggle = [] { overlay::perf::toggle(); };
  h.holding_input = [] { return pipeline::holding_input(); };
  h.frame_current = [] { return frame::current(); };
  h.mips_destination = &mips_destination;
  h.mips_landed = [](hle::MipDestination into, bool ok) { mips::landed(destination_of(into), ok); };
  // A request dropped unrun: the hold is given up.
  h.mips_dropped = [](hle::MipDestination into) { (void)destination_of(into); };
  h.on_frame_thread = [](void (*start)()) { host::on_frame_thread(start); };
  h.on_report = [](void (*report)()) { host::on_report(report); };
  h.regions_reserved = [](uptr base, usize len, u32 kind, u64 flags, u32 protect, bool title_placed) {
    regions::reserved(base, len, kind, flags, protect, title_placed);
  };
  h.wcdemand_on_demand = [](u32 kind, u64 flags, u32 protect) { return wcdemand::on_demand(kind, flags, protect); };
  h.wcdemand_reserved = [](uptr base, usize len, u32 protect) { wcdemand::reserved(base, len, protect); };
  h.hdr_display_info = [](f32 out[3]) {
    const std::optional<std::array<f32, 3>> info = hdr::display_info();
    if (!info) return false;
    if (out != nullptr) std::memcpy(out, info->data(), sizeof(f32) * 3);
    return true;
  };
}

void switch_on() {
  std::call_once(g_once, [] {
    formats::set_refuses(&host_refuses_format);
    // 1. Objects, lists, queues.
    device::install();
    queue::install();
    list::install();
    pipeline::install();
    barriers::install();
    descriptor::install();
    descriptor::host::install();
    descriptor::stage::install();
    framewaits::install();
    // 2. Memory.
    hostmem::install();
    cardmem::install();
    texheap::install();
    poolheap::install();
    streamed::install();
    pager::install_hooks();  // (pager::install(title, ...) stays the title hook's)
    heapfeed::install();
    texevents::install();
    mips::install();
    texture::install();
    formatviews::install();
    copyback::install();
    // 3. Title memory, shadow, pieces. watch, pieces and sparse replace their own whole tables: watch before
    // titleviews, pieces before sparse.
    watch::install();
    titleviews::install();
    safecopy::install();
    shadow::install();
    wcheap::install();
    pieces::install();
    sparse::install();
    tablefill::install();
    cardzones::install();
    fillclose::install();
    indirect::install();
    shader_replace::install();
    // rt.rs's and bvh.rs's own calls (whole tables, the cross-module entries null), then rt's install, which
    // fills those entries (map, memory, show, jobs, record).
    rt::set_rt_calls(rt::real_rt_calls());
    bvh::set_bvh_calls(bvh::real_bvh_calls());
    rt::set_pool_calls(rt::real_pool_calls());
    rt::set_ready_calls(rt::real_ready_calls());
    rt::set_map_calls(rt::real_map_calls());
    rt::set_job_calls(rt::real_job_calls());
    rt::set_record_calls(rt::real_record_calls());
    rt::set_show_calls(rt::real_show_calls());  // (was missing: ShowCalls stayed null, so no structure was shown)
    rt::install();
    // 4. Draw: draw::install() calls neither of the other two.
    draw::install_defaults();
    draw::install_entries();
    draw::install();
    // 5. Host (host.rs).
    host::fill_host_hooks();
    host::fill_buffer_hooks();
    host::fill_clock_hooks();
    host::fill_memory_hooks();
    host::fill_list_hooks();
    host::fill_lists_hooks();
    host::fill_backs_hooks();
    host::fill_flight_hooks();
    host::fill_plan_hooks();
    host::fill_settle_hooks();
    host::fill_sends_hooks();
    host::fill_relay_hooks();
    host::fill_land_hooks();
    host::fill_gone_hooks();
    host::fill_planes_hooks();
    host::fill_present_hooks();
    host::fill_window_hooks();
    host::fill_submission_hooks();  // host.rs's submission path (17a-18b) in its callers' tables
    fill_switch_hooks();  // part j items 24-26: host.rs's entries the modules leave (switch_hooks_win.cpp)
    fill_switch_shadow_hooks();  // part j items 27-28: shadow.rs's and regions.rs's (switch_shadow_hooks_win.cpp)
    fill_switch_module_hooks();  // part j item 29: the other ported modules' (switch_module_hooks_win.cpp)
    query::fill_query_hooks();        // query.rs's recording half
    memory::fill_memory_hooks();      // memory.rs
    wcdemand::fill_wcdemand_hooks();  // wcdemand.rs's figures (its other entries are fill_runtime_hooks's)
    neo::card::install();
    neo::blobs::install();
    fill_switch_create_hooks();  // part j items 22-23: what the adapter tells (switch_create_hooks_win.cpp)
    stall::fill_stall_hooks();        // stall.rs (G2)
    made::fill_made_hooks();          // made.rs (G4)
    // 6. Upscalers, frame generation.
    dlss::install();
    sharpen::install();
    mvfg::install();
    dlssfg::install();
    slfg::install();
    // The gaps that landed after h21d (G7, G10, G11): after every install() above, so no whole-table
    // replacement can take these entries away again.
    halves::fill_halves_hooks();      // halves.rs: DrawHooks::halves_looked, PipelineHooks::halves_translated
    rootsize::fill_rootsize_hooks();  // rootsize.rs: ListHooks::rootsize_bound
    byteviews::fill_byteviews_hooks();  // byteviews.rs: descriptor::host::HostHooks::byteviews_srv
    host::fill_meter_calls();         // G10: the frame meter's gauges, sides, profiler and memory groups
    host::fill_lookup_say();          // G16 (in G10): shadow_lookup's say to the log
    fill_i18n_hooks();                // G11: the GPU modules' larp-core i18n entries (English)
    // 7. The translator's table and the runtime's (built once, from what capture and the window wrote to it).
    capture::install();
    fill_translator_hooks();
    hle::GpuHooks h = hle::gpu_hooks();
    fill_runtime_hooks(h);
    hle::set_gpu_hooks(h);
    g_switched_on.store(true, std::memory_order_release);
    LARP_LOG(Info, "gpu", "the C++ GPU layer's tables are filled (LARP_GPU=cpp)");
  });
}

bool switch_on_if_selected() {
  if (!cpp_gpu_selected()) return false;
  switch_on();
  return true;
}

bool switched_on() noexcept { return g_switched_on.load(std::memory_order_acquire); }

}  // namespace larp::gpu
