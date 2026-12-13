// `larp run` (port of apps/larp run.rs): prepare, map and bind a title
// executable; with --execute, run it.
//
// The per-build hooks of the title are placed here in the Rust's order, each
// part in its own file of apps/larp: hooks.h (hooks.rs, pieces.rs,
// copyback.rs), imports.h (the ray-tracing builder's and the upscaler's
// import hooks), mips.h, subrender.h and heap_events.h. The layer's settings
// (larp-hle settings.rs) are loaded before them.
#include "run.h"

#include <array>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "edition.h"
#if defined(LARP_FLAVOR_AMD)
#include "flavor_amd.h"  // the AMD flavor's start options
#endif
#include "larp_build_name.h"  // generated: LARP_BUILD_NAME (CMakeLists.txt)

#include "crashinfo.h"
#include "gpu.h"
#include "graphics_mode.h"
#include "heap_events.h"
#include "hooks.h"
#include "imports.h"
#include "mips.h"
#include "nvprofile.h"
#include "prompts.h"
#include "start.h"
#include "subrender.h"
#include "syscheck.h"
#include "larp/core/arena.h"
#include "larp/core/config.h"
#include "larp/core/log.h"
#include "larp/formats/deflate.h"
#include "larp/game/builds.h"
#include "larp/gpu/console.h"
#include "larp/gpu/dxgi.h"
#include "larp/gpu/record_priority.h"
#include "larp/hle/host.h"
#include "larp/hle/modules/d3d12x.h"
#include "larp/hle/modules/dstorage.h"
#include "larp/hle/modules/files.h"
#include "larp/hle/modules/gameinput.h"
#include "larp/hle/modules/kernel.h"
#include "larp/hle/modules/lifecycle.h"
#include "larp/hle/modules/placement.h"
#include "larp/hle/modules/xmem.h"
#include "larp/hle/mapmouse.h"
#include "larp/hle/mousehook.h"
#include "larp/hle/vehicle.h"
#include "larp/hle/registry.h"
#include "larp/hle/resolver.h"
#include "larp/hle/runtime.h"
#include "larp/hle/settings.h"
#include "larp/loader/console_insn.h"
#include "larp/loader/crash.h"
#include "larp/loader/hooks.h"
#include "larp/loader/image.h"
#include "larp/loader/prepare.h"
#include "larp/loader/stacks.h"

namespace larp::app {

namespace {

using loader::BindReport;
using loader::LoadedImage;
using loader::TitleDll;
using thunks::UnimplementedPolicy;

// A line on stdout, written at once (the Rust's stdout is line-buffered
// whatever it is connected to; the log is read while the title runs).
template <class... A>
void say(std::format_string<A...> fmt, A&&... a) {
  const std::string line = std::format(fmt, std::forward<A>(a)...);
  std::fwrite(line.data(), 1, line.size(), stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

std::string utf8(const Path& p) {
  const std::u8string s = p.u8string();
  return std::string(s.begin(), s.end());
}

std::string hex_of(std::span<const u8, 32> hash) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (const u8 b : hash) {
    out.push_back(kDigits[b >> 4]);
    out.push_back(kDigits[b & 15]);
  }
  return out;
}

// As anyhow's `Error: ...` line of a failed `main`.
std::string why(const Error& e) {
  if (e.hr != 0) return std::format("{} ({:#x})", errc_text(e.code), static_cast<u32>(e.hr));
  return std::string(errc_text(e.code));
}

// DLLs the host or our runtime provide are never taken from the title.
bool title_dll(const hle::HostPolicy& host, std::string_view dll) {
  if (host.allows(dll)) return false;
  for (const hle::HleModule& m : hle::registry())
    if (m.serves(dll)) return false;
  return true;
}

void show(std::string_view name, const BindReport& report) {
  say("bound          {}: {} hle, {} host, {} title, {} missing", name, report.hle, report.host, report.title,
      report.missing.size());
  for (const loader::MissingImport& m : report.missing) say("  missing      {}!{}", m.dll, m.symbol);
}

// The Windows loader lock's shape: one thread at a time, re-entered by the
// thread that holds it.
class LoaderLock {
 public:
  template <class F>
  auto hold(F&& f) {
    const std::thread::id me = std::this_thread::get_id();
    {
      std::unique_lock lock(mu_);
      free_.wait(lock, [&] { return depth_ == 0 || owner_ == me; });
      owner_ = me;
      ++depth_;
    }
    struct Release {
      LoaderLock& l;
      ~Release() {
        std::lock_guard lock(l.mu_);
        if (--l.depth_ == 0) l.free_.notify_one();
      }
    } release{*this};
    return f();
  }

 private:
  std::mutex mu_;
  std::condition_variable free_;
  std::thread::id owner_;
  usize depth_ = 0;
};

// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
// e.g. the title's upscaler behind its loader DLL.
struct LateDlls {
  hle::HostPolicy host;
  Path title_dir;
  Path cache_dir;
  UnimplementedPolicy policy;
  // Every title DLL mapped so far, to bind new ones against.
  std::mutex mapped_mu;
  std::vector<TitleDll> mapped;
  LoaderLock lock;

  // Every `LoadLibrary` of the title comes here first. Returns a title image
  // called `file`, mapping it and the title DLLs it needs first, binding
  // them and running their `DllMain` on the calling thread, as the Windows
  // loader would; no base if `file` is no title image.
  hle::runtime::TitleDllResult load(std::string_view file) {
    using hle::runtime::forget_image;
    using hle::runtime::image_named;
    using hle::runtime::set_image_path;
    // Waits while another thread initialises a DLL; a `DllMain` that loads
    // another DLL re-enters.
    return lock.hold([&]() -> hle::runtime::TitleDllResult {
      if (const std::optional<uptr> base = image_named(file)) return base;
      std::vector<TitleDll> fresh;
      {
        std::lock_guard guard(mapped_mu);
        const loader::Wanted wanted = [&](std::string_view dll) { return title_dll(host, dll) && !image_named(dll); };
        Result<std::vector<TitleDll>> loaded = loader::load_title_dll(file, title_dir, cache_dir, wanted);
        if (!loaded) return std::unexpected(why(loaded.error()));
        fresh = std::move(*loaded);
        const hle::HleResolver hle_resolver{hle::HostPolicy(host)};
        const loader::WithTitleDlls old(hle_resolver, mapped);
        const loader::WithTitleDlls resolver(old, fresh);
        for (const auto& [name, dll] : fresh) {
          say("title dll      {} at {:#x} (loaded by the title)", name, dll.base());
          const Result<BindReport> report = dll.bind_imports(resolver, policy);
          if (!report) return std::unexpected(why(report.error()));
          show(name, *report);
          set_image_path(dll.base(), title_dir / name);
        }
        // Visible before their `DllMain`s run, which may load more.
        mapped.insert(mapped.end(), fresh.begin(), fresh.end());
      }
      std::optional<usize> failed;
      std::string error;
      for (usize i = 0; i < fresh.size() && !failed; ++i) {
        // Bound above, dependencies attached first.
        if (const Result<void> attached = fresh[i].second.attach(); !attached) {
          failed = i;
          error = std::format("attaching {}: {}", fresh[i].first, why(attached.error()));
        }
      }
      if (!failed) {
        if (fresh.empty()) return std::optional<uptr>{};
        return std::optional<uptr>{fresh.back().second.base()};
      }
      // As `LoadLibrary` does when a `DllMain` fails: detach what this load
      // attached (the failed one too) and unmap all of it.
      {
        std::lock_guard guard(mapped_mu);
        std::erase_if(mapped, [&](const TitleDll& d) {
          for (const TitleDll& f : fresh)
            if (f.second.base() == d.second.base()) return true;
          return false;
        });
      }
      for (usize i = *failed + 1; i-- > 0;) fresh[i].second.detach();
      for (TitleDll& d : fresh) {
        forget_image(d.second.base());
        d.second.unload();
      }
      return std::unexpected(error);
    });
  }
};

// `LARP_TITLE_WATCHDOG=0`: the title's watchdog is told to quit (start.h).
std::unique_ptr<start::QuietTitleWatchdog> quiet_title_watchdog(uptr base, std::span<const u8, 32> hash) {
  const char* const value = std::getenv("LARP_TITLE_WATCHDOG");
  if (!start::title_watchdog_off(value ? std::optional<std::string_view>(value) : std::nullopt)) return nullptr;
  const std::optional<uptr> flag = hooks::watchdog_quit_flag(base, hash);
  if (!flag) {
    std::fputs("LARP_TITLE_WATCHDOG=0: the title's watchdog is not where it is in 1.0.2.1; left alone\n", stderr);
    return nullptr;
  }
  std::fputs("LARP_TITLE_WATCHDOG=0: the title's 30 s watchdog is told to quit\n", stderr);
  return std::make_unique<start::QuietTitleWatchdog>(*flag);
}

// Issue #28: MSVC 19.50 and later at /O2 built a deflate.cpp that could not
// decode fixed-Huffman blocks (CMakeLists.txt turns its SSA optimizer off for
// that file). Every compressed read of the title's goes through it, so a
// build made otherwise is checked here, before anything is read: the empty
// fixed block and a fixed block of "aaaaa". A text: what failed.
std::optional<std::string> deflate_self_test() {
  static constexpr std::array<u8, 2> kEmpty{0x03, 0x00};
  static constexpr std::array<u8, 5> kFive{0x4B, 0x4C, 0x04, 0x02, 0x00};
  const std::optional<std::vector<u8>> empty = deflate::inflate_exact(kEmpty, 0);
  if (!empty || !empty->empty()) return "the empty fixed-Huffman block {0x03, 0x00} is not decoded";
  const std::optional<std::vector<u8>> five = deflate::inflate_exact(kFive, 5);
  if (!five || *five != std::vector<u8>(5, u8{'a'})) return "the fixed-Huffman block of \"aaaaa\" is not decoded";
  return std::nullopt;
}

}  // namespace

int run(const RunArgs& args, const nvprofile::StartHeap& heap) {
  const Path exe = Path(std::u8string(args.exe.begin(), args.exe.end()));
  const auto failed = [](std::string_view what) {
    log_flush();
    std::fprintf(stderr, "Error: %.*s\n", static_cast<int>(what.size()), what.data());
    return 1;
  };

  // What nobody handles is reported from here on, into the launchers' `logs`
  // folder where there is one (crashinfo.h); the rest of the crash reports
  // starts where the release's does, below.
  crash::report_unhandled_at_start();
  start::report_console_notices();
  crash::set_crash_dir(crashinfo::crash_dir(Path()));
  // This build's DEFLATE decoder works (issue #28), before anything compressed is read.
  if (const std::optional<std::string> broken = deflate_self_test()) {
    log_text(Level::Error, "larp::run",
             std::format("deflate self-test failed: {}. This larp.exe was built by a compiler that miscompiles "
                         "src/formats/deflate.cpp (issue #28); it cannot read the game's compressed files",
                         *broken));
    return failed(std::format("this larp.exe's DEFLATE decoder fails its start-up check ({}): it was built by a "
                              "compiler that miscompiles src/formats/deflate.cpp (issue #28). Build it again with "
                              "the workaround of CMakeLists.txt, or use a released Neo build",
                              *broken));
  }
  // The GPU layer this build has, before anything asks it (app/gpu.h).
  say("gpu            {}", install_gpu());
  set_window_title(edition::window_title());
  // What else of the runtime comes with the layer (the Opus decoder, its options).
  imports::install_runtime();

  // A title that relaunched itself: the old process must be gone first.
  hle::lifecycle::wait_for_previous();
  const Result<Config> cfg = Config::load();
  if (!cfg) return failed(std::format("reading the configuration: {}", why(cfg.error())));
  // The original stays mapped for the whole run: the image's parsed
  // description points into it (the Rust copies what it needs and lets its
  // copy of the file go). A file mapping, so it costs no memory of ours.
  static MappedFile original;
  {
    Result<MappedFile> opened = MappedFile::open_read(exe);
    if (!opened) return failed(std::format("reading {}: {}", utf8(exe), why(opened.error())));
    original = std::move(*opened);
  }
  static Arena arena;
  Result<loader::PreparedImage> prepared = loader::prepare(original.bytes(), arena);
  if (!prepared) return failed(std::format("preparing {}: {}", utf8(exe), why(prepared.error())));
  const std::array<u8, 32> original_hash = prepared->original_hash;
  const std::string hash = hex_of(original_hash);
  if (const game::KnownBuild* build = game::identify(hash)) {
    say("build          {} ({})", build->label, hash);
  } else {
    say("build          unknown ({})", hash);
  }

  const Path title_dir = exe.has_parent_path() ? exe.parent_path() : Path(".");
  // A missing manifest leaves id 0 and no storage quota.
  std::string manifest;
  if (std::ifstream in(title_dir / "MicrosoftGame.config", std::ios::binary); in)
    manifest.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  hle::runtime::Title title = hle::runtime::Title::from_manifest(manifest);
  // The layer's own keys of the settings file, before the title starts.
  const Path settings_path = cfg->data_dir / std::format("{:08X}", title.id) / "settings.ini";
  {
    const std::optional<std::string> keep = hle::settings::layer_value(settings_path, "keep_graphics_pipelines");
    const wchar_t* const keep_env = _wgetenv(L"LARP_KEEP_GRAPHICS_PIPELINES");
    hle::d3d12x::configure_graphics_pipeline_residency(start::keep_graphics_pipelines(
        keep_env ? std::optional<std::wstring_view>(keep_env) : std::nullopt,
        keep ? std::optional<std::string_view>(*keep) : std::nullopt));
  }
#if defined(LARP_FLAVOR_AMD)
  // The AMD flavor's own start options of the settings file (flavor_amd.h): the layer's AMD switches and
  // LARP_CORES, before the layer or the placement reads its variables.
  say("flavor         amd: the GPU and shader code of the AMD line, the AMD placement and options");
  amd::start_options(settings_path);
#elif defined(LARP_CPP_AMD)
  say("flavor         amd: C++ GPU and shader layer, AMD thread placement");
#endif
  const Result<Path> images = cfg->cache_subdir("images");
  const Result<Path> shaders = cfg->cache_subdir("shaders");
  const Result<Path> pipelines = start::pipelines_dir(*cfg, settings_path);
  const Result<Path> dstorage_dir = cfg->cache_subdir("dstorage");
  if (!images || !shaders || !pipelines || !dstorage_dir)
    return failed(std::format("making the cache folders under {}: {}", utf8(cfg->cache_dir),
                              why(!images      ? images.error()
                                  : !shaders   ? shaders.error()
                                  : !pipelines ? pipelines.error()
                                               : dstorage_dir.error())));
  hle::d3d12x::use_shader_cache(*shaders, *pipelines);
  // Our replacement shaders, before the title starts.
  if (std::string error; !hle::d3d12x::shader_replace_open(&error)) return failed(error);
  // DirectStorage's decoded results, beside the translations.
  hle::dstorage::use_cache(*dstorage_dir);
  Result<LoadedImage> loaded = loader::load(*prepared, *images);
  if (!loaded) return failed(std::format("loading the prepared image: {}", why(loaded.error())));
  const auto image = std::make_shared<const LoadedImage>(*loaded);
  // The title's watchdog is fed while a draw or dispatch waits for its pipeline.
  if (const std::optional<uptr> heartbeat = hooks::watchdog_heartbeat(image->base(), original_hash))
    hle::d3d12x::feed_watchdog_at(*heartbeat);
  // The program is mapped from the copy `load` wrote: the patched copy is
  // not read again.
  std::vector<u8>().swap(prepared->bytes);
  hle::runtime::set_main_image(image->base());
  hle::runtime::set_image_path(image->base(), exe);
  hle::kernel::set_title_args(exe, args.title_args);
  say("mapped at      {:#x} (preferred {:#x})", image->base(), image->info().image_base);
  const hle::HleResolver resolver{args.strict ? hle::HostPolicy::none() : hle::HostPolicy()};
  const loader::Wanted wanted = [&](std::string_view dll) { return title_dll(resolver.host, dll); };
  const Result<Path> storage = cfg->data_subdir(std::format("{:08X}/storage", title.id));
  if (!storage) return failed(std::format("making the title's storage folder: {}", why(storage.error())));
  say("title          {:08X}, storage {} ({} MB)", title.id, utf8(*storage), title.storage_bytes >> 20);
  // The console's fixed drives: the package as `G:`, temporary files `T:`.
  hle::files::mount_at('G', title_dir);
  const Result<Path> temp = cfg->data_subdir(std::format("{:08X}/temp", title.id));
  if (!temp) return failed(std::format("making the title's temporary folder: {}", why(temp.error())));
  hle::files::mount_at('T', *temp);
  title.storage = *storage;
  hle::runtime::set_title(std::move(title));
  // The command line's console, else the one chosen in the settings menu
  // (kept beside the settings file), else Series X.
  const std::optional<bool> chosen = hle::settings::chosen_console(hle::runtime::title().settings_file());
  hle::settings::console_from_command_line(args.console.has_value());
  const ConsoleArg console = args.console.value_or(chosen == true ? ConsoleArg::SeriesS : ConsoleArg::SeriesX);
  gpu::console::set(console == ConsoleArg::SeriesX ? gpu::console::Console::SeriesX : gpu::console::Console::SeriesS);
  say("console        {}", gpu::console::name(gpu::console::current()));
  hle::d3d12x::cardmem_ask(args.card_budget.has_value(), args.card_budget.value_or(0) << 20);
  Result<std::vector<TitleDll>> dlls_loaded = loader::load_title_dlls(image->info(), title_dir, *images, wanted);
  if (!dlls_loaded) return failed(std::format("loading the title's DLLs: {}", why(dlls_loaded.error())));
  const std::vector<TitleDll> dlls = std::move(*dlls_loaded);
  for (const auto& [name, dll] : dlls) {
    say("title dll      {} at {:#x}", name, dll.base());
    hle::runtime::set_image_path(dll.base(), title_dir / name);
  }

  const UnimplementedPolicy policy =
      args.unimplemented == Unimplemented::Trap ? UnimplementedPolicy::Trap : UnimplementedPolicy::ReturnZero;
  // The Rust puts the title's Bink exports behind its movie skipper here
  // (larp-hle modules/bink.rs, LARP_SKIP_BINK / LARP_SKIP_INTRO), and for
  // DLLs loaded later in `LateDlls::load`; that module is not ported, the
  // imports are bound as before.
  const loader::WithTitleDlls with_dlls(resolver, dlls);
  BindReport total;
  const auto bind = [&](std::string_view name, const LoadedImage& what) -> bool {
    Result<BindReport> report = what.bind_imports(with_dlls, policy);
    if (!report) return false;
    show(name, *report);
    total.hle += report->hle;
    total.host += report->host;
    total.title += report->title;
    total.missing.insert(total.missing.end(), report->missing.begin(), report->missing.end());
    return true;
  };
  for (const auto& [name, dll] : dlls)
    if (!bind(name, dll)) return failed(std::format("binding the imports of {}", name));
  const std::string exe_name = utf8(exe.filename());
  if (!bind(exe_name, *image)) return failed(std::format("binding the imports of {}", exe_name));
  LARP_LOG(Info, "larp::run", "imports: bound", log_arg("hle", total.hle), log_arg("host", total.host),
           log_arg("title", total.title), log_arg("missing", total.missing.size()));
  if (!args.execute) {
    say("not executing (pass --execute to start the title)");
    log_flush();
    return 0;
  }
#ifndef LARP_RUST_SRC_RELEASE
  // The build's name, in the line and under the target the released Rust
  // build logs it with (larp-gpu host.rs, at its device's start): what reads
  // a play.log for its build finds it the same way. Only over the pinned
  // layer and the C++ one, which have no such line; the released layer
  // writes its own with the same name (cmake/RustGpu.cmake gives it LARP_BUILD).
  log_text(Level::Info, "larp_gpu::host",
           std::format("LarpCity (github.com/larpcity/larp): larp build {0} build=\"{0}\"", LARP_BUILD_NAME));
#endif
  // Keyboard key caps in place of the title's button pictures (LARP_PROMPTS).
  if (const std::optional<std::string> line = prompts::place(*image, hash)) say("{}", *line);
  hle::gameinput::install_dualsense_triggers();
  // A virtual-only cushion below 4 GiB before the host D3D12 device (a
  // driver's DLL) is created, so the title's 32-bit descriptor heap
  // reservation always fits.
  hle::xmem::reserve_low4g_cushion();
  // The pads are let go (stiff DualSense triggers, rumble) when `run`
  // returns or unwinds after the start.
  struct PadReleaseGuard {
    PadReleaseGuard() = default;
    PadReleaseGuard(const PadReleaseGuard&) = delete;
    PadReleaseGuard& operator=(const PadReleaseGuard&) = delete;
    ~PadReleaseGuard() { hle::gameinput::shutdown(); }
  };
  const PadReleaseGuard pad_release;
  const gpu::list::RecordPriorityRun record_priority;
  // Which processors title threads run on, before anything starts one.
  hle::placement::start();
  // The settings file before the hooks that read it.
  hle::settings::load(hle::runtime::title().settings_file());
  // What the graphics mode set of it (graphics_mode.h), and what is recommended for this PC (syscheck.h):
  // said and written beside options.ini, never applied.
  gfxmode::report();
  // Loading NvAPI alone does not establish which adapter will run the title.
  if (syscheck::run(exe, console == ConsoleArg::SeriesS) == syscheck::Vendor::Nvidia)
    nvprofile::advise_at_start(heap);
  title_hooks::set_settings_calls({.output_size = &hle::settings::output_size,
                                   .live = &hle::settings::live,
                                   .lod_scale_at = &hle::settings::lod_scale_at,
                                   .lod_scale_once = &hle::settings::lod_scale_once,
                                   .applying = &hle::settings::applying,
                                   .asking = &hle::settings::asking,
                                   .hooked = &hle::settings::hooked});
  if (const std::optional<std::pair<u32, u32>> size = hle::settings::output_size()) {
    // The two hooks of hooks.rs for a size asked for: the native ultrawide
    // output (3440x1440, 5120x1440) and the UI pool's size for any other.
    // Not here: the virtual HUD of hud_virtual.rs (the legacy UI plane stays
    // 3840x2160).
    const bool series_s = console == ConsoleArg::SeriesS;
    if (*size == std::pair<u32, u32>{3440, 1440} || *size == std::pair<u32, u32>{5120, 1440}) {
      if (const auto e = title_hooks::ultrawide_output(hash, image->base(), series_s, *size, {3840, 2160}))
        return failed(*e);
      // The Rust's `larp_core::NATIVE_OUTPUT`, in both layers: the C++ one's
      // own (gpu/dxgi.h) and the installed one's (the Rust bridge's export).
      gpu::dxgi::set_native_output(size->first, size->second);
      hle::d3d12x::set_native_output(size->first, size->second);
      say("resolution     native SDR display mode {}x{}", size->first, size->second);
    } else {
      title_hooks::ui_pool_for_resolution(hash, image->base(), series_s, *size);
    }
  } else if (console == ConsoleArg::SeriesS) {
    // No size named: a 4K UI plane does not make the smaller console's
    // swap chain 4K.
    hle::d3d12x::set_default_present_cap(1920, 1080);
  }
  crash::report_crashes();
  console_insn::configure();
  crash::log_crashes_to(temp->parent_path() / "crashes.log");
  crashinfo::describe_run(*image, hash, *images, temp->parent_path());
  hle::kernel::report_host_aborts();
  hle::runtime::use_console_timers();
  // Every thread's stack when the title stops for good (the stall observer).
  hle::d3d12x::stacks_at_stall(&stacks::dump_stacks);
#if defined(LARP_DIAGNOSTICS)
  stacks::dump_stacks_on_schedule();
#endif
  // The per-build hooks of the title, in the Rust's order (run.rs).
  {
    const uptr base = image->base();
    // Before any hook: it aims the title's instructions at moved arrays, and
    // a detour's copy of some would not follow (subrender.h).
    subrender::recording_threads(hash, base);
    // The ray-tracing structure builder's imports (imports.h).
    if (const auto e = imports::bvh_builder(*image, hash, &title_hooks::bvh_memory)) return failed(*e);
    // ---- hooks.cpp, pieces.cpp, copyback.cpp (apps/larp/hooks.h) ----
    title_hooks::constant_uploads(hash, base);
    title_hooks::fence_wait(hash, base);
    title_hooks::audio_mix_unlock(hash, base);
    title_hooks::spatial_audio_init(hash, base);
    title_hooks::capacities(hash, base);
    title_hooks::range_allocator(hash, base);
    if (const auto e = title_hooks::pieces::install(hash, base)) return failed(*e);
    if (const auto e = title_hooks::stream_pager(hash, base, args.stream_budget ? std::optional<u64>(*args.stream_budget << 20)
                                                                           : std::nullopt))
      return failed(*e);
    // After the stream pager (mips.h).
    if (const auto e = mips::install(hash, base, mips::rust_layer()); !e) return failed(e.error());
    title_hooks::streamed_final(hash, base);
    // The world map's mouse, the direct camera, then the seat and weapon
    // reads and the vehicle camera's auto-centre (which asks whether the
    // direct camera is in).
    hle::mapmouse::install(base);
    hle::mousehook::install(base);
    hle::vehicle::install(hash, base);
    title_hooks::render_phases(hash, base);
    title_hooks::render_phases_create(hash, base);
    title_hooks::reflex(hash, base);
    title_hooks::global_tables(hash, base);
    title_hooks::descriptor_tables(hash, base);
    title_hooks::wcheap_final(hash, base);
    // The upscaler's imports (imports.h).
    if (const auto e = imports::dlss(hash, *image, &title_hooks::upscaler_mode, &title_hooks::camera_source,
                                     &title_hooks::upscaler_mode_pick_only))
      return failed(*e);
    title_hooks::view_pool_free(hash, base);
    title_hooks::stream_band_choice(hash, base);
    title_hooks::settings(hash, base);
    title_hooks::lod_scale(hash, base);
    title_hooks::first_person(hash, base);
    title_hooks::rain_height_range(hash, base);
    // After the mips' hooks.
    if (const auto e = title_hooks::copyback::install(hash, base)) return failed(*e);
    title_hooks::video_planes(hash, base);
    // Last (heap_events.h).
    heap_events::heap_events(hash, base);
  }

  // Lives as long as the process: title threads load DLLs until it ends.
  LateDlls* const late = new LateDlls{.host = resolver.host,
                                      .title_dir = title_dir,
                                      .cache_dir = *images,
                                      .policy = policy,
                                      .mapped_mu = {},
                                      .mapped = dlls,
                                      .lock = {}};
  hle::runtime::set_title_dll_loader([late](std::string_view file) { return late->load(file); });
  LARP_LOG(Info, "larp::run", "title: starting its main thread", log_arg("entry_rva", image->info().entry_rva),
           log_arg("stack_reserve", image->info().stack_reserve));
  log_flush();
  // Started only after the setup succeeded, immediately before title code
  // can run; the guard joins its worker before the mapped image can go.
  const std::unique_ptr<start::QuietTitleWatchdog> title_watchdog = quiet_title_watchdog(image->base(), original_hash);
  // Imports are bound; from here on we run title code.
  Result<loader::TitleThread> main_thread = LoadedImage::spawn_main(image, dlls, &hle::placement::title_thread);
  if (!main_thread) return failed(std::format("starting the title: {}", why(main_thread.error())));
  const Result<u32> code = main_thread->join();
  if (!code) return failed(std::format("the title's main thread: {}", why(code.error())));
  say("title exited with {}", *code);
  log_flush();
  return 0;
}

}  // namespace larp::app
