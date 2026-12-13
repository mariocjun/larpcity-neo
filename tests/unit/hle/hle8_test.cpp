// xmem (address ranges, the default allocator, physical pages mapped,
// remapped, joined and cleared, the working set) and d3d12x's entry table
// (a missing GPU entry fails with E_NOTIMPL; a filled one is called), and
// `larp`'s command line.
#include <windows.h>

#include <cstring>
#include <vector>

#include "../../../apps/larp/cli.h"
#include "check.h"
#include "larp/gpu/console.h"
#include "larp/hle/gpu_hooks.h"
#include "larp/hle/modules/d3d12x.h"
#include "larp/hle/modules/xmem.h"
#include "larp/hle/registry.h"

using namespace larp;
namespace xmem = larp::hle::xmem;
namespace d3d12x = larp::hle::d3d12x;

namespace {
constexpr usize kPage = 64 << 10;
constexpr u32 kPages64K = 0x2040'0000;
constexpr u32 kPages2M = 0x2000'0000;

u8* at(void* base, usize page) { return static_cast<u8*>(base) + page * kPage; }
}  // namespace

TEST(xmem_address_range_and_layout) {
  CHECK(xmem::detail::address_range(0) == std::pair(usize{1} << 32, (usize{1} << 40) - 1));
  CHECK(xmem::detail::address_range(4) == std::pair(usize{0}, usize{0xFFFF'FFFF}));
  CHECK(xmem::detail::address_range(1 << 12) == std::pair(usize{1} << 32, (usize{1} << 46) - 1));
  CHECK(xmem::detail::address_range(7 << 12) == std::pair(usize{1} << 32, (usize{1} << 40) - 1));
  usize block = 0, align = 0;
  CHECK(xmem::detail::layout(100, 0, &block, &align) && align == 16 && block == 116);
  CHECK(xmem::detail::layout(100, u64{12} << 24, &block, &align) && align == 4096 && block == 4196);
  CHECK(!xmem::detail::layout(~usize{0} - 4, 0, &block, &align));
}

TEST(xmem_default_allocator) {
  for (const u64 log2 : {0, 4, 6, 12, 16}) {
    const u64 attributes = log2 << 24;
    u8* p = static_cast<u8*>(xmem::XMemAllocDefault(1000, attributes));
    REQUIRE(p != nullptr);
    CHECK(reinterpret_cast<uptr>(p) % (usize{1} << (log2 < 4 ? 4 : log2)) == 0);
    std::memset(p, 0xAB, 1000);
    xmem::XMemFreeDefault(p, attributes);
  }
  // No title image with allocation hooks in the tests: XMemAlloc is the default.
  void* q = xmem::XMemAlloc(64, 0);
  CHECK(q != nullptr);
  xmem::XMemFree(q, 0);
  xmem::XMemFreeDefault(nullptr, 0);
  // A 32-bit address on request.
  void* low = xmem::XMemAllocDefault(4096, u64{1} << 33);
  REQUIRE(low != nullptr);
  CHECK(reinterpret_cast<uptr>(low) < (uptr{1} << 32));
  xmem::XMemFreeDefault(low, u64{1} << 33);
  CHECK(xmem::XMemIsToolsMemAvailable() == 0);
}

TEST(xmem_virtual_alloc_ranges) {
  // Placed by the host inside the console's range, 2 MiB aligned on request.
  void* a = xmem::XMemVirtualAlloc(nullptr, 4 << 20, MEM_RESERVE | MEM_COMMIT | kPages2M, 3, PAGE_READWRITE | 0x800);
  REQUIRE(a != nullptr);
  const uptr addr = reinterpret_cast<uptr>(a);
  CHECK(addr >= (uptr{1} << 32) && addr < (uptr{1} << 40) && addr % (2 << 20) == 0);
  static_cast<u8*>(a)[0] = 1;
  xmem::BasicInformation info{};
  CHECK(xmem::XMemVirtualQuery(GetCurrentProcess(), a, &info) == 1);
  CHECK(info.flags == 3 && info.tag_code == 0);
  CHECK(VirtualFree(a, 0, MEM_RELEASE) != 0);
  CHECK(xmem::XMemVirtualQuery(GetCurrentProcess(), a, &info) == 1 && info.flags == 0);
}

TEST(xmem_placeholders_bookkeeping) {
  xmem::detail::Placeholders p;
  p.one(0x10000, 0x40000);
  CHECK(p.exact(0x10000, 0x40000) && !p.exact(0x10000, 0x10000));
  p.split(0x20000, 0x10000);
  CHECK(p.exact(0x10000, 0x10000) && p.exact(0x20000, 0x10000) && p.exact(0x30000, 0x20000));
  p.forget(0x28000, 0x10000);
  CHECK(p.exact(0x10000, 0x10000) && !p.exact(0x20000, 0x10000) && !p.exact(0x30000, 0x20000));
}

namespace {
struct Told {
  usize reserved = 0, views = 0, remapped = 0, remapping = 0, done = 0;
};
Told g_told;
}  // namespace

TEST(xmem_physical_pages) {
  const hle::GpuHooks before = hle::gpu_hooks();
  hle::GpuHooks hooks = before;
  g_told = {};
  hooks.regions_reserved = [](uptr, usize, u32, u64, u32, bool) { ++g_told.reserved; };
  hooks.title_memory_view = [](uptr, usize, uptr, u64) { ++g_told.views; };
  hooks.title_memory_remapped = [](uptr, usize) { ++g_told.remapped; };
  hooks.title_memory_remapping = [](uptr, usize) { ++g_told.remapping; };
  hooks.title_memory_remapping_done = [](uptr, usize) { ++g_told.done; };
  hle::set_gpu_hooks(hooks);

  // A reservation of 64 KiB pages is a placeholder that takes physical pages.
  constexpr usize kPages = 8;
  void* base = xmem::XMemVirtualAlloc(nullptr, kPages * kPage, MEM_RESERVE | kPages64K, 3, PAGE_READWRITE);
  REQUIRE(base != nullptr);
  CHECK(g_told.reserved == 1);
  usize count = kPages;
  usize pages[kPages] = {};
  REQUIRE(xmem::XMemAllocatePhysicalPages(0, &count, pages) == 1);
  CHECK(count == kPages && pages[0] != 0 && pages[0] % 16 == 0 && pages[1] == pages[0] + 16);

  // The middle first, then its neighbours: the views join.
  REQUIRE(xmem::XMemMapPhysicalPages(at(base, 2), 2, pages + 2) == at(base, 2));
  at(base, 2)[0] = 0x22;
  at(base, 3)[5] = 0x33;
  REQUIRE(xmem::XMemMapPhysicalPages(at(base, 0), 2, pages) == at(base, 0));
  REQUIRE(xmem::XMemMapPhysicalPages(at(base, 4), 4, pages + 4) == at(base, 4));
  CHECK(at(base, 2)[0] == 0x22 && at(base, 3)[5] == 0x33);  // kept across the joins
  at(base, 0)[0] = 0x10;
  at(base, 7)[kPage - 1] = 0x77;
  CHECK(g_told.views >= 3 && g_told.remapping == g_told.done && g_told.remapping == 3);

  std::vector<std::pair<usize, std::pair<usize, usize>>> shown;
  CHECK(xmem::detail::mapped_pages(reinterpret_cast<usize>(base), reinterpret_cast<usize>(base) + kPages * kPage, shown));
  REQUIRE(shown.size() == kPages);
  for (usize i = 0; i < kPages; ++i) {
    CHECK(shown[i].first == reinterpret_cast<usize>(at(base, i)));
    CHECK(shown[i].second.second == i);  // places follow the addresses
  }

  // Mapping what is shown already changes nothing.
  const usize remapping = g_told.remapping;
  CHECK(xmem::XMemMapPhysicalPages(at(base, 2), 2, pages + 2) == at(base, 2));
  CHECK(g_told.remapping == remapping);

  // One page of the view cleared: the rest stays readable with its bytes.
  CHECK(xmem::XMemMapPhysicalPages(at(base, 3), 1, nullptr) == at(base, 3));
  MEMORY_BASIC_INFORMATION mbi{};
  VirtualQuery(at(base, 3), &mbi, sizeof mbi);
  CHECK(mbi.State == MEM_RESERVE);
  CHECK(at(base, 2)[0] == 0x22 && at(base, 0)[0] == 0x10 && at(base, 7)[kPage - 1] == 0x77);
  // The same physical page at a second address shows the same bytes.
  void* alias = xmem::XMemVirtualAlloc(nullptr, kPage, MEM_RESERVE | kPages64K, 3, PAGE_READWRITE);
  REQUIRE(alias != nullptr);
  REQUIRE(xmem::XMemMapPhysicalPages(alias, 1, pages + 2) == alias);
  CHECK(static_cast<u8*>(alias)[0] == 0x22);
  static_cast<u8*>(alias)[1] = 0x99;
  CHECK(at(base, 2)[1] == 0x99);

  // Scatter: put page 3 back and clear page 0 in one call.
  void* const addresses[2] = {at(base, 3), at(base, 0)};
  const usize scattered[2] = {pages[3], 0};
  CHECK(xmem::XMemMapPhysicalPagesScatter(addresses, 2, scattered) == 1);
  CHECK(at(base, 3)[5] == 0x33);
  VirtualQuery(at(base, 0), &mbi, sizeof mbi);
  CHECK(mbi.State == MEM_RESERVE);

  // An unknown page fails; freed pages stay readable while mapped.
  const usize bogus = 0x30;
  CHECK(xmem::XMemMapPhysicalPages(at(base, 0), 1, &bogus) == nullptr);
  CHECK(xmem::XMemFreePhysicalPages(kPages, pages) == 1);
  CHECK(at(base, 7)[kPage - 1] == 0x77);
  CHECK(xmem::XMemMapPhysicalPages(base, kPages, nullptr) == base);
  CHECK(xmem::XMemMapPhysicalPages(alias, 1, nullptr) == alias);
  shown.clear();
  CHECK(xmem::detail::mapped_pages(reinterpret_cast<usize>(base), reinterpret_cast<usize>(base) + kPages * kPage, shown));
  CHECK(shown.empty());
  usize zero = 0;
  CHECK(xmem::XMemAllocatePhysicalPages(0, &zero, pages) == 0);
  hle::set_gpu_hooks(before);
}

TEST(xmem_working_set_and_transfer) {
  gpu::console::set(gpu::console::Console::SeriesX);
  xmem::WorkingSet w{};
  REQUIRE(xmem::XMemGetWorkingSetStatistics(0, &w) == 1);
  const usize limit = w.title_limit;
  CHECK(limit == (usize{10} << 30) + (usize{7} << 29) && w.gpu_optimal_limit == usize{10} << 30 && w.title_used > 0);
  CHECK(xmem::XMemTransferMemory(1, 1 << 20) == 0);  // only title to system
  CHECK(xmem::XMemTransferMemory(0, 0) == 1);
  CHECK(xmem::XMemTransferMemory(0, 1) == 1);  // rounded up to 2 MiB
  REQUIRE(xmem::XMemGetWorkingSetStatistics(0, &w) == 1);
  CHECK(w.title_limit == limit - (2 << 20));
  CHECK(xmem::XMemTransferMemory(0, usize{8} << 30) == 0);  // more than the standard memory
  CHECK(xmem::XMemGetWorkingSetStatistics(0, nullptr) == 0);
}

namespace {
int g_created = 0;
}

TEST(d3d12x_entry_table) {
  CHECK(hle::lookup("d3d12_xs.dll", "D3D12XboxCreateDevice").has_value());
  CHECK(hle::lookup("D3D12_XS.DLL", "IID_ID3D12Device") == reinterpret_cast<uptr>(&d3d12x::IID_ID3D12Device[0]));
  CHECK(hle::lookup("xmem.dll", "XMemMapPhysicalPagesScatter").has_value());
  CHECK(d3d12x::IID_ID3D12Device[0] == 0xf1 && d3d12x::IID_ID3D12Device[15] == 0xf7);

  const d3d12x::GpuEntry before = d3d12x::gpu_entry();
  d3d12x::set_gpu_entry({});
  // Nobody behind an entry: each call fails cleanly.
  const u64 missing = d3d12x::detail::missing_calls();
  void* out = nullptr;
  const u32 parameters[4] = {0x0002'0004};
  CHECK(d3d12x::D3D12XboxCreateDevice(nullptr, parameters, d3d12x::IID_ID3D12Device, &out) == d3d12x::kNotImpl);
  CHECK(d3d12x::D3D12XboxCreateDevice(nullptr, parameters, d3d12x::IID_ID3D12Device, &out) == d3d12x::kNotImpl);
  CHECK(d3d12x::D3D12ConfigureVirtualMemoryX(nullptr) == d3d12x::kNotImpl);
  CHECK(d3d12x::D3D12SerializeRootSignature(nullptr, 1, nullptr, nullptr) == d3d12x::kNotImpl);
  CHECK(d3d12x::D3D12SerializeVersionedRootSignature(nullptr, nullptr, nullptr) == d3d12x::kNotImpl);
  CHECK(d3d12x::D3D12CreateRootSignatureDeserializer(nullptr, 0, nullptr, nullptr) == d3d12x::kNotImpl);
  CHECK(out == nullptr && d3d12x::detail::missing_calls() == missing + 6);
  std::string error;
  CHECK(d3d12x::shader_replace_open(&error));
  d3d12x::feed_watchdog_at(1);  // no-ops without a layer

  // A layer behind it: called, after the allocator is handed over.
  d3d12x::GpuEntry entry;
  entry.name = "test";
  g_created = 0;
  entry.use_allocator = [](d3d12x::AllocRoutine alloc, d3d12x::FreeRoutine release) {
    if (alloc == &xmem::XMemAlloc && release == &xmem::XMemFree) g_created += 10;
  };
  entry.create_device = [](const void*, const u32*, const void*, void** o) -> i32 {
    ++g_created;
    *o = &g_created;
    return 0;
  };
  d3d12x::set_gpu_entry(entry);
  CHECK(d3d12x::D3D12XboxCreateDevice(nullptr, parameters, d3d12x::IID_ID3D12Device, &out) == 0);
  CHECK(g_created == 11 && out == &g_created);
  CHECK(d3d12x::D3D12ConfigureVirtualMemoryX(nullptr) == d3d12x::kNotImpl);
  d3d12x::set_gpu_entry(before);
}

TEST(app_cli) {
  using namespace larp::app;
  const auto parse_of = [](std::vector<std::string> args) { return parse(args); };
  auto cli = parse_of({"run", "G:\\title\\game.exe", "--execute", "--", "-skipIntro", "--strict"});
  REQUIRE(cli.has_value());
  CHECK(cli->command == Command::Run && cli->run.exe == "G:\\title\\game.exe" && cli->run.execute && !cli->run.strict);
  // No console named: the menu's choice, else Series X (run.cpp).
  CHECK(cli->run.unimplemented == Unimplemented::Trap && !cli->run.console && !cli->lang);
  CHECK(cli->run.title_args == std::vector<std::string>({"-skipIntro", "--strict"}));
  CHECK(!cli->run.stream_budget && !cli->run.card_budget);

  cli = parse_of({"run", "--console", "series-s", "--unimplemented=zero", "--stream-budget", "2000", "--card-budget=8000",
                  "--strict", "a.exe"});
  REQUIRE(cli.has_value());
  CHECK(cli->run.console == ConsoleArg::SeriesS && cli->run.unimplemented == Unimplemented::Zero && cli->run.strict);
  CHECK(cli->run.stream_budget == 2000u && cli->run.card_budget == 8000u && !cli->run.execute && cli->run.exe == "a.exe");

  CHECK(parse_of({"config"})->command == Command::Config);
  CHECK(parse_of({"--help"})->command == Command::Help);
  CHECK(parse_of({"-V"})->command == Command::Version);
  cli = parse_of({"translate", "x"});
  CHECK(cli.has_value() && cli->command == Command::Translate && cli->translate.paths == std::vector<std::string>{"x"});
  for (const char* unported : {"census", "lib-exports", "shader-info"}) {
    cli = parse_of({unported, "x"});
    CHECK(cli.has_value() && cli->command == Command::NotPorted && cli->name == unported);
  }

  CHECK(!parse_of({}).has_value());
  CHECK(!parse_of({"run"}).has_value());
  CHECK(!parse_of({"run", "a.exe", "b.exe"}).has_value());
  CHECK(!parse_of({"run", "a.exe", "--console", "one"}).has_value());
  CHECK(!parse_of({"run", "a.exe", "--stream-budget"}).has_value());
  CHECK(!parse_of({"run", "a.exe", "--stream-budget", "12MB"}).has_value());
  CHECK(!parse_of({"run", "a.exe", "--fast"}).has_value());
  CHECK(!parse_of({"run", "a.exe", "--execute=1"}).has_value());
  CHECK(!parse_of({"config", "x"}).has_value());
  CHECK(!parse_of({"play"}).has_value());

  // main.rs at 06c7b857: the global `--lang`, the budgets' range, the commands' names.
  cli = parse_of({"--lang", "de", "config"});
  CHECK(cli.has_value() && cli->command == Command::Config && cli->lang == "de");
  cli = parse_of({"run", "a.exe", "--lang=pt-BR", "--", "--lang", "fr"});
  REQUIRE(cli.has_value());
  CHECK(cli->lang == "pt-BR" && cli->run.title_args == std::vector<std::string>({"--lang", "fr"}));
  CHECK(!parse_of({"config", "--lang"}).has_value());
  CHECK(parse_budget_mb("1") == 1u && parse_budget_mb("1048576") == 1'048'576u);
  CHECK(!parse_budget_mb("0") && !parse_budget_mb("1048577") && !parse_budget_mb("18446744073709551615"));
  CHECK(!parse_budget_mb("") && !parse_budget_mb("-1") && !parse_budget_mb("12MB") && !parse_budget_mb(" 12"));
  for (const char* option : {"--stream-budget", "--card-budget"})
    for (const char* value : {"0", "1048577"}) CHECK(!parse_of({"run", "game.exe", option, value}).has_value());
  CHECK(parse_of({"run", "game.exe", "--stream-budget", "1048576", "--card-budget", "1"}).has_value());
  CHECK(parse_of({"nv-profile"})->command == Command::NvProfile);
  CHECK(parse_of({"zip-logs"})->command == Command::ZipLogs);
  CHECK(!parse_of({"zip-logs", "--output", "elsewhere"}).has_value());
  CHECK(!parse_of({"nvprofile"}).has_value());
}

TEST(app_cli_subcommand_help_and_run_arguments) {
  using namespace larp::app;
  const auto parse_of = [](std::vector<std::string> args) { return parse(args); };
  const auto is_help = [&](std::vector<std::string> args) {
    const auto parsed = parse_of(std::move(args));
    return parsed.has_value() && parsed->command == Command::Help;
  };
  for (const char* help : {"-h", "--help"}) {
    for (const char* command : {"run", "config", "zip-logs", "nv-profile", "inspect"})
      CHECK(is_help({command, help}));
    CHECK(is_help({"run", "game.exe", "--execute", help}));
    CHECK(is_help({"nv-profile", "--mb", "1024", help}));
    CHECK(is_help({"--lang", "de", "config", help}));
    CHECK(!parse_of({"unknown", help}).has_value());
    // After `--` it is the title's.
    auto cli = parse_of({"run", "game.exe", "--", help});
    REQUIRE(cli.has_value());
    CHECK(cli->command == Command::Run && cli->run.title_args == std::vector<std::string>({help}));
  }
  // Another short option is no executable either; `-` alone is a value.
  CHECK(!parse_of({"run", "-x"}).has_value());
  CHECK(!parse_of({"run", "game.exe", "-x"}).has_value());
  auto cli = parse_of({"run", "-"});
  CHECK(cli.has_value() && cli->run.exe == "-");
  // Help also works before the command and after the global language option.
  for (const char* help : {"-h", "--help"}) {
    CHECK(is_help({help, "run"}));
    CHECK(is_help({help, "run", "game.exe", "--execute"}));
    CHECK(is_help({help, "config"}));
    CHECK(is_help({help, "nv-profile", "--mb", "1024"}));
    CHECK(is_help({"--lang", "de", help, "run"}));
  }
  // Run accepts its options on either side of the executable.
  cli = parse_of({"run", "--execute", "game.exe"});
  CHECK(cli.has_value() && cli->command == Command::Run && cli->run.exe == "game.exe");
  cli = parse_of({"run", "game.exe", "--execute"});
  CHECK(cli.has_value() && cli->command == Command::Run && cli->run.exe == "game.exe");
  CHECK(!parse_of({"run", "--execute"}).has_value());
  CHECK(!parse_of({"run", "--execute", "-x", "game.exe"}).has_value());
  const auto refused = parse_of({"run", "game.exe", "-x"});
  CHECK(!refused.has_value() && refused.error().starts_with("error: unexpected argument '-x' found"));
}

TEST(app_cli_preserves_launcher_title_arguments) {
  using namespace larp::app;
  const std::string exe = R"(D:\O'Brien\Game #1; test\game.exe)";
  const std::vector<std::string> args = {"run", exe, "--execute", "--console", "series-s", "--stream-budget",
                                         "2048", "--", "-skipIntro", "--help", "-h", "--lang", "fr"};
  const auto cli = parse(args);
  REQUIRE(cli.has_value());
  CHECK(cli->command == Command::Run && cli->run.exe == exe && cli->run.execute);
  CHECK(cli->run.console == ConsoleArg::SeriesS && cli->run.stream_budget == 2048u && !cli->lang);
  CHECK(cli->run.title_args == std::vector<std::string>({"-skipIntro", "--help", "-h", "--lang", "fr"}));
}
