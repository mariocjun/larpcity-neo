// host.rs's device-removed report, debug layer messages and target views (host_removal.h) on stand-ins: from_utf8_lossy
// and Debug for str as the Rust's, removal_data without device-removed data, log_messages' first error, rtv's slot and
// typed null view, fill_removal_hooks' entries. Tables are put back.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#if defined(_WIN32)

#include "larp/gpu/host_planes.h"
#include "larp/gpu/host_removal.h"

#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/host_relayland.h"
#include "larp/gpu/host_report.h"
#include "larp/gpu/list.h"
#include "larp/gpu/pipeline.h"
#include "larp/gpu/present_hooks.h"

using namespace larp;
namespace ho = larp::gpu::host;

namespace {
std::vector<std::string> g_said;
std::vector<std::string> g_messages;
}  // namespace

TEST(gpu_host_removal_utf8_lossy_and_debug) {
  // Rust: String::from_utf8_lossy(b"a\xff\xc3\xa4\xe2\x82 \xf0\x9f\x98\x80\xed\xa0\x80z")
  //   == "a\u{fffd}ä\u{fffd} 😀\u{fffd}\u{fffd}\u{fffd}z"
  CHECK(ho::detail::utf8_lossy("a\xff\xc3\xa4\xe2\x82 \xf0\x9f\x98\x80\xed\xa0\x80z") ==
        "a\xef\xbf\xbd\xc3\xa4\xef\xbf\xbd \xf0\x9f\x98\x80\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbdz");
  CHECK(ho::detail::utf8_lossy(std::string_view("\xf4\x90\x80", 3)) == "\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd");
  CHECK(ho::detail::utf8_lossy(std::string_view("ab\xf0\x9f", 4)) == "ab\xef\xbf\xbd");
  // Rust: format!("{:?}", "a\"b\\c\t\u{1b}\u{7f}\0'ä") == "\"a\\\"b\\\\c\\t\\u{1b}\\u{7f}\\0'ä\""
  CHECK(ho::detail::debug_str(std::string_view("a\"b\\c\t\x1b\x7f\0'\xc3\xa4", 12)) ==
        "\"a\\\"b\\\\c\\t\\u{1b}\\u{7f}\\0'\xc3\xa4\"");
}

TEST(gpu_host_removal_no_dred) {
  const ho::RemovalCalls saved = ho::removal_calls();
  ho::RemovalCalls k;
  k.has_dred = [](ID3D12Device*) { return false; };
  k.dred_on = [] { return true; };
  ho::set_removal_calls(k);
  ho::Host host;
  CHECK(ho::removal_data(host, {}) == "; no device-removed data from this D3D12");
  k.dred_on = [] { return false; };
  ho::set_removal_calls(k);
  CHECK(ho::removal_data(host, {}).empty());
  ho::set_removal_calls(saved);
}

TEST(gpu_host_removal_early_fault_avoids_range_locks) {
  const ho::RemovalCalls saved = ho::removal_calls();
  ho::RemovalCalls k;
  k.numeric_dred = [] { return false; };
  k.has_dred = [](ID3D12Device*) { return true; };
  k.page_fault = [](ID3D12Device*) -> std::optional<D3D12_DRED_PAGE_FAULT_OUTPUT1> {
    D3D12_DRED_PAGE_FAULT_OUTPUT1 out{};
    out.PageFaultVA = 0x1234;
    return out;
  };
  k.breadcrumbs = [](ID3D12Device*) -> std::expected<D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT, ho::WinError> {
    return D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT{};
  };
  g_said.clear();
  k.shadow_near = [](u64) { g_said.push_back("shadow"); return std::string(); };
  k.near_heaps = [](u64) { g_said.push_back("heap"); return std::string(); };
  ho::set_removal_calls(k);
  ho::Host host;
  const std::string early = ho::early_removal_data(host);
  CHECK(early.find("page fault at 0x1234") != std::string::npos);
  CHECK(early.find("breadcrumbs") != std::string::npos);
  CHECK(g_said.empty());
  CHECK(ho::removal_data(host, {}) == early);
  CHECK(g_said == (std::vector<std::string>{"shadow", "heap"}));
  ho::set_removal_calls(saved);
}

TEST(gpu_host_removal_keeps_partial_lists_after_many_lists_with_no_reported_progress) {
  const ho::RemovalCalls saved = ho::removal_calls();
  ho::RemovalCalls k;
  k.has_dred = [](ID3D12Device*) { return true; };
  k.dred_on = [] { return true; };
  k.page_fault = [](ID3D12Device*) -> std::optional<D3D12_DRED_PAGE_FAULT_OUTPUT1> { return std::nullopt; };
  k.breadcrumbs = [](ID3D12Device*) -> std::expected<D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT, ho::WinError> {
    static const UINT none = 0, one = 1, all = 2;
    static const D3D12_AUTO_BREADCRUMB_OP ops[] = {D3D12_AUTO_BREADCRUMB_OP_SETMARKER,
                                                   D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED};
    static D3D12_AUTO_BREADCRUMB_NODE nodes[155]{};
    for (usize i = 0; i < 155; ++i) {
      auto& n = nodes[i];
      n.pNext = i + 1 < 155 ? &nodes[i + 1] : nullptr;
      n.pCommandList = i == 2 || i == 154 ? reinterpret_cast<ID3D12GraphicsCommandList*>(usize{5}) : nullptr;
      n.pLastBreadcrumbValue = i == 0 ? nullptr : i == 153 ? &one : i == 154 ? &all : &none;
      n.BreadcrumbCount = 2;
      n.pCommandHistory = ops;
    }
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT out{};
    out.pHeadAutoBreadcrumbNode = nodes;
    return out;
  };
  for (const bool numeric : {false, true}) {
    if (numeric)
      k.numeric_dred = [] { return true; };
    else
      k.numeric_dred = [] { return false; };
    ho::set_removal_calls(k);
    ho::Host host;
    gpu::list::HostList run;
    run.list = reinterpret_cast<ID3D12GraphicsCommandList*>(usize{5});  // borrowed
    const gpu::list::HostList* runs[] = {&run};
    const std::string text = ho::removal_data(host, runs);
    const auto count = [&](std::string_view part) {
      usize hits = 0;
      for (usize i = 0; (i = text.find(part, i)) != std::string::npos; i += part.size()) ++hits;
      return hits;
    };
    CHECK(count("?/2 None") == 1 && count("0/2 None") == 151 && count("1/2 None") == 1);
    CHECK(count("0/2 Some(0)") == 1 && count("2/2 Some(0)") == 1);
    CHECK(count("DRED list indices matching multiple records=1") == 1);
    CHECK(count("a list stopped at command 0") == 0 && count("no progress reported for a list") == 7);
    CHECK(count("progress counter unavailable for a list, ? of 2") == 1);
    CHECK(count("153 lists with command history and no reported progress") == 1);
    CHECK(count("a list stopped at command 1 of 2 (op 3)") == 1);
  }
  ho::set_removal_calls(saved);
}

TEST(gpu_host_removal_auxiliary_lists_identify_owners_without_borrowing_primary_notes) {
  const auto saved = ho::removal_calls();
  static const auto command = [](usize id) { return reinterpret_cast<ID3D12GraphicsCommandList*>(id); };
  gpu::list::HostList first, second, third;
  first.list = command(1);
  first.prelude_list = command(2);
  first.behind_list = command(3);
  // Exercise the production lookup without leaving fake owned pointers in the destructor.
  static ho::DredLists held;
  held = ho::real_removal_calls().lists_of(first);
  first.prelude_list = first.behind_list = nullptr;
  CHECK(held.primary == command(1) && held.prelude == command(2) && held.copyback == command(3));
  CHECK(held.compute_mirror == nullptr);
  held.compute_mirror = command(4);
  second.list = command(5);
  third.list = command(7);
  const gpu::list::HostList* runs[] = {&first, &second, &third};
  ho::RemovalCalls k;
  k.has_dred = [](ID3D12Device*) { return true; };
  k.page_fault = [](ID3D12Device*) -> std::optional<D3D12_DRED_PAGE_FAULT_OUTPUT1> { return std::nullopt; };
  k.lists_of = [](const gpu::list::HostList& run) {
    if (run.list == command(1)) return held;
    // 6 has two owners. 7 matches a primary and another run's copyback.
    return ho::DredLists{run.list, command(6), run.list == command(5) ? command(7) : nullptr};
  };
  k.notes_of = [](const gpu::list::HostList& run) {
    g_said.push_back("notes");
    return run.notes;
  };
  k.pipelines_of = [](const gpu::list::HostList& run) {
    g_said.push_back("pipelines");
    return run.pipelines;
  };
  k.breadcrumbs = [](ID3D12Device*) -> std::expected<D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT, ho::WinError> {
    static const D3D12_AUTO_BREADCRUMB_OP ops[] = {D3D12_AUTO_BREADCRUMB_OP_SETMARKER,
                                                   D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED};
    constexpr usize ids[] = {1, 2, 3, 4, 6, 7, 11, 0};
    static const UINT done[] = {2, 1, 0, 1, 1, 0, 1, 1};
    static D3D12_AUTO_BREADCRUMB_NODE nodes[8]{};
    for (usize i = 0; i < 8; ++i) {
      nodes[i].pNext = i + 1 < 8 ? &nodes[i + 1] : nullptr;
      nodes[i].pCommandList = command(ids[i]);
      nodes[i].pLastBreadcrumbValue = &done[i];
      nodes[i].BreadcrumbCount = 2;
      nodes[i].pCommandHistory = ops;
    }
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT out{};
    out.pHeadAutoBreadcrumbNode = nodes;
    return out;
  };
  ho::Host host;
  for (const bool numeric : {false, true}) {
    k.numeric_dred = numeric ? +[] { return true; } : +[] { return false; };
    ho::set_removal_calls(k);
    g_said.clear();
    const auto text = ho::removal_data(host, runs);
    CHECK(text.contains("2/2 Some(0)") && text.contains("1/2 Aux(prelude owner=0)"));
    CHECK(text.contains("0/2 Aux(copyback owner=0)") && text.contains("1/2 Aux(compute-mirror owner=0)"));
    CHECK(text.contains("1/2 Ambiguous") && text.contains("0/2 Ambiguous"));
    CHECK(text.contains("1/2 None") && text.contains("a list stopped at command 1 of 2 (op 3)"));
    CHECK(text.contains("auxiliary matches indicate possible owner runs"));
    CHECK(!text.contains("matching multiple records") && g_said.empty());
  }
  ho::set_removal_calls(saved);
}

TEST(gpu_host_removal_wrapped_history) {
  const ho::RemovalCalls saved = ho::removal_calls();
  static UINT done;
  ho::RemovalCalls k;
  k.has_dred = [](ID3D12Device*) { return true; };
  k.page_fault = [](ID3D12Device*) -> std::optional<D3D12_DRED_PAGE_FAULT_OUTPUT1> { return std::nullopt; };
  k.breadcrumbs = [](ID3D12Device*) -> std::expected<D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT, ho::WinError> {
    static const D3D12_AUTO_BREADCRUMB_OP ops[65536] = {D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER};
    static D3D12_AUTO_BREADCRUMB_NODE node{};
    node.pLastBreadcrumbValue = &done;
    node.BreadcrumbCount = 65537;
    node.pCommandHistory = ops;
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT out{};
    out.pHeadAutoBreadcrumbNode = &node;
    return out;
  };
  ho::set_removal_calls(k);
  ho::Host host;
  done = 0;
  CHECK(ho::removal_data(host, {}).find("0 of 65537 (history overwritten)") != std::string::npos);
  done = 1;
  CHECK(ho::removal_data(host, {}).find("1 of 65537 (op 0 in wrapped history)") != std::string::npos);
  done = 65536;
  CHECK(ho::removal_data(host, {}).find("65536 of 65537 (op 15 in wrapped history)") != std::string::npos);
  done = 65537;
  CHECK(ho::removal_data(host, {}).find("stopped") == std::string::npos);
  ho::set_removal_calls(saved);
}

TEST(gpu_host_removal_dred_numeric_allocations) {
  const ho::RemovalCalls saved = ho::removal_calls();
  ho::Host host;
  ho::RemovalCalls k;
  k.has_dred = [](ID3D12Device*) { return true; };
  k.dred_on = [] { return true; };
  k.numeric_dred = [] { return true; };
  k.page_fault = [](ID3D12Device*) -> std::optional<D3D12_DRED_PAGE_FAULT_OUTPUT1> {
    static D3D12_DRED_ALLOCATION_NODE1 live{}, freed[9]{};
    live.ObjectNameW = L"private resource";
    live.AllocationType = D3D12_DRED_ALLOCATION_TYPE_RESOURCE;
    for (usize i = 0; i < 9; ++i) {
      freed[i].ObjectNameW = L"private heap";
      freed[i].ObjectNameA = "private ANSI name";
      freed[i].AllocationType = D3D12_DRED_ALLOCATION_TYPE_HEAP;
      freed[i].pNext = i < 8 ? &freed[i + 1] : nullptr;
    }
    D3D12_DRED_PAGE_FAULT_OUTPUT1 out{};
    out.PageFaultVA = 0x1234;
    out.pHeadExistingAllocationNode = &live;
    out.pHeadRecentFreedAllocationNode = freed;
    return out;
  };
  k.breadcrumbs = [](ID3D12Device*) -> std::expected<D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT, ho::WinError> {
    return D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT{};
  };
  g_said.clear();
  k.shadow_near = [](u64) { g_said.push_back("shadow"); return std::string("private range"); };
  k.near_heaps = [](u64) { g_said.push_back("heap"); return std::string("private descriptor"); };
  ho::set_removal_calls(k);
  const auto text = ho::removal_data(host, {});
  CHECK(text.find("page fault at 0x1234") != std::string::npos);
  CHECK(text.find("existing=[34] recently-freed=[25,25,25,25,25,25,25,25,...]") != std::string::npos);
  CHECK(text.find("private") == std::string::npos);
  CHECK(ho::early_removal_data(host) == text);
  CHECK(g_said.empty());

  k.numeric_dred = [] { return false; };
  ho::set_removal_calls(k);
  const auto usual = ho::removal_data(host, {});
  CHECK(usual.find("private resource (type 34)") != std::string::npos);
  CHECK(usual.find("private heap (type 25)") != std::string::npos);
  CHECK(usual.find("DRED allocation types") == std::string::npos);
  CHECK(g_said == (std::vector<std::string>{"shadow", "heap"}));
  ho::set_removal_calls(saved);
}

TEST(gpu_host_removal_dred_numeric_query_states) {
  const ho::RemovalCalls saved = ho::removal_calls();
  ho::Host host;
  ho::RemovalCalls k;
  k.has_dred = [](ID3D12Device*) { return true; };
  k.dred_on = [] { return true; };
  k.numeric_dred = [] { return true; };
  k.page_fault = [](ID3D12Device*) -> std::optional<D3D12_DRED_PAGE_FAULT_OUTPUT1> { return std::nullopt; };
  k.breadcrumbs = [](ID3D12Device*) -> std::expected<D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT, ho::WinError> {
    return std::unexpected(ho::WinError{-1, std::string("private error context")});
  };
  ho::set_removal_calls(k);
  CHECK(ho::early_removal_data(host) == "; page fault query unavailable; no breadcrumbs (0xFFFFFFFF)");
  static u64 address;
  k.page_fault = [](ID3D12Device*) -> std::optional<D3D12_DRED_PAGE_FAULT_OUTPUT1> {
    D3D12_DRED_PAGE_FAULT_OUTPUT1 out{};
    out.PageFaultVA = address;
    return out;
  };
  ho::set_removal_calls(k);
  address = 0;
  CHECK(ho::early_removal_data(host).find("page fault query returned no address") != std::string::npos);
  address = 0x1234;
  const auto empty = ho::early_removal_data(host);
  CHECK(empty.find("page fault at 0x1234; DRED allocation types existing=[] recently-freed=[]") != std::string::npos);
  ho::set_removal_calls(saved);
}

TEST(gpu_host_removal_dred_numeric_command_context) {
  const ho::RemovalCalls saved = ho::removal_calls();
  ho::Host host;
  gpu::list::HostList run;
  run.list = reinterpret_cast<ID3D12GraphicsCommandList*>(usize{1});  // borrowed
  run.notes.emplace_back("private marker", std::nullopt);
  const gpu::list::HostList* runs[] = {&run};
  ho::RemovalCalls k;
  k.has_dred = [](ID3D12Device*) { return true; };
  k.dred_on = [] { return true; };
  k.numeric_dred = [] { return true; };
  k.page_fault = [](ID3D12Device*) -> std::optional<D3D12_DRED_PAGE_FAULT_OUTPUT1> { return std::nullopt; };
  k.breadcrumbs = [](ID3D12Device*) -> std::expected<D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT, ho::WinError> {
    static const UINT done = 1;
    static const D3D12_AUTO_BREADCRUMB_OP ops[] = {D3D12_AUTO_BREADCRUMB_OP_SETMARKER,
                                                   D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED};
    static D3D12_AUTO_BREADCRUMB_NODE node{};
    node.pCommandList = reinterpret_cast<ID3D12GraphicsCommandList*>(usize{1});
    node.pLastBreadcrumbValue = &done;
    node.BreadcrumbCount = 2;
    node.pCommandHistory = ops;
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT out{};
    out.pHeadAutoBreadcrumbNode = &node;
    return out;
  };
  ho::set_removal_calls(k);
  const auto text = ho::removal_data(host, runs);
  CHECK(text.find("1/2 Some(0)") != std::string::npos);
  CHECK(text.find("op 3") != std::string::npos);
  CHECK(text.find("private") == std::string::npos);
  k.numeric_dred = [] { return false; };
  ho::set_removal_calls(k);
  CHECK(ho::removal_data(host, runs).find("private marker") != std::string::npos);
  ho::set_removal_calls(saved);
}

TEST(gpu_host_removal_log_messages_first_error) {
  const ho::RemovalCalls saved = ho::removal_calls();
  ho::RemovalCalls k;
  g_said.clear();
  g_messages = {std::string("a warning\0", 10), std::string("an error\0\0", 10), "a later error"};
  k.stored = [](void*) -> u64 { return g_messages.size(); };
  k.get_message = [](void*, u64 i, D3D12_MESSAGE* m, usize* size) -> i32 {
    const std::string& t = g_messages[i];
    if (m == nullptr) {
      *size = sizeof(D3D12_MESSAGE) + t.size();
      return 0;
    }
    char* text = reinterpret_cast<char*>(m) + sizeof(D3D12_MESSAGE);
    std::memcpy(text, t.data(), t.size());
    m->Severity = i == 0 ? D3D12_MESSAGE_SEVERITY_WARNING : D3D12_MESSAGE_SEVERITY_ERROR;
    m->ID = static_cast<D3D12_MESSAGE_ID>(7);
    m->pDescription = text;
    m->DescriptionByteLength = t.size();
    return 0;
  };
  k.clear_messages = [](void*) { g_said.push_back("cleared"); };
  k.warn = [](std::string_view t) { g_said.emplace_back(t); };
  ho::set_removal_calls(k);
  ho::Host host;
  CHECK(!ho::log_messages(host).has_value());  // no queue: nothing asked
  CHECK(g_said.empty());
  host.messages = reinterpret_cast<void*>(usize{1});
  const std::optional<std::string> first = ho::log_messages(host);
  host.messages = nullptr;
  CHECK(first == std::optional<std::string>("an error"));
  CHECK(g_said.size() == 4);
  CHECK(g_said[0] == "D3D12 debug layer: a warning id=7 severity=2");
  CHECK(g_said[3] == "cleared");
  ho::set_removal_calls(saved);
}

TEST(gpu_host_removal_rtv_slot_and_null_view) {
  const ho::RemovalCalls saved = ho::removal_calls();
  ho::detail::reset_target_views_for_tests();
  ho::RemovalCalls k;
  g_said.clear();
  k.create_heap = [](ID3D12Device*, D3D12_DESCRIPTOR_HEAP_TYPE type, u32) -> std::expected<void*, ho::WinError> {
    return reinterpret_cast<void*>(static_cast<usize>(type));
  };
  k.heap_start = [](void* heap) -> usize { return reinterpret_cast<usize>(heap) * 0x1000; };
  k.release_heap = [](void*) { g_said.push_back("release"); };
  k.in_texture = [](ID3D12Resource*, const std::array<u32, 10>&, usize, bool) { return false; };
  k.create_rtv = [](ID3D12Device*, ID3D12Resource* r, const D3D12_RENDER_TARGET_VIEW_DESC*, usize) {
    g_said.push_back(r == nullptr ? "null" : "view");
  };
  ho::set_removal_calls(k);
  ho::Host host;
  host.rtv_size = 32;
  D3D12_RENDER_TARGET_VIEW_DESC desc{};
  auto* texture = reinterpret_cast<ID3D12Resource*>(usize{5});
  // Slot 9 is slot 1; a description naming what the texture does not have: a typed null view.
  CHECK(ho::rtv(host, 9, texture, &desc) == 2 * 0x1000 + 32);
  CHECK(ho::rtv(host, 0, texture, nullptr) == 2 * 0x1000);
  CHECK(g_said == (std::vector<std::string>{"null", "view"}));
  ho::detail::reset_target_views_for_tests();
  CHECK(g_said.size() == 4);
  ho::set_removal_calls(saved);
}

TEST(gpu_host_removal_fill_sets_its_entries) {
  const ho::RelayLandCalls saved = ho::relay_land_calls();
  const ho::ReportHooks saved_report = ho::report_hooks();
  const larp::gpu::pipeline::PipelineHooks saved_pipeline = larp::gpu::pipeline::pipeline_hooks();
  const larp::gpu::list::ListHooks saved_list = larp::gpu::list::list_hooks();
  const larp::gpu::present::PresentHooks saved_present = larp::gpu::present::present_hooks();
  ho::RelayLandCalls none;
  ho::set_relay_land_calls(none);
  const auto before = ho::relay_land_calls();
  ho::fill_removal_hooks();
  const auto after = ho::relay_land_calls();
  CHECK(after.removal_data != before.removal_data);
  CHECK(after.log_messages != before.log_messages);
  CHECK(after.signal == before.signal);
  CHECK(ho::report_hooks().removal_data != nullptr && ho::report_hooks().log_messages != nullptr);
  CHECK(ho::report_hooks().dred_on == saved_report.dred_on);
  CHECK(larp::gpu::list::list_hooks().host_rtv != nullptr && larp::gpu::list::list_hooks().host_dsv != nullptr);
  CHECK(larp::gpu::list::list_hooks().host_new_list == saved_list.host_new_list);
  CHECK(larp::gpu::present::present_hooks().host_rtv != nullptr);
  CHECK(larp::gpu::pipeline::pipeline_hooks().host_log_messages != nullptr);
  ho::set_relay_land_calls(saved);
  ho::report_hooks() = saved_report;
  larp::gpu::pipeline::set_pipeline_hooks(saved_pipeline);
  larp::gpu::list::set_list_hooks(saved_list);
  larp::gpu::present::set_present_hooks(saved_present);
}

#endif
