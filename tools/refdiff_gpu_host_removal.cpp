// The C++ fixture retains the full trace with revised diagnostics for missing DRED evidence and
// lists without reported progress. Neither condition identifies a failing command.
// refdiff gpu-host-removal (gpu-host-18a): host.rs's Host::removal_data, log_messages, target_views, rtv and dsv
// (host_removal.cpp) against the Rust's lines verbatim (0104-patched host.rs 11573-11821, with TargetViews and
// sign_extended_fault/fault_in/in_flight) on stand-ins (seed 0x4057_018a). Per case: the switch dred_on, an error
// code, a faulting address, 0-3 host lists (notes with ranges, pipelines), the device-removed outputs (allocation
// chains with names, breadcrumb nodes), the debug layer's stored messages (raw bytes, failing queries) and the host's
// render target view size; removal_data and log_messages are called; then 0-3 views on a thread of their own (its
// first views: its heaps are made, failing as drawn, and let go at its end). Every stand-in says what it is asked.
// Never two draws in one expression.
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"

#if defined(_WIN32)
#include "larp/gpu/host_removal.h"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)

using namespace larp;
namespace gp = larp::gpu;
namespace ho = larp::gpu::host;

namespace {

struct Mix {
  u64 s;
  u64 next() {
    u64 z = (s += 0x9e37'79b9'7f4a'7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58'476d'1ce4'e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d0'49bb'1331'11ebull;
    return z ^ (z >> 31);
  }
  u32 below(u32 n) { return static_cast<u32>(next() % n); }
};

std::mutex g_mu;
std::string g_said;
bool g_dred_on = false;
u32 g_heap_fail = 0;
usize g_next_heap = 1;
u32 g_salt = 0;
i32 g_code = 0;
struct Dred {
  std::optional<D3D12_DRED_PAGE_FAULT_OUTPUT1> fault;  // none: Err
  std::optional<D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT> crumbs;
};
std::optional<Dred> g_dred;
struct Run {
  std::vector<gp::list::Note> notes;
  std::set<std::string, std::less<>> pipelines;
};
std::vector<Run> g_runs;
struct Stored {
  bool size_fails, size_zero, read_fails;
  i32 id, severity;
  std::string bytes;
  usize extra;
};
std::vector<Stored> g_stored;
struct Failed {};

void say(const std::string& line) {
  const std::lock_guard lock(g_mu);
  g_said += line;
  g_said += '\n';
}
std::string take_out() {
  const std::lock_guard lock(g_mu);
  return std::exchange(g_said, {});
}
u32 fnv(std::string_view bytes) {
  u32 h = 0x811c'9dc5u;
  for (const char b : bytes) {
    h ^= static_cast<u8>(b);
    h *= 0x0100'0193u;
  }
  return h;
}
usize id(const void* p) { return reinterpret_cast<usize>(p); }
template <class T>
T* obj(usize v) {
  return reinterpret_cast<T*>(v);
}
std::string err_text() { return ho::error_text(ho::error_from_hresult(g_code)); }
std::string res_name(const ID3D12Resource* r) { return r == nullptr ? std::string("none") : std::format("r{}", id(r)); }
template <usize N>
std::string debug_u32s(const std::array<u32, N>& v) {
  std::string out = "[";
  for (usize i = 0; i < N; ++i) out += std::format("{}{}", i > 0 ? ", " : "", v[i]);
  return out + "]";
}

constexpr usize kRunBase = 1000;

ho::RemovalCalls stand_calls() {
  ho::RemovalCalls k;
  k.has_dred = [](ID3D12Device*) {
    say(std::format("dred {}", g_dred.has_value() ? 1 : 0));
    return g_dred.has_value();
  };
  k.page_fault = [](ID3D12Device*) -> std::optional<D3D12_DRED_PAGE_FAULT_OUTPUT1> {
    say("dred page fault");
    return g_dred->fault;
  };
  k.breadcrumbs = [](ID3D12Device*) -> std::expected<D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT, ho::WinError> {
    say("dred breadcrumbs");
    if (!g_dred->crumbs.has_value()) return std::unexpected(ho::error_from_hresult(g_code));
    return *g_dred->crumbs;
  };
  k.dred_on = [] { return g_dred_on; };
  k.numeric_dred = [] { return false; };
  k.shadow_near = [](u64 va) {
    say(std::format("shadow near {:#x}", va));
    return std::format("; near copy of {:x}", va);
  };
  k.near_heaps = [](u64 va) {
    say(std::format("near heaps {:#x}", va));
    return va % 3 == 0 ? std::format("; in heap at {:#x}", va & 0xffff) : std::string();
  };
  k.lists_of = [](const gp::list::HostList& l) {
    return ho::DredLists{obj<ID3D12GraphicsCommandList>(100 + id(&l) - kRunBase)};
  };
  k.notes_of = [](const gp::list::HostList& l) { return g_runs[id(&l) - kRunBase].notes; };
  k.pipelines_of = [](const gp::list::HostList& l) { return g_runs[id(&l) - kRunBase].pipelines; };
  k.stored = [](void*) -> u64 {
    say(std::format("messages {}", g_stored.size()));
    return g_stored.size();
  };
  k.get_message = [](void*, u64 i, D3D12_MESSAGE* message, usize* size) -> i32 {
    const Stored& s = g_stored[i];
    const usize full = sizeof(D3D12_MESSAGE) + s.bytes.size();
    if (message == nullptr) {
      say(std::format("message {} size", i));
      if (s.size_fails) return g_code;
      *size = s.size_zero ? 0 : full + s.extra;
      return 0;
    }
    say(std::format("message {} read {}", i, *size));
    if (s.read_fails) return g_code;
    char* text = reinterpret_cast<char*>(message) + sizeof(D3D12_MESSAGE);
    std::memcpy(text, s.bytes.data(), s.bytes.size());
    D3D12_MESSAGE m{};
    m.Category = static_cast<D3D12_MESSAGE_CATEGORY>(0);
    m.Severity = static_cast<D3D12_MESSAGE_SEVERITY>(s.severity);
    m.ID = static_cast<D3D12_MESSAGE_ID>(s.id);
    m.pDescription = text;
    m.DescriptionByteLength = s.bytes.size();
    *message = m;
    return 0;
  };
  k.clear_messages = [](void*) { say("messages cleared"); };
  k.warn = [](std::string_view text) { say(std::format("warn {} {:08x}", text.size(), fnv(text))); };
  k.create_heap = [](ID3D12Device*, D3D12_DESCRIPTOR_HEAP_TYPE type, u32 count) -> std::expected<void*, ho::WinError> {
    u32 v;
    {
      const std::lock_guard lock(g_mu);
      v = g_heap_fail;
      g_heap_fail = v >> 1;
    }
    const bool fails = (v & 1) == 1;
    say(std::format("create heap {} {} 0 0 {}", static_cast<i32>(type), count, fails ? "fails" : "ok"));
    if (fails) return std::unexpected(ho::error_from_hresult(g_code));
    usize heap;
    {
      const std::lock_guard lock(g_mu);
      heap = g_next_heap++;
    }
    return obj<void>(heap);
  };
  k.heap_start = [](void* heap) -> usize { return id(heap) * 0x10000; };
  k.release_heap = [](void* heap) { say(std::format("release heap {}", id(heap))); };
  k.create_rtv = [](ID3D12Device*, ID3D12Resource* resource, const D3D12_RENDER_TARGET_VIEW_DESC* desc, usize handle) {
    std::string d = "none";
    if (desc != nullptr) {
      const auto& a = desc->Texture2DArray;
      d = std::format("{} {} [{}, {}, {}, {}]", static_cast<u32>(desc->Format), static_cast<u32>(desc->ViewDimension),
                      a.MipSlice, a.FirstArraySlice, a.ArraySize, a.PlaneSlice);
    }
    say(std::format("rtv {} {} at {:#x}", res_name(resource), d, handle));
  };
  k.create_dsv = [](ID3D12Device*, ID3D12Resource* resource, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc, usize handle) {
    std::string d = "none";
    if (desc != nullptr) {
      const auto& a = desc->Texture2DArray;
      d = std::format("{} {} {} [{}, {}, {}]", static_cast<u32>(desc->Format), static_cast<u32>(desc->ViewDimension),
                      static_cast<u32>(desc->Flags), a.MipSlice, a.FirstArraySlice, a.ArraySize);
    }
    say(std::format("dsv {} {} at {:#x}", res_name(resource), d, handle));
  };
  k.in_texture = [](ID3D12Resource* texture, const std::array<u32, 10>& words, usize at, bool unordered) {
    std::string b;
    for (const u32 x : words)
      for (int i = 0; i < 4; ++i) b += static_cast<char>((x >> (8 * i)) & 0xff);
    const u32 h = fnv(b) ^ g_salt ^ static_cast<u32>(id(texture));
    const bool yes = h % 3 != 0;
    say(std::format("in_texture r{} {} {} {} -> {}", id(texture), debug_u32s(words), at, unordered ? 1 : 0,
                    yes ? 1 : 0));
    return yes;
  };
  k.fail = [](std::string what) {
    say("fail " + what);
    throw Failed{};
  };
  return k;
}

constexpr const char* kNotes[5] = {"draw prog 12", "dispatch \"cs\" {mem 0x10}", "copy", "clear\nview",
                                   "marker \xc3\xa4"};
constexpr const char* kPipes[5] = {"ps 1a2b", "cs \"x\"", "vs\t2", "mesh \xf0\x9f\x98\x80", ""};
constexpr i32 kOps[11] = {0, 0, 15, 6, 3, 4, 7, 15, 0, 1, 2};
constexpr u8 kBytes[20] = {'a',  'Z',  0,    0x0a, 0xc3, 0xa4, 0xe2, 0x82, 0xac, 0xf0,
                           0x9f, 0x98, 0x80, 0xff, 0x80, 0xed, 0xa0, 0xf4, 0x90, 0x1b};
constexpr u32 kCodes[3] = {0x8007'0057, 0x887a'0004, 0x8000'4005};

// The UTF-16 of name `i` (9: an unpaired surrogate), NUL-ended.
std::vector<wchar_t> wide(u32 i) {
  static const wchar_t* const names[9] = {L"tex",        L"a\"b\\c",  L"tab\there",
                                          L"nul",        L"\033esc",  L"\177del",
                                          L"wärme", L"\U0001F600 smile", L""};
  if (i < 9) {
    const wchar_t* n = names[i];
    return std::vector<wchar_t>(n, n + std::wcslen(n) + 1);
  }
  return {L'a', static_cast<wchar_t>(0xd800), L'b', 0};
}

// What the DRED outputs point at, kept for the case.
struct Keep {
  std::vector<std::unique_ptr<std::vector<wchar_t>>> names;
  std::vector<std::unique_ptr<D3D12_DRED_ALLOCATION_NODE1>> allocs;
  std::vector<std::unique_ptr<u32>> values;
  std::vector<std::unique_ptr<std::vector<D3D12_AUTO_BREADCRUMB_OP>>> histories;
  std::vector<std::unique_ptr<D3D12_AUTO_BREADCRUMB_NODE>> crumbs;
};

const D3D12_DRED_ALLOCATION_NODE1* chain(Mix& m, Keep& keep) {
  const u32 n = m.below(11);
  std::vector<std::pair<const wchar_t*, i32>> nodes;
  for (u32 i = 0; i < n; ++i) {
    const u32 k = m.below(12);
    const wchar_t* name = nullptr;
    if (k < 10) {
      keep.names.push_back(std::make_unique<std::vector<wchar_t>>(wide(k)));
      name = keep.names.back()->data();
    }
    const i32 t = static_cast<i32>(m.below(30)) - 2;
    nodes.emplace_back(name, t);
  }
  const D3D12_DRED_ALLOCATION_NODE1* next = nullptr;
  for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
    auto b = std::make_unique<D3D12_DRED_ALLOCATION_NODE1>();
    b->ObjectNameW = it->first;
    b->AllocationType = static_cast<D3D12_DRED_ALLOCATION_TYPE>(it->second);
    b->pNext = next;
    next = b.get();
    keep.allocs.push_back(std::move(b));
  }
  return next;
}

std::string views_ops(Mix& m, const ho::Host& host) {
  std::string o;
  const u32 ops = m.below(4);
  for (u32 i = 0; i < ops; ++i) {
    const u32 k = m.below(3);
    std::string r;
    bool failed = false;
    try {
      if (k == 0) {
        const u32 slot = m.below(12);
        ID3D12Resource* resource = nullptr;
        if (m.below(4) != 0) {
          const usize rr = m.below(5) + 1;
          resource = obj<ID3D12Resource>(rr);
        }
        std::optional<D3D12_RENDER_TARGET_VIEW_DESC> desc;
        if (m.below(3) != 0) {
          const u32 format = m.below(120);
          const u32 dim = m.below(9);
          const u32 a = m.below(4);
          const u32 b = m.below(8);
          const u32 cc = m.below(8);
          const u32 d = m.below(2);
          D3D12_RENDER_TARGET_VIEW_DESC v{};
          v.Format = static_cast<DXGI_FORMAT>(format);
          v.ViewDimension = static_cast<D3D12_RTV_DIMENSION>(dim);
          v.Texture2DArray = {a, b, cc, d};
          desc = v;
        }
        const usize h = ho::rtv(host, slot, resource, desc ? &*desc : nullptr);
        r = std::format("rtv {} -> {:#x}", slot, h);
      } else if (k == 1) {
        const usize rr = m.below(5) + 1;
        ID3D12Resource* resource = obj<ID3D12Resource>(rr);
        std::optional<D3D12_DEPTH_STENCIL_VIEW_DESC> desc;
        if (m.below(3) != 0) {
          const u32 format = m.below(120);
          const u32 dim = m.below(6);
          const u32 flags = m.below(4);
          const u32 a = m.below(4);
          const u32 b = m.below(8);
          const u32 cc = m.below(8);
          D3D12_DEPTH_STENCIL_VIEW_DESC v{};
          v.Format = static_cast<DXGI_FORMAT>(format);
          v.ViewDimension = static_cast<D3D12_DSV_DIMENSION>(dim);
          v.Flags = static_cast<D3D12_DSV_FLAGS>(flags);
          v.Texture2DArray = {a, b, cc};
          desc = v;
        }
        const usize h = ho::dsv(host, resource, desc ? &*desc : nullptr);
        r = std::format("dsv -> {:#x}", h);
      } else {
        const auto [a, b] = ho::target_views(host);
        r = std::format("views {:#x} {:#x}", a, b);
      }
    } catch (const Failed&) {
      failed = true;
    }
    o += take_out();
    o += failed ? std::string("failed\n") : r + "\n";
  }
  return o;
}

std::string one_case(Mix& m, ho::Host& host, u64 c) {
  std::string out = std::format("c{}:\n", c);
  g_dred_on = m.below(2) == 1;
  g_code = static_cast<i32>(kCodes[m.below(3)]);
  // The faulting address.
  const u32 kind = m.below(6);
  u64 raw = 0;
  if (kind == 1) {
    raw = 0x0000'8000'0000'0000ull | (m.next() & 0x7fff'ffff'f000ull);
  } else if (kind > 1) {
    const u64 a = m.next() & 0x0000'7fff'ffff'f000ull;
    const u64 b = m.below(0x1000);
    raw = a | b;
  }
  const u64 va = (raw >> 47) == 1 ? raw | 0xffff'0000'0000'0000ull : raw;
  // The lists.
  const u32 nruns = m.below(4);
  g_runs.clear();
  for (u32 i = 0; i < nruns; ++i) {
    Run run;
    const u32 nn = m.below(6);
    for (u32 j = 0; j < nn; ++j) {
      const u32 t = m.below(5);
      std::optional<std::pair<u64, u64>> r;
      if (m.below(3) != 0) {
        const u64 back = m.below(0x2000);
        const u64 bytes = u64{m.below(0x1000)} + 1;
        r = std::pair<u64, u64>{va >= back ? va - back : 0, bytes};
      }
      run.notes.emplace_back(kNotes[t], r);
    }
    const u32 np = m.below(4);
    for (u32 j = 0; j < np; ++j) {
      const u32 p = m.below(5);
      run.pipelines.insert(kPipes[p]);
    }
    g_runs.push_back(std::move(run));
  }
  // The device-removed data.
  Keep keep;
  g_dred.reset();
  if (m.below(5) != 0) {
    Dred d;
    if (m.below(6) != 0) {
      D3D12_DRED_PAGE_FAULT_OUTPUT1 f{};
      f.PageFaultVA = raw;
      f.pHeadExistingAllocationNode = chain(m, keep);
      f.pHeadRecentFreedAllocationNode = chain(m, keep);
      d.fault = f;
    }
    if (m.below(5) != 0) {
      const u32 n = m.below(5);
      struct Node {
        usize list;
        u32 count;
        const u32* last;
        const D3D12_AUTO_BREADCRUMB_OP* history;
      };
      std::vector<Node> nodes;
      for (u32 i = 0; i < n; ++i) {
        const u32 l = m.below(4);
        usize list = 0;
        if (l == 0) {
          list = 0;
        } else if (l == 1 || nruns == 0) {
          list = 999;
        } else {
          const u32 k = m.below(nruns);
          list = 100 + k;
        }
        const u32 count = m.below(20);
        const u32* last = nullptr;
        if (m.below(5) != 0) {
          keep.values.push_back(std::make_unique<u32>(m.below(count + 2)));
          last = keep.values.back().get();
        }
        const D3D12_AUTO_BREADCRUMB_OP* history = nullptr;
        if (m.below(6) != 0) {
          auto h = std::make_unique<std::vector<D3D12_AUTO_BREADCRUMB_OP>>();
          for (u32 j = 0; j < count; ++j) {
            const u32 o = m.below(11);
            h->push_back(static_cast<D3D12_AUTO_BREADCRUMB_OP>(kOps[o]));
          }
          history = h->data();
          keep.histories.push_back(std::move(h));
        }
        nodes.push_back({list, count, last, history});
      }
      const D3D12_AUTO_BREADCRUMB_NODE* next = nullptr;
      for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
        auto b = std::make_unique<D3D12_AUTO_BREADCRUMB_NODE>();
        b->pCommandList = obj<ID3D12GraphicsCommandList>(it->list);
        b->BreadcrumbCount = it->count;
        b->pLastBreadcrumbValue = it->last;
        b->pCommandHistory = it->history;
        b->pNext = next;
        next = b.get();
        keep.crumbs.push_back(std::move(b));
      }
      D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT o{};
      o.pHeadAutoBreadcrumbNode = next;
      d.crumbs = o;
    }
    g_dred = d;
  }
  // The debug layer's queue.
  g_stored.clear();
  host.messages = nullptr;
  if (m.below(3) != 0) {
    const u32 n = m.below(5);
    for (u32 i = 0; i < n; ++i) {
      Stored s{};
      s.size_fails = m.below(8) == 0;
      s.size_zero = m.below(8) == 0;
      s.read_fails = m.below(8) == 0;
      s.id = static_cast<i32>(m.below(1000));
      s.severity = static_cast<i32>(m.below(5));
      const u32 len = m.below(40);
      for (u32 j = 0; j < len; ++j) {
        const u32 b = m.below(20);
        s.bytes += static_cast<char>(kBytes[b]);
      }
      s.extra = m.below(9);
      g_stored.push_back(std::move(s));
    }
    host.messages = obj<void>(2);
  }
  constexpr u32 sizes[3] = {32, 64, 4096};
  host.rtv_size = sizes[m.below(3)];
  std::vector<const gp::list::HostList*> runs;
  for (u32 i = 0; i < nruns; ++i) runs.push_back(reinterpret_cast<const gp::list::HostList*>(kRunBase + i));
  out += std::format("dred_on {} va {:#x} runs {} rtv_size {}\n", g_dred_on ? 1 : 0, raw, nruns, host.rtv_size);
  const std::string text = ho::removal_data(host, runs);
  out += take_out();
  out += std::format("removal {}\n", text);
  const std::optional<std::string> first = ho::log_messages(host);
  out += take_out();
  out += first.has_value() ? std::format("first {} {:08x}\n", first->size(), fnv(*first)) : std::string("first none\n");
  // The target views, on a thread of their own.
  g_heap_fail = m.below(2) == 0 ? m.below(4) : 0;
  g_salt = static_cast<u32>(m.next());
  std::string views_out;
  std::thread t([&] { views_out = views_ops(m, host); });
  t.join();
  out += views_out;
  out += take_out();
  return out;
}

int cases(u64 n) {
  const ho::RemovalCalls saved = ho::removal_calls();
  ho::set_removal_calls(stand_calls());
  std::string out;
  {
    ho::Host host;
    host.device = obj<ID3D12Device>(1);
    Mix m{0x4057'018aull};
    for (u64 c = 0; c < n; ++c) out += one_case(m, host, c);
    // Not ours to let go: the stand-in objects are numbers.
    host.device = nullptr;
    host.messages = nullptr;
  }
  ho::set_removal_calls(saved);
  std::fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

}  // namespace

int gpu_host_removal_run(int argc, char** argv) {
  if (argc < 3 || std::strcmp(argv[1], "gpu-host-removal") != 0) return -1;
  return cases(std::strtoull(argv[2], nullptr, 10));
}

#else

int gpu_host_removal_run(int, char**) { return -1; }

#endif
