// host.rs's reads and writes of title memory (host_memory.cpp) on stand-ins: the hook tables filled with others'
// entries kept, a copy into title memory refused / left alone / put back, write_mapped's fallback by pieces, the
// reader of a stale read, for_pieces. The Rust has no tests here. Every test puts back what it changed.
#include "larp/gpu/host_memory.h"

#include <array>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "larp/gpu/draw.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/texevents.h"

using namespace larp;
namespace ho = larp::gpu::host;
namespace sh = larp::gpu::shadow;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

std::vector<std::string> g_said;
usize g_bad_from = 0, g_bad_to = 0;  // [from, to): not readable / not writable
bool g_holds = false, g_taken = false, g_committed = true;
std::string g_reader;

bool bad(usize at, usize n) { return at < g_bad_to && at + n > g_bad_from; }
bool st_read(const u8* src, u8* dst, usize len) {
  g_said.push_back("read");
  if (bad(reinterpret_cast<usize>(src), len) || bad(reinterpret_cast<usize>(dst), len)) return false;
  std::memmove(dst, src, len);
  return true;
}
i32 st_write(u8* at, const u8* from, usize len) {
  g_said.push_back("write");
  if (bad(reinterpret_cast<usize>(at), len)) return static_cast<i32>(0xC000'0005u);
  std::memmove(at, from, len);
  return 0;
}

struct Saved {
  sh::LookupHooks lookup = sh::lookup_hooks();
  sh::CopyHooks copy = sh::copy_hooks();
  gpu::draw::DrawHooks draw = gpu::draw::draw_hooks();
  gpu::heapfeed::HeapfeedHooks feed = gpu::heapfeed::heapfeed_hooks();
  gpu::queue::QueueHooks queue = gpu::queue::queue_hooks();
  gpu::texevents::TexeventsHooks tex = gpu::texevents::texevents_hooks();
  ~Saved() {
    sh::set_lookup_hooks(lookup);
    sh::set_copy_hooks(copy);
    gpu::draw::set_draw_hooks(draw);
    gpu::heapfeed::set_heapfeed_hooks(feed);
    gpu::queue::set_queue_hooks(queue);
    gpu::texevents::set_texevents_hooks(tex);
    ho::set_memory_calls(ho::MemoryCalls{});
  }
};

void stand_in(bool wine) {
  g_said.clear();
  g_bad_from = g_bad_to = 0;
  g_holds = g_taken = false;
  g_committed = true;
  g_reader.clear();
  ho::MemoryCalls c;
  c.read_process = st_read;
  c.write_virtual = st_write;
  c.query = [](const u8*, ho::MemoryInfo* out) {
    *out = ho::MemoryInfo{};
    return false;
  };
  c.wait = [](void*, u32 ms) -> u32 {
    g_said.push_back(ms == ho::kInfinite ? "wait" : "wait?");
    return 0;
  };
  c.on_wine = wine ? +[] { return true; } : +[] { return false; };
  c.touches_taken = [](usize, usize) { return g_taken; };
  c.stale_read = [](usize, usize, const std::source_location& from) { g_reader = from.file_name(); };
  c.layer_writes = [](usize, usize) { g_said.push_back("layer"); };
  c.race = [](usize kind, const std::string& what) { g_said.push_back(std::to_string(kind) + " " + what); };
  c.pieces_holds = [](u64, u64) { return g_holds; };
  c.pieces_refused_title_copy = [](u64, u64) { g_said.push_back("refused"); };
  c.watch_writing = [](usize, usize) { g_said.push_back("writing"); };
  c.watch_written = [](usize, usize) { g_said.push_back("written"); };
  c.texture_committed = [](const u8*, usize) { return g_committed; };
  c.stall_doing = [](u32 what, u64) { g_said.push_back(what == ho::kDoingCardWait ? "doing" : "doing?"); };
  c.stall_done = [] { g_said.push_back("done"); };
  ho::set_memory_calls(c);
}

u64 now_stub() { return 5; }

}  // namespace

TEST(gpu_host_memory_hooks_keep_others) {
  Saved saved;
  {
    auto l = sh::lookup_hooks();
    l.now_ms = now_stub;
    sh::set_lookup_hooks(l);
  }
  {
    auto q = gpu::queue::queue_hooks();
    q.host_read_into = nullptr;
    gpu::queue::set_queue_hooks(q);
  }
  ho::fill_memory_hooks();
  CK(sh::lookup_hooks().now_ms == now_stub);
  CK(sh::lookup_hooks().read_title != nullptr);
  CK(sh::copy_hooks().read_into != nullptr && sh::copy_hooks().copy_mapped != nullptr &&
     sh::copy_hooks().write_mapped != nullptr);
  CK(gpu::draw::draw_hooks().host_read_title != nullptr && gpu::draw::draw_hooks().host_read_into != nullptr);
  CK(gpu::heapfeed::heapfeed_hooks().host_read_title != nullptr);
  CK(gpu::queue::queue_hooks().host_read_into != nullptr);
  CK(gpu::texevents::texevents_hooks().host_read_title != nullptr &&
     gpu::texevents::texevents_hooks().host_copy_mapped != nullptr);
  // Through a hook, on stand-ins: a read of 16 bytes.
  stand_in(false);
  std::array<u8, 16> from{}, into{};
  from[3] = 7;
  CK(sh::lookup_hooks().read_title(reinterpret_cast<u64>(from.data()), into));
  CK(into[3] == 7);
}

TEST(gpu_host_memory_copy_into_title) {
  Saved saved;
  std::array<u8, 8192> title{}, host{};
  host.fill(5);
  // To or from a piece's address: refused, nothing else.
  stand_in(false);
  g_holds = true;
  ho::copy_mapped(title.data(), host.data(), 64, true);
  CK(g_said == std::vector<std::string>{"refused"});
  CK(title[0] == 0);
  // Not all there, not committed: left as the kernel left it; the watch told at the end.
  stand_in(false);
  g_bad_from = reinterpret_cast<usize>(title.data()) + 4096;
  g_bad_to = g_bad_from + 1;
  g_committed = false;
  ho::copy_mapped(title.data(), host.data(), 8192, true);
  CK(g_said == (std::vector<std::string>{"layer", "writing", "read", "written"}));
  CK(title[0] == 0);
  // Committed: by pieces (4 KiB in the failing 64 KiB), the page that fails zeros.
  stand_in(false);
  title.fill(9);
  g_bad_from = reinterpret_cast<usize>(host.data()) + 4096 + 10;
  g_bad_to = g_bad_from + 1;
  ho::copy_mapped(title.data(), host.data(), 8192, true);
  CK(g_said.back() == "written");
  CK(title[0] == 5 && title[4096 + 10] == 0);
}

TEST(gpu_host_memory_write_mapped_by_pieces) {
  Saved saved;
  alignas(4096) static std::array<u8, 3 * 4096> title{};
  std::array<u8, 3 * 4096> host{};
  host.fill(1);
  stand_in(false);
  g_bad_from = reinterpret_cast<usize>(title.data()) + 4096;
  g_bad_to = g_bad_from + 4096;
  ho::write_mapped(title.data(), host.data(), title.size());
  CK(title[0] == 1 && title[4096] == 0 && title[8192] == 1);
  usize races = 0;
  for (const auto& s : g_said) races += s.starts_with("7 our write into title memory at 0x") ? 1 : 0;
  CK(races == 1);
  // Under Wine: the write is a read into title memory.
  stand_in(true);
  ho::write_mapped(title.data(), host.data(), 16);
  CK(g_said == std::vector<std::string>{"read"});
  // wait_card: noted as a card wait around an endless wait.
  stand_in(false);
  CK(ho::wait_card(nullptr, "test") == 0);
  CK(g_said == (std::vector<std::string>{"doing", "wait", "done"}));
  g_said.clear();
  auto calls = ho::memory_calls();
  calls.wait = [](void*, u32) { return ~u32{0}; };
  ho::set_memory_calls(calls);
  CK(ho::wait_card(nullptr, "failed") == ~u32{0});
  CK(g_said == (std::vector<std::string>{"doing", "done"}));
}

TEST(gpu_host_memory_reader_and_pieces) {
  Saved saved;
  stand_in(false);
  g_taken = true;
  std::array<u8, 4> from{1, 2, 3, 4}, into{};
  CK(ho::read_into(from.data(), into));
  CK(g_reader.find("host_memory_test") != std::string::npos);
  CK(into[2] == 3);
  std::vector<std::pair<usize, usize>> cuts;
  ho::for_pieces(100, 300, 128, [&](usize at, usize n) { cuts.emplace_back(at, n); });
  CK(cuts == (std::vector<std::pair<usize, usize>>{{100, 28}, {128, 128}, {256, 128}, {384, 16}}));
  cuts.clear();
  ho::for_pieces(100, 0, 128, [&](usize at, usize n) { cuts.emplace_back(at, n); });
  CK(cuts.empty());
}
