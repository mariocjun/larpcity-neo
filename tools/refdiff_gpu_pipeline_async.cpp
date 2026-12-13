// refdiff gpu-pipeline-async <n>: patch upstream-open/0208 (async pipelines) in make.rs's `ready`
// (pipeline_make_win.cpp: detail::ready_with, should_skip_wait_in_play, note_gameplay_frames,
// note_non_gameplay_window, world_loaded, async_pipelines_asked) against the Rust's lines (gpu-mods-a's harness,
// src/gpu_pipeline_async.rs: `ready` to `pipeline_wait_budget` and GAMEPLAY_FRAMES to `should_skip_wait_in_play`
// verbatim from the patched release). Both sides run the same stand-ins: the environment (LARP_ASYNC_PIPELINES,
// LARP_PIPELINE_WAIT_MS, LARP_QUAD_VARIANT_WAIT, said " -" unset or " w<i>"), read once per case; waits_for_all
// (" wa<b>"); the frame; `start` (" st"); created's notes (" nq", " nd"); and the four waits (" wb<ms>", " wf",
// " w", " wl"), each making the pipeline as one that cannot be made ("+") as the case chose. A case: 1-4 pipelines
// (" k<compute><bake><quad>"), then 1-30 operations: frames of play (" g<n>"), a second not of play (" n"), the
// render phases built or not (" p<b>"), the next frame (" f"), world_loaded (" l<b>"), should_skip_wait_in_play on
// four bools (" s<bbbb>=<b>"), and asks (" a<i><make><make>" then " =<set><host><dropped_once>").
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "larp/gpu/pipeline.h"
#include "larp/gpu/pipeline_parts.h"

using namespace larp;
using larp::gpu::pipeline::Shader;
using larp::gpu::pipeline::Shaders;
namespace make = larp::gpu::pipeline::make;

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

Mix g_mix{0};
u32 r(u32 n) { return g_mix.below(n); }

std::string g_said;
std::map<std::string, std::string, std::less<>> g_env;
u64 g_frame = 0;
bool g_waits_all = true;
std::deque<bool> g_makes;

constexpr std::string_view kAsyncWords[] = {
    "",    "1",  " 1 ", "true", "TRUE", "Yes",  "on",  " On\t", "0",
    "off", "no", "2",   "yes!", "\xC2\xA0" "on\xE3\x80\x80", "tru", "1\r\n", "ON ", "y",
};
constexpr std::string_view kBudgetWords[] = {"0", "100", " 250 ", "x", "+5", "", "4294967296"};
constexpr std::string_view kQuadWords[] = {"1", " 1", "0", "on"};

template <usize N>
void env(std::string_view name, const std::string_view (&words)[N], u32 unset_in) {
  if (r(unset_in) != 0) {
    g_said += " -";
    return;
  }
  const u32 i = r(N);
  g_said += std::format(" w{}", i);
  g_env[std::string(name)] = std::string(words[i]);
}

std::optional<std::string_view> var(std::string_view name) {
  const auto it = g_env.find(name);
  if (it == g_env.end()) return std::nullopt;
  return std::string_view(it->second);
}

// The case's switches, read once (the Rust's OnceLocks, forgotten at each case).
struct Switches {
  std::optional<std::optional<std::chrono::milliseconds>> budget;
  std::optional<bool> quad_waits, async_on;
};
Switches g_switches;

void made_if_chosen(const std::shared_ptr<make::Pending>& p) {
  bool makes = false;
  if (!g_makes.empty()) {
    makes = g_makes.front();
    g_makes.pop_front();
  }
  if (makes) {
    (void)p->made.set(nullptr);
    g_said += "+";
  }
}

struct FakeCalls {
  u64 frame() const { return g_frame; }
  void note_quad(const std::string&) const { g_said += " nq"; }
  void note_drawn(const std::string&) const { g_said += " nd"; }
  void start(const std::shared_ptr<make::Pending>&) const { g_said += " st"; }
  std::optional<std::chrono::milliseconds> wait_budget() const {
    if (!g_switches.budget) g_switches.budget = make::detail::parse_wait_budget(var("LARP_PIPELINE_WAIT_MS"));
    return *g_switches.budget;
  }
  bool quad_variant_waits() const {
    if (!g_switches.quad_waits) g_switches.quad_waits = var("LARP_QUAD_VARIANT_WAIT") == std::optional<std::string_view>("1");
    return *g_switches.quad_waits;
  }
  // Compare the reference's one-miss behavior with the unchanged fixture.
  make::detail::MissPolicy miss_policy() const {
    if (!g_switches.async_on) g_switches.async_on = make::detail::async_pipelines_asked(var("LARP_ASYNC_PIPELINES"));
    return *g_switches.async_on ? make::detail::MissPolicy::Worker : make::detail::MissPolicy::Once;
  }
  bool profile_wait() const { return false; }
  bool waits_for_all() const { return g_waits_all; }
  void wait_budgeted(const std::shared_ptr<make::Pending>& p, u64, std::chrono::milliseconds budget) const {
    g_said += std::format(" wb{}", budget.count());
    made_if_chosen(p);
  }
  void wait_for(const std::shared_ptr<make::Pending>& p, u64) const {
    g_said += " wf";
    made_if_chosen(p);
  }
  void wait(const std::shared_ptr<make::Pending>& p, u64) const {
    g_said += " w";
    made_if_chosen(p);
  }
  void wait_lasting(const std::shared_ptr<make::Pending>& p, u64) const {
    g_said += " wl";
    made_if_chosen(p);
  }
};

struct Kind {
  bool computes, bake, quad;
};

std::shared_ptr<Shader> shader(std::string_view stage, std::string hash) {
  return std::make_shared<Shader>(stage, std::move(hash), std::vector<u8>{});
}

void one_case() {
  g_env.clear();
  g_switches = Switches{};
  make::detail::set_phases_done(false);
  make::detail::forget_world_frames();
  g_said += " e";
  env("LARP_ASYNC_PIPELINES", kAsyncWords, 2);
  env("LARP_PIPELINE_WAIT_MS", kBudgetWords, 4);
  env("LARP_QUAD_VARIANT_WAIT", kQuadWords, 5);
  g_waits_all = r(6) != 0;
  g_frame = r(1000);
  g_said += std::format(" wa{}", g_waits_all ? 1 : 0);
  std::vector<std::shared_ptr<make::Pending>> ps;
  std::vector<Kind> kinds;
  const u32 count = 1 + r(4);
  for (u32 i = 0; i < count; ++i) {
    const u32 kind = r(6);
    std::optional<usize> graphics;
    for (usize j = kinds.size(); j-- > 0;)
      if (!kinds[j].computes && !kinds[j].quad) {
        graphics = j;
        break;
      }
    Kind k{false, false, false};
    std::shared_ptr<make::Pending> p;
    if (kind == 3) {
      k = {false, true, false};
      p = std::make_shared<make::Pending>(
          Shaders{shader("vertex", "1111111111111111"), shader("pixel", "c0a7fe77b1862e10")}, nullptr);
    } else if (kind == 4) {
      k = {true, false, false};
      p = std::make_shared<make::Pending>(Shaders{shader("compute", "3333333333333333")}, nullptr);
    } else if (kind == 5 && graphics) {
      k = {false, kinds[*graphics].bake, true};
      p = make::Pending::quad_of(ps[*graphics]);
    } else {
      p = std::make_shared<make::Pending>(
          Shaders{shader("vertex", "1111111111111111"), shader("pixel", "2222222222222222")}, nullptr);
    }
    g_said += std::format(" k{}{}{}", k.computes ? 1 : 0, k.bake ? 1 : 0, k.quad ? 1 : 0);
    ps.push_back(std::move(p));
    kinds.push_back(k);
  }
  g_said += " |";
  const u32 ops = 1 + r(30);
  for (u32 o = 0; o < ops; ++o) {
    switch (r(12)) {
      case 0: {
        u64 f = 0;
        switch (r(5)) {
          case 0: f = r(200); break;
          case 1: f = 60; break;
          case 2: f = 120; break;
          case 3: f = 0; break;
          default: f = r(2000); break;
        }
        g_said += std::format(" g{}", f);
        make::note_gameplay_frames(f);
        break;
      }
      case 1:
        g_said += " n";
        make::note_non_gameplay_window();
        break;
      case 2: {
        const bool b = r(5) != 0;
        g_said += std::format(" p{}", b ? 1 : 0);
        make::detail::set_phases_done(b);
        break;
      }
      case 3:
        g_said += " f";
        ++g_frame;
        break;
      case 8:
        g_said += std::format(" l{}", make::world_loaded() ? 1 : 0);
        break;
      case 9: {
        bool b[4];
        for (bool& x : b) x = r(2) == 0;
        const bool s = make::detail::should_skip_wait_in_play(
            b[0], b[1], b[2], b[3] ? make::detail::MissPolicy::Worker : make::detail::MissPolicy::Once);
        g_said += std::format(" s{}{}{}{}={}", b[0] ? 1 : 0, b[1] ? 1 : 0, b[2] ? 1 : 0, b[3] ? 1 : 0, s ? 1 : 0);
        break;
      }
      default: {
        const usize i = r(static_cast<u32>(ps.size()));
        const bool m0 = r(3) == 0;
        const bool m1 = r(3) == 0;
        g_makes = {m0, m1};
        g_said += std::format(" a{}{}{}", i, m0 ? 1 : 0, m1 ? 1 : 0);
        const auto& p = ps[i];
        const bool host = make::detail::ready_with(p, FakeCalls{}) != nullptr;
        g_makes.clear();
        g_said += std::format(" ={}{}{}", p->made.get() != nullptr ? 1 : 0, host ? 1 : 0,
                              p->dropped_once.load() ? 1 : 0);
        break;
      }
    }
  }
}

}  // namespace

int gpu_pipeline_async_run(int argc, char** argv) {
  if (argc < 2 || std::string(argv[1]) != "gpu-pipeline-async") return -1;
  const u64 n = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 30000;
  g_mix = Mix{0x0208'a5c0};
  for (u64 c = 0; c < n; ++c) {
    g_said.clear();
    one_case();
    std::printf("%llu:%s\n", static_cast<unsigned long long>(c), g_said.c_str());
  }
  make::detail::set_phases_done(false);
  make::detail::forget_world_frames();
  return 0;
}
