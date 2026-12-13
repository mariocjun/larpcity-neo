// Port of larp-gpu pipeline/make.rs.
//
// Translating a shader and the host driver's compile take from milliseconds
// to seconds each, and the title draws with any of its 84,000 pipelines with
// no word before: made at the first draw, each held the title's thread for
// its making. So every pipeline is queued for the workers at its creation,
// and those an earlier run listed at the first creation.
//
// Kept alive, each of the 95,000 held its own cache of the driver's code in
// the host's memory for the whole run, for the few thousand a session draws
// with: a graphics pipeline nothing has asked for is made only for its blob
// and released. Compute pipelines are the slowest to make again from a blob,
// and a dispatch dropped meanwhile loses what later passes and frames read:
// they are kept; so are the graphics pipelines draws asked for in earlier
// runs and the quad mask variants (while the Windows commit headroom holds).
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "larp/gpu/pipeline_neighbors.h"
#include "larp/gpu/pipeline_seed.h"
#include "larp/core/hash.h"
#include "larp/core/log.h"
#include "larp/core/prof.h"
#include "larp/core/switch.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/pipeline_ahead.h"
#include "larp/gpu/pipeline_parts.h"
#include "larp/gpu/pipeline_state.h"
#include "larp/gpu/shader_cache.h"

namespace larp::gpu::pipeline::make {
namespace {

using Clock = std::chrono::steady_clock;
using Duration = std::chrono::nanoseconds;
using std::chrono::milliseconds;
using std::chrono::seconds;

constexpr auto kRelaxed = std::memory_order_relaxed;

Duration less(Duration a, Duration b) { return a > b ? a - b : Duration::zero(); }
u64 less(u64 a, u64 b) { return a > b ? a - b : 0; }
Duration since(Clock::time_point began) { return std::chrono::duration_cast<Duration>(Clock::now() - began); }
u64 millis(Duration d) { return static_cast<u64>(std::chrono::duration_cast<milliseconds>(d).count()); }
f64 secs(Duration d) { return std::chrono::duration<f64>(d).count(); }
void fetch_max(std::atomic<u64>& a, u64 v) {
  u64 seen = a.load(kRelaxed);
  while (seen < v && !a.compare_exchange_weak(seen, v, kRelaxed)) {
  }
}

// (Rust's str::trim and to_ascii_lowercase, for the ASCII the switches hold.)
std::string_view trim(std::string_view text) {
  const auto is_space = [](char ch) { return ch == ' ' || (ch >= '\t' && ch <= '\r'); };
  while (!text.empty() && is_space(text.front())) text.remove_prefix(1);
  while (!text.empty() && is_space(text.back())) text.remove_suffix(1);
  return text;
}
std::string lower(std::string_view text) {
  std::string out(text);
  for (char& c : out)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
  return out;
}
// (Rust's str::parse::<u64>: digits behind an optional `+`.)
std::optional<u64> parse_u64(std::string_view text) {
  if (!text.empty() && text.front() == '+') text.remove_prefix(1);
  if (text.empty()) return std::nullopt;
  u64 v = 0;
  for (const char c : text) {
    if (c < '0' || c > '9') return std::nullopt;
    const u64 digit = static_cast<u64>(c - '0');
    if (v > (~u64{0} - digit) / 10) return std::nullopt;
    v = v * 10 + digit;
  }
  return v;
}
std::optional<std::string_view> view(const std::optional<std::string>& value) {
  return value ? std::optional<std::string_view>(*value) : std::nullopt;
}
std::optional<std::string> env(const char* name) { return pipeline::detail::env(name); }

// Milliseconds since the first call (host::now_ms).
u64 now_ms() {
  static const Clock::time_point epoch = Clock::now();
  return static_cast<u64>(std::chrono::duration_cast<milliseconds>(Clock::now() - epoch).count());
}

// A stretch of time in which title threads waited for pipelines (wait_for),
// from the first wait to the last one's end with less than a second between
// waits.
struct Episode {
  Clock::time_point began;
  u64 frame = 0;
  // Library loads and compiles so far when it began, and those made by title threads.
  u64 made = 0;
  u64 here = 0;
  u64 waits = 0;
  Duration longest{};
  // When the last wait ended (none while one is under way).
  std::optional<Clock::time_point> ended;
  // When it was last said while under way.
  std::optional<Clock::time_point> told;
};

struct State {
  // Title pipelines by key.
  std::mutex shared_mu;
  std::unordered_map<std::string, std::shared_ptr<Pending>> shared;
  // Queue changes and worker claims happen under the same lock.
  std::mutex queue_mu;
  detail::Queue queue;
  std::condition_variable available;
  // Signalled whenever a worker has made a pipeline.
  std::mutex done_mu;
  std::condition_variable done;
  std::mutex episode_mu;
  std::optional<Episode> episode;
  // The frame the budget belongs to, and what was waited of it (or is taken
  // by a thread waiting now): `wait`'s, and `wait_budgeted`'s.
  std::mutex spent_mu;
  std::pair<u64, Duration> spent{~u64{0}, Duration::zero()};
  std::mutex budgeted_mu;
  std::pair<u64, Duration> budgeted{~u64{0}, Duration::zero()};
  // The waits past the budget: the frame `lasting_spent` is of; what was
  // taken of it; what is banked and when that was last counted.
  std::mutex lasting_mu;
  u64 lasting_frame = ~u64{0};
  Duration lasting_spent{};
  std::optional<std::pair<Duration, Clock::time_point>> bank;
};
State& state() {
  static State& s = *new State;
  return s;
}

// Graphics pipelines kept for draws, including those retained at warmup,
// compute pipelines (all kept), and the graphics pipelines released as soon
// as made because nothing had asked.
std::atomic<u64> g_profile_deferred{0};
std::atomic<u64> g_kept_for_draws{0}, g_kept_compute{0}, g_released{0};
// Pipelines made and kept because the title created them during its world's
// load, and creations the world's load has marked.
std::atomic<u64> g_world_load_kept{0}, g_world_load_marked{0};
// The startup policy (configure_graphics_pipeline_residency): 0 not set, 1 off, 2 on.
std::atomic<u8> g_keep_graphics{0};
// Retention of drawn pipelines and quad mask variants is paused: the Windows
// commit headroom fell below the floor.
std::atomic<bool> g_drawn_commit_low{false}, g_drawn_commit_warned{false};
// The detour of the title's render-phase build is placed; the phases are built.
std::atomic<bool> g_phases_hooked{false}, g_phases_done{false};
// upstream-open/0208: frames of play (500 draws a frame or more) in the current world, and seconds in a row
// that were not play (note_gameplay_frames).
std::atomic<u64> g_gameplay_frames{0}, g_non_gameplay_windows{0};
// LARP_ASYNC_PIPELINES read once: 0 not yet, 1 off, 2 on.
std::atomic<u8> g_async_pipelines{0};
// When (now_ms) the menu's hold ended; 0 while it has not.
std::atomic<u64> g_hold_ended_ms{0};
// Quad mask variants queued with their pipeline's creation (LARP_QUAD_PREWARM).
std::atomic<u64> g_quad_at_creation{0};
// Every microsecond a title thread spent in a pipeline wait scope.
std::atomic<u64> g_blocked_us{0};
// Workers raised by a waiting thread, since the start.
std::atomic<u64> g_boosts{0};
// The most pipelines waiting at once since the start (never reset).
std::atomic<u64> g_hold_peak{0};
// Each worker's thread, duplicated with only the rights to set and read its
// priority; 0 before it starts or if that failed. Never closed.
std::array<std::atomic<usize>, kBoostable> g_worker_handles{};
// Workers raised to normal priority by a thread waiting for the pipeline
// they make, until they set themselves back; and the lock taken around each
// change of a worker's priority and of its mark.
std::array<std::atomic<u8>, kBoostable> g_boosted{};
std::array<std::mutex, kBoostable> g_priority_locks;

constexpr u64 kStartupCommitHeadroomBytes = u64{64} << 30;
constexpr u64 kLowCommitHeadroomBytes = u64{8} << 30;
constexpr u64 kDrawnCommitCheckStride = 64;
constexpr auto kCommitSampleInterval = seconds(30);
// Pipelines queued and not made yet.
std::atomic<u64> g_waiting{0};
// Zero if the build is unknown or the watchdog feeder could not start.
std::atomic<usize> g_heartbeat{0};
// Title threads waiting in wait_for now.
std::atomic<u64> g_in_wait{0};
// Episodes under a second, and their milliseconds.
std::array<std::atomic<u64>, 2> g_short{};
// Pipelines made by the title's threads that waited for them (claim).
std::atomic<u64> g_made_here{0};
// Title threads making a pipeline now, workers making one now, and workers started.
std::atomic<u64> g_here_now{0}, g_busy{0}, g_workers{0};
// Times the watchdog was fed.
std::atomic<u64> g_feeds{0};
// Waits past the frames' budgets that ended with the pipeline made, and
// those that did not; and their milliseconds.
std::array<std::atomic<u64>, 2> g_lasting_kept{};
std::atomic<u64> g_lasting_ms{0};
// Whether `listed` has queued all it had.
std::atomic<bool> g_listed_queued{false};
// Whether the title is kept at its menu.
std::atomic<bool> g_hold{false};
std::atomic<u32> g_hold_empty_ms{kHoldEmptyMs};
// Whether the title stands in wait_until_all_made.
std::atomic<bool> g_at_phases{false};
// Pipelines made of those ever queued (by workers and by title threads).
std::atomic<u64> g_finished{0};
// Title pipelines created (with shaders): graphics and mesh, compute.
std::array<std::atomic<u64>, 2> g_created{};
// The workers' time since the start, in ns: waiting for a pipeline to make,
// and making them.
std::array<std::atomic<u64>, 2> g_worker_ns{};
// The most pipelines waiting at once since the workers last ran out.
std::atomic<u64> g_peak{0};

std::span<const u8> bytes(std::string_view text) { return {reinterpret_cast<const u8*>(text.data()), text.size()}; }

// Library loads and compiles so far.
u64 made_so_far() { return blobs::made() + blobs::loaded(); }

void notify_done() {
  State& s = state();
  std::lock_guard lock(s.done_mu);
  s.done.notify_all();
}

f64 blocked_ms() { return static_cast<f64>(g_blocked_us.load(kRelaxed)) / 1e3; }

struct SystemCommit {
  u64 used = 0;
  u64 limit = 0;
  static std::optional<SystemCommit> sample() {
    PERFORMANCE_INFORMATION info{};
    info.cb = sizeof info;
    if (K32GetPerformanceInfo(&info, sizeof info) == 0 || info.PageSize == 0 || info.CommitLimit == 0)
      return std::nullopt;
    const auto times = [](u64 a, u64 b) { return b != 0 && a > ~u64{0} / b ? ~u64{0} : a * b; };
    return SystemCommit{times(info.CommitTotal, info.PageSize), times(info.CommitLimit, info.PageSize)};
  }
  [[nodiscard]] u64 headroom() const { return less(limit, used); }
  void report(u64 threshold, std::string_view phase) const {
    if (headroom() < threshold)
      LARP_LOG(Warn, "gpu",
               "resident graphics pipelines: Windows commit headroom is low. Close other apps, check the Windows "
               "page file, or disable pipeline retention and restart.",
               log_arg("phase", phase), log_arg("used_mib", used >> 20), log_arg("limit_mib", limit >> 20),
               log_arg("headroom_mib", headroom() >> 20), log_arg("warning_below_mib", threshold >> 20));
    else
      LARP_LOG(Info, "gpu", "resident graphics pipelines: Windows system commit", log_arg("phase", phase),
               log_arg("used_mib", used >> 20), log_arg("limit_mib", limit >> 20),
               log_arg("headroom_mib", headroom() >> 20));
  }
};

bool keep_graphics_pipelines() { return g_keep_graphics.load(kRelaxed) == 2; }

bool keep_drawn_pipelines_enabled() {
  // The same reading as the preload run's own check (preload_asked), so
  // `LARP_PRELOAD=0 ` (cmd keeps the space) is a normal run here too.
  static const bool enabled = !detail::preload_asked(view(env("LARP_PRELOAD"))) &&
                              detail::parse_keep_drawn_pipelines(view(env("LARP_KEEP_DRAWN_PIPELINES")));
  return enabled;
}

void refresh_drawn_commit_guard() {
  if (g_drawn_commit_low.load(kRelaxed)) return;
  const auto commit = SystemCommit::sample();
  if (!commit || !detail::drawn_commit_headroom_low(commit->headroom())) return;
  g_drawn_commit_low.store(true, kRelaxed);
  if (!g_drawn_commit_warned.exchange(true, kRelaxed))
    LARP_LOG(Warn, "gpu",
             "pipelines: Windows commit headroom fell below 4 GiB; pausing drawn-pipeline and quad mask variant "
             "retention to avoid OOM",
             log_arg("used_mib", commit->used >> 20), log_arg("limit_mib", commit->limit >> 20),
             log_arg("headroom_mib", commit->headroom() >> 20),
             log_arg("floor_mib", kDrawnLowCommitHeadroomBytes >> 20));
}

const std::unordered_set<std::string>& drawn_keys() {
  static const std::unordered_set<std::string>& drawn = *new std::unordered_set<std::string>([] {
    refresh_drawn_commit_guard();
    auto keys = created::drawn();
    LARP_LOG(Info, "gpu",
             "pipelines: graphics pipelines draws asked for in earlier runs are kept resident "
             "(LARP_KEEP_DRAWN_PIPELINES=0 to disable)",
             log_arg("count", keys.size()));
    return keys;
  }());
  return drawn;
}

const DrawSeed& draw_seed() {
  static const DrawSeed& seed = *new DrawSeed([] {
    const auto folder = env("LARP_PIPELINE_SEED");
    if (!folder || folder->empty()) return DrawSeed{};
    auto loaded = DrawSeed::read(std::filesystem::path(*folder));
    LARP_LOG(Info, "gpu", "pipelines: imported draw hints", log_arg("bases", loaded.bases.size()),
             log_arg("quads", loaded.quads.size()));
    return loaded;
  }());
  return seed;
}

SeedOverlap& seed_overlap() {
  static auto* matched = new SeedOverlap;
  return *matched;
}

bool keep_drawn_pipeline(const std::string& key) {
  if (!keep_drawn_pipelines_enabled() || g_drawn_commit_low.load(kRelaxed)) return false;
  if (drawn_keys().contains(key)) return true;
  const auto& seed = draw_seed();
  return !seed.bases.empty() && seed_overlap().observe(seed, key);
}

bool seeded_quad(const std::shared_ptr<Pending>& p) {
  if (!keep_drawn_pipelines_enabled() || g_drawn_commit_low.load(kRelaxed)) return false;
  const auto& quads = draw_seed().quads;
  return !quads.empty() && p->graphics != nullptr && p->graphics->takes_quad_mask() && quads.contains(p->key());
}

// Forgets what this thread's last description left for the warm manifest,
// before Pending::make describes a pipeline: what it notes is that pipeline's.
void forget_described() {
  (void)blobs::take_last_name();
  (void)samplers::take_run_own();
}

// Shader hashes whose pipelines are skipped via LARP_LEAVE_OUT=<hash>[,...].
const std::vector<std::string>& leave_out() {
  static const std::vector<std::string>& hashes = *new std::vector<std::string>([] {
    auto [valid, invalid] = detail::parse_leave_out(view(env("LARP_LEAVE_OUT")));
    if (!invalid.empty()) {
      std::string text;
      for (const auto& entry : invalid) text += (text.empty() ? "" : ", ") + entry;
      LARP_LOG(Warn, "gpu", "LARP_LEAVE_OUT ignored invalid shader hash entries", log_arg("invalid", text),
               log_arg("valid", valid.size()));
    }
    return valid;
  }());
  return hashes;
}

bool amd_glass_left_out(std::span<const std::shared_ptr<Shader>> shaders) {
  static const bool keep = env("LARP_AMD_GLASS_PREPASS") == std::optional<std::string>("1");
  if (keep) return false;
  static const bool is_amd = pipeline_hooks().host_is_amd != nullptr && pipeline_hooks().host_is_amd();
  return is_amd && std::ranges::any_of(shaders, [](const auto& s) { return lower(s->hash) == kAmdGlassPrepass; });
}

std::optional<std::string_view> left_out(std::span<const std::shared_ptr<Shader>> shaders) {
  if (!leave_out().empty() && std::ranges::any_of(shaders, [](const auto& s) {
        return std::ranges::find(leave_out(), s->hash) != leave_out().end();
      }))
    return "named in LARP_LEAVE_OUT";
  if (amd_glass_left_out(shaders))
    return "AMD amdxc64 breakable-glass prepass crash workaround (LARP_AMD_GLASS_PREPASS=1 keeps it)";
  return std::nullopt;
}

bool keep_world_load() {
  static const bool on = detail::parse_keep_world_load(view(env("LARP_KEEP_WORLD_LOAD")));
  return on;
}

// The menu's hold ended: opens the world-load window (in_world_load). The
// clock is read only with LARP_KEEP_WORLD_LOAD=1.
void note_hold_ended() {
  // Neo common/0001: the threads that make pipelines ahead start now (LARP_NEO_PIPELINES_AHEAD).
  ahead::hold_ended();
  if (keep_world_load()) g_hold_ended_ms.store(std::max<u64>(now_ms(), 1), kRelaxed);
}

// LARP_QUAD_PREWARM=1: `listed` and `created` also prewarm the quad mask
// variant of every pipeline that can take the mask, not only those a draw
// asked for in an earlier run.
bool quad_prewarm() {
  static const bool on = [] {
    const bool asked = detail::parse_quad_prewarm(view(env("LARP_QUAD_PREWARM")));
    if (asked)
      LARP_LOG(Info, "gpu",
               "pipelines (LARP_QUAD_PREWARM): quad mask variants of every depth-tested triangle pipeline are "
               "prewarmed");
    return asked;
  }();
  return on;
}

// Whether a draw waits for its quad mask variant being made,
// LARP_QUAD_VARIANT_WAIT=1 (the earlier behaviour). By default it does not:
// drawn with its base pipeline meanwhile.
bool quad_variant_waits() {
  static const bool on = [] {
    const bool asked = env("LARP_QUAD_VARIANT_WAIT") == std::optional<std::string>("1");
    if (asked)
      LARP_LOG(Info, "gpu", "pipelines: draws wait for their quad mask variant being made (LARP_QUAD_VARIANT_WAIT)");
    return asked;
  }();
  return on;
}

bool profile_requested() {
  static const bool profile = view(env("LARP_PROFILE_WARMUP")) == "1" &&
                              !detail::preload_asked(view(env("LARP_PRELOAD")));
  return profile;
}

// Family predictions populate driver blobs without retaining extra PSOs.
bool family_profile() {
  static const bool on = profile_requested() && (view(env("LARP_PIPELINE_NEIGHBORS")) == "family" ||
                                                 view(env("LARP_PIPELINE_NEIGHBORS")) == "siblings");
  return on;
}

FamilyHistory& family_history() {
  static auto* history = new FamilyHistory;
  return *history;
}

// Opt-in per-frame wait budget (LARP_PIPELINE_WAIT_MS=<ms>) for non-lasting
// graphics pipelines. Unset or 0 keeps the default wait path.
std::optional<milliseconds> pipeline_wait_budget() {
  static const std::optional<milliseconds> budget = [] {
    const auto parsed = detail::parse_wait_budget(view(env("LARP_PIPELINE_WAIT_MS")));
    if (parsed)
      LARP_LOG(Info, "gpu",
               "pipelines: graphics pipelines use opt-in per-frame wait budget (LARP_PIPELINE_WAIT_MS)",
               log_arg("budget_ms", static_cast<u64>(parsed->count())));
    return parsed;
  }();
  return budget;
}

bool raise_in_hold() {
  static const bool raise = detail::parse_raise_in_hold(view(env("LARP_PIPELINE_HOLD_PRIORITY")));
  return raise;
}

// upstream-open/0208: LARP_ASYNC_PIPELINES=1 lets a non-lasting graphics pipeline's draws be dropped every
// time in play until it is made. Wait mode includes the first miss. Read once.
bool async_pipelines_opt_in() {
  if (const u8 v = g_async_pipelines.load(kRelaxed); v != 0) return v == 2;
  const bool on = detail::async_pipelines_asked(view(env("LARP_ASYNC_PIPELINES")));
  u8 unread = 0;
  g_async_pipelines.compare_exchange_strong(unread, on ? u8{2} : u8{1}, kRelaxed);
  return g_async_pipelines.load(kRelaxed) == 2;
}

// Worker `i`'s id in Pending::maker: its index plus one.
u32 worker_id(usize i) { return i + 1 > 0xffff'ffffu ? 0xffff'ffffu : static_cast<u32>(i + 1); }

// Sets the calling worker's own priority: normal, or below normal. Whether it was set.
bool set_own_thread_priority(bool normal) {
  return SetThreadPriority(GetCurrentThread(), normal ? THREAD_PRIORITY_NORMAL : THREAD_PRIORITY_BELOW_NORMAL) != 0;
}

// Keeps worker `i`'s thread handle for boost_maker (on the worker's own thread).
void register_worker(usize i) {
  if (i >= kBoostable) return;
  HANDLE handle = nullptr;
  if (DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &handle,
                      THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, FALSE, 0) != 0)
    g_worker_handles[i].store(reinterpret_cast<usize>(handle), std::memory_order_release);
  else
    LARP_LOG(Debug, "gpu", "host pipeline workers: no handle to raise one by, waits on it are not boosted",
             log_arg("worker", i));
}

// Raises the worker making `p` to normal priority, for a thread that waits
// for it: a below-normal worker is otherwise preempted by the title's own
// threads while the title's render thread waits on it (priority inversion).
// Once per worker until it sets itself back; never one that is done with `p`.
void boost_maker(const Pending& p) {
  const bool raised = detail::boost_maker_in(p, g_priority_locks, g_boosted, [](usize i) {
    const usize handle = g_worker_handles[i].load(std::memory_order_acquire);
    // A handle of ours with the right to set the priority, never closed.
    return handle != 0 && SetThreadPriority(reinterpret_cast<HANDLE>(handle), THREAD_PRIORITY_NORMAL) != 0;
  });
  if (raised) g_boosts.fetch_add(1, kRelaxed);
}

// The workers ran out of work: the "host pipelines: all made" lines, after a
// batch of 10 or more.
void say_drained() {
  if (g_peak.exchange(0, kRelaxed) < 10) return;
  const auto translating = translation_ns();
  const auto [from_blob, compiled] = blobs::in_play_counts();
  const u64 resident = pipeline_hooks().host_private_resident != nullptr ? pipeline_hooks().host_private_resident() : 0;
  LARP_LOG(Debug, "gpu", "host pipelines: all made", log_arg("made", blobs::made()),
           log_arg("loaded", blobs::loaded()), log_arg("made_by_title_threads", g_made_here.load(kRelaxed)),
           log_arg("kept_for_draws", g_kept_for_draws.load(kRelaxed)),
           log_arg("kept_compute", g_kept_compute.load(kRelaxed)),
           log_arg("released_unasked", g_released.load(kRelaxed)));
  LARP_LOG(Debug, "gpu", "host pipelines: all made (created in play)",
           log_arg("created_in_play", from_blob.n + compiled.n), log_arg("created_in_play_from_blob", from_blob.n),
           log_arg("created_in_play_compiled", compiled.n));
  LARP_LOG(Debug, "gpu", "host pipelines: all made (driver time)", log_arg("from_blob_driver_ms", from_blob.total_ms),
           log_arg("from_blob_longest_ms", from_blob.longest_ms), log_arg("compiled_driver_ms", compiled.total_ms),
           log_arg("compiled_longest_ms", compiled.longest_ms), log_arg("blocked_ms_total", blocked_ms()));
  LARP_LOG(Debug, "gpu", "host pipelines: all made (the waits)",
           log_arg("not_made_blob_on_disk", blobs::passed_over_count()),
           log_arg("lasting_waits_kept", g_lasting_kept[0].load(kRelaxed)),
           log_arg("lasting_waits_lost", g_lasting_kept[1].load(kRelaxed)),
           log_arg("lasting_wait_ms", g_lasting_ms.load(kRelaxed)),
           log_arg("short_wait_episodes", g_short[0].load(kRelaxed)),
           log_arg("short_wait_episode_ms", g_short[1].load(kRelaxed)));
  LARP_LOG(Debug, "gpu", "host pipelines: all made (the title's creations and the workers)",
           log_arg("created_graphics", g_created[0].load(kRelaxed)),
           log_arg("created_compute", g_created[1].load(kRelaxed)), log_arg("watchdog_feeds", g_feeds.load(kRelaxed)),
           resident != 0 ? log_arg("resident_gb", static_cast<f64>(resident) / 1e9) : log_arg("resident_gb", "unavailable"),
           log_arg("workers_waiting_s", g_worker_ns[0].load(kRelaxed) / 1'000'000'000),
           log_arg("workers_making_s", g_worker_ns[1].load(kRelaxed) / 1'000'000'000));
  LARP_LOG(Debug, "gpu", "host pipelines: all made (the translations)",
           log_arg("translating_s", translating[0] / 1'000'000'000),
           log_arg("waiting_for_translations_s", translating[1] / 1'000'000'000));
}

// One left the queue made.
void finished() {
  g_finished.fetch_add(1, kRelaxed);
  if (g_waiting.fetch_sub(1, std::memory_order_release) == 1) say_drained();
}

// Takes `p` from the queue for the calling thread to make, if it is queued
// and no worker has taken it (Queue::pop passes it over then); whether it did.
//
// A graphics pipeline no worker has taken yet is made by the title's thread
// that waits for it, within the frame's wait, not behind the queued ones;
// compute pipelines can take a driver many seconds and are left to the
// workers where the wait can end.
bool claim(Pending& p) {
  std::lock_guard lock(state().queue_mu);
  const u8 now = p.queue_state.load(kRelaxed);
  if (now != kQueued && now != kRequested) return false;
  p.queue_state.store(kMaking, kRelaxed);
  return true;
}

// Makes `p` on this thread (claimed): counted as a worker counts it, and the
// last one made says the queue ran out as a worker would. Its creation is
// counted towards the in-play split (blobs::in_play).
void make_here(Pending& p, blobs::WaitCreations* sample = nullptr) {
  g_here_now.fetch_add(1, kRelaxed);
  blobs::in_play([&] { p.make(); }, sample);
  g_here_now.fetch_sub(1, kRelaxed);
  g_made_here.fetch_add(1, kRelaxed);
  finished();
}

// Whether the watchdog is fed for the whole run and not only while a title
// thread waits for a pipeline: with GPU-based validation on (LARP_D3D12_GBV
// with the debug layer). Validation patches every shader, and a frame's time
// under validation says nothing the watchdog should judge.
bool feeds_always() {
  static const bool on = pipeline::detail::env("LARP_D3D12_DEBUG").has_value() &&
                         pipeline::detail::env("LARP_D3D12_GBV").has_value();
  return on;
}

// Ends the episode if no wait is under way and the last ended a second ago
// or more: said in a line if it took a second or more.
void end_episode() {
  State& s = state();
  std::lock_guard lock(s.episode_mu);
  if (!s.episode || !s.episode->ended) return;
  const Episode& e = *s.episode;
  if (g_in_wait.load(kRelaxed) != 0 || Clock::now() - *e.ended < seconds(1)) return;
  const Duration took = std::chrono::duration_cast<Duration>(*e.ended - e.began);
  if (took >= seconds(1)) {
    LARP_LOG(Debug, "gpu", "pipelines: title threads waited for pipelines being made",
             log_arg("frames_begun_meanwhile", less(frame::current(), e.frame)), log_arg("first_frame", e.frame),
             log_arg("s", secs(took)), log_arg("pipelines_made_meanwhile", less(made_so_far(), e.made)),
             log_arg("made_by_title_threads", less(g_made_here.load(kRelaxed), e.here)), log_arg("waits", e.waits));
    LARP_LOG(Debug, "gpu", "pipelines: title threads waited for pipelines being made (the longest, what is left)",
             log_arg("longest_s", secs(e.longest)), log_arg("still_being_made", waiting()));
    const auto [from_blob, compiled] = blobs::in_play_counts();
    LARP_LOG(Debug, "gpu", "pipelines: title threads waited for pipelines being made (created in play)",
             log_arg("created_in_play", from_blob.n + compiled.n), log_arg("created_in_play_from_blob", from_blob.n),
             log_arg("created_in_play_compiled", compiled.n));
    LARP_LOG(Debug, "gpu", "pipelines: title threads waited (driver time)",
             log_arg("from_blob_driver_ms", from_blob.total_ms),
             log_arg("from_blob_longest_ms", from_blob.longest_ms), log_arg("compiled_driver_ms", compiled.total_ms),
             log_arg("compiled_longest_ms", compiled.longest_ms), log_arg("blocked_ms_total", blocked_ms()));
  } else {
    g_short[0].fetch_add(1, kRelaxed);
    g_short[1].fetch_add(millis(took), kRelaxed);
  }
  s.episode.reset();
}

// Says an episode under way every 30 s (its end is said by end_episode): how
// long so far, the pipelines made meanwhile (by anyone: loaded or compiled),
// and who is making what.
void tell_episode() {
  State& s = state();
  std::lock_guard lock(s.episode_mu);
  if (!s.episode) return;
  Episode& e = *s.episode;
  if (Clock::now() - e.told.value_or(e.began) < seconds(30)) return;
  e.told = Clock::now();
  const u64 workers = g_workers.load(kRelaxed);
  const u64 busy = g_busy.load(kRelaxed);
  LARP_LOG(Debug, "gpu", "pipelines: title threads are waiting for pipelines being made (every 30 s while it lasts)",
           log_arg("s", static_cast<u64>(secs(since(e.began)))), log_arg("first_frame", e.frame),
           log_arg("frames_begun_meanwhile", less(frame::current(), e.frame)),
           log_arg("pipelines_made_meanwhile", less(made_so_far(), e.made)),
           log_arg("made_by_title_threads", less(g_made_here.load(kRelaxed), e.here)),
           log_arg("waits_ended", e.waits));
  LARP_LOG(Debug, "gpu", "pipelines: title threads are waiting for pipelines being made (who makes what)",
           log_arg("title_threads_waiting", g_in_wait.load(kRelaxed)),
           log_arg("title_threads_making", g_here_now.load(kRelaxed)), log_arg("workers_making", busy),
           log_arg("workers_idle", less(workers, busy)), log_arg("being_made", waiting()));
}

// Starts, once, the thread that feeds the title's watchdog twice a second
// while pipelines are queued or being made or a title thread waits for one,
// or all the time (feeds_always) (its heartbeat changes, as when the title
// advances: the watchdog ends the title after 30 seconds without a change),
// and ends the wait episodes.
//
// While the queue is not empty, and not only while a title thread waits in
// here: at its start the title maps its memory pool for some hundred frames'
// worth of time without ending a frame, in no call of ours, and that stretch
// grows with what the workers compile beside it.
bool feeder() {
  static const bool running = [] {
    const bool spawned = pipeline::detail::spawn("larp-watchdog-feed", [] {
      bool fed = false;
      for (;;) {
        Sleep(500);
        const usize at = g_heartbeat.load(kRelaxed);
        if (at != 0 && (g_waiting.load(kRelaxed) != 0 || g_in_wait.load(kRelaxed) != 0 || g_at_phases.load(kRelaxed) ||
                        feeds_always())) {
          // The heartbeat of this build of the title, an aligned 8-byte value
          // in its mapped data; the title only stores times there and
          // compares them.
          InterlockedIncrement64(reinterpret_cast<volatile LONG64*>(at));
          g_feeds.fetch_add(1, kRelaxed);
          if (!fed) {
            fed = true;
            if (feeds_always())
              LARP_LOG(Info, "gpu", "title's watchdog: fed for the whole run (GPU-based validation is on)");
            else
              LARP_LOG(Info, "gpu", "title's watchdog: fed while pipelines are being made");
          }
        }
        end_episode();
        tell_episode();
      }
    });
    if (!spawned) LARP_LOG(Warn, "gpu", "title's watchdog: no thread to feed it");
    return spawned;
  }();
  return running;
}

// Full waits require a working heartbeat. Otherwise use the frame's
// budget (wait) and the additional waits for lasting work (wait_lasting).
//
// Cold runs dropped the first frames of work the title sets up once and then
// carries from frame to frame (hair strands, the sky's and the lights'
// caches), and stayed wrong minutes after every pipeline was made.
bool waits_for_all() { return g_heartbeat.load(kRelaxed) != 0; }

struct Noted {
  Doing what;
  u64 frame;
  Noted(Doing what_in, u64 frame_in) : what(what_in), frame(frame_in) {
    if (pipeline_hooks().stall_doing != nullptr) pipeline_hooks().stall_doing(what, frame, true);
  }
  ~Noted() {
    if (pipeline_hooks().stall_doing != nullptr) pipeline_hooks().stall_doing(what, frame, false);
  }
  Noted(const Noted&) = delete;
  Noted& operator=(const Noted&) = delete;
};

// Waits for `p` until it is made: on this thread if no worker has taken it,
// else until the worker is done. The watchdog is fed meanwhile.
//
// A compute pipeline is made here too, not put at the front of the queue for
// a worker: with every pipeline queued at creation the workers are all busy,
// and a pipeline put at the front waited for one of them to come free; made
// here, the title's next need is a compiler of its own beside the workers.
void wait_for(const std::shared_ptr<Pending>& p, u64 frame) {
  LARP_ZONE("pipeline: wait until made");
  State& s = state();
  if (g_in_wait.fetch_add(1, kRelaxed) == 0) {
    std::lock_guard lock(s.episode_mu);
    if (s.episode) {
      s.episode->ended.reset();
    } else {
      Episode e;
      e.began = Clock::now();
      e.frame = frame;
      e.made = made_so_far();
      e.here = g_made_here.load(kRelaxed);
      s.episode = e;
    }
  }
  const auto started = Clock::now();
  // Neo common/0001: in play, an idle worker makes it while this thread waits (LARP_NEO_PIPELINE_MISS_WORKER).
  const bool here = !ahead::miss_to_worker(*p) && claim(*p);
  blobs::WaitCreations title;
  if (here) {
    const Noted noted(Doing::PipelineMake, frame);
    make_here(*p, &title);
  } else {
    const Noted noted(Doing::PipelineWait, frame);
    // A worker took it (claim saw it taken, and Queue::pop set its maker
    // under the same lock): it runs below normal, this thread does not, so it
    // is raised for as long as it makes it.
    boost_maker(*p);
    std::unique_lock held(s.done_mu);
    Duration said = seconds(60);
    while (p->made.get() == nullptr) {
      s.done.wait_for(held, seconds(1));
      if (since(started) >= said) {
        said *= 2;
        LARP_LOG(Warn, "gpu", "pipeline: a draw or dispatch is still waiting for it",
                 log_arg("s", static_cast<u64>(secs(since(started)))), log_arg("being_made", waiting()),
                 log_arg("shaders", named(p->shaders)));
      }
    }
  }
  const Duration waited = since(started);
  g_blocked_us.fetch_add(static_cast<u64>(waited.count() / 1000), kRelaxed);
  if (detail::long_in_play(waited, holding_input())) {
    // A transition can spend many seconds making cached pipelines without
    // another submission sweep. Queue pending draw history on the existing
    // writer, after releasing the completion lock. Never write it inline.
    blobs::save_soon();
    // Said for the first 16 and then at each power of two: which pipeline a
    // frame of the world stood for, and whether this thread made it.
    static std::atomic<u64> said{0};
    const u64 nth = said.fetch_add(1, kRelaxed) + 1;
    if (nth <= 16 || (nth & (nth - 1)) == 0) {
      const auto [from_blob, compiled] = blobs::in_play_counts();
      // A record takes six arguments. Waiters can interleave and records
      // can drop independently. Keep nth on every part, including totals.
      LARP_LOG(Info, "gpu", "pipeline wait identity", log_arg("pso", p->key()), log_arg("frame", frame),
               log_arg("nth", nth));
      LARP_LOG(Info, "gpu", "pipeline: a draw or dispatch waited for its pipeline in play",
               log_arg("ms", millis(waited)), log_arg("made_by_this_thread", here), log_arg("compute", p->computes()),
               log_arg("lasting", p->lasting()), log_arg("nth", nth), log_arg("shaders", named(p->shaders)));
      LARP_LOG(Info, "gpu", "pipeline: a draw or dispatch waited for its pipeline in play (created in play)",
               log_arg("nth", nth), log_arg("quad", p->base != nullptr),
               log_arg("base_pso", p->base != nullptr ? std::string_view(p->base->key()) : std::string_view("None")),
               log_arg("created_in_play", from_blob.n + compiled.n), log_arg("created_in_play_from_blob", from_blob.n),
               log_arg("created_in_play_compiled", compiled.n));
      LARP_LOG(Info, "gpu", "pipeline wait driver totals", log_arg("nth", nth),
               log_arg("from_blob_driver_ms", from_blob.total_ms),
               log_arg("from_blob_longest_ms", from_blob.longest_ms),
               log_arg("compiled_driver_ms", compiled.total_ms), log_arg("compiled_longest_ms", compiled.longest_ms),
               log_arg("blocked_ms_total", blocked_ms()));
      if (here) {
        LARP_LOG(Info, "gpu", "pipeline wait title creations", log_arg("nth", nth),
                 log_arg("wait_from_blob", title.loaded), log_arg("wait_compiled", title.compiled),
                 log_arg("wait_blob_driver_us", title.loaded_us), log_arg("wait_compile_driver_us", title.compiled_us));
        if (title.loaded != 0)
          LARP_LOG(Info, "gpu", "pipeline wait accepted blobs", log_arg("nth", nth),
                   log_arg("wait_blob_file", title.file_loads),
                   log_arg("wait_blob_memory", title.loaded - title.file_loads),
                   log_arg("wait_blob_lookup_us", title.lookup_us), log_arg("wait_blob_create_us", title.callback_us),
                   log_arg("wait_blob_other_scopes", title.other_scopes));
      }
    }
  }
  std::lock_guard lock(s.episode_mu);
  if (s.episode) {
    ++s.episode->waits;
    s.episode->longest = std::max(s.episode->longest, waited);
    if (g_in_wait.fetch_sub(1, kRelaxed) == 1) s.episode->ended = Clock::now();
  } else {
    g_in_wait.fetch_sub(1, kRelaxed);
  }
}

// Puts `p`, asked for and not taken by a worker yet, at the front of the queue.
void bump(const std::shared_ptr<Pending>& p) {
  State& s = state();
  std::lock_guard lock(s.queue_mu);
  // The entry further back is passed over once a worker has taken it.
  if (p->queue_state.load(kRelaxed) == kRequested) s.queue.push_front_requested(p);
}

// Waits until `p` is made or `left` has passed. At each wake the worker
// making it, once one has taken it, is raised to normal priority
// (boost_maker), outside the lock; `made` is looked at under the lock before
// each wait, and set before the lock is taken to notify, so no notification
// is missed. A pipeline still queued when the wait begins has no maker to
// raise: the worker that takes it raises itself then (boost_on_pop).
void until_made(const Pending& p, Duration left) {
  State& s = state();
  const auto started = Clock::now();
  for (;;) {
    boost_maker(p);
    std::unique_lock held(s.done_mu);
    if (p.made.get() != nullptr) break;
    const Duration rest = less(left, since(started));
    if (rest == Duration::zero()) break;
    s.done.wait_for(held, rest);
  }
}

// Waits on for `p` after the frame's budget (wait) when what its draw or
// dispatch writes would be lost for good: up to kLastingFrameMs for all of a
// frame's such waits together, and what is banked, so no frame is held
// anywhere near the title's watchdog. A compute pipeline is waited for, not
// made here: one can take a driver many seconds, and a wait can end.
//
// The waits past the frame's budget go only to work the title asks for once:
// - Only in the frame a pipeline is first asked for. A program the title
//   runs every frame asks again in the next one and loses one frame's output;
//   one it runs once has no next frame.
// - The pipeline waited for goes to the front of the queue.
// - Waits bank a quarter of the time that passes, up to kLastingBankMs, so
//   later once-work (a character baked as it streams in) still finds some,
//   and frames are held for no more than a quarter of any long stretch.
void wait_lasting(const std::shared_ptr<Pending>& p, u64 frame) {
  LARP_ZONE("pipeline: wait past the frame's budget");
  State& s = state();
  const Duration bank_most = milliseconds(kLastingBankMs);
  Duration left;
  {
    std::lock_guard lock(s.lasting_mu);
    if (s.lasting_frame != frame) {
      s.lasting_frame = frame;
      s.lasting_spent = Duration::zero();
    }
    const auto now = Clock::now();
    const auto [banked, at] = s.bank.value_or(std::pair(bank_most, now));
    const Duration room = std::min(banked + std::chrono::duration_cast<Duration>(now - at) / 4, bank_most);
    left = std::min(less(Duration(milliseconds(kLastingFrameMs)), s.lasting_spent), room);
    s.lasting_spent += left;
    s.bank = std::pair(less(room, left), now);
  }
  if (left == Duration::zero()) return;
  const auto started = Clock::now();
  if (!p->computes() && claim(*p)) {
    make_here(*p);
  } else {
    bump(p);
    until_made(*p, left);
  }
  const Duration whole = since(started);
  g_blocked_us.fetch_add(static_cast<u64>(whole.count() / 1000), kRelaxed);
  const Duration waited = std::min(whole, left);
  {
    std::lock_guard lock(s.lasting_mu);
    if (s.lasting_frame == frame) s.lasting_spent = less(s.lasting_spent, left - waited);
    if (s.bank) s.bank->first = std::min(s.bank->first + (left - waited), bank_most);
  }
  const bool kept = p->made.get() != nullptr;
  static std::once_flag once;
  std::call_once(once, [&] {
    LARP_LOG(Debug, "gpu", "pipeline: a draw or dispatch whose loss would last waited past the frame's budget (first)",
             log_arg("frame", frame), log_arg("ms", millis(waited)), log_arg("kept", kept));
  });
  g_lasting_kept[kept ? 0 : 1].fetch_add(1, kRelaxed);
  g_lasting_ms.fetch_add(millis(waited), kRelaxed);
}

// Runs `f` with what is left of frame `frame`'s `budget`.
//
// The frame's budget is one for all threads together: a thread that waits
// takes what is left of it and gives back what it did not use. Counted only
// when a wait had ended, the budget was one per thread: each of the title's
// five recording threads began its first wait of a frame with nothing counted
// yet and waited the whole half second.
template <class F>
void run_with_frame_budget(std::mutex& mu, std::pair<u64, Duration>& spent, Duration budget, u64 frame, F&& f) {
  Duration left;
  {
    std::lock_guard lock(mu);
    if (spent.first != frame) spent = {frame, Duration::zero()};
    left = less(budget, spent.second);
    spent.second += left;
  }
  if (left == Duration::zero()) return;
  const auto started = Clock::now();
  f(left);
  const Duration whole = since(started);
  g_blocked_us.fetch_add(static_cast<u64>(whole.count() / 1000), kRelaxed);
  const Duration waited = std::min(whole, left);
  std::lock_guard lock(mu);
  // A frame that began meanwhile has its own budget.
  if (spent.first == frame) spent.second = less(spent.second, left - waited);
}

// Waits for `p` while frame `frame` has budget left (kWaitBudgetMs).
void wait(Pending& p, u64 frame) {
  LARP_ZONE("pipeline: wait in the frame's budget");
  State& s = state();
  run_with_frame_budget(s.spent_mu, s.spent, milliseconds(kWaitBudgetMs), frame, [&](Duration left) {
    // (A graphics pipeline takes a driver well under the budget mostly; one
    // made here can take longer, and the frame's budget is spent then.)
    if (!p.computes() && claim(p))
      make_here(p);
    else
      until_made(p, left);
  });
}

// Waits up to `budget` per title frame (shared across all threads) for a
// worker to finish `p`, never making it on the title thread.
void wait_budgeted(const Pending& p, u64 frame, Duration budget) {
  LARP_ZONE("pipeline: budgeted worker wait");
  State& s = state();
  run_with_frame_budget(s.budgeted_mu, s.budgeted, budget, frame, [&](Duration left) { until_made(p, left); });
}

std::shared_ptr<Pending> next(usize worker) {
  State& s = state();
  std::unique_lock lock(s.queue_mu);
  for (;;) {
    if (auto p = s.queue.pop(worker)) return p;
    s.available.wait(lock);
  }
}

// Installed physical RAM in GiB (rounded down), or none if unavailable.
std::optional<u64> total_ram_gib() {
  MEMORYSTATUSEX mem{};
  mem.dwLength = sizeof mem;
  if (GlobalMemoryStatusEx(&mem) != 0 && mem.ullTotalPhys > 0) return mem.ullTotalPhys >> 30;
  return std::nullopt;
}

// How many workers make pipelines (default_workers_for), and how many while
// the title is held at its menu (hold_workers_for): of the second count,
// those past the first leave when the hold ends. LARP_PRELOAD_THREADS (or
// LARP_PRELOAD_CPU) sets one count for both.
std::pair<usize, usize> worker_count() {
  const unsigned hardware = std::thread::hardware_concurrency();
  const usize logical = hardware == 0 ? 4 : hardware;
  const auto ram_gib = total_ram_gib();
  auto value = env("LARP_PRELOAD_THREADS");
  if (!value) value = env("LARP_PRELOAD_CPU");
  const auto asked = detail::asked_workers(view(value), logical);
  const usize workers = asked ? *asked : detail::default_workers_for(logical, ram_gib);
  const usize while_held = asked ? *asked : detail::hold_workers_for(logical, ram_gib);
  LARP_LOG(Info, "gpu", "host pipeline workers: started", log_arg("workers", workers),
           log_arg("while_held", while_held), log_arg("logical", logical),
           log_arg("ram_gib", ram_gib ? "Some(" + std::to_string(*ram_gib) + ")" : std::string("None")));
  return {workers, while_held};
}

void finished();

// Starts the workers (worker_count) on first use. A worker is busy for the
// whole of a compile (the driver's compiler runs on the calling thread), and
// the whole set is made while the title stands at its menu, where it has
// little to do itself.
bool workers() {
  static const bool running = [] {
    const auto [steady, while_held] = worker_count();
    const usize stack =
        detail::worker_stack(view(env("LARP_WORKER_STACK_MB")), thread::under_wine()).value_or(0);
    const usize started = detail::start_workers(while_held, [&](usize i, usize rank) {
      const bool spawned = pipeline::detail::spawn(
          "larp-pipelines-" + std::to_string(i),
          [i, rank, steady = steady] {
            register_worker(i);
            // Its lock and mark; a worker past them has its own, which no
            // waiter raises by.
            std::mutex spare_lock;
            std::atomic<u8> spare_mark{detail::kBoostNone};
            std::mutex& lock = i < kBoostable ? g_priority_locks[i] : spare_lock;
            std::atomic<u8>& mark = i < kBoostable ? g_boosted[i] : spare_mark;
            std::optional<bool> raised;
            for (;;) {
              if (detail::leaves(rank, steady, holding_input())) {
                g_workers.fetch_sub(1, kRelaxed);
                return;
              }
              const auto asked = Clock::now();
              const std::shared_ptr<Pending> p = next(i);
              // A draw asked for it before this worker took it: a title
              // thread may be waiting for it since it was queued, and found no
              // maker to raise then. Raised from the start, and set back after it.
              if (detail::boost_on_pop(lock, mark, *p, [] { return set_own_thread_priority(true); }))
                g_boosts.fetch_add(1, kRelaxed);
              // Below the title's own threads (loading, recording), but not
              // while it is held at its menu if asked (raise_in_hold); not
              // over a raise a waiter made meanwhile.
              const bool want = detail::raised_now(holding_input(), raise_in_hold());
              raised = detail::set_own_priority(lock, mark, raised, want,
                                                [](bool normal) { set_own_thread_priority(normal); });
              const auto began = Clock::now();
              g_busy.fetch_add(1, kRelaxed);
              {
                // Cleared however `make` ends: no stale maker for a waiter to raise.
                const detail::Making making(p->maker, worker_id(i));
                p->make();
              }
              g_busy.fetch_sub(1, kRelaxed);
              // Raised by a waiter: only the worker sets itself back, at its
              // next pipeline.
              raised = detail::after_made(lock, mark, raised);
              g_worker_ns[0].fetch_add(static_cast<u64>(std::chrono::duration_cast<Duration>(began - asked).count()),
                                       kRelaxed);
              g_worker_ns[1].fetch_add(static_cast<u64>(since(began).count()), kRelaxed);
              finished();
            }
          },
          false, stack);
      if (!spawned) {
        LARP_LOG(Warn, "gpu", "host pipeline workers: one not started");
      } else {
        g_workers.fetch_add(1, kRelaxed);
      }
      return spawned;
    });
    return started != 0;
  }();
  return running;
}

// Queues `p`, or puts it ahead of the queued for a draw that asks.
void start(const std::shared_ptr<Pending>& p, u8 priority) {
  // An ask looks under the lock (Queue::push): a worker may be about to
  // release the pipeline it is making (Pending::make).
  if (priority != kRequested && p->queue_state.load(kRelaxed) >= priority) return;
  if (!workers()) {
    if (p->claim_inline()) p->make();
    return;
  }
  State& s = state();
  std::lock_guard lock(s.queue_mu);
  if (const auto is_new = s.queue.push(p, priority)) {
    if (*is_new) {
      const u64 now_waiting = g_waiting.fetch_add(1, kRelaxed) + 1;
      fetch_max(g_peak, now_waiting);
      fetch_max(g_hold_peak, now_waiting);
    }
    s.available.notify_one();
  }
}

// Hands `p` to the workers unless it is queued or made, or one of its
// shaders is skipped (LARP_SKIP_PIPELINES).
void enqueue(const std::shared_ptr<Pending>& p) {
  // Leave both released and deferred pipelines to the first draw, unless
  // requested for residency or a family prediction reopened the deferral.
  const bool resident = detail::kept_under_commit_guard(p->wants_residency(), g_drawn_commit_low.load(kRelaxed));
  // When a failed probe clears warmed, observe its deferral too.
  const bool warmed = p->warmed.load(std::memory_order_acquire);
  if (detail::queue_skips_warmed(warmed, resident, p->deferred.load(kRelaxed))) return;
  if (!pipeline::detail::skipped(p->shaders) && !p->shaders.empty()) start(p, kQueued);
}

// LARP_PRELOAD=1 (off unless set): the run only makes the pipelines the list
// of earlier runs names, then leaves before any input, once the list and the
// blobs are on disk; the next start finds them all and its hold at the menu
// is short. LARP_PRELOAD_FLUSH_S (default 120): how long it waits at most for
// the blob writer before leaving.
void preload_done(u64 made) {
  blobs::save_created();
  // The blobs are written by their own thread: until it has none left.
  const Duration limit = seconds(detail::flush_limit_s(view(env("LARP_PRELOAD_FLUSH_S"))));
  const auto began = Clock::now();
  while (!detail::flushed(blobs::queued_writes(), since(began), limit)) Sleep(100);
  LARP_LOG(Info, "gpu", "pipelines: preload done, leaving", log_arg("made", made),
           log_arg("blobs_not_written", blobs::queued_writes()));
  ExitProcess(0);
}

// Starts the thread that shows the queue's progress across the top of the
// picture while pipelines are being made, a bar and "made / of" for the batch
// since the queue was last empty (while the title is held, and later for a
// batch of 10 or more: a handful made in play would flash the bar), and that
// ends the hold.
void progress() {
  constexpr u64 kShownFrom = 10;
  const bool spawned = pipeline::detail::spawn("larp-pipelines-progress", [] {
    // What was finished when the batch began, and since when the queue is empty.
    u64 batch_from = g_finished.load(kRelaxed);
    u64 batch_made_from = blobs::made();
    u64 batch_loaded_from = blobs::loaded();
    detail::HoldIdle idle;
    std::optional<std::tuple<u64, u64, bool>> shown;
    auto last_commit_sample = Clock::now();
    std::optional<Clock::time_point> warm_start;
    auto last_warm_report = last_commit_sample;
    const auto report_warmup = [&](u64 queued, bool complete) {
      const auto now = Clock::now();
      if (!warm_start) {
        if (!queued) return;
        warm_start = last_warm_report = now;
      }
      if (!complete && now - last_warm_report < seconds(30)) return;
      last_warm_report = now;
      const auto [hits, misses] = shader_cache::counts();
      // Separate short line so the crash ring retains both shader counters.
      LARP_LOG(Info, "gpu", "pipeline warmup", log_arg("complete", complete),
               log_arg("elapsed_ms", std::chrono::duration_cast<milliseconds>(now - *warm_start).count()),
               log_arg("pending", queued), log_arg("shader_hits", hits), log_arg("shader_misses", misses));
      LARP_LOG(Info, "gpu", "pipeline warmup counts", log_arg("complete", complete),
               log_arg("elapsed_ms", std::chrono::duration_cast<milliseconds>(now - *warm_start).count()),
               log_arg("cached_psos", blobs::loaded()), log_arg("new_psos", blobs::made()),
               log_arg("deferred", g_profile_deferred.load(kRelaxed)));
    };
    bool commit_warning_active = false;
    for (;;) {
      Sleep(250);
      if ((keep_graphics_pipelines() || keep_drawn_pipelines_enabled()) &&
          Clock::now() - last_commit_sample >= kCommitSampleInterval) {
        last_commit_sample = Clock::now();
        if (const auto commit = SystemCommit::sample()) {
          if (keep_graphics_pipelines()) {
            const bool low = commit->headroom() < kLowCommitHeadroomBytes;
            if (low && !commit_warning_active) commit->report(kLowCommitHeadroomBytes, "running");
            commit_warning_active = low;
          }
          if (keep_drawn_pipelines_enabled() && detail::drawn_commit_headroom_low(commit->headroom()))
            refresh_drawn_commit_guard();
        }
      }
      // Observe the end of listing before sampling the queue. An earlier
      // zero must not release input over the last batch of listed work.
      const bool listed_done = g_listed_queued.load(std::memory_order_acquire);
      const u64 queued = g_waiting.load(std::memory_order_acquire);
      const u64 finished_now = g_finished.load(kRelaxed);
      const u64 made = less(finished_now, batch_from);
      const u64 of = made + queued;
      const u64 compiled = less(blobs::made(), batch_made_from);
      const u64 loaded = less(blobs::loaded(), batch_loaded_from);
      const bool loading_cache = loaded > 0 && loaded >= compiled;
      const bool hold = g_hold.load(kRelaxed);
      if (hold && queued) report_warmup(queued, false);
      const bool release = hold && idle.ready(listed_done, queued, finished_now, Clock::now(),
                                               milliseconds(g_hold_empty_ms.load(kRelaxed)));
      if (queued == 0) {
        if (release) {
          note_hold_ended();
          g_hold.store(false, kRelaxed);
          report_warmup(0, true);
          if (const auto n = g_profile_deferred.load(kRelaxed); n != 0)
            LARP_LOG(Info, "gpu", "profile warmup: deferred unused graphics pipelines", log_arg("count", n));
          const auto [hits, misses] = shader_cache::counts();
          const auto translating = translation_ns();
          // The `_s` times are thread-seconds summed over every thread since
          // the start: they run past the wall time with workers side by side.
          LARP_LOG(Info, "gpu", "pipelines: every queued one is made, the title gets its input",
                   log_arg("made", made), log_arg("resident_graphics", g_kept_for_draws.load(kRelaxed)),
                   log_arg("loaded_with_blob", blobs::loaded()),
                   log_arg("shared_live", blobs::shared_count()),
                   log_arg("skipped_with_blob", blobs::passed_over_count()),
                   log_arg("created_without_blob", blobs::made()));
          LARP_LOG(Info, "gpu", "pipelines: every queued one is made, the title gets its input (the makers)",
                   log_arg("translating_s", static_cast<f64>(translating[0]) / 1e9),
                   log_arg("waiting_for_translations_s", static_cast<f64>(translating[1]) / 1e9),
                   log_arg("workers_making_s", static_cast<f64>(g_worker_ns[1].load(kRelaxed)) / 1e9),
                   log_arg("shader_cache_hits", hits), log_arg("shader_cache_misses", misses),
                   log_arg("worker_priority_boosts", g_boosts.load(kRelaxed)));
          LARP_LOG(Info, "gpu", "pipeline warmup queue peaks",
                   log_arg("pipeline_queue_peak", g_hold_peak.load(kRelaxed)),
                   log_arg("blob_writer_queue_peak", blobs::queue_peak()),
                   log_arg("manifest_skipped", manifest::skipped()));
          if (quad_prewarm())
            LARP_LOG(Info, "gpu",
                     "pipelines (LARP_QUAD_PREWARM): quad mask variants queued with their pipeline's creation",
                     log_arg("quad_variants_at_creation", g_quad_at_creation.load(kRelaxed)));
          if (detail::preload_asked(view(env("LARP_PRELOAD")))) preload_done(made);
        }
        if (!g_hold.load(kRelaxed)) {
          batch_from = g_finished.load(kRelaxed);
          batch_made_from = blobs::made();
          batch_loaded_from = blobs::loaded();
          if (shown.has_value() && pipeline_hooks().overlay_hide_top != nullptr) pipeline_hooks().overlay_hide_top();
          shown.reset();
          continue;
        }
      }
      if ((hold || of >= kShownFrom) && shown != std::optional(std::tuple(made, of, loading_cache))) {
        shown = std::tuple(made, of, loading_cache);
        if (pipeline_hooks().overlay_show_at_top != nullptr)
          pipeline_hooks().overlay_show_at_top(progress_panel(made, of, loading_cache));
      }
    }
  });
  if (!spawned) {
    LARP_LOG(Warn, "gpu", "pipelines: no thread for their progress, the title is not held at its menu");
    note_hold_ended();
    g_hold.store(false, kRelaxed);
  }
}

// Queues every pipeline the list of earlier runs names, on a thread of its
// own, and starts the progress. The title creates its first pipelines in its
// first seconds, before its menu; from then the workers have the whole set,
// the second batch included, which the title itself creates only when its
// world loads.
//
// Quad mask variants are prewarmed only for pipeline keys a previous draw
// requested: many pipelines share render targets with fading draws but never
// use the mask. LARP_QUAD_PREWARM=1 adds the variant of every pipeline that
// can take the mask.
void listed() {
  g_hold.store(true, kRelaxed);
  const bool spawned = pipeline::detail::spawn("larp-pipelines-listed", [] {
    const auto began = Clock::now();
    // Before any listed pipeline is queued: those it names are then passed
    // over undescribed (Pending::make).
    manifest::load();
    const auto with_variant = created::quads();
    u64 queued = 0, variants = 0;
    // What is read here is also what the first save of the list needs of the
    // files (created::seed), so that the blobs' writer does not read and key
    // them again; only when both read whole.
    u64 without_shader = 0;
    if (const auto dir = blobs::dir()) {
      const auto mode = env("LARP_PIPELINE_NEIGHBORS");
      const bool by_state = view(mode) == "state";
      const bool ranked = view(mode) == "ranked";
      const bool predict = (by_state || ranked || family_profile() || view(mode) == "1") && keep_drawn_pipelines_enabled() &&
                           !quad_prewarm() && !async_pipelines_opt_in() &&
                           (!drawn_keys().empty() || (family_profile() && !draw_seed().bases.empty()));
      const bool siblings = predict && family_profile() && view(mode) == "siblings";
      const bool match_states = siblings || (predict && by_state);
      neighbors::ListedStates listed_states;
      std::vector<std::shared_ptr<Pending>> graphics;
      std::vector<neighbors::PriorDraw> history;
      auto queue_one = [&](const std::shared_ptr<Pending>& p, bool quad) {
        enqueue(p);
        ++queued;
        if (quad) {
          enqueue(shared(Pending::quad_of(p)));
          ++variants;
        }
      };
      neighbors::Ranked plan;
      if (ranked && predict) {
        std::ifstream input(*dir / "ranked-pipelines.txt", std::ios::binary);
        std::array<char, neighbors::Ranked::max_bytes + 1> bytes{};
        input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        if (input.eof() && !input.bad())
          plan = neighbors::Ranked::parse({bytes.data(), static_cast<usize>(input.gcount())});
      }
      const usize planned_bases = plan.bases.size(), planned_variants = plan.variants.size();
      auto read = created::read_listed(*dir, [&](std::shared_ptr<Pending> pending) {
        const auto listed_state = match_states ? pending->graphics : nullptr;
        auto p = shared(std::move(pending));
        const bool quad = p->graphics != nullptr && (with_variant.contains(p->key()) || seeded_quad(p));
        if (ranked && predict && p->graphics != nullptr && !g_drawn_commit_low.load(kRelaxed)) {
          const auto extra = plan.take(p->key(), {drawn_keys().contains(p->key()), quad}, p->graphics->takes_quad_mask());
          if (extra.drawn) p->select_warmup(WarmHint::Neighbor);
          queue_one(p, quad || extra.quad);
        } else if (predict && !ranked && p->graphics != nullptr) {
          if (match_states) listed_states.note(graphics.size(), listed_state, p->graphics.get());
          graphics.push_back(p);
          const bool hit = family_profile() ? family_history().observe(drawn_keys(), draw_seed(), p->key())
                                            : drawn_keys().contains(p->key());
          history.push_back({hit, quad});
        } else {
          queue_one(p, quad || (p->graphics != nullptr && quad_prewarm() && p->graphics->takes_quad_mask()));
        }
        return p;
      });
      const auto state_of = [&](usize i) { return listed_states.get(i, graphics[i]->graphics.get()); };
      if (predict && ranked) {
        LARP_LOG(Info, "gpu", "pipelines: extra ranked warmup requests",
                 log_arg("bases", planned_bases - plan.bases.size()),
                 log_arg("variants", planned_variants - plan.variants.size()));
      } else if (predict && family_profile()) {
        neighbors::Families families;
        std::string id;
        const auto family = [&](usize i) -> const std::string& {
          id.clear();
          for (const auto& shader : graphics[i]->shaders) {
            id.append(shader->stage).push_back(':');
            id.append(shader->hash).push_back(';');
          }
          return id;
        };
        const bool matched = family_history().ready();
        if (matched) {
          families.note_history(history, family);
        } else {
          LARP_LOG(Info, "gpu", "profile warmup: insufficient matching graphics history, preparing full cache");
        }
        if (matched && read && read->without_shader == 0 && siblings) {
          neighbors::MeshAlternates alternates;
          for (usize i = 0; i < graphics.size(); ++i) {
            const auto& stages = graphics[i]->shaders;
            if (stages.size() == 2 && stages[0]->stage == "mesh" && stages[1]->stage == "pixel")
              alternates.note(stages[0]->hash, stages[1]->hash, state_of(i), i, history[i].drawn);
          }
          u64 extras = 0;
          for (const auto choice : alternates.select()) {
            if (g_drawn_commit_low.load(kRelaxed)) break;
            // Only warm the driver blob. Do not register a speculative
            // pipeline in the shared table or in the creation history.
            auto candidate = std::make_shared<Pending>(graphics[choice.shaders]->shaders,
                                                        graphics[choice.graphics]->graphics);
            candidate->select_warmup(WarmHint::Family);
            enqueue(candidate);
            ++extras;
          }
          LARP_LOG(Info, "gpu", "profile warmup: mesh state alternatives", log_arg("count", extras));
        }
        u64 selected = 0, reopened = 0;
        for (usize i = 0; i < graphics.size(); ++i) {
          const auto& p = graphics[i];
          if (matched && !history[i].drawn && !g_drawn_commit_low.load(kRelaxed) && families.select(family(i), false)) {
            if (p->select_warmup(WarmHint::Family)) ++reopened;
            ++selected;
          }
          queue_one(p, history[i].quad);
        }
        LARP_LOG(Info, "gpu", "profile warmup: additional shader family blobs selected",
                 log_arg("count", selected), log_arg("previously_deferred", reopened));
      } else if (predict) {
        std::unordered_map<const GraphicsState*, neighbors::StateUse> states;
        if (by_state) {
          for (usize i = 0; i < graphics.size(); ++i)
            states[state_of(i)].note(history[i].drawn);
        }
        neighbors::NeighborBudget budget;
        const auto initial = budget;
        for (usize i = 0; i < graphics.size(); ++i) {
          const auto& p = graphics[i];
          neighbors::PriorDraw extra{};
          if (!g_drawn_commit_low.load(kRelaxed))
            extra = budget.select(history, i, p->graphics->takes_quad_mask(),
                                  !by_state || states.at(state_of(i)).frequent());
          if (extra.drawn) p->select_warmup(WarmHint::Neighbor);
          queue_one(p, history[i].quad || extra.quad);
        }
        LARP_LOG(Info, "gpu", "pipelines: additional neighbors selected",
                 log_arg("bases", initial.bases - budget.bases), log_arg("variants", initial.variants - budget.variants));
      }
      if (read) {
        without_shader = read->without_shader;
        (void)created::seed(std::move(*read));
      } else {
        LARP_LOG(Warn, "gpu", "pipelines: the listed creations could not be read", log_arg("error", read.error()));
      }
    }
    LARP_LOG(Info, "gpu", "pipelines: those of the title's creations in earlier runs are queued",
             log_arg("listed", queued + without_shader), log_arg("queued", queued),
             log_arg("quad_mask_variants", variants), log_arg("without_a_stored_shader", without_shader),
             log_arg("ms", millis(since(began))));
    g_listed_queued.store(true, std::memory_order_release);
  });
  if (!spawned) {
    LARP_LOG(Warn, "gpu", "pipelines: no thread to queue the listed ones");
    g_listed_queued.store(true, std::memory_order_release);
  }
  progress();
}

// `ready`'s calls (detail::ready_with): this module's own.
struct ReadyCalls {
  u64 frame() const { return frame::current(); }
  void note_quad(const std::string& key) const { created::note_quad(key); }
  void note_drawn(const std::string& key) const { created::note_drawn(key); }
  void first_ask(const std::string& key, bool made) const { ahead::first_ask(key, made); }
  void start(const std::shared_ptr<Pending>& p) const { make::start(p, kRequested); }
  std::optional<milliseconds> wait_budget() const { return pipeline_wait_budget(); }
  bool quad_variant_waits() const { return make::quad_variant_waits(); }
  detail::MissPolicy miss_policy() const { return detail::native_miss_policy(make::async_pipelines_opt_in()); }
  bool profile_wait() const { return profile_requested() && !make::async_pipelines_opt_in(); }
  bool waits_for_all() const { return make::waits_for_all(); }
  void wait_budgeted(const std::shared_ptr<Pending>& p, u64 frame, milliseconds budget) const {
    make::wait_budgeted(*p, frame, budget);
  }
  void wait_for(const std::shared_ptr<Pending>& p, u64 frame) const { make::wait_for(p, frame); }
  void wait(const std::shared_ptr<Pending>& p, u64 frame) const { make::wait(*p, frame); }
  void wait_lasting(const std::shared_ptr<Pending>& p, u64 frame) const { make::wait_lasting(p, frame); }
};

}  // namespace

// ---- LarpCity Neo common/0001: pipeline/make/ahead.rs (gpu/pipeline_ahead.h). The module's state and threads;
// what decides is pipeline_ahead.h's detail.
namespace ahead {
namespace {

constexpr std::string_view kModule = "larp_gpu::pipeline::make::ahead";

void say(Level level, std::string_view text) { neo::say(level, kModule, text); }

neo::Switch g_asked{0};
neo::Switch g_miss_switch{0};

bool miss_switch() {
  return neo::opt_in(
      g_miss_switch, "LARP_NEO_PIPELINE_MISS_WORKER",
      "a graphics pipeline not made at its first draw in play is made by an idle worker, not by the title's thread");
}

// Whether this thread is one of this module's.
thread_local bool t_ahead_thread = false;

// Pipelines this module made and kept; first asks in play, and those of them that found a pipeline of this
// module's; misses given to a worker.
std::atomic<u64> g_made{0}, g_first_asks{0}, g_hits{0}, g_to_worker{0}, g_scans{0};
std::atomic<bool> g_started{false};
// The keys of the pipelines this module made, for first_ask.
std::mutex g_made_keys_mu;
std::optional<std::unordered_set<std::string>> g_made_keys;
// The process's private bytes when the first thread started.
std::atomic<u64> g_private_at_start{0};
// The process's private memory grew by the budget since the threads started: they stop, whatever the count says.
std::atomic<bool> g_grown_full{false};

// The candidates of the last scan, the best last (pop_back), and when it was made.
std::mutex g_list_mu;
std::vector<std::shared_ptr<Pending>> g_list;
std::optional<Clock::time_point> g_list_at;
// The least time between two scans of the pipelines.
constexpr auto kScanEvery = seconds(30);

// The budget and the cap of this run.
std::pair<u64, u64> cap() {
  static const std::pair<u64, u64> c = [] {
    const std::optional<std::string> asked = neo::var("LARP_NEO_PIPELINES_AHEAD_MB");
    return detail::cap_in(total_ram_gib(), view(asked), [](std::string_view text) { say(Level::Info, text); });
  }();
  return c;
}

// The process's private bytes.
std::optional<u64> private_bytes() {
  PROCESS_MEMORY_COUNTERS_EX c{};
  c.cb = sizeof c;
  if (K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&c), sizeof c) == 0)
    return std::nullopt;
  return static_cast<u64>(c.PrivateUsage);
}

std::vector<std::shared_ptr<Pending>> scan(u64 most) {
  State& s = state();
  std::lock_guard lock(s.shared_mu);
  return detail::scan_in(
      s.shared, most,
      [](const Pending& p) {
        const auto* made = p.made.get();
        return made == nullptr ? 0 : (*made == nullptr ? 1 : 2);
      },
      [](const Shaders& shaders) { return pipeline::detail::skipped(shaders).has_value(); },
      [](std::string_view text) { say(Level::Info, text); });
}

// The next pipeline to make, or none for now.
std::shared_ptr<Pending> next() {
  std::lock_guard lock(g_list_mu);
  if (g_list.empty() && (!g_list_at || Clock::now() - *g_list_at >= kScanEvery)) {
    const u64 left = less(cap().second, g_made.load(kRelaxed));
    g_list = scan(left);
    g_list_at = Clock::now();
    g_scans.fetch_add(1, kRelaxed);
  }
  if (g_list.empty()) return nullptr;
  std::shared_ptr<Pending> p = std::move(g_list.back());
  g_list.pop_back();
  return p;
}

// Takes `p` for this thread to make, as a worker takes one (Queue::pop): under the queue's lock, where a first ask
// queues it, so an ask before sees the pipeline untaken and one after finds it being made and waits for it.
// Whether it took it.
bool take(Pending& p, usize slot) {
  std::lock_guard lock(state().queue_mu);
  if (!p.warmed.load(kRelaxed) || p.made.get() != nullptr || p.asked.load(kRelaxed) != kNotAsked ||
      p.queue_state.load(kRelaxed) != kNotQueued || p.wants_residency())
    return false;
  p.queue_state.store(kMaking, kRelaxed);
  p.maker.store(worker_id(slot), std::memory_order_release);
  return true;
}

// The commit guard of the drawn pipelines is looked at again while it is set (the release sets it for the rest of
// the run): lifted, and said, once the headroom is kResumeMargin past its floor.
void recheck_commit() {
  const auto commit = SystemCommit::sample();
  if (commit && detail::resumes(commit->headroom()) && g_drawn_commit_low.exchange(false, kRelaxed))
    say(Level::Info, std::format("neo pipelines ahead: Windows commit headroom is back past 6 GiB; drawn-pipeline "
                                 "retention resumes headroom_mib={}",
                                 commit->headroom() >> 20));
}

void report(std::string_view when) {
  const u64 made = g_made.load(kRelaxed);
  const auto [budget_mb, cap_n] = cap();
  const u64 then = g_private_at_start.load(kRelaxed);
  say(Level::Info,
      std::format("neo pipelines ahead when=\"{}\" made_and_kept={} pipelines_at_most={} budget_mb={} "
                  "by_the_cap_figure_mb={} process_private_mb_at_start={} process_private_mb_now={} "
                  "first_asks_in_play={} of_them_made_ahead={} misses_given_to_a_worker={} scans={} commit_low={}",
                  when, made, cap_n, budget_mb, (made * detail::kPerPipeline) >> 20, then >> 20,
                  private_bytes().value_or(0) >> 20, g_first_asks.load(kRelaxed), g_hits.load(kRelaxed),
                  g_to_worker.load(kRelaxed), g_scans.load(kRelaxed), g_drawn_commit_low.load(kRelaxed)));
}

// Only this invocation's publication counts. After a release another
// thread may already have published its own ordinary creation.
bool load(Pending& p) {
  if (p.asked.load(kRelaxed) != kNotAsked || p.wants_residency() ||
      !keeps(p.computes(), g_drawn_commit_low.load(kRelaxed))) {
    if (p.release_if_unasked(false))
      notify_done();
    else
      p.make();
    return false;
  }
  // The scan excludes compute and quad variants. Use the actual host
  // description, including its current layout and static sampler places.
  forget_described();
  auto host = detail::load_or_handoff(
      p, [&] { return HostPipeline::make(p.shaders, p.graphics.get(), false); },
      [&](bool released) {
        forget_described();
        if (released)
          notify_done();
        else
          p.make();
      });
  if (!host) return false;
  manifest::note(p.key(), blobs::take_last_name(), samplers::take_run_own());
  if (g_drawn_commit_low.load(kRelaxed) && p.release_if_unasked(false)) {
    g_released.fetch_add(1, kRelaxed);
    notify_done();
    return false;
  }
  const bool published = p.made.set(std::move(host));
  if (published) {
    const u64 kept = g_kept_for_draws.fetch_add(1, kRelaxed) + 1;
    if (kept % kDrawnCommitCheckStride == 0) refresh_drawn_commit_guard();
  }
  notify_done();
  return published;
}

void run(usize slot, bool reports) {
  t_ahead_thread = true;
  register_worker(slot);
  set_own_thread_priority(false);
  std::mutex& lock = g_priority_locks[slot];
  std::atomic<u8>& mark = g_boosted[slot];
  std::optional<bool> raised = false;
  auto said = Clock::now();
  u64 said_made = ~u64{0};
  const auto [budget_mib, cap_n] = cap();
  for (;;) {
    if (reports && Clock::now() - said >= seconds(30) && said_made != g_made.load(kRelaxed)) {
      said = Clock::now();
      said_made = g_made.load(kRelaxed);
      report("so far");
    }
    if (g_made.load(kRelaxed) >= cap_n) {
      if (reports) report("the budget is full");
      return;
    }
    if (g_grown_full.load(kRelaxed)) {
      if (reports) report("the process grew by the budget");
      return;
    }
    if (g_drawn_commit_low.load(kRelaxed)) {
      std::this_thread::sleep_for(seconds(5));
      recheck_commit();
      continue;
    }
    if (detail::stands_back(holding_input(), g_in_wait.load(kRelaxed), g_waiting.load(kRelaxed))) {
      std::this_thread::sleep_for(milliseconds(20));
      continue;
    }
    const std::shared_ptr<Pending> p = next();
    if (p == nullptr) {
      std::this_thread::sleep_for(seconds(2));
      continue;
    }
    if (!take(*p, slot)) continue;
    // Below normal, unless a thread that waits for this pipeline raises it meanwhile; set back after it, as a
    // worker (after_made).
    raised = make::detail::set_own_priority(lock, mark, raised, false,
                                            [](bool normal) { set_own_thread_priority(normal); });
    bool kept;
    {
      const make::detail::Making making(p->maker, worker_id(slot));
      kept = load(*p);
    }
    raised = make::detail::after_made(lock, mark, raised);
    if (kept) {
      {
        std::lock_guard keys(g_made_keys_mu);
        if (!g_made_keys) g_made_keys.emplace();
        g_made_keys->insert(p->key());
      }
      const u64 made_n = g_made.fetch_add(1, kRelaxed) + 1;
      if (made_n % detail::kCheckEvery == 0) {
        refresh_drawn_commit_guard();
        if (detail::grown_past(g_private_at_start.load(kRelaxed), private_bytes(), budget_mib))
          g_grown_full.store(true, kRelaxed);
      }
    }
  }
}

}  // namespace

bool on() {
  static const bool v =
      neo::opt_in(g_asked, "LARP_NEO_PIPELINES_AHEAD", "graphics pipelines made ahead of their first draw and kept") &&
      !make::detail::preload_asked(view(env("LARP_PRELOAD")));
  return v;
}

bool keeps(bool compute, bool commit_low) { return detail::keeps_for(t_ahead_thread, compute, commit_low); }

void first_ask(const std::string& key, bool made) {
  if (!g_started.load(kRelaxed) || holding_input()) return;
  g_first_asks.fetch_add(1, kRelaxed);
  if (made) {
    std::lock_guard keys(g_made_keys_mu);
    if (g_made_keys && g_made_keys->contains(key)) g_hits.fetch_add(1, kRelaxed);
  }
}

bool miss_to_worker(const Pending& p) {
  const bool on_now = miss_switch();
  const bool to_worker = detail::miss_to_worker_for(on_now, p.computes(), holding_input(), g_busy.load(kRelaxed),
                                                    g_workers.load(kRelaxed));
  if (to_worker) g_to_worker.fetch_add(1, kRelaxed);
  return to_worker;
}

void hold_ended() {
  if (!on() || g_started.exchange(true, kRelaxed)) return;
  const auto [mib, cap_n] = cap();
  if (cap_n == 0) {
    say(Level::Info, std::format("neo pipelines ahead: none made, the budget keeps none budget_mb={}", mib));
    return;
  }
  g_private_at_start.store(private_bytes().value_or(0), kRelaxed);
  const std::optional<std::string> named = neo::var("LARP_NEO_PIPELINES_AHEAD_THREADS");
  const usize threads = detail::threads_for(view(named));
  for (usize n = 0; n < threads; ++n) {
    // A slot of the workers' priority table past any worker, so a thread that waits for a pipeline this one is
    // making raises it as it raises a worker (boost_maker).
    const usize slot = kBoostable - 1 - n;
    const bool spawned =
        pipeline::detail::spawn(std::format("larp-neo-ahead-{}", n), [slot, n] { run(slot, n == 0); }, false, 0);
    if (!spawned) say(Level::Warn, "neo pipelines ahead: a thread was not started error=CreateThread failed");
  }
  say(Level::Info, std::format("neo pipelines ahead: started, below normal priority, after the menu's hold threads={}",
                               threads));
}

}  // namespace ahead

std::string key_of_described(std::span<const std::pair<std::string_view, std::string_view>> shaders,
                             std::string_view described) {
  Blake3 key;
  for (const auto& [stage, hash] : shaders) {
    key.update(bytes(stage));
    key.update(bytes(hash));
  }
  key.update(bytes(described));
  return pipeline::detail::hex(std::span<const u8>(key.finish256()).first(16));
}

std::string key_of(std::span<const std::pair<std::string_view, std::string_view>> shaders,
                   const GraphicsState* graphics) {
  return key_of_described(shaders, graphics != nullptr ? graphics->describe() : std::string());
}

std::string quad_key(std::string_view key) {
  std::string text(key);
  text += " quad mask";
  return pipeline::detail::hex(std::span<const u8>(blake3_256(bytes(text))).first(16));
}

Pending::Pending(Shaders shaders_in, std::shared_ptr<const GraphicsState> graphics_in)
    : Pending(std::move(shaders_in), graphics_in,
              graphics_in != nullptr ? graphics_in->describe() : std::string()) {}

Pending::Pending(Shaders shaders_in, std::shared_ptr<const GraphicsState> graphics_in, std::string_view described_in)
    : shaders(std::move(shaders_in)), graphics(std::move(graphics_in)) {
  std::vector<std::pair<std::string_view, std::string_view>> named_shaders;
  named_shaders.reserve(shaders.size());
  for (const auto& s : shaders) named_shaders.emplace_back(s->stage, s->hash);
  key_ = key_of_described(named_shaders, described_in);
}

std::shared_ptr<Pending> Pending::quad_of(const std::shared_ptr<Pending>& base) {
  std::shared_ptr<Pending> p(new Pending());
  p->shaders = base->shaders;
  p->key_ = quad_key(base->key_);
  p->base = base;
  return p;
}

Pending::~Pending() = default;

bool Pending::computes() const noexcept { return shaders.size() == 1 && shaders[0]->stage == "compute"; }

bool Pending::lasting() const noexcept {
  return computes() || std::ranges::any_of(shaders, [](const auto& s) {
           return std::ranges::find(kBakePixelShaders, std::string_view(s->hash)) != kBakePixelShaders.end();
         });
}

bool Pending::claim_inline() {
  // A first draw can arrive after the warmer checked asked, but before
  // it resets kMaking. Waiting for that handoff prevents a lost request.
  std::lock_guard lock(state().queue_mu);
  if (queue_state.load(kRelaxed) != kNotQueued) return false;
  queue_state.store(kMaking, kRelaxed);
  return true;
}

bool Pending::select_warmup(WarmHint hint) {
  // The title may have queued this entry while the history was being read.
  // If a worker already deferred it, the following enqueue must try again.
  if (hint == WarmHint::None) return false;
  std::lock_guard lock(state().queue_mu);
  if (warm_hint.load(kRelaxed) < hint) warm_hint.store(hint, kRelaxed);
  return deferred.exchange(false, kRelaxed);
}

bool Pending::release_if_unasked(bool keep_resident, bool defer) {
  if (keep_resident) return false;
  std::lock_guard lock(state().queue_mu);
  // The worker may have chosen a blob-only path before a resident
  // request arrived. Recheck even on a manifest hit or a finished PSO.
  if (asked.load(kRelaxed) != kNotAsked || (defer && warm_hint.load(kRelaxed) != WarmHint::None) ||
      detail::kept_under_commit_guard(wants_residency(), g_drawn_commit_low.load(kRelaxed)))
    return false;
  warmed.store(!defer, kRelaxed);
  deferred.store(defer, kRelaxed);
  queue_state.store(kNotQueued, kRelaxed);
  return true;
}

bool Pending::release_ahead_miss() {
  std::lock_guard lock(state().queue_mu);
  if (asked.load(kRelaxed) != kNotAsked ||
      detail::kept_under_commit_guard(wants_residency(), g_drawn_commit_low.load(kRelaxed)))
    return false;
  // A family hint may already be set. It requested a warm blob only.
  // Do not poll again or publish a permanent failed result.
  deferred.store(true, kRelaxed);
  warmed.store(false, std::memory_order_release);
  queue_state.store(kNotQueued, kRelaxed);
  return true;
}

// The choice (kept or released) is made under the queue's lock, where a
// first ask queues it (start): an ask before the choice is seen by it, and
// one after finds the pipeline not queued.
void Pending::make() {
  if (made.get() != nullptr) return;
  if (const auto why = left_out(shaders)) {
    LARP_LOG(Info, "gpu", "pipeline: left out", log_arg("pipeline", key_), log_arg("reason", *why));
    (void)made.set(nullptr);
    notify_done();
    return;
  }
  using Host = std::unique_ptr<HostPipeline>;
  const auto host = [&]() -> Host {
    if (base == nullptr) return HostPipeline::make(shaders, graphics.get(), false);
    auto variant = HostPipeline::make(shaders, base->graphics.get(), true);
    if (variant != nullptr)
      LARP_LOG(Debug, "gpu", "quad mask variant: made", log_arg("shaders", named(shaders)),
               log_arg("pixel_stage_added", variant->quad_stage));
    return variant;
  };
  // A graphics pipeline nothing has asked for is made only for its blob
  // (released below), so not at all when its blob is there already
  // (blobs::unless_on_disk). A draw asking for it since makes it now; one
  // asking later finds it released. In resident mode an existing blob must
  // still become a live D3D12 object during warmup, including for a quad mask
  // variant. Graphics pipelines that draws asked for in earlier runs are also
  // kept resident unless opted out or Windows commit headroom is low.
  const bool compute = computes();
  const bool keep_drawn = !compute && keep_drawn_pipeline(key_);
  // A quad mask variant is kept once made, under the same commit guard as
  // the drawn ones: released, each was made again at its first draw, and
  // drawn whole with its base pipeline until then, which shows.
  const bool keep_quad = !compute && detail::keeps_quad_variant(base != nullptr, g_drawn_commit_low.load(kRelaxed));
  // Neighbors and world-load hints share the residency guard, but only
  // creations marked during world load use that mode's budget.
  const bool selected = warm_hint.load(kRelaxed) != WarmHint::None;
  const auto keep_hint = [&] {
    return !compute && detail::kept_under_commit_guard(wants_residency(), g_drawn_commit_low.load(kRelaxed));
  };
  const bool hinted = keep_hint();
  const bool keep_resident = compute || keep_quad || keep_graphics_pipelines() || keep_drawn || hinted;
  const bool warming = needs_blob_only(keep_resident);
  // Avoid producing disk blobs for unseen permutations on a translator change.
  // Use the same locked handoff as a manifest hit. A concurrent first draw wins,
  // and a later first draw takes the normal synchronous creation path.
  const auto eligible_history = []() -> usize {
    // The family scan sees the entire list before scheduling graphics.
    // Worker order must not decide how many leading entries are deferred.
    if (family_profile()) return family_history().ready() ? DrawSeed::min_matches : 0;
    if (!drawn_keys().empty()) return drawn_keys().size();
    return seed_overlap().ready() ? draw_seed().bases.size() : 0;
  };
  if (profile_requested() && !selected && warming && g_hold.load(kRelaxed) && waits_for_all() &&
      keep_drawn_pipelines_enabled() && !async_pipelines_opt_in() && !g_drawn_commit_low.load(kRelaxed) &&
      detail::can_defer_warmup(compute, base != nullptr, keep_resident, eligible_history(),
                               drawn_keys().contains(key_)) && release_if_unasked(keep_resident, true)) {
    g_profile_deferred.fetch_add(1, kRelaxed);
    notify_done();
    return;
  }
  // A pipeline made only for its blob, whose blob the warm manifest names and
  // is on disk, is passed over without being described: no translation, no
  // root signature.
  const std::optional<std::string> expected = warming ? manifest::expected(key_) : std::nullopt;
  const manifest::Warm decision =
      manifest::warm_decision(manifest::mode(), warming, expected.has_value(), expected && blobs::on_disk(*expected));
  const bool skip = decision == manifest::Warm::Skip;
  std::optional<Host> warmed_or_made = detail::warm_or_make(
      skip,
      [&]() -> std::pair<Host, bool> {
        forget_described();
        auto [host_pipeline, passed] = blobs::unless_on_disk(warming, host);
        const auto name = blobs::take_last_name();
        const bool checked =
            decision != manifest::Warm::Verify || !expected || manifest::verified(key_, *expected, name);
        if (host_pipeline != nullptr || passed)
          manifest::note(key_, name, samplers::take_run_own());
        else if (!checked)
          manifest::forget(key_);
        return {std::move(host_pipeline), passed};
      },
      [&] { return release_if_unasked(keep_resident); },
      [&]() -> Host {
        forget_described();
        Host host_pipeline = host();
        if (host_pipeline != nullptr) manifest::note(key_, blobs::take_last_name(), samplers::take_run_own());
        return host_pipeline;
      });
  // Passed over and released: only now is it not made.
  const auto [passed_over, skipped] = detail::passed_over_counted(skip, !warmed_or_made.has_value());
  if (passed_over) blobs::count_passed_over();
  if (skipped) manifest::count_skipped();
  if (!warmed_or_made) {
    notify_done();
    return;
  }
  Host host_pipeline = std::move(*warmed_or_made);
  if (host_pipeline == nullptr || !release_if_unasked(keep_resident)) {
    const bool is_made = host_pipeline != nullptr;
    const bool kept_for_hint = hinted || keep_hint();
    if (kept_for_hint && is_made && warm_hint.load(kRelaxed) == WarmHint::World)
      g_world_load_kept.fetch_add(1, kRelaxed);
    const u64 prev = (compute ? g_kept_compute : g_kept_for_draws).fetch_add(is_made ? 1 : 0, kRelaxed);
    if ((keep_drawn || keep_quad || kept_for_hint) && is_made && (prev + 1) % kDrawnCommitCheckStride == 0)
      refresh_drawn_commit_guard();
    (void)made.set(std::move(host_pipeline));
  } else {
    g_released.fetch_add(1, kRelaxed);
    host_pipeline.reset();
  }
  notify_done();
}

std::shared_ptr<Pending> shared(std::shared_ptr<Pending> p) {
  State& s = state();
  std::lock_guard lock(s.shared_mu);
  auto& entry = s.shared[p->key()];
  if (entry == nullptr) entry = std::move(p);
  return entry;
}

std::shared_ptr<Pending> created(std::shared_ptr<Pending> p) {
  static std::once_flag listed_once;
  std::call_once(listed_once, listed);
  g_created[p->computes() ? 1 : 0].fetch_add(1, kRelaxed);
  auto one = shared(std::move(p));
  // The world's load (after the menu's hold, before the render phases): kept
  // once made (LARP_KEEP_WORLD_LOAD=1, opt-in). Otherwise these are made and
  // let go with nothing asking, and the world's first frames make them again
  // at their draws.
  if (keep_world_load() && !one->computes() &&
      detail::in_world_load(g_phases_hooked.load(kRelaxed), g_hold.load(kRelaxed), g_phases_done.load(kRelaxed),
                            g_hold_ended_ms.load(kRelaxed), now_ms()))
    (void)detail::mark_world_load(*one, g_world_load_marked, g_drawn_commit_low, refresh_drawn_commit_guard);
  enqueue(one);
  // LARP_QUAD_PREWARM: a creation before the render phases (the menu's set,
  // the world's load) has its quad mask variant queued with it, so that the
  // hold and the load make both, and keep it. `shared` and the queue hand
  // back the one already queued or made, so a variant is never queued twice.
  if (!g_phases_done.load(kRelaxed) && one->graphics != nullptr &&
      (quad_prewarm() || seeded_quad(one)) && one->graphics->takes_quad_mask()) {
    const auto quad = shared(Pending::quad_of(one));
    if (quad->made.get() == nullptr) {
      enqueue(quad);
      g_quad_at_creation.fetch_add(1, kRelaxed);
    }
  }
  return one;
}

const HostPipeline* ready(const std::shared_ptr<Pending>& p) { return detail::ready_with(p, ReadyCalls{}); }

u64 waiting() noexcept { return g_waiting.load(kRelaxed); }
u64 making_now() noexcept { return g_busy.load(kRelaxed) + g_here_now.load(kRelaxed); }

void feed_watchdog_at(usize at) {
  const usize active = detail::active_heartbeat(at, feeder);
  g_heartbeat.store(active, kRelaxed);
  LARP_LOG(Info, "gpu", "pipelines: full waits supported by the watchdog feeder", log_arg("on", active != 0));
}

// From its first creation of a pipeline until the workers' queue has been
// empty for kHoldEmptyMs with the listed pipelines queued. The title's menu
// shows and its world does not start; the menu's own first batch is created
// within seconds of the first creation, far faster than the workers make it,
// so a queue that long empty has no more coming before a button is pressed.
// Held once: the pipelines the title creates later are made beside the title.
bool holding_input() noexcept { return g_hold.load(kRelaxed); }

// Called on the title's thread where the title itself waits for all its
// pipeline jobs, at the end of the routine that builds its render phases:
// that routine's constructors create the title's second batch after the
// start is pressed, and then wait with no limit for the console's compiles;
// here a creation returns at once, so that wait would be over at once and
// the world start with the batch still being made.
void wait_until_all_made() {
  const auto began = Clock::now();
  const u64 queued = g_waiting.load(kRelaxed);
  if (!waits_for_all()) {
    // The title built its phases. Leave the remaining work with the
    // workers, as when no extra render-phase wait was installed.
    g_phases_done.store(true, kRelaxed);
    LARP_LOG(Warn, "gpu", "pipelines: no watchdog feed, skipping the extra render-phase wait",
             log_arg("queued", queued));
    return;
  }
  g_at_phases.store(true, kRelaxed);
  while (g_waiting.load(kRelaxed) > 0) Sleep(50);
  g_at_phases.store(false, kRelaxed);
  g_phases_done.store(true, kRelaxed);
  LARP_LOG(Info, "gpu",
           "pipelines: the title's render phases are built, it was held until every queued pipeline was made",
           log_arg("queued_at_its_start", queued), log_arg("ms", millis(since(began))));
  if (keep_world_load())
    LARP_LOG(Info, "gpu", "pipelines (LARP_KEEP_WORLD_LOAD): the world's load is over",
             log_arg("world_load_kept", g_world_load_kept.load(kRelaxed)),
             log_arg("world_load_marked", g_world_load_marked.load(kRelaxed)));
}

void render_phases_hooked() { g_phases_hooked.store(true, kRelaxed); }

void note_gameplay_frames(u64 frames) noexcept {
  g_non_gameplay_windows.store(0, kRelaxed);
  g_gameplay_frames.fetch_add(frames, kRelaxed);
}

void note_non_gameplay_window() noexcept {
  if (g_non_gameplay_windows.fetch_add(1, kRelaxed) + 1 >= 3) g_gameplay_frames.store(0, kRelaxed);
}

bool world_loaded() noexcept { return g_phases_done.load(kRelaxed) && g_gameplay_frames.load(kRelaxed) >= 120; }

void configure_graphics_pipeline_residency(bool keep) {
  u8 unset = 0;
  if (!g_keep_graphics.compare_exchange_strong(unset, keep ? u8{2} : u8{1}, kRelaxed)) return;
  LARP_LOG(Info, "gpu", "pipelines: graphics pipeline residency", log_arg("keep_graphics_pipelines", keep));
  if (!keep) return;
  if (const auto commit = SystemCommit::sample())
    commit->report(kStartupCommitHeadroomBytes, "startup");
  else
    LARP_LOG(Warn, "gpu", "resident graphics pipelines: could not read Windows system commit");
}

ProgressPanel progress_panel(u64 made, u64 of, bool loading_cache) {
  ProgressPanel panel;
  if (loading_cache) {
    panel.title_key = "overlay.loading_pipelines";
    panel.title = "Loading cached pipelines";
  }
  panel.count = std::to_string(made) + " / " + std::to_string(of);
  panel.count_column =
      panel.count.size() > panel.columns ? u16{0} : static_cast<u16>(panel.columns - panel.count.size());
  panel.filled = of == 0 ? u16{0xffff} : static_cast<u16>(made * 0xffff / of);
  return panel;
}

namespace detail {

std::optional<bool> Queue::push(const std::shared_ptr<Pending>& p, u8 priority) {
  const u8 prev = p->queue_state.load(kRelaxed);
  if (prev >= priority) return std::nullopt;
  p->queue_state.store(priority, kRelaxed);
  (priority == kRequested ? requested : p->computes() ? compute_queued : queued).push_back(p);
  return prev == kNotQueued;
}

void Queue::push_front_requested(const std::shared_ptr<Pending>& p) { requested.push_front(p); }

std::shared_ptr<Pending> Queue::pop(usize worker) {
  const auto take = [](std::deque<std::shared_ptr<Pending>>& line, u8 standing) -> std::shared_ptr<Pending> {
    while (!line.empty()) {
      std::shared_ptr<Pending> p = std::move(line.front());
      line.pop_front();
      if (p->queue_state.load(kRelaxed) == standing) return p;
    }
    return nullptr;
  };
  // A requested entry can have been claimed by a title thread (claim).
  std::shared_ptr<Pending> p = take(requested, kRequested);
  // A queued entry can have been asked for since, and claimed.
  if (p == nullptr) p = take(compute_queued, kQueued);
  if (p == nullptr) p = take(queued, kQueued);
  if (p != nullptr) {
    p->queue_state.store(kMaking, kRelaxed);
    p->maker.store(worker_id(worker), std::memory_order_release);
  }
  return p;
}

BudgetedWait budgeted_wait(bool lasting, bool is_quad_variant, bool dropped_once, std::optional<milliseconds> budget,
                           bool quad_variant_waits) {
  if (lasting) return {BudgetedWait::DefaultPath, {}};
  if (is_quad_variant && !quad_variant_waits) return {BudgetedWait::SkipQuadVariant, {}};
  if (budget && is_quad_variant) return {BudgetedWait::SkipQuadVariant, {}};
  if (budget && !dropped_once) return {BudgetedWait::Wait, *budget};
  return {BudgetedWait::DefaultPath, {}};
}

std::optional<milliseconds> parse_wait_budget(std::optional<std::string_view> raw) {
  if (!raw) return std::nullopt;
  const auto ms = parse_u64(trim(*raw));
  if (!ms || *ms == 0) return std::nullopt;
  return milliseconds(*ms);
}

bool parse_keep_drawn_pipelines(std::optional<std::string_view> value) {
  if (!value) return true;
  const std::string v = lower(trim(*value));
  return !(v == "0" || v == "off" || v == "false" || v == "no");
}

bool mark_world_load(Pending& p, std::atomic<u64>& marked, const std::atomic<bool>& commit_low, void (*refresh)()) {
  const auto eligible = [&](u64 n) {
    return world_load_may_mark(n, commit_low.load(kRelaxed)) && p.made.get() == nullptr && !p.wants_residency() &&
           p.asked.load(kRelaxed) == kNotAsked;
  };
  // The cap is a multiple of the sample stride. Once full, stop sampling.
  for (;;) {
    const u64 seen = marked.load(kRelaxed);
    if (!eligible(seen)) return false;
    if (seen % kDrawnCommitCheckStride == 0) refresh();
    // Recheck after sampling outside the queue lock. Other creations may
    // have taken the last slot or brought us to the next sample boundary.
    std::lock_guard lock(state().queue_mu);
    const u64 n = marked.load(kRelaxed);
    if (!eligible(n)) return false;
    if (n != seen && n % kDrawnCommitCheckStride == 0) continue;
    p.warm_hint.store(WarmHint::World, kRelaxed);
    p.deferred.store(false, kRelaxed);
    marked.store(n + 1, kRelaxed);
    return true;
  }
}

bool parse_keep_world_load(std::optional<std::string_view> value) { return value && trim(*value) == "1"; }
bool parse_quad_prewarm(std::optional<std::string_view> value) { return value && trim(*value) == "1"; }

std::optional<usize> asked_workers(std::optional<std::string_view> value, usize logical) {
  if (!value) return std::nullopt;
  const std::string v = lower(trim(*value));
  if (v == "low") return std::max<usize>(logical / 4, 1);
  if (v == "medium" || v == "med") return std::max<usize>(logical / 2, 2);
  if (v == "high") return std::clamp<usize>(logical * 3 / 4, 2, 24);
  if (v == "max" || v == "full") return std::clamp<usize>(logical, 2, 32);
  const auto n = parse_u64(v);
  if (!n) return std::nullopt;
  return static_cast<usize>(std::clamp<u64>(*n, 1, 32));
}

std::optional<usize> worker_stack(std::optional<std::string_view> value, bool on_wine) {
  const auto mb = value ? parse_u64(trim(*value)) : std::nullopt;
  if (!mb) return on_wine ? std::optional<usize>(usize{64} << 20) : std::nullopt;
  if (*mb == 0) return std::nullopt;
  return static_cast<usize>(std::min<u64>(*mb, 1024)) << 20;
}

bool parse_raise_in_hold(std::optional<std::string_view> value) {
  if (!value) return false;
  const std::string v = lower(trim(*value));
  return v == "normal" || v == "1";
}

// kBoostChecking is stored before `still_making` looks, as the worker gives
// the pipeline up (Making) before it looks at the mark (after_made), all
// sequentially consistent: either the worker sees a mark and waits for the
// lock to clear it, or `still_making` sees the pipeline given up and the mark
// returns to kBoostNone with no raise. The lock-free fast path only skips on
// kBoostRaised, so a stale waiter checking an already-finished pipeline never
// causes a concurrent live waiter or boost_on_pop to skip raising.
bool raise_marked(std::mutex& lock, std::atomic<u8>& mark, const std::function<bool()>& still_making,
                  const std::function<bool()>& raise) {
  if (mark.load(std::memory_order_acquire) == kBoostRaised) return false;
  std::lock_guard held(lock);
  if (mark.load(kRelaxed) == kBoostRaised) return false;
  mark.store(kBoostChecking);
  if (still_making() && raise()) {
    mark.store(kBoostRaised);
    return true;
  }
  mark.store(kBoostNone);
  return false;
}

std::optional<bool> after_made(std::mutex& lock, std::atomic<u8>& mark, std::optional<bool> raised) {
  if (mark.load() == kBoostNone) return raised;
  std::lock_guard held(lock);
  return mark.exchange(kBoostNone) == kBoostRaised ? std::nullopt : raised;
}

std::optional<bool> set_own_priority(std::mutex& lock, std::atomic<u8>& mark, std::optional<bool> raised, bool want,
                                     const std::function<void(bool)>& set) {
  if (raised == std::optional<bool>(want)) return raised;
  std::lock_guard held(lock);
  if (mark.load(kRelaxed) == kBoostRaised) return raised;
  set(want);
  return want;
}

bool boost_on_pop(std::mutex& lock, std::atomic<u8>& mark, const Pending& p, const std::function<bool()>& raise) {
  return p.asked.load(kRelaxed) != kNotAsked && raise_marked(lock, mark, [] { return true; }, raise);
}

bool boost_maker_in(const Pending& p, std::span<std::mutex> locks, std::span<std::atomic<u8>> marks,
                    const std::function<bool(usize)>& raise) {
  const auto target = [&] { return boost_target(p.maker.load(), p.made.get() != nullptr); };
  const auto i = target();
  if (!i || *i >= locks.size() || *i >= marks.size()) return false;
  return raise_marked(locks[*i], marks[*i], [&] { return target() == i; }, [&] { return raise(*i); });
}

std::pair<std::vector<std::string>, std::vector<std::string>> parse_leave_out(std::optional<std::string_view> value) {
  std::vector<std::string> hashes, invalid;
  const std::string_view text = value.value_or(std::string_view());
  for (usize at = 0; at <= text.size();) {
    const usize comma = std::min(text.find(',', at), text.size());
    const std::string_view token = trim(text.substr(at, comma - at));
    at = comma + 1;
    if (token.empty()) continue;
    const std::string hash = lower(token.starts_with("0x") || token.starts_with("0X") ? token.substr(2) : token);
    const bool hex = hash.size() == 16 && std::ranges::all_of(hash, [](char c) {
      return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
    if (!hex)
      invalid.emplace_back(token);
    else if (std::ranges::find(hashes, hash) == hashes.end())
      hashes.push_back(hash);
  }
  return {std::move(hashes), std::move(invalid)};
}

bool preload_asked(std::optional<std::string_view> value) {
  if (!value) return false;
  const std::string v = lower(trim(*value));
  return v == "1" || v == "on" || v == "true" || v == "yes";
}

u64 flush_limit_s(std::optional<std::string_view> value) {
  const auto parsed = value ? parse_u64(trim(*value)) : std::nullopt;
  return parsed.value_or(kPreloadFlushS);
}

Counts counts() noexcept {
  Counts c;
  c.finished = g_finished.load(kRelaxed);
  c.made_here = g_made_here.load(kRelaxed);
  c.kept_for_draws = g_kept_for_draws.load(kRelaxed);
  c.kept_compute = g_kept_compute.load(kRelaxed);
  c.released = g_released.load(kRelaxed);
  c.created_graphics = g_created[0].load(kRelaxed);
  c.created_compute = g_created[1].load(kRelaxed);
  c.workers = g_workers.load(kRelaxed);
  c.feeds = g_feeds.load(kRelaxed);
  c.world_load_kept = g_world_load_kept.load(kRelaxed);
  c.boosts = g_boosts.load(kRelaxed);
  c.quad_at_creation = g_quad_at_creation.load(kRelaxed);
  return c;
}

bool listed_queued() noexcept { return g_listed_queued.load(std::memory_order_acquire); }

void set_hold_empty_ms(u32 ms) noexcept { g_hold_empty_ms.store(ms, kRelaxed); }

void forget_shared() {
  State& s = state();
  std::lock_guard lock(s.shared_mu);
  s.shared.clear();
}

bool async_pipelines_asked(std::optional<std::string_view> value) {
  if (!value) return false;
  const std::string v = lower(switches::detail::trimmed(*value));
  return v == "1" || v == "true" || v == "yes" || v == "on";
}

void set_phases_done(bool done) noexcept { g_phases_done.store(done, kRelaxed); }

void forget_world_frames() noexcept {
  g_gameplay_frames.store(0, kRelaxed);
  g_non_gameplay_windows.store(0, kRelaxed);
}

}  // namespace detail

}  // namespace larp::gpu::pipeline::make

namespace larp::gpu::pipeline {

u64 making() noexcept { return make::waiting(); }

std::array<u64, 4> host_counts() noexcept {
  return {blobs::made(), blobs::loaded(), make::making_now(), make::waiting()};
}

void feed_watchdog_at(usize at) { make::feed_watchdog_at(at); }
bool holding_input() noexcept { return make::holding_input(); }
void wait_until_all_made() { make::wait_until_all_made(); }
void render_phases_hooked() { make::render_phases_hooked(); }
void configure_graphics_pipeline_residency(bool keep) { make::configure_graphics_pipeline_residency(keep); }
void note_gameplay_frames(u64 frames) noexcept { make::note_gameplay_frames(frames); }
void note_non_gameplay_window() noexcept { make::note_non_gameplay_window(); }

}  // namespace larp::gpu::pipeline
