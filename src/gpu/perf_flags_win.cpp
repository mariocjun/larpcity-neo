#include "larp/gpu/perf_flags.h"

#include <windows.h>

#include <atomic>
#include <string>

#include "larp/core/log.h"

namespace larp::gpu::perf_flags {
namespace {

// What a test forced: 0 nothing, 1 off, 2 on.
std::atomic<u8> g_forced[static_cast<usize>(Flag::Count)];

bool blank(char c) noexcept { return c == ' ' || (c >= '\t' && c <= '\r'); }

// The environment's answer for `var`, said in the log.
bool read(const char* var, const char* label, bool default_on = true) {
  char value[64];
  const DWORD n = GetEnvironmentVariableA(var, value, sizeof value);
  const auto setting = n > 0 && n < sizeof value ? std::optional{std::string_view(value, n)} : std::nullopt;
  const bool on = default_on ? flag_on(setting) : opted_in(setting);
  const std::string text = std::string("perf: ") + label + " (" + var + ")";
  log_text(Level::Info, "larp_gpu::perf_flags", text + (on ? " on=true" : " on=false"));
  return on;
}

bool answer(Flag flag, bool from_environment) noexcept {
  const u8 forced = g_forced[static_cast<usize>(flag)].load(std::memory_order_relaxed);
  return forced == 0 ? from_environment : forced == 2;
}

}  // namespace

bool flag_on(std::optional<std::string_view> value) noexcept {
  if (!value) return true;
  std::string_view v = *value;
  while (!v.empty() && blank(v.front())) v.remove_prefix(1);
  while (!v.empty() && blank(v.back())) v.remove_suffix(1);
  if (v == "0") return false;
  if (v.size() != 3) return true;
  const auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; };
  return !(lower(v[0]) == 'o' && lower(v[1]) == 'f' && lower(v[2]) == 'f');
}

bool opted_in(std::optional<std::string_view> value) noexcept {
  auto v = value.value_or("");
  while (!v.empty() && blank(v.front())) v.remove_prefix(1);
  while (!v.empty() && blank(v.back())) v.remove_suffix(1);
  return v == "1" || (v.size() == 2 && (v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N'));
}

bool opt_early_copy_signal() {
  static const bool on = read("LARP_OPT_EARLY_COPY_SIGNAL", "signal copies before upload cleanup", false);
  return answer(Flag::OptEarlyCopySignal, on);
}

bool opt_feed_cursor() {
  static const bool on = read("LARP_OPT_FEED_CURSOR", "amortize partial heap drains", false);
  return answer(Flag::OptFeedCursor, on);
}

bool fast_heap_tables() {
  static const bool on = read("LARP_FAST_HEAP_TABLES", "fast heap table cache");
  return answer(Flag::FastHeapTables, on);
}

bool opt_copy_batch() {
  static const bool on = read("LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing");
  return answer(Flag::OptCopyBatch, on);
}

bool opt_view_mirror() {
  static const bool on = read("LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path");
  return answer(Flag::OptViewMirror, on);
}

bool opt_list_reuse() {
  static const bool on = read("LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path");
  return answer(Flag::OptListReuse, on);
}

bool opt_release_held() {
  static const bool on = read("LARP_OPT_RELEASE_HELD", "non-blocking release_held + bounded COM reaper");
  return answer(Flag::OptReleaseHeld, on);
}

bool opt_skip_untouched_lists() {
  static const bool on = read("LARP_OPT_SKIP_UNTOUCHED_LISTS", "skip submitting untouched title command lists");
  return answer(Flag::OptSkipUntouchedLists, on);
}

bool record_priority_ab(std::optional<std::string_view> value) noexcept {
  auto v = value.value_or("");
  while (!v.empty() && blank(v.front())) v.remove_prefix(1);
  while (!v.empty() && blank(v.back())) v.remove_suffix(1);
  return v.size() == 2 && (v[0] == 'a' || v[0] == 'A') && (v[1] == 'b' || v[1] == 'B');
}

bool opt_copy_feeder() {
  static const bool on = read("LARP_OPT_COPY_FEEDER", "fed heap copies sent between submissions");
  return answer(Flag::OptCopyFeeder, on);
}

bool opt_fence_wait() {
  static const bool on = read("LARP_OPT_FENCE_WAIT", "title fence wait");
  return answer(Flag::OptFenceWait, on);
}

namespace detail {
void force(Flag flag, std::optional<bool> on) noexcept {
  g_forced[static_cast<usize>(flag)].store(on ? (*on ? u8{2} : u8{1}) : u8{0}, std::memory_order_relaxed);
}
}  // namespace detail

}  // namespace larp::gpu::perf_flags
