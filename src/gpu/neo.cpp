#include "larp/gpu/neo.h"

#include <cstdlib>
#include <format>
#include <mutex>

#include "larp/core/switch.h"

namespace larp::gpu::neo {
namespace {

constexpr std::string_view kModule = "larp_gpu::neo";

NeoCalls g_calls;
// Held while a switch is read and said, as OnceLock::get_or_init.
std::mutex g_read_lock;
Switch g_fast_heap_pass{0};

bool same_ascii_case(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  const auto lower = [](char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c; };
  for (usize i = 0; i < a.size(); ++i)
    if (lower(a[i]) != lower(b[i])) return false;
  return true;
}

template <class F>
bool read_once(Switch& cell, F read) {
  if (const u8 v = cell.load(std::memory_order_acquire); v != 0) return v == 2;
  const std::lock_guard lock(g_read_lock);
  if (const u8 v = cell.load(std::memory_order_acquire); v != 0) return v == 2;
  const bool on = read();
  cell.store(on ? 2 : 1, std::memory_order_release);
  return on;
}

}  // namespace

bool asked_on(std::optional<std::string_view> value) noexcept {
  if (!value) return false;
  const std::string_view v = switches::detail::trimmed(*value);
  return v == "1" || same_ascii_case(v, "on");
}

bool left_on(std::optional<std::string_view> value) noexcept {
  if (!value) return true;
  const std::string_view v = switches::detail::trimmed(*value);
  return v != "0" && !same_ascii_case(v, "off");
}

std::optional<u64> mib(std::optional<std::string_view> value) noexcept {
  if (!value) return std::nullopt;
  std::string_view v = switches::detail::trimmed(*value);
  if (v.starts_with('+')) v.remove_prefix(1);
  if (v.empty()) return std::nullopt;
  u64 n = 0;
  for (const char c : v) {
    if (c < '0' || c > '9') return std::nullopt;
    const u64 d = static_cast<u64>(c - '0');
    if (n > (~u64{0} - d) / 10) return std::nullopt;
    n = n * 10 + d;
  }
  constexpr u64 kMost = u64{1} << 20;
  return n < kMost ? n : kMost;
}

void set_neo_calls(const NeoCalls& calls) noexcept { g_calls = calls; }
const NeoCalls& neo_calls() noexcept { return g_calls; }

std::optional<std::string> var(std::string_view name) {
  if (g_calls.var != nullptr) return g_calls.var(name);
  const std::string n(name);
  const char* v = std::getenv(n.c_str());  // NOLINT(concurrency-mt-unsafe): read once per switch
  if (v == nullptr) return std::nullopt;
  return std::string(v);
}

void say(Level level, std::string_view module, std::string_view text) {
  if (g_calls.say != nullptr) {
    g_calls.say(level, module, text);
    return;
  }
  log_text(level, module, text);
}

bool opt_in(Switch& cell, std::string_view name, std::string_view label) {
  return read_once(cell, [&] {
    const std::optional<std::string> v = var(name);
    const bool on = asked_on(v ? std::optional<std::string_view>(*v) : std::nullopt);
    say(Level::Info, kModule, std::format("neo: {} ({}, off unless 1) on={}", label, name, on));
    return on;
  });
}

bool opt_out(Switch& cell, std::string_view name, std::string_view label) {
  return read_once(cell, [&] {
    const std::optional<std::string> v = var(name);
    const bool on = left_on(v ? std::optional<std::string_view>(*v) : std::nullopt);
    say(Level::Info, kModule, std::format("neo: {} ({}, on unless 0) on={}", label, name, on));
    return on;
  });
}

bool fast_heap_pass_enabled() {
  return opt_in(g_fast_heap_pass, "LARP_NEO_FAST_HEAP_PASS", "fast heap buffer pass");
}

namespace detail {
void reset_fast_heap_pass() noexcept { g_fast_heap_pass.store(0, std::memory_order_release); }
}  // namespace detail

}  // namespace larp::gpu::neo
