// larp core: structured, rate-limited, non-blocking log (design §8.1).
//
// Each call site owns a static LogSite with a token bucket, so a hot site
// that fires a million times a minute costs one atomic test per call once
// its budget is spent, and the suppressed count is reported when it next
// speaks. Records go into a bounded lock-free MPSC queue (Vyukov); a writer
// thread formats and writes them. A full queue drops the record and counts
// the drop: the log never blocks the caller.
#pragma once

#include <initializer_list>
#include <atomic>
#include <cstring>
#include <span>
#include <string_view>
#include <type_traits>

#include "larp/core/base.h"
#include "larp/core/platform.h"

namespace larp {

enum class Level : u8 { Error, Warn, Info, Debug, Trace };

struct LogSite {
  const char* module;
  const char* message;
  Level level;
  u8 burst;         // tokens available at once
  u16 per_second;   // refill rate; 0 = unlimited
  std::atomic<i32> tokens{-1};  // -1: not yet initialised
  std::atomic<u64> refill_ns{0};
  std::atomic<u32> suppressed{0};
};

enum class ArgTag : u8 { None, I64, U64, F64, Bool, Hex, Text };

struct LogArg {
  ArgTag tag = ArgTag::None;
  const char* name = nullptr;
  u64 bits = 0;
  std::string_view text;  // copied (truncated to kMaxText) when the record is queued
};

inline constexpr usize kMaxArgs = 6;
inline constexpr usize kMaxText = 96;

template <class T>
LogArg log_arg(const char* name, const T& v) noexcept {
  LogArg a;
  a.name = name;
  if constexpr (std::is_same_v<T, bool>) {
    a.tag = ArgTag::Bool;
    a.bits = v ? 1 : 0;
  } else if constexpr (std::is_floating_point_v<T>) {
    a.tag = ArgTag::F64;
    const double d = static_cast<double>(v);
    static_assert(sizeof d == sizeof a.bits);
    std::memcpy(&a.bits, &d, sizeof d);
  } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
    a.tag = ArgTag::I64;
    a.bits = static_cast<u64>(static_cast<i64>(v));
  } else if constexpr (std::is_integral_v<T> || std::is_enum_v<T>) {
    a.tag = ArgTag::U64;
    a.bits = static_cast<u64>(v);
  } else if constexpr (std::is_convertible_v<const T&, std::string_view>) {
    a.tag = ArgTag::Text;
    a.text = std::string_view(v);
  } else if constexpr (std::is_pointer_v<T>) {
    a.tag = ArgTag::Hex;
    a.bits = reinterpret_cast<uptr>(v);
  } else {
    static_assert(sizeof(T) == 0, "unsupported log argument type");
  }
  return a;
}

struct LogOptions {
  Path file;               // empty: stderr only
  Level cap = Level::Info; // records above this level are dropped at the site
  bool json = false;       // one JSON object per line instead of key=value
  bool echo_stderr = true;
  usize queue_records = 8192;  // rounded up to a power of two
};

void log_init(const LogOptions& options) noexcept;
// Writes out everything queued so far (waits for the writer). Call before exit.
void log_flush() noexcept;
void log_shutdown() noexcept;

// Site filter: level cap and token bucket. Lock-free.
[[nodiscard]] bool log_pass(LogSite& site) noexcept;
// Queues a record; never blocks. Arguments beyond kMaxArgs are dropped.
void log_emit(LogSite& site, std::span<const LogArg> args) noexcept;
inline void log_emit_list(LogSite& site, std::initializer_list<LogArg> args) noexcept {
  log_emit(site, std::span<const LogArg>(args.begin(), args.size()));
}

// Macro sites have a fixed number of arguments. Reject a lost field at
// compile time. Keep the original queue size and lifetime of temporaries.
inline void log_emit_checked(LogSite& site) noexcept { log_emit(site, {}); }
template <usize N>
inline void log_emit_checked(LogSite& site, const LogArg (&args)[N]) noexcept {
  static_assert(N <= kMaxArgs, "Split the diagnostic into shorter records");
  log_emit(site, args);
}

// A preformatted line for a latency-sensitive caller. The site must have
// static storage. Copies the message before returning, using the space for
// text arguments. An oversized line is replaced with a visible diagnostic.
// An empty line uses site.message. Honors the level cap without a token
// bucket, skips an inactive logger and counts a full queue as a drop.
// As for log_emit, finish producers before calling log_shutdown.
inline constexpr usize kMaxQueuedText = kMaxArgs * kMaxText;
void log_queued_text(LogSite& site, std::string_view text) noexcept;

// A line whose module and text are made at run time (the Rust GPU layer's
// `tracing` lines, larp/ffi/rust_gpu.h): same line form and level cap as a
// site's record, no token bucket. Written by the caller, not through the
// queue, so it can stand a few records before ones queued just before it
// (the times tell); it never waits for the writer.
void log_text(Level level, std::string_view module, std::string_view text) noexcept;
// The level cap in effect (LogOptions::cap; Info before log_init).
[[nodiscard]] Level log_cap() noexcept;

struct LogStats {
  u64 written, dropped_full, suppressed_by_sites;
};
[[nodiscard]] LogStats log_stats() noexcept;

// The last lines written, as many bytes of them as `out` holds (the newest
// last; the lines are kept in log_ring.h's ring). Returns bytes copied.
usize log_tail(std::span<char> out) noexcept;

#define LARP_KV(x) ::larp::log_arg(#x, x)
#define LARP_LOG_RATE(lvl, burst_, rate_, module_, msg_, ...)                                     \
  do {                                                                                            \
    static ::larp::LogSite larp_site_{module_, msg_, ::larp::Level::lvl, burst_, rate_};          \
    if (::larp::log_pass(larp_site_)) {                                                           \
      /* One full-expression, so a temporary an argument views (a std::string */                \
      /* returned by a call) lives until log_emit has copied its text.        */                \
      ::larp::log_emit_checked(larp_site_ __VA_OPT__(, {__VA_ARGS__}));                           \
    }                                                                                             \
  } while (0)
// Default budget: bursts of 20, then 5 a second per site.
#define LARP_LOG(lvl, module_, msg_, ...) LARP_LOG_RATE(lvl, 20, 5, module_, msg_ __VA_OPT__(, ) __VA_ARGS__)
// Exactly once per process.
#define LARP_LOG_ONCE(lvl, module_, msg_, ...) LARP_LOG_RATE(lvl, 1, 0xFFFF, module_, msg_ __VA_OPT__(, ) __VA_ARGS__)

}  // namespace larp
