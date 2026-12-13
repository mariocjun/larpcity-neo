// Debug statistics for candidate texture bindings. See skinstat.h.
#include "larp/gpu/skinstat.h"

#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <format>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "larp/core/log.h"
#include "larp/gpu/frame.h"

namespace larp::gpu::skinstat {
namespace {

constexpr std::string_view kModule = "larp_gpu::skinstat";

// A stretch of frames with no read (or no write) after which the next one is
// logged as beginning again.
constexpr u64 kGap = 16;

struct Seen {
  // Since the last line.
  u64 reads = 0;
  u64 writes = 0;
  // Since the texture was first seen.
  u64 all_reads = 0;
  u64 all_writes = 0;
  u64 unwritten_reads = 0;
  std::optional<u64> first_read;
  std::optional<u64> first_write;
  u64 last_read = 0;
  u64 last_write = 0;
};

struct Registry {
  std::mutex mu;
  std::unordered_map<usize, Seen> seen;
};

// A host texture may be destroyed during process teardown.
Registry& registry() {
  static Registry* const state = new Registry;
  return *state;
}

std::string some(const std::optional<u64>& value) {
  return value ? std::format("Some({})", *value) : std::string("None");
}

// A count per frame as Rust's `{:.1}`/`{:.2}` prints it: `NaN` and `inf`, not
// the C library's `nan`/`inf`, when `frames` is zero.
std::string per_frame(u64 n, double frames, int decimals) {
  const double value = static_cast<double>(n) / frames;
  if (std::isnan(value)) return "NaN";
  if (std::isinf(value)) return value > 0 ? "inf" : "-inf";
  return std::format("{:.{}f}", value, decimals);
}

template <class F>
void with(usize resource, u64 frame, F&& f) {
  if (resource == 0) return;
  const std::lock_guard lock(registry().mu);
  f(registry().seen[resource], frame);
}

}  // namespace

namespace detail {

void reset() {
  const std::lock_guard lock(registry().mu);
  registry().seen.clear();
}

void read_at(usize resource, u64 frame) {
  with(resource, frame, [&](Seen& seen, u64 at) {
    if (!seen.first_read || at > seen.last_read + kGap) {
      log_text(Level::Debug, kModule,
               std::format("skin candidate SRV series starts id={} frame={} frames_since_last_srv={} "
                           "uav_bindings={} last_uav_frame={}",
                           resource, at,
                           seen.first_read ? std::format("Some({})", at - seen.last_read) : std::string("None"),
                           seen.all_writes,
                           seen.first_write ? some(seen.last_write) : std::string("None")));
    }
    if (seen.all_writes == 0) ++seen.unwritten_reads;
    if (!seen.first_read) seen.first_read = at;
    seen.last_read = at;
    ++seen.reads;
    ++seen.all_reads;
  });
}

void written_at(usize resource, u64 frame) {
  with(resource, frame, [&](Seen& seen, u64 at) {
    if (!seen.first_write || at > seen.last_write + kGap) {
      log_text(Level::Debug, kModule,
               std::format("skin candidate UAV series starts id={} frame={} frames_since_last_uav={} "
                           "srv_bindings={} srv_before_uav={}",
                           resource, at,
                           seen.first_write ? std::format("Some({})", at - seen.last_write) : std::string("None"),
                           seen.all_reads, seen.unwritten_reads));
    }
    if (!seen.first_write) seen.first_write = at;
    seen.last_write = at;
    ++seen.writes;
    ++seen.all_writes;
  });
}

std::vector<std::string> lines(double frames) {
  const std::lock_guard lock(registry().mu);
  std::vector<std::pair<usize, Seen*>> order;
  order.reserve(registry().seen.size());
  for (auto& [resource, seen] : registry().seen) order.emplace_back(resource, &seen);
  std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  std::vector<std::string> out;
  out.reserve(order.size());
  for (auto& [resource, seen] : order) {
    const u64 reads = std::exchange(seen->reads, 0);
    const u64 writes = std::exchange(seen->writes, 0);
    out.push_back(std::format(
        "  skin candidate {} bindings per frame, SRV {}, UAV {}. Totals "
        "SRV {}, UAV {}, SRV before any UAV {}. First SRV frame {}, first UAV frame {}, "
        "last UAV frame {}",
        resource, per_frame(reads, frames, 1), per_frame(writes, frames, 2), seen->all_reads,
        seen->all_writes, seen->unwritten_reads, some(seen->first_read), some(seen->first_write), seen->last_write));
  }
  return out;
}

}  // namespace detail

bool is(const D3D12_RESOURCE_DESC& desc) noexcept {
  const u32 format = static_cast<u32>(desc.Format);
  return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.Width == 256 && desc.Height == 256 &&
         desc.MipLevels == 1 && format >= 23 && format <= 25 &&
         (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0;
}

u32 identify(const D3D12_RESOURCE_DESC& desc, bool debug) noexcept {
  if (!debug || !is(desc)) return 0;
  static std::atomic<u32> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

void forget(usize resource) {
  if (resource == 0) return;
  const std::lock_guard lock(registry().mu);
  registry().seen.erase(resource);
}

void read(usize resource) {
  detail::read_at(resource, frame::current());
}

void written(usize resource) {
  detail::written_at(resource, frame::current());
}

void line(double frames) {
  for (const std::string& text : detail::lines(frames)) log_text(Level::Debug, kModule, text);
}

}  // namespace larp::gpu::skinstat
