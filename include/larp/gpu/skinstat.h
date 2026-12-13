// Debug-only accounting for textures matching a possible skin update target.
// These events describe CPU binding requests in recording order. Cached
// bindings can serve multiple draws. A UAV binding alone proves no write.
#pragma once

#include <string>
#include <vector>

#include "larp/core/base.h"

struct D3D12_RESOURCE_DESC;

namespace larp::gpu::skinstat {

// Recognize possible skin textures by shape and format. Use an anonymous
// ID for each host texture lifetime, with zero reserved for no tracking.
[[nodiscard]] bool is(const D3D12_RESOURCE_DESC& desc) noexcept;
[[nodiscard]] u32 identify(const D3D12_RESOURCE_DESC& desc, bool debug) noexcept;
void forget(usize resource);
void read(usize resource);
void written(usize resource);
void line(double frames);

namespace detail {

// Forgets every texture seen (tests).
void reset();

// The lines `line` logs, taking the per-frame binding counts (tests).
[[nodiscard]] std::vector<std::string> lines(double frames);

// `read` and `written` at an explicit frame (tests).
void read_at(usize resource, u64 frame);
void written_at(usize resource, u64 frame);

}  // namespace detail

}  // namespace larp::gpu::skinstat
