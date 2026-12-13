#pragma once

#include "larp/shader/emit/emit.h"

namespace larp::shader::emit::by_hash {

// Neo #324 and #325 (LiquidChrist). Reusing the integer clamps here triggers a fault
// during AMD compute pipeline creation. Keep the arithmetic and loads.
inline bool keep_integer_calls(u64 program) noexcept {
  if (program != 0xc1ee'e35d'bc50'a9efull) return false;
#ifdef LARP_CPP_AMD
  // Keep the AMD package protected even before an adapter is known.
  return true;
#else
  // A generic build may select AMD or encounter an adapter reporting
  // NVIDIA with a 64-lane maximum. Keep this decision in step with the
  // capability check used for SDK layout, even with an explicit layout.
  return host_amd() || nvidia_wave64(host_vendor(), host_max_wave());
#endif
}

}  // namespace larp::shader::emit::by_hash
