// What apps/larp agility.cpp reads from a `D3D12Core.dll`, apart from it so
// the tests can reach it without the program's own `D3D12SDKVersion` export.
#pragma once

#include <optional>
#include <span>

#include "larp/core/base.h"

namespace larp::app::agility {

// The Agility SDK version of a `D3D12Core.dll` (its file version is
// `1.<sdk>.<patch>.0`, e.g. 1.620.2.0): from its `VS_FIXEDFILEINFO`.
[[nodiscard]] std::optional<u32> agility_version(std::span<const u8> dll);

// The `D3D12SDKVersion` a `D3D12Core.dll` exports (a PE32+ data export).
//
// A file beside the program or in System32 is read, so a truncated or corrupt
// one is refused rather than misread: every table and every entry is checked
// against the header that describes it (PE/COFF 6.3.2), a target inside the
// export directory is a forwarder name, not the export's address, and every
// read stays inside the file-backed bytes of the section it starts in
// (upstream larp #5195, #5584).
[[nodiscard]] std::optional<u32> exported_sdk_version(std::span<const u8> dll);

}  // namespace larp::app::agility
