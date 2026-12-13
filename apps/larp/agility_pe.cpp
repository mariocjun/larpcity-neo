// The two reads of a `D3D12Core.dll` agility.cpp makes (port of apps/larp
// agility.rs `agility_version` and `exported_sdk_version`, with upstream larp
// #5195 and #5584).
#include "agility_pe.h"

#include <algorithm>
#include <cstring>

namespace larp::app::agility {

namespace {

std::optional<u16> u16_in(std::span<const u8> b, usize at) {
  if (at > b.size() || b.size() - at < 2) return std::nullopt;
  u16 v;
  std::memcpy(&v, b.data() + at, 2);
  return v;
}

std::optional<u32> u32_in(std::span<const u8> b, usize at) {
  if (at > b.size() || b.size() - at < 4) return std::nullopt;
  u32 v;
  std::memcpy(&v, b.data() + at, 4);
  return v;
}

}  // namespace

std::optional<u32> agility_version(std::span<const u8> dll) {
  const u8 signature[4] = {0xBD, 0x04, 0xEF, 0xFE};
  for (usize at = 0; at + 4 <= dll.size(); ++at) {
    if (std::memcmp(dll.data() + at, signature, 4) != 0) continue;
    const std::optional<u32> most = u32_in(dll, at + 8);
    if (!most) return std::nullopt;
    const u32 major = *most >> 16, minor = *most & 0xffff;
    if (major == 1 && minor >= 600) return minor;
    return std::nullopt;
  }
  return std::nullopt;
}

std::optional<u32> exported_sdk_version(std::span<const u8> dll) {
  const std::optional<u32> pe_at = u32_in(dll, 0x3c);
  if (!pe_at) return std::nullopt;
  const usize pe = *pe_at;
  if (pe > dll.size() || dll.size() - pe < 4 || std::memcmp(dll.data() + pe, "PE\0\0", 4) != 0) return std::nullopt;
  const std::optional<u16> section_count = u16_in(dll, pe + 6);
  const usize optional = pe + 24;
  // PE32+ only: the export directory is the first of its data directories.
  if (!section_count || u16_in(dll, optional) != u16{0x20b}) return std::nullopt;
  // An optional header too short to hold the count of directories and the
  // first one (108 and 112) ends before them: the bytes after it are the
  // section table's, so nothing there names a directory.
  const std::optional<u16> header = u16_in(dll, pe + 20);
  if (!header || *header < 120) return std::nullopt;
  const usize table = optional + *header;
  // No data directory is named (the field is padding, or holds none).
  const std::optional<u32> directories = u32_in(dll, optional + 108);
  if (!directories || *directories < 1) return std::nullopt;
  const std::optional<u32> exports_rva = u32_in(dll, optional + 112), exports_size = u32_in(dll, optional + 116);
  // A zero (or empty) directory exports nothing.
  if (!exports_rva || !exports_size || *exports_rva == 0 || *exports_size == 0) return std::nullopt;
  const usize sections = std::min<usize>(*section_count, (dll.size() > table ? dll.size() - table : 0) / 40);

  // The file-backed bytes of `rva`'s section from `rva` on. Raw padding past a
  // nonzero VirtualSize is not mapped into memory, and virtual bytes past
  // SizeOfRawData are zero-filled (not in the file), so bounding each lookup
  // to the section's backed span keeps an rva or a read of several bytes from
  // spilling into the next section. A section a field of which is unusable is
  // passed over, as the Rust's `find_map` does.
  const auto slice_at = [&](u32 rva) -> std::optional<std::span<const u8>> {
    for (usize i = 0; i < sections; ++i) {
      const usize s = table + i * 40;
      const std::optional<u32> size = u32_in(dll, s + 8), va = u32_in(dll, s + 12), raw_size = u32_in(dll, s + 16),
                               raw = u32_in(dll, s + 20);
      if (!size || !va || !raw_size || !raw) continue;
      // A corrupt or hostile header can hold a `va` near the top whose end
      // wraps: no match then.
      if (u64{*va} + std::max(*size, *raw_size) > 0xffff'ffffull) continue;
      const u32 backed = *size != 0 ? std::min(*size, *raw_size) : *raw_size;
      if (rva < *va) continue;
      const u32 delta = rva - *va;
      if (delta >= backed) continue;
      const u64 start = u64{*raw} + delta;
      const u64 len = backed - delta;
      if (start > 0xffff'ffffull || start > dll.size() || dll.size() - start < len) continue;
      return dll.subspan(static_cast<usize>(start), static_cast<usize>(len));
    }
    return std::nullopt;
  };

  const std::optional<std::span<const u8>> exports = slice_at(*exports_rva);
  if (!exports || exports->size() < 40) return std::nullopt;
  // NumberOfFunctions, NumberOfNames, AddressOfFunctions, AddressOfNames,
  // AddressOfNameOrdinals (at 20, 24, 28, 32 and 36).
  const usize functions = *u32_in(*exports, 20);
  // Names may alias the same function, so NumberOfNames can exceed
  // NumberOfFunctions. The walk is bounded by the mapped name and ordinal
  // tables, so a hostile count cannot spin past them when the export is
  // absent; the ordinal check bounds the function slot picked.
  const usize raw_count = *u32_in(*exports, 24);
  const std::optional<std::span<const u8>> functions_table = slice_at(*u32_in(*exports, 28));
  const std::optional<std::span<const u8>> names_table = slice_at(*u32_in(*exports, 32));
  const std::optional<std::span<const u8>> ordinals_table = slice_at(*u32_in(*exports, 36));
  if (!functions_table || !names_table || !ordinals_table) return std::nullopt;
  const usize count = std::min({raw_count, names_table->size() / 4, ordinals_table->size() / 2});
  // The directory's own bytes hold forwarder names (`KERNEL32.Sleep`), so a
  // target that lands inside them is a forwarder, not the export.
  const u64 forwarders = u64{*exports_rva} + *exports_size;
  if (forwarders > 0xffff'ffffull) return std::nullopt;
  const auto forwarded = [&](u32 rva) { return rva >= *exports_rva && rva < forwarders; };
  for (usize i = 0; i < count; ++i) {
    const std::optional<std::span<const u8>> name = slice_at(*u32_in(*names_table, 4 * i));
    if (!name || name->size() < 16 || std::memcmp(name->data(), "D3D12SDKVersion\0", 16) != 0) continue;
    const usize ordinal = *u16_in(*ordinals_table, 2 * i);
    if (ordinal >= functions) continue;
    const std::optional<u32> target = u32_in(*functions_table, 4 * ordinal);
    if (!target || forwarded(*target)) continue;
    const std::optional<std::span<const u8>> value = slice_at(*target);
    if (!value) continue;
    if (const std::optional<u32> version = u32_in(*value, 0)) return version;
  }
  return std::nullopt;
}

}  // namespace larp::app::agility
