// apps/larp agility_pe.h: agility.rs's tests (at 06c7b857, with upstream larp
// #5195 and #5584), on a synthetic PE32+ as the Rust builds it.
#include <cstring>
#include <optional>
#include <string_view>
#include <vector>

#include "check.h"
#include "../../../apps/larp/agility_pe.h"

using namespace larp;
namespace ag = larp::app::agility;

namespace {

void put16(std::vector<u8>& b, usize at, u16 v) { std::memcpy(b.data() + at, &v, 2); }
void put32(std::vector<u8>& b, usize at, u32 v) { std::memcpy(b.data() + at, &v, 4); }
void put_text(std::vector<u8>& b, usize at, std::string_view text) {
  // With its NUL, as the Rust's b"...\0".
  std::memcpy(b.data() + at, text.data(), text.size());
  b[at + text.size()] = 0;
}

// A file version `1.<sdk>.2.0` as `VS_FIXEDFILEINFO` holds it.
std::vector<u8> fixed(u32 major, u32 minor) {
  std::vector<u8> bytes(32 + 16, 0);
  put32(bytes, 32, 0xFEEF04BDu);
  put32(bytes, 36, 0x00010000u);
  put32(bytes, 40, (major << 16) | minor);
  put32(bytes, 44, 0x00020000u);
  return bytes;
}

// A synthetic minimal PE32+ with one section mapping rva `va` (and the export
// directory built at it) to file offset 0x200, `size` bytes.
std::vector<u8> synthetic_pe(u32 va, u32 size) {
  constexpr usize pe = 0x80, raw = 0x200;
  constexpr usize optional = pe + 24;
  constexpr usize table = optional + 120;  // SizeOfOptionalHeader
  std::vector<u8> dll(raw + size, 0);
  put32(dll, 0x3c, pe);
  std::memcpy(dll.data() + pe, "PE\0\0", 4);
  put16(dll, pe + 6, 1);           // NumberOfSections
  put16(dll, pe + 20, 120);        // SizeOfOptionalHeader
  put16(dll, optional, 0x20b);     // PE32+
  put32(dll, optional + 108, 16);  // NumberOfRvaAndSizes
  put32(dll, optional + 112, va);  // export directory rva
  // ... and the size of its fixed part (the tables after it hold the names;
  // a forwarded target lands here, where a string is).
  put32(dll, optional + 116, 0x28);
  // One name, "D3D12SDKVersion", whose function points at the value. Only
  // what fits inside the section is written: a section whose end wraps u32
  // holds no export data, and the parser must refuse it.
  const auto at = [&](u32 rva) { return raw + static_cast<usize>(rva - va); };
  const auto fits = [&](u32 rva, usize n) { return at(rva) + n <= dll.size(); };
  const auto w32 = [&](u32 rva, u32 v) {
    if (fits(rva, 4)) put32(dll, at(rva), v);
  };
  w32(va + 20, 1);          // NumberOfFunctions
  w32(va + 24, 1);          // NumberOfNames
  w32(va + 28, va + 0x28);  // AddressOfFunctions
  w32(va + 32, va + 0x2c);  // AddressOfNames
  w32(va + 36, va + 0x30);  // AddressOfNameOrdinals
  w32(va + 0x28, va + 0x42);
  w32(va + 0x2c, va + 0x32);
  if (fits(va + 0x30, 2)) put16(dll, at(va + 0x30), 0);  // ordinal 0
  if (fits(va + 0x32, 16)) put_text(dll, at(va + 0x32), "D3D12SDKVersion");
  w32(va + 0x42, 620);
  // The single section header: VirtualSize, VirtualAddress, SizeOfRawData,
  // PointerToRawData.
  put32(dll, table + 8, size);
  put32(dll, table + 12, va);
  put32(dll, table + 16, size);
  put32(dll, table + 20, raw);
  return dll;
}

// `synthetic_pe`'s field at `at`, patched in a test.
std::vector<u8> with16(std::vector<u8> dll, usize at, u16 v) {
  put16(dll, at, v);
  return dll;
}
std::vector<u8> with32(std::vector<u8> dll, usize at, u32 v) {
  put32(dll, at, v);
  return dll;
}

constexpr usize kTable = 0x80 + 24 + 120;

// A second section after the first: va 0x2000, 0x40 bytes, at file offset
// 0x260; `bytes` (0x40 of them) appended to the file as its raw data.
void add_second_section(std::vector<u8>& dll, const std::vector<u8>& bytes) {
  put16(dll, 0x80 + 6, 2);  // NumberOfSections
  const usize sec1 = kTable + 40;
  put32(dll, sec1 + 8, 0x40);
  put32(dll, sec1 + 12, 0x2000);
  put32(dll, sec1 + 16, 0x40);
  put32(dll, sec1 + 20, 0x260);
  dll.insert(dll.end(), bytes.begin(), bytes.end());
}

}  // namespace

TEST(agility_runtimes_are_read_by_their_file_version) {
  CHECK(ag::agility_version(fixed(1, 620)) == 620u);
  CHECK(ag::agility_version(fixed(1, 614)) == 614u);
}

TEST(agility_a_system_file_version_is_no_agility_runtime) {
  CHECK(!ag::agility_version(fixed(10, 0)).has_value());
  const std::string_view text = "no version here";
  CHECK(!ag::agility_version({reinterpret_cast<const u8*>(text.data()), text.size()}).has_value());
}

TEST(agility_a_file_that_is_no_pe_exports_no_version) {
  CHECK(!ag::exported_sdk_version(std::vector<u8>(256, 0)).has_value());
  CHECK(!ag::exported_sdk_version(std::vector<u8>{'M', 'Z'}).has_value());
}

TEST(agility_a_well_formed_synthetic_pe32_exports_its_version) {
  CHECK(ag::exported_sdk_version(synthetic_pe(0x1000, 0x60)) == 620u);
}

TEST(agility_a_section_whose_end_wraps_u32_exports_no_version) {
  // `va + size` overflows u32: no match rather than a wrapped one.
  CHECK(!ag::exported_sdk_version(synthetic_pe(0xFFFF'FFFFu - 8, 16)).has_value());
}

// Upstream larp #5195.

TEST(agility_an_optional_header_too_short_for_a_data_directory_exports_no_version) {
  // SizeOfOptionalHeader under 120 bytes: the export directory's bytes are
  // the section table's there, so none is named.
  CHECK(!ag::exported_sdk_version(with16(synthetic_pe(0x1000, 0x60), 0x80 + 20, 112)).has_value());
}

TEST(agility_no_data_directories_exports_no_version) {
  CHECK(!ag::exported_sdk_version(with32(synthetic_pe(0x1000, 0x60), 0x98 + 108, 0)).has_value());
}

TEST(agility_an_empty_export_directory_exports_no_version) {
  // No rva, and no size, are both "no directory".
  CHECK(!ag::exported_sdk_version(with32(synthetic_pe(0x1000, 0x60), 0x98 + 112, 0)).has_value());
  CHECK(!ag::exported_sdk_version(with32(synthetic_pe(0x1000, 0x60), 0x98 + 116, 0)).has_value());
}

TEST(agility_a_name_whose_ordinal_is_past_the_function_table_exports_no_version) {
  // One function slot, so ordinal 1 picks none. (Read anyway, it would be
  // the next table's bytes.)
  CHECK(!ag::exported_sdk_version(with16(synthetic_pe(0x1000, 0x60), 0x200 + 0x30, 1)).has_value());
}

TEST(agility_a_directory_with_no_functions_exports_no_version) {
  // NumberOfNames still says one, but a name can only pick a function slot,
  // and there are none.
  CHECK(!ag::exported_sdk_version(with32(synthetic_pe(0x1000, 0x60), 0x200 + 20, 0)).has_value());
}

TEST(agility_an_inflated_name_count_is_bounded_by_the_mapped_name_table) {
  CHECK(ag::exported_sdk_version(with32(synthetic_pe(0x1000, 0x60), 0x200 + 24, 0xFFFF'FFFFu)) == 620u);
}

TEST(agility_multiple_names_may_alias_one_function) {
  std::vector<u8> dll = synthetic_pe(0x1000, 0xa0);
  const u32 va = 0x1000;
  // Two name pointers and two ordinal entries both select function 0.
  put32(dll, 0x200 + 24, 2);
  put32(dll, 0x200 + 28, va + 0x90);
  put32(dll, 0x200 + 32, va + 0x60);
  put32(dll, 0x200 + 36, va + 0x68);
  put32(dll, 0x200 + 0x60, va + 0x70);
  put32(dll, 0x200 + 0x64, va + 0x80);
  put16(dll, 0x200 + 0x68, 0);
  put16(dll, 0x200 + 0x6a, 0);
  put_text(dll, 0x200 + 0x70, "Alias");
  put_text(dll, 0x200 + 0x80, "D3D12SDKVersion");
  put32(dll, 0x200 + 0x90, va + 0x98);
  put32(dll, 0x200 + 0x98, 620);
  CHECK(ag::exported_sdk_version(dll) == 620u);
}

TEST(agility_a_forwarded_name_exports_no_version) {
  // The function's target lands inside the export directory, where a
  // forwarder name ("KERNEL32.Sleep") is a string, not the export's address
  // (PE/COFF 6.3.2).
  const u32 inside = 0x1000 + 8;  // the directory's TimeDateStamp field
  CHECK(!ag::exported_sdk_version(with32(synthetic_pe(0x1000, 0x60), 0x200 + 0x28, inside)).has_value());
}

// Upstream larp #5584.

TEST(agility_an_inflated_name_count_without_the_export_stops_at_the_table_end) {
  // Before, a count of 0xFFFFFFFF walked every one of those names whenever
  // `D3D12SDKVersion` was absent.
  std::vector<u8> dll = synthetic_pe(0x1000, 0x60);
  put32(dll, 0x200 + 24, 0xFFFF'FFFFu);
  put_text(dll, 0x200 + 0x32, "OtherExportName");
  CHECK(!ag::exported_sdk_version(dll).has_value());
}

TEST(agility_a_target_in_a_sections_unbacked_virtual_tail_does_not_read_the_next_section) {
  // Section 0 has VirtualSize (0x100) > SizeOfRawData (0x60), followed on
  // disk by section 1 at file offset 0x260 holding 620. A target at
  // `va + 0x60` lies in section 0's zero-filled tail and must not map onto
  // section 1's raw bytes.
  std::vector<u8> dll = synthetic_pe(0x1000, 0x60);
  put32(dll, kTable + 8, 0x100);  // section 0's VirtualSize
  std::vector<u8> sec1(0x40, 0);
  put32(sec1, 0, 620);
  add_second_section(dll, sec1);
  put32(dll, 0x200 + 0x28, 0x1060);  // function 0 into section 0's tail
  CHECK(!ag::exported_sdk_version(dll).has_value());
}

TEST(agility_a_target_straddling_section_end_does_not_read_the_next_section) {
  // A 4-byte value starting 2 bytes before the end of section 0 must not
  // take its last 2 bytes from section 1.
  std::vector<u8> dll = synthetic_pe(0x1000, 0x60);
  const u32 value = 620;
  u8 bytes[4];
  std::memcpy(bytes, &value, 4);
  dll[0x25e] = bytes[0];
  dll[0x25f] = bytes[1];
  std::vector<u8> sec1(0x40, 0);
  sec1[0] = bytes[2];
  sec1[1] = bytes[3];
  add_second_section(dll, sec1);
  put32(dll, 0x200 + 0x28, 0x105e);
  CHECK(!ag::exported_sdk_version(dll).has_value());
}

TEST(agility_raw_padding_and_zero_virtual_size_sections_follow_pe_bounds) {
  // VirtualSize 0 falls back to SizeOfRawData.
  CHECK(ag::exported_sdk_version(with32(synthetic_pe(0x1000, 0x60), kTable + 8, 0)) == 620u);
  // SizeOfRawData > VirtualSize (file alignment padding, as in real Windows
  // DLLs): exports inside VirtualSize work, while targets in the raw padding
  // past VirtualSize are refused.
  std::vector<u8> padded = synthetic_pe(0x1000, 0x60);
  padded.resize(0x200 + 0x200, 0);
  put32(padded, kTable + 16, 0x200);
  CHECK(ag::exported_sdk_version(padded) == 620u);
  put32(padded, 0x260, 620);
  put32(padded, 0x200 + 0x28, 0x1060);
  CHECK(!ag::exported_sdk_version(padded).has_value());
}
