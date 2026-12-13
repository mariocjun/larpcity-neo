#include "larp/shader/dxbc.h"

#include <algorithm>
#include <cstring>
#include <format>

#include "larp/shader/rule_trace.h"

namespace larp::shader {

std::string ShaderError::message() const {
  switch (kind) {
    case NotDxbc: return "not a DXBC container";
    case Malformed: return std::format("malformed shader: {}", reason);
    case Isa: return std::format("GFX10 code at {:#x}: {}", offset, reason);
    case Unsupported: return std::format("GFX10 code at {:#x}: {} is not supported", offset, reason);
  }
  return {};
}

std::string FourCC::text() const {
  std::string s;
  for (const u8 c : b) s += (c >= 0x21 && c <= 0x7E) ? static_cast<char>(c) : '.';
  return s;
}

namespace detail {
template <class T>
std::expected<T, ShaderError> at(std::span<const u8> data, usize at) {
  if (at > data.size() || data.size() - at < sizeof(T)) return std::unexpected(ShaderError::malformed("truncated"));
  T v;
  std::memcpy(&v, data.data() + at, sizeof(T));
  return v;
}
std::expected<u16, ShaderError> u16_at(std::span<const u8> data, usize a) { return at<u16>(data, a); }
std::expected<u32, ShaderError> u32_at(std::span<const u8> data, usize a) { return at<u32>(data, a); }
std::expected<u64, ShaderError> u64_at(std::span<const u8> data, usize a) { return at<u64>(data, a); }
}  // namespace detail

namespace {
constexpr usize kHeaderSize = 0x20;
constexpr usize kMaxParts = 256;
// Rust's slice.get(start..end).
std::optional<std::span<const u8>> get(std::span<const u8> data, usize start, usize end) {
  if (start > end || end > data.size()) return std::nullopt;
  return data.subspan(start, end - start);
}
}  // namespace

std::expected<Container, ShaderError> Container::parse(std::span<const u8> data) {
  trace::record_rule(trace::RuleId::P0_Container);
  if (data.size() < kHeaderSize || std::memcmp(data.data(), "DXBC", 4) != 0)
    return std::unexpected(ShaderError::not_dxbc());
  Container c;
  std::memcpy(c.digest.data(), data.data() + 4, 16);
  LARP_TRY_LET(major, detail::u16_at(data, 0x14));
  LARP_TRY_LET(minor, detail::u16_at(data, 0x16));
  LARP_TRY_LET(total32, detail::u32_at(data, 0x18));
  const usize total = total32;
  if (total > data.size() || total < kHeaderSize)
    return std::unexpected(ShaderError::malformed("container size disagrees with data"));
  data = data.first(total);
  LARP_TRY_LET(count32, detail::u32_at(data, 0x1C));
  const usize count = count32;
  if (count > kMaxParts) return std::unexpected(ShaderError::malformed("implausible part count"));
  c.parts.reserve(count);
  for (usize i = 0; i < count; ++i) {
    LARP_TRY_LET(off32, detail::u32_at(data, kHeaderSize + 4 * i));
    const usize offset = off32;
    const auto head = get(data, offset, offset + 4);
    if (!head) return std::unexpected(ShaderError::malformed("part header out of bounds"));
    FourCC f;
    std::memcpy(f.b.data(), head->data(), 4);
    LARP_TRY_LET(size32, detail::u32_at(data, offset + 4));
    const auto body = get(data, offset + 8, offset + 8 + size32);
    if (!body) return std::unexpected(ShaderError::malformed("part data out of bounds"));
    c.parts.push_back(Part{f, offset, *body});
  }
  c.major = major;
  c.minor = minor;
  c.size = total;
  c.raw = data;
  return c;
}

const Part* Container::part(FourCC f) const noexcept {
  for (const auto& p : parts)
    if (p.fourcc == f) return &p;
  return nullptr;
}

std::expected<DxilProgram, ShaderError> DxilProgram::parse(std::span<const u8> part) {
  LARP_TRY_LET(version, detail::u32_at(part, 0));
  LARP_TRY_LET(dwords, detail::u32_at(part, 4));
  const u64 size = static_cast<u64>(dwords) * 4;
  if (size > part.size() || size < 24)
    return std::unexpected(ShaderError::malformed("program size disagrees with part size"));
  part = part.first(static_cast<usize>(size));
  if (std::memcmp(part.data() + 8, "DXIL", 4) != 0) return std::unexpected(ShaderError::malformed("missing DXIL magic"));
  LARP_TRY_LET(dxil_version, detail::u32_at(part, 12));
  LARP_TRY_LET(offset, detail::u32_at(part, 16));
  LARP_TRY_LET(len, detail::u32_at(part, 20));
  const usize start = 8 + static_cast<usize>(offset);
  const auto bitcode = get(part, start, start + len);
  if (!bitcode) return std::unexpected(ShaderError::malformed("bitcode out of bounds"));
  static constexpr u8 kMagic[4] = {0x42, 0x43, 0xC0, 0xDE};
  if (bitcode->size() < 4 || std::memcmp(bitcode->data(), kMagic, 4) != 0)
    return std::unexpected(ShaderError::malformed("bitcode lacks LLVM magic"));
  const auto prefix = get(part, 24, start);
  if (!prefix) return std::unexpected(ShaderError::malformed("bitcode offset too small"));
  DxilProgram p;
  p.kind = static_cast<ShaderKind>(static_cast<u16>(version >> 16));
  p.sm_major = static_cast<u8>((version >> 4) & 0xF);
  p.sm_minor = static_cast<u8>(version & 0xF);
  p.dxil_version = dxil_version;
  p.bitcode = *bitcode;
  p.prefix = *prefix;
  p.trailer = part.subspan(start + len);
  return p;
}

XboxExtras DxilProgram::xbox_extras() const noexcept {
  static constexpr u8 kXdat[4] = {'X', 'D', 'A', 'T'}, kXbop[4] = {'x', 'b', 'o', 'p'};
  XboxExtras e;
  e.xdat = prefix.size() >= 4 && std::memcmp(prefix.data(), kXdat, 4) == 0;
  e.xbop = std::ranges::search(trailer, std::span<const u8>(kXbop)).size() != 0;
  return e;
}

}  // namespace larp::shader
