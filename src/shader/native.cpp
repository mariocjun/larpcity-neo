#include "larp/shader/native.h"

#include <algorithm>
#include <cstring>

#include "larp/formats/deflate.h"
#include "larp/shader/dxbc.h"
#include "larp/shader/emit/by_hash.h"
#include "larp/shader/rule_trace.h"

namespace larp::shader {

std::optional<std::vector<u8>> NativeProgram::patched_code() const {
  trace::record_rule(trace::RuleId::P1_NativeExtract);
  std::vector<u8> out = code;
  if (!emit::by_hash::replace_code(out)) return std::nullopt;
  if (const auto* ps = std::get_if<PsIo>(&io)) {
    for (const ExportPatch& patch : ps->patches) {
      const usize at = usize{patch.offset} * 4;
      for (usize i = 0; i < patch.code.size(); ++i) {
        const usize to = at + 4 * i;
        if (to + 4 > out.size()) return std::nullopt;
        const u32 word = patch.code[i];
        for (usize k = 0; k < 4; ++k) out[to + k] = static_cast<u8>(word >> (8 * k));
      }
    }
  }
  return out;
}

std::pair<std::array<std::optional<u8>, 3>, std::optional<u8>> ComputeIo::system_sgprs() const noexcept {
  u8 next = user_sgprs();
  const auto take = [&](u32 bit) -> std::optional<u8> {
    if ((rsrc2 >> bit & 1) == 0) return std::nullopt;
    return next++;
  };
  std::array<std::optional<u8>, 3> ids;
  ids[0] = take(7);
  ids[1] = take(8);
  ids[2] = take(9);
  const auto info = take(10);
  return {ids, info};
}

u8 ComputeIo::initialized_sgprs() const noexcept {
  const auto [ids, info] = system_sgprs();
  u8 end = 0;
  for (const auto& s : ids)
    if (s) end = std::max(end, static_cast<u8>(*s + 1));
  if (info) end = std::max(end, static_cast<u8>(*info + 1));
  return static_cast<u8>(std::max(end, user_sgprs()) + (rsrc2 & 1));
}

namespace {

constexpr usize kXdatOffset = 0x18;
constexpr usize kMaxXdatEntries = 64;
constexpr u32 kKindNative = 0x0d;
constexpr u32 kXbchVersion = 3;
constexpr u64 kXbchHeader = 0x18;
constexpr u32 kFssmVersion = 0x101;
constexpr usize kFssmHeader = 0x10;
constexpr u64 kGraphicsSlotCount = 6;
// Where each stage's record offset sits in the FSSM payload.
constexpr std::pair<HwStage, usize> kSlots[] = {
    {HwStage::Ls, 0x08}, {HwStage::Hs, 0x10}, {HwStage::Es, 0x18}, {HwStage::Gs, 0x20},
    {HwStage::Vs, 0x28}, {HwStage::Ps, 0x30}, {HwStage::Ms, 0x48}, {HwStage::Cs, 0x60},
};
constexpr u64 kAbsent = 0xDEAD'BEEF'DEAD'BEEF;
constexpr u64 kRecordSize = 0x54;
constexpr usize kRecordFlags = 0x14;
constexpr u32 kFlagWave32 = 1u << 5;
constexpr usize kRecordRegs = 0x50;
constexpr usize kRecordLayout = 0x28;
constexpr usize kRecordUsed = 0x30;
constexpr usize kRecordCounts = 0x38;
constexpr u64 kEntrySize = 20;
constexpr u32 kMaxSemantics = 32;
constexpr usize kPsInputs = 0x24;
constexpr usize kPsInputCount = 0x124;
constexpr usize kPsInputAddr = 0x134;
constexpr usize kPsDbShaderControl = 0x138;
constexpr usize kPsPatchSize = 0x148;
constexpr usize kPsPatches = 0x14c;
constexpr usize kPatchSlotDwords = 10;
// The variant that exports every channel as a raw 32-bit value.
constexpr usize kPatchFull = 9;
constexpr usize kPatchBytes = 4 + 10 * kPatchSlotDwords * 4;
constexpr usize kMrts = 8;
constexpr usize kVsInputs = 0x24;
constexpr usize kVsInputCount = 0xc4;
constexpr usize kVsOutputs = 0xc8;
constexpr usize kVsOutputCount = 0x188;
constexpr usize kCsRsrc2 = 0x24;
constexpr usize kCsThreads = 0x28;
constexpr usize kRecordLds = 0x4c;
constexpr usize kMsClipCntl = 0x194;
constexpr usize kMsInfo = 0x448;
// Unpacked blobs are a few KiB; refuse to allocate for absurd sizes.
constexpr u64 kMaxUnpacked = 16u << 20;

using Bytes = std::span<const u8>;
std::unexpected<ShaderError> malformed(std::string_view why) { return std::unexpected(ShaderError::malformed(why)); }

// data[offset..offset + len] with untrusted 64-bit bounds.
std::optional<Bytes> bytes(Bytes data, u64 offset, u64 len) {
  if (offset > data.size() || len > data.size() - offset) return std::nullopt;
  return data.subspan(static_cast<usize>(offset), static_cast<usize>(len));
}
bool magic(Bytes data, const char (&m)[5]) { return data.size() >= 4 && std::memcmp(data.data(), m, 4) == 0; }
u32 le32(const u8* e) {
  u32 v;
  std::memcpy(&v, e, 4);
  return v;
}

// Some iff the zlib stream is whole and inflates to exactly `expected` bytes.
std::optional<std::vector<u8>> inflate_zlib_exact(Bytes source, usize expected) {
  std::vector<u8> out(expected);
  const auto n = deflate::zlib_inflate(source, out);
  if (!n || *n != expected) return std::nullopt;
  return out;
}

std::expected<std::vector<u8>, ShaderError> unpack(Bytes blob) {
  if (!magic(blob, "XBCH")) return malformed("native blob lacks XBCH magic");
  LARP_TRY_LET(version, detail::u32_at(blob, 4));
  if (version != kXbchVersion) return malformed("unknown XBCH version");
  LARP_TRY_LET(packed, detail::u64_at(blob, 8));
  LARP_TRY_LET(unpacked, detail::u64_at(blob, 16));
  if (unpacked > kMaxUnpacked) return malformed("implausible XBCH unpacked size");
  const auto stream = bytes(blob, kXbchHeader, packed);
  if (!stream) return malformed("XBCH stream out of bounds");
  auto out = inflate_zlib_exact(*stream, static_cast<usize>(unpacked));
  if (!out) return malformed("XBCH stream does not inflate to its stated size");
  return std::move(*out);
}

// The entries of `size` bytes from `at`, with their count at `count_at`.
std::expected<Bytes, ShaderError> semantics(Bytes data, usize at, usize size, usize count_at) {
  LARP_TRY_LET(count, detail::u32_at(data, count_at));
  if (count > kMaxSemantics) return malformed("implausible semantic count");
  const auto b = bytes(data, at, static_cast<u64>(size) * count);
  if (!b) return malformed("stage data out of bounds");
  return *b;
}

std::expected<StageIo, ShaderError> ps_io(Bytes data, usize code_len) {
  LARP_TRY_LET(entries, semantics(data, kPsInputs, 8, kPsInputCount));
  PsIo io;
  for (usize i = 0; i + 8 <= entries.size(); i += 8) {
    const u8* e = entries.data() + i;
    io.inputs.push_back(PsInput{static_cast<Usage>(e[0]), e[1], static_cast<u8>(e[2] & 0xf), e[3], (e[7] & 1) != 0,
                                (e[7] & 8) != 0, (e[7] & 0x10) != 0, e[5]});
  }
  LARP_TRY_LET(size32, detail::u32_at(data, kPsPatchSize));
  const usize size = size32;
  if (size > kPatchSlotDwords) return malformed("implausible export patch size");
  for (usize mrt = 0; mrt < kMrts; ++mrt) {
    const usize at = kPsPatches + mrt * kPatchBytes;
    LARP_TRY_LET(offset, detail::u32_at(data, at));
    if (offset == 0xFFFF'FFFF) continue;
    if ((static_cast<usize>(offset) + size) * 4 > code_len) return malformed("export patch outside the code");
    const usize full = at + 4 + kPatchFull * kPatchSlotDwords * 4;
    ExportPatch p{static_cast<u8>(mrt), offset, {}};
    for (usize i = 0; i < size; ++i) {
      LARP_TRY_LET(w, detail::u32_at(data, full + 4 * i));
      p.code.push_back(w);
    }
    io.patches.push_back(std::move(p));
  }
  LARP_TRY_LET(addr, detail::u32_at(data, kPsInputAddr));
  LARP_TRY_LET(db, detail::u32_at(data, kPsDbShaderControl));
  io.input_addr = addr;
  io.db_shader_control = db;
  return io;
}

std::expected<VsIo, ShaderError> vs_io(Bytes data) {
  VsIo io;
  LARP_TRY_LET(ins, semantics(data, kVsInputs, 5, kVsInputCount));
  for (usize i = 0; i + 5 <= ins.size(); i += 5) {
    const u8* e = ins.data() + i;
    io.inputs.push_back(VsInput{static_cast<Usage>(e[0]), e[1], static_cast<u8>(e[2] & 0xf), e[3]});
  }
  LARP_TRY_LET(outs, semantics(data, kVsOutputs, 6, kVsOutputCount));
  for (usize i = 0; i + 6 <= outs.size(); i += 6) {
    const u8* e = outs.data() + i;
    io.outputs.push_back(VsOutput{static_cast<Usage>(e[0]), e[1], e[2], (e[5] & 1) != 0, (e[5] & 2) != 0});
  }
  return io;
}

std::expected<StageIo, ShaderError> ms_io(Bytes data, u32 lds_bytes) {
  LARP_TRY_LET(vs, vs_io(data));
  const auto info = bytes(data, kMsInfo, 8);
  if (!info) return malformed("stage data out of bounds");
  const auto half = [&](usize at) { return static_cast<u32>((*info)[at] | (*info)[at + 1] << 8); };
  LARP_TRY_LET(clip, detail::u32_at(data, kMsClipCntl));
  MeshIo io;
  io.outputs = std::move(vs.outputs);
  io.clip_cntl = clip;
  io.threads = half(0);
  io.max_vertices = half(2);
  io.max_primitives = half(4);
  io.topology = (*info)[7];
  io.lds_bytes = lds_bytes;
  return io;
}

std::expected<std::vector<NativeProgram>, ShaderError> programs(Bytes fssm) {
  if (!magic(fssm, "FSSM")) return malformed("native blob lacks FSSM magic");
  LARP_TRY_LET(version, detail::u32_at(fssm, 4));
  if (version != kFssmVersion) return malformed("unknown FSSM version");
  const Bytes payload = fssm.subspan(std::min(kFssmHeader, fssm.size()));
  LARP_TRY_LET(stated, detail::u64_at(fssm, 8));
  if (stated != payload.size()) return malformed("FSSM payload size disagrees");
  LARP_TRY_LET(slots, detail::u64_at(payload, 0));
  if (slots != kGraphicsSlotCount) return malformed("unexpected FSSM slot count");
  std::vector<NativeProgram> out;
  for (const auto& [stage, at] : kSlots) {
    LARP_TRY_LET(start, detail::u64_at(payload, at));
    if (start == kAbsent) continue;
    const auto record = bytes(payload, start, kRecordSize);
    if (!record) return malformed("FSSM record out of bounds");
    LARP_TRY_LET(code_at, detail::u64_at(*record, 0));
    LARP_TRY_LET(code_len, detail::u64_at(*record, 8));
    const auto code = bytes(payload, code_at, code_len);
    if (!code) return malformed("native code out of bounds");
    LARP_TRY_LET(regs, detail::u32_at(*record, kRecordRegs));
    const u16 vgprs = static_cast<u16>(regs & 0x3FF);
    if (vgprs > 256) return malformed("implausible VGPR count");
    const auto table = [&](usize table_at, usize count_at) -> std::expected<Bytes, ShaderError> {
      LARP_TRY_LET(count, detail::u32_at(*record, count_at));
      const u64 len = kEntrySize * count;
      if (len == 0) return Bytes{};
      LARP_TRY_LET(off, detail::u64_at(*record, table_at));
      const auto b = bytes(payload, off, len);
      if (!b) return malformed("FSSM root table out of bounds");
      return *b;
    };
    NativeProgram p;
    p.stage = stage;
    p.vgprs = vgprs;
    LARP_TRY_LET(layout, table(kRecordLayout, kRecordCounts));
    for (usize i = 0; i + kEntrySize <= layout.size(); i += kEntrySize) {
      const u8* e = layout.data() + i;
      p.layout.push_back(RootParam{static_cast<RootType>(le32(e)), le32(e + 4), le32(e + 8), le32(e + 12), e[16], e[17]});
    }
    LARP_TRY_LET(used, table(kRecordUsed, kRecordCounts + 4));
    for (usize i = 0; i + kEntrySize <= used.size(); i += kEntrySize) {
      const u8* e = used.data() + i;
      p.used.push_back(UsedResource{static_cast<ResourceType>(e[0]), static_cast<RootType>(e[1]), le32(e + 4),
                                    le32(e + 8), le32(e + 12), e[16], e[17], e[18]});
    }
    // The record is in bounds, so its end is too.
    const Bytes stage_data = payload.subspan(static_cast<usize>(start + kRecordSize));
    switch (stage) {
      case HwStage::Ps: {
        LARP_TRY_LET(io, ps_io(stage_data, code->size()));
        p.io = std::move(io);
        break;
      }
      case HwStage::Vs: {
        LARP_TRY_LET(io, vs_io(stage_data));
        p.io = std::move(io);
        break;
      }
      case HwStage::Cs: {
        ComputeIo cs;
        LARP_TRY_LET(rsrc2, detail::u32_at(stage_data, kCsRsrc2));
        cs.rsrc2 = rsrc2;
        for (usize k = 0; k < 3; ++k) {
          LARP_TRY_LET(t, detail::u32_at(stage_data, kCsThreads + 4 * k));
          cs.threads[k] = t;
        }
        p.io = cs;
        break;
      }
      case HwStage::Ms: {
        LARP_TRY_LET(lds, detail::u32_at(*record, kRecordLds));
        LARP_TRY_LET(io, ms_io(stage_data, lds));
        p.io = std::move(io);
        break;
      }
      default: break;
    }
    LARP_TRY_LET(flags, detail::u32_at(*record, kRecordFlags));
    p.wave64 = (flags & kFlagWave32) == 0;
    p.code.assign(code->begin(), code->end());
    out.push_back(std::move(p));
  }
  return out;
}

}  // namespace

std::expected<std::vector<NativeProgram>, ShaderError> native_programs(std::span<const u8> part) {
  trace::record_rule(trace::RuleId::P1_NativeExtract);
  if (!bytes(part, kXdatOffset, 4) || std::memcmp(part.data() + kXdatOffset, "XDAT", 4) != 0)
    return std::vector<NativeProgram>{};
  LARP_TRY_LET(count, detail::u32_at(part, kXdatOffset + 4));
  if (count > kMaxXdatEntries) return malformed("implausible XDAT entry count");
  std::vector<NativeProgram> out;
  for (usize i = 0; i < count; ++i) {
    const usize at = kXdatOffset + 12 + 12 * i;
    LARP_TRY_LET(kind, detail::u32_at(part, at));
    if (kind != kKindNative) continue;
    LARP_TRY_LET(offset, detail::u32_at(part, at + 4));
    LARP_TRY_LET(size, detail::u32_at(part, at + 8));
    const auto blob = bytes(part, offset, size);
    if (!blob) return malformed("XDAT entry out of bounds");
    LARP_TRY_LET(fssm, unpack(*blob));
    LARP_TRY_LET(list, programs(fssm));
    for (auto& p : list) out.push_back(std::move(p));
  }
  return out;
}

}  // namespace larp::shader
