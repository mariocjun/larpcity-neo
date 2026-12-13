#include "translate_cmd.h"

// Before <windows.h>, whose COM headers define `interface` as a macro.
// clang-format off
#include "larp/gpu/descriptor.h"
#include "larp/gpu/host_shader.h"
#include "larp/gpu/shader_replace.h"
#include <process.h>
#include <windows.h>
// clang-format on

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "larp/core/config.h"
#include "larp/core/hash.h"
#include "larp/core/platform.h"
#include "larp/game/sgd5.h"
#include "larp/shader/dxbc.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/sampler.h"
#include "larp/shader/emit/shader.h"
#include "larp/shader/emit/sites.h"
#include "larp/shader/emit/validator.h"
#include "larp/shader/io.h"
#include "larp/shader/ir.h"
#include "larp/shader/native.h"
#include "larp/shader/resource.h"
#include "larp/shader/spill.h"
#include "larp/shader/structure.h"

namespace larp::app::translate_cmd {

namespace {

namespace fs = std::filesystem;
namespace em = shader::emit;

// Files above 2 GiB are skipped, matching shader.rs `MAX_FILE`.
constexpr u64 kMaxFile = u64{2} << 30;
// Maximum total mapped file bytes and file handles per worker batch for multi-file directories.
constexpr u64 kMaxBatchBytes = u64{256} << 20;
constexpr usize kMaxBatchFiles = 256;
// Reserved stack per translation worker thread (committed on demand by Windows).
constexpr unsigned kWorkerStackReserve = 16u << 20;

std::string utf8(const Path& p) {
  const std::u8string s = p.u8string();
  return std::string(s.begin(), s.end());
}

std::string utf8_wide(std::wstring_view wide) {
  if (wide.empty()) return {};
  const int n =
      WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr, nullptr);
  std::string out(n > 0 ? static_cast<usize>(n) : 0, '\0');
  if (n > 0) {
    WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), out.data(), n, nullptr, nullptr);
  }
  return out;
}

Path to_path(std::string_view s) {
  return Path(std::u8string_view(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

std::string os_error(u32 code) {
  wchar_t wide[512];
  DWORD n =
      FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, wide, 512, nullptr);
  while (n > 0 && (wide[n - 1] == L'\r' || wide[n - 1] == L'\n' || wide[n - 1] == L' ')) --n;
  const std::string msg = utf8_wide(std::wstring_view(wide, n));
  return std::format("{} (os error {})", !msg.empty() ? msg : "OS Error", code);
}

std::optional<std::string> get_env_utf8(const wchar_t* name) {
  const wchar_t* v = _wgetenv(name);
  if (v == nullptr) return std::nullopt;
  return utf8_wide(v);
}

std::string_view trim_ascii(std::string_view s) noexcept {
  const auto is_ws = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
  while (!s.empty() && is_ws(s.front())) s.remove_prefix(1);
  while (!s.empty() && is_ws(s.back())) s.remove_suffix(1);
  return s;
}

bool ieq_ascii(std::string_view a, std::string_view b) noexcept {
  if (a.size() != b.size()) return false;
  for (usize i = 0; i < a.size(); ++i) {
    const char ca = a[i] >= 'A' && a[i] <= 'Z' ? static_cast<char>(a[i] + 32) : a[i];
    const char cb = b[i] >= 'A' && b[i] <= 'Z' ? static_cast<char>(b[i] + 32) : b[i];
    if (ca != cb) return false;
  }
  return true;
}

std::string hex_prefix(std::span<const u8> bytes, usize count) {
  static constexpr char kHex[] = "0123456789abcdef";
  const usize n = std::min(bytes.size(), count);
  std::string out;
  out.reserve(n * 2);
  for (usize i = 0; i < n; ++i) {
    out.push_back(kHex[bytes[i] >> 4]);
    out.push_back(kHex[bytes[i] & 0x0f]);
  }
  return out;
}

std::string_view stage_debug(shader::HwStage stage) noexcept {
  switch (stage) {
    case shader::HwStage::Ls:
      return "Ls";
    case shader::HwStage::Hs:
      return "Hs";
    case shader::HwStage::Es:
      return "Es";
    case shader::HwStage::Gs:
      return "Gs";
    case shader::HwStage::Vs:
      return "Vs";
    case shader::HwStage::Ps:
      return "Ps";
    case shader::HwStage::Ms:
      return "Ms";
    case shader::HwStage::Cs:
      return "Cs";
  }
  return "Unknown";
}

std::string resource_debug(shader::ResourceType kind) {
  switch (kind) {
    case shader::ResourceType::Srv:
      return "Srv";
    case shader::ResourceType::Sampler:
      return "Sampler";
    case shader::ResourceType::Cbv:
      return "Cbv";
    case shader::ResourceType::Uav:
      return "Uav";
  }
  return std::format("Other({})", static_cast<u32>(kind));
}

std::string format_debug_map(const std::map<std::string, usize>& m) {
  if (m.empty()) return "{}";
  std::string out = "{";
  bool first = true;
  for (const auto& [k, v] : m) {
    if (!first) out += ", ";
    first = false;
    std::format_to(std::back_inserter(out), "\"{}\": {}", k, v);
  }
  out += '}';
  return out;
}

std::string format_pairs(std::span<const std::pair<u8, u32>> pairs) {
  std::string out = "[";
  for (usize i = 0; i < pairs.size(); ++i) {
    if (i > 0) out += ", ";
    std::format_to(std::back_inserter(out), "({}, {})", pairs[i].first, pairs[i].second);
  }
  out += ']';
  return out;
}

gpu::HostShader to_gpu_host(const em::HostShader& s) {
  gpu::HostShader out;
  out.stage = s.stage;
  out.dxil = s.dxil;
  out.user_data.reserve(s.user_data.size());
  for (const em::UserData& u : s.user_data) out.user_data.push_back({u.index, u.slot, u.root, u.dword});
  out.samplers = s.samplers;
  out.static_samplers = s.static_samplers;
  out.root_cbvs = s.root_cbvs;
  out.table_cbvs = s.table_cbvs;
  out.root_srvs = s.root_srvs;
  out.root_uavs = s.root_uavs;
  out.root_indexed_views = s.root_indexed_views;
  out.half_views = s.half_views;
  out.half_accesses = s.half_accesses;
  out.lds_meetings = s.lds_meetings;
  out.constant_reads.reserve(s.constant_reads.size());
  for (const auto& [a, b, c, d] : s.constant_reads) out.constant_reads.push_back({u32{a}, b, c, d});
  out.slot_views = s.slot_views;
  return out;
}

em::HostShader from_gpu_host(gpu::HostShader&& s) {
  em::HostShader out;
  out.stage = s.stage;
  out.dxil = std::move(s.dxil);
  out.user_data.reserve(s.user_data.size());
  for (const gpu::UserData& u : s.user_data) out.user_data.push_back({u.index, u.slot, u.root, u.dword});
  out.samplers = std::move(s.samplers);
  out.static_samplers = std::move(s.static_samplers);
  out.root_cbvs = std::move(s.root_cbvs);
  out.table_cbvs = std::move(s.table_cbvs);
  out.root_srvs = std::move(s.root_srvs);
  out.root_uavs = std::move(s.root_uavs);
  out.root_indexed_views = std::move(s.root_indexed_views);
  out.half_views = std::move(s.half_views);
  out.half_accesses = s.half_accesses;
  out.lds_meetings = s.lds_meetings;
  out.constant_reads.reserve(s.constant_reads.size());
  for (const auto& arr : s.constant_reads) {
    out.constant_reads.emplace_back(static_cast<u8>(arr[0]), arr[1], arr[2], arr[3]);
  }
  out.slot_views = std::move(s.slot_views);
  return out;
}

// One shader container source within a mapped file.
struct RawSource {
  usize offset = 0;
  std::span<const u8> data;
};
struct CorruptSource {
  usize offset = 0;
};
using Source = std::variant<RawSource, sgd5::Record, CorruptSource>;

std::string source_label(const Source& src) {
  if (const auto* raw = std::get_if<RawSource>(&src)) return std::format("@{:#x}", raw->offset);
  if (const auto* rec = std::get_if<sgd5::Record>(&src)) {
    return std::format("@{:#x} {}", rec->offset, rec->name.value_or("?"));
  }
  const auto& bad = std::get<CorruptSource>(src);
  return std::format("@{:#x}", bad.offset);
}

// Discovers shader containers inside `data`:
// 1. `VICPSHD1` (`created-shaders.bin`): length-prefixed console containers.
// 2. `VSH1` / `VTR1`: already-translated host shader cache blobs (skipped).
// 3. `SGD5` packed records and raw `DXBC` containers (`shader.rs::sources`).
std::vector<Source> discover_sources(std::span<const u8> data) {
  std::vector<Source> out;
  if (data.size() >= 8 && std::memcmp(data.data(), "VICPSHD1", 8) == 0) {
    usize pos = 8;
    while (pos < data.size()) {
      if (data.size() - pos < 4) {
        out.push_back(CorruptSource{pos});
        break;
      }
      u32 len = 0;
      std::memcpy(&len, data.data() + pos, 4);
      if (len == 0 || len > (64u << 20) || data.size() - pos - 4 < usize{len}) {
        out.push_back(CorruptSource{pos});
        break;
      }
      out.push_back(RawSource{pos + 4, data.subspan(pos + 4, len)});
      pos += 4 + usize{len};
    }
    return out;
  }
  if (data.size() >= 16 && (std::memcmp(data.data(), "VSH1", 4) == 0 || std::memcmp(data.data(), "VTR1", 4) == 0)) {
    return out;
  }
  if (sgd5::is_sgd5(data)) {
    for (sgd5::Record& rec : sgd5::records(data)) out.emplace_back(std::move(rec));
  }
  const std::string_view sv(reinterpret_cast<const char*>(data.data()), data.size());
  for (usize pos = 0; (pos = sv.find("DXBC", pos)) != std::string_view::npos; ++pos) {
    const auto parsed = shader::Container::parse(data.subspan(pos));
    if (!parsed || parsed->size == 0 || pos + parsed->size > data.size()) continue;
    out.push_back(RawSource{pos, data.subspan(pos, parsed->size)});
    pos += parsed->size - 1;
  }
  return out;
}

struct Hash256 {
  usize operator()(const std::array<u8, 32>& h) const noexcept {
    usize v = 0;
    std::memcpy(&v, h.data(), sizeof(v));
    return v;
  }
};

// 64-shard deduplication set over DXIL part BLAKE3 digests.
class SeenTable {
 public:
  bool insert(const std::array<u8, 32>& code) {
    Shard& s = shards_[code[0] & 63];
    std::lock_guard lock(s.mu);
    return s.set.insert(code).second;
  }

 private:
  struct Shard {
    std::mutex mu;
    std::unordered_set<std::array<u8, 32>, Hash256> set;
  };
  std::array<Shard, 64> shards_;
};

struct WorkerChecks {
  std::optional<em::Validator> validator;
  bool have_replacements = false;
  std::optional<Path> emit_dump;
};

usize* stage_counter(Tally& t, shader::HwStage stage, usize k) noexcept {
  switch (stage) {
    case shader::HwStage::Cs: {
      std::array<usize*, 4> a = {&t.cs_programs, &t.cs_emitted, &t.cs_validated, &t.cs_pipelines};
      return a[k];
    }
    case shader::HwStage::Ms: {
      std::array<usize*, 4> a = {&t.ms_programs, &t.ms_emitted, &t.ms_validated, &t.ms_pipelines};
      return a[k];
    }
    default: {
      std::array<usize*, 4> a = {&t.emit_programs, &t.emitted, &t.validated, &t.pipelines};
      return a[k];
    }
  }
}

void tally_io(const shader::io::Io& r, Tally& t) {
  t.io_raised += 1;
  for (const auto& [site, interp] : r.interps) {
    (void)site;
    switch (interp.kind) {
      case shader::io::Interp::Interpolated:
      case shader::io::Interp::Weighted:
        t.interpolated += 1;
        break;
      case shader::io::Interp::Vertex:
        t.vertex_values += 1;
        break;
    }
  }
  for (const shader::io::Export& e : r.exports) {
    const char* kind = "null";
    switch (e.target.kind) {
      case shader::io::Target::Color:
        kind = "color";
        break;
      case shader::io::Target::Depth:
        kind = "depth";
        break;
      case shader::io::Target::Null:
        kind = "null";
        break;
      case shader::io::Target::Position:
        kind = "position";
        break;
      case shader::io::Target::Param:
        kind = "param";
        break;
      case shader::io::Target::Unread:
        kind = "unread param";
        break;
      case shader::io::Target::Primitive:
        kind = "primitive";
        break;
      case shader::io::Target::PrimitiveParam:
        kind = "primitive param";
        break;
    }
    t.exports[kind] += 1;
    if (e.compressed) t.compressed += 1;
  }
}

void tally_resources(const shader::NativeProgram& p, const shader::resource::Resources& r, Tally& t) {
  t.tracked += 1;
  t.scalar += r.scalar.size();
  for (const auto& [site, addr] : r.scalar) {
    (void)site;
    if (addr.dynamic) t.dynamic += 1;
  }
  const auto address = [&](shader::resource::Site load) -> std::optional<shader::resource::Address> {
    for (const auto& [site, addr] : r.scalar) {
      if (site == load) return addr;
    }
    return std::nullopt;
  };
  std::set<u8> traced;
  for (const shader::resource::Descriptor& d : r.descriptors) {
    for (const shader::resource::Source* leaf : d.source.leaves()) {
      std::optional<shader::resource::Address> a;
      switch (leaf->kind) {
        case shader::resource::Source::Loaded:
        case shader::resource::Source::Fetched:
          t.loaded += 1;
          a = address(leaf->load);
          break;
        case shader::resource::Source::Built:
          t.built += 1;
          if (leaf->address.dynamic) t.dynamic += 1;
          a = leaf->address;
          break;
        case shader::resource::Source::Constant:
          t.constant += 1;
          break;
        case shader::resource::Source::Phi:
        case shader::resource::Source::Select:
        case shader::resource::Source::Lanes:
        case shader::resource::Source::LanePhi:
          break;
      }
      if (a && a->param != shader::resource::kCode && a->param < p.layout.size()) {
        const shader::RootType rt = p.layout[a->param].root;
        if (rt != shader::RootType::ResourceHeap && rt != shader::RootType::SamplerHeap) {
          traced.insert(p.layout[a->param].user_data);
        }
      }
    }
  }
  for (const auto& param : r.params) {
    if (param.param < p.layout.size() && p.layout[param.param].root == shader::RootType::Constants) {
      traced.insert(p.layout[param.param].user_data);
    }
  }
  std::set<u8> listed;
  for (const shader::UsedResource& u : p.used) listed.insert(u.user_data);
  t.used += p.used.size();

  std::vector<em::StaticSampler> values;
  for (const shader::resource::Descriptor& d : r.descriptors) {
    if (d.role != shader::resource::Role::Sampler) continue;
    for (const shader::resource::Source* leaf : d.source.leaves()) {
      if (leaf->kind == shader::resource::Source::Constant && leaf->constant.size() >= 4) {
        const std::array<u32, 4> w = {leaf->constant[0], leaf->constant[1], leaf->constant[2], leaf->constant[3]};
        const em::StaticSampler s = em::StaticSampler::from_words(w);
        if (std::ranges::find(values, s) == values.end()) values.push_back(s);
      }
    }
  }
  usize immediate = 0;
  for (const shader::UsedResource& u : p.used) {
    if (u.root == shader::RootType::ImmediateSampler) ++immediate;
  }
  const bool samplers_match = !values.empty() && values.size() <= immediate;
  for (const shader::UsedResource& u : p.used) {
    const bool matched = u.root == shader::RootType::ImmediateSampler ? samplers_match : traced.contains(u.user_data);
    if (!matched) {
      t.untraced_used[std::format("{} via {}", resource_debug(u.kind), gpu::shader_replace::root_debug(u.root))] += 1;
    }
  }
  for (const u8 ud : traced) {
    if (!listed.contains(ud)) ++t.unlisted;
  }
}

void tally_structured(const shader::ir::Program& program, const shader::structure::Structured& s, Tally& t) {
  t.structured += 1;
  const usize n = std::min(program.blocks.size(), s.guards.size());
  for (usize b = 0; b < n; ++b) {
    for (const shader::ir::Inst& inst : program.blocks[b].insts) {
      if (inst.read(shader::ir::Reg::s(shader::ir::kExec))) ++t.vector;
    }
    for (const std::optional<shader::structure::Bool>& g : s.guards[b]) {
      if (!g) continue;
      ++t.guarded;
      const std::vector<shader::structure::Atom> support = s.bools.support(*g);
      const bool has_opaque = std::ranges::any_of(
          support, [](const shader::structure::Atom& a) { return a.kind == shader::structure::Atom::Opaque; });
      if (has_opaque) ++t.opaque;
    }
  }
  for (const shader::structure::LaneExit& exit : s.exits) {
    if (exit.kind != shader::structure::LaneExit::Branch) continue;
    const std::vector<shader::structure::Atom> support = s.bools.support(exit.when);
    const bool all_uniform = std::ranges::all_of(
        support, [](const shader::structure::Atom& a) { return a.kind == shader::structure::Atom::Uniform; });
    if (all_uniform) {
      ++t.uniform_branches;
    } else {
      ++t.lane_branches;
    }
  }
}

void write_bytes_best_effort(const Path& path, std::span<const u8> bytes) { (void)write_file_atomic(path, bytes); }

void check_emitted(em::HostShader& shader, Tally& t, WorkerChecks& checks, const std::string& label) {
  t.dxil_bytes += shader.dxil.size();
  if (t.list && !shader.half_views.empty()) {
    t.lines.push_back(std::format("{}  moves halves as unsigned integers through table places {} ({} accesses)", label,
                                  format_pairs(shader.half_views), shader.half_accesses));
  }
  if (t.list && !shader.slot_views.empty()) {
    t.lines.push_back(std::format("{}  takes as a view's slot alone the table entries (table, entry) {}", label,
                                  format_pairs(shader.slot_views)));
  }
  if (t.list && std::ranges::find(shader.root_srvs, em::shader::kSlotShifts) != shader.root_srvs.end()) {
    t.lines.push_back(std::format("{}  adds raw view shifts (t253)", label));
  }
  if (t.list && checks.emit_dump) {
    std::string name;
    name.reserve(label.size());
    for (const char c : label) {
      const bool alnum = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
      name.push_back(alnum ? c : '_');
    }
    const usize tail = name.size() > 100 ? name.size() - 100 : 0;
    write_bytes_best_effort(*checks.emit_dump / (name.substr(tail) + ".dxil"), shader.dxil);
  }
  if (!checks.validator) return;
  const auto valid = checks.validator->validate(shader.dxil);
  if (valid) {
    *stage_counter(t, shader.stage, 2) += 1;
    if (t.list) t.lines.push_back(std::format("{}  validated", label));
    return;
  }
  const std::string& text = valid.error();
  std::string_view first_line;
  std::string_view error_line;
  usize at = 0;
  while (at < text.size()) {
    usize end = text.find('\n', at);
    if (end == std::string::npos) end = text.size();
    std::string_view line(text.data() + at, end - at);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (first_line.empty() && at == 0) first_line = line;
    if (line.find("error") != std::string_view::npos) {
      error_line = line;
      break;
    }
    at = end + 1;
  }
  const std::string first(error_line.empty() ? first_line : error_line);
  const std::string reason = "validator: " + first;
  if (checks.emit_dump) {
    const auto it = t.failed.find(reason);
    const usize n = it != t.failed.end() ? it->second.first : 0;
    if (n < 3) {
      std::string prefix;
      for (const char c : first) {
        const bool alnum = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        if (alnum) {
          prefix.push_back(c);
          if (prefix.size() == 40) break;
        }
      }
      const std::string base = std::format("{}_{}", prefix, n);
      write_bytes_best_effort(*checks.emit_dump / (base + ".dxil"), shader.dxil);
      const std::string note = std::format("{}\n{}", label, text);
      write_bytes_best_effort(*checks.emit_dump / (base + ".txt"),
                              std::span<const u8>(reinterpret_cast<const u8*>(note.data()), note.size()));
    }
  }
  t.fail(reason, label);
}

bool translate_program(const shader::Container& container, std::string_view hash, const shader::NativeProgram& p,
                       std::string_view example, Tally& t, WorkerChecks& checks) {
  t.programs += 1;
  bool emitted = false;
  auto built = shader::spill::build(p);
  if (built) {
    shader::ir::Program program = em::sites::substituted(container, p, *built).value_or(std::move(*built));
    t.translated += 1;
    for (const shader::ir::Block& b : program.blocks) t.instructions += b.insts.size();

    auto structured = shader::structure::structure(program);
    const shader::structure::Structured* lanes = structured ? &*structured : nullptr;
    auto res = shader::resource::track(program, p.layout, p.stage, lanes);
    if (res) {
      tally_resources(p, *res, t);
    } else if (res.error().kind == shader::ShaderError::Unsupported) {
      t.fail(std::format("resources: {}", res.error().reason),
             std::format("{} {} at {:#x}", example, stage_debug(p.stage), res.error().offset));
    } else {
      t.fail(res.error().message(), std::format("{} {}", example, stage_debug(p.stage)));
    }

    const bool graphics = p.stage == shader::HwStage::Vs || p.stage == shader::HwStage::Ps;
    const bool compute = p.stage == shader::HwStage::Cs;
    std::optional<shader::io::Io> raised;
    if (graphics || compute || p.stage == shader::HwStage::Ms) {
      if (graphics) t.io_programs += 1;
      auto r = shader::io::raise(program, p);
      if (r) {
        if (graphics) tally_io(*r, t);
        raised = std::move(*r);
      } else if (r.error().kind == shader::ShaderError::Unsupported) {
        t.fail(std::format("I/O: {}", r.error().reason),
               std::format("{} {} at {:#x}", example, stage_debug(p.stage), r.error().offset));
      } else {
        t.fail(r.error().message(), std::format("{} {}", example, stage_debug(p.stage)));
      }
    }

    if (structured) {
      tally_structured(program, *structured, t);
    } else {
      std::string reason;
      if (structured.error().kind == shader::ShaderError::Unsupported ||
          structured.error().kind == shader::ShaderError::Isa) {
        reason = std::format("structure: {}", structured.error().reason);
      } else {
        reason = structured.error().message();
      }
      t.fail(std::move(reason), std::format("{} {}", example, stage_debug(p.stage)));
    }

    if (res && raised && structured) {
      const std::string label = std::format("{} {}", example, stage_debug(p.stage));
      *stage_counter(t, p.stage, 0) += 1;
      auto out = em::emit(container, p, program, *structured, *raised, *res);
      if (out) {
        *stage_counter(t, p.stage, 1) += 1;
        emitted = true;
        const auto [by_quad, on] = em::live_quads_lowered();
        if (by_quad + on > 0) {
          t.live_quads += 1;
          t.live_quad_kills[0] += by_quad;
          t.live_quad_kills[1] += on;
          if (t.list) {
            t.lines.push_back(
                std::format("{}  killed lanes go on with their quad: {} kills a quad without a live lane leaves at, {} "
                            "every lane goes on past",
                            label, by_quad, on));
          }
        }
        const auto [made, left] = out->lds_meetings;
        if (made + left > 0) {
          t.lds_split += 1;
          t.lds_meetings[0] += made;
          t.lds_meetings[1] += left;
          if (t.list) {
            t.lines.push_back(std::format("{}  LDS meetings: {} made, {} left out", label, made, left));
          }
        }
        if (checks.have_replacements) {
          if (const std::optional<std::string_view> stage = gpu::shader_replace::stage_name(out->stage)) {
            gpu::HostShader kept = to_gpu_host(*out);
            if (const std::string* file = gpu::shader_replace::apply(hash, *stage, kept)) {
              *out = from_gpu_host(std::move(kept));
              t.replaced += 1;
              if (t.list) {
                t.lines.push_back(std::format("{}  replaced by {}", label, gpu::shader_replace::wpath::display(*file)));
              }
            }
          }
        }
        check_emitted(*out, t, checks, label);
      } else if (out.error().kind == shader::ShaderError::Unsupported) {
        t.fail(std::format("emit: {}", out.error().reason), std::format("{} at {:#x}", label, out.error().offset));
      } else {
        t.fail(std::format("emit: {}", out.error().message()), label);
      }
    }
  } else {
    std::string reason = built.error().kind == shader::ShaderError::Unsupported
                             ? std::format("unsupported: {}", built.error().reason)
                             : built.error().message();
    t.fail(std::move(reason), std::format("{} {}", example, stage_debug(p.stage)));
  }

  if (!emitted && checks.have_replacements) {
    if (const std::optional<std::string_view> stage = gpu::shader_replace::stage_name(p.stage)) {
      std::optional<gpu::HostShader> made = gpu::shader_replace::without_translation(hash, *stage, p);
      const std::string* file = made ? gpu::shader_replace::apply(hash, *stage, *made) : nullptr;
      if (made && file != nullptr) {
        t.replaced += 1;
        const std::string label = std::format("{} {}", example, stage_debug(p.stage));
        if (t.list) {
          t.lines.push_back(std::format("{}  replaced without a translation by {}", label,
                                        gpu::shader_replace::wpath::display(*file)));
        }
        em::HostShader converted = from_gpu_host(std::move(*made));
        check_emitted(converted, t, checks, label);
      } else {
        gpu::shader_replace::untranslated(hash, *stage);
      }
    }
  }
  return emitted;
}

void translate_programs(const shader::Container& container, std::string_view hash,
                        std::span<const shader::NativeProgram> programs, std::string_view example, Tally& t,
                        WorkerChecks& checks) {
  for (const shader::NativeProgram& p : programs) {
    Tally first;
    first.list = t.list;
    const bool emitted = p.stage == shader::HwStage::Ps
                             ? translate_program(container, hash, p, example, first, checks)
                             : shader::structure::without_live_quads(
                                   [&] { return translate_program(container, hash, p, example, first, checks); });
    const auto has_live_quads = [&]() {
      if (p.stage != shader::HwStage::Ps) return false;
      const auto q = shader::spill::build(p);
      return q && !shader::structure::live_quad_sources(*q).empty();
    };
    if (emitted || !has_live_quads()) {
      t.merge(std::move(first));
      continue;
    }
    Tally again;
    again.list = t.list;
    const bool fallback_ok = shader::structure::without_live_quads(
        [&] { return translate_program(container, hash, p, example, again, checks); });
    if (fallback_ok) {
      again.live_quads_before += 1;
      if (again.list) {
        std::string why;
        if (!first.failed.empty()) {
          const auto& [reason, pair] = *first.failed.begin();
          const usize at = pair.second.rfind(" at 0x");
          why = reason + (at != std::string::npos ? pair.second.substr(at) : std::string{});
        }
        again.lines.push_back(
            std::format("{} {}  killed lanes leave at the kill, as before (going on with their quad: {})", example,
                        stage_debug(p.stage), why));
      }
    }
    t.merge(std::move(again));
  }
}

void translate_source(const Source& source, std::string_view path_shown, SeenTable& seen, Tally& t,
                      WorkerChecks& checks) {
  const std::string label = source_label(source);
  std::vector<u8> unpacked;
  std::span<const u8> bytes;
  if (const auto* raw = std::get_if<RawSource>(&source)) {
    bytes = raw->data;
  } else if (const auto* rec = std::get_if<sgd5::Record>(&source)) {
    std::optional<std::vector<u8>> got = rec->unpack();
    if (!got) {
      t.fail("corrupt record", std::format("{}{}", path_shown, label));
      return;
    }
    unpacked = std::move(*got);
    bytes = unpacked;
  } else {
    t.fail("corrupt record", std::format("{}{}", path_shown, label));
    return;
  }

  const std::array<u8, 32> full_hash = blake3_256(bytes);
  const std::string hash16 = hex_prefix(full_hash, 8);
  const std::string example_base = std::format("{}{} #{}", path_shown, label, hash16);
  t.containers += 1;

  const auto container = shader::Container::parse(bytes);
  if (!container) {
    t.fail("no DXIL part (SM5 or older)", example_base);
    return;
  }
  const shader::Part* dxil = container->part(shader::fourcc::kDxil);
  if (dxil == nullptr) {
    t.fail("no DXIL part (SM5 or older)", example_base);
    return;
  }

  const std::array<u8, 32> code = blake3_256(dxil->data);
  const std::string code8 = hex_prefix(code, 4);
  const std::string example = std::format("{} ~{}", example_base, code8);
  if (!seen.insert(code)) {
    t.duplicates += 1;
    if (t.list) t.lines.push_back(example + "  duplicate");
    return;
  }

  const auto programs = shader::native_programs(dxil->data);
  if (!programs) {
    t.fail(programs.error().message(), example);
    return;
  }
  translate_programs(*container, hash16, *programs, example, t, checks);
}

struct BatchFile {
  std::string shown;
  MappedFile mapped;
};

struct JobItem {
  usize file_index = 0;
  Source source;
};

struct SharedBatch {
  const std::vector<BatchFile>* files = nullptr;
  const std::vector<JobItem>* jobs = nullptr;
  SeenTable* seen = nullptr;
  std::atomic<usize> next{0};
  bool validate = false;
  bool list = false;
  bool have_replacements = false;
  std::optional<std::wstring> validator_dll;
  std::optional<Path> emit_dump;
};

struct WorkerContext {
  SharedBatch* shared = nullptr;
  usize worker_id = 0;
  Tally tally;
};

unsigned __stdcall worker_entry(void* raw) {
  auto* ctx = static_cast<WorkerContext*>(raw);
  const SharedBatch& batch = *ctx->shared;
  thread::set_name(std::format("larp-translate-{}", ctx->worker_id));
  ctx->tally.list = batch.list;
  WorkerChecks checks;
  checks.have_replacements = batch.have_replacements;
  checks.emit_dump = batch.emit_dump;
  if (batch.validate) {
    auto loaded = em::Validator::load(batch.validator_dll ? std::optional<std::wstring_view>(*batch.validator_dll)
                                                          : std::nullopt);
    if (loaded) checks.validator = std::move(*loaded);
  }
  for (;;) {
    const usize idx = ctx->shared->next.fetch_add(1, std::memory_order_relaxed);
    if (idx >= batch.jobs->size()) break;
    const JobItem& item = (*batch.jobs)[idx];
    translate_source(item.source, (*batch.files)[item.file_index].shown, *batch.seen, ctx->tally, checks);
  }
  return 0;
}

void run_batch(const std::vector<BatchFile>& files, const std::vector<JobItem>& jobs, usize max_threads, bool validate,
               const std::optional<std::wstring>& validator_dll, bool list, bool have_replacements,
               const std::optional<Path>& emit_dump, SeenTable& seen, Tally& total) {
  if (jobs.empty()) return;
  const usize worker_count = std::min(max_threads, jobs.size());
  SharedBatch shared;
  shared.files = &files;
  shared.jobs = &jobs;
  shared.seen = &seen;
  shared.validate = validate;
  shared.list = list;
  shared.have_replacements = have_replacements;
  shared.validator_dll = validator_dll;
  shared.emit_dump = emit_dump;

  std::vector<WorkerContext> contexts(worker_count);
  std::vector<HANDLE> handles;
  handles.reserve(worker_count);
  for (usize w = 0; w < worker_count; ++w) {
    contexts[w].shared = &shared;
    contexts[w].worker_id = w;
    const uintptr_t h = _beginthreadex(nullptr, kWorkerStackReserve, &worker_entry, &contexts[w],
                                       STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (h != 0) {
      handles.push_back(reinterpret_cast<HANDLE>(h));
    } else {
      // Fallback inline if OS thread creation ever refuses.
      worker_entry(&contexts[w]);
    }
  }
  for (const HANDLE h : handles) {
    WaitForSingleObject(h, INFINITE);
    CloseHandle(h);
  }
  for (WorkerContext& ctx : contexts) total.merge(std::move(ctx.tally));
}

bool maybe_open_replacements(std::string& error_out) {
  const std::optional<std::string> env_val = get_env_utf8(L"LARP_SHADER_REPLACE");
  if (env_val) {
    if (gpu::shader_replace::off_value(*env_val)) return false;
    const auto opened = gpu::shader_replace::open();
    if (!opened) {
      error_out = opened.error();
      return false;
    }
    return true;
  }
  const auto exe = gpu::shader_replace::replace_calls().current_exe();
  if (!exe) return false;
  const std::optional<std::string_view> exe_dir = gpu::shader_replace::wpath::parent(*exe);
  if (!exe_dir) return false;
  const std::vector<std::string> looked = gpu::shader_replace::candidates(*exe_dir);
  if (!gpu::shader_replace::first_folder(looked)) return false;
  const auto opened = gpu::shader_replace::open();
  return opened.has_value();
}

}  // namespace

void Tally::fail(std::string reason, std::string example) {
  if (list) lines.push_back(std::format("{}  {}", example, reason));
  const auto it = failed.find(reason);
  if (it == failed.end()) {
    failed.emplace(std::move(reason), std::pair<usize, std::string>{1, std::move(example)});
  } else {
    it->second.first += 1;
    if (example < it->second.second) it->second.second = std::move(example);
  }
}

void Tally::merge(Tally&& other) {
  containers += other.containers;
  duplicates += other.duplicates;
  programs += other.programs;
  translated += other.translated;
  instructions += other.instructions;
  structured += other.structured;
  vector += other.vector;
  guarded += other.guarded;
  opaque += other.opaque;
  lane_branches += other.lane_branches;
  uniform_branches += other.uniform_branches;
  tracked += other.tracked;
  loaded += other.loaded;
  built += other.built;
  constant += other.constant;
  dynamic += other.dynamic;
  scalar += other.scalar;
  used += other.used;
  for (auto& [k, n] : other.untraced_used) untraced_used[k] += n;
  unlisted += other.unlisted;
  io_programs += other.io_programs;
  io_raised += other.io_raised;
  interpolated += other.interpolated;
  vertex_values += other.vertex_values;
  for (auto& [k, n] : other.exports) exports[k] += n;
  compressed += other.compressed;
  emit_programs += other.emit_programs;
  emitted += other.emitted;
  validated += other.validated;
  pipelines += other.pipelines;
  cs_programs += other.cs_programs;
  cs_emitted += other.cs_emitted;
  cs_validated += other.cs_validated;
  cs_pipelines += other.cs_pipelines;
  ms_programs += other.ms_programs;
  ms_emitted += other.ms_emitted;
  ms_validated += other.ms_validated;
  ms_pipelines += other.ms_pipelines;
  replaced += other.replaced;
  dxil_bytes += other.dxil_bytes;
  live_quads += other.live_quads;
  live_quad_kills[0] += other.live_quad_kills[0];
  live_quad_kills[1] += other.live_quad_kills[1];
  live_quads_before += other.live_quads_before;
  lds_split += other.lds_split;
  lds_meetings[0] += other.lds_meetings[0];
  lds_meetings[1] += other.lds_meetings[1];
  lines.insert(lines.end(), std::make_move_iterator(other.lines.begin()), std::make_move_iterator(other.lines.end()));
  for (auto& [reason, pair] : other.failed) {
    const auto it = failed.find(reason);
    if (it == failed.end()) {
      failed.emplace(reason, std::move(pair));
    } else {
      it->second.first += pair.first;
      if (pair.second < it->second.second) it->second.second = std::move(pair.second);
    }
  }
}

namespace detail {

std::optional<u32> u32_from_env_text(std::optional<std::string_view> value) noexcept {
  if (!value) return std::nullopt;
  std::string_view s = trim_ascii(*value);
  if (s.starts_with('+')) s.remove_prefix(1);
  if (s.empty() || s.front() == '-') return std::nullopt;
  u32 n = 0;
  const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
  if (ec != std::errc{} || end != s.data() + s.size()) return std::nullopt;
  return n;
}

}  // namespace detail

std::expected<Tally, std::string> execute(const TranslateArgs& args) {
  if (args.pipelines) {
    return std::unexpected(std::string("--pipelines is not in the C++ offline build yet"));
  }

  std::vector<std::pair<Path, std::string>> roots;
  if (args.paths.empty()) {
    const Result<Config> cfg = Config::load();
    if (!cfg) {
      return std::unexpected(std::format("reading the configuration: {}", errc_text(cfg.error().code)));
    }
    if (!cfg->game_dir) {
      return std::unexpected(std::string("no paths given and LARP_GAME_DIR is not set"));
    }
    roots.emplace_back(*cfg->game_dir, utf8(*cfg->game_dir));
  } else {
    roots.reserve(args.paths.size());
    for (const std::string& p : args.paths) roots.emplace_back(to_path(p), p);
  }

  // Enforce ensure_outside_repo and verify existence across every scan root before running.
  for (const auto& [root, shown] : roots) {
    if (const Result<void> ok = ensure_outside_repo(root); !ok) {
      return std::unexpected(std::format("policy violation on {}: {}", shown, errc_text(ok.error().code)));
    }
    std::error_code ec;
    const fs::file_status st = fs::status(root, ec);
    if (ec || !fs::exists(st)) {
      const u32 win_err = ec ? static_cast<u32>(ec.value()) : ERROR_FILE_NOT_FOUND;
      return std::unexpected(std::format("opening scan root {}: {}", shown, os_error(win_err)));
    }
  }

  std::optional<Path> emit_dump;
  if (const std::optional<std::string> dump_env = get_env_utf8(L"LARP_EMIT_DUMP")) {
    const std::string_view trimmed_dump = trim_ascii(*dump_env);
    if (!trimmed_dump.empty()) {
      const Path dump_path = to_path(trimmed_dump);
      if (const Result<void> ok = ensure_outside_repo(dump_path); !ok) {
        return std::unexpected(
            std::format("policy violation on LARP_EMIT_DUMP ({}): {}", trimmed_dump, errc_text(ok.error().code)));
      }
      emit_dump = dump_path;
    }
  }

  std::string replace_err;
  const bool have_replacements = maybe_open_replacements(replace_err);
  if (!replace_err.empty()) return std::unexpected(std::move(replace_err));

  std::optional<std::wstring> validator_dll;
  std::optional<std::string> validator_shown;
  if (args.validate) {
    validator_dll = em::Validator::default_path();
    auto probe = em::Validator::load(validator_dll ? std::optional<std::wstring_view>(*validator_dll) : std::nullopt);
    if (!probe) return std::unexpected(std::move(probe.error()));
    validator_shown = validator_dll ? utf8_wide(*validator_dll) : std::string("dxil.dll");
  }

  // Preserve global translator settings across in-process invocations and unit tests.
  struct StateGuard {
    u32 emit_heap = em::shader::view_heap_limit();
    u32 emit_title = em::shader::view_title_limit();
    u32 desc_heap = gpu::descriptor::view_heap_limit();
    u32 desc_title = gpu::descriptor::view_title_limit();
    bool wave32 = em::host_uses_wave32();
    bool nvidia = em::host_nvidia();
    ~StateGuard() {
      em::shader::set_view_heap_limit(emit_heap);
      em::shader::set_view_title_limit(emit_title);
      gpu::descriptor::set_view_heap_limit(desc_heap);
      gpu::descriptor::set_view_title_limit(desc_title);
      em::set_host_max_wave(wave32 ? 32 : 0);
      em::set_host_nvidia(nvidia);
    }
  } guard;

  if (const std::optional<std::string> vl = get_env_utf8(L"LARP_VIEW_LIMIT")) {
    if (const std::optional<u32> n = detail::u32_from_env_text(*vl)) {
      gpu::descriptor::translate_as_host(*n);
      em::shader::set_view_heap_limit(*n);
      em::shader::set_view_title_limit(gpu::descriptor::title_end(*n == ~u32{0} ? *n : *n + 1));
    }
  }
  if (const std::optional<std::string> mw = get_env_utf8(L"LARP_HOST_MAX_WAVE")) {
    if (const std::optional<u32> n = detail::u32_from_env_text(*mw)) {
      em::set_host_max_wave(*n);
    }
  }
  bool nvidia = false;
  if (const std::optional<std::string> nv = get_env_utf8(L"LARP_HOST_NVIDIA")) {
    const std::string_view s = trim_ascii(*nv);
    nvidia = s == "1" || ieq_ascii(s, "on") || ieq_ascii(s, "true");
  }
  em::set_host_nvidia(nvidia);

  usize max_threads = args.jobs.value_or(0);
  if (max_threads == 0) {
    const unsigned hw = std::thread::hardware_concurrency();
    max_threads = hw > 0 ? static_cast<usize>(hw) : usize{4};
  }

  std::vector<std::pair<Path, std::string>> scan_files;
  for (const auto& [root, shown] : roots) {
    std::error_code ec;
    if (fs::is_regular_file(root, ec)) {
      scan_files.emplace_back(root, shown);
      continue;
    }
    if (!fs::is_directory(root, ec)) continue;

    // A shader cache root (`<cache>/pipelines/created-shaders.bin`) or its `pipelines` subfolder:
    // translate its `created-shaders.bin` catalog directly instead of crawling `VSH1` / PSO cache blobs.
    const Path cache_catalog = root / "pipelines" / "created-shaders.bin";
    if (fs::is_regular_file(cache_catalog, ec)) {
      scan_files.emplace_back(cache_catalog, utf8(cache_catalog));
      continue;
    }
    const Path direct_catalog = root / "created-shaders.bin";
    if (fs::is_regular_file(direct_catalog, ec) &&
        (fs::is_regular_file(root / "created-pipelines.bin", ec) || root.filename() == "pipelines")) {
      scan_files.emplace_back(direct_catalog, utf8(direct_catalog));
      continue;
    }

    std::vector<Path> walked;
    for (fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
      std::error_code entry_ec;
      if (it->is_symlink(entry_ec)) {
        if (const Result<void> ok = ensure_outside_repo(it->path()); !ok) {
          return std::unexpected(
              std::format("policy violation on {}: {}", utf8(it->path()), errc_text(ok.error().code)));
        }
      }
      if (!it->is_regular_file(entry_ec)) continue;
      walked.push_back(it->path());
    }
    std::ranges::sort(walked);
    for (Path& p : walked) {
      std::string display = utf8(p);
      scan_files.emplace_back(std::move(p), std::move(display));
    }
  }

  SeenTable seen;
  Tally total;
  total.list = args.list;
  total.validator_shown = std::move(validator_shown);

  std::vector<BatchFile> batch_files;
  std::vector<JobItem> batch_jobs;
  u64 batch_bytes = 0;

  const auto flush_batch = [&]() {
    run_batch(batch_files, batch_jobs, max_threads, args.validate, validator_dll, args.list, have_replacements,
              emit_dump, seen, total);
    batch_jobs.clear();
    batch_files.clear();
    batch_bytes = 0;
  };

  for (const auto& [file_path, shown] : scan_files) {
    std::error_code ec;
    const u64 sz = fs::file_size(file_path, ec);
    if (ec || sz == 0 || sz > kMaxFile) continue;
    Result<MappedFile> mapped = MappedFile::open_read(file_path);
    if (!mapped) continue;

    if (!batch_files.empty() && (batch_bytes + sz > kMaxBatchBytes || batch_files.size() >= kMaxBatchFiles)) {
      flush_batch();
    }

    const usize idx = batch_files.size();
    batch_files.push_back(BatchFile{shown, std::move(*mapped)});
    batch_bytes += sz;

    std::vector<Source> found = discover_sources(batch_files.back().mapped.bytes());
    if (found.empty()) {
      batch_bytes -= sz;
      batch_files.pop_back();
      continue;
    }
    for (Source& src : found) batch_jobs.push_back(JobItem{idx, std::move(src)});
  }
  flush_batch();
  return total;
}

std::string format_report(const Tally& t, std::array<u64, 3> replace_counts) {
  std::string out;
  const auto put = [&out]<class... A>(std::format_string<A...> fmt, A&&... a) {
    std::format_to(std::back_inserter(out), fmt, std::forward<A>(a)...);
  };
  if (t.validator_shown) put("validator    {}\n", *t.validator_shown);
  put("containers   {} ({} duplicates skipped)\n", t.containers, t.duplicates);
  put("programs     {} translated of {} ({} IR instructions)\n", t.translated, t.programs, t.instructions);
  put("structured   {} of {} ({} vector instructions, {} guarded, {} on opaque masks; branches {} per lane, {} "
      "uniform)\n",
      t.structured, t.translated, t.vector, t.guarded, t.opaque, t.lane_branches, t.uniform_branches);
  put("resources    {} of {} tracked (descriptors {} loaded, {} built, {} constant; {} scalar accesses; {} with a "
      "computed term)\n",
      t.tracked, t.translated, t.loaded, t.built, t.constant, t.scalar, t.dynamic);
  usize untraced_sum = 0;
  for (const auto& [k, n] : t.untraced_used) {
    (void)k;
    untraced_sum += n;
  }
  put("  used-resource entries {}: {} not traced {}; {} traced parameters not listed\n", t.used, untraced_sum,
      format_debug_map(t.untraced_used), t.unlisted);
  put("I/O          {} of {} vertex and pixel programs raised ({} interpolations, {} vertex values; exports {}, {} "
      "still f16 pairs)\n",
      t.io_raised, t.io_programs, t.interpolated, t.vertex_values, format_debug_map(t.exports), t.compressed);
  put("DXIL         {} emitted of {} vertex and pixel programs; {} validated, {} pipelines\n", t.emitted,
      t.emit_programs, t.validated, t.pipelines);
  put("             {} emitted of {} compute programs; {} validated, {} pipelines\n", t.cs_emitted, t.cs_programs,
      t.cs_validated, t.cs_pipelines);
  put("             {} emitted of {} mesh programs; {} validated, {} pipelines\n", t.ms_emitted, t.ms_programs,
      t.ms_validated, t.ms_pipelines);
  put("             {} total ({} bytes)\n", t.emitted + t.cs_emitted + t.ms_emitted, t.dxil_bytes);
  put("live quads   {} pixel programs whose killed lanes go on with their quad ({} kills a quad without a live lane "
      "leaves at, {} every lane goes on past; listed with --list); {} translated with them leaving at the kill, as "
      "before\n",
      t.live_quads, t.live_quad_kills[0], t.live_quad_kills[1], t.live_quads_before);
  put("LDS meetings {} compute programs whose console waves are two host waves meeting around their LDS accesses: {} "
      "meetings made, {} left out where no LDS write lies since they met (listed with --list)\n",
      t.lds_split, t.lds_meetings[0], t.lds_meetings[1]);
  put("replaced     {} programs by our own code; {} replacements refused, {} for programs that do not translate\n",
      t.replaced, replace_counts[1], replace_counts[2]);

  if (!t.lines.empty()) {
    std::vector<std::string> sorted_lines = t.lines;
    std::ranges::sort(sorted_lines);
    for (const std::string& l : sorted_lines) put("{}\n", l);
  }
  if (!t.failed.empty()) {
    std::vector<std::pair<std::string, std::pair<usize, std::string>>> sorted_failed(t.failed.begin(), t.failed.end());
    std::ranges::sort(sorted_failed, [](const auto& a, const auto& b) {
      if (a.second.first != b.second.first) return a.second.first > b.second.first;
      return a.first < b.first;
    });
    for (const auto& [reason, pair] : sorted_failed) {
      put("  {:>7}  {}  (e.g. {})\n", pair.first, reason, pair.second);
    }
  }
  return out;
}

int run(const TranslateArgs& args) {
  const std::expected<Tally, std::string> result = execute(args);
  if (!result) {
    std::fprintf(stderr, "Error: %s\n", result.error().c_str());
    return 1;
  }
  const std::string report = format_report(*result, gpu::shader_replace::counts());
  std::fwrite(report.data(), 1, report.size(), stdout);
  return 0;
}

}  // namespace larp::app::translate_cmd
