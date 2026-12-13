/* Offline join of pipeline timing names to cached DXIL. Never opens a cache
 * for conversion. Run with the original translator switches in the environment.
 * Defaults to the build vendor. Use --vendor=amd, --vendor=nvidia,
 * --vendor=intel or --vendor=other before CACHE to match a capture.
 * Use other for generic translations from before Intel was distinguished.
 * Use --native-f16 when indexing a run with native 16-bit hardware support.
 * --replay-quad takes pixel input IDs and emits the runtime quad-mask variant.
 * As with --replay, these are translations before any file replacements.
 * The optional directory supplies earlier versions of translator source files
 * for comparisons where the rule selection and entry format are unchanged. */
#include <array>
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <set>
#include <string_view>
#include <vector>

#include "larp/core/hash.h"
#include "larp/gpu/mesh_pair.h"
#include "larp/gpu/shader_cache.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/mesh_link.h"
#include "larp/shader/emit/shader.h"

namespace {
using namespace larp;
namespace em = shader::emit;
namespace cache = gpu::shader_cache;
namespace fs = std::filesystem;

std::string digits(std::span<const u8> bytes) {
  constexpr char alphabet[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (u8 b : bytes) {
    out += alphabet[b >> 4];
    out += alphabet[b & 15];
  }
  return out;
}

// The translator accepts other stages in quad mode but leaves them unmasked.
constexpr bool quad_pixel(shader::HwStage stage, std::span<const em::UserData> words) {
  if (stage != shader::HwStage::Ps) return false;
  for (const auto& word : words)
    if (static_cast<u32>(word.root) == em::shader::kUserQuadMask) return true;
  return false;
}

static_assert([] {
  constexpr auto mask = static_cast<shader::RootType>(em::shader::kUserQuadMask);
  constexpr std::array data{em::UserData{}, em::UserData{.root = mask}};
  return quad_pixel(shader::HwStage::Ps, data) && !quad_pixel(shader::HwStage::Ps, std::span(data).first(1)) &&
         !quad_pixel(shader::HwStage::Cs, data);
}());

u32 number(std::string_view text) {
  u32 v{};
  const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
  if (ec != std::errc{} || end != text.data() + text.size()) throw std::runtime_error("invalid limit");
  return v;
}

auto digest(const fs::path& overlay) {
  Blake3 hash;
  for (const auto& src : shader::sources()) {
    std::string text;
    std::string_view bytes = src.text;
    if (!overlay.empty() && fs::is_regular_file(overlay / src.path)) {
      std::ifstream in(overlay / src.path, std::ios::binary);
      if (!in) throw std::runtime_error("unreadable source");
      text.assign(std::istreambuf_iterator<char>(in), {});
      bytes = text;
    }
    hash.pod(u64{bytes.size()}).update(bytes.data(), bytes.size());
  }
  hash.pod(em::loop_limit()).pod(em::shader::view_heap_limit()).pod(em::shader::view_title_limit());
  hash.pod(static_cast<u8>(em::host_uses_wave32())).pod(static_cast<u8>(em::host_vendor()));
  em::hash_wave_profile(hash, em::host_vendor(), em::host_max_wave());
  for (const auto name : shader::kSwitches) {
    hash.update(name.data(), name.size()).update("=", 1);
    if (const char* v = std::getenv(std::string(name).c_str())) hash.update(v, std::char_traits<char>::length(v));
    hash.pod(u8{0});
  }
  if (const auto opt = em::translation_options(); opt.native_f16) hash.pod(static_cast<u8>(opt.supports_f16));
  em::hash_intel_forms(hash, em::intel_forms());
  hash.pod(em::shader_opt());
  return hash.finish256();
}

constexpr std::optional<em::HostVendor> parse_vendor(std::string_view name) {
  if (name == "nvidia") return em::HostVendor::Nvidia;
  if (name == "amd") return em::HostVendor::Amd;
  if (name == "intel") return em::HostVendor::Intel;
  if (name == "other") return em::HostVendor::Other;
  return std::nullopt;
}
static_assert(parse_vendor("intel") == em::vendor_for_pci(0x8086));
static_assert(parse_vendor("other") == em::vendor_for_pci(0));
static_assert(parse_vendor("amd") == em::vendor_for_pci(0x1002));
static_assert(parse_vendor("nvidia") == em::vendor_for_pci(0x10de));
static_assert(!parse_vendor("") && !parse_vendor("unknown"));

int run(int argc, char** argv) {
  // The offline index has no adapter callback. Match the runtime vendor
  // before computing a cache identity or translating the first program.
#ifdef LARP_CPP_AMD
  auto selected = em::HostVendor::Amd;
#else
  auto selected = em::HostVendor::Nvidia;
#endif
  if (argc > 1 && std::string_view(argv[1]).starts_with("--vendor=")) {
    const auto vendor = parse_vendor(std::string_view(argv[1]).substr(9));
    if (!vendor) {
      std::cerr << "expected --vendor=amd, --vendor=nvidia, --vendor=intel or --vendor=other\n";
      return 2;
    }
    selected = *vendor;
    --argc;
    ++argv;
  }
  const bool native = (argc == 6 || argc == 7) && std::string_view(argv[5]) == "--native-f16";
  const int index_args = argc - (native ? 1 : 0);
  const bool columns = argc == 9 && std::string_view(argv[5]) == "--link-columns";
  const bool link_quad = argc == 9 && std::string_view(argv[5]) == "--link-quad";
  const bool link = columns || link_quad || (argc == 9 && std::string_view(argv[5]) == "--link");
  const bool quad = argc > 5 && std::string_view(argv[5]) == "--replay-quad";
  const bool replay = link || quad || (argc > 5 && std::string_view(argv[5]) == "--replay");
  std::vector<u8> mesh, pixel;
  if ((replay && argc < 8) || (!replay && index_args != 5 && index_args != 6)) {
    std::cerr << "usage: shader_index [--vendor=amd|nvidia|intel|other] CACHE VIEW_COUNT TITLE_END WAVE_LANES [--native-f16] [SOURCE_OVERLAY]\n"
                 "       shader_index [--vendor=amd|nvidia|intel|other] CACHE VIEW_COUNT TITLE_END WAVE_LANES (--replay[-quad] NEW_DIR HASH ... | --link[-columns|-quad] NEW_DIR MESH PIXEL)\n";
    return 2;
  }
  const fs::path dir(argv[1]);
  const u32 count = number(argv[2]);
  if (count == 0 || number(argv[3]) >= count) return 2;
  em::set_host_vendor(selected);
  if (replay || native) em::set_host_native_f16(true);
  em::set_host_max_wave(number(argv[4]));
  em::shader::set_view_heap_limit(count - 1);
  em::shader::set_view_title_limit(number(argv[3]));
  std::set<std::string> wanted;
  if (replay) {
    wanted.insert(argv + 7, argv + argc);
    if (!fs::create_directory(argv[6])) return 7;
  }
  const auto build = digest(index_args == 6 ? fs::path(argv[argc - 1]) : fs::path{});
  std::ifstream in(dir / "pipelines" / "created-shaders.bin", std::ios::binary);
  std::array<char, 8> tag{};
  if (!in.read(tag.data(), 8) || std::string_view(tag.data(), 8) != "VICPSHD1") return 3;
  std::vector<u8> bytes;
  usize records = 0, matched = 0;
  std::cout << "program,variant,key,stage,dxil_bytes\n";
  while (in.peek() != std::char_traits<char>::eof()) {
    u32 n = 0;
    if (!in.read(reinterpret_cast<char*>(&n), 4) || n == 0 || n > (64u << 20)) return 4;
    bytes.resize(n);
    if (!in.read(reinterpret_cast<char*>(bytes.data()), n)) return 4;
    ++records;
    const auto original = blake3_256(bytes);
    if (replay) {
      const auto name = digits(std::span(original).first(8));
      if (!wanted.erase(name)) continue;
      if (link) {
        (name == argv[7] ? mesh : pixel) = bytes;
        if (!wanted.empty()) continue;
        auto linked = em::link_mesh(mesh, pixel, columns, link_quad);
        if (!linked) return 10;
        const auto save = [&](const char* file, const auto& code) {
          std::ofstream out(fs::path(argv[6]) / file, std::ios::binary);
          out.write(reinterpret_cast<const char*>(code.data()), static_cast<std::streamsize>(code.size()));
          out.close();
          return out.good();
        };
        if (!save("mesh.dxil", linked->mesh.dxil) || !save("pixel.dxil", linked->pixel.dxil)) return 9;
        auto ms = em::translate(mesh);
        auto ps = link_quad ? em::translate_quad_masked(pixel) : em::translate(pixel);
        if (!ms || !ps || (link_quad && !quad_pixel(ps->stage, ps->user_data))) return 11;
        if (em::declared_mesh_bytes(linked->mesh.dxil).value_or(~u64{0}) > em::container::kMeshOutputLimit) return 11;
        const auto id = gpu::mesh_pair::identity(ms->dxil, ps->dxil);
        const auto pair = gpu::mesh_pair::encode(id, linked->mesh.dxil, linked->pixel.dxil);
        ms->dxil.clear();
        ps->dxil.clear();
        linked->mesh.dxil.clear();
        linked->pixel.dxil.clear();
        // The runtime binds exactly the original root data and resources.
        if (*ms != linked->mesh || *ps != linked->pixel || !gpu::mesh_pair::decode(pair, id)) return 11;
        if (!save(gpu::mesh_pair::filename(id).c_str(), pair)) return 9;
        std::cerr << "removed " << linked->removed << " fields\n";
        return 0;
      }
      const auto result = quad ? em::translate_quad_masked(bytes) : em::translate(bytes);
      if (!result) {
        std::cerr << name << " failed " << result.error().message() << '\n';
        return 8;
      }
      if (quad && !quad_pixel(result->stage, result->user_data)) {
        std::cerr << name << " expected a pixel shader with a quad mask\n";
        return 8;
      }
      std::ofstream out(fs::path(argv[6]) / (name + (quad ? ".quad.dxil" : ".dxil")), std::ios::binary);
      out.write(reinterpret_cast<const char*>(result->dxil.data()), static_cast<std::streamsize>(result->dxil.size()));
      out.close();
      if (!out) return 9;
      ++matched;
      if (wanted.empty()) break;
      continue;
    }
    const auto rules = em::rules_for(bytes);
    const bool diagnostics = em::differs_by_diagnostics(bytes);
    for (const auto id : {cache::kConverter, cache::kQuadConverter}) {
      Blake3 h;
      h.update(id.data(), id.size()).pod(u8{0}).pod(cache::kVersion).update(build);
      h.pod(static_cast<u8>(em::host_uses_wave32())).pod(static_cast<u8>(diagnostics)).update(rules).update(bytes);
      const auto key = digits(h.finish256());
      const fs::path entry = dir / "shaders" / key.substr(0, 2) / key.substr(2);
      if (!fs::is_regular_file(entry)) continue;
      std::ifstream blob(entry, std::ios::binary);
      std::array<u32, 4> head{};
      if (!blob.read(reinterpret_cast<char*>(head.data()), 16) || head[0] != 0x31485356 ||
          head[3] != 0x43425844 || head[1] >= 8 || head[2] < 32 || fs::file_size(entry) < 12ull + head[2])
        return 5;
      ++matched;
      std::cout << digits(std::span(original).first(8)) << ',' << id << ',' << key << ',' << head[1] << ','
                << head[2] << '\n';
    }
  }
  std::cerr << "digest " << digits(build) << " records " << records << " hits " << matched << '\n';
  return matched && wanted.empty() ? 0 : 6;
}
}  // namespace

int main(int argc, char** argv) try {
  return run(argc, argv);
} catch (const std::exception& ex) {
  std::cerr << ex.what() << '\n';
  return 1;
}
