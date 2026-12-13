// apps/larp translate_cmd.h: `larp translate` command-line contract, policy
// checks (`ensure_outside_repo`), and offline batch translation across single
// containers, directories, `created-shaders.bin` (`VICPSHD1`) catalogs, and
// shader cache roots.
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../../../apps/larp/cli.h"
#include "../../../apps/larp/translate_cmd.h"
#include "check.h"
#include "larp/core/config.h"
#include "larp/shader/emit/validator.h"

using namespace larp;
namespace tc = larp::app::translate_cmd;
namespace fs = std::filesystem;

namespace {

struct Scratch {
  Path dir;
  explicit Scratch(const char* name) : dir(check::temp_dir() / name) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
  }
  ~Scratch() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

struct EnvRestore {
  const wchar_t* name;
  std::optional<std::wstring> before;
  explicit EnvRestore(const wchar_t* var) : name(var) {
    if (const wchar_t* v = _wgetenv(var)) before = std::wstring(v);
  }
  ~EnvRestore() { _wputenv_s(name, before ? before->c_str() : L""); }
};

std::string utf8_of(const Path& p) {
  const std::u8string s = p.u8string();
  return std::string(s.begin(), s.end());
}

void write_bytes(const Path& path, std::span<const u8> bytes) {
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

std::vector<u8> unhex(std::string_view hex) {
  const auto nibble = [](char c) -> u8 {
    if (c >= '0' && c <= '9') return static_cast<u8>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<u8>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<u8>(c - 'A' + 10);
    return 0;
  };
  std::vector<u8> out(hex.size() / 2);
  for (usize i = 0; i < out.size(); ++i) {
    out[i] = static_cast<u8>((nibble(hex[2 * i]) << 4) | nibble(hex[2 * i + 1]));
  }
  return out;
}

// Two synthetic console compute containers from the refdiff corpus.
constexpr std::string_view kSyntheticCsA =
    "445842430000000000000000000000000000000001000000fb01000001000000240000004458494ccf01000000000000000000000000000000"
    "00000000000000000000005844415401000000240000000d000000300000009f010000584243480300000087010000000000007c0100000000"
    "00007801017c0183fe4653534d010100006c010000000000000600000000000000efbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeadde"
    "efbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeef"
    "beaddeefbeadde6800000000000000fc0000000000000034000000000000000000000000000000000000000000000000000000000000003001"
    "000000000000580100000000000002000000010000000000000000000000000000000000000010000000000000000000000000000000000000"
    "00000000000000000000000000000000000000000010100000040000000400000004000000000000000000000000000000800385be020808f4"
    "000000fa0102047e0202067e0302087e128206d4030f0e04ff2b91bed08a0000000070e000000880000081bf00000000000000000400000000"
    "0000000000000003000000000000000100000000000000040100000303000000000000000000000000000004040100cdfd58d7";

constexpr std::string_view kSyntheticCsB =
    "4458424300000000000000000000000000000000010000000702000001000000240000004458494cdb01000000000000000000000000000000"
    "00000000000000000000005844415401000000240000000d00000030000000ab01000058424348030000009301000000000000880100000000"
    "0000780101880177fe4653534d0101000078010000000000000600000000000000efbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeadde"
    "efbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeefbeaddeef"
    "beaddeefbeadde6800000000000000fc0000000000000040000000000000000000000020000000000000000000000000000000000000003c01"
    "000000000000640100000000000002000000010000000000000000000000000000000000000010000000000000000000000000000000000000"
    "00000000000000000000000000000000000000000010000000010000000100000001000000000000000000000000000000800385be020808f4"
    "000000fa0d0e847d6a3c94be010088bf00072e7d7e147e88c002047e030efa7dff740c7effffffffa802047e000070e000000880000081bf00"
    "000000000000000400000000000000000000000300000000000000010000000000000004010000030300000000000000000000000000000404"
    "0100520862a8";

// Minimal 32-byte DXBC header with 0 parts (valid DXBC container, no DXIL part).
std::vector<u8> minimal_dxbc_without_dxil() {
  std::vector<u8> b(32, 0);
  b[0] = 'D';
  b[1] = 'X';
  b[2] = 'B';
  b[3] = 'C';
  b[20] = 1;   // major version 1
  b[24] = 32;  // total size 32
  return b;
}

void append_vicpshd1_record(std::vector<u8>& catalog, std::span<const u8> container) {
  const u32 len = static_cast<u32>(container.size());
  const usize at = catalog.size();
  catalog.resize(at + 4 + container.size());
  std::memcpy(catalog.data() + at, &len, 4);
  std::memcpy(catalog.data() + at + 4, container.data(), container.size());
}

}  // namespace

TEST(translate_command_line) {
  using namespace larp::app;
  const auto parse_of = [](std::vector<std::string> args) { return parse(args); };

  auto cli = parse_of({"translate"});
  REQUIRE(cli.has_value());
  CHECK(cli->command == Command::Translate);
  CHECK((cli->translate == TranslateArgs{{}, false, false, false, std::nullopt}));

  cli = parse_of({"translate", "a.dxbc", "b.sgd5", "--validate", "--pipelines", "--list", "--jobs", "8"});
  REQUIRE(cli.has_value());
  CHECK(cli->command == Command::Translate);
  CHECK((cli->translate == TranslateArgs{{"a.dxbc", "b.sgd5"}, true, true, true, usize{8}}));

  cli = parse_of({"translate", "--jobs=16", "dir"});
  REQUIRE(cli.has_value());
  CHECK(cli->translate.jobs == usize{16} && cli->translate.paths == std::vector<std::string>{"dir"});

  cli = parse_of({"translate", "-j", "4"});
  REQUIRE(cli.has_value());
  CHECK(cli->translate.jobs == usize{4});

  cli = parse_of({"translate", "-j=12"});
  REQUIRE(cli.has_value());
  CHECK(cli->translate.jobs == usize{12});

  cli = parse_of({"translate", "-j2"});
  REQUIRE(cli.has_value());
  CHECK(cli->translate.jobs == usize{2});

  cli = parse_of({"translate", "--jobs", "+3"});
  REQUIRE(cli.has_value());
  CHECK(cli->translate.jobs == usize{3});

  // Positional values after `--`, `-` alone, and global `--lang`.
  cli = parse_of({"translate", "--list", "--", "--jobs", "-h"});
  REQUIRE(cli.has_value());
  CHECK(cli->command == Command::Translate && cli->translate.list);
  CHECK((cli->translate.paths == std::vector<std::string>{"--jobs", "-h"}));
  CHECK(parse_of({"translate", "-"})->translate.paths == std::vector<std::string>{"-"});

  cli = parse_of({"translate", "--lang", "pt-BR", "shaders"});
  REQUIRE(cli.has_value());
  CHECK(cli->command == Command::Translate && cli->lang == "pt-BR" &&
        cli->translate.paths == std::vector<std::string>{"shaders"});

  // `--help` and `-h` before `--`.
  CHECK(parse_of({"translate", "--help"})->command == Command::Help);
  CHECK(parse_of({"translate", "dir", "-h"})->command == Command::Help);
  CHECK(usage().find("translate") != std::string_view::npos);

  // Remaining unported Rust commands stay `Command::NotPorted`.
  for (const char* name : {"census", "lib-exports", "shader-info"}) {
    const auto unported = parse_of({name});
    REQUIRE(unported.has_value());
    CHECK(unported->command == Command::NotPorted && unported->name == name);
  }

  // Invalid `--jobs` / `-j` values, duplicates, and unknown flags.
  CHECK(!parse_of({"translate", "--jobs", "0"}).has_value());
  CHECK(!parse_of({"translate", "--jobs=0"}).has_value());
  CHECK(!parse_of({"translate", "-j", "0"}).has_value());
  CHECK(!parse_of({"translate", "-j0"}).has_value());
  CHECK(!parse_of({"translate", "--jobs", "-1"}).has_value());
  CHECK(!parse_of({"translate", "--jobs", "abc"}).has_value());
  CHECK(!parse_of({"translate", "--jobs"}).has_value());
  CHECK(!parse_of({"translate", "-j"}).has_value());
  CHECK(!parse_of({"translate", "--jobs", "--validate"}).has_value());
  CHECK(!parse_of({"translate", "-j", "--list"}).has_value());
  CHECK(!parse_of({"translate", "--jobs", "2", "--jobs", "4"}).has_value());
  CHECK(!parse_of({"translate", "-j", "2", "--jobs", "4"}).has_value());
  CHECK(!parse_of({"translate", "--validate", "--validate"}).has_value());
  CHECK(!parse_of({"translate", "--list", "--list"}).has_value());
  CHECK(!parse_of({"translate", "--pipelines", "--pipelines"}).has_value());
  CHECK(!parse_of({"translate", "--validate=true"}).has_value());
  CHECK(!parse_of({"translate", "--list=1"}).has_value());
  CHECK(!parse_of({"translate", "--pipelines=0"}).has_value());
  CHECK(!parse_of({"translate", "--bogus"}).has_value());
  CHECK(!parse_of({"translate", "-x"}).has_value());
}

TEST(translate_env_u32_parsing) {
  using tc::detail::u32_from_env_text;
  CHECK(u32_from_env_text(" 1024 ") == 1024u);
  CHECK(u32_from_env_text("32\r\n") == 32u);
  CHECK(u32_from_env_text("\t64 ") == 64u);
  CHECK(u32_from_env_text("+16") == 16u);
  CHECK(!u32_from_env_text(std::nullopt).has_value());
  CHECK(!u32_from_env_text("").has_value());
  CHECK(!u32_from_env_text("   ").has_value());
  CHECK(!u32_from_env_text("-1").has_value());
  CHECK(!u32_from_env_text("abc").has_value());
  CHECK(!u32_from_env_text("4294967296").has_value());
}

TEST(translate_refuses_in_repo_and_missing_paths) {
  const Scratch scratch("larp-unit-translate-policy");
  const EnvRestore guard_game(L"LARP_GAME_DIR");
  const EnvRestore guard_dump(L"LARP_EMIT_DUMP");

  // 1. Direct path inside this source tree is refused by ensure_outside_repo.
  const Path in_tree = Path(LARP_SOURCE_ROOT) / "CMakeLists.txt";
  app::TranslateArgs args;
  args.paths = {utf8_of(in_tree)};
  auto res = tc::execute(args);
  REQUIRE(!res.has_value());
  CHECK(res.error().find("policy violation") != std::string::npos);

  // 2. Any folder carrying `.larp-root` (even outside LARP_SOURCE_ROOT, as in NEO_RELEASE builds) is refused.
  const Path marked_repo = scratch.dir / "clone";
  const u8 marker_byte = '\n';
  write_bytes(marked_repo / ".larp-root", std::span<const u8>(&marker_byte, 1));
  const Path inside_clone = marked_repo / "sub" / "shader.dxbc";
  write_bytes(inside_clone, minimal_dxbc_without_dxil());
  args.paths = {utf8_of(inside_clone)};
  res = tc::execute(args);
  REQUIRE(!res.has_value());
  CHECK(res.error().find("policy violation") != std::string::npos);

  // 3. No paths given and LARP_GAME_DIR unset -> clean error; LARP_GAME_DIR inside repo -> policy refusal.
  _wputenv_s(L"LARP_GAME_DIR", L"");
  args.paths.clear();
  res = tc::execute(args);
  REQUIRE(!res.has_value());
  CHECK(res.error().find("LARP_GAME_DIR is not set") != std::string::npos);

  _wputenv_s(L"LARP_GAME_DIR", marked_repo.c_str());
  res = tc::execute(args);
  REQUIRE(!res.has_value());
  CHECK(res.error().find("policy violation") != std::string::npos);
  _wputenv_s(L"LARP_GAME_DIR", L"");

  // 4. LARP_EMIT_DUMP inside a repository is refused before scanning.
  const Path outside_ok = scratch.dir / "ok.dxbc";
  write_bytes(outside_ok, minimal_dxbc_without_dxil());
  _wputenv_s(L"LARP_EMIT_DUMP", marked_repo.c_str());
  args.paths = {utf8_of(outside_ok)};
  res = tc::execute(args);
  REQUIRE(!res.has_value());
  CHECK(res.error().find("LARP_EMIT_DUMP") != std::string::npos);
  _wputenv_s(L"LARP_EMIT_DUMP", L"");

  // 5. Missing root fails even when an earlier root exists.
  const Path missing = scratch.dir / "does-not-exist";
  args.paths = {utf8_of(outside_ok), utf8_of(missing)};
  res = tc::execute(args);
  REQUIRE(!res.has_value());
  CHECK(res.error().find("does-not-exist") != std::string::npos);
}

TEST(translate_synthetic_containers_and_catalogs) {
  const Scratch scratch("larp-unit-translate-batch");
  const EnvRestore guard_replace(L"LARP_SHADER_REPLACE");
  _wputenv_s(L"LARP_SHADER_REPLACE", L"0");

  const std::vector<u8> cs_a = unhex(kSyntheticCsA);
  const std::vector<u8> cs_b = unhex(kSyntheticCsB);
  const std::vector<u8> sm5 = minimal_dxbc_without_dxil();

  // 1. Single synthetic compute shader container file.
  const Path single_path = scratch.dir / "single.dxbc";
  write_bytes(single_path, cs_a);
  app::TranslateArgs single_args;
  single_args.paths = {utf8_of(single_path)};
  single_args.jobs = 1;
  const auto single = tc::execute(single_args);
  REQUIRE(single.has_value());
  CHECK(single->containers == 1 && single->duplicates == 0);
  CHECK(single->programs == 1 && single->translated == 1);
  CHECK(single->cs_programs == 1 && single->cs_emitted == 1);
  CHECK(single->dxil_bytes > 0 && single->failed.empty());
  const std::string text = tc::format_report(*single);
  CHECK(text.find("containers   1 (0 duplicates skipped)\n") != std::string::npos);
  CHECK(text.find("1 emitted of 1 compute programs") != std::string::npos);
  CHECK(text.find("1 total (" + std::to_string(single->dxil_bytes) + " bytes)\n") != std::string::npos);

  // Optional `--validate` when dxil.dll is available on the host.
  const auto dll = shader::emit::Validator::default_path();
  if (shader::emit::Validator::load(dll ? std::optional<std::wstring_view>(*dll) : std::nullopt)) {
    app::TranslateArgs val_args = single_args;
    val_args.validate = true;
    const auto validated = tc::execute(val_args);
    REQUIRE(validated.has_value());
    CHECK(validated->cs_validated == 1 && validated->failed.empty());
  }

  // 2. Directory of containers (duplicate deduplication + minimal container without DXIL part).
  const Path dir_scan = scratch.dir / "containers_dir";
  write_bytes(dir_scan / "01_a.dxbc", cs_a);
  write_bytes(dir_scan / "02_a_dup.dxbc", cs_a);
  write_bytes(dir_scan / "03_sm5.dxbc", sm5);
  app::TranslateArgs dir_args;
  dir_args.paths = {utf8_of(dir_scan)};
  dir_args.list = true;
  dir_args.jobs = 2;
  const auto dir_res = tc::execute(dir_args);
  REQUIRE(dir_res.has_value());
  CHECK(dir_res->containers == 3 && dir_res->duplicates == 1);
  CHECK(dir_res->cs_emitted == 1);
  REQUIRE(dir_res->failed.contains("no DXIL part (SM5 or older)"));
  CHECK(dir_res->failed.at("no DXIL part (SM5 or older)").first == 1);
  const std::string listed = tc::format_report(*dir_res);
  CHECK(listed.find("  duplicate\n") != std::string::npos);

  // 3. `created-shaders.bin` (`VICPSHD1`) and shader cache directory (ignoring `VSH1` cache blobs).
  std::vector<u8> catalog = {'V', 'I', 'C', 'P', 'S', 'H', 'D', '1'};
  append_vicpshd1_record(catalog, cs_a);
  append_vicpshd1_record(catalog, cs_b);
  append_vicpshd1_record(catalog, cs_a);  // duplicate
  // Trailing truncated record length -> tallied as 1 corrupt record.
  catalog.push_back(0x10);
  catalog.push_back(0x00);

  const Path cache_root = scratch.dir / "cache_dir";
  const Path catalog_file = cache_root / "pipelines" / "created-shaders.bin";
  write_bytes(catalog_file, catalog);

  // Place a fake `VSH1` host cache blob under `<cache>/shaders/aa/bb` containing `sm5`: must not be scanned.
  std::vector<u8> fake_vsh1 = {'V', 'S', 'H', '1', 0, 0, 0, 0, 32, 0, 0, 0};
  fake_vsh1.insert(fake_vsh1.end(), sm5.begin(), sm5.end());
  write_bytes(cache_root / "shaders" / "aa" / "bb", fake_vsh1);

  app::TranslateArgs file_cat_args;
  file_cat_args.paths = {utf8_of(catalog_file)};
  file_cat_args.jobs = 1;
  const auto from_file = tc::execute(file_cat_args);
  REQUIRE(from_file.has_value());

  app::TranslateArgs cache_dir_args;
  cache_dir_args.paths = {utf8_of(cache_root)};
  cache_dir_args.jobs = 4;
  const auto from_cache_dir = tc::execute(cache_dir_args);
  REQUIRE(from_cache_dir.has_value());

  CHECK(from_file->containers == 3 && from_cache_dir->containers == 3);
  CHECK(from_file->duplicates == 1 && from_cache_dir->duplicates == 1);
  CHECK(from_file->cs_emitted == 2 && from_cache_dir->cs_emitted == 2);
  CHECK(from_file->dxil_bytes == from_cache_dir->dxil_bytes && from_file->dxil_bytes > single->dxil_bytes);
  REQUIRE(from_cache_dir->failed.contains("corrupt record"));
  CHECK(from_cache_dir->failed.at("corrupt record").first == 1);

  // 4. Multi-threaded (`--jobs 4`) vs single-threaded (`--jobs 1`) report determinism across distinct files.
  const Path det_dir = scratch.dir / "det_dir";
  write_bytes(det_dir / "z_sm5.dxbc", sm5);
  write_bytes(det_dir / "a_sm5.dxbc", sm5);
  write_bytes(det_dir / "b_cs1.dxbc", cs_a);
  write_bytes(det_dir / "c_cs2.dxbc", cs_b);
  app::TranslateArgs j1_args;
  j1_args.paths = {utf8_of(det_dir)};
  j1_args.jobs = 1;
  app::TranslateArgs j4_args = j1_args;
  j4_args.jobs = 4;
  const auto det_j1 = tc::execute(j1_args);
  const auto det_j4 = tc::execute(j4_args);
  REQUIRE(det_j1.has_value() && det_j4.has_value());
  CHECK(tc::format_report(*det_j1) == tc::format_report(*det_j4));
  CHECK(det_j4->failed.at("no DXIL part (SM5 or older)").second.find("a_sm5.dxbc") != std::string::npos);
}
