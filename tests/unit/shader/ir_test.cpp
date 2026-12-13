// The SSA form of small native programs: value numbering, the old-value read
// of a masked VGPR write, a parked scalar's move, a branch to the entry.
// The transforms are checked against the Rust by `refdiff ir`.
#include <cstring>
#include <vector>

#include "check.h"
#include "larp/shader/ir.h"

using namespace larp;
namespace ir = larp::shader::ir;

namespace {
std::vector<u8> bytes(std::initializer_list<u32> words) {
  std::vector<u8> b(words.size() * 4);
  std::memcpy(b.data(), words.begin(), b.size());
  return b;
}
using Access = ir::Access;
}  // namespace

TEST(ir_build_straight_line) {
  // s_mov_b32 s17, exec_lo; v_readlane_b32 s13, v31, 3; v_add_f32 v29, v10, v12;
  // s_add_u32 s1, s13, s20; s_mov_b32 s10, exec_lo; s_endpgm (wave64, 35 VGPRs).
  const auto p = ir::build(
      bytes({0xBE91'037E, 0xD760'000D, 0x0001'071F, 0x063A'190A, 0x8001'140D, 0xBE8A'037E, 0xBF81'0000}), true, 35);
  REQUIRE(p.has_value());
  CHECK(p->wave64 && p->vgprs == 35);
  REQUIRE(p->blocks.size() == 1);
  const auto& b = p->blocks[0];
  CHECK(b.offset == 0 && b.preds.empty() && b.phis.empty() && b.exit == ir::Exit::end());
  REQUIRE(b.insts.size() == 6);
  // Registers read before any write, in register order; v31 is not one: its lane 3 is a
  // parked scalar, which got the first trap temporary's code (108).
  CHECK(p->inputs == (Access{{ir::Reg::s(20), {0}},
                             {ir::Reg::s(108), {1}},
                             {ir::Reg::s(126), {2}},
                             {ir::Reg::s(127), {3}},
                             {ir::Reg::v(10), {4}},
                             {ir::Reg::v(12), {5}},
                             {ir::Reg::v(29), {6}}}));
  CHECK(b.insts[0].name() == "s_mov_b32");
  CHECK(b.insts[0].reads == (Access{{ir::Reg::s(126), {2}}}) && b.insts[0].writes == (Access{{ir::Reg::s(17), {7}}}));
  // The restore of the parked scalar is a scalar move.
  CHECK(b.insts[1].name() == "s_mov_b32" && b.insts[1].machine.offset == 4);
  CHECK(b.insts[1].reads == (Access{{ir::Reg::s(108), {1}}}) && b.insts[1].writes == (Access{{ir::Reg::s(13), {8}}}));
  // A vector instruction reads EXEC and the old value of the VGPR it writes.
  CHECK(b.insts[2].name() == "v_add_f32");
  CHECK(b.insts[2].reads == (Access{{ir::Reg::v(10), {4}},
                                    {ir::Reg::v(12), {5}},
                                    {ir::Reg::s(126), {2}},
                                    {ir::Reg::s(127), {3}},
                                    {ir::Reg::v(29), {6}}}));
  CHECK(b.insts[2].writes == (Access{{ir::Reg::v(29), {9}}}));
  CHECK(b.insts[2].read(ir::Reg::v(12)) == std::optional(ir::Value{5}));
  CHECK(!b.insts[2].read(ir::Reg::v(11)) && b.insts[2].write(ir::Reg::v(29)) == std::optional(ir::Value{9}));
  // s_add_u32 writes SCC.
  CHECK(b.insts[3].writes == (Access{{ir::Reg::s(1), {10}}, {ir::Reg::scc(), {11}}}));
  CHECK(b.insts[5].name() == "s_endpgm" && b.insts[5].reads.empty() && b.insts[5].writes.empty());
  CHECK(!ir::without_early_outs(*p) && !ir::without_skips(*p, true) && ir::left(*p).empty());
  CHECK(ir::ways(*p) == std::vector<std::optional<ir::Way>>(1));
}

TEST(ir_build_branch_to_entry) {
  // s_branch -1: the entry would need a phi for what the hardware set up.
  const auto p = ir::build(bytes({0xBF82'FFFF}), false, 32);
  REQUIRE(!p.has_value());
  CHECK(p.error() == shader::ShaderError::unsupported(0, "a branch to the program entry"));
}

namespace {
// Synthetic v10 lane 4/5 saves and restores, following the upstream #432
// cases. Lane 4 later carries a different scalar by itself.
constexpr u32 kSave = 0xD761'000A;
constexpr u32 kLo = 0x0001'0814, kHi = 0x0001'0A15;  // s20, s21
constexpr u32 kReadLo = 0xD760'0016, kReadHi = 0xD760'0017;
constexpr u32 kLane4 = 0x0001'090A, kLane5 = 0x0001'0B0A;
constexpr u32 kSingle = 0x0001'081E, kReadSingle = 0xD760'001F;
constexpr u32 kEnd = 0xBF81'0000;
}  // namespace

TEST(ir_reused_parked_pair_has_separate_scalar_lifetimes) {
  const auto code = bytes({kSave, kLo, kSave, kHi, 0x7E04'0281, kReadLo, kLane4, kReadHi, kLane5,
                           kSave, kSingle, kReadSingle, kLane4, kEnd});
  const auto single = ir::build(code, false, 32);
  REQUIRE(single);
  CHECK(ir::build(code, false, 32, true) == single);
  const auto ordinary = ir::build(code, true, 32);
  const auto retry = ir::build(code, true, 32, true);
  REQUIRE(ordinary && retry && retry->blocks.size() == 1);
  CHECK(*ordinary != *retry);
  std::vector<const ir::Inst*> wide, narrow;
  for (const auto& i : retry->blocks[0].insts) {
    if (i.name() == "s_mov_b64") wide.push_back(&i);
    if (i.name() == "s_mov_b32") narrow.push_back(&i);
  }
  REQUIRE(wide.size() == 2 && narrow.size() == 2);
  CHECK(wide[0]->read(ir::Reg::s(20)) && wide[0]->read(ir::Reg::s(21)));
  CHECK(wide[1]->write(ir::Reg::s(22)) && wide[1]->write(ir::Reg::s(23)));
  CHECK(wide[0]->writes == wide[1]->reads);
  CHECK(narrow[0]->read(ir::Reg::s(30)) && narrow[1]->write(ir::Reg::s(31)));
  CHECK(narrow[0]->writes == narrow[1]->reads);
  REQUIRE(narrow[0]->writes.size() == 1);
  CHECK(!wide[0]->write(narrow[0]->writes[0].first));
}

TEST(ir_reused_pair_requires_every_reaching_save_and_every_restore) {
  const auto unchanged = [](const std::vector<u8>& code) {
    const auto ordinary = ir::build(code, true, 32);
    REQUIRE(ordinary);
    CHECK(ir::build(code, true, 32, true) == ordinary);
  };
  // Another restore reads only one half.
  unchanged(bytes({kSave, kLo, kSave, kHi, kReadLo, kLane4, kReadHi, kLane5, kReadSingle, kLane4, kEnd}));
  // One branch overwrites only the low lane.
  unchanged(bytes({kSave, kLo, kSave, kHi, 0xBF06'8001, 0xBF85'0002, kSave, kSingle,
                   kReadLo, kLane4, kReadHi, kLane5, kEnd}));
  // One branch skips both halves of the save.
  unchanged(bytes({0xBF06'8001, 0xBF85'0004, kSave, kLo, kSave, kHi, kReadLo, kLane4, kReadHi,
                   kLane5, kSave, kSingle, kReadSingle, kLane4, kEnd}));

  // Both branches save the full pair. The restores read the joined values.
  const auto both = bytes({0xBF06'8001, 0xBF85'0005, kSave, kLo, kSave, kHi, 0xBF82'0004,
                           kSave, 0x0001'0818, kSave, 0x0001'0A19, kReadLo, kLane4, kReadHi,
                           kLane5, kSave, kSingle, kReadSingle, kLane4, kEnd});
  const auto retry = ir::build(both, true, 32, true);
  REQUIRE(retry);
  usize wide = 0;
  for (const auto& b : retry->blocks)
    for (const auto& i : b.insts)
      if (i.name() == "s_mov_b64") ++wide;
  CHECK(wide == 3);
}

TEST(ir_reused_pair_falls_back_when_definitions_or_code_space_run_out) {
  const auto unchanged = [](u32 registers, u32 saves) {
    std::vector<u8> code;
    const auto add = [&](const std::vector<u8>& x) { code.insert(code.end(), x.begin(), x.end()); };
    for (u32 v = 0; v < registers; ++v) {
      const auto pair = bytes({kSave + v, kLo, kSave + v, kHi, kReadLo, kLane4 + v, kReadHi, kLane5 + v});
      for (u32 k = 0; k < saves; ++k) add(pair);
      add(bytes({kSave + v, kSingle, kReadSingle, kLane4 + v}));
    }
    add(bytes({kEnd}));
    const auto ordinary = ir::build(code, true, 32);
    REQUIRE(ordinary);
    CHECK(ir::build(code, true, 32, true) == ordinary);
  };
  unchanged(1, 63);  // More saves than the per-lane bitset admits.
  unchanged(3, 42);  // 126 pairs cannot all get two private scalar codes.
}
