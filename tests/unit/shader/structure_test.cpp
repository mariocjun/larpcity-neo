// The per-lane form of small native programs: a branch on a compare result
// becomes the lane's own bit, a narrowed EXEC stays as a guard. The pass as a
// whole is checked against the Rust by `refdiff structure`.
#include "larp/shader/structure.h"

#include <array>
#include <cstring>
#include <vector>

#include "check.h"

using namespace larp;
namespace ir = larp::shader::ir;
namespace st = larp::shader::structure;

namespace {
std::vector<u8> bytes(std::initializer_list<u32> words) {
  std::vector<u8> b(words.size() * 4);
  std::memcpy(b.data(), words.begin(), b.size());
  return b;
}
using Conditions = std::array<std::pair<st::Bool, bool>, 2>;
}  // namespace

TEST(structure_branch_on_compare) {
  // v_cmp_gt_f32 vcc, v1, v2; s_cbranch_vccz +1; v_add_f32 v3, v1, v2; s_endpgm (wave32).
  const auto p = ir::build(bytes({0x7C08'0501, 0xBF86'0001, 0x0606'0501, 0xBF81'0000}), false, 32);
  REQUIRE(p.has_value());
  REQUIRE(p->blocks.size() == 3);
  const auto vcc = p->blocks[0].insts[0].write(ir::Reg::s(ir::kVcc));
  const auto exec = p->blocks[0].insts[0].read(ir::Reg::s(ir::kExec));
  REQUIRE(vcc.has_value() && exec.has_value());
  const auto s = st::structure(*p);
  REQUIRE(s.has_value());

  // The lanes whose compare holds go on to the add; the others take the branch.
  const st::Bool set = s->reach[1];
  CHECK(s->reach == (std::vector<st::Bool>{st::kTrue, set, st::kTrue}));
  CHECK(s->bools.node(set) == std::optional(std::tuple{st::Atom::lane(*vcc), st::kFalse, st::kTrue}));
  REQUIRE(s->exits.size() == 3);
  const st::LaneExit& x = s->exits[0];
  CHECK(x.kind == st::LaneExit::Branch && x.taken == 2 && x.not_taken == 1);
  CHECK(s->bools.node(x.when) == std::optional(std::tuple{st::Atom::lane(*vcc), st::kTrue, st::kFalse}));
  CHECK(s->exits[1].kind == st::LaneExit::Jump && s->exits[1].taken == 2 && s->exits[2].kind == st::LaneExit::End);
  CHECK(s->bools.support(x.when) == std::vector{st::Atom::lane(*vcc)});
  CHECK(!s->bools.node(st::kTrue) && st::Atom::lane(*vcc).values() == std::vector{*vcc});
  // EXEC holds every lane throughout: no instruction needs a guard.
  for (const auto& block : s->guards)
    for (const auto& g : block) CHECK(!g);
  CHECK(s->masks == (std::map<ir::Value, st::Bool>{{*exec, st::kTrue}, {*vcc, set}}));
  CHECK(s->active == (std::set<ir::Value>{*exec, *vcc}));
  CHECK(s->mask_bits(*vcc, std::nullopt) == std::optional(set) && !s->mask_bits(*vcc, *vcc));
  CHECK(s->highs.empty() && s->phi_masks.empty() && s->wide.empty() && s->scc_some.empty());
  CHECK(s->left.empty() && s->revived.empty() && s->leaks.empty());
  // s_cbranch_vccz: the console takes it when every lane's `when` holds.
  CHECK(s->wave_any == (std::vector<std::optional<bool>>{false, std::nullopt, std::nullopt}));

  // No lane both reaches the add and takes the branch.
  CHECK(!s->bools.meet(Conditions{{{set, true}, {x.when, true}}}));
  CHECK(s->bools.meet(Conditions{{{set, true}, {x.when, false}}}));
  st::Meets seen;
  CHECK(!s->bools.meet_seen(Conditions{{{set, true}, {x.when, true}}}, seen) && seen.none.size() == 1);

  st::Bools b = s->bools;
  CHECK(b.not_(set) == x.when && b.and_(set, x.when) == st::kFalse && b.or_(set, x.when) == st::kTrue);
  CHECK(b.xor_(set, x.when) == st::kTrue && b.implies(set, set) && !b.implies(st::kTrue, set));
  CHECK(b.var(st::Atom::lane(*vcc)) == std::optional(set) && !b.var(st::Atom::lane(*exec)));
  CHECK(b.compose(x.when, set, st::kTrue) == st::kFalse);
  CHECK(b.forget_where(set, [](usize) { return true; }) == st::kTrue && !b.overflowed());
  st::Reordered r(s->bools);
  const auto there = r.import(s->bools, x.when);
  REQUIRE(there.has_value());
  CHECK(r.node(*there) == std::optional(std::tuple{st::Atom::lane(*vcc), st::kTrue, st::kFalse}));

  // With the branch as the whole wave takes it, a lane learns nothing from the way it went.
  const auto wide = st::structure_wide(*p, {0});
  REQUIRE(wide.has_value());
  CHECK(wide->reach == (std::vector<st::Bool>{st::kTrue, st::kTrue, st::kTrue}) && wide->wide == std::set<usize>{0});
}

TEST(structure_guard_under_saved_exec) {
  // v_cmp_gt_f32 vcc, v1, v2; s_and_saveexec_b64 s0, vcc; v_add_f32 v3, v1, v2; s_endpgm (wave64).
  const auto p = ir::build(bytes({0x7C08'0501, 0xBE80'246A, 0x0606'0501, 0xBF81'0000}), true, 32);
  REQUIRE(p.has_value());
  REQUIRE(p->blocks.size() == 1 && p->blocks[0].insts.size() == 4);
  const auto& insts = p->blocks[0].insts;
  const auto vcc = insts[0].write(ir::Reg::s(ir::kVcc));
  const auto saved = insts[1].write(ir::Reg::s(0)), saved_hi = insts[1].write(ir::Reg::s(1));
  const auto narrowed = insts[1].write(ir::Reg::s(ir::kExec)), narrowed_hi = insts[1].write(ir::Reg::s(ir::kExec + 1));
  REQUIRE(vcc && saved && saved_hi && narrowed && narrowed_hi);
  const auto s = st::structure(*p);
  REQUIRE(s.has_value());
  // Every lane reaches the add, but only those of the compare run it.
  CHECK(s->reach == std::vector{st::kTrue});
  REQUIRE(s->guards.size() == 1 && s->guards[0].size() == 4);
  const auto guard = s->guards[0][2];
  REQUIRE(guard.has_value());
  CHECK(!s->guards[0][0] && !s->guards[0][1] && !s->guards[0][3]);
  CHECK(s->bools.node(*guard) == std::optional(std::tuple{st::Atom::lane(*vcc), st::kFalse, st::kTrue}));
  // The saved EXEC is all lanes, the new one the compare's.
  CHECK(s->mask_bits(*saved, std::nullopt) == std::optional(st::kTrue));
  CHECK(s->mask_bits(*narrowed, *narrowed_hi) == guard && !s->mask_bits(*narrowed, *saved_hi));
  CHECK(s->highs.at(*saved_hi) == *saved && s->highs.at(*narrowed_hi) == *narrowed);
  CHECK(s->active.contains(*narrowed) && s->active.contains(*vcc) && s->active.contains(*saved));
  // SCC of the saveexec is "some lane is left".
  const auto scc = insts[1].write(ir::Reg::scc());
  REQUIRE(scc.has_value());
  CHECK(s->scc_some == (std::map<ir::Value, st::Bool>{{*scc, *guard}}));
  CHECK(st::live_quad_sources(*p).empty());
}

TEST(structure_refuses_mismatched_blocks) {
  auto p = ir::build(bytes({0x7C08'0501, 0xBF86'0001, 0x0606'0501, 0xBF81'0000}), false, 32);
  REQUIRE(p.has_value());
  p->blocks[1].exit = ir::Exit::jump(7);
  const auto s = st::structure(*p);
  REQUIRE(!s.has_value());
  CHECK(s.error() == shader::ShaderError::isa(0, st::kMalformedProgram));
}

TEST(structure_safe_restrict_post_join_and_care_equivalence) {
  st::Bools b;
  const st::Bool a = b.atom(st::Atom::lane(ir::Value{0}), 0);
  const st::Bool bl = b.atom(st::Atom::lane(ir::Value{1}), 1);
  const st::Bool c = b.atom(st::Atom::uniform(ir::Value{2}), 2);
  const st::Bool na = b.not_(a);
  const st::Bool nbl = b.not_(bl);

  // Post-join reach care = A | (!A & B) = A | B: neither A nor B is forced.
  const st::Bool care = b.or_(a, b.and_(na, bl));
  CHECK(care == b.or_(a, bl));

  // Post-join formula f = (A & C) | (!A & B & C): given leaves all 3 nodes (divergent),
  // while safe_restrict collapses f under care to uniform C (1 node).
  const st::Bool f = b.or_(b.and_(a, c), b.and_(na, b.and_(bl, c)));
  CHECK(b.dag_size(f, 64) == 3);
  CHECK(b.given(f, care) == f);
  const st::Bool r = b.safe_restrict(f, care);
  CHECK(r == c);
  CHECK(b.dag_size(r, 64) == 1 && b.dag_size(r, 64) < b.dag_size(f, 64));
  CHECK(b.support(r) == std::vector{st::Atom::uniform(ir::Value{2})});
  CHECK(b.and_(f, care) == b.and_(r, care));
  CHECK(b.and_(b.xor_(f, r), care) == st::kFalse);

  // Exhaustive 2^3 truth-table check on (A, B, C) for (f & care) == (r & care).
  const auto eval3 = [&](st::Bool root, bool va, bool vb, bool vc) {
    st::Bool cur = root;
    while (const auto n = b.node(cur)) {
      const auto& [atom, lo, hi] = *n;
      const bool bit = atom.value.id == 0 ? va : (atom.value.id == 1 ? vb : vc);
      cur = bit ? hi : lo;
    }
    return cur == st::kTrue;
  };
  for (u32 mask = 0; mask < 8; ++mask) {
    const bool va = (mask & 1) != 0, vb = (mask & 2) != 0, vc = (mask & 4) != 0;
    const bool in_care = eval3(care, va, vb, vc);
    CHECK((eval3(f, va, vb, vc) && in_care) == (eval3(r, va, vb, vc) && in_care));
  }

  // Disjunctive contradiction !A & !B under A | B -> kFalse, and A | (B & C) -> A | C.
  const st::Bool dead = b.and_(na, nbl);
  CHECK(b.given(dead, care) == dead);
  CHECK(b.safe_restrict(dead, care) == st::kFalse);

  const st::Bool guard = b.or_(a, b.and_(bl, c));
  CHECK(b.given(guard, care) == guard);
  const st::Bool shrunk = b.safe_restrict(guard, care);
  CHECK(shrunk == b.or_(a, c));
  CHECK(b.dag_size(shrunk, 64) < b.dag_size(guard, 64));
  CHECK(b.and_(guard, care) == b.and_(shrunk, care));

  // Existential projection of a care-only variable above f's top variable (vc < vf):
  // care2 = (A & C) | (!A & B) implies B | C, where f2 = B | C does not test A.
  const st::Bool care2 = b.or_(b.and_(a, c), b.and_(na, bl));
  const st::Bool f2 = b.or_(bl, c);
  CHECK(b.given(f2, care2) == f2);
  CHECK(b.safe_restrict(f2, care2) == st::kTrue);
  CHECK(b.and_(f2, care2) == b.and_(st::kTrue, care2));
  CHECK(!b.overflowed());
}

TEST(structure_safe_restrict_monotonicity_and_bounds) {
  st::Bools b;
  std::vector<st::Bool> pool{st::kFalse, st::kTrue};
  for (u32 i = 0; i < 7; ++i) pool.push_back(b.atom(st::Atom::uniform(ir::Value{i}), i));

  // Hong et al. (DAC 1997) non-monotonicity case: g = (x2 & x3) | (x4 & x5) is shared by
  // both x0 branches of h = (x0 & (x1 | g)) | (!x0 & (!x1 | g)); restricting only one branch
  // under care = !x0 | !x2 | x4 breaks sharing in raw Restrict (7 -> 9 nodes), so safe_restrict
  // must keep the 7-node base diagram.
  const st::Bool x0 = pool[2], x1 = pool[3], x2 = pool[4], x3 = pool[5], x4 = pool[6], x5 = pool[7];
  const st::Bool g = b.or_(b.and_(x2, x3), b.and_(x4, x5));
  const st::Bool h = b.or_(b.and_(x0, b.or_(x1, g)), b.and_(b.not_(x0), b.or_(b.not_(x1), g)));
  const st::Bool care_grow = b.or_(b.not_(x0), b.or_(b.not_(x2), x4));
  const usize h_size = b.dag_size(h, 64);
  CHECK(h_size == 7 && b.given(h, care_grow) == h);
  const st::Bool h_safe = b.safe_restrict(h, care_grow);
  CHECK(b.dag_size(h_safe, 64) <= h_size);
  CHECK(b.and_(h, care_grow) == b.and_(h_safe, care_grow));

  // Randomized 50x50 property test over 7-variable ROBDDs: exact care-set equivalence
  // ((f & care) == (r & care)) and strict DAG-size monotonicity vs Bools::given.
  u64 state = 0x517C'C1B7'2722'0A95ull;
  const auto next = [&] {
    state += 0x9E37'79B9'7F4A'7C15ull;
    u64 z = state;
    z = (z ^ (z >> 30)) * 0xBF58'476D'1CE4'E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D0'49BB'1331'11EBull;
    return z ^ (z >> 31);
  };
  for (usize step = 0; step < 96; ++step) {
    const st::Bool lhs = pool[static_cast<usize>(next() % pool.size())];
    const st::Bool rhs = pool[static_cast<usize>(next() % pool.size())];
    switch (next() % 4) {
      case 0:
        pool.push_back(b.and_(lhs, rhs));
        break;
      case 1:
        pool.push_back(b.or_(lhs, rhs));
        break;
      case 2:
        pool.push_back(b.not_(lhs));
        break;
      default:
        pool.push_back(b.xor_(lhs, rhs));
        break;
    }
  }
  const usize n = std::min<usize>(pool.size(), 50);
  usize shrunk = 0;
  for (usize i = 0; i < n; ++i) {
    const st::Bool known = pool[i];
    for (usize j = 0; j < n; ++j) {
      const st::Bool f = pool[j];
      const st::Bool base = b.given(f, known);
      const st::Bool got = b.safe_restrict(f, known);
      CHECK(b.and_(f, known) == b.and_(got, known));
      const usize gs = b.dag_size(got, 1024);
      const usize bs = b.dag_size(base, 1024);
      CHECK(gs <= bs);
      if (gs < bs) ++shrunk;
    }
  }
  CHECK(shrunk > 0);
  CHECK(!b.overflowed());
  CHECK(!st::safe_restrict_enabled());
  CHECK(st::with_safe_restrict(true, [] { return st::safe_restrict_enabled(); }));
  CHECK(!st::safe_restrict_enabled());
}
