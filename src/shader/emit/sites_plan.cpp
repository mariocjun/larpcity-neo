// emit/sites.rs, its second part: the checks of a program's sites against its
// code (plan) and the substitution (apply). Function for function the Rust's,
// in its order; its notes say why each check is what it is.
#include <algorithm>
#include <cstdio>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "larp/shader/emit/made.h"
#include "larp/shader/emit/sites.h"
#include "larp/shader/resource.h"
#include "larp/shader/rule_trace.h"
#include "larp/shader/structure.h"
#include "sites_impl.h"

namespace larp::shader::emit::sites {

namespace {

using gfx10::Encoding;
using gfx10::Fields;
using gfx10::Instruction;
using gfx10::Operand;
using gfx10::Valu;
using ir::Block;
using ir::Exit;
using ir::Inst;
using ir::Program;
using ir::Reg;
using ir::Value;
using structure::Atom;
using structure::Bool;
using structure::Bools;
using structure::kFalse;
using structure::kTrue;
using structure::Structured;
namespace gf = gfx10::fields;

template <class T>
using Result = std::expected<T, std::string>;
using Error = std::unexpected<std::string>;

Error err(std::string why) { return Error(std::move(why)); }

constexpr usize kNever = ~usize{0};

// Why a check gave up: a condition outgrew the table of Bools, after which
// every condition built is wrong.
constexpr std::string_view kTooLarge = "lane conditions too large";

// The block of a read by an instruction that reads other lanes' registers
// (lane_live_in follows one lane, and such a read sees another lane's value
// wherever that lane is): no write on the reading lane's way ends it, and it
// always counts.
constexpr usize kAnywhere = ~usize{0};

// The reads that may see a register's value: per block holding such reads,
// the lanes in which one of them still sees it (kAnywhere for reads of other
// lanes' registers).
using Reads = std::map<usize, Bool>;
// Live registers with the reads that may see them.
using Live = std::map<Reg, Reads>;
// The lanes in which each value is so (the Rust's HashMap<Value, Bool>, only looked up).
using Of = std::unordered_map<u32, Bool>;
using Values = std::unordered_set<u32>;

// `{:#x}`.
std::string hx(usize v) {
  char text[24];
  std::snprintf(text, sizeof text, "0x%zx", v);
  return text;
}

// `{:?}` of a Reg.
std::string dbg(Reg r) {
  if (r.is_s()) return "S(" + std::to_string(r.n()) + ")";
  if (r.is_scc()) return "Scc";
  return "V(" + std::to_string(r.n()) + ")";
}

std::string dbg(Commit c) { return std::string(c.kind == Commit::Eq ? "Eq(" : "Ne(") + std::to_string(c.value) + ")"; }

std::string str(std::string_view s) { return std::string(s); }

bool has(std::string_view n, std::string_view part) noexcept { return n.find(part) != std::string_view::npos; }

template <usize N>
bool starts_with_any(std::string_view n, const std::string_view (&list)[N]) noexcept {
  for (const std::string_view p : list)
    if (n.starts_with(p)) return true;
  return false;
}

template <class T>
bool in(const std::vector<T>& v, const T& x) {
  return std::ranges::find(v, x) != v.end();
}

const Bool* get(const Of& of, Value v) {
  const auto it = of.find(v.id);
  return it == of.end() ? nullptr : &it->second;
}

// A site in the program as built: its E and X blocks, and its body's instructions.
struct End {
  usize e = 0;
  usize x = 0;
  const Site* site = nullptr;
  std::optional<Range> body;
  // The substitution keeps VCC around the loop (vcc_keeper).
  bool vcc_kept = false;
};

// The instruction at `offset`, if exactly one has it: (block, index).
std::optional<std::pair<usize, usize>> unique_inst(const Program& p, usize offset) {
  std::optional<std::pair<usize, usize>> first;
  for (usize b = 0; b < p.blocks.size(); ++b) {
    const auto& insts = p.blocks[b].insts;
    for (usize i = 0; i < insts.size(); ++i) {
      if (insts[i].machine.offset != offset) continue;
      if (first) return std::nullopt;
      first = std::pair{b, i};
    }
  }
  return first;
}

// The one block at `offset` (copies of blocks share an offset: then none).
std::optional<usize> block_at(const Program& p, usize offset) {
  std::optional<usize> first;
  for (usize b = 0; b < p.blocks.size(); ++b) {
    if (p.blocks[b].offset != offset) continue;
    if (first) return std::nullopt;
    first = b;
  }
  return first;
}

// The instruction at `offset`, with its block.
std::optional<std::pair<usize, const Inst*>> inst_at(const Program& p, usize offset) {
  for (usize b = 0; b < p.blocks.size(); ++b)
    for (const Inst& i : p.blocks[b].insts)
      if (i.machine.offset == offset) return std::pair{b, &i};
  return std::nullopt;
}

// The registers of an operand (scalars and VGPRs only).
std::vector<Reg> regs_of(const Operand& op) {
  std::vector<Reg> out;
  if (op.kind == Operand::Scalar) {
    for (u8 k = 0; k < op.dwords; ++k) out.push_back(Reg::s(static_cast<u8>(op.code + k)));
  } else if (op.kind == Operand::Vector) {
    for (u8 k = 0; k < op.dwords; ++k) out.push_back(Reg::v(static_cast<u8>(op.code + k)));
  }
  return out;
}

// The value of an integer constant operand.
std::optional<u32> constant(const Operand& op) noexcept {
  if (op.kind == Operand::Const) {
    if (op.code >= 128 && op.code <= 192) return u32{op.code} - 128;
    if (op.code >= 193 && op.code <= 208) return static_cast<u32>(192 - static_cast<i32>(op.code));
    return std::nullopt;
  }
  if (op.kind == Operand::Literal) return op.literal;
  return std::nullopt;
}

bool plain(const Valu& v) noexcept {
  return v.abs == 0 && v.neg == 0 && v.opsel == 0 && !v.clamp && v.omod == 0 && !v.sdwa && !v.dpp;
}

// The body's instructions.
template <class F>
void each_range_inst(const Program& p, const Range& range, F&& f) {
  for (usize b = 0; b < p.blocks.size(); ++b) {
    const auto& insts = p.blocks[b].insts;
    for (usize i = 0; i < insts.size(); ++i)
      if (range.contains(b, i) && !f(insts[i])) return;
  }
}

template <class F>
bool any_range_inst(const Program& p, const Range& range, F&& f) {
  bool found = false;
  each_range_inst(p, range, [&](const Inst& i) {
    found = f(i);
    return !found;
  });
  return found;
}

// The value register `r` holds at a body's J where the body wrote it on the
// way from C (the value of a write or of a phi of the body's); none where it
// holds what entered C. (A block without a phi of `r` has the same value of
// it from each predecessor.)
std::optional<Value> body_value_at_j(const Program& p, const Range& range, Reg r) {
  usize b = range.j.first;
  usize end = range.j.second;
  for (usize step = 0; step < p.blocks.size(); ++step) {
    const usize from = b == range.c.first ? range.c.second : 0;
    const auto& insts = p.blocks[b].insts;
    for (usize i = std::max(end, from); i > from; --i)
      if (const auto v = insts[i - 1].write(r)) return v;
    if (!range.phis(b)) return std::nullopt;
    for (const ir::Phi& ph : p.blocks[b].phis)
      if (ph.reg == r) return ph.value;
    if (p.blocks[b].preds.empty()) return std::nullopt;
    b = p.blocks[b].preds.front();
    end = p.blocks[b].insts.size();
  }
  return std::nullopt;
}

// The meanings a site may give: a site without a body only the hit, zero and
// the committed t, and no field loads; a body's candidate registers no
// committed t, and exactly one candidate node pointer to the triangle. Each
// register has one meaning, and the decision register is no output.
Result<void> meanings_check(const Site& site) {
  std::optional<Meaning> bad;
  if (!site.body) {
    for (const Output& o : site.outputs) {
      if (o.meaning != Meaning::Hit && o.meaning != Meaning::Zero && o.meaning != Meaning::CommittedTOrEntry) {
        bad = o.meaning;
        break;
      }
    }
  } else {
    for (const Output& o : site.outputs) {
      if (o.meaning == Meaning::T) {
        bad = o.meaning;
        break;
      }
    }
    if (!bad) {
      for (const Output& o : site.body->candidates) {
        if (o.meaning == Meaning::CommittedTOrEntry) {
          bad = o.meaning;
          break;
        }
      }
    }
  }
  if (bad) return err("meanings: " + str(name(*bad)) + " where this site cannot give it");
  if (!site.body && !site.loads.empty()) return err("meanings: field loads at a site without a candidate body");
  const auto twice = [](std::span<const Output> list) {
    for (usize i = 0; i < list.size(); ++i)
      for (usize k = 0; k < i; ++k)
        if (list[k].reg == list[i].reg) return true;
    return false;
  };
  if (twice(site.outputs.span())) return err("meanings: an output listed twice");
  if (site.body) {
    const Body& body = *site.body;
    if (twice(body.candidates.span())) return err("meanings: a candidate register listed twice");
    for (const Output& c : body.candidates)
      if (impl::output(site, Reg::v(c.reg)))
        return err("meanings: v" + std::to_string(c.reg) + " is both an output and a candidate register");
    if (impl::output(site, Reg::v(body.decision))) return err("meanings: the decision register is an output");
    if (std::ranges::count_if(body.candidates, [](const Output& c) { return c.meaning == Meaning::Hit; }) != 1)
      return err("meanings: not exactly one candidate triangle pointer");
  }
  return {};
}

// Whether `inst` makes a lane's value from other lanes': a cross-lane read
// (DPP, lane reads and writes, permutes, a lane count), a lane mask turned
// into a number, a sample whose level of detail comes from neighbouring lanes.
bool across_lanes(const Inst& inst) {
  const std::string_view n = inst.name();
  if (const auto* v = std::get_if<Valu>(&inst.fields)) {
    static constexpr std::string_view kLane[] = {"v_readlane", "v_readfirstlane", "v_writelane", "v_permlane", "v_mbcnt"};
    return v->dpp.has_value() || starts_with_any(n, kLane);
  }
  if (std::holds_alternative<gf::Sop>(inst.fields)) {
    static constexpr std::string_view kMask[] = {"s_bcnt", "s_ff0",  "s_ff1",         "s_flbit",
                                                 "s_quadmask", "s_wqm", "s_bitreplicate"};
    return starts_with_any(n, kMask);
  }
  if (std::holds_alternative<gf::Image>(inst.fields)) {
    if (!(n.starts_with("image_sample") || n.starts_with("image_gather4"))) return false;
    for (usize i = 0; i <= n.size();) {
      usize j = n.find('_', i);
      if (j == std::string_view::npos) j = n.size();
      const std::string_view t = n.substr(i, j - i);
      if (t == "l" || t == "lz" || t == "d" || t == "cd") return false;
      i = j + 1;
    }
    return true;
  }
  return false;
}

// J: the walk after J takes the candidate's triangle pointer by a select
// whose lane mask is a compare of the decision register's value at J with a
// constant, under J's EXEC; which side of the select the candidate is on and
// the compare's kind give the values that commit, which must be the table's.
Result<void> commit_check(const Body& body, const Program& p, const Range& range) {
  const Output* hit = nullptr;
  for (const Output& c : body.candidates) {
    if (c.meaning == Meaning::Hit) {
      hit = &c;
      break;
    }
  }
  if (!hit) return err("commit: no candidate triangle pointer");
  const u8 cand = hit->reg;
  const Operand self = Operand::vector(cand, 1);
  const auto [jb, ji] = range.j;
  const auto& insts = p.blocks[jb].insts;
  std::optional<usize> found;
  for (usize k = ji; k < insts.size(); ++k) {
    const Inst& inst = insts[k];
    if (inst.name() == "v_cndmask_b32") {
      if (const auto* v = std::get_if<Valu>(&inst.fields)) {
        const usize two = std::min<usize>(2, v->src.size());
        if (std::ranges::any_of(v->src.begin(), v->src.begin() + static_cast<std::ptrdiff_t>(two),
                                [&](const Operand& s) { return s == self; })) {
          found = k;
          break;
        }
      }
    }
    if (inst.write(Reg::v(cand)) || inst.write(Reg::s(ir::kExec)))
      return err("commit: J's block writes the candidate pointer or EXEC at " + hx(inst.machine.offset) +
                 " before its select");
  }
  if (!found) return err("commit: no select of the candidate's triangle pointer in J's block from J on");
  const usize k = *found;
  const Inst& select = insts[k];
  const Valu& v = std::get<Valu>(select.fields);
  if (!plain(v) || v.src.size() < 2 || v.src[0] == v.src[1])
    return err("commit: the select at " + hx(select.machine.offset) + " is not a plain choice of the candidate's pointer");
  // (true: the candidate where the mask is set)
  const bool on_set = v.src[1] == self;
  const Reg mask = v.src.size() > 2 && v.src[2].kind == Operand::Scalar ? Reg::s(v.src[2].code) : Reg::s(ir::kVcc);
  const auto m = select.read(mask);
  if (!m) return err("commit: the select's mask is not read");
  const Inst* cmp = nullptr;
  usize cb = 0, ci = 0;
  for (usize b = 0; b < p.blocks.size() && !cmp; ++b) {
    const auto& list = p.blocks[b].insts;
    for (usize i = 0; i < list.size(); ++i) {
      if (std::ranges::any_of(list[i].writes, [&](const auto& w) { return w.second == *m; })) {
        cmp = &list[i];
        cb = b;
        ci = i;
        break;
      }
    }
  }
  if (!cmp) return err("commit: the mask of the select at " + hx(select.machine.offset) + " is not an instruction's");
  const auto* cv = std::get_if<Valu>(&cmp->fields);
  if (!cv) return err("commit: the select's mask is not a compare");
  const std::string_view cn = cmp->name();
  bool eq = false;
  if (cn == "v_cmp_eq_u32" || cn == "v_cmp_eq_i32") {
    eq = true;
  } else if (cn == "v_cmp_ne_u32" || cn == "v_cmp_ne_i32") {
    eq = false;
  } else {
    return err("commit: the select's mask comes from " + str(cn) + " at " + hx(cmp->machine.offset) +
               ", not an equality compare");
  }
  const Operand d = Operand::vector(body.decision, 1);
  std::optional<u32> value;
  if (cv->src.size() == 2) {
    if (cv->src[0] == d && plain(*cv)) {
      value = constant(cv->src[1]);
    } else if (cv->src[1] == d && plain(*cv)) {
      value = constant(cv->src[0]);
    }
  }
  if (!value)
    return err("commit: the compare at " + hx(cmp->machine.offset) + " is not of the decision register with a constant");
  // The decision register's value the compare reads is the one at J.
  const Reg decision = Reg::v(body.decision);
  const auto read = cmp->read(decision);
  if (!read) return err("commit: the compare does not read the decision register");
  bool at_j = false;
  if (std::pair{cb, ci} == range.j) {
    at_j = true;
  } else if (cb == jb && ci > ji && ci < k) {
    at_j = true;
    for (usize i = ji; i < ci; ++i)
      if (insts[i].write(decision)) at_j = false;
  } else {
    at_j = range.contains(cb, ci) && body_value_at_j(p, range, decision) == read;
  }
  if (!at_j)
    return err("commit: the compare at " + hx(cmp->machine.offset) +
               " does not read the decision register's value at J");
  // (the candidate's pointer as the edge into the body gives it)
  if (any_range_inst(p, range, [&](const Inst& i) { return i.write(Reg::v(cand)).has_value(); }))
    return err("commit: the body writes the candidate's triangle pointer");
  const Commit commit = eq == on_set ? Commit::eq(*value) : Commit::ne(*value);
  if (commit != body.commit)
    return err("commit: the walk commits where the decision register is " + dbg(commit) + ", the table says " +
               dbg(body.commit));
  return {};
}

// The checks of a body: from C to J it is entered only at C and left only to
// J, inside the walk; it holds no node test and no LDS access; it writes its
// decision register and no output register. Its instructions.
Result<Range> check_body(const Site& site, const Body& body, const Program& p, const std::vector<bool>& w) {
  // (a block's first instruction may be one the IR drops, `s_nop`: then the block's start)
  const auto at = [&](usize o) -> std::optional<std::pair<usize, usize>> {
    if (const auto i = unique_inst(p, o)) return i;
    if (const auto b = block_at(p, o)) return std::pair{*b, usize{0}};
    return std::nullopt;
  };
  const auto c = at(body.c);
  if (!c) return err("body: no single instruction or block at C");
  const auto j = at(body.j);
  if (!j) return err("body: no single instruction or block at J");
  if (!w[c->first] || !w[j->first]) return err("body: C or J outside the walk");
  if (const auto e = block_at(p, site.entry); e && (*e == c->first || *e == j->first))
    return err("body: C or J in E's block");
  std::vector<bool> blocks(p.blocks.size(), false);
  blocks[c->first] = true;
  if (c->first == j->first) {
    if (j->second <= c->second) return err("body: J before C in one block");
  } else {
    std::vector<usize> work = p.blocks[c->first].exit.successors();
    while (!work.empty()) {
      const usize b = work.back();
      work.pop_back();
      if (b == c->first) return err("body: a way back to C inside the body");
      if (!blocks[b]) {
        blocks[b] = true;
        if (b != j->first)
          for (const usize s : p.blocks[b].exit.successors()) work.push_back(s);
      }
    }
    if (!blocks[j->first]) return err("body: J is not reached from C");
    for (usize b = 0; b < p.blocks.size(); ++b) {
      if (!blocks[b]) continue;
      if (!w[b]) return err("body: it leaves the walk");
      if (b != c->first && std::ranges::any_of(p.blocks[b].preds, [&](usize q) { return !blocks[q]; }))
        return err("body: entered other than at C");
    }
  }
  Range range{*c, *j, std::move(blocks)};
  std::optional<std::string> bad;
  each_range_inst(p, range, [&](const Inst& inst) {
    const std::string at_inst = hx(inst.machine.offset);
    if (inst.name().starts_with("image_bvh")) {
      bad = "body: a node test at " + at_inst;
    } else if (std::holds_alternative<gf::Ds>(inst.fields)) {
      bad = "body: an LDS access at " + at_inst;
    } else if (std::holds_alternative<gf::Smem>(inst.fields)) {
      // (on the host the lanes in a body need not share a candidate, as the console's did)
      bad = "body: a scalar load at " + at_inst;
    } else if (across_lanes(inst)) {
      bad = "body: a cross-lane operation at " + at_inst + " (" + str(inst.name()) + ")";
    } else {
      for (const auto& wr : inst.writes) {
        if (impl::output(site, wr.first)) {
          bad = "body: it writes the output " + dbg(wr.first) + " at " + at_inst;
          break;
        }
      }
    }
    return !bad;
  });
  if (bad) return err(std::move(*bad));
  if (!any_range_inst(p, range, [&](const Inst& i) { return i.write(Reg::v(body.decision)).has_value(); }))
    return err("body: it does not write its decision register");
  if (auto ok = commit_check(body, p, range); !ok) return err(std::move(ok.error()));
  return range;
}

// The registers a walk's blocks `w` define (phis and instruction writes), by
// Reg::i. Where the site has a body: those its part outside the body writes,
// and VCC, which the substituted loop's test writes, unless the substitution
// keeps VCC around the loop; not the phis.
std::vector<bool> walk_defs(const Program& p, const std::vector<bool>& w, const Range* body, bool vcc_kept) {
  std::vector<bool> defined(ir::kRegs, false);
  for (usize b = 0; b < p.blocks.size(); ++b) {
    if (!w[b]) continue;
    const Block& block = p.blocks[b];
    if (!body)
      for (const ir::Phi& ph : block.phis) defined[ph.reg.i] = true;
    for (usize i = 0; i < block.insts.size(); ++i) {
      if (body && body->contains(b, i)) continue;
      for (const auto& wr : block.insts[i].writes) defined[wr.first.i] = true;
    }
  }
  if (body && !vcc_kept) defined[Reg::s(ir::kVcc).i] = true;
  return defined;
}

// For a site with a body whose walk, body included, never writes VCC: the
// scalar register K that keeps VCC from E to X' around the substituted loop,
// whose test writes VCC; none where the walk writes VCC itself. K is the
// lowest SGPR (for wave64 the lowest even pair) that the walk outside the
// body writes and the body neither reads nor writes.
Result<std::optional<u8>> vcc_keeper(const Program& p, const std::vector<bool>& w, const Range& range) {
  const u8 n = p.wave64 ? 2 : 1;
  std::vector<Reg> vcc;
  for (u8 i = 0; i < n; ++i) vcc.push_back(Reg::s(static_cast<u8>(ir::kVcc + i)));
  // (block, index, instruction) of the walk; `f` says when to stop.
  const auto walk_any = [&](const auto& f) {
    for (usize b = 0; b < p.blocks.size(); ++b) {
      if (!w[b]) continue;
      const auto& insts = p.blocks[b].insts;
      for (usize i = 0; i < insts.size(); ++i)
        if (f(b, i, insts[i])) return true;
    }
    return false;
  };
  if (walk_any([&](usize, usize, const Inst& inst) {
        return std::ranges::any_of(vcc, [&](Reg r) { return inst.write(r).has_value(); });
      }))
    return std::optional<u8>{};
  if (any_range_inst(p, range, [&](const Inst& inst) {
        return std::ranges::any_of(vcc, [&](Reg r) { return inst.read(r).has_value(); });
      }))
    return err("VCC: the body reads VCC, which the substituted loop's test writes");
  const auto written = [&](Reg r) {
    return walk_any([&](usize b, usize i, const Inst& inst) { return !range.contains(b, i) && inst.write(r).has_value(); });
  };
  const auto in_body = [&](Reg r) {
    return any_range_inst(p, range, [&](const Inst& inst) { return inst.read(r).has_value() || inst.write(r).has_value(); });
  };
  for (u32 k = 0; k < ir::kVcc; k += n) {
    bool all = true;
    for (u32 r = k; r < k + n && all; ++r) all = written(Reg::s(r)) && !in_body(Reg::s(r));
    if (all) return std::optional<u8>(static_cast<u8>(k));
  }
  return err("VCC: no scalar register the walk defines and the body leaves alone to keep VCC around the loop");
}

// The highest VGPR any instruction names.
std::optional<u8> highest_vgpr(const Program& p) {
  std::optional<u8> top;
  for (const Block& b : p.blocks) {
    for (const Inst& i : b.insts) {
      for (const auto* list : {&i.reads, &i.writes})
        for (const auto& [r, v] : *list)
          if (r.is_v() && (!top || r.n() > *top)) top = r.n();
    }
  }
  return top;
}

// The VGPRs whose old value `inst` reads in the lanes it writes, as the
// lowering reads it: an accumulator (v_fmac_f32, v_mac_*, v_dot*c),
// v_writelane_b32 (the other lanes keep theirs), and a write of part of a
// register (a 16-bit result, an SDWA destination that keeps the other bits,
// a _d16 load). ir::operand_reads leaves them out.
std::vector<Reg> old_reads(const Inst& inst) {
  const std::string_view n = inst.name();
  bool keeps = false;
  if (const auto* v = std::get_if<Valu>(&inst.fields)) {
    keeps = has(n, "mac_") || (n.starts_with("v_dot") && has(n, "c_")) || n == "v_writelane_b32" ||
            (v->sdwa ? v->sdwa->dst_sel < 6 && v->sdwa->dst_unused == 2 : made::partial(n));
  } else {
    keeps = (has(n, "load") || has(n, "read")) && (n.ends_with("_d16") || n.ends_with("_d16_hi"));
  }
  std::vector<Reg> out;
  if (!keeps) return out;
  for (const auto& w : inst.writes)
    if (w.first.is_v()) out.push_back(w.first);
  return out;
}

// The registers `inst` reads as operands, with the old values of old_reads.
std::vector<Reg> reads_of(const Program& p, const Inst& inst) {
  std::vector<Reg> regs = ir::operand_reads(p, inst);
  for (const Reg r : old_reads(inst))
    if (!in(regs, r)) regs.push_back(r);
  return regs;
}

// Checks 1 to 3, the ray and t min registers; the walk's blocks.
Result<std::vector<bool>> check_site(const Site& site, const Program& p) {
  const auto eb = block_at(p, site.entry);
  if (!eb) return err("entry: no single block at E");
  const auto xb = block_at(p, site.exit);
  if (!xb) return err("exit: no single block at X");
  const usize e = *eb, x = *xb;
  // W: reachable from E without passing X.
  std::vector<bool> w(p.blocks.size(), false);
  std::vector<usize> work{e};
  w[e] = true;
  bool reaches_x = false;
  while (!work.empty()) {
    const usize b = work.back();
    work.pop_back();
    for (const usize s : p.blocks[b].exit.successors()) {
      if (s == x) {
        reaches_x = true;
        continue;
      }
      if (!w[s]) {
        w[s] = true;
        work.push_back(s);
      }
    }
  }
  if (!reaches_x) return err("exit: X is not reached from E");
  // 1. One entry, one exit. A block no path from the program's entry reaches
  // has no edges (an `s_nop` after a branch, falling into a loop head).
  std::vector<bool> reached(p.blocks.size(), false);
  for (const usize b : ir::reverse_postorder(p.blocks)) reached[b] = true;
  if (!reached[e]) return err("entry: E is not reached from the program's entry");
  for (usize b = 0; b < p.blocks.size(); ++b) {
    if (!w[b]) continue;
    const Block& block = p.blocks[b];
    if (b != e && std::ranges::any_of(block.preds, [&](usize q) { return !w[q] && reached[q]; }))
      return err("one entry: an edge from outside enters the walk past E");
    const auto succ = block.exit.successors();
    if (std::ranges::any_of(succ, [&](usize s) { return !w[s] && s != x; }))
      return err("one exit: an edge leaves the walk elsewhere than to X");
  }
  if (std::ranges::none_of(p.blocks[e].preds, [&](usize q) { return !w[q] && reached[q]; }))
    return err("entry: E is not entered from outside the walk");
  std::vector<const Inst*> walk;
  for (usize b = 0; b < p.blocks.size(); ++b)
    if (w[b])
      for (const Inst& i : p.blocks[b].insts) walk.push_back(&i);
  // 2. The node tests: the listed ones, in the listed form.
  std::vector<const Inst*> tests;
  for (const Inst* i : walk)
    if (i->name().starts_with("image_bvh")) tests.push_back(i);
  const std::string_view form = site.bottom ? "image_bvh_intersect_ray" : "image_bvh64_intersect_ray";
  const usize node_dwords = site.bottom ? 1 : 2;
  std::vector<usize> listed{site.test};
  if (site.bottom) listed.push_back(*site.bottom);
  const auto is_listed = [&](usize o) {
    return std::ranges::any_of(tests, [&](const Inst* t) { return t->machine.offset == o && t->name() == form; });
  };
  if (tests.size() != listed.size() || !std::ranges::all_of(listed, is_listed))
    return err("node tests: not exactly the listed ones in the walk, as " + str(form));
  const Inst* test = *std::ranges::find_if(tests, [&](const Inst* t) { return t->machine.offset == site.test; });
  const auto* image = std::get_if<gf::Image>(&test->fields);
  if (!image) return err("node tests: not an image instruction");
  std::vector<u8> regs;
  for (const Operand& a : image->addr)
    for (const Reg r : regs_of(a))
      if (r.is_v()) regs.push_back(r.n());
  if (regs.size() != node_dwords + 10 ||
      !std::equal(site.ray.begin(), site.ray.end(), regs.begin() + static_cast<std::ptrdiff_t>(node_dwords)))
    return err("ray: the node test names other registers than the listed ones");
  // T min from a register: one the walk does not write, read by the listed test in W.
  if (site.tmin.in_register) {
    const Reg reg = Reg::v(site.tmin.reg);
    if (std::ranges::any_of(walk, [&](const Inst* i) { return i->write(reg).has_value(); }))
      return err("t min: the walk writes its register");
    if (std::ranges::none_of(
            walk, [&](const Inst* i) { return i->machine.offset == site.tmin.test && i->read(reg).has_value(); }))
      return err("t min: the listed triangle test is not in the walk or does not read it");
  }
  // 3. No store, atomic or export in the walk; LDS writes are its stack, and
  // the exchange that pops it (the top taken, the empty mark put) is the
  // only LDS atomic allowed.
  for (const Inst* inst : walk) {
    const std::string_view n = inst->name();
    const bool memory = std::holds_alternative<gf::Smem>(inst->fields) || std::holds_alternative<gf::Flat>(inst->fields) ||
                        std::holds_alternative<gf::Buffer>(inst->fields) ||
                        std::holds_alternative<gf::Image>(inst->fields);
    if (std::holds_alternative<gf::Exp>(inst->fields) || (memory && (has(n, "store") || has(n, "atomic"))) ||
        n == "s_sendmsg")
      return err("side effects: the walk stores, exports or sends");
    if (const auto* ds = std::get_if<gf::Ds>(&inst->fields)) {
      static constexpr std::string_view kPlain[] = {"ds_read", "ds_write", "ds_swizzle", "ds_permute", "ds_bpermute"};
      if (ds->gds || !(starts_with_any(n, kPlain) || n == "ds_wrxchg_rtn_b32"))
        return err("side effects: the walk holds an LDS atomic (" + str(n) + ")");
    }
  }
  return w;
}

// Whether EXEC at X is EXEC at E, as the query leaves it: X's first
// instruction sets EXEC from a register without reading it, or every edge
// from the walk into X carries EXEC as it was at E. The latter by a
// must-analysis over W of the registers that hold E's EXEC: a copy carries
// it, a save of EXEC carries its old value, an AND or OR of two such
// registers is it again; any other write ends it.
bool exec_kept(const Program& p, const std::vector<bool>& w, usize e, usize x) {
  const Reg exec = Reg::s(ir::kExec);
  if (!p.blocks[x].insts.empty()) {
    const Inst& first = p.blocks[x].insts.front();
    if (first.name() == "s_mov_b32" && first.write(exec) && !first.read(exec)) return true;
  }
  const auto transfer = [&](std::set<Reg>& held, const Inst& inst) {
    const std::string_view n = inst.name();
    const std::set<Reg> before = held;
    std::vector<std::vector<Reg>> src;
    std::optional<Reg> dst;
    if (const auto* sop = std::get_if<gf::Sop>(&inst.fields)) {
      for (const Operand& s : sop->src) src.push_back(regs_of(s));
      if (sop->dst) {
        const auto d = regs_of(*sop->dst);
        if (d.size() == 1) dst = d[0];
      }
    }
    const auto single_held = [&](usize k) { return k < src.size() && src[k].size() == 1 && before.contains(src[k][0]); };
    bool carried = false;
    if (n == "s_mov_b32") {
      carried = single_held(0);
    } else if (n == "s_and_b32" || n == "s_or_b32") {
      carried = single_held(0) && single_held(1);
    } else if (has(n, "saveexec")) {
      carried = before.contains(exec);
    }
    for (const auto& wr : inst.writes) held.erase(wr.first);
    if (carried && dst) held.insert(*dst);
  };
  const std::vector<usize> order = ir::reverse_postorder(p.blocks);
  // None: not reached yet (every register).
  std::vector<std::optional<std::set<Reg>>> out(p.blocks.size());
  bool changed = true;
  while (changed) {
    changed = false;
    for (const usize b : order) {
      if (!w[b]) continue;
      std::optional<std::set<Reg>> held;
      if (b == e) held = std::set<Reg>{exec};
      for (const usize q : p.blocks[b].preds) {
        if (!w[q] || !out[q]) continue;
        if (!held) {
          held = *out[q];
        } else {
          std::set<Reg> both;
          for (const Reg r : *held)
            if (out[q]->contains(r)) both.insert(r);
          held = std::move(both);
        }
      }
      if (!held) continue;
      for (const Inst& inst : p.blocks[b].insts) transfer(*held, inst);
      if (out[b] != held) {
        out[b] = std::move(held);
        changed = true;
      }
    }
  }
  for (const usize q : p.blocks[x].preds) {
    if (!w[q]) continue;
    if (!out[q] || !out[q]->contains(exec)) return false;
  }
  return true;
}

// Whether `inst` reads `r` only as the committed-status test reads a node
// pointer: a compare of it with 0 for equality, or its bit 2 (`r & 4`), which
// is 0 for a committed pointer (a triangle's) and for the query's 1 alike.
bool status_test(const Inst& inst, Reg r) {
  if (!r.is_v()) return false;
  const auto* v = std::get_if<Valu>(&inst.fields);
  if (!v || !plain(*v)) return false;
  // (inline constants: code 128 + n is n)
  const std::string_view n = inst.name();
  u8 code = 0;
  if (n == "v_cmp_eq_u32" || n == "v_cmp_ne_u32" || n == "v_cmpx_eq_u32" || n == "v_cmpx_ne_u32" ||
      n == "v_cmp_eq_i32" || n == "v_cmp_ne_i32" || n == "v_cmpx_eq_i32" || n == "v_cmpx_ne_i32") {
    code = 128;
  } else if (n == "v_and_b32") {
    code = 132;
  } else {
    return false;
  }
  const Operand self = Operand::vector(r.n(), 1);
  const Operand c = Operand::constant(code);
  return v->src.size() == 2 && ((v->src[0] == c && v->src[1] == self) || (v->src[0] == self && v->src[1] == c));
}

// Whether `inst` reads other lanes' registers: a cross-lane read
// (v_readlane, a first-lane read other than a proven per-lane resource
// loop's, which the lowering makes the lane's own), DPP, a lane permute.
bool other_lanes(const Inst& inst, const Values& own) {
  const std::string_view n = inst.name();
  if (const auto* v = std::get_if<Valu>(&inst.fields)) {
    return v->dpp.has_value() || n.starts_with("v_readlane") || n.starts_with("v_permlane") ||
           (n.starts_with("v_readfirstlane") &&
            std::ranges::none_of(inst.writes, [&](const auto& w) { return own.contains(w.second.id); }));
  }
  if (std::holds_alternative<gf::Ds>(inst.fields))
    return n == "ds_swizzle_b32" || n == "ds_permute_b32" || n == "ds_bpermute_b32";
  return false;
}

// The program's lane conditions as the lowering emits it, on a copy of the
// structuriser's booleans in which the checks build their own. (What a
// condition carried between passes of a loop forgets, and why: the Rust.)
struct Lanes {
  const Program& p;
  Bools b;
  // Reverse-postorder index of each block (kNever: not reached).
  std::vector<usize> index;
  // Per block, in predecessor order (the order of its phis' arguments): the
  // predecessor, and whether over its taken edge (the first successor).
  std::vector<std::vector<std::pair<usize, bool>>> incoming;
  // Per loop header: its loop's blocks, by reverse-postorder index.
  std::map<usize, std::vector<bool>> loops;
  // Per block: the headers of the loops holding it.
  std::vector<std::vector<usize>> within;
  // Per block: its mask joins, each its variable and what each predecessor brings.
  std::vector<std::vector<std::pair<Bool, std::vector<Bool>>>> joins;
  std::vector<std::vector<std::optional<Bool>>> guards;
  std::vector<Bool> reach;
  // Per block closed by a branch on a lane condition: when a lane takes it.
  std::vector<std::optional<Bool>> when;
  // The block defining each value.
  std::unordered_map<u32, usize> defs;
  // The first-lane reads of the proven per-lane resource loops: each lane's own value.
  Values own;
  // Per block: the site whose walk holds it.
  std::vector<std::optional<usize>> walk_of;
  // Per site: its walk's blocks, by reverse-postorder index.
  std::vector<std::vector<bool>> walk_sets;

  // The conditions of `st`, the structurised `p`, with the compares of the
  // per-lane resource loops that resource tracking proved (`res`) true in
  // every lane.
  static Result<Lanes> make(const Program& p, const Structured& st, const resource::Resources* res) {
    Lanes l{p, st.bools, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
    Bools& b = l.b;
    std::vector<Bool> proven;
    if (res) {
      for (const Value v : res->waterfall.reads) l.own.insert(v.id);
      for (const auto& [blk, i] : res->waterfall.compares) {
        const Inst& inst = p.blocks[blk].insts[i];
        // (the lane atom of a compare names the low dword of the mask it writes)
        std::optional<Value> mask;
        if (inst.name().starts_with("v_cmpx")) {
          mask = inst.write(Reg::s(ir::kExec));
        } else {
          for (const auto& w : inst.writes) {
            if (w.first.is_s()) {
              mask = w.second;
              break;
            }
          }
        }
        if (mask)
          if (const auto var = b.var(Atom::lane(*mask))) proven.push_back(*var);
      }
    }
    const auto lowered = [&](Bool x) {
      for (const Bool v : proven) x = b.compose(x, v, kTrue);
      return x;
    };
    for (const auto& block : st.guards) {
      std::vector<std::optional<Bool>> row;
      for (const auto& g : block) row.push_back(g ? std::optional<Bool>(lowered(*g)) : std::nullopt);
      l.guards.push_back(std::move(row));
    }
    for (const Bool r : st.reach) l.reach.push_back(lowered(r));
    for (const structure::LaneExit& e : st.exits)
      l.when.push_back(e.kind == structure::LaneExit::Branch ? std::optional<Bool>(lowered(e.when)) : std::nullopt);
    const usize n = p.blocks.size();
    for (usize blk = 0; blk < n; ++blk) {
      // (as the Rust's `extend`: a later definition of a value replaces an earlier one)
      for (const ir::Phi& ph : p.blocks[blk].phis) l.defs.insert_or_assign(ph.value.id, blk);
      for (const Inst& i : p.blocks[blk].insts)
        for (const auto& w : i.writes) l.defs.insert_or_assign(w.second.id, blk);
    }
    // (in the order of the joins' values: the same conditions from run to run)
    l.joins.resize(n);
    for (const auto& [id, brought] : st.phi_masks) {
      const auto def = l.defs.find(id.id);
      const auto var = b.var(Atom::phi(id));
      if (def == l.defs.end() || !var) continue;
      std::vector<Bool> low;
      for (const Bool m : brought) low.push_back(lowered(m));
      l.joins[def->second].emplace_back(*var, std::move(low));
    }
    const std::vector<usize> order = ir::reverse_postorder(p.blocks);
    l.index.assign(n, kNever);
    for (usize i = 0; i < order.size(); ++i) l.index[order[i]] = i;
    l.incoming.resize(n);
    for (usize q = 0; q < n; ++q) {
      const auto succ = p.blocks[q].exit.successors();
      for (usize k = 0; k < succ.size(); ++k) l.incoming[succ[k]].emplace_back(q, k == 0);
    }
    // Natural loops: each back edge's header with the blocks that reach the
    // edge's source without passing the header (the graph is reducible).
    for (const usize q : order) {
      for (const usize s : p.blocks[q].exit.successors()) {
        if (l.index[s] > l.index[q]) continue;
        auto& set = l.loops.try_emplace(s, order.size(), false).first->second;
        set[l.index[s]] = true;
        std::vector<usize> work{q};
        while (!work.empty()) {
          const usize x = work.back();
          work.pop_back();
          if (l.index[x] == kNever) continue;
          if (set[l.index[x]]) continue;
          set[l.index[x]] = true;
          for (const usize pred : p.blocks[x].preds) work.push_back(pred);
        }
      }
    }
    l.within.resize(n);
    for (usize blk = 0; blk < n; ++blk) {
      if (l.index[blk] == kNever) continue;
      // (a std::map: in the headers' order, as the Rust sorts them)
      for (const auto& [h, set] : l.loops)
        if (set[l.index[blk]]) l.within[blk].push_back(h);
    }
    if (b.overflowed()) return err(str(kTooLarge));
    l.walk_of.assign(n, std::nullopt);
    return l;
  }

  // `c` with the atoms born in any walk forgotten.
  Bool forget_walks(Bool c) {
    if (c == kFalse || c == kTrue) return c;
    return b.forget_where(c, [&](usize i) {
      return std::ranges::any_of(walk_sets, [&](const std::vector<bool>& w) { return i < w.size() && w[i]; });
    });
  }

  // The sites' walks (each the blocks of one).
  void set_walks(const std::vector<std::vector<bool>>& walks) {
    const usize reached = static_cast<usize>(std::ranges::count_if(index, [](usize i) { return i != kNever; }));
    walk_sets.clear();
    for (const auto& w : walks) {
      std::vector<bool> set(reached, false);
      for (usize blk = 0; blk < w.size(); ++blk)
        if (w[blk] && index[blk] != kNever) set[index[blk]] = true;
      walk_sets.push_back(std::move(set));
    }
    for (usize k = 0; k < walks.size(); ++k)
      for (usize blk = 0; blk < walks[k].size(); ++blk)
        if (walks[k][blk]) walk_of[blk] = k;
    // Which lanes reach code kept outside the walks is said of the program as
    // it is, in part by the walks' conditions, which the substitution takes
    // away: what is left holds for any value of them.
    for (usize blk = 0; blk < reach.size(); ++blk)
      if (!walk_of[blk]) reach[blk] = forget_walks(reach[blk]);
  }

  Bool or_(Bool a, Bool c) { return b.or_(a, c); }
  Bool and_(Bool a, Bool c) { return b.and_(a, c); }
  Bool not_(Bool a) { return b.not_(a); }

  // What holds in a lane that leaves block `q` over its taken edge (`taken`) or the other.
  Bool edge(usize q, bool taken) {
    const Exit& exit = p.blocks[q].exit;
    if (when[q] && exit.kind == Exit::Branch && exit.taken != exit.not_taken) return taken ? *when[q] : b.not_(*when[q]);
    return kTrue;
  }

  [[nodiscard]] bool inside(usize header, usize i) const {
    const auto it = loops.find(header);
    return it != loops.end() && i < it->second.size() && it->second[i];
  }

  // `c` with the atoms born in the loops of `headers` forgotten.
  Bool forget_loops(Bool c, std::span<const usize> headers) {
    if (headers.empty() || c == kFalse || c == kTrue) return c;
    return b.forget_where(
        c, [&](usize i) { return std::ranges::any_of(headers, [&](usize h) { return inside(h, i); }); });
  }

  // `c` with the atoms born in site `k`'s walk, and in the loops of `headers`, forgotten.
  Bool forget_walk(Bool c, usize k, std::span<const usize> headers) {
    if (c == kFalse || c == kTrue) return c;
    const std::vector<bool>& walk = walk_sets[k];
    return b.forget_where(c, [&](usize i) {
      return (i < walk.size() && walk[i]) || std::ranges::any_of(headers, [&](usize h) { return inside(h, i); });
    });
  }

  // The headers of the loops holding `from` or `also` and not `to`.
  [[nodiscard]] std::vector<usize> left(usize from, std::optional<usize> also, usize to) const {
    std::vector<usize> hs = within[from];
    if (also) hs.insert(hs.end(), within[*also].begin(), within[*also].end());
    std::erase_if(hs, [&](usize h) { return in(within[to], h); });
    std::ranges::sort(hs);
    hs.erase(std::unique(hs.begin(), hs.end()), hs.end());
    return hs;
  }

  // Backwards over the edge into block `s` from its `n`-th predecessor: of
  // the lanes at that predecessor's end, those that go to `s` and for which
  // `c` then holds at `s`.
  Bool carry_back(Bool c, usize s, usize n) {
    if (c == kFalse) return c;
    const auto [q, taken] = incoming[s][n];
    const usize header[1] = {s};
    if (index[s] <= index[q]) {
      // back to the previous pass
      c = forget_loops(c, header);
    } else {
      // A mask joined at `s` is, in a lane that comes from `q`, the one `q` brings.
      for (usize k = 0; k < joins[s].size(); ++k) c = b.compose(c, joins[s][k].first, joins[s][k].second[n]);
      // into a loop's first pass from before it
      if (loops.contains(s)) c = forget_loops(c, header);
    }
    const Bool e = edge(q, taken);
    return b.and_(c, e);
  }

  // Forwards over the same edge: of the lanes at the predecessor's end in
  // which `c` holds (about a value defined in block `d`), those that arrive
  // at `s` over it.
  Bool carry_fwd(Bool c, usize s, usize n, std::optional<usize> d) {
    if (c == kFalse) return c;
    const auto [q, taken] = incoming[s][n];
    // Out of a walk, which the query replaces: what the walk's code says is gone.
    if (walk_of[q] && walk_of[s] != walk_of[q]) {
      const std::vector<usize> out = left(q, d, s);
      return forget_walk(c, *walk_of[q], out);
    }
    const Bool e = edge(q, taken);
    c = b.and_(c, e);
    c = b.and_(c, reach[q]);
    if (index[s] <= index[q]) {
      // into the next pass
      const usize header[1] = {s};
      return forget_loops(c, header);
    }
    const std::vector<usize> out = left(q, d, s);
    c = forget_loops(c, out);
    for (usize k = 0; k < joins[s].size(); ++k) {
      const Bool differ = b.xor_(joins[s][k].first, joins[s][k].second[n]);
      const Bool same = b.not_(differ);
      c = b.and_(c, same);
    }
    return c;
  }

  // `c`, which says in which lanes value `v` is so, where block `u` reads
  // `v`: out of the loops holding its definition and not `u`.
  Bool at_use(Bool c, Value v, usize u) {
    const auto d = defs.find(v.id);
    if (d == defs.end() || c == kFalse) return c;
    const std::vector<usize> out = left(d->second, std::nullopt, u);
    return forget_loops(c, out);
  }

  // Whether some lane can run instruction `i` of block `blk` with `c` holding.
  bool runs(usize blk, usize i, Bool c) {
    if (c == kFalse) return false;
    std::vector<std::pair<Bool, bool>> all{{reach[blk], true}, {c, true}};
    if (guards[blk][i]) all.emplace_back(*guards[blk][i], true);
    return b.meet(all);
  }

  // The lanes in which what `inst` writes to `r` (block `blk`, index `i`)
  // carries what `of` follows, where its new value carries it in `fresh`: a
  // vector write under a guard is a choice per lane, the new value in the
  // guard's lanes and the old one in the others; a write that keeps part of
  // the old value or adds into it (old_reads) carries the old value in every
  // lane. Only lanes that reach the block hold what it writes.
  Bool written(const Of& of, const Inst& inst, usize blk, usize i, Reg r, Bool fresh) {
    const auto old = [&]() -> Bool {
      const auto v = inst.read(r);
      if (!v) return kFalse;
      const Bool* c = get(of, *v);
      return c ? at_use(*c, *v, blk) : kFalse;
    };
    Bool c = fresh;
    if (in(old_reads(inst), r)) {
      const Bool was = old();
      c = b.or_(fresh, was);
    } else if (guards[blk][i] && r.is_v()) {
      const Bool g = *guards[blk][i];
      const Bool was = old();
      const Bool ran = b.and_(g, fresh);
      const Bool ng = b.not_(g);
      const Bool kept = b.and_(ng, was);
      c = b.or_(ran, kept);
    }
    return b.and_(c, reach[blk]);
  }

  // The lanes in which the registers `data` that `inst` (in block `blk`)
  // reads carry what `of` follows. An instruction that reads other lanes'
  // registers carries it in every lane if any lane's does.
  Bool sources(const Of& of, const Inst& inst, usize blk, const std::vector<Reg>& data) {
    Bool c = kFalse;
    for (const auto& [r, v] : inst.reads) {
      const Bool* x = get(of, v);
      if (!x || !in(data, r)) continue;
      const Bool here = at_use(*x, v, blk);
      c = b.or_(c, here);
    }
    return c != kFalse && other_lanes(inst, own) ? kTrue : c;
  }

  // The registers among `operands` through which `inst` (in block `blk`)
  // reads a value `of` gives, each with the lanes in which it does: the lanes
  // `of` gives where `inst` reads its own lane's register, every lane where
  // it reads other lanes'.
  std::vector<std::pair<Reg, Bool>> used(const Of& of, const Inst& inst, usize blk, const std::vector<Reg>& operands) {
    const bool anywhere = other_lanes(inst, own);
    std::vector<std::pair<Reg, Bool>> out;
    for (const auto& [r, v] : inst.reads) {
      if (!in(operands, r)) continue;
      const Bool* c = get(of, v);
      if (!c || *c == kFalse) continue;
      out.emplace_back(r, anywhere ? kTrue : at_use(*c, v, blk));
    }
    return out;
  }

  // The lanes in which phi `ph` of block `blk` carries what `of` follows.
  Bool phi(const Of& of, usize blk, const ir::Phi& ph) {
    Bool c = kFalse;
    for (usize n = 0; n < ph.args.size(); ++n) {
      const Bool* x = get(of, ph.args[n]);
      if (!x) continue;
      const auto d = defs.find(ph.args[n].id);
      const Bool over = carry_fwd(*x, blk, n, d == defs.end() ? std::nullopt : std::optional<usize>(d->second));
      c = b.or_(c, over);
    }
    return c;
  }
};

// `of` with the lanes `c` added to value `v`'s; whether that changed it.
bool raise(Lanes& lanes, Of& of, Value v, Bool c) {
  if (c == kFalse) return false;
  const Bool* was = get(of, v);
  const Bool old = was ? *was : kFalse;
  const Bool now = lanes.or_(old, c);
  if (now == old) return false;
  of.insert_or_assign(v.id, now);
  return true;
}

// `r` read in block `at` in the lanes `c`, added to `live`.
void add_read(Lanes& lanes, Live& live, Reg r, usize at, Bool c) {
  if (c == kFalse) return;
  Bool& e = live[r].try_emplace(at, kFalse).first->second;
  e = lanes.or_(e, c);
}

using Skip = std::function<bool(const Inst&, Reg)>;

// lane_live_in over the instructions from..to of block `b`, from `now` (live
// after them) to live before them.
void backward(const Program& p, Lanes& lanes, usize b, usize from, usize to, Live& now, const Skip& skip) {
  const Block& block = p.blocks[b];
  for (usize k = to; k > from; --k) {
    const Inst& inst = block.insts[k - 1];
    const std::optional<Bool> guard = lanes.guards[b][k - 1];
    for (const auto& [r, value] : inst.writes) {
      const auto it = now.find(r);
      if (it == now.end()) continue;
      Reads& reads = it->second;
      if (guard && r.is_v()) {
        // Under a guard, only the guard's lanes have the old value ended.
        const Bool ng = lanes.not_(*guard);
        for (auto& [at, c] : reads)
          if (at != kAnywhere) c = lanes.and_(c, ng);
        std::erase_if(reads, [](const auto& e) { return e.second == kFalse; });
      } else {
        std::erase_if(reads, [](const auto& e) { return e.first != kAnywhere; });
      }
      if (reads.empty()) now.erase(it);
    }
    const bool anywhere = other_lanes(inst, lanes.own);
    for (const Reg r : reads_of(p, inst)) {
      if (skip(inst, r)) continue;
      if (anywhere && r.is_v()) {
        add_read(lanes, now, r, kAnywhere, kTrue);
      } else {
        add_read(lanes, now, r, b, guard.value_or(kTrue));
      }
    }
  }
}

// Whether a lane may reach block `e` outside EXEC (the query would then keep
// its outputs' old values in that lane): the guard of E's first vector
// instruction, if no instruction before it writes EXEC; otherwise taken as
// guarded.
bool entry_guarded(const Program& p, const std::vector<std::vector<std::optional<Bool>>>& guards, usize e) {
  const auto& insts = p.blocks[e].insts;
  for (usize k = 0; k < insts.size(); ++k) {
    if (insts[k].write(Reg::s(ir::kExec)) || guards[e][k]) return true;
    const auto& f = insts[k].fields;
    if (!(std::holds_alternative<gf::Sop>(f) || std::holds_alternative<gf::Sopp>(f) || std::holds_alternative<gf::Smem>(f)))
      return false;
  }
  return true;
}

// Registers live into each block as one lane runs the program with each walk
// a query (the Rust says how E, P, P', the body, J and X' go). A read for
// which `skip` holds does not count. Also, per site, what is live at its
// body's C.
Result<std::pair<std::vector<Live>, std::vector<Live>>> lane_live_in(const Program& p, Lanes& lanes,
                                                                     const std::vector<End>& ends, const Skip& skip) {
  const auto successors = [&](const std::vector<Live>& live, usize b) -> Result<Live> {
    std::vector<std::pair<usize, bool>> edges;
    const Exit& exit = p.blocks[b].exit;
    switch (exit.kind) {
      case Exit::Jump: edges.emplace_back(exit.taken, true); break;
      case Exit::Branch:
        edges.emplace_back(exit.taken, true);
        edges.emplace_back(exit.not_taken, false);
        break;
      case Exit::End: break;
      case Exit::Indirect: return err("live out: an indirect branch");
    }
    Live now;
    for (const auto& [s, taken] : edges) {
      const auto& in_edges = lanes.incoming[s];
      const usize n = static_cast<usize>(std::ranges::find(in_edges, std::pair{b, taken}) - in_edges.begin());
      for (const auto& [r, reads] : live[s]) {
        for (const auto& [at, c] : reads) {
          const Bool over = at == kAnywhere ? kTrue : lanes.carry_back(c, s, n);
          add_read(lanes, now, r, at, over);
        }
      }
    }
    return now;
  };
  std::vector<bool> guarded;
  for (const End& end : ends) guarded.push_back(entry_guarded(p, lanes.guards, end.e));
  // Live at the loop head P of site `k`, as E (from before the loop) and J
  // (over its back edge) see it: what X' and P' leave live, with what the
  // walk's atoms said forgotten.
  const auto head = [&](const std::vector<Live>& live, const std::vector<Live>& at_c, usize k) {
    const End& end = ends[k];
    Live now = live[end.x];
    if (!guarded[k]) std::erase_if(now, [&](const auto& e) { return impl::output(*end.site, e.first); });
    if (end.body) {
      for (const auto& [r, reads] : at_c[k]) {
        if (guarded[k] || !impl::candidate(*end.site, r))
          for (const auto& [at, c] : reads) add_read(lanes, now, r, at, c);
      }
    }
    for (auto& [r, reads] : now)
      for (auto& [at, c] : reads)
        if (at != kAnywhere) c = lanes.forget_walk(c, k, {});
    return now;
  };
  std::vector<Live> live(p.blocks.size());
  std::vector<Live> at_c(ends.size());
  bool changed = true;
  while (changed) {
    // (past an overflow the conditions are wrong and the loop need not end)
    if (lanes.b.overflowed()) return err(str(kTooLarge));
    changed = false;
    for (usize b = p.blocks.size(); b-- > 0;) {
      const auto site_at = std::ranges::find_if(ends, [&](const End& end) { return end.e == b; });
      if (site_at != ends.end()) {
        const usize k = static_cast<usize>(site_at - ends.begin());
        Live now = head(live, at_c, k);
        std::vector<Reg> inputs = impl::inputs(*ends[k].site);
        inputs.push_back(Reg::s(ir::kExec));
        for (const Reg r : inputs) add_read(lanes, now, r, b, kTrue);
        if (now != live[b]) {
          live[b] = std::move(now);
          changed = true;
        }
        continue;
      }
      const auto body_at = std::ranges::find_if(ends, [&](const End& end) { return end.body && end.body->blocks[b]; });
      if (body_at != ends.end()) {
        const usize k = static_cast<usize>(body_at - ends.begin());
        const Range& range = *body_at->body;
        const usize from = b == range.c.first ? range.c.second : 0;
        usize to = 0;
        Live now;
        if (b == range.j.first) {
          now = head(live, at_c, k);
          const u8 decision = ends[k].site->body ? ends[k].site->body->decision : u8{0};
          add_read(lanes, now, Reg::v(decision), b, kTrue);
          to = range.j.second;
        } else {
          to = p.blocks[b].insts.size();
          auto next = successors(live, b);
          if (!next) return err(std::move(next.error()));
          now = std::move(*next);
        }
        backward(p, lanes, b, from, to, now, skip);
        Live& into = b == range.c.first ? at_c[k] : live[b];
        if (now != into) {
          into = std::move(now);
          changed = true;
        }
        continue;
      }
      if (lanes.walk_of[b]) continue;
      auto next = successors(live, b);
      if (!next) return err(std::move(next.error()));
      Live now = std::move(*next);
      backward(p, lanes, b, 0, p.blocks[b].insts.size(), now, skip);
      if (now != live[b]) {
        live[b] = std::move(now);
        changed = true;
      }
    }
  }
  return std::pair{std::move(live), std::move(at_c)};
}

// Whether one of `reads` may see a value a lane holds when it enters X: some
// lane can enter X (`x_reach`) and the read's block with what is left of the
// read's condition holding.
bool may_read(Lanes& lanes, Bool x_reach, const Reads& reads) {
  for (const auto& [at, c] : reads) {
    if (at == kAnywhere) return true;
    const std::pair<Bool, bool> all[3] = {{x_reach, true}, {lanes.reach[at], true}, {c, true}};
    if (lanes.b.meet(all)) return true;
  }
  return false;
}

// What holds in every lane entering site `k`'s X (block `x`), for may_read.
Bool x_reach(Lanes& lanes, usize k, usize x) {
  const std::vector<usize> around = lanes.within[x];
  return lanes.forget_walk(lanes.reach[x], k, around);
}

// The registers whose values an ALU instruction's results carry as data,
// which Kept::derive follows: its sources, except a compare's (its result is
// a lane mask) and a select's condition. None: not an ALU instruction.
std::optional<std::vector<Reg>> data_sources(const Inst& inst) {
  const std::string_view n = inst.name();
  std::span<const Operand> src;
  if (const auto* v = std::get_if<Valu>(&inst.fields)) {
    if (n.starts_with("v_cmp")) return std::vector<Reg>{};
    src = v->src;
    if (n == "v_cndmask_b32") src = src.first(std::min<usize>(src.size(), 2));
  } else if (const auto* sop = std::get_if<gf::Sop>(&inst.fields)) {
    if (n.starts_with("s_cmp") || n.starts_with("s_bitcmp")) return std::vector<Reg>{};
    src = sop->src;
  } else {
    return std::nullopt;
  }
  std::vector<Reg> out;
  for (const Operand& s : src)
    for (const Reg r : regs_of(s)) out.push_back(r);
  return out;
}

// One step of following `tainted` forward through `block` (phis, then ALU
// results per data_sources); whether anything was added.
bool follow(const Block& block, Values& tainted) {
  bool changed = false;
  for (const ir::Phi& ph : block.phis) {
    if (!tainted.contains(ph.value.id) &&
        std::ranges::any_of(ph.args, [&](Value a) { return tainted.contains(a.id); })) {
      tainted.insert(ph.value.id);
      changed = true;
    }
  }
  for (const Inst& inst : block.insts) {
    const auto data = data_sources(inst);
    if (!data) continue;
    if (std::ranges::any_of(inst.reads, [&](const auto& r) { return in(*data, r.first) && tainted.contains(r.second.id); }))
      for (const auto& w : inst.writes) changed |= tainted.insert(w.second.id).second;
  }
  return changed;
}

// The values the view load at `offset` writes (its descriptor's four dwords).
Result<Values> view_words(const Program& p, usize offset) {
  const auto view = inst_at(p, offset);
  if (!view) return err("no instruction at the view load " + hx(offset));
  if (view->second->name() != "s_load_dwordx4") return err("the view load at " + hx(offset) + " is not s_load_dwordx4");
  Values out;
  for (const auto& w : view->second->writes) out.insert(w.second.id);
  return out;
}

// A listed load: of a structure's root, or of a field of the committed hit
// (after X) or of the candidate (inside a body).
struct Listed {
  enum Kind : u8 { Root, Committed, Candidate } kind = Root;
  Field what{};
  [[nodiscard]] std::optional<Field> field() const noexcept {
    return kind == Root ? std::nullopt : std::optional<Field>(what);
  }
  [[nodiscard]] bool is(Kind k, Field f) const noexcept { return kind == k && what == f; }
};

// A listed load in the program: its site, what it is, its block and index.
struct Placed {
  usize site = 0;
  Listed what;
  usize b = 0;
  usize i = 0;
};
// By offset. (The Rust's is a hash map; where it walks it, its order is the
// order of the errors: see sites.h.)
using Loads = std::map<usize, Placed>;

// The code a substitution keeps, for following values through it: everything
// outside the walks, and the bodies; each walk taken as its query.
struct Kept {
  const Program& p;
  std::span<const Site> sites;
  const std::vector<std::vector<bool>>& walks;
  const std::vector<std::optional<Range>>& ranges;
  std::vector<usize> order;

  [[nodiscard]] bool in_walk(usize b) const {
    return std::ranges::any_of(walks, [&](const std::vector<bool>& w) { return w[b]; });
  }
  [[nodiscard]] bool inst(usize b, usize i) const {
    return !in_walk(b) || std::ranges::any_of(ranges, [&](const auto& r) { return r && r->contains(b, i); });
  }
  [[nodiscard]] bool phis(usize b) const {
    return !in_walk(b) || std::ranges::any_of(ranges, [&](const auto& r) { return r && r->phis(b); });
  }

  // The kept instructions, with block and index.
  [[nodiscard]] std::vector<std::pair<usize, usize>> insts() const {
    std::vector<std::pair<usize, usize>> out;
    for (const usize b : order)
      for (usize i = 0; i < p.blocks[b].insts.size(); ++i)
        if (inst(b, i)) out.emplace_back(b, i);
    return out;
  }

  // The values a walk, taken as its query, passes on: each value entering E
  // (from outside the walk) in a register the query does not write reaches
  // every write of that register in the walk, and so does, where the site
  // has a body, the value the body leaves in it at J. A candidate register
  // is not passed on. With each value, the lanes in which a value it passes
  // on carries what `of` follows.
  std::vector<std::pair<Value, Bool>> through(Lanes& lanes, const Of& of) const {
    std::vector<std::pair<Value, Bool>> out;
    for (usize k = 0; k < sites.size(); ++k) {
      const Site& site = sites[k];
      const std::vector<bool>& w = walks[k];
      const auto e = block_at(p, site.entry);
      if (!e) continue;
      const Block& block = p.blocks[*e];
      for (const ir::Phi& ph : block.phis) {
        const auto meaning = impl::meaning(site, ph.reg);
        if ((meaning && !impl::reads_entry(*meaning)) || impl::candidate(site, ph.reg)) continue;
        Bool c = kFalse;
        for (usize n = 0; n < block.preds.size() && n < ph.args.size(); ++n) {
          const Value a = ph.args[n];
          const Bool* x = get(of, a);
          if (!x || w[block.preds[n]]) continue;
          const auto d = lanes.defs.find(a.id);
          const Bool over =
              lanes.carry_fwd(*x, *e, n, d == lanes.defs.end() ? std::nullopt : std::optional<usize>(d->second));
          c = lanes.or_(c, over);
        }
        // (round the query's loop from J: what the body's pass said is gone)
        if (ranges[k]) {
          if (const auto v = body_value_at_j(p, *ranges[k], ph.reg)) {
            if (const Bool* x = get(of, *v)) {
              const Bool round = lanes.forget_walk(*x, k, {});
              c = lanes.or_(c, round);
            }
          }
        }
        if (c == kFalse) continue;
        // (the walk's own values: a body's are its code's, which is kept)
        for (usize b = 0; b < p.blocks.size(); ++b) {
          if (!w[b]) continue;
          const Block& wb = p.blocks[b];
          if (!phis(b))
            for (const ir::Phi& q : wb.phis)
              if (q.reg == ph.reg) out.emplace_back(q.value, c);
          for (usize i = 0; i < wb.insts.size(); ++i) {
            if (inst(b, i)) continue;
            if (const auto v = wb.insts[i].write(ph.reg)) out.emplace_back(*v, c);
          }
        }
      }
    }
    return out;
  }

  // The lanes in which each value of the kept code derives from `seeds`,
  // followed forward until nothing changes: through phis, the data operands
  // of ALU instructions, the old value of a vector register written under a
  // guard and the walks. Each condition errs toward "derived".
  Of derive(Lanes& lanes, const Values& seeds) const {
    Of of;
    for (const u32 v : seeds) of.insert_or_assign(v, kTrue);
    bool changed = true;
    // (past an overflow the conditions are wrong and the loop need not end:
    // the caller fails on it)
    while (changed && !lanes.b.overflowed()) {
      changed = false;
      for (const usize b : order) {
        const Block& block = p.blocks[b];
        if (phis(b)) {
          for (const ir::Phi& ph : block.phis) {
            const Bool c = lanes.phi(of, b, ph);
            changed |= raise(lanes, of, ph.value, c);
          }
        }
        for (usize i = 0; i < block.insts.size(); ++i) {
          if (!inst(b, i)) continue;
          const Inst& in_ = block.insts[i];
          const auto data = data_sources(in_);
          const Bool fresh = data ? lanes.sources(of, in_, b, *data) : kFalse;
          for (const auto& [r, w] : in_.writes) {
            const Bool c = lanes.written(of, in_, b, i, r, fresh);
            changed |= raise(lanes, of, w, c);
          }
        }
      }
      for (const auto& [v, c] : through(lanes, of)) changed |= raise(lanes, of, v, c);
    }
    return of;
  }

  // Whether the instruction (block `b`, index `i`) reads as an operand a
  // value `of` gives, where some lane can run it so: in the lanes `of`
  // gives, or in any lane for an instruction that reads other lanes'
  // registers.
  bool reads(Lanes& lanes, const Of& of, usize b, usize i) const {
    const Inst& in_ = p.blocks[b].insts[i];
    const std::vector<Reg> operands = ir::operand_reads(p, in_);
    Bool c = kFalse;
    for (const auto& [r, x] : lanes.used(of, in_, b, operands)) c = lanes.or_(c, x);
    return lanes.runs(b, i, c);
  }
};

// The values the part of a walk outside its body writes to the registers `regs`.
Values walk_values(const Program& p, const std::vector<bool>& w, const Range* body, const std::vector<u8>& regs) {
  Values out;
  const auto ours = [&](Reg r) { return r.is_v() && in(regs, r.n()); };
  for (usize b = 0; b < p.blocks.size(); ++b) {
    if (!w[b]) continue;
    const Block& block = p.blocks[b];
    if (!body || !body->phis(b))
      for (const ir::Phi& ph : block.phis)
        if (ours(ph.reg)) out.insert(ph.value.id);
    for (usize i = 0; i < block.insts.size(); ++i) {
      if (body && body->contains(b, i)) continue;
      for (const auto& wr : block.insts[i].writes)
        if (ours(wr.first)) out.insert(wr.second.id);
    }
  }
  return out;
}

// Whether `inst` reads one of `values` as an operand (a load's old
// destination value is not its address; its address register may be its
// destination).
bool reads_any(const Program& p, const Inst& inst, const Values& values) {
  const std::vector<Reg> operands = ir::operand_reads(p, inst);
  return std::ranges::any_of(
      inst.reads, [&](const auto& r) { return values.contains(r.second.id) && in(operands, r.first); });
}

Bool union_of(Lanes& lanes, const std::vector<std::pair<Reg, Bool>>& all) {
  Bool u = kFalse;
  for (const auto& [r, c] : all) u = lanes.or_(u, c);
  return u;
}

// The uses of the node pointers' values (committed and candidate) and of the
// bases loaded through them (memory_check). What derives from them is
// followed by Kept::derive, each value with the lanes in which it does; a use
// counts only if some lane can run it with that condition holding.
Result<void> pointer_uses(const Program& p, const Kept& kept, Lanes& lanes, const Loads& at,
                          const std::vector<Values>& committed, const std::vector<Values>& candidate,
                          const Values& bases) {
  // Values made from a pointer; those that are not the pointer itself (a
  // copy, or a join with values not made from one); compare results that
  // only choose. Each with its lanes.
  Of made, inexact, chooser;
  for (const auto* sets : {&committed, &candidate})
    for (const Values& set : *sets)
      for (const u32 v : set) made.insert_or_assign(v, kTrue);
  for (const u32 v : bases) {
    made.insert_or_assign(v, kTrue);
    inexact.insert_or_assign(v, kTrue);
  }
  const auto compare = [](const Inst& inst) {
    const std::string_view n = inst.name();
    return n.starts_with("v_cmp") || n.starts_with("s_cmp") || n.starts_with("s_bitcmp");
  };
  const auto select_condition = [](const Inst& inst, Reg r) {
    if (inst.name() != "v_cndmask_b32") return false;
    const auto d = data_sources(inst);
    return d && !in(*d, r);
  };
  const auto all_status = [](const Inst& inst, const std::vector<std::pair<Reg, Bool>>& read) {
    return std::ranges::all_of(read, [&](const auto& x) { return status_test(inst, x.first); });
  };
  bool changed = true;
  while (changed && !lanes.b.overflowed()) {
    changed = false;
    for (const usize b : kept.order) {
      const Block& block = p.blocks[b];
      if (kept.phis(b)) {
        for (const ir::Phi& ph : block.phis) {
          Bool c = lanes.phi(made, b, ph);
          changed |= raise(lanes, made, ph.value, c);
          c = lanes.phi(inexact, b, ph);
          changed |= raise(lanes, inexact, ph.value, c);
          // (a mask joined from a chooser's lanes chooses in them)
          c = lanes.phi(chooser, b, ph);
          changed |= raise(lanes, chooser, ph.value, c);
        }
      }
      for (usize i = 0; i < block.insts.size(); ++i) {
        if (!kept.inst(b, i)) continue;
        const Inst& inst = block.insts[i];
        const std::vector<Reg> operands = reads_of(p, inst);
        const auto read = lanes.used(made, inst, b, operands);
        std::vector<std::pair<Reg, Bool>> conditions;
        for (const auto& x : lanes.used(chooser, inst, b, operands))
          if (select_condition(inst, x.first)) conditions.push_back(x);
        const Bool chosen = union_of(lanes, conditions);
        Bool new_made = kFalse, new_inexact = kFalse;
        const auto data = data_sources(inst);
        if (!read.empty() && compare(inst) && !all_status(inst, read)) {
          // (a compare's lane bit, where it runs)
          Bool c = union_of(lanes, read);
          if (lanes.guards[b][i]) c = lanes.and_(*lanes.guards[b][i], c);
          for (const auto& w : inst.writes) changed |= raise(lanes, chooser, w.second, c);
        } else if ((std::ranges::any_of(read, [&](const auto& x) { return !status_test(inst, x.first); }) && data &&
                    std::ranges::any_of(read, [&](const auto& x) { return in(*data, x.first); })) ||
                   chosen != kFalse) {
          // (a copy of the pointer itself is the pointer)
          const auto* v = std::get_if<Valu>(&inst.fields);
          const bool copy = inst.name() == "v_mov_b32" && v && !v->sdwa && !v->dpp;
          const Bool all = union_of(lanes, read);
          new_made = lanes.or_(all, chosen);
          Bool not_itself = all;
          if (copy) {
            const auto from = lanes.used(inexact, inst, b, operands);
            not_itself = union_of(lanes, from);
          }
          new_inexact = lanes.or_(not_itself, chosen);
        }
        // (a guarded write keeps the old value in the other lanes, made or not)
        for (const auto& [r, w] : inst.writes) {
          Bool c = lanes.written(made, inst, b, i, r, new_made);
          changed |= raise(lanes, made, w, c);
          c = lanes.written(inexact, inst, b, i, r, new_inexact);
          changed |= raise(lanes, inexact, w, c);
        }
      }
    }
    for (const auto& [v, c] : kept.through(lanes, made)) changed |= raise(lanes, made, v, c);
    for (const auto& [v, c] : kept.through(lanes, inexact)) changed |= raise(lanes, inexact, v, c);
    for (const auto& [v, c] : kept.through(lanes, chooser)) changed |= raise(lanes, chooser, v, c);
  }
  if (lanes.b.overflowed()) return err(str(kTooLarge));
  for (const auto& [b, i] : kept.insts()) {
    const Inst& inst = p.blocks[b].insts[i];
    const std::vector<Reg> operands = reads_of(p, inst);
    const usize o = inst.machine.offset;
    for (const auto& [r, c] : lanes.used(chooser, inst, b, operands)) {
      if (!select_condition(inst, r) && lanes.runs(b, i, c))
        return err("a compare of a node pointer's value chooses other than between values: " + dbg(r) + " at " + hx(o) +
                   " (" + str(inst.name()) + ")");
    }
    for (const auto& [r, c] : lanes.used(made, inst, b, operands)) {
      if (!lanes.runs(b, i, c)) continue;
      bool ok = false;
      if (status_test(inst, r)) {
        const auto exact = lanes.used(inexact, inst, b, {r});
        ok = !lanes.runs(b, i, exact.empty() ? kFalse : exact.front().second);
      } else {
        const auto data = data_sources(inst);
        const auto listed = at.find(o);
        ok = compare(inst) || (data && in(*data, r)) || (listed != at.end() && listed->second.what.kind != Listed::Root);
      }
      if (!ok)
        return err("a node pointer's value is used other than by the status test or as a listed load's address: " +
                   dbg(r) + " at " + hx(o) + " (" + str(inst.name()) + ")");
    }
  }
  return {};
}

// memory_check's last item: no use of a field load keeps bits the query does
// not give. The loaded value is followed as it is, with the lanes in which
// each value holds it: into phis and, in the lanes outside its guard, through
// a vector write under a guard, and through the walks; not through any
// instruction that computes from it, each of which is a use.
Result<void> unknown_bits(const Program& p, const Kept& kept, Lanes& lanes, const Loads& at) {
  const auto insts = kept.insts();
  for (const auto& [o, load] : at) {
    const auto field = load.what.field();
    if (!field) continue;
    const u32 unknown = impl::unknown(*field);
    if (unknown == 0) continue;
    // (the load's own value holds the field where it runs; elsewhere its old value)
    Of holds;
    bool changed = true;
    while (changed && !lanes.b.overflowed()) {
      changed = false;
      for (const usize blk : kept.order) {
        const Block& block = p.blocks[blk];
        if (kept.phis(blk)) {
          for (const ir::Phi& ph : block.phis) {
            const Bool c = lanes.phi(holds, blk, ph);
            changed |= raise(lanes, holds, ph.value, c);
          }
        }
        for (usize k = 0; k < block.insts.size(); ++k) {
          if (!kept.inst(blk, k)) continue;
          const Inst& inst = block.insts[k];
          const Bool fresh = blk == load.b && k == load.i ? kTrue : kFalse;
          for (const auto& [r, w] : inst.writes) {
            const Bool c = lanes.written(holds, inst, blk, k, r, fresh);
            changed |= raise(lanes, holds, w, c);
          }
        }
      }
      for (const auto& [v, c] : kept.through(lanes, holds)) changed |= raise(lanes, holds, v, c);
    }
    if (lanes.b.overflowed()) return err(str(kTooLarge));
    for (const auto& [blk, k] : insts) {
      const Inst& inst = p.blocks[blk].insts[k];
      const std::vector<Reg> operands = reads_of(p, inst);
      std::vector<Reg> read;
      for (const auto& [r, c] : lanes.used(holds, inst, blk, operands))
        if (lanes.runs(blk, k, c)) read.push_back(r);
      for (const Reg r : read) {
        const auto* valu = std::get_if<Valu>(&inst.fields);
        if (!valu)
          return err("the field load at " + hx(o) + " (" + str(name(*field)) + ") is read at " + hx(inst.machine.offset) +
                     " other than by an ALU instruction");
        const auto self = [&](const Operand& op) {
          const auto regs = regs_of(op);
          return !regs.empty() && regs.front() == r;
        };
        const bool is_plain = valu->abs == 0 && valu->neg == 0 && valu->opsel == 0 && !valu->sdwa && !valu->dpp;
        const auto konst = [&](usize n) { return n < valu->src.size() ? constant(valu->src[n]) : std::nullopt; };
        const auto& src = valu->src;
        const std::string_view n = inst.name();
        bool drops = false;
        if (is_plain) {
          if (n == "v_and_b32" && src.size() == 2 && self(src[0])) {
            const auto c = constant(src[1]);
            drops = c && (*c & unknown) == 0;
          } else if (n == "v_and_b32" && src.size() == 2 && self(src[1])) {
            const auto c = constant(src[0]);
            drops = c && (*c & unknown) == 0;
          } else if (n == "v_lshrrev_b32" && src.size() == 2 && self(src[1])) {
            const auto s = konst(0);
            drops = s && *s < 32 && (unknown >> *s) == 0;
          } else if (n == "v_bfe_u32" && src.size() == 3 && self(src[0])) {
            const auto off = konst(1), width = konst(2);
            drops = off && width && *off < 32 && *width < 32 && ((unknown >> *off) & ((u32{1} << *width) - 1)) == 0;
          }
        }
        if (!drops)
          return err("the field load at " + hx(o) + " (" + str(name(*field)) + "): its use at " +
                     hx(inst.machine.offset) + " (" + str(inst.name()) + ") may keep bits the query does not give");
      }
    }
  }
  return {};
}

// The checks of the structure's memory (the Rust lists them): each site's
// walk starts from its listed view; every memory access in the code kept
// whose address derives from a structure view, a node pointer or a loaded
// base is a listed load; a node pointer's value is read only by the
// committed-status test, by address arithmetic and by compares that only
// choose between values; a field load's unknown bits are dropped by each use.
Result<void> memory_check(std::span<const Site> sites, const Program& p, Lanes& lanes,
                          const std::vector<std::vector<bool>>& walks, const std::vector<std::optional<Range>>& ranges) {
  const auto inside = [&](usize b) { return std::ranges::any_of(walks, [&](const auto& w) { return w[b]; }); };
  const std::vector<usize> order = ir::reverse_postorder(p.blocks);
  const Kept kept{p, sites, walks, ranges, order};
  // The view each walk starts from.
  std::vector<Values> views;
  for (const Site& site : sites) {
    auto words = view_words(p, site.view);
    if (!words) return err(std::move(words.error()));
    Values from = *words;
    for (bool more = true; more;) {
      more = false;
      for (const usize b : order) more |= follow(p.blocks[b], from);
    }
    const auto test_at = inst_at(p, site.test);
    if (!test_at) return err(str(kPanicked));
    const Inst& test = *test_at->second;
    bool feeds = false;
    if (const auto* image = std::get_if<gf::Image>(&test.fields)) {
      const auto from_view = [&](Reg r) {
        const auto v = test.read(r);
        return v && from.contains(v->id);
      };
      if (!site.bottom) {
        usize taken = 0;
        for (const Operand& a : image->addr) {
          for (const Reg r : regs_of(a)) {
            if (taken++ >= 2) break;
            if (from_view(r)) feeds = true;
          }
        }
      } else {
        const auto regs = regs_of(image->rsrc);
        feeds = !regs.empty() && from_view(regs.front());
      }
    }
    if (!feeds)
      return err("the node test at " + hx(site.test) + " does not take its nodes from the view loaded at " +
                 hx(site.view));
    views.push_back(std::move(*words));
  }
  // The listed loads, each where and what it must be.
  Loads at;
  for (usize k = 0; k < sites.size(); ++k) {
    const Site& site = sites[k];
    std::vector<std::pair<usize, Listed>> listed;
    for (const usize o : site.roots) listed.emplace_back(o, Listed{Listed::Root, {}});
    for (const Load& l : site.loads) listed.emplace_back(l.at, Listed{Listed::Committed, l.field});
    if (site.body)
      for (const Load& l : site.body->loads) listed.emplace_back(l.at, Listed{Listed::Candidate, l.field});
    for (const auto& [o, what] : listed) {
      const auto where = unique_inst(p, o);
      if (!where) return err("no single instruction at the listed load " + hx(o));
      const auto [b, i] = *where;
      const Inst& load = p.blocks[b].insts[i];
      const std::string_view n = load.name();
      switch (what.kind) {
        case Listed::Root:
          if (inside(b) || !(n == "global_load_dword" || n == "s_load_dword"))
            return err("the root load at " + hx(o) + " is not a global_load_dword or s_load_dword outside the walk");
          break;
        case Listed::Committed:
          if (inside(b) || n != "global_load_dword")
            return err("the field load at " + hx(o) + " is not a global_load_dword outside the walks");
          break;
        case Listed::Candidate:
          if (!(ranges[k] && ranges[k]->contains(b, i)) || n != "global_load_dword")
            return err("the candidate's field load at " + hx(o) + " is not a global_load_dword in its body");
          break;
      }
      if (what.kind != Listed::Root && !(load.writes.size() == 1 && load.writes[0].first.is_v()))
        return err("the field load at " + hx(o) + " writes other than one VGPR");
      if (!at.try_emplace(o, Placed{k, what, b, i}).second) return err("the load at " + hx(o) + " is listed twice");
    }
  }
  bool unwritten = false;
  const auto loaded = [&](const auto& pick) {
    Values out;
    for (const auto& [o, l] : at) {
      if (!pick(l.site, l.what)) continue;
      const auto& writes = p.blocks[l.b].insts[l.i].writes;
      if (writes.empty()) {
        unwritten = true;
        continue;
      }
      out.insert(writes[0].second.id);
    }
    return out;
  };
  // The node pointers: those the walk's part outside the body leaves in the
  // committed outputs, and in the candidate registers.
  const auto pointer_regs = [](std::span<const Output> list) {
    std::vector<u8> regs;
    for (const Output& o : list)
      if (impl::pointer(o.meaning)) regs.push_back(o.reg);
    return regs;
  };
  std::vector<Values> committed, candidate;
  for (usize k = 0; k < sites.size(); ++k) {
    const Range* body = ranges[k] ? &*ranges[k] : nullptr;
    committed.push_back(walk_values(p, walks[k], body, pointer_regs(sites[k].outputs.span())));
    candidate.push_back(walk_values(
        p, walks[k], body, sites[k].body ? pointer_regs(sites[k].body->candidates.span()) : std::vector<u8>{}));
  }
  const Values bases = loaded([](usize, const Listed& what) { return what.field() == Field::Base; });
  if (unwritten) return err(str(kPanicked));
  // Every access through an address from the structures is listed: every one
  // some lane can run with its address so derived.
  Values seeds;
  for (const auto* sets : {&views, &committed, &candidate})
    for (const Values& set : *sets) seeds.insert(set.begin(), set.end());
  seeds.insert(bases.begin(), bases.end());
  const Of tainted = kept.derive(lanes, seeds);
  if (lanes.b.overflowed()) return err(str(kTooLarge));
  for (const auto& [b, i] : kept.insts()) {
    const Inst& inst = p.blocks[b].insts[i];
    if (!kept.reads(lanes, tainted, b, i)) continue;
    const auto& f = inst.fields;
    const bool memory = std::holds_alternative<gf::Smem>(f) || std::holds_alternative<gf::Flat>(f) ||
                        std::holds_alternative<gf::Buffer>(f) || std::holds_alternative<gf::Image>(f) ||
                        std::holds_alternative<gf::Ds>(f);
    if (memory && !at.contains(inst.machine.offset))
      return err("an unlisted access at " + hx(inst.machine.offset) + " (" + str(inst.name()) +
                 ") through an address from a structure view or a node pointer");
    if (std::holds_alternative<gf::Exp>(f))
      return err("an export at " + hx(inst.machine.offset) + " of a structure address");
  }
  // Each listed load's address from its own site: a root from its view
  // (followed outside the walks), a field from its site's (or pair's)
  // pointers and the bases loaded through them.
  for (const auto& [o, l] : at) {
    bool derived = false;
    std::string_view whose;
    if (l.what.kind == Listed::Root) {
      Values from = views[l.site];
      for (bool more = true; more;) {
        more = false;
        for (const usize b : order)
          if (!inside(b)) more |= follow(p.blocks[b], from);
      }
      derived = reads_any(p, p.blocks[l.b].insts[l.i], from);
    } else {
      Values from;
      if (l.what.kind == Listed::Committed) {
        std::vector<usize> group{l.site};
        if (sites[l.site].pair) group.push_back(*sites[l.site].pair);
        for (const usize s : group) {
          // (a pair that names no site: the Rust indexes past its list)
          if (s >= committed.size()) return err(str(kPanicked));
          from.insert(committed[s].begin(), committed[s].end());
        }
        const Values more = loaded(
            [&](usize s, const Listed& w) { return in(group, s) && w.is(Listed::Committed, Field::Base); });
        from.insert(more.begin(), more.end());
        whose = "committed pointers";
      } else {
        from = candidate[l.site];
        const Values more =
            loaded([&](usize s, const Listed& w) { return s == l.site && w.is(Listed::Candidate, Field::Base); });
        from.insert(more.begin(), more.end());
        whose = "candidate's pointers";
      }
      const Of followed = kept.derive(lanes, from);
      derived = kept.reads(lanes, followed, l.b, l.i);
    }
    if (!derived) {
      if (l.what.kind == Listed::Root)
        return err("the root load at " + hx(o) + " does not take its address from its site's view");
      return err("the load at " + hx(o) + " does not take its address from its site's " + str(whose));
    }
  }
  if (auto ok = pointer_uses(p, kept, lanes, at, committed, candidate, bases); !ok) return ok;
  return unknown_bits(p, kept, lanes, at);
}

// The checks made on the lane conditions of `lanes`: check 4, the reads of
// the node pointers a walk leaves, and memory_check.
Result<void> lane_checks(std::span<const Site> sites, const Program& p, Lanes& lanes,
                         const std::vector<std::vector<bool>>& walks, const std::vector<End>& ends,
                         const std::vector<std::optional<Range>>& ranges) {
  // 4. What a walk defines (in a site with a body: its part outside the
  // body) and a lane may read after its X, with every walk a query: only its
  // listed outputs; and what such a walk defines and its body reads: only the
  // candidate registers. The code kept outside the walks runs on the
  // substituted program, where the walks' conditions no longer exist: its
  // guards must not name them.
  for (usize b = 0; b < p.blocks.size(); ++b) {
    if (lanes.walk_of[b] || lanes.index[b] == kNever) continue;
    for (usize i = 0; i < p.blocks[b].insts.size(); ++i) {
      if (const auto g = lanes.guards[b][i]; g && lanes.forget_walks(*g) != *g)
        return err("the code at " + hx(p.blocks[b].insts[i].machine.offset) +
                   " outside the walks runs under a condition a walk makes");
    }
  }
  const Reg exec = Reg::s(ir::kExec);
  auto lived = lane_live_in(p, lanes, ends, [](const Inst&, Reg) { return false; });
  if (!lived) return err(std::move(lived.error()));
  const auto& [live, at_c] = *lived;
  for (usize k = 0; k < walks.size() && k < ends.size(); ++k) {
    const End& end = ends[k];
    const std::string where = "site " + std::to_string(k) + " (E " + hx(end.site->entry) + "): ";
    const std::vector<bool> defined = walk_defs(p, walks[k], end.body ? &*end.body : nullptr, end.vcc_kept);
    const Bool x = x_reach(lanes, k, end.x);
    for (const auto& [r, reads] : live[end.x]) {
      if (r != exec && defined[r.i] && !impl::output(*end.site, r) && may_read(lanes, x, reads))
        return err(where + "live out: " + dbg(r) +
                   ", which the walk defines, may be read after X and is not listed");
    }
    if (end.body) {
      const Range& range = *end.body;
      for (const auto& [r, reads] : at_c[k]) {
        if (r != exec && defined[r.i] && !impl::candidate(*end.site, r) &&
            std::ranges::any_of(reads, [&](const auto& e) { return e.first == kAnywhere || range.blocks[e.first]; }))
          return err(where + "live into the body: " + dbg(r) +
                     ", which the walk defines, is read in the body and is not a candidate register");
      }
    }
  }
  // A node pointer a walk leaves is read after X only by the committed-status
  // test and, in a program that lists field loads, by address arithmetic
  // (memory_check follows where that goes).
  const bool fields = std::ranges::any_of(sites, [](const Site& s) { return !s.loads.empty() || s.body.has_value(); });
  std::vector<bool> pointers(ir::kRegs, false);
  for (const Site& s : sites)
    for (const Output& o : s.outputs)
      if (impl::pointer(o.meaning)) pointers[Reg::v(o.reg).i] = true;
  const Skip skip = [&](const Inst& inst, Reg r) {
    if (!pointers[r.i]) return false;
    if (status_test(inst, r)) return true;
    if (!fields) return false;
    const auto d = data_sources(inst);
    return d && in(*d, r);
  };
  auto others = lane_live_in(p, lanes, ends, skip);
  if (!others) return err(std::move(others.error()));
  const std::vector<Live>& other = others->first;
  for (usize k = 0; k < ends.size(); ++k) {
    const End& end = ends[k];
    const Site& site = *end.site;
    const std::string where = "site " + std::to_string(k) + " (E " + hx(site.entry) + "): ";
    if (std::ranges::count_if(site.outputs, [](const Output& o) { return o.meaning == Meaning::Hit; }) != 1)
      return err(where + "not exactly one hit output");
    if (std::ranges::count_if(site.outputs, [](const Output& o) { return o.meaning == Meaning::CommittedTOrEntry; }) > 1)
      return err(where + "more than one committed-t output");
    const Bool x = x_reach(lanes, k, end.x);
    for (const Output& o : site.outputs) {
      if (!impl::pointer(o.meaning)) continue;
      const auto reads = other[end.x].find(Reg::v(o.reg));
      if (reads != other[end.x].end() && may_read(lanes, x, reads->second))
        return err(where + (o.meaning == Meaning::Hit ? "hit" : "instance") + " output " + dbg(Reg::v(o.reg)) +
                   " may be read after X other than by the committed-status test");
    }
  }
  auto memory = memory_check(sites, p, lanes, walks, ranges);
  if (!memory) {
    if (memory.error() == kPanicked) return memory;
    return err("structure memory: " + memory.error());
  }
  return {};
}

// What a listed load becomes.
struct Source {
  bool reg = false;
  u8 n = 0;
  static constexpr Source constant(u8 k) noexcept { return {false, k}; }
  static constexpr Source vgpr(u8 v) noexcept { return {true, v}; }
};

using Edit = std::optional<std::string_view>;  // the error, if any

// The listed load at `offset` (in every block holding it) replaced by a copy
// of `from` into its destination: v_mov_b32 or s_mov_b32.
Edit replace_load(std::vector<Block>& blocks, usize offset, Source from, bool wave64, u16 vgprs) {
  bool found = false;
  for (Block& block : blocks) {
    for (Inst& inst : block.insts) {
      if (inst.machine.offset != offset) continue;
      found = true;
      u32 src = 0;
      if (from.reg) {
        src = 256 + u32{from.n};
      } else if (from.n <= 64) {
        // (inline constants 0 to 64 are codes 128 to 192)
        src = 128 + u32{from.n};
      } else {
        return "listed load replacement";
      }
      Instruction machine;
      if (!inst.writes.empty() && inst.writes.front().first.is_v()) {
        // v_mov_b32 v<dst>, src
        const u32 dst = inst.writes.front().first.n();
        machine = Instruction{offset, Encoding::Vop1, 1, {0x7E00'0000u | dst << 17 | 1u << 9 | src}};
      } else if (!inst.writes.empty() && inst.writes.front().first.is_s() && !from.reg &&
                 inst.writes.front().first.n() < 106) {
        // s_mov_b32 s<dst>, constant
        const u32 dst = inst.writes.front().first.n();
        machine = Instruction{offset, Encoding::Sop1, 3, {0xBE80'0000u | dst << 16 | 3u << 8 | src}};
      } else {
        return "listed load destination";
      }
      auto made_inst = ir::inst_of(std::move(machine), wave64, vgprs);
      if (!made_inst || !*made_inst) return "listed load replacement";
      inst = std::move(**made_inst);
    }
  }
  if (!found) return "listed load";
  return std::nullopt;
}

// An instruction we encode, checked to decode as `name`.
std::expected<Inst, std::string_view> encoded(std::vector<u32> words, Encoding encoding, u16 opcode,
                                              std::string_view name, usize offset, bool wave64, u16 vgprs) {
  auto inst = ir::inst_of(Instruction{offset, encoding, opcode, std::move(words)}, wave64, vgprs);
  if (!inst || !*inst) return std::unexpected(std::string_view("an instruction the substitution encodes"));
  if ((*inst)->name() != name)
    return std::unexpected(std::string_view("an instruction the substitution encodes decodes otherwise"));
  return std::move(**inst);
}

// The substitution of a site with a candidate body: E traces the ray and goes
// to the loop head P; P steps the query and, where it has a candidate, goes
// to P' (the candidate's registers) and the body from C; the body goes from J
// to the commit and back to P; where the query is done, P goes to X' (the
// committed hit's registers) and X. The listed field loads become copies of
// the field registers.
Edit body_loop(const Planned& planned, const Range& range, std::vector<Block>& blocks, bool wave64, u16 vgprs) {
  const Site& site = *planned.site;
  if (!site.body) return "body";
  const Body& body = *site.body;
  const usize e = planned.e, x = planned.x;
  const Synthetic s = planned.synthetic(Kind::Candidate);
  for (const Load& l : site.loads) {
    const auto slot = field_slot(l.field);
    const Source from = slot ? Source::vgpr(static_cast<u8>(planned.fields + *slot)) : Source::constant(0);
    if (const auto bad = replace_load(blocks, l.at, from, wave64, vgprs)) return bad;
  }
  for (const Load& l : body.loads) {
    const auto slot = field_slot(l.field);
    const Source from =
        slot ? Source::vgpr(static_cast<u8>(u32{s.spare} + kCandidateFields + *slot)) : Source::constant(0);
    if (const auto bad = replace_load(blocks, l.at, from, wave64, vgprs)) return bad;
  }
  const usize n = blocks.size();
  const usize head = n, cand = n + 1, commit = n + 2, out = n + 3;
  const auto block = [](usize offset, std::vector<Inst> insts, Exit exit) {
    return Block{offset, {}, {}, std::move(insts), exit};
  };
  // The body from C to J.
  const auto c = range.c, j = range.j;
  usize into = c.first;
  if (c.second != 0) {
    const usize end = c.first == j.first ? j.second : blocks[c.first].insts.size();
    std::vector<Inst> tail(blocks[c.first].insts.begin() + static_cast<std::ptrdiff_t>(c.second),
                           blocks[c.first].insts.begin() + static_cast<std::ptrdiff_t>(end));
    const Exit exit = c.first == j.first ? Exit::jump(commit) : blocks[c.first].exit;
    blocks.push_back(block(body.c, std::move(tail), exit));
    into = n + 4;
  }
  if (c.second == 0 || c.first != j.first) {
    blocks[j.first].insts.resize(std::min(j.second, blocks[j.first].insts.size()));
    blocks[j.first].exit = Exit::jump(commit);
  }
  // E, P, P', the commit and X'; where the walk never writes VCC, K keeps it
  // from E to X' (s_mov_b32 / s_mov_b64 s<K>, vcc at E, and back at X').
  const u32 op = wave64 ? 4 : 3;
  const std::string_view mov_name = wave64 ? "s_mov_b64" : "s_mov_b32";
  const u32 vcc = ir::kVcc;
  const auto mov = [&](u32 dst, u32 src, usize offset) {
    return encoded({0xBE80'0000u | dst << 16 | op << 8 | src}, Encoding::Sop1, static_cast<u16>(op), mov_name, offset,
                   wave64, vgprs);
  };
  std::vector<Inst> save, restore;
  if (planned.vcc) {
    auto to_k = mov(*planned.vcc, vcc, site.entry);
    if (!to_k) return to_k.error();
    save.push_back(std::move(*to_k));
    auto from_k = mov(vcc, *planned.vcc, site.exit);
    if (!from_k) return from_k.error();
    restore.push_back(std::move(*from_k));
  }
  blocks[e].insts.clear();
  blocks[e].insts.push_back(planned.synthetic(Kind::Trace).inst(site.entry, wave64));
  for (Inst& i : save) blocks[e].insts.push_back(std::move(i));
  blocks[e].exit = Exit::jump(head);
  const u32 flag = static_cast<u8>(planned.spare + kProceed);
  // v_cmp_ne_u32_e32 vcc, 0, v<flag>; s_cbranch_vccz (to X')
  auto test = encoded({0x7C00'0000u | 0xC5u << 17 | flag << 9 | 128u}, Encoding::Vopc, 0xC5, "v_cmp_ne_u32", site.entry,
                      wave64, vgprs);
  if (!test) return test.error();
  auto branch = encoded({0xBF80'0000u | 6u << 16}, Encoding::Sopp, 6, "s_cbranch_vccz", site.entry, wave64, vgprs);
  if (!branch) return branch.error();
  std::vector<Inst> at_head;
  at_head.push_back(planned.synthetic(Kind::Proceed).inst(site.entry, wave64));
  at_head.push_back(std::move(*test));
  at_head.push_back(std::move(*branch));
  std::vector<Inst> at_out;
  at_out.push_back(planned.synthetic(Kind::Committed).inst(site.exit, wave64));
  for (Inst& i : restore) at_out.push_back(std::move(i));
  std::vector<Block> added;
  added.push_back(block(site.entry, std::move(at_head), Exit::branch(out, cand)));
  added.push_back(block(body.c, {s.inst(body.c, wave64)}, Exit::jump(into)));
  added.push_back(block(body.j, {planned.synthetic(Kind::Commit).inst(body.j, wave64)}, Exit::jump(head)));
  added.push_back(block(site.exit, std::move(at_out), Exit::jump(x)));
  // (C's tail, if C was inside its block, after them)
  blocks.insert(blocks.begin() + static_cast<std::ptrdiff_t>(n), std::make_move_iterator(added.begin()),
                std::make_move_iterator(added.end()));
  return std::nullopt;
}

// Removes the blocks no longer reached from the entry, keeping the others in order.
void drop_unreachable(std::vector<Block>& blocks) {
  std::vector<bool> seen(blocks.size(), false);
  std::vector<usize> work{0};
  seen[0] = true;
  while (!work.empty()) {
    const usize b = work.back();
    work.pop_back();
    for (const usize s : blocks[b].exit.successors()) {
      if (!seen[s]) {
        seen[s] = true;
        work.push_back(s);
      }
    }
  }
  std::vector<usize> fresh(blocks.size(), kNever);
  usize n = 0;
  for (usize b = 0; b < seen.size(); ++b)
    if (seen[b]) fresh[b] = n++;
  std::vector<Block> old = std::move(blocks);
  blocks.clear();
  for (usize b = 0; b < old.size(); ++b) {
    if (!seen[b]) continue;
    Block& block = old[b];
    if (block.exit.kind == Exit::Jump) {
      block.exit = Exit::jump(fresh[block.exit.taken]);
    } else if (block.exit.kind == Exit::Branch) {
      block.exit = Exit::branch(fresh[block.exit.taken], fresh[block.exit.not_taken]);
    }
    blocks.push_back(std::move(block));
  }
}

// apply on the blocks without phis (registers named, values renamed afterwards).
Edit edit(const Plan& plan, std::vector<Block>& blocks, bool wave64, u16 vgprs) {
  const auto find = [&](usize offset) -> std::optional<usize> {
    for (usize b = 0; b < blocks.size(); ++b)
      if (blocks[b].offset == offset) return b;
    return std::nullopt;
  };
  for (const Planned& planned : plan.sites) {
    const Site& site = *planned.site;
    const auto e = find(site.entry);
    if (!e) return "E";
    const auto x = find(site.exit);
    if (!x) return "X";
    if (planned.body) {
      for (const usize r : site.roots)
        if (const auto bad = replace_load(blocks, r, Source::constant(1), wave64, vgprs)) return bad;
      if (const auto bad = body_loop(planned, *planned.body, blocks, wave64, vgprs)) return bad;
      // The spare registers of the site 0 at the program's start.
      blocks[0].insts.insert(blocks[0].insts.begin(), planned.synthetic(Kind::Init).inst(blocks[0].offset, wave64));
    } else {
      blocks[*e].insts.clear();
      blocks[*e].insts.push_back(planned.synthetic(Kind::Query).inst(site.entry, wave64));
      blocks[*e].exit = Exit::jump(*x);
      for (const usize r : site.roots)
        if (const auto bad = replace_load(blocks, r, Source::constant(1), wave64, vgprs)) return bad;
    }
  }
  drop_unreachable(blocks);
  return std::nullopt;
}

// Whether every per-lane resource loop whose compare resource tracking proves
// on `p`, as plan took it, is proven on `q`, `p` with its sites substituted,
// which is the program the lowering emits. Copies of a block share their
// instructions' offsets and need not be proven alike, so every instruction of
// `q` at the offset of a compare proven on `p` must be proven on `q`.
bool loops_kept(const NativeProgram& native, const Program& p, const Program& q) {
  const auto proven = [&](const Program& of) -> std::optional<std::set<std::pair<usize, usize>>> {
    const auto st = structure::structure(of);
    if (!st) return std::nullopt;
    const auto res = resource::track(of, native.layout, native.stage, &*st);
    if (!res) return std::nullopt;
    return std::set<std::pair<usize, usize>>(res->waterfall.compares.begin(), res->waterfall.compares.end());
  };
  const auto before = proven(p);
  if (!before) return true;
  std::set<usize> offsets;
  for (const auto& [b, i] : *before) offsets.insert(p.blocks[b].insts[i].machine.offset);
  const auto after = proven(q);
  if (!after) return offsets.empty();
  for (usize b = 0; b < q.blocks.size(); ++b)
    for (usize i = 0; i < q.blocks[b].insts.size(); ++i)
      if (offsets.contains(q.blocks[b].insts[i].machine.offset) && !after->contains({b, i})) return false;
  return true;
}

}  // namespace

std::expected<Plan, std::string> plan_sites(u64 hash, std::span<const Site> sites, const NativeProgram& native,
                                            const Program& p) {
  if (p.wave64) return err("a wave64 program (the sites are read for wave32)");
  const u32 first = impl::first_ordinal(hash);
  // Spare VGPRs: above every register the program names.
  const auto highest = highest_vgpr(p);
  u16 spare = std::max<u16>(p.vgprs, highest ? static_cast<u16>(u16{*highest} + 1) : u16{0});
  const auto st = structure::structure(p);
  if (!st) {
    if (st.error().reason == structure::kMalformedProgram) return err(str(kPanicked));
    return err("structurisation: " + st.error().message());
  }
  // The resources as the program translates with its walks (its per-lane
  // loops proven there are lowered as one pass). Untracked, none is taken as proven.
  const auto res = resource::track(p, native.layout, native.stage, &*st);
  if (!res && res.error().reason == resource::kMalformedProgram) return err(str(kPanicked));
  Plan plan;
  std::vector<std::vector<bool>> walks;
  std::vector<std::optional<Range>> ranges;
  for (usize k = 0; k < sites.size(); ++k) {
    const Site& site = sites[k];
    const auto at = [&](const std::string& why) {
      return err("site " + std::to_string(k) + " (E " + hx(site.entry) + "): " + why);
    };
    auto w = check_site(site, p);
    if (!w) return at(w.error());
    if (const auto ok = meanings_check(site); !ok) return at(ok.error());
    if (site.pair) {
      const usize m = *site.pair;
      if (m == k || m >= sites.size() || sites[m].pair != std::optional<usize>(k))
        return at("pair: the other site does not name this one");
    }
    std::optional<Range> range;
    if (site.body) {
      auto checked = check_body(site, *site.body, p, *w);
      if (!checked) return at(checked.error());
      range = std::move(*checked);
    }
    std::optional<u8> vcc;
    if (range) {
      const auto keeper = vcc_keeper(p, *w, *range);
      if (!keeper) return at(keeper.error());
      vcc = *keeper;
    }
    walks.push_back(std::move(*w));
    ranges.push_back(range);
    if (site.body && static_cast<u16>(spare + kSpares) > 256) return err("no spare VGPR for the queries");
    const u8 fields = site.pair && *site.pair < k ? plan.sites[*site.pair].fields
                                                  : static_cast<u8>(static_cast<u8>(spare) + kCommittedFields);
    plan.sites.push_back(Planned{first + static_cast<u32>(k), &site, static_cast<u8>(spare), fields,
                                 block_at(p, site.entry).value_or(0), block_at(p, site.exit).value_or(0),
                                 std::move(range), vcc});
    spare = static_cast<u16>(spare + kSpares);
  }
  // Two sites must not share blocks.
  for (usize a = 0; a < walks.size(); ++a) {
    for (usize b = a + 1; b < walks.size(); ++b) {
      for (usize i = 0; i < walks[a].size(); ++i)
        if (walks[a][i] && walks[b][i])
          return err("sites " + std::to_string(a) + " and " + std::to_string(b) + ": the walks overlap");
    }
  }
  std::vector<End> ends;
  for (usize k = 0; k < sites.size(); ++k)
    ends.push_back(End{block_at(p, sites[k].entry).value_or(0), block_at(p, sites[k].exit).value_or(0), &sites[k],
                       ranges[k], plan.sites[k].vcc.has_value()});
  // EXEC at X as the query leaves it.
  for (usize k = 0; k < ends.size(); ++k) {
    if (!exec_kept(p, walks[k], ends[k].e, ends[k].x))
      return err("site " + std::to_string(k) + " (E " + hx(ends[k].site->entry) +
                 "): EXEC at X: X does not set it and the walk may leave it other than at E");
  }
  if (impl::program_views(sites).size() > kRtasViews)
    return err("more structure views than the " + std::to_string(kRtasViews) + " structure slots");
  auto lanes = Lanes::make(p, *st, res ? &*res : nullptr);
  if (!lanes) return err(std::move(lanes.error()));
  lanes->set_walks(walks);
  const auto checked = lane_checks(sites, p, *lanes, walks, ends, ranges);
  // (a condition built after the table of nodes filled up is wrong, and may
  // have let a check pass or fail)
  if (lanes->b.overflowed()) return err(str(kTooLarge));
  if (!checked) return err(checked.error());
  return plan;
}

std::optional<std::expected<Plan, std::string>> plan(u64 hash, const NativeProgram& native, const Program& p) {
  for (const Entry& e : table()) {
    if (e.hash == hash) {
      trace::record_rule(trace::RuleId::P7_RayQuerySites);
      return plan_sites(hash, e.sites.span(), native, p);
    }
  }
  return std::nullopt;
}

std::expected<Program, ShaderError> apply(const Plan& plan, const Program& p) {
  return ir::rebuilt(p, [&](std::vector<Block>& blocks) { return edit(plan, blocks, p.wave64, p.vgprs); });
}

std::optional<Program> substituted(const Container& c, const NativeProgram& native, const Program& p) {
  const u64 hash = by_hash::hash(c);
  const auto planned = plan(hash, native, p);
  if (!planned) return std::nullopt;
  if (!*planned) {
    note(hash, "translated with its walks: " + planned->error());
    return std::nullopt;
  }
  const Plan& sites = **planned;
  auto q = apply(sites, p);
  if (!q) {
    note(hash, "translated with its walks: the substitution: " + q.error().message());
    return std::nullopt;
  }
  if (!loops_kept(native, p, *q)) {
    note(hash,
         "translated with its walks: a per-lane resource loop proven on the program is not proven with the queries");
    return std::nullopt;
  }
  note(hash, std::to_string(sites.len()) + " sites as host ray queries, " + str(sites.mode()));
  return std::move(*q);
}

}  // namespace larp::shader::emit::sites

namespace larp::shader::emit::sites::detail {

std::vector<ir::Reg> old_reads(const ir::Inst& inst) { return sites::old_reads(inst); }
std::vector<ir::Reg> reads_of(const ir::Program& p, const ir::Inst& inst) { return sites::reads_of(p, inst); }
bool other_lanes(const ir::Inst& inst) { return sites::other_lanes(inst, {}); }
bool across_lanes(const ir::Inst& inst) { return sites::across_lanes(inst); }
std::optional<std::vector<ir::Reg>> data_sources(const ir::Inst& inst) { return sites::data_sources(inst); }
bool loops_kept(const NativeProgram& native, const ir::Program& p, const ir::Program& q) {
  return sites::loops_kept(native, p, q);
}

}  // namespace larp::shader::emit::sites::detail
