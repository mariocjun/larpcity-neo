// `impl Lower` of emit/lower.rs, lines 7332 to 8185: one instruction (`inst`), values made of
// scalars (`make`), and the scalar instructions (`sop`).
#include <algorithm>
#include <initializer_list>

#include "lower_impl.h"

namespace larp::shader::emit::lower {

namespace {

// `matches!(name, "a" | "b" | ..)`
[[nodiscard]] bool one_of(std::string_view name, std::initializer_list<std::string_view> names) {
  for (const std::string_view n : names) {
    if (name == n) return true;
  }
  return false;
}

}  // namespace

void Lower::inst(usize b, usize i) {
  const ir::Inst& inst = x_.p.blocks[b].insts[i];
  const usize offset = inst.machine.offset;
  cur_inst_ = i;
  const std::string_view name = inst.name();
  cur_site_ = {b, i};
  local_ok_ = name.starts_with("s_bcnt1_i32_") || name.starts_with("s_ff1_i32_") || name.starts_with("v_mbcnt_");
  switch (mask_data_) {
    case MaskData::Console:
      mask_ok_ = true;
      break;
    case MaskData::Host:
      mask_ok_ = name.starts_with("s_bcnt1_i32_") || name.starts_with("s_ff1_i32_") ||
                 name.starts_with("v_mbcnt_") ||
                 one_of(name, {"s_cmp_eq_u32", "s_cmp_lg_u32", "s_cmp_eq_u64", "s_cmp_lg_u64"});
      break;
    // Mesh: only "do all lanes hold the first lane's value?" (`uniform_test`), which
    // each host wave answers for itself.
    case MaskData::None:
      mask_ok_ = uniform_test(inst);
      break;
  }
  const bool is_exp = std::holds_alternative<gfx10::fields::Exp>(inst.fields);
  const bool is_flat = std::holds_alternative<gfx10::fields::Flat>(inst.fields);
  const bool is_ds = std::holds_alternative<gfx10::fields::Ds>(inst.fields);
  const bool is_smem = std::holds_alternative<gfx10::fields::Smem>(inst.fields);
  const bool is_buffer = std::holds_alternative<gfx10::fields::Buffer>(inst.fields);
  const bool is_image = std::holds_alternative<gfx10::fields::Image>(inst.fields);
  const bool is_sop = std::holds_alternative<gfx10::fields::Sop>(inst.fields);
  const bool is_sopp = std::holds_alternative<gfx10::fields::Sopp>(inst.fields);
  const bool is_valu = std::holds_alternative<gfx10::Valu>(inst.fields);
  const bool is_vintrp = std::holds_alternative<gfx10::fields::Vintrp>(inst.fields);
  const bool effect = is_exp || (is_flat && !name.starts_with("global_load_")) || name.contains("store") ||
                      name.contains("atomic") || name == "s_barrier" ||
                      (is_ds && !(name.starts_with("ds_read") || name.starts_with("ds_swizzle") ||
                                  name.contains("permute")));
  // Memory loads behind a branch a stripped form left out: skipped by a wave with no
  // lane left (`gone`), runs of them together. Stores and atomics are held off by
  // their guard; lane shuffles through the LDS instructions touch no memory.
  const bool load = !left_.empty() && !effect &&
                    (is_smem || is_buffer || is_image
                         ? true
                         : is_flat ? name.starts_with("global_load_") : is_ds ? name.starts_with("ds_read") : false);
  std::optional<V> live;
  if (load) {
    const std::optional<Gone> g = or_unsupported(offset, [&] { return gone(b); });
    if (g && !g->ended) live = g->live;
  }
  bool lds_barrier = split_lds_ && is_ds && !(name.starts_with("ds_swizzle") || name.contains("permute")) &&
                     (!lds_meet_ || lds_meet_->first[b]);
  if (lds_barrier) {
    // (not before a read where no write lies since they met, `lds_left_out`)
    const bool left = lds_left_.reads.contains({b, i});
    lds_counts_[left ? 1 : 0] += 1;
    lds_barrier = !left;
  }
  if (!live || lds_barrier) {
    close_span();
  }
  if (lds_barrier) {
    // the two host waves of a console wave meet before each LDS access: what the other
    // half wrote is visible, and what it still reads is not overwritten
    meets_.push_back(b);
    const V mode = s_.m.i32_const(kMeetingMode);
    const bitcode::Ty void_ = s_.t.void_;
    s_.op(cur_, "barrier", Attr::NoDuplicate, void_, 80, {mode});
  }
  if (live) {
    if (is_image && name.starts_with("image_bvh")) {
      or_unsupported(offset, [&] { spanned(inst, *live, [&] { bvh(inst, b, i); }); });
      return;
    }
    const std::expected<void, Why> r = attempt([&] {
      if (is_smem) {
        spanned(inst, *live, [&] { smem(inst, {b, i}); });
      } else if (is_image) {
        spanned(inst, *live, [&] { image(inst, b, i); });
      } else if (is_buffer) {
        spanned(inst, *live, [&] { buffer(inst, b, i); });
      } else if (is_ds) {
        spanned(inst, *live, [&] { ds(inst, b, i); });
      } else {
        spanned(inst, *live, [&] { flat(inst, b, i); });
      }
    });
    if (!r) {
      const Why why = r.error();
      for (const auto& [_, v] : inst.writes) {
        vals_[v] = Val::missing(why);
        floats_.erase(v);
      }
    }
    return;
  }
  if (const std::optional<sites::Synthetic> s = sites::Synthetic::of(inst.machine)) {
    or_unsupported(offset, [&] { synthetic(inst, b, i, *s); });
    return;
  }
  const bool evals = made_of_.evals.contains({b, i});
  // The ray and node test. A failure is a refusal at once: an
  // instruction without a side effect otherwise only stops the
  // program where its results are needed, and two trace programs
  // came out without their test that way.
  if (!evals && is_image && name.starts_with("image_bvh")) {
    or_unsupported(offset, [&] { bvh(inst, b, i); });
    return;
  }
  const std::expected<void, Why> r = attempt([&] {
    if (evals) {
      make(inst, b, i);
    } else if (is_sop) {
      sop(inst);
    } else if (is_sopp && name == "s_barrier" && no_barrier_.contains(b)) {
    } else if (is_sopp && name == "s_barrier") {
      trace::record_rule(trace::RuleId::LowerSalu);
      // Thread-group sync with a shared-memory fence, and a UAV
      // fence when the program writes UAVs (the waits before an
      // s_barrier make those writes visible on the console).
      // Every one waits for the group (bit 0). A wait that some
      // thread of the group never reaches is undefined on the
      // host, and NVIDIA's waits for every thread; the console's
      // barrier is the wave's, and a wave that ended is not
      // waited for.
      const u32 bits = writes_uavs_ ? (1 | 2 | 8) : (1 | 8);
      meets_.push_back(b);
      const V mode = s_.m.i32_const(bits);
      const bitcode::Ty void_ = s_.t.void_;
      s_.op(cur_, "barrier", Attr::NoDuplicate, void_, 80, {mode});
    } else if (is_sopp) {
    } else if (is_smem) {
      smem(inst, {b, i});
    } else if (is_valu && name.starts_with("v_interp_")) {
      interp(inst, {b, i});
    } else if (is_valu) {
      valu(inst, b, i);
    } else if (is_vintrp) {
      interp(inst, {b, i});
    } else if (is_image) {
      image(inst, b, i);
    } else if (is_buffer) {
      buffer(inst, b, i);
    } else if (is_exp) {
      export_(b, i);
    } else if (is_ds) {
      ds(inst, b, i);
    } else if (is_flat && name.starts_with("global_")) {
      flat(inst, b, i);
    } else {
      fail("flat memory");
    }
  });
  if (r) return;
  const Why why = r.error();
  if (effect) throw unsupported(offset, why);
  for (const auto& [_, v] : inst.writes) {
    vals_[v] = Val::missing(why);
    floats_.erase(v);
  }
}

// An instruction that makes a value of scalars (`scalar_made`): evaluated in every
// lane, whatever EXEC, on the numbers its VGPR operands were made as. The result is the
// same in every lane of the console wave (`made`); the register takes it in the lanes in
// EXEC, which hold exactly those operands, and keeps its value in the others.
void Lower::make(const ir::Inst& inst, usize b, usize i) {
  const std::optional<V> guard = this->guard(b, i);
  std::vector<u8> operands;
  if (const auto* v = std::get_if<gfx10::Valu>(&inst.fields)) {
    for (const gfx10::Operand& op : v->src) {
      if (op.kind == gfx10::Operand::Vector) operands.push_back(op.code);
    }
  } else if (const auto* f = std::get_if<gfx10::fields::Buffer>(&inst.fields);
             f != nullptr && f->addr.kind == gfx10::Operand::Vector && (f->offen || f->idxen)) {
    const u8 end = static_cast<u8>(f->addr.code + f->addr.dwords);
    for (u8 reg = f->addr.code; reg < end; ++reg) operands.push_back(reg);
  } else if (const auto* f = std::get_if<gfx10::fields::Image>(&inst.fields)) {
    for (const gfx10::Operand& op : f->addr) {
      if (op.kind != gfx10::Operand::Vector) continue;
      const u8 end = static_cast<u8>(op.code + op.dwords);
      for (u8 reg = op.code; reg < end; ++reg) operands.push_back(reg);
    }
  }
  std::vector<std::tuple<ir::Value, std::optional<Val>, std::optional<V>>> own;
  for (const u8 reg : operands) {
    const std::optional<ir::Value> y = inst.read(ir::Reg::v(reg));
    if (!y) continue;
    const auto m = made_.find(*y);
    if (m == made_.end()) continue;
    bool has = false;
    for (const auto& o : own) has = has || std::get<0>(o) == *y;
    if (has) continue;
    std::optional<Val> val;
    if (const auto it = vals_.find(*y); it != vals_.end()) val = it->second;
    vals_[*y] = Val::i32(m->second);
    std::optional<V> float_;
    if (const auto it = floats_.find(*y); it != floats_.end()) {
      float_ = it->second;
      floats_.erase(it);
    }
    own.emplace_back(*y, val, float_);
  }
  unguarded_ = true;
  const std::expected<void, Why> r = attempt([&] {
    if (std::holds_alternative<gfx10::Valu>(inst.fields)) {
      valu(inst, b, i);
    } else if (std::holds_alternative<gfx10::fields::Image>(inst.fields)) {
      image(inst, b, i);
    } else {
      buffer(inst, b, i);
    }
  });
  unguarded_ = false;
  for (const auto& [y, val, float_] : own) {
    if (val) {
      vals_[y] = *val;
    } else {
      vals_.erase(y);
    }
    if (float_) {
      floats_[y] = *float_;
    } else {
      floats_.erase(y);
    }
  }
  if (!r) fail(r.error());
  for (const auto& [reg, w] : inst.writes) {
    const auto it = vals_.find(w);
    if (it == vals_.end() || it->second.kind != Val::I32) {
      fail("a value made of scalars without a number");
    }
    const V x = it->second.v;
    made_[w] = x;
    if (guard) {
      const V g = *guard;
      const std::optional<ir::Value> o = inst.read(reg);
      const bool read = o && read_phis_.contains(*o);
      V old{};
      bool have = false;
      if (o) {
        const std::expected<V, Why> got = attempt([&] { return i32_of(*o); });
        if (got) {
          old = *got;
          have = true;
        }
      }
      if (!have) old = s_.m.i32_const(0);
      // (keeping a join does not make it read, as in `write_placed`)
      if (o && !read) {
        read_phis_.erase(*o);
      }
      const V v = s_.m.select(cur_, g, x, old);
      vals_[w] = Val::i32(v);
      floats_.erase(w);
    }
  }
}

// The two host waves of a console wave meet (a group barrier with a shared-memory
// fence): LDS writes before are seen by reads after.
void Lower::lds_meeting() {
  meets_.push_back(cur_ir_);
  const V mode = s_.m.i32_const(kMeetingMode);
  const bitcode::Ty void_ = s_.t.void_;
  s_.op(cur_, "barrier", Attr::NoDuplicate, void_, 80, {mode});
}

// Whether `v` is a register no program reads as a number: a descriptor dword without
// a host value (`stale_`), a lane mask's dword (outside compute, where a ballot
// gives the mask as data), or a join of only such values. Compiled code joins numbers
// with numbers: where one of these meets numbers at a join, the register is dead on
// that path (a variable set in one arm of a branch, its use behind a flag kept in a
// VGPR).
bool Lower::dead(ir::Value v, std::vector<ir::Value>& seen) {
  if (stale_.contains(v)) {
    return true;
  }
  const structure::Structured& st = x_.st;
  if (mask_data_ != MaskData::Console && (st.masks.contains(v) || st.highs.contains(v))) {
    return true;
  }
  const auto at = phi_at_.find(v);
  if (at == phi_at_.end()) {
    return false;
  }
  const auto [b, i] = at->second;
  if (std::find(seen.begin(), seen.end(), v) != seen.end()) {
    return true;
  }
  seen.push_back(v);
  for (const ir::Value a : x_.p.blocks[b].phis[i].args) {
    if (!dead(a, seen)) return false;
  }
  return true;
}

// `s_bcnt1_i32_b*` of the lanes that differ from the first lane's value:
// `v_readfirstlane_b32 s, v`, `v_cmp_eq_u32 m, s, v`, `s_xor_b* d, m, exec`. The
// compiler tests a value for being the same in the whole wave this way, to take a
// scalar path; both paths give each lane the same result, so the lanes of a host
// wave may ask it of their own first lane, whatever the wave's size.
bool Lower::uniform_test(const ir::Inst& inst) {
  const ir::Program& p = x_.p;
  const auto writer = [&](ir::Value v) -> const ir::Inst* {
    const auto b = def_block_.find(v);
    if (b == def_block_.end()) return nullptr;
    for (const ir::Inst& i : p.blocks[b->second].insts) {
      for (const auto& w : i.writes) {
        if (w.second == v) return &i;
      }
    }
    return nullptr;
  };
  const auto scalar = [](const ir::Inst& i, const gfx10::Operand& op) -> std::optional<ir::Value> {
    if (op.kind == gfx10::Operand::Scalar && op.code != gfx10::kNull && op.code != ir::kExec) {
      return i.read(ir::Reg::s(op.code));
    }
    return std::nullopt;
  };
  if (!inst.name().starts_with("s_bcnt1_i32_")) {
    return false;
  }
  const auto* f0 = std::get_if<gfx10::fields::Sop>(&inst.fields);
  if (f0 == nullptr) {
    return false;
  }
  const ir::Inst* xor_ = nullptr;
  if (!f0->src.empty()) {
    if (const std::optional<ir::Value> v = scalar(inst, f0->src.front())) xor_ = writer(*v);
  }
  if (xor_ == nullptr) {
    return false;
  }
  const auto* f1 = std::get_if<gfx10::fields::Sop>(&xor_->fields);
  if (f1 == nullptr) {
    return false;
  }
  bool reads_exec = false;
  for (const gfx10::Operand& o : f1->src) {
    reads_exec = reads_exec || (o.kind == gfx10::Operand::Scalar && o.code == ir::kExec);
  }
  if (!(xor_->name() == "s_xor_b64" || xor_->name() == "s_xor_b32") || !reads_exec) {
    return false;
  }
  const ir::Inst* cmp = nullptr;
  for (const gfx10::Operand& o : f1->src) {
    if (const std::optional<ir::Value> v = scalar(*xor_, o)) {
      cmp = writer(*v);
      break;
    }
  }
  if (cmp == nullptr) {
    return false;
  }
  const auto* f = std::get_if<gfx10::Valu>(&cmp->fields);
  if (f == nullptr) {
    return false;
  }
  if (!(cmp->name() == "v_cmp_eq_u32" || cmp->name() == "v_cmp_eq_i32") || f->sdwa || f->dpp) {
    return false;
  }
  std::optional<ir::Value> lanes;
  for (const gfx10::Operand& o : f->src) {
    if (o.kind == gfx10::Operand::Vector) {
      if (const std::optional<ir::Value> v = cmp->read(ir::Reg::v(o.code))) {
        lanes = v;
        break;
      }
    }
  }
  const ir::Inst* first = nullptr;
  for (const gfx10::Operand& o : f->src) {
    if (const std::optional<ir::Value> v = scalar(*cmp, o)) {
      first = writer(*v);
      break;
    }
  }
  if (!lanes || first == nullptr) return false;
  if (first->name() != "v_readfirstlane_b32") return false;
  const auto* g = std::get_if<gfx10::Valu>(&first->fields);
  if (g == nullptr || g->src.empty() || g->src.front().kind != gfx10::Operand::Vector) return false;
  return first->read(ir::Reg::v(g->src.front().code)) == lanes;
}

bool Lower::is_mask(std::optional<ir::Value> v) { return v && x_.st.masks.contains(*v); }

void Lower::sop(const ir::Inst& inst) {
  trace::record_rule(trace::RuleId::LowerSalu);
  const auto* fields = std::get_if<gfx10::fields::Sop>(&inst.fields);
  if (fields == nullptr) panic("unreachable");
  const std::optional<gfx10::Operand>& dst = fields->dst;
  const std::vector<gfx10::Operand>& src = fields->src;
  const std::optional<u16> imm = fields->imm;
  const std::string_view name = inst.name();
  const std::optional<ir::Value> scc = inst.write(ir::Reg::scc());
  std::optional<u8> dst_code;
  if (dst && dst->kind == gfx10::Operand::Scalar) dst_code = dst->code;
  const std::optional<ir::Value> lo = dst_code ? inst.write(ir::Reg::s(*dst_code)) : std::nullopt;
  if (inst.write(ir::Reg::s(ir::kExec)) || is_mask(lo)) {
    fail(kLaneMask);
  }
  if (one_of(name, {"s_setreg_imm32_b32", "s_setreg_b32", "s_swappc_b64", "s_version"}) ||
      name.starts_with("s_waitcnt")) {
    // shortcut: of the float MODE register only the round mode of 16-bit results
    // is followed (`round16`); s_swappc_b64 is the vertex fetch call, whose
    // results arrive as inputs.
    fail("a register the emitter does not model");
  }
  if (name == "s_getpc_b64") {
    // The address of the next instruction is no number the host has: tables in
    // the code are read by their tracked address. As a number the counter is
    // that instruction's offset in the code, so an address paths join before
    // one load is the byte in the code, whichever table each path took
    // (resource tracking gives such a join as the computed term, with no base).
    const V z = s_.m.i32_const(0);
    const V at = s_.m.i32_const(static_cast<u32>(inst.machine.offset) + 4);
    const std::optional<ir::Value> hi =
        dst_code ? inst.write(ir::Reg::s(static_cast<u8>(*dst_code + 1))) : std::nullopt;
    set(lo, Val::i32(at));
    set(hi, Val::i32(z));
    return;
  }
  const usize c = cur_;
  const auto src32 = [&](usize k) -> V {
    // SOPK arithmetic reads its destination as the first source.
    if (k == 0 && (name == "s_addk_i32" || name == "s_mulk_i32")) {
      if (!dst) fail("a missing operand");
      return operand(inst, *dst);
    }
    if (k >= src.size()) fail("a missing operand");
    return operand(inst, src[k]);
  };
  const auto sext16 = [&]() -> V {
    return s_.m.i32_const(static_cast<u32>(static_cast<i32>(static_cast<i16>(imm.value_or(0)))));
  };
  // Dword `h` of 64-bit source `k` (inline constants sign-extend).
  const auto half = [&](usize k, u8 h) -> V {
    if (k < src.size()) {
      const gfx10::Operand& op = src[k];
      if (op.kind == gfx10::Operand::Scalar && op.code != gfx10::kNull) {
        const ir::Value v = some_or(inst.read(ir::Reg::s(static_cast<u8>(op.code + h))), "an unread operand");
        return i32_of(v);
      }
      if (h == 0) return operand(inst, op);
      if (op.kind == gfx10::Operand::Const) {
        const u32 x = some_or(resource::inline_constant(op.code), "a special operand");
        return s_.m.i32_const(static_cast<i32>(x) < 0 ? 0xFFFF'FFFFu : 0u);
      }
    }
    return s_.m.i32_const(0);
  };
  if (name.starts_with("s_bitcmp")) {
    const std::string_view op = name.substr(8);
    // SCC is whether bit src1 (mod 32, or mod 64 for the 64-bit form)
    // of src0 is clear (bitcmp0) or set (bitcmp1).
    const V bit = src32(1);
    const V k31 = s_.m.i32_const(31);
    const V idx = s_.m.bin(c, Bin::And, bit, k31);
    V word{};
    if (op.ends_with("_b64")) {
      const V a = half(0, 0);
      const V b = half(0, 1);
      const V k32 = s_.m.i32_const(32);
      V upper = s_.m.bin(c, Bin::And, bit, k32);
      const V z = s_.m.i32_const(0);
      upper = s_.m.cmp(c, pred::kNe, upper, z);
      word = s_.m.select(c, upper, b, a);
    } else {
      word = src32(0);
    }
    const V shifted = s_.m.bin(c, Bin::LShr, word, idx);
    const V one = s_.m.i32_const(1);
    const V tested = s_.m.bin(c, Bin::And, shifted, one);
    const V want = s_.m.i32_const(op.starts_with('1') ? 1u : 0u);
    const V r = s_.m.cmp(c, pred::kEq, tested, want);
    set(scc, Val::bit(r));
    return;
  }
  if (name.starts_with("s_cmp_") && name.ends_with("_u64")) {
    const std::string_view op = name.substr(6);
    // eq and lg only: both dwords.
    std::optional<V> acc;
    for (u8 h = 0; h < 2; ++h) {
      const V a = half(0, h);
      const V b = half(1, h);
      const V e = s_.m.cmp(c, pred::kEq, a, b);
      acc = acc ? s_.m.bin(c, Bin::And, *acc, e) : e;
    }
    V r = must(acc, "two dwords");
    if (op.starts_with("lg")) {
      const V t = s_.m.bool_const(true);
      r = s_.m.bin(c, Bin::Xor, r, t);
    }
    set(scc, Val::bit(r));
    return;
  }
  if (name.starts_with("s_cmp_") || name.starts_with("s_cmpk_")) {
    const std::string_view op = name.starts_with("s_cmp_") ? name.substr(6) : name.substr(7);
    V a{}, b{};
    if (name.starts_with("s_cmpk_")) {
      b = op.ends_with("_i32") ? sext16() : s_.m.i32_const(u32{imm.value_or(0)});
      a = src32(0);
    } else {
      if (op.ends_with("64")) {
        fail("a 64-bit scalar compare");
      }
      a = src32(0);
      b = src32(1);
    }
    const bool signed_ = op.ends_with("_i32");
    if (op.size() < 2) panic("a slice out of range");
    const std::string_view rel = op.substr(0, 2);
    u8 p = 0;
    if (rel == "eq") {
      p = pred::kEq;
    } else if (rel == "lg") {
      p = pred::kNe;
    } else if (rel == "gt" && signed_) {
      p = pred::kSgt;
    } else if (rel == "ge" && signed_) {
      p = pred::kSge;
    } else if (rel == "lt" && signed_) {
      p = pred::kSlt;
    } else if (rel == "le" && signed_) {
      p = pred::kSle;
    } else if (rel == "gt") {
      p = pred::kIugt;
    } else if (rel == "ge") {
      p = pred::kIuge;
    } else if (rel == "lt") {
      p = pred::kIult;
    } else if (rel == "le") {
      p = pred::kIule;
    } else {
      fail("a scalar compare");
    }
    const V r = s_.m.cmp(c, p, a, b);
    set(scc, Val::bit(r));
    return;
  }
  const bool wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
  if (wide) {
    const std::optional<ir::Value> hi =
        dst_code ? inst.write(ir::Reg::s(static_cast<u8>(*dst_code + 1))) : std::nullopt;
    const auto nonzero = [&](V a, V b) -> V {
      const V o = s_.m.bin(c, Bin::Or, a, b);
      const V z = s_.m.i32_const(0);
      return s_.m.cmp(c, pred::kNe, o, z);
    };
    if (name == "s_bcnt0_i32_b64" || name == "s_bcnt1_i32_b64") {
      const V a = half(0, 0);
      const V b = half(0, 1);
      const bitcode::Ty i32t = s_.t.i32;
      const V na = s_.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, {a});
      const V nb = s_.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, {b});
      const V ones = s_.m.bin(c, Bin::Add, na, nb);
      V r = ones;
      if (name == "s_bcnt0_i32_b64") {
        const V width = s_.m.i32_const(64);
        r = s_.m.bin(c, Bin::Sub, width, ones);
      }
      set(lo, Val::i32(r));
      const V z = s_.m.i32_const(0);
      const V s = s_.m.cmp(c, pred::kNe, r, z);
      set(scc, Val::bit(s));
      return;
    }
    if (name == "s_ff1_i32_b64") {
      // The lowest set bit; -1 for none (as DXIL's first bit low).
      const V a = half(0, 0);
      const V b = half(0, 1);
      const bitcode::Ty i32t = s_.t.i32;
      const V fa = s_.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, {a});
      V fb = s_.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, {b});
      const V z = s_.m.i32_const(0);
      const V k32 = s_.m.i32_const(32);
      const V fb32 = s_.m.bin(c, Bin::Add, fb, k32);
      const V none = s_.m.cmp(c, pred::kEq, b, z);
      fb = s_.m.select(c, none, fb, fb32);
      const V low = s_.m.cmp(c, pred::kNe, a, z);
      const V r = s_.m.select(c, low, fa, fb);
      set(lo, Val::i32(r));
      return;
    }
    if (one_of(name, {"s_and_b64", "s_or_b64", "s_xor_b64", "s_andn2_b64", "s_orn2_b64", "s_nand_b64", "s_nor_b64",
                      "s_xnor_b64", "s_not_b64"})) {
      const V ones = s_.m.i32_const(0xFFFF'FFFFu);
      std::vector<V> r;
      for (u8 h = 0; h < 2; ++h) {
        const V a = half(0, h);
        V x{};
        if (name == "s_not_b64") {
          x = s_.m.bin(c, Bin::Xor, a, ones);
        } else {
          V b = half(1, h);
          if (name.contains("n2")) {
            b = s_.m.bin(c, Bin::Xor, b, ones);
          }
          const std::string_view kind = name.substr(2, 3);
          const Bin op = kind == "and" || kind == "nan"   ? Bin::And
                         : kind == "or_" || kind == "orn" || kind == "nor" ? Bin::Or
                                                                           : Bin::Xor;
          x = s_.m.bin(c, op, a, b);
          if (one_of(name, {"s_nand_b64", "s_nor_b64", "s_xnor_b64"})) {
            x = s_.m.bin(c, Bin::Xor, x, ones);
          }
        }
        r.push_back(x);
      }
      set(lo, Val::i32(r[0]));
      set(hi, Val::i32(r[1]));
      const V s = nonzero(r[0], r[1]);
      set(scc, Val::bit(s));
      return;
    }
    if (name == "s_lshl_b64" || name == "s_lshr_b64" || name == "s_ashr_i64") {
      V a = half(0, 0);
      V b = half(0, 1);
      V n = src32(1);
      const bitcode::Ty i64t = s_.m.int_ty(64);
      s_.flags |= flags::kInt64;
      a = s_.m.cast(c, Cast::ZExt, a, i64t);
      b = s_.m.cast(c, Cast::ZExt, b, i64t);
      const V k32 = s_.m.int_const(i64t, 32);
      b = s_.m.bin(c, Bin::Shl, b, k32);
      const V x = s_.m.bin(c, Bin::Or, a, b);
      const V k63 = s_.m.i32_const(63);
      n = s_.m.bin(c, Bin::And, n, k63);
      n = s_.m.cast(c, Cast::ZExt, n, i64t);
      const Bin op = name == "s_lshl_b64" ? Bin::Shl : name == "s_lshr_b64" ? Bin::LShr : Bin::AShr;
      const V r = s_.m.bin(c, op, x, n);
      const V rl = s_.m.cast(c, Cast::Trunc, r, s_.t.i32);
      V rh = s_.m.bin(c, Bin::LShr, r, k32);
      rh = s_.m.cast(c, Cast::Trunc, rh, s_.t.i32);
      set(lo, Val::i32(rl));
      set(hi, Val::i32(rh));
      const V s = nonzero(rl, rh);
      set(scc, Val::bit(s));
      return;
    }
    if (name == "s_mov_b64") {
      // Each half by itself: two numbers that travel as a pair (two scalars
      // parked in neighbouring VGPR lanes, say) need not both have a value.
      const std::array<std::pair<u8, std::optional<ir::Value>>, 2> halves{{{u8{0}, lo}, {u8{1}, hi}}};
      for (const auto& [h, v] : halves) {
        const std::expected<V, Why> a = attempt([&] { return half(0, h); });
        const Val val = a ? Val::i32(*a) : Val::missing(a.error());
        set(v, val);
      }
      return;
    }
    if (name == "s_cselect_b64") {
      const V cond = scc_in(inst);
      const std::array<std::pair<u8, std::optional<ir::Value>>, 2> halves{{{u8{0}, lo}, {u8{1}, hi}}};
      for (const auto& [h, v] : halves) {
        const V a = half(0, h);
        const V b = half(1, h);
        const V r = s_.m.select(c, cond, a, b);
        set(v, Val::i32(r));
      }
      return;
    }
    fail(name);
  }
  V r{};
  std::optional<V> carry;
  if (name == "s_mov_b32") {
    r = src32(0);
  } else if (name == "s_movk_i32") {
    r = sext16();
  } else if (name == "s_cselect_b32") {
    const V cond = scc_in(inst);
    const V a = src32(0);
    const V b = src32(1);
    r = s_.m.select(c, cond, a, b);
  } else if (name == "s_sext_i32_i8" || name == "s_sext_i32_i16") {
    const V a = src32(0);
    const u8 sel = name == "s_sext_i32_i8" ? 0 : 4;
    r = select_bits(a, sel, true);
  } else if (name == "s_brev_b32") {
    const V a = src32(0);
    r = s_.op(c, "unary.i32", Attr::ReadNone, s_.t.i32, 30, {a});
  } else if (name == "s_not_b32") {
    const V a = src32(0);
    const V ones = s_.m.i32_const(0xFFFF'FFFFu);
    r = s_.m.bin(c, Bin::Xor, a, ones);
  } else if (name == "s_add_u32" || name == "s_add_i32" || name == "s_addk_i32") {
    const V a = src32(0);
    const V b = name == "s_addk_i32" ? sext16() : src32(1);
    r = s_.m.bin(c, Bin::Add, a, b);
    if (name == "s_add_u32") carry = s_.m.cmp(c, pred::kIult, r, a);
  } else if (name == "s_sub_u32" || name == "s_sub_i32") {
    const V a = src32(0);
    const V b = src32(1);
    r = s_.m.bin(c, Bin::Sub, a, b);
    if (name == "s_sub_u32") carry = s_.m.cmp(c, pred::kIult, a, b);
  } else if (name == "s_addc_u32" || name == "s_subb_u32") {
    const V a = src32(0);
    const V b = src32(1);
    const V cin = scc_in(inst);
    const auto [sum, out] = add_sub_carry(c, name == "s_addc_u32", a, b, cin);
    r = sum;
    carry = out;
  } else if (name == "s_mul_i32" || name == "s_mulk_i32") {
    const V a = src32(0);
    const V b = name == "s_mulk_i32" ? sext16() : src32(1);
    r = s_.m.bin(c, Bin::Mul, a, b);
  } else if (name == "s_mul_hi_u32" || name == "s_mul_hi_i32") {
    const V a = src32(0);
    const V b = src32(1);
    r = mul_hi(a, b, name.ends_with("i32"));
  } else if (name == "s_flbit_i32_b32" || name == "s_flbit_i32") {
    // The first bit from the top (differing from the sign for
    // the signed form), -1 for none: DXIL's first-bit-high.
    const V a = src32(0);
    const u32 op = name == "s_flbit_i32_b32" ? 33 : 34;
    r = s_.op(c, "unaryBits.i32", Attr::ReadNone, s_.t.i32, op, {a});
  } else if (name == "s_bcnt0_i32_b32") {
    const V a = src32(0);
    const V ones = s_.op(c, "unaryBits.i32", Attr::ReadNone, s_.t.i32, 31, {a});
    const V width = s_.m.i32_const(32);
    r = s_.m.bin(c, Bin::Sub, width, ones);
  } else if (name == "s_ff1_i32_b32" || name == "s_bcnt1_i32_b32") {
    // First set bit (-1 for zero, as DXIL's), or the bit count.
    const V a = src32(0);
    const u32 op = name == "s_ff1_i32_b32" ? 32 : 31;
    r = s_.op(c, "unaryBits.i32", Attr::ReadNone, s_.t.i32, op, {a});
  } else if (name == "s_bfe_u32" || name == "s_bfe_i32") {
    // src1: offset in bits 0-4, width in bits 16-22.
    const V a = src32(0);
    const V b = src32(1);
    const V k16 = s_.m.i32_const(16);
    const V k127 = s_.m.i32_const(0x7F);
    V w = s_.m.bin(c, Bin::LShr, b, k16);
    w = s_.m.bin(c, Bin::And, w, k127);
    r = bfe(a, b, w, name == "s_bfe_i32");
  } else if (one_of(name, {"s_and_b32", "s_or_b32", "s_xor_b32", "s_andn2_b32", "s_orn2_b32", "s_nand_b32",
                           "s_nor_b32", "s_xnor_b32"})) {
    const V a = src32(0);
    V b = src32(1);
    const V ones = s_.m.i32_const(0xFFFF'FFFFu);
    if (name.contains("n2")) {
      b = s_.m.bin(c, Bin::Xor, b, ones);
    }
    const std::string_view kind = name.substr(2, 3);
    const Bin op = kind == "and" || kind == "nan"   ? Bin::And
                   : kind == "or_" || kind == "orn" || kind == "nor" ? Bin::Or
                                                                     : Bin::Xor;
    r = s_.m.bin(c, op, a, b);
    if (one_of(name, {"s_nand_b32", "s_nor_b32", "s_xnor_b32"})) {
      r = s_.m.bin(c, Bin::Xor, r, ones);
    }
  } else if (name == "s_lshl_b32" || name == "s_lshr_b32" || name == "s_ashr_i32") {
    const V a = src32(0);
    V b = src32(1);
    const V k31 = s_.m.i32_const(31);
    b = s_.m.bin(c, Bin::And, b, k31);
    const Bin op = name == "s_lshl_b32" ? Bin::Shl : name == "s_lshr_b32" ? Bin::LShr : Bin::AShr;
    r = s_.m.bin(c, op, a, b);
  } else if (one_of(name, {"s_lshl1_add_u32", "s_lshl2_add_u32", "s_lshl3_add_u32", "s_lshl4_add_u32"})) {
    const V a = src32(0);
    const V b = src32(1);
    const u32 shift = u32{static_cast<u8>(static_cast<u8>(name[6]) - u8{'0'})};
    const V k = s_.m.i32_const(shift);
    const V t = s_.m.bin(c, Bin::Shl, a, k);
    r = s_.m.bin(c, Bin::Add, t, b);
    // SCC is the 32-bit unsigned carry-out of `(a << shift) + b`:
    // either non-zero bits were shifted out of `a`, or `t + b` wrapped.
    const V hi_shift = s_.m.i32_const(32 - shift);
    const V hi = s_.m.bin(c, Bin::LShr, a, hi_shift);
    const V z = s_.m.i32_const(0);
    const V shift_ov = s_.m.cmp(c, pred::kNe, hi, z);
    const V add_ov = s_.m.cmp(c, pred::kIult, r, t);
    carry = s_.m.bin(c, Bin::Or, shift_ov, add_ov);
  } else if (one_of(name, {"s_min_u32", "s_max_u32", "s_min_i32", "s_max_i32"})) {
    const V a = src32(0);
    const V b = src32(1);
    const u8 p = name == "s_min_u32"   ? pred::kIult
                 : name == "s_max_u32" ? pred::kIugt
                 : name == "s_min_i32" ? pred::kSlt
                                       : pred::kSgt;
    const V t = s_.m.cmp(c, p, a, b);
    // SCC is 1 iff src0 won the comparison (`src0 < src1` or `src0 > src1`).
    r = s_.m.select(c, t, a, b);
    carry = t;
  } else if (name == "s_abs_i32") {
    const V a = src32(0);
    const V z = s_.m.i32_const(0);
    const V neg = s_.m.cmp(c, pred::kSlt, a, z);
    const V n = s_.m.bin(c, Bin::Sub, z, a);
    r = s_.m.select(c, neg, n, a);
  } else if (name == "s_bitset0_b32" || name == "s_bitset1_b32") {
    // Sets (clears) bit src[4:0] of the destination it reads.
    if (!dst) fail("a missing operand");
    const V old = operand(inst, *dst);
    V a = src32(0);
    const V k31 = s_.m.i32_const(31);
    const V one = s_.m.i32_const(1);
    a = s_.m.bin(c, Bin::And, a, k31);
    const V bit = s_.m.bin(c, Bin::Shl, one, a);
    if (name == "s_bitset1_b32") {
      r = s_.m.bin(c, Bin::Or, old, bit);
    } else {
      const V ones = s_.m.i32_const(0xFFFF'FFFFu);
      const V nb = s_.m.bin(c, Bin::Xor, bit, ones);
      r = s_.m.bin(c, Bin::And, old, nb);
    }
  } else if (name == "s_bfm_b32") {
    V a = src32(0);
    V b = src32(1);
    const V k31 = s_.m.i32_const(31);
    const V one = s_.m.i32_const(1);
    a = s_.m.bin(c, Bin::And, a, k31);
    b = s_.m.bin(c, Bin::And, b, k31);
    V m = s_.m.bin(c, Bin::Shl, one, a);
    m = s_.m.bin(c, Bin::Sub, m, one);
    r = s_.m.bin(c, Bin::Shl, m, b);
  } else {
    fail(name);
  }
  set(lo, Val::i32(r));
  if (scc) {
    Val val{};
    if (carry) {
      val = Val::bit(*carry);
    } else if (one_of(name,
                      {"s_mov_b32", "s_movk_i32", "s_cselect_b32", "s_brev_b32", "s_mul_i32", "s_mulk_i32"})) {
      return;
    } else if (name.starts_with("s_add") || name.starts_with("s_sub")) {
      val = Val::missing("the carry of a scalar operation");
    } else {
      const V z = s_.m.i32_const(0);
      val = Val::bit(s_.m.cmp(c, pred::kNe, r, z));
    }
    vals_[*scc] = val;
  }
}

// `a + b (+ cin)` or `a - b (- cin)` with the carry (borrow) out, as the
// scalar and vector add-with-carry instructions set it.
std::pair<V, V> Lower::add_sub_carry(usize c, bool add, V a, V b, std::optional<V> cin) {
  const Bin op = add ? Bin::Add : Bin::Sub;
  V r = s_.m.bin(c, op, a, b);
  // Without a carry in: a + b wraps below a; a - b borrows when a < b.
  V carry = add ? s_.m.cmp(c, pred::kIult, r, a) : s_.m.cmp(c, pred::kIult, a, b);
  if (cin) {
    const V one = s_.m.cast(c, Cast::ZExt, *cin, s_.t.i32);
    const V t = r;
    r = s_.m.bin(c, op, t, one);
    // The carry in carries on when the partial result is all ones
    // (add) or zero (sub).
    const V edge = s_.m.i32_const(add ? 0xFFFF'FFFFu : 0u);
    const V at_edge = s_.m.cmp(c, pred::kEq, t, edge);
    const V more = s_.m.bin(c, Bin::And, *cin, at_edge);
    carry = s_.m.bin(c, Bin::Or, carry, more);
  }
  return {r, carry};
}

V Lower::scc_in(const ir::Inst& inst) {
  const ir::Value v = some_or(inst.read(ir::Reg::scc()), "an unread SCC");
  const Val got = get(v);
  if (got.kind == Val::Bit) return got.v;
  fail("SCC without a value");
}

}  // namespace larp::shader::emit::lower
