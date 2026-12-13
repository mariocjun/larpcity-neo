// lower.rs `impl Lower`, third part: title memory by address (the page directory, groups of dwords across a
// page end, `global_*` and `s_load_dword*` on it) and lane masks as numbers.
#include <algorithm>
#include <string>

#include "lower_impl.h"

namespace larp::shader::emit::lower {

namespace {

// lower.rs `Lower::MEMORY_PAGE_BYTES`.
constexpr u32 kMemoryPageBytes = u32{1} << 16;

}  // namespace

// `lo`, `hi` plus the instruction's byte offset `off`, with the carry.
std::pair<V, V> Lower::address_plus(V lo, V hi, i32 off) {
  if (off == 0) {
    return {lo, hi};
  }
  const usize c = cur_;
  const bitcode::Ty i32t = s_.t.i32;
  const V k = s_.m.i32_const(static_cast<u32>(off));
  const V sum = s_.m.bin(c, Bin::Add, lo, k);
  // Up: a carry when the sum wrapped below `lo`. Down: a borrow when
  // it wrapped above.
  const V wrapped = s_.m.cmp(c, off > 0 ? pred::kIult : pred::kIugt, sum, lo);
  const V one = s_.m.cast(c, Cast::ZExt, wrapped, i32t);
  const V high = s_.m.bin(c, off > 0 ? Bin::Add : Bin::Sub, hi, one);
  return {sum, high};
}

// Title memory at the 40-bit address `lo`, `hi` (shader.h
// `kSlotMemory`): the handle of the raw view of the host copy holding
// it and the byte in that view. A page without a copy reads zeros
// (and drops writes) through the null view at the first slot, and its
// number is left for the host, for lanes that run (`guard`). Ends in a
// block of its own (`cur_`), after the note.
std::pair<V, V> Lower::memory(V lo, V hi, std::optional<V> guard) {
  usize c = cur_;
  const bitcode::Ty i32t = s_.t.i32;
  const bitcode::Ty res = s_.t.res_ret;
  const auto k = [this](u32 v) { return s_.m.i32_const(v); };
  const V k16 = k(16);
  const V k8 = k(0xFF);
  const V low = s_.m.bin(c, Bin::LShr, lo, k16);
  V high = s_.m.bin(c, Bin::And, hi, k8);
  high = s_.m.bin(c, Bin::Shl, high, k16);
  V page = s_.m.bin(c, Bin::Or, low, high);
  // Inside the directory whatever the address (lanes that do not run
  // compute one too); its last entry is never filled.
  const V last = k(shader::kMemoryPages - 1);
  page = s_.op(c, "binary.i32", Attr::ReadNone, i32t, 40, {page, last});
  const V k3 = k(3);
  const V at = s_.m.bin(c, Bin::Shl, page, k3);
  const V directory = s_.root_srv_handle(shader::kSlotMemory);
  const V iu = s_.m.undef(i32t);
  const V both = s_.m.i8_const(3);
  const V align = k(4);
  const V entry = s_.op(c, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, {directory, at, iu, both, align});
  V copy = s_.m.extract(c, entry, 0);
  V start = s_.m.extract(c, entry, 1);
  copy = as_int(copy);
  start = as_int(start);
  // A page without a copy: its number, at a place by the number, for
  // lanes that run. Only those store: the faults are in the PC's
  // memory, and a store by every access (to the sink, dword 0, which
  // the host never reads) was a write over the bus for each node a
  // walk read. What the host reads (dwords 1 on) is the same.
  const V zero = k(0);
  V missing = s_.m.cmp(c, pred::kEq, copy, zero);
  if (guard) {
    missing = s_.m.bin(c, Bin::And, missing, *guard);
  }
  const V places = k(shader::kMemoryFaults - 1);
  V place = s_.m.bin(c, Bin::URem, page, places);
  const V one = k(1);
  place = s_.m.bin(c, Bin::Add, place, one);
  const V k2 = k(2);
  place = s_.m.bin(c, Bin::Shl, place, k2);
  const V faults = s_.root_uav_handle(shader::kSlotFaults);
  const bitcode::Ty void_ = s_.t.void_;
  const V mask = s_.m.i8_const(1);
  const std::optional<std::pair<usize, usize>> guarded = begin_guarded(missing);
  s_.op(cur_, "rawBufferStore.i32", Attr::NoUnwind, void_, 140, {faults, place, iu, page, iu, iu, iu, mask, align});
  end_guarded(guarded, {});
  // Callers go on in the block after the store (`cur_`).
  c = cur_;
  const V base = host_word(static_cast<RootType>(shader::kUserMemoryBase), 0, 0);
  const V slot = s_.m.bin(c, Bin::Add, base, copy);
  const V h = s_.heap_handle(c, slot, false, true, {11 | 0x1000, 0});
  const V k64k = k(kMemoryPageBytes - 1);
  const V within = s_.m.bin(c, Bin::And, lo, k64k);
  const V byte = s_.m.bin(c, Bin::Add, start, within);
  return {h, byte};
}

// Accesses a group of one to four aligned dwords. DXIL needs a
// constant component mask, so give each possible split its own pair
// of RAW operations. Only the crossing path looks up a second page.
// `access`: the handle, the byte, and the dwords of the group it takes (first, end).
std::vector<V> Lower::memory_group(V lo, V hi, std::optional<V> guard, u8 count,
                                   const std::function<std::vector<V>(V, V, std::pair<u8, u8>)>& access) {
  const auto [handle, byte] = memory(lo, hi, guard);
  if (count == 1) {
    return access(handle, byte, {u8{0}, count});
  }

  const usize c = cur_;
  const V page_mask = s_.m.i32_const(kMemoryPageBytes - 1);
  const V within = s_.m.bin(c, Bin::And, lo, page_mask);
  const usize fast = s_.m.new_block();
  const usize split = s_.m.new_block();
  const usize join = s_.m.new_block();
  const V last_start = s_.m.i32_const(kMemoryPageBytes - 4 * static_cast<u32>(count));
  const V fits = s_.m.cmp(c, pred::kIule, within, last_start);
  s_.m.terminate(c, Term::cond_br(fits, fast, split));

  cur_ = fast;
  std::vector<V> words = access(handle, byte, {u8{0}, count});
  std::vector<std::pair<usize, std::vector<V>>> paths;
  paths.emplace_back(cur_, std::move(words));
  s_.m.terminate(cur_, Term::br(join));

  cur_ = split;
  // The last dword is on the second page. Keep the high word from
  // the full addition and clear the offset to address its start.
  const auto [last_lo, next_hi] = address_plus(lo, hi, 4 * static_cast<i32>(static_cast<u8>(count - 1)));
  const V page_start = s_.m.i32_const(~(kMemoryPageBytes - 1));
  const V next_lo = s_.m.bin(cur_, Bin::And, last_lo, page_start);
  const auto [next_handle, next_byte] = memory(next_lo, next_hi, guard);

  for (u8 first = static_cast<u8>(count - 1); first >= 1; --first) {
    std::optional<usize> next_case;
    if (first > 1) {
      const usize c = cur_;
      const V last_start = s_.m.i32_const(kMemoryPageBytes - 4 * static_cast<u32>(first));
      const V fits = s_.m.cmp(c, pred::kIule, within, last_start);
      const usize here = s_.m.new_block();
      const usize next = s_.m.new_block();
      s_.m.terminate(c, Term::cond_br(fits, here, next));
      cur_ = here;
      next_case = next;
    }
    std::vector<V> words = access(handle, byte, {u8{0}, first});
    const std::vector<V> more = access(next_handle, next_byte, {first, count});
    words.insert(words.end(), more.begin(), more.end());
    paths.emplace_back(cur_, std::move(words));
    s_.m.terminate(cur_, Term::br(join));
    if (next_case) {
      cur_ = *next_case;
    }
  }

  cur_ = join;
  std::vector<V> results;
  const usize n = paths[0].second.size();
  results.reserve(n);
  for (usize k = 0; k < n; ++k) {
    const V result = s_.m.phi(join, s_.t.i32);
    std::vector<std::pair<V, usize>> incoming;
    incoming.reserve(paths.size());
    for (const auto& [block, words] : paths) {
      incoming.emplace_back(words[k], block);
    }
    s_.m.set_phi(result, std::move(incoming));
    results.push_back(result);
  }
  return results;
}

std::vector<V> Lower::memory_load(V lo, V hi, std::optional<V> guard, u8 count) {
  const V iu = s_.m.undef(s_.t.i32);
  const V align = s_.m.i32_const(4);
  return memory_group(lo, hi, guard, count, [&](V handle, V byte, std::pair<u8, u8> words) {
    const u8 count = static_cast<u8>(words.second - words.first);
    const V mask = s_.m.i8_const(static_cast<u8>((1u << (count & 7)) - 1));
    const usize c = cur_;
    const V r = s_.op(c, "rawBufferLoad.f32", Attr::ReadOnly, s_.t.res_ret, 139, {handle, byte, iu, mask, align});
    std::vector<V> out;
    out.reserve(count);
    for (u8 k = 0; k < count; ++k) {
      const V x = s_.m.extract(c, r, static_cast<u32>(k));
      out.push_back(as_int(x));
    }
    return out;
  });
}

// `global_load_*`, `global_store_*` and `global_atomic_*` on title
// memory by address (`resource::kMemory`): the address is the VGPR
// pair, each lane its own.
void Lower::memory_flat(const ir::Inst& inst, usize b, usize i) {
  const gfx10::fields::Flat* f = std::get_if<gfx10::fields::Flat>(&inst.fields);
  if (f == nullptr) panic("unreachable");
  const bool no_base =
      !f->saddr.has_value() || (f->saddr->kind == gfx10::Operand::Scalar && f->saddr->code == gfx10::kNull);
  if (f->lds || !no_base) {
    fail("a global address with a scalar base");
  }
  if (!f->addr.has_value() || f->addr->kind != gfx10::Operand::Vector) {
    fail("a global address not in VGPRs");
  }
  const u8 areg = f->addr->code;
  const auto word = [&](u8 k) -> V {
    const ir::Value v = some_or(inst.read(ir::Reg::v(static_cast<u8>(areg + k))), "a global address");
    return i32_of(v);
  };
  V lo = word(0);
  V hi = word(1);
  std::tie(lo, hi) = address_plus(lo, hi, static_cast<i32>(f->offset));
  const std::optional<V> guard = this->guard(b, i);
  const bitcode::Ty i32t = s_.t.i32;
  const bitcode::Ty res = s_.t.res_ret;
  const bitcode::Ty void_ = s_.t.void_;
  const V iu = s_.m.undef(i32t);
  const V align = s_.m.i32_const(4);
  const std::string_view name = inst.name();
  const auto count = [&](std::string_view rest) -> u8 {
    if (rest == "dword") return 1;
    if (rest == "dwordx2") return 2;
    if (rest == "dwordx3") return 3;
    if (rest == "dwordx4") return 4;
    fail(name);
  };
  if (name.starts_with("global_load_")) {
    const u8 n = count(name.substr(12));
    if (!f->dst.has_value() || f->dst->kind != gfx10::Operand::Vector) {
      fail("a global load result");
    }
    const u8 reg = f->dst->code;
    const std::vector<V> words = memory_load(lo, hi, guard, n);
    for (u8 k = 0; k < n && k < words.size(); ++k) {
      write(inst, ir::Reg::v(static_cast<u8>(reg + k)), words[k], guard);
    }
    return;
  }
  if (name.starts_with("global_store_")) {
    const u8 n = count(name.substr(13));
    if (!f->data.has_value()) fail("global store data");
    const std::vector<V> vals = vgprs(inst, *f->data, n);
    const std::optional<std::pair<usize, usize>> at = begin_guarded(guard);
    memory_group(lo, hi, std::nullopt, n, [&](V handle, V byte, std::pair<u8, u8> words) {
      const V mask = s_.m.i8_const(static_cast<u8>((1u << ((words.second - words.first) & 7)) - 1));
      std::vector<V> args = {handle, byte, iu};
      // (`vals[start..end]`: out of range where the Rust panics)
      if (words.first > words.second || words.second > vals.size()) panic("slice out of range");
      args.insert(args.end(), vals.begin() + words.first, vals.begin() + words.second);
      args.resize(3 + 4, iu);
      args.push_back(mask);
      args.push_back(align);
      s_.op(cur_, "rawBufferStore.i32", Attr::NoUnwind, void_, 140, args);
      return std::vector<V>{};
    });
    end_guarded(at, {});
    return;
  }
  if (!name.starts_with("global_atomic_")) {
    fail(name);
  }
  const std::string_view op = name.substr(14);
  if (!f->data.has_value()) fail("global atomic data");
  const std::vector<V> data = vgprs(inst, *f->data, 1);
  const V v = data[0];
  // With `glc` the value from before comes back, in the result
  // register the instruction names.
  std::optional<u8> back;
  if (f->dst.has_value() && f->dst->kind == gfx10::Operand::Vector && f->cache.glc) {
    back = f->dst->code;
  }
  const std::optional<ir::Value> before = back ? inst.read(ir::Reg::v(*back)) : std::nullopt;
  const V old = before ? i32_of(*before) : s_.m.i32_const(0);
  const auto [h, byte] = memory(lo, hi, guard);
  const usize c = cur_;
  // DXIL's atomic operations: add 0, and 1, or 2, xor 3, signed
  // minimum 4 and maximum 5, unsigned 6 and 7, exchange 8.
  std::optional<std::pair<u32, V>> simple;
  if (op == "add") {
    simple = std::pair{u32{0}, v};
  } else if (op == "sub") {
    const V zero = s_.m.i32_const(0);
    simple = std::pair{u32{0}, s_.m.bin(c, Bin::Sub, zero, v)};
  } else if (op == "and") {
    simple = std::pair{u32{1}, v};
  } else if (op == "or") {
    simple = std::pair{u32{2}, v};
  } else if (op == "xor") {
    simple = std::pair{u32{3}, v};
  } else if (op == "smin") {
    simple = std::pair{u32{4}, v};
  } else if (op == "smax") {
    simple = std::pair{u32{5}, v};
  } else if (op == "umin") {
    simple = std::pair{u32{6}, v};
  } else if (op == "umax") {
    simple = std::pair{u32{7}, v};
  } else if (op == "swap") {
    simple = std::pair{u32{8}, v};
  } else if (op == "fmin" || op == "fmax") {
    // (none)
  } else {
    fail(name);
  }
  const std::optional<std::pair<usize, usize>> at = begin_guarded(guard);
  V was{};
  if (simple) {
    const V code = s_.m.i32_const(simple->first);
    was = s_.op(cur_, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, {h, code, byte, iu, iu, simple->second});
  } else {
    // A float minimum or maximum has no atomic operation on
    // the host: the dword is exchanged for the smaller (larger)
    // of itself and the value until no other thread got in
    // between. Each failed pass means another one's succeeded;
    // the limit only keeps a broken card from hanging.
    const usize head = cur_;
    const V mask = s_.m.i8_const(1);
    V first = s_.op(head, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, {h, byte, iu, mask, align});
    first = s_.m.extract(head, first, 0);
    first = as_int(first);
    const usize pass = s_.m.new_block();
    const usize done = s_.m.new_block();
    s_.m.terminate(head, Term::br(pass));
    cur_ = pass;
    const V seen = s_.m.phi(pass, i32t);
    const V n = s_.m.phi(pass, i32t);
    const bitcode::Ty f32t = s_.t.f32;
    const V fv = as_float(v);
    const V fseen = as_float(seen);
    // `dx.op.binary`: FMax 35, FMin 36.
    const u32 pick = op == "fmin" ? 36 : 35;
    V wanted = s_.op(pass, "binary.f32", Attr::ReadNone, f32t, pick, {fseen, fv});
    wanted = as_int(wanted);
    const V found =
        s_.op(pass, "atomicCompareExchange.i32", Attr::NoUnwind, i32t, 79, {h, byte, iu, iu, seen, wanted});
    const V one = s_.m.i32_const(1);
    const V n1 = s_.m.bin(pass, Bin::Add, n, one);
    const V lost = s_.m.cmp(pass, pred::kNe, found, seen);
    const V limit = s_.m.i32_const(u32{1} << 16);
    const V more = s_.m.cmp(pass, pred::kIult, n1, limit);
    const V again = s_.m.bin(pass, Bin::And, lost, more);
    s_.m.terminate(pass, Term::cond_br(again, pass, done));
    const V zero = s_.m.i32_const(0);
    s_.m.set_phi(seen, {{first, head}, {found, pass}});
    s_.m.set_phi(n, {{zero, head}, {n1, pass}});
    cur_ = done;
    was = found;
  }
  const std::array<std::pair<V, V>, 1> joined = {std::pair{was, old}};
  const std::vector<V> ended = end_guarded(at, joined);
  if (ended.empty()) panic("index out of range");
  was = ended[0];
  if (back) {
    write(inst, ir::Reg::v(*back), was, std::nullopt);
  }
}

// `s_load_dword*` from title memory by address (`resource::kMemory`):
// the SGPR pair plus the instruction's offsets.
void Lower::memory_smem(const ir::Inst& inst) {
  const gfx10::fields::Smem* f = std::get_if<gfx10::fields::Smem>(&inst.fields);
  if (f == nullptr || !f->data.has_value() || f->data->kind != gfx10::Operand::Scalar ||
      f->base.kind != gfx10::Operand::Scalar) {
    fail("a scalar load from memory");
  }
  const u8 code = f->data->code;
  const u8 base = f->base.code;
  const i32 offset = f->offset;
  const gfx10::Operand soffset = f->soffset;
  const std::string_view name = inst.name();
  u8 count = 0;
  const std::string_view rest = name.starts_with("s_load_dword") ? name.substr(12) : std::string_view("?");
  if (rest.empty()) {
    count = 1;
  } else if (rest == "x2") {
    count = 2;
  } else if (rest == "x4") {
    count = 4;
  } else if (rest == "x8") {
    count = 8;
  } else if (rest == "x16") {
    count = 16;
  } else {
    fail("a scalar memory access by address");
  }
  const auto word = [&](u8 k) -> V {
    const ir::Value v = some_or(inst.read(ir::Reg::s(static_cast<u8>(base + k))), "an address not in SGPRs");
    return i32_of(v);
  };
  V lo = word(0);
  V hi = word(1);
  const usize c = cur_;
  const bitcode::Ty i32t = s_.t.i32;
  if (!(soffset.kind == gfx10::Operand::Scalar && soffset.code == gfx10::kNull)) {
    // An offset register counts up from the address.
    const V so = operand(inst, soffset);
    const V sum = s_.m.bin(c, Bin::Add, lo, so);
    V carry = s_.m.cmp(c, pred::kIult, sum, lo);
    carry = s_.m.cast(c, Cast::ZExt, carry, i32t);
    hi = s_.m.bin(c, Bin::Add, hi, carry);
    lo = sum;
  }
  for (u8 first = 0; first < count; first = static_cast<u8>(first + 4)) {
    const u8 n = std::min<u8>(static_cast<u8>(count - first), 4);
    const i32 off = static_cast<i32>(static_cast<u32>(offset) + 4u * static_cast<u32>(first));
    const auto [at_lo, at_hi] = address_plus(lo, hi, off);
    const std::vector<V> words = memory_load(at_lo, at_hi, std::nullopt, n);
    for (u8 k = 0; k < n && k < words.size(); ++k) {
      write(inst, ir::Reg::s(static_cast<u8>(code + first + k)), words[k], std::nullopt);
    }
  }
}

// A dword of a lane mask as a number: the ballot of the lanes' bits,
// taken in the block that writes the mask (see `MaskData`).
V Lower::mask_dword(ir::Value v) {
  trace::record_rule(trace::RuleId::LowerWave);
  ir::Value lo = v;
  bool high = false;
  if (const auto it = x_.st.highs.find(v); it != x_.st.highs.end()) {
    lo = it->second;
    high = true;
  }
  const auto mask = x_.st.masks.find(lo);
  if (mask == x_.st.masks.end()) fail(kLaneMask);
  const structure::Bool m = mask->second;
  // A mask that holds lanes outside EXEC where it is written (the complement of one,
  // say) is the ballot of the lanes that are there: all of them, where two exchanging
  // host waves know every lane runs that block.
  std::optional<usize> made;
  if (const auto it = def_block_.find(lo); it != def_block_.end()) made = it->second;
  const bool whole = exchange_.has_value() && !local_ && (!made.has_value() || all_lanes(*made));
  if (!x_.st.active.contains(lo) && !whole) {
    if (exchange_.has_value() && !local_) {
      need(made.value_or(0));
    }
    fail(kMaskElsewhere);
  }
  std::pair<V, V> xy{};
  if (const auto known = ballots_.find(lo); known != ballots_.end()) {
    xy = known->second;
  } else {
    usize at = 0;
    if (!made.has_value()) {
      // Program inputs (EXEC on entry).
      at = s_.entry;
    } else if (*made == cur_ir_) {
      at = cur_;
    } else {
      at = some_or(tail_[*made], "a lane mask written after its use");
    }
    if (!balloting_.insert(lo).second) {
      fail("a lane mask whose lanes depend on its own value");
    }
    const auto tried = attempt([&] { return boolean(m, at); });
    balloting_.erase(lo);
    if (!tried) fail(tried.error());
    const V bit = *tried;
    const bitcode::Ty i32t = s_.t.i32;
    const bitcode::Ty four = s_.m.named_struct("dx.types.fouri32", std::vector<bitcode::Ty>(4, i32t));
    const V r = s_.op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, {bit});
    s_.flags |= flags::kWaveOps;
    const V x = s_.m.extract(at, r, 0);
    const V y = s_.m.extract(at, r, 1);
    xy = {x, y};
    if (exchange_.has_value()) {
      // a host wave's ballot is its half's 32 bits: the halves exchange them
      if (local_) {
        if (!local_ok_ && !local_any_) {
          fail("a lane mask read as data in a half-wave");
        }
      } else if (!std::get<1>(*exchange_) && !(!made.has_value() || all_lanes(*made))) {
        // (a group of 32 or fewer has no other half to exchange with)
        need(made.value_or(0));
        fail("a lane mask exchanged where not every lane runs");
      }
      xy = exchange_halves(at, xy.first);
    }
    ballots_.insert_or_assign(lo, xy);
  }
  return high ? xy.second : xy.first;
}

}  // namespace larp::shader::emit::lower
