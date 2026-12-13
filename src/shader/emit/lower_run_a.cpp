// lower.rs `impl Lower`, first part: `new`, the program's constant table and global loads from it, the
// whole-wave sections and the wave operations their values become.
#include <algorithm>
#include <string>

#include "larp/shader/spill.h"
#include "lower_impl.h"

namespace larp::shader::emit::lower {

namespace {

// `group.div_ceil(n)`
[[nodiscard]] constexpr u32 div_ceil(u32 a, u32 n) noexcept { return a / n + (a % n != 0 ? 1 : 0); }

// `blocks.get(b).copied().unwrap_or(false)`
[[nodiscard]] bool at_or_false(const std::vector<bool>& blocks, usize b) { return b < blocks.size() && blocks[b]; }

}  // namespace

Lower::Lower(const Parts& x, Fixed& fixed, const std::map<ir::Value, Why>& bad, const std::set<usize>& ask,
             const std::set<usize>& together, const std::set<usize>& wavewise)
    : s_(x.native.stage == HwStage::Ps),
      x_(x),
      bad_(bad),
      reordered_(x.st.bools),
      phi_at_(fixed.phi_at),
      readers_(fixed.readers),
      params_(fixed.params),
      descriptors_(fixed.descriptors),
      scalar_(fixed.scalar),
      exports_(fixed.exports),
      interps_(fixed.interps),
      whole_blocks_(fixed.whole_blocks_cell),
      half_outputs_(fixed.half_outputs),
      def_block_(fixed.def_block),
      ask_(ask),
      together_(together),
      wavewise_(wavewise),
      every_(fixed.every) {
  const ir::Program& p = x.p;
  Shader& s = s_;
  s.inputs = x.inputs;
  s.outputs = x.outputs;
  const bool quad_mask = s.pixel && detail::switches.quad_mask;
  if (quad_mask &&
      !std::any_of(s.inputs.begin(), s.inputs.end(), [](const container::SigElement& e) { return e.kind == 3; })) {
    // (in a row of its own after the program's)
    u32 row = 0;
    for (const container::SigElement& e : s.inputs) {
      if (e.row) row = std::max(row, *e.row + 1);
    }
    container::SigElement e;
    e.name = "SV_Position";
    e.index = 0;
    e.kind = 3;
    e.comp = 9;
    e.interp = 4;
    e.row = row;
    e.col = 0;
    e.cols = 4;
    e.usage = 0;
    e.half = false;
    s.inputs.push_back(std::move(e));
  }
  if (!quad_mask && early_depth(x.native.io, x.outputs)) {
    s.flags |= flags::kEarlyDepth;
  }
  s.ordered_views = by_hash::current_lowering().ordered_views;
  s.heap_first_lane = x.options.heap_first_lane;
  // `insts().any(f)`
  const auto any_inst = [&p](const auto& f) {
    for (const ir::Block& b : p.blocks) {
      for (const ir::Inst& i : b.insts) {
        if (f(i)) return true;
      }
    }
    return false;
  };
  bool console_lanes = false;
  // LDS accesses get a group barrier each (a console wave split in two host waves)
  bool split_lds = false;
  // with `split_lds`, LDS accesses in lane branches: the blocks every lane runs, and
  // where the host waves meet around those branches (`lds_meetings`)
  std::optional<std::pair<std::vector<bool>, std::vector<Meetings>>> lds_meet;
  // with `split_lds`, the meetings left out (`lds_left_out`)
  LdsLeft lds_left;
  // a console wave64 program in two host waves of 32 (`exchange`)
  std::optional<std::tuple<u32, bool, std::vector<bool>>> exchange;
  // a console wave64 program in host waves of 32: the LDS dword of `wave_base`'s counter
  std::optional<u32> halves;
  // by hash: the blocks every lane runs are those the whole console wave reaches together
  std::optional<alike::Alike> alike_found;
  std::optional<std::pair<u32, u32>> batch_slots;
  std::optional<u32> gone_slot;
  if (const ComputeIo* cs = std::get_if<ComputeIo>(&x.native.io)) {
    s.threads = cs->threads;
    s.lds_dwords = cs->lds_bytes() / 4;
    // by hash: the LDS the program's own arrays take, short of what the console allocates
    const std::optional<u32> own = by_hash::current_lowering().own_barriers;
    if (own) {
      s.lds_dwords = std::min(s.lds_dwords, *own);
    }
    // each host wave on its own, with no barrier but the console's (by_hash's own barriers)
    const bool own_barriers = own.has_value() && detail::switches.local_waves;
    // Code reading other lanes needs the console's wave size and
    // lane order; so do lane masks read as numbers, and LDS shared
    // within one wave, where the console compiler leaves out barriers.
    console_lanes = any_inst([&](const ir::Inst& i) {
                      const std::string_view n = i.name();
                      if (implicit_derivatives(n) || n.starts_with("ds_swizzle") ||
                          n.find("permute") != std::string_view::npos || n.starts_with("v_mbcnt") ||
                          n == "v_readlane_b32" || n == "v_writelane_b32") {
                        return true;
                      }
                      if (const gfx10::Valu* v = std::get_if<gfx10::Valu>(&i.fields); v != nullptr && v->dpp) {
                        return true;
                      }
                      return reads_mask_as_data(x.st, i);
                    }) ||
                    lane_constant_masks(x.st)
                    // (a branch the wave takes together asks the wave)
                    || !x.st.wide.empty();
    u32 wave_lanes = x.native.wave64 ? 64 : 32;
    const u32 group = cs->threads[0] * cs->threads[1] * cs->threads[2];
    const bool one_wave = group <= wave_lanes;
    // A host whose waves are at most 32 lanes (NVIDIA) refuses `WaveSize(64)`. A console
    // wave64 program whose cross-lane code stays inside 32-lane halves – DPP rows,
    // `ds_swizzle`, `v_permlane16` / `v_permlanex16`, which the ISA confines there – runs
    // exactly in waves of 32: the thread relabelling makes each host wave one half of a
    // console wave (lanes 32k..32k+31); so does `ds_bpermute`, which permutes within
    // each half of a wave of 64. Not when it crosses halves (`v_mbcnt`,
    // `v_readlane`, `v_writelane`, `ds_permute`, masks as numbers or lane-constant
    // masks), nor when LDS may be shared within the console wave without barriers (a
    // group over 32 threads with LDS): those still need 64-lane waves.
    if (wave_lanes == 64 && host_uses_wave32() && (console_lanes || (one_wave && s.lds_dwords > 0))) {
      const bool crosses = any_inst([&](const ir::Inst& i) {
                             const std::string_view n = i.name();
                             return n.starts_with("v_mbcnt") || n == "v_readlane_b32" || n == "v_writelane_b32" ||
                                    n.starts_with("ds_permute") || reads_mask_as_data(x.st, i);
                           }) ||
                           lane_constant_masks(x.st) || !x.st.wide.empty();
      if (!crosses && (s.lds_dwords == 0 || group <= 32)) {
        wave_lanes = 32;
      } else {
        // (Groups of several console waves too: each console wave is two host
        // waves, which exchange through their own pair of dwords.)
        // LDS the console shares within its one wave without barriers: split into
        // two waves of 32, a group barrier before every LDS access keeps their order
        // – where every thread of the group gets there (no lane branch around it,
        // no guard), else a barrier would hang the group
        const auto lds = [](const ir::Inst& i) {
          return std::holds_alternative<gfx10::fields::Ds>(i.fields) &&
                 !(i.name().starts_with("ds_swizzle") || i.name().find("permute") != std::string_view::npos);
        };
        if (by_hash::current_lowering().alike) {
          alike_found = alike::find(p, x.st, x.res.waterfall.reads);
        }
        std::optional<std::vector<bool>> every;
        if (alike_found) {
          every = alike_found->all;
        } else if (const std::vector<bool>* whole = fixed.whole_blocks(x.st)) {
          every = *whole;
        }
        if (every) {
          std::vector<bool> all = std::move(*every);
          const auto within = [&](const std::vector<bool>& blocks) {
            for (usize b = 0; b < p.blocks.size(); ++b) {
              for (const ir::Inst& inst : p.blocks[b].insts) {
                if (!(!lds(inst) || at_or_false(blocks, b))) return false;
              }
            }
            return true;
          };
          const bool split = s.lds_dwords > 0 && group > 32;
          bool lds_ok = !split || within(all);
          // A barrier is passed by every thread of the group, each time: not so
          // in the test of a loop each lane leaves on its own, which the lanes
          // pass a different number of times (`own_loop_tests`) – a thread
          // that left early would wait at the barrier behind the loop while the
          // others wait at this one, and from there on the group's barriers are
          // no longer the same ones for all (CS_SortRayTiles, a1bf269d5b19f025:
          // its four loops over a thread's share of the tile list, `ds_add_u32`
          // and `ds_add_rtn_u32` in them; on an RTX 5090 tiles drop out of the
          // list whenever the host waves of the group go around a different
          // number of times). For the accesses' barriers such a block counts
          // with those only some lanes run: the waves meet before the loop and
          // behind it (`lds_meetings`), as the console has no barrier in the
          // loop either. Where that cannot keep the order (a read and a write
          // in the loop) the accesses keep their barriers as before.
          const std::vector<bool> tests = own_loop_tests(x.st).value_or(std::vector<bool>{});
          std::vector<bool> once(all.size());
          for (usize b = 0; b < all.size(); ++b) {
            once[b] = all[b] && !at_or_false(tests, b);
          }
          if (split && !own_barriers && !within(once)) {
            const std::optional<ir::Value> lane = half_lane(p, x.native);
            if (std::optional<std::vector<Meetings>> meet = lds_meetings(p, x.st, once, lane)) {
              lds_meet = std::pair{std::move(once), std::move(*meet)};
              lds_ok = true;
            } else if (!lds_ok) {
              if (std::optional<std::vector<Meetings>> meet_all = lds_meetings(p, x.st, all, lane)) {
                lds_meet = std::pair{all, std::move(*meet_all)};
                lds_ok = true;
              }
            }
          }
          if (!lds_ok && !own_barriers) {
            // (the blocks whose LDS accesses not every lane runs: with the
            // branches around them taken wave-wide they get their barriers)
            for (usize b = 0; b < p.blocks.size(); ++b) {
              const ir::Block& blk = p.blocks[b];
              if (!at_or_false(all, b) && std::any_of(blk.insts.begin(), blk.insts.end(), lds)) {
                need(b);
              }
            }
          }
          if (lds_ok || own_barriers) {
            wave_lanes = 32;
            split_lds = s.lds_dwords > 0 && group > 32 && !own_barriers;
            if (split_lds) {
              // (over the blocks the accesses' meetings were placed by: with
              // `lds_meet`, its own, which leave out the tests of loops each
              // lane leaves on its own)
              if (lds_meet) {
                lds_left = lds_left_out(p, x.st, lds_meet->first, &lds_meet->second);
              } else {
                lds_left = lds_left_out(p, x.st, all, nullptr);
              }
            }
            if (crosses) {
              // lanes 32..63 are the other host wave: masks, lane reads and lane
              // numbers go through two exchange dwords past the program's LDS
              // (none for host waves on their own, which exchange nothing)
              exchange = std::tuple{s.lds_dwords, group <= 32, std::move(all)};
              if (!own_barriers) {
                s.lds_dwords += 2 * div_ceil(group, 64);
              }
              // by hash: a dword for each lane read of the block that has
              // the most, per console wave
              if (by_hash::current_lowering().batch && group > 32) {
                usize most_reads = 0;
                for (const ir::Block& blk : p.blocks) {
                  const usize n = static_cast<usize>(
                      std::count_if(blk.insts.begin(), blk.insts.end(),
                                    [](const ir::Inst& i) { return i.name() == "v_readlane_b32"; }));
                  most_reads = std::max(most_reads, n);
                }
                const u32 most = static_cast<u32>(most_reads);
                if (most > 1) {
                  batch_slots = std::pair{s.lds_dwords, most};
                  s.lds_dwords += most * div_ceil(group, 64);
                }
              }
            }
          }
        }
      }
    }
    if (wave_lanes == 32 && x.native.wave64) {
      // console threads go to host waves in the order the waves take them (`wave_base`)
      halves = s.lds_dwords;
      s.lds_dwords += 1;
    }
    // a stripped form: one dword per host wave of a group, for the waves to say
    // together whether a lane is left at a branch the form left out (`gone`)
    if (group > 32 && !fixed.left.empty()) {
      gone_slot = s.lds_dwords;
      s.lds_dwords += div_ceil(group, 32);
    }
    // Keep the ordinary pair separate for guarded lane reads. The extra
    // four words must fit alongside every other allocation in the group.
    if (group == 64 && exchange && !detail::switches.local_waves && s.lds_dwords <= 8192 - 4 &&
        (emit::shader_opt() & kOptPing)) {
      alternating_base_ = s.lds_dwords;
      s.lds_dwords += 4;
    }
    if (console_lanes || (one_wave && s.lds_dwords > 0)) {
      s.wave_size = wave_lanes;
    }
  }
  std::set<usize> no_barrier;
  if (const MeshIo* ms = std::get_if<MeshIo>(&x.native.io)) {
    s.prims = x.prims;
    s.threads = std::array<u32, 3>{ms->threads, 1, 1};
    s.lds_dwords = div_ceil(ms->lds_bytes, 4);
    s.mesh = emit::Mesh{ms->max_vertices, ms->max_primitives, ms->topology};
    // Barriers order the lanes' LDS accesses; the console's
    // allocation request needs them too, but the host does not. One
    // lane sends that request, and what it dominates (the path for
    // counts out of range) runs in that lane alone, so its barrier
    // would hang the host.
    const std::vector<usize> order = ir::reverse_postorder(p.blocks);
    std::vector<usize> index(p.blocks.size(), ~usize{0});
    for (usize n = 0; n < order.size(); ++n) {
      index[order[n]] = n;
    }
    const std::vector<usize> idom = ir::idoms(p.blocks, order, index);
    std::vector<usize> alloc;
    for (usize b = 0; b < p.blocks.size(); ++b) {
      const auto& insts = p.blocks[b].insts;
      if (std::any_of(insts.begin(), insts.end(), [](const ir::Inst& i) {
            if (i.name() != "s_sendmsg") return false;
            const gfx10::fields::Sopp* f = std::get_if<gfx10::fields::Sopp>(&i.fields);
            return f != nullptr && (f->imm & 0xF) == kGsAllocReq;
          })) {
        alloc.push_back(b);
      }
    }
    for (const usize b : order) {
      usize d = b;
      bool dominated = false;
      for (;;) {
        if (std::find(alloc.begin(), alloc.end(), d) != alloc.end()) {
          dominated = true;
          break;
        }
        if (idom[d] == d || idom[d] == ~usize{0}) {
          dominated = false;
          break;
        }
        d = idom[d];
      }
      if (ms->lds_bytes == 0 || dominated) {
        no_barrier.insert(b);
      }
    }
  }
  const bool local_waves = detail::switches.local_waves;
  // the exchange of a group of several console waves' halves: `Some((_, false, all))`
  const std::vector<bool>* halves_all = exchange && !std::get<1>(*exchange) ? &std::get<2>(*exchange) : nullptr;
  own_bits::OwnBits own_bits_found;
  if (halves_all != nullptr && !local_waves) {
    own_bits_found = own_bits::find(p, x.st);
  }
  Made made_of;
  if (halves_all != nullptr && detail::switches.console_branches && !local_waves) {
    // (the Rust chains two hash sets here; `scalar_made` makes a set of them)
    std::vector<ir::Value> per_lane = x.res.waterfall.reads;
    per_lane.insert(per_lane.end(), own_bits_found.totals.begin(), own_bits_found.totals.end());
    per_lane.insert(per_lane.end(), own_bits_found.alike.begin(), own_bits_found.alike.end());
    made_of = scalar_made(p, x.st, *halves_all, per_lane);
  }
  // a console wave in two host waves that exchange: the first-lane reads that need no
  // exchange (`with_made`)
  made::Made scalars;
  if (halves_all != nullptr && !local_waves && detail::switches.made) {
    scalars = made::find(p, x.st, *halves_all);
  }

  block_.assign(p.blocks.size(), std::nullopt);
  cur_ = 0;
  half_accesses_ = 0;
  exported_.assign(p.blocks.size(), false);
  rpo_.assign(p.blocks.size(), ~usize{0});
  tail_.assign(p.blocks.size(), std::nullopt);
  writes_uavs_ = fixed.writes_uavs;
  console_lanes_ = console_lanes;
  split_lds_ = split_lds;
  lds_meet_ = std::move(lds_meet);
  lds_left_ = std::move(lds_left);
  lds_counts_ = {0, 0};
  local_ = exchange.has_value() && local_waves;
  local_ok_ = false;
  local_any_ = detail::switches.local_any;
  if (halves_all != nullptr && !local_waves) {
    {
      const std::set<ir::Value> u = lane_uniform(p, x.st, *halves_all);
      uniform_ = ir::ValueSet(u.begin(), u.end());
    }
  }
  split_join_needed_ = false;
  if (halves_all != nullptr && !local_waves) {
    alike_ = std::move(alike_found);
  }
  if (!local_waves) {
    batch_slots_ = batch_slots;
  }
  own_bits_ = std::move(own_bits_found);
  exchange_ = std::move(exchange);
  halves_ = halves;
  no_barrier_ = std::move(no_barrier);
  switch (x.native.stage) {
    case HwStage::Cs:
      mask_data_ = MaskData::Console;
      break;
    case HwStage::Ps:
    case HwStage::Vs:
      mask_data_ = MaskData::Host;
      break;
    default:
      mask_data_ = MaskData::None;
      break;
  }
  mask_ok_ = false;
  cur_ir_ = 0;
  cur_site_ = {0, 0};
  made_of_ = std::move(made_of);
  unguarded_ = false;
  cur_inst_ = 0;
  scalars_ = std::move(scalars);
  free_on_ = false;
  rules_ = by_hash::current();
  left_ = fixed.left;
  inner_.assign(p.blocks.size(), std::nullopt);
  gone_slot_ = gone_slot;
  round16_ = fixed.round16;
  mode16_ = u8{0};
}

// The dword of the program's code at byte `byte` (a constant table
// the compiler appends to the code), as an internal constant array.
// shortcut: an index outside the table reads its last dword (the
// console would read whatever memory follows the code).
V Lower::code_dword(V byte) {
  if (!code_table_) {
    std::optional<u32> lowest;
    const auto take = [&lowest](const resource::Address& a) {
      if (a.param != resource::kCode) return;
      const u32 at = a.offset & ~u32{3};
      if (!lowest || at < *lowest) lowest = at;
    };
    for (const auto& sc : x_.res.scalar) {
      take(sc.second);
    }
    for (const resource::Descriptor& d : x_.res.descriptors) {
      for (const resource::Source* l : d.source.leaves()) {
        if (l->kind == resource::Source::Built) take(l->address);
      }
    }
    u32 first = some_or(lowest, "a code table");
    // The table is what the compiler appends after the last
    // instruction. An address whose constant part lies lower
    // (the `s_getpc_b64` base with the table's offset in its
    // computed term) took the instructions in as well: 4432
    // and 4592 dwords for 77a7af30c430cd16 and d9978c76c746d809,
    // that now keep 165 and 158. The host keeps the array per
    // thread in local memory (NVIDIA: 17744 and 18384 bytes), and
    // that times the card's resident threads passes 2^32 bytes.
    usize end = 0;
    for (const ir::Block& b : x_.p.blocks) {
      for (const ir::Inst& i : b.insts) {
        end = std::max(end, i.machine.offset + 4 * i.machine.words.size());
      }
    }
    const u32 code_end = static_cast<u32>(end);
    // (No bytes after the instructions: keep the old table.)
    if (static_cast<usize>(code_end) < x_.native.code.size()) {
      first = std::max(first, code_end & ~u32{3});
    }
    const std::vector<u8>& code = x_.native.code;
    if (static_cast<usize>(first) > code.size()) fail("a code table past the code");
    std::vector<u32> words;
    for (usize at = first; at < code.size(); at += 4) {
      u32 w = 0;
      for (usize k = 0; k < 4 && at + k < code.size(); ++k) {
        w |= static_cast<u32>(code[at + k]) << (8 * k);
      }
      words.push_back(w);
    }
    if (words.empty()) {
      fail("a code table past the code");
    }
    std::vector<V> elems;
    elems.reserve(words.size());
    for (const u32 w : words) {
      elems.push_back(s_.m.i32_const(w));
    }
    const bitcode::Ty arr = s_.m.array(static_cast<u32>(words.size()), s_.t.i32);
    const V init = s_.m.aggregate(arr, elems);
    const V g = s_.m.constant_global("code", init);
    code_table_ = std::tuple{g, first, static_cast<u32>(words.size())};
  }
  const auto [g, base, len] = *code_table_;
  const usize c = cur_;
  const V k = s_.m.i32_const(base);
  const V rel = s_.m.bin(c, Bin::Sub, byte, k);
  const V two = s_.m.i32_const(2);
  V index = s_.m.bin(c, Bin::LShr, rel, two);
  const V last = s_.m.i32_const(len - 1);
  const V over = s_.m.cmp(c, pred::kIugt, index, last);
  index = s_.m.select(c, over, last, index);
  const V at = s_.m.element(c, g, index);
  return s_.m.load(c, at);
}

// A global memory load (`global_load_*`): from the program's constant
// table, or from a root SRV at the address the title sets.
void Lower::flat(const ir::Inst& inst, usize b, usize i) {
  trace::record_rule(trace::RuleId::LowerBuf);
  const gfx10::fields::Flat* f = std::get_if<gfx10::fields::Flat>(&inst.fields);
  if (f == nullptr) panic("unreachable");
  const std::string_view name = inst.name();
  const auto found = scalar_.find(resource::Site{b, i});
  if (found != scalar_.end() && found->second.param == resource::kMemory) {
    memory_flat(inst, b, i);
    return;
  }
  if (!name.starts_with("global_load_")) fail("a global memory write");
  const std::string_view rest = name.substr(12);
  u32 n = 1;
  std::optional<std::pair<u32, bool>> sub;
  if (rest == "dword") {
    n = 1;
  } else if (rest == "dwordx2") {
    n = 2;
  } else if (rest == "dwordx3") {
    n = 3;
  } else if (rest == "dwordx4") {
    n = 4;
  } else if (rest == "ubyte") {
    sub = std::pair{u32{8}, false};
  } else if (rest == "sbyte") {
    sub = std::pair{u32{8}, true};
  } else if (rest == "ushort") {
    sub = std::pair{u32{16}, false};
  } else if (rest == "sshort") {
    sub = std::pair{u32{16}, true};
  } else {
    fail(name);
  }
  if (found == scalar_.end()) fail("an untracked global address");
  const resource::Address a = found->second;
  const std::optional<V> guard = this->guard(b, i);
  if (!f->dst || f->dst->kind != gfx10::Operand::Vector) {
    fail("a global load result");
  }
  const u8 reg = f->dst->code;
  const usize c = cur_;
  V off = s_.m.i32_const(a.offset);
  if (a.dynamic) {
    const V d = i32_of(*a.dynamic);
    off = s_.m.bin(c, Bin::Add, off, d);
  }
  std::optional<V> h;
  if (a.param != resource::kCode) {
    const resource::Source src = resource::Source::built(a, 0, {0, 0});
    if (const std::optional<V> bias = root_bias(a.param)) {
      off = s_.m.bin(c, Bin::Add, off, *bias);
    }
    h = handle(resource::Site{b, i}, src, false, {11, 0});
  }
  const auto dword = [this, h](V byte) -> V {
    if (!h) return code_dword(byte);
    const usize c = cur_;
    const V u = s_.m.undef(s_.t.i32);
    const V mask = s_.m.i8_const(1);
    const V al = s_.m.i32_const(4);
    const V r = s_.op(c, "rawBufferLoad.f32", Attr::ReadOnly, s_.t.res_ret, 139, {*h, byte, u, mask, al});
    const V x = s_.m.extract(c, r, 0);
    return as_int(x);
  };
  for (u32 k = 0; k < n; ++k) {
    V x{};
    if (!sub) {
      const V four = s_.m.i32_const(4 * k);
      const V at = s_.m.bin(c, Bin::Add, off, four);
      x = dword(at);
    } else {
      const auto [width, signed_] = *sub;
      // shortcut: the field is taken not to cross a dword.
      const V not3 = s_.m.i32_const(~u32{3});
      const V three = s_.m.i32_const(3);
      const V at = s_.m.bin(c, Bin::And, off, not3);
      const V w = dword(at);
      const V byte = s_.m.bin(c, Bin::And, off, three);
      const V sh = s_.m.bin(c, Bin::Shl, byte, three);
      V t = s_.m.bin(c, Bin::LShr, w, sh);
      const V left = s_.m.i32_const(32 - width);
      t = s_.m.bin(c, Bin::Shl, t, left);
      x = s_.m.bin(c, signed_ ? Bin::AShr : Bin::LShr, t, left);
    }
    write(inst, ir::Reg::v(static_cast<u8>(reg + static_cast<u8>(k))), x, guard);
  }
}

// Finds the whole-wave sections and the values they leave.
void Lower::find_sections() {
  const ir::Program& p = x_.p;
  // (only looked up)
  ir::ValueMap<std::tuple<usize, usize, usize>> inside;
  for (usize b = 0; b < p.blocks.size(); ++b) {
    std::map<usize, wave::Section> found = wave::sections(p, b);
    for (const auto& [start, sec] : found) {
      for (usize i = start + 1; i < sec.end; ++i) {
        for (const auto& w : p.blocks[b].insts[i].writes) {
          inside.insert_or_assign(w.second, std::tuple{b, start, sec.end});
        }
      }
    }
    if (!found.empty()) {
      sections_.insert_or_assign(b, std::move(found));
    }
  }
  if (inside.empty()) {
    return;
  }
  for (usize b = 0; b < p.blocks.size(); ++b) {
    const ir::Block& block = p.blocks[b];
    for (const ir::Phi& phi : block.phis) {
      for (const ir::Value a : phi.args) {
        if (inside.contains(a)) section_out_.insert(a);
      }
    }
    for (usize i = 0; i < block.insts.size(); ++i) {
      for (const auto& r : block.insts[i].reads) {
        const auto it = inside.find(r.second);
        if (it == inside.end()) continue;
        const auto [sb, start, end] = it->second;
        if (!(sb == b && i > start && i < end)) {
          section_out_.insert(r.second);
        }
      }
    }
  }
}

// An instruction inside a whole-wave section: the values that leave
// the section are made from what the simulation found them to be.
void Lower::section_inst(usize b, usize i, usize start) {
  constexpr Why kUnknown = "a whole-wave section step the simulation does not follow";
  const ir::Inst& inst = x_.p.blocks[b].insts[i];
  for (const auto& rw : inst.writes) {
    const ir::Value w = rw.second;
    Val val = Val::missing(kUnknown);
    if (section_out_.contains(w)) {
      const auto& shapes = sections_.at(b).at(start).shapes;
      const auto it = shapes.find(w);
      const bool own = own_bits_.totals.contains(w);
      if (it != shapes.end()) {
        const wave::Shape sh = it->second;
        const auto r = attempt([&] { return shape(sh, own); });
        val = r ? Val::i32(*r) : Val::missing(r.error());
      }
    }
    vals_.insert_or_assign(w, val);
  }
}

// A value a whole-wave section leaves, as DXIL wave operations over the
// host's active lanes: the console's result with console lanes; on
// another wave size, what the HLSL wave operation the console compiler
// expanded gives on that wave.
//
// `own`: a wave OR that only steers a loop over each lane's own bits
// (emit/own_bits); where two host waves cannot exchange their halves' ORs it is
// this host wave's.
V Lower::shape(const wave::Shape& shape, bool own) {
  trace::record_rule(trace::RuleId::LowerWave);
  using wave::Op;
  using wave::Shape;
  Op op = Op::AddU;
  ir::Value src{};
  ir::Value mask{};
  u32 ident = 0;
  std::optional<bool> prefix;
  switch (shape.kind) {
    case Shape::K:
      return s_.m.i32_const(shape.ident);
    case Shape::Value:
      return i32_of(shape.src);
    case Shape::Active:
      op = shape.op, src = shape.src, mask = shape.mask, ident = shape.ident;
      break;
    case Shape::ActiveF64:
      return active_f64_sum(shape.src, shape.hi, shape.mask, shape.flag);
    case Shape::Masked: {
      const usize c = cur_;
      const auto it = x_.st.masks.find(shape.mask);
      if (it == x_.st.masks.end()) fail("a wave reduction's untracked mask");
      const structure::Bool m = it->second;
      const V on = boolean(m, c);
      const V x = i32_of(shape.src);
      const V id = s_.m.i32_const(shape.ident);
      return s_.m.select(c, on, x, id);
    }
    case Shape::Prefix:
      op = shape.op, src = shape.src, mask = shape.mask, ident = shape.ident;
      prefix = shape.flag;
      break;
  }
  // Mesh: no host wave size can be declared, so a reduction is over this host wave
  // only. A minimum or maximum is taken that way: the compiler's "next distinct
  // value" loop (the wave's minimum, then the lanes that hold it) serves every
  // lane however the lanes are divided into waves. A sum, a bit reduction or a
  // prefix would be of part of a console wave: still refused.
  if (mask_data_ == MaskData::None &&
      (prefix.has_value() || !(op == Op::MinU || op == Op::MaxU || op == Op::MinI || op == Op::MaxI ||
                               op == Op::MinF || op == Op::MaxF))) {
    fail("a wave reduction in a mesh shader");
  }
  usize c = cur_;
  const auto it = x_.st.masks.find(mask);
  if (it == x_.st.masks.end()) fail("a wave reduction's untracked mask");
  const structure::Bool m = it->second;
  const V on = boolean(m, c);
  V x = i32_of(src);
  const V id = s_.m.i32_const(ident);
  x = s_.m.select(c, on, x, id);
  s_.flags |= flags::kWaveOps;
  if (op == Op::AddH) {
    if (prefix) fail("a wave prefix of an operation other than a sum");
    return half_sum(x);
  }
  const bool float_ = op == Op::AddF || op == Op::MinF || op == Op::MaxF;
  const bitcode::Ty i32t = s_.t.i32;
  const bitcode::Ty f32t = s_.t.f32;
  const V arg = float_ ? as_float(x) : x;
  const bitcode::Ty ty = float_ ? f32t : i32t;
  const std::string_view sfx = float_ ? "f32" : "i32";
  V r{};
  if (prefix) {
    if (op == Op::AddU || op == Op::AddF) {
      const V k0 = s_.m.i8_const(0);
      const V k1 = s_.m.i8_const(1);
      const V pre = s_.op(c, std::string("wavePrefixOp.") + std::string(sfx), Attr::NoUnwind, ty, 121, {arg, k0, k1});
      r = *prefix ? s_.m.bin(c, Bin::Add, pre, arg) : pre;
    } else {
      fail("a wave prefix of an operation other than a sum");
    }
  } else if (op == Op::Or || op == Op::And || op == Op::Xor) {
    const V k = s_.m.i8_const(op == Op::And ? u8{0} : op == Op::Or ? u8{1} : u8{2});
    r = s_.op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, {arg, k});
  } else {
    u8 code = 3;
    u8 unsigned_ = 0;
    switch (op) {
      case Op::AddU:
        code = 0, unsigned_ = 1;
        break;
      case Op::AddF:
        code = 0, unsigned_ = 0;
        break;
      case Op::MinU:
        code = 2, unsigned_ = 1;
        break;
      case Op::MaxU:
        code = 3, unsigned_ = 1;
        break;
      case Op::MinI:
      case Op::MinF:
        code = 2, unsigned_ = 0;
        break;
      default:
        code = 3, unsigned_ = 0;
        break;
    }
    const V k = s_.m.i8_const(code);
    const V u = s_.m.i8_const(unsigned_);
    r = s_.op(c, std::string("waveActiveOp.") + std::string(sfx), Attr::NoUnwind, ty, 119, {arg, k, u});
  }
  // two host waves of 32 hold the console's 64 lanes: their results combine
  const bool whole_group = exchange_.has_value() && std::get<1>(*exchange_);
  if (local_ || whole_group) {
    // this host wave's own result (and prefix): each wave on its own, or a group of
    // 32 threads or fewer, which one host wave holds whole (combining with the 0 a
    // missing half "gives" broke AND, MIN and signed MAX)
  } else if (own && !prefix.has_value() && op == Op::Or && !all_lanes(cur_ir_)) {
    // each thread walks the bits of this value and works only at its own, which the
    // host wave's OR holds: the same run as with the console wave's OR
  } else if (exchange_.has_value()) {
    if (!all_lanes(cur_ir_)) {
      need(cur_ir_);
      fail("a wave reduction where not every lane runs");
    }
    const auto bits = [&](V v) { return float_ ? as_int(v) : v; };
    const auto back = [&](V v) { return float_ ? as_float(v) : v; };
    if (prefix) {
      // the upper half adds the lower half's total to its prefix
      const V k0 = s_.m.i8_const(0);
      const V ku = s_.m.i8_const(float_ ? u8{0} : u8{1});
      const V total =
          s_.op(c, std::string("waveActiveOp.") + std::string(sfx), Attr::NoUnwind, ty, 119, {arg, k0, ku});
      const V tb = bits(total);
      c = cur_;
      V lo = exchange_halves(c, tb).first;
      lo = back(lo);
      const V cl = console_lane();
      const V k32 = s_.m.i32_const(32);
      const V upper = s_.m.cmp(c, pred::kIuge, cl, k32);
      const V zero = float_ ? s_.m.f32_const(0) : s_.m.i32_const(0);
      const V add = s_.m.select(c, upper, lo, zero);
      r = s_.m.bin(c, Bin::Add, r, add);
    } else {
      const V rb = bits(r);
      c = cur_;
      auto [lo, hi] = exchange_halves(c, rb);
      lo = back(lo);
      hi = back(hi);
      switch (op) {
        case Op::AddU:
        case Op::AddF:
          r = s_.m.bin(c, Bin::Add, lo, hi);
          break;
        case Op::Or:
          r = s_.m.bin(c, Bin::Or, lo, hi);
          break;
        case Op::And:
          r = s_.m.bin(c, Bin::And, lo, hi);
          break;
        case Op::Xor:
          r = s_.m.bin(c, Bin::Xor, lo, hi);
          break;
        default: {
          // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
          const u32 code = op == Op::MaxF   ? 35
                           : op == Op::MinF ? 36
                           : op == Op::MinU ? 40
                           : op == Op::MaxU ? 39
                           : op == Op::MinI ? 38
                                            : 37;
          r = s_.op(c, std::string("binary.") + std::string(sfx), Attr::ReadNone, ty, code, {lo, hi});
          break;
        }
      }
    }
  }
  return float_ ? as_int(r) : r;
}

// `WaveActiveSum` of 64-bit floats (`f64(lo, hi)` in active lanes, `+0.0` elsewhere),
// returning the low (`!high`) or high (`high`) 32-bit word.
V Lower::active_f64_sum(ir::Value lo_value, ir::Value hi_value, ir::Value mask, bool high) {
  if (mask_data_ == MaskData::None) {
    fail("a wave reduction in a mesh shader");
  }
  usize c = cur_;
  const auto it = x_.st.masks.find(mask);
  if (it == x_.st.masks.end()) fail("a wave reduction's untracked mask");
  const structure::Bool m = it->second;
  const V on = boolean(m, c);
  V lo = i32_of(lo_value);
  V hi = i32_of(hi_value);
  const V z = s_.m.i32_const(0);
  lo = s_.m.select(c, on, lo, z);
  hi = s_.m.select(c, on, hi, z);
  s_.flags |= flags::kWaveOps | flags::kDoubles;
  const bitcode::Ty f64t = s_.m.double_ty();
  const bitcode::Ty i32t = s_.t.i32;
  const bitcode::Ty split_ty = s_.m.named_struct("dx.types.splitdouble", {i32t, i32t});
  const V arg = s_.op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, {lo, hi});
  const V k0 = s_.m.i8_const(0);
  const V k0b = s_.m.i8_const(0);
  const V sum = s_.op(c, "waveActiveOp.f64", Attr::NoUnwind, f64t, 119, {arg, k0, k0b});
  const V split = s_.op(c, "splitDouble.f64", Attr::ReadNone, split_ty, 102, {sum});
  V r_lo = s_.m.extract(c, split, 0);
  V r_hi = s_.m.extract(c, split, 1);
  if (exchange_.has_value()) {
    if (!all_lanes(cur_ir_)) {
      need(cur_ir_);
      fail("a wave reduction where not every lane runs");
    }
    const auto [lo0, lo1] = exchange_halves(cur_, r_lo);
    const auto [hi0, hi1] = exchange_halves(cur_, r_hi);
    c = cur_;
    const V d0 = s_.op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, {lo0, hi0});
    const V d1 = s_.op(c, "makeDouble.f64", Attr::ReadNone, f64t, 101, {lo1, hi1});
    const V total = s_.m.bin(c, Bin::Add, d0, d1);
    const V split2 = s_.op(c, "splitDouble.f64", Attr::ReadNone, split_ty, 102, {total});
    r_lo = s_.m.extract(c, split2, 0);
    r_hi = s_.m.extract(c, split2, 1);
  }
  return high ? r_hi : r_lo;
}

// The sum of two 16-bit floats (the low halves of `a` and `b`) as the console's
// `v_add_f16` gives it: added in f32 and rounded to 16 bits as MODE says there
// (`f16_narrow`).
V Lower::add_halves(V a, V b) {
  const usize c = cur_;
  const bitcode::Ty f32t = s_.t.f32;
  const V low = s_.m.i32_const(0xFFFF);
  const auto wide = [&](V x) {
    const V h = s_.m.bin(c, Bin::And, x, low);
    return s_.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, {h});
  };
  const V fa = wide(a);
  const V fb = wide(b);
  const V f = s_.m.bin(c, Bin::Add, fa, fb);
  return f16_narrow(f);
}

// `WaveActiveSum` of 16-bit floats (`x`: each lane's term in its low half, +0 in the
// lanes outside the mask), bit for bit as the console adds it: every addition rounds to
// 16 bits, so the order counts, and the compiler's is the balanced tree over the lanes
// in their order (lanes 2k and 2k+1, then pairs, ... then the wave's two halves;
// `wave::buddies`). Each lane adds its partner's partial sum, read from the
// lane whose number differs in one bit, step by step; two host waves of 32 then exchange
// their halves' sums for the last addition. The high half of the result is lane 0's,
// which no `v_add_f16` writes.
// That needs every lane of a full wave there to be read: refused where not every lane
// runs, in a thread group that does not fill its waves, and for each half-wave on its
// own (half a sum is no sum).
V Lower::half_sum(V x) {
  constexpr Why kWhere = "a wave sum of 16-bit floats where not every lane runs";
  const std::array<u32, 3> threads = some_or(s_.threads, "a wave sum of 16-bit floats outside compute");
  if ((threads[0] * threads[1] * threads[2]) % 64 != 0) {
    fail("a wave sum of 16-bit floats in a wave that is not full");
  }
  if (local_) {
    fail("a wave sum of 16-bit floats in a half-wave");
  }
  // two host waves of 32 that exchange, or one host wave of 64 lanes
  bool halves = false;
  if (exchange_.has_value() && !std::get<1>(*exchange_)) {
    halves = true;
  } else if (!exchange_.has_value() && s_.wave_size == std::optional<u32>(64) && x_.p.wave64) {
    halves = false;
  } else {
    fail("a wave sum of 16-bit floats on these waves");
  }
  bool every = false;
  if (halves) {
    every = all_lanes(cur_ir_);
  } else {
    const std::optional<std::vector<bool>> all = all_lane_blocks(x_.st);
    every = all.has_value() && at_or_false(*all, cur_ir_);
  }
  if (!every) {
    if (halves) {
      need(cur_ir_);
    }
    fail(kWhere);
  }
  usize c = cur_;
  const bitcode::Ty i32t = s_.t.i32;
  const V lane = s_.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, std::span<const V>{});
  V sum = x;
  for (u32 step = 0; step < (halves ? 5u : 6u); ++step) {
    const V bit = s_.m.i32_const(u32{1} << step);
    const V partner = s_.m.bin(c, Bin::Xor, lane, bit);
    const V theirs = read_lane(sum, partner);
    sum = add_halves(sum, theirs);
  }
  const V high = s_.m.i32_const(0xFFFF'0000);
  const V low = s_.m.i32_const(0xFFFF);
  const V zero = s_.m.i32_const(0);
  V first = read_lane(x, zero);
  first = s_.m.bin(c, Bin::And, first, high);
  sum = s_.m.bin(c, Bin::And, sum, low);
  const V mine = s_.m.bin(c, Bin::Or, first, sum);
  if (!halves) {
    return mine;
  }
  const auto [lo, hi] = exchange_halves(c, mine);
  c = cur_;
  V total = add_halves(lo, hi);
  total = s_.m.bin(c, Bin::And, total, low);
  const V first_lo = s_.m.bin(c, Bin::And, lo, high);
  return s_.m.bin(c, Bin::Or, first_lo, total);
}

}  // namespace larp::shader::emit::lower
