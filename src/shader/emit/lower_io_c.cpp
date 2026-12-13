// `impl Lower`, lower.rs 14313 to 15164: exports, the ends of blocks and the
// joins (`export`, `emit_indices`, `unnamed_row`, `exit`, `enter_loop`,
// `count_iteration`, `abort_block`, `edge`, `live_edges`, `fill_phis`,
// `fill_round`).
#include <algorithm>
#include <string>

#include "lower_impl.h"

namespace larp::shader::emit::lower {

namespace {

// The Rust's `Usage::Other(0)`.
[[nodiscard]] bool usage_zero(Usage u) { return static_cast<u8>(u) == 0; }

// `c >= o.col && c < o.col + o.cols`, the sum in 8 bits as the Rust's release build.
[[nodiscard]] bool holds_column(const container::SigElement& o, u8 c) {
  return c >= o.col && c < static_cast<u8>(o.col + o.cols);
}

}  // namespace

void Lower::export_(usize b, usize i) {
  trace::record_rule(trace::RuleId::LowerInterpExport);
  const auto found_export = exports_.find({b, i});
  if (found_export == exports_.end()) fail("an export I/O raising did not see");
  const io::Export& e = *found_export->second;
  if (e.compressed) fail("a compressed export");
  const std::optional<V> guard = this->guard(b, i);
  const bool mesh = s_.mesh.has_value();
  const usize c = cur_;
  if (guard && !mesh) {
    const V g = *guard;
    // Also a pixel's export before its last one under the EXEC of the last one: the
    // lanes outside that EXEC are discarded, which the last one does as well (killed
    // lanes that went on with their quad, `structure::live_quad_sources`,
    // get to them).
    const auto before_done = [&]() -> bool {
      for (usize k = i + 1; k < x_.p.blocks[b].insts.size(); ++k) {
        const auto d = exports_.find({b, k});
        if (d != exports_.end() && d->second->done && x_.st.guards[b][k] == x_.st.guards[b][i]) return true;
      }
      return false;
    };
    if (!(s_.pixel && (e.done || before_done()))) fail("a conditional export");
    const V t = s_.m.bool_const(true);
    const V kill = s_.m.bin(c, Bin::Xor, g, t);
    s_.op(c, "discard", Attr::NoUnwind, s_.t.void_, 82, {kill});
  }
  if (mesh && e.target.kind == io::Target::Primitive) {
    emit_indices(e, guard);
    return;
  }
  const auto param_row = [&](Usage usage, u8 row) -> std::optional<u8> {
    // The 2020 compiler leaves a mesh program's first entry zeroed
    // (usage "position"): its row is the one no other entry names.
    if (usage_zero(usage) && mesh) return unnamed_row();
    return row;
  };
  // (output element, channel) per exported channel; per-primitive
  // outputs are elements of `prims`.
  std::vector<std::tuple<usize, u8, ir::Value, std::optional<bool>>> stores;
  const bool primitive = e.target.kind == io::Target::PrimitiveParam;
  std::vector<container::SigElement>& outputs = primitive ? s_.prims : s_.outputs;
  const auto position = [&](const auto& pred_) -> std::optional<usize> {
    for (usize id = 0; id < outputs.size(); ++id) {
      if (pred_(outputs[id])) return id;
    }
    return std::nullopt;
  };
  const auto by_kind = [&](u8 kind) -> std::optional<usize> {
    return position([&](const container::SigElement& o) { return o.kind == kind; });
  };
  // 16-bit vertex outputs: the halves each dword carries, as (output
  // element, channel, high half) per channel.
  std::optional<std::pair<u8, std::pair<bool, std::optional<u8>>>> halves;
  if (e.target.kind == io::Target::Param) {
    if (const std::optional<u8> r = param_row(e.target.usage, e.target.row)) {
      if (const auto h = half_outputs_.find(*r); h != half_outputs_.end()) halves = std::pair{*r, h->second};
    }
  }
  if (halves) {
    const u8 row = halves->first;
    const bool pack2 = halves->second.first;
    // (the Rust walks its hash map here; `packed_layout` sorts the list)
    std::vector<std::pair<u8, std::optional<u8>>> packs;
    for (const auto& [r, h] : half_outputs_) {
      if (h.first) packs.emplace_back(r, h.second);
    }
    for (u8 ch = 0; ch < 4; ++ch) {
      const std::optional<ir::Value> value = e.values[ch];
      if (!value) continue;
      for (const bool high : {false, true}) {
        const u8 h = static_cast<u8>(2 * ch + (high ? 1 : 0));
        std::optional<std::pair<u8, u8>> src;
        if (pack2) {
          src = packed_half(outputs, packs, row, h);
        } else if (!high) {
          src = std::pair<u8, u8>{row, ch};
        }
        std::optional<usize> found;
        if (src) {
          const auto [r, col] = *src;
          found = position([&](const container::SigElement& o) {
            return o.row == std::optional<u32>(u32{r}) && holds_column(o, col);
          });
        }
        if (found) {
          const u8 col = static_cast<u8>(must(src, "found").second - outputs[*found].col);
          stores.emplace_back(*found, col, *value, std::optional<bool>(high));
        }
      }
    }
  }
  for (u8 ch = 0; ch < 4; ++ch) {
    const std::optional<ir::Value> value = e.values[ch];
    if (!value) continue;
    if (halves) break;
    std::optional<std::pair<usize, u8>> found;
    const auto with = [](std::optional<usize> id, u8 col) -> std::optional<std::pair<usize, u8>> {
      if (id) return std::pair<usize, u8>{*id, col};
      return std::nullopt;
    };
    switch (e.target.kind) {
      case io::Target::Color: {
        const u8 n = e.target.index;
        found = with(position([&](const container::SigElement& o) {
                       return o.kind == 16 && o.row == std::optional<u32>(u32{n});
                     }),
                     ch);
        break;
      }
      case io::Target::Depth:
        switch (ch) {
          case 0: {
            const std::optional<usize> a = by_kind(17);
            const std::optional<usize> b18 = by_kind(18);
            const std::optional<usize> b19 = by_kind(19);
            found = with(a ? a : (b18 ? b18 : b19), 0);
            break;
          }
          case 1:
            found = with(by_kind(20), 0);
            break;
          case 2:
            found = with(by_kind(14), 0);
            break;
          default:
            break;
        }
        break;
      case io::Target::Param:
      case io::Target::PrimitiveParam: {
        const std::optional<u8> row = param_row(e.target.usage, e.target.row);
        const std::optional<usize> id = position([&](const container::SigElement& o) {
          return row.has_value() && o.row == std::optional<u32>(u32{*row}) && holds_column(o, ch);
        });
        if (id) found = std::pair<usize, u8>{*id, static_cast<u8>(ch - outputs[*id].col)};
        break;
      }
      case io::Target::Null:
      case io::Target::Unread:
        break;
      case io::Target::Position: {
        const u8 n = e.target.index;
        if (n == 0) {
          found = with(by_kind(3), ch);
        } else if (n <= 2) {
          // shortcut: without the misc vector (point size, render
          // target or viewport index) pos1 and pos2 carry the clip
          // then cull distances, in semantic order.
          for (const container::SigElement& o : outputs) {
            if (o.kind == 4 || o.kind == 5) fail("render-target or viewport index exports");
          }
          std::vector<usize> dists;
          for (usize k = 0; k < outputs.size(); ++k) {
            if (outputs[k].kind == 6 || outputs[k].kind == 7) dists.push_back(k);
          }
          std::stable_sort(dists.begin(), dists.end(), [&](usize l, usize r) {
            return std::pair{outputs[l].kind, outputs[l].index} < std::pair{outputs[r].kind, outputs[r].index};
          });
          std::vector<std::pair<usize, u8>> flat;
          for (const usize k : dists) {
            for (u8 col = 0; col < outputs[k].cols; ++col) flat.emplace_back(k, col);
          }
          // Channels past the distances the signature declares are
          // ones the clipper does not enable (`PA_CL_VS_OUT_CNTL`).
          const usize k = usize{static_cast<u8>(n - 1)} * 4 + usize{ch};
          if (k < flat.size()) found = flat[k];
        } else {
          fail("clip, cull or point-size exports");
        }
        break;
      }
      case io::Target::Primitive:
        fail("a primitive export");
    }
    if (found) stores.emplace_back(found->first, found->second, *value, std::nullopt);
  }
  for (const auto& s : stores) {
    if (!std::get<3>(s).has_value() && outputs[std::get<0>(s)].half) {
      fail("a 16-bit output the stage data does not mark");
    }
  }
  // A mesh lane writes its own vertex or primitive, where it exports.
  std::optional<std::pair<usize, usize>> at;
  if (mesh) {
    const V flat = mesh_thread();
    u32 limit = 0;
    if (s_.mesh) limit = primitive ? s_.mesh->max_primitives : s_.mesh->max_vertices;
    const u32 threads = s_.threads ? (*s_.threads)[0] : 0xFFFF'FFFFu;
    std::optional<V> mesh_guard = guard;
    if (limit > 0 && threads > limit) {
      const V lim = s_.m.i32_const(limit);
      const V in_bounds = s_.m.cmp(cur_, pred::kIult, flat, lim);
      if (guard) {
        mesh_guard = s_.m.bin(cur_, Bin::And, *guard, in_bounds);
      } else {
        mesh_guard = in_bounds;
      }
    }
    at = begin_guarded(mesh_guard);
  }
  std::string_view name = "storeOutput";
  u32 opcode = 5;
  if (mesh && !primitive) {
    name = "storeVertexOutput", opcode = 171;
  } else if (mesh && primitive) {
    name = "storePrimitiveOutput", opcode = 172;
  }
  for (const auto& [id, col, value, half] : stores) {
    V x = i32_of(value);
    if (half) {
      // An f16 half, declared a 32-bit float on the host.
      const usize c = cur_;
      if (*half) {
        const V k16 = s_.m.i32_const(16);
        x = s_.m.bin(c, Bin::LShr, x, k16);
      }
      const bitcode::Ty f32t = s_.t.f32;
      const V f = s_.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, {x});
      x = as_int(f);
    }
    container::SigElement& el = outputs[id];
    el.usage = static_cast<u8>(el.usage | static_cast<u8>(1u << (col & 7)));
    const u8 comp = el.comp;
    std::string_view suffix = ".i32";
    if (comp == 9 && half) {
      suffix = ".f32";
      x = as_float(x);
    } else if (comp == 9) {
      suffix = ".f32";
      const auto f = floats_.find(value);
      x = f != floats_.end() ? f->second : as_float(x);
    }
    const V a0 = s_.m.i32_const(static_cast<u32>(id));
    const V a1 = s_.m.i32_const(0);
    const V a2 = s_.m.i8_const(col);
    std::vector<V> args{a0, a1, a2, x};
    if (mesh) args.push_back(mesh_thread());
    const bitcode::Ty void_ = s_.t.void_;
    std::string op_name(name);
    op_name += suffix;
    s_.op(cur_, op_name, Attr::NoUnwind, void_, opcode, args);
  }
  (void)end_guarded(at, {});
}

// Mesh: `exp prim` as the lane's primitive. Bit 31 culls it (all
// indices 0: no area).
void Lower::emit_indices(const io::Export& e, std::optional<V> guard) {
  trace::record_rule(trace::RuleId::LowerMesh);
  const ir::Value v = some_or(e.values[0], "a primitive export without its indices");
  const V x = i32_of(v);
  const V flat = mesh_thread();
  if (s_.mesh) {
    const u32 threads = s_.threads ? (*s_.threads)[0] : 0xFFFF'FFFFu;
    if (threads > s_.mesh->max_primitives) {
      const V p = s_.m.i32_const(s_.mesh->max_primitives);
      const V in_bounds = s_.m.cmp(cur_, pred::kIult, flat, p);
      if (guard) {
        guard = s_.m.bin(cur_, Bin::And, *guard, in_bounds);
      } else {
        guard = in_bounds;
      }
    }
  }
  const auto at = begin_guarded(guard);
  const usize c = cur_;
  const V z = s_.m.i32_const(0);
  V culled = s_.m.cmp(c, pred::kSlt, x, z);
  // A primitive that names a vertex past the declared count, or one
  // no lane writes (lane n writes vertex n alone), is culled too: the
  // host would read a vertex nothing set, at any position.
  std::optional<u32> written;
  if (s_.mesh) written = std::min(s_.mesh->max_vertices, s_.threads ? (*s_.threads)[0] : 0xFFFF'FFFFu);
  std::array<V, 3> indices{z, z, z};
  for (usize k = 0; k < 3; ++k) {
    const V shift = s_.m.i32_const(10 * static_cast<u32>(k));
    const V mask = s_.m.i32_const(emit::corner_index_mask());
    V idx = s_.m.bin(c, Bin::LShr, x, shift);
    idx = s_.m.bin(c, Bin::And, idx, mask);
    if (written) {
      const V n = s_.m.i32_const(*written);
      const V past = s_.m.cmp(c, pred::kIuge, idx, n);
      culled = s_.m.bin(c, Bin::Or, culled, past);
    }
    indices[k] = idx;
  }
  std::vector<V> args{flat};
  for (const V idx : indices) args.push_back(s_.m.select(c, culled, z, idx));
  const bitcode::Ty void_ = s_.t.void_;
  s_.op(c, "emitIndices", Attr::NoUnwind, void_, 169, args);
  (void)end_guarded(at, {});
}

// The per-vertex arbitrary row no mesh output entry names but one
// (the 2020 compiler's zeroed entry).
std::optional<u8> Lower::unnamed_row() {
  const auto* ms = std::get_if<MeshIo>(&x_.native.io);
  if (ms == nullptr) return std::nullopt;
  const auto named = [&](u32 r) -> bool {
    for (const VsOutput& o : ms->outputs) {
      if ((o.param & 0x80) == 0 && !usage_zero(o.usage) && u32{o.row} == r) return true;
    }
    return false;
  };
  std::set<u32> free;
  for (const container::SigElement& o : s_.outputs) {
    if (o.kind == 0 && o.row && !named(*o.row)) free.insert(*o.row);
  }
  if (free.size() != 1) return std::nullopt;
  const u32 r = *free.begin();
  if (r > 0xFF) return std::nullopt;
  return static_cast<u8>(r);
}

void Lower::exit(usize b) {
  const ir::Block& block = x_.p.blocks[b];
  const usize offset = block.insts.empty() ? block.offset : block.insts.back().machine.offset;
  const structure::LaneExit& lane_exit = x_.st.exits[b];
  Term term = Term::ret();
  switch (lane_exit.kind) {
    case structure::LaneExit::Jump: {
      const usize t = lane_exit.taken;
      if (counters_.contains(t) && rpo_[t] <= rpo_[b]) {
        const V ok = count_iteration(t, pred::kIult);
        const usize abort = abort_block();
        term = Term::cond_br(ok, must(block_[t], "reachable"), abort);
      } else {
        enter_loop(b, t, cur_);
        term = Term::br(must(block_[t], "reachable"));
      }
      break;
    }
    case structure::LaneExit::Branch: {
      const structure::Bool when = lane_exit.when;
      usize taken = lane_exit.taken;
      usize not_taken = lane_exit.not_taken;
      // A negated condition branches the other way round.
      V cond{};
      {
        const auto node = x_.st.bools.node(when);
        if (x_.st.wide.contains(b)) {
          cond = or_unsupported(offset, [&] { return wave_wide(b, when); });
        } else if (node && std::get<1>(*node) == structure::kTrue && std::get<2>(*node) == structure::kFalse) {
          const structure::Atom atom = std::get<0>(*node);
          cond = or_unsupported(offset, [&] { return this->atom(atom, cur_); });
          std::swap(taken, not_taken);
        } else {
          cond = or_unsupported(offset, [&] { return boolean(when, cur_); });
        }
      }
      // Behind a branch a stripped form left out, a wave with no lane left takes
      // the way out of the loop (`ir::ways`), whatever the branch tests. Only in
      // the loops of the region: one around the branch itself goes on.
      // (The branch whose region holds the loop, the innermost such around `b`: a
      // branch nested in the loop's body may hold the loop's test but not its
      // header, and a wave gone at the outer one is gone there too.)
      const std::optional<ir::Way> way = b < ways_.size() ? ways_[b] : std::nullopt;
      std::optional<usize> site;
      if (way) {
        // (the Rust's `max_by_key`: the last of the greatest)
        for (usize k = 0; k < left_.size(); ++k) {
          if (!(left_[k].region[b] && left_[k].region[way->header])) continue;
          if (rpo_[left_[k].block] == ~usize{0}) continue;
          if (!site || rpo_[left_[k].block] >= rpo_[left_[*site].block]) site = k;
        }
      }
      std::optional<Gone> g;
      if (site) g = or_unsupported(offset, [&] { return gone_site(*site); });
      // (a wave gone at an early-out ended there)
      if (g && !(!g->ended || (site && alone(*site)))) g = std::nullopt;
      if (way && site && g) {
        const usize k = *site;
        // Each lane that was out of EXEC at the branch goes that way on
        // its own where no one can tell (`alone`): a loop kept going by a
        // mask ("no lane has found its end yet") has no end for a lane in
        // no mask. Else the wave goes when it is gone.
        const bool alone = this->alone(k);
        // A way against the lane's own mask bit takes it into code whose
        // masks count it in from then on: only where nothing reads masks
        // but guards, and nothing follows the region.
        if (way->against && !(alone && left_[k].ends)) {
          throw unsupported(offset, "a loop a lane outside its masks cannot leave by them");
        }
        const V out = alone ? g->leaves : g->gone;
        // A scalar test: its SCC is then what sends the lane that way, for
        // whatever else reads it (the path conditions of the blocks behind
        // the branch say so of every lane that comes that way).
        if (const auto node = x_.st.bools.node(when); node && std::get<0>(*node).kind == structure::Atom::Uniform) {
          const ir::Value scc = std::get<0>(*node).value;
          const structure::Bool lo = std::get<1>(*node);
          const structure::Bool hi = std::get<2>(*node);
          const bool plain = (lo == structure::kFalse && hi == structure::kTrue) ||
                             (lo == structure::kTrue && hi == structure::kFalse);
          if (plain) {
            const auto def = def_block_.find(scc);
            if (def != def_block_.end() && def->second == b && !phi_at_.contains(scc)) {
              const auto val = vals_.find(scc);
              if (val != vals_.end() && val->second.kind == Val::Bit) {
                const V x = val->second.v;
                // (`when` is the atom, or its opposite; `taken` here is where
                // the lane goes when the lowered condition holds)
                const bool set = (hi == structure::kTrue) == (way->to == lane_exit.taken);
                const V forced = s_.m.bool_const(set);
                const V v = s_.m.select(cur_, out, forced, x);
                vals_[scc] = Val::bit(v);
              }
            }
          }
        }
        if (way->to == taken) {
          cond = s_.m.bin(cur_, Bin::Or, cond, out);
        } else {
          const V t = s_.m.bool_const(true);
          const V stay = s_.m.bin(cur_, Bin::Xor, out, t);
          cond = s_.m.bin(cur_, Bin::And, cond, stay);
        }
      }
      // A back edge is taken only below the iteration limit.
      const auto back = [&](usize to) -> bool { return counters_.contains(to) && rpo_[to] <= rpo_[b]; };
      // (No `xor` of a compare: a loop exit testing one hung the
      // AMD driver.)
      if (back(taken)) {
        const V ok = count_iteration(taken, pred::kIult);
        cond = s_.m.bin(cur_, Bin::And, cond, ok);
      } else if (back(not_taken)) {
        const V stop = count_iteration(not_taken, pred::kIuge);
        cond = s_.m.bin(cur_, Bin::Or, cond, stop);
      }
      // Critical edges get a block of their own, so loops have
      // dedicated exits and preheaders as DXC emits them.
      const usize t = edge(b, taken);
      const usize f = edge(b, not_taken);
      const std::array<std::pair<usize, usize>, 2> both{{{taken, t}, {not_taken, f}}};
      for (const auto& [to, via] : both) {
        if (!back(to)) {
          // From an edge block, or from here.
          const usize from = std::optional<usize>(via) == block_[to] ? cur_ : via;
          enter_loop(b, to, from);
        }
      }
      term = Term::cond_br(cond, t, f);
      break;
    }
    case structure::LaneExit::End: {
      if (s_.pixel && !exported_[b] && !has_done_export(b)) {
        // A lane leaving without its final export was killed.
        const V t = s_.m.bool_const(true);
        s_.op(cur_, "discard", Attr::NoUnwind, s_.t.void_, 82, {t});
      }
      term = Term::ret();
      break;
    }
    case structure::LaneExit::Indirect:
      throw unsupported(offset, "an indirect jump");
  }
  if (emit::loop_report()) {
    // (a back edge with the loop report ends in a later block: `count_iteration`)
    tail_[b] = cur_;
  }
  s_.m.terminate(cur_, term);
}

// A forward edge into loop header `to` (from DXIL block `via`) starts
// its count at 0.
void Lower::enter_loop(usize /*from*/, usize to, usize via) {
  if (const auto counter = counters_.find(to); counter != counters_.end()) {
    const V z = s_.m.i32_const(0);
    counter->second.second.emplace_back(z, via);
  }
}

// A back edge to header `to` (a back edge keeps its block, no
// critical-edge block): the count goes up; the result compares it with
// kLoopLimit by `p` (below: go on; at or above: stop).
V Lower::count_iteration(usize to, u8 p) {
  const usize c = cur_;
  const auto counter = counters_.find(to);
  if (counter == counters_.end()) panic("no counter for the header");
  const V phi = counter->second.first;
  const V one = s_.m.i32_const(1);
  const V next = s_.m.bin(c, Bin::Add, phi, one);
  // Per stage unless the switch names one: a loop that never meets its
  // exit (a count read from a buffer the host has not got yet, say)
  // runs to the limit in every lane. A million iterations a pixel
  // hung the GPU for seconds a draw until Windows reset it
  // (PS_Textured_Eight).
  // shortcut: a pixel loop past 128 iterations, a vertex or mesh loop
  // past 256 or a compute loop past 4,096 is cut short. (They were
  // 1,024, 4,096 and 65,536: the opening cutscene then lost the card
  // 14-25 frames in, in a minimap or shadow mesh draw; with every
  // loop cut at 64 it ran 90 frames. Raise them again once shaders
  // stop reading data that is not there yet.)
  u32 limit_value = emit::loop_limit();
  if (limit_value == kLoopLimit) {
    if (s_.pixel) {
      limit_value = 1u << 7;
    } else if (s_.mesh.has_value() || !s_.threads.has_value()) {
      limit_value = 1u << 8;
    } else {
      limit_value = 1u << 12;
    }
  }
  const V limit = s_.m.i32_const(limit_value);
  const V over = s_.m.cmp(c, p, next, limit);
  if (emit::loop_report()) {
    // The loop report: the lanes the limit stops here say which
    // program and loop, in a block only they run. The back edge
    // then leaves from the block after it (`cur_`).
    const V stop = p == pred::kIuge ? over : s_.m.cmp(c, pred::kIuge, next, limit);
    const auto at = begin_guarded(stop);
    const u32 offset = static_cast<u32>(x_.p.blocks[to].offset);
    s_.report_loop(cur_, by_hash::current_hash(), offset);
    (void)end_guarded(at, {});
  }
  const auto again = counters_.find(to);
  if (again == counters_.end()) panic("header");
  again->second.second.emplace_back(next, cur_);
  return over;
}

// The block a lane stopped by kLoopLimit leaves through.
usize Lower::abort_block() {
  if (abort_) return *abort_;
  const usize a = s_.m.new_block();
  if (s_.pixel) {
    const V t = s_.m.bool_const(true);
    s_.op(a, "discard", Attr::NoUnwind, s_.t.void_, 82, {t});
  }
  s_.m.terminate(a, Term::ret());
  abort_ = a;
  return a;
}

// The DXIL block a branch from IR block `from` to `to` goes to.
usize Lower::edge(usize from, usize to) {
  const usize target = must(block_[to], "reachable");
  usize preds = 0;
  for (const usize q : x_.p.blocks[to].preds) {
    if (block_[q].has_value()) ++preds;
  }
  // Back edges stay as they are: the exiting block is the latch.
  if (preds < 2 || rpo_[to] <= rpo_[from]) return target;
  const usize e = s_.m.new_block();
  s_.m.terminate(e, Term::br(target));
  edges_[{from, to}] = e;
  return e;
}

// The incoming edges (phi, predecessor index) over which a join's value can reach a
// read. A join that only another read join consumes is read too (else a value with no
// DXIL form reaching a read through two joins would become zero), but only over edges
// a lane can take on its way there: each step back adds the branch a lane took on that
// edge, and a contradiction (a lane that skipped an arm is not one that ran it) leaves
// the edge dead. A back edge forgets the branches (the loop redefines their
// conditions); so does a loop's exit, taken at the iteration limit too. A branch the
// whole wave takes together (`wide`), and the way out a wave with no lane left takes
// behind a branch a stripped form left out (`exit`), say nothing of the lane's
// own condition. Fewer conditions are weaker, so keeping only the last few stays sound.
// (Between a join and the edge into the join that reads it, a lane crosses no back edge
// of a loop holding the first join, whose value dominates that edge, so a condition
// names the same values on both edges; the control flow is reducible.) An edge the
// program's own rules name for the join's register (`by_hash::Unread`) is dead.
std::set<std::pair<ir::Value, usize>> Lower::live_edges() {
  using Known = std::pair<structure::Bool, bool>;
  const ir::Program& p = x_.p;
  const structure::Structured& st = x_.st;
  // HASH-ORDER: 14895. The Rust fills `work` walking its hash set of read joins, so the
  // order the walks are made in differs from run to run there; here it is the values' order.
  // The result is a set, and a walk `Walked` leaves out knows more than one made before.
  std::vector<std::pair<ir::Value, std::vector<Known>>> work;
  for (const ir::Value v : read_phis_) work.emplace_back(v, std::vector<Known>{});
  std::set<std::pair<ir::Value, usize>> live;
  Walked<Known> walked;
  while (!work.empty()) {
    const auto [v, known] = std::move(work.back());
    work.pop_back();
    const auto at = phi_at_.find(v);
    if (at == phi_at_.end()) continue;
    const auto [b, i] = at->second;
    // Known of fewer lanes than before: nothing new is live.
    if (!walked.first(v, known)) continue;
    const ir::Block& block = p.blocks[b];
    for (usize n = 0; n < block.preds.size(); ++n) {
      const usize q = block.preds[n];
      if (!tail_[q].has_value()) continue;
      const usize join = block.offset;
      const usize from = p.blocks[q].offset;
      const ir::Reg reg = block.phis[i].reg;
      bool unread = false;
      for (const by_hash::Unread& u : rules_.unread) {
        if (u.join == join && u.from == from && std::find(u.regs.begin(), u.regs.end(), reg) != u.regs.end()) {
          unread = true;
          break;
        }
      }
      if (unread) continue;
      std::vector<Known> k;
      const bool way = q < ways_.size() && ways_[q].has_value() && ways_[q]->to == b;
      const structure::LaneExit& ex = st.exits[q];
      // Forward edges out of a block that is no loop's latch.
      if (ex.kind == structure::LaneExit::Branch && ex.taken != ex.not_taken && rpo_[ex.taken] > rpo_[q] &&
          rpo_[ex.not_taken] > rpo_[q] && !st.wide.contains(q) && !way) {
        k = known;
        k.emplace_back(ex.when, ex.taken == b);
        if (k.size() > kMaxKnown) k.erase(k.begin(), k.begin() + static_cast<std::ptrdiff_t>(k.size() - kMaxKnown));
        if (!st.bools.meet(k)) continue;
      } else if (rpo_[q] < rpo_[b]) {
        k = known;
      }
      live.insert({v, n});
      const ir::Value arg = block.phis[i].args[n];
      if (phi_at_.contains(arg)) work.emplace_back(arg, std::move(k));
    }
  }
  return live;
}

void detail::limit_join_retries(const ir::Program& p, std::vector<std::pair<ir::Value, Why>>& entries,
                                const Readers* readers) {
  if (entries.size() < 2) return;
  if (!readers) {
    const Readers index = Readers::from_program(p);
    return limit_join_retries(p, entries, &index);
  }
  // A rejected join is still numeric during this pass. On the next pass
  // its missing value can change the first failure of a downstream join.
  // Include instruction results and loop edges, visiting each value once.
  ir::ValueSet rejected, seen;
  std::vector<ir::Value> work;
  for (const auto& entry : entries) {
    rejected.insert(entry.first);
    work.push_back(entry.first);
  }
  const auto follow = [&](ir::Value value) {
    if (seen.insert(value).second) work.push_back(value);
  };
  for (usize i = 0; i < work.size(); ++i) {
    const ir::Value v = work[i];
    if (const auto it = readers->phis.find(v); it != readers->phis.end()) {
      for (const ir::Value next : it->second) {
        if (rejected.contains(next)) {
          entries.resize(1);
          return;
        }
        follow(next);
      }
    }
    if (const auto it = readers->insts.find(v); it != readers->insts.end()) {
      for (const auto& [block, inst] : it->second) {
        for (const auto& write : p.blocks[block].insts[inst].writes) follow(write.second);
      }
    }
  }
}

void Lower::fill_phis() {
  // What an edge brings to a join of one kind may ask for a join of another (a mask
  // joined with numbers comes as its ballot, which asks for the mask's own join), so
  // rounds until none is left without its edges.
  std::vector<std::tuple<ir::Value, usize, Why>> zeroed;
  std::optional<usize> marked;
  for (;;) {
    fill_round(zeroed, marked);
    if (pending_masks_.empty() && made_phis_.empty() && data_phis_.empty() && free_phis_.empty()) break;
  }
  // A join first read while the joins were filled (a mask's ballot, an SCC test): an
  // edge taken for dead may be live.
  if (!zeroed.empty() && marked && *marked != read_phis_.size()) {
    const std::set<std::pair<ir::Value, usize>> live = live_edges();
    for (const auto& z : zeroed) {
      if (live.contains({std::get<0>(z), std::get<1>(z)})) throw Stop::retry(std::get<0>(z), std::get<2>(z));
    }
  }
  // (the Rust walks its hash map here; a join's edges are set whatever the order)
  auto counters = std::move(counters_);
  counters_.clear();
  for (auto& [header, counter] : counters) s_.m.set_phi(counter.first, std::move(counter.second));
}

// One round of `fill_phis`: the joins made so far get their edges. `zeroed`
// gathers the edges taken for dead (join, edge, what the value lacked), `marked` the
// number of read joins when the first round judged them.
void Lower::fill_round(std::vector<std::tuple<ir::Value, usize, Why>>& zeroed, std::optional<usize>& marked) {
  const ir::Program& p = x_.p;
  // Lane-mask joins first (what an edge brings may ask for more joins,
  // of masks and of numbers): each edge's mask as the structure
  // tracked it, a constant or a scalar-built one included.
  const structure::Structured& st = x_.st;
  while (!pending_masks_.empty()) {
    const auto [v, b, i] = pending_masks_.back();
    pending_masks_.pop_back();
    const ir::Phi& phi = p.blocks[b].phis[i];
    const usize offset = p.blocks[b].offset;
    const auto masks = st.phi_masks.find(phi.value);
    if (masks == st.phi_masks.end()) throw unsupported(offset, "a lane-mask join of an untracked mask");
    const std::vector<structure::Bool>& args = masks->second;
    std::vector<std::pair<V, usize>> incoming;
    for (usize n = 0; n < p.blocks[b].preds.size(); ++n) {
      const usize q = p.blocks[b].preds[n];
      if (!tail_[q]) continue;
      usize qb = *tail_[q];
      if (const auto e = edges_.find({q, b}); e != edges_.end()) qb = e->second;
      const structure::Bool arg = args[n];
      V x = or_unsupported(offset, [&] { return boolean(arg, qb); });
      // EXEC as a region hands it on behind a branch a stripped form left out:
      // without the lanes that were out of EXEC at the branch (it holds none of
      // them on the console, `settle_left`; here such a lane may have come by a
      // way the mask's path conditions do not describe).
      if (phi.reg.is_s() && (phi.reg.n() == ir::kExec || phi.reg.n() == ir::kExec + 1) && inner_[q] &&
          !left_[*inner_[q]].region[b]) {
        if (const std::optional<Gone> g = or_unsupported(offset, [&] { return gone(q); })) {
          x = s_.m.bin(qb, Bin::And, x, g->stays);
        }
      }
      incoming.emplace_back(x, qb);
    }
    s_.m.set_phi(v, std::move(incoming));
  }
  {
    auto made_phis = std::move(made_phis_);
    made_phis_.clear();
    for (const auto& [m, b, i] : made_phis) {
      const ir::Phi& phi = p.blocks[b].phis[i];
      std::vector<std::pair<V, usize>> incoming;
      for (usize n = 0; n < p.blocks[b].preds.size(); ++n) {
        const usize q = p.blocks[b].preds[n];
        if (!tail_[q]) continue;
        usize qb = *tail_[q];
        if (const auto e = edges_.find({q, b}); e != edges_.end()) qb = e->second;
        const auto x = made_.find(phi.args[n]);
        if (x == made_.end()) {
          throw unsupported(p.blocks[b].offset, "a join of values made of scalars without a number");
        }
        incoming.emplace_back(x->second, qb);
      }
      s_.m.set_phi(m, std::move(incoming));
    }
  }
  // Keep the first round's read count even if this round has no data
  // joins. Only the data joins below consume the live edges.
  if (!marked) marked = read_phis_.size();
  if (!data_phis_.empty()) {
    const std::set<std::pair<ir::Value, usize>> live = live_edges();
    auto data_phis = std::move(data_phis_);
    data_phis_.clear();
    // Resolve independent failures together. Dependent joins can still
    // trigger a later pass. Never finish a module with an incomplete phi.
    JoinRetries retries;
    detail::RetryWindow window{read_phis_.size()};
    for (const auto& [v, b, i] : data_phis) try {
      const ir::Phi& phi = p.blocks[b].phis[i];
      const bool bit = phi.reg.is_scc();
      // A join of numbers with dead registers (`dead`): the paths that bring those
      // never read the result, so they bring zero. Not for a join that is itself a
      // lane mask (a ballot gives that one as data).
      bool numbers = !bit && !st.masks.contains(phi.value) && !st.highs.contains(phi.value);
      if (numbers) {
        numbers = false;
        for (const ir::Value a : phi.args) {
          const auto val = vals_.find(a);
          if (val != vals_.end() && val->second.kind == Val::I32) {
            numbers = true;
            break;
          }
        }
      }
      std::vector<std::pair<V, usize>> incoming;
      for (usize n = 0; n < p.blocks[b].preds.size(); ++n) {
        const usize q = p.blocks[b].preds[n];
        if (!tail_[q]) continue;
        usize qb = *tail_[q];
        if (const auto e = edges_.find({q, b}); e != edges_.end()) qb = e->second;
        const ir::Value arg = phi.args[n];
        const bool read = live.contains({phi.value, n});
        if (read && !vals_.contains(arg)) {
          // (`let _ =`: what it finds or fails on is not looked at)
          (void)attempt([&] { return lazy_barycentric(arg); });
          // A root parameter nothing read before the join (user
          // data is loaded on first use, in the entry block).
          if (!vals_.contains(arg)) {
            if (const auto param = params_.find(arg); param != params_.end()) {
              const Val val = user(param->second.first, param->second.second);
              vals_[arg] = val;
            }
          }
        }
        std::optional<Val> val;
        if (const auto found = vals_.find(arg); found != vals_.end()) val = found->second;
        const bool lacks = !val || val->kind == Val::Missing;
        V x{};
        if (val && ((val->kind == Val::I32 && !bit) || (val->kind == Val::Bit && bit))) {
          x = val->v;
        } else if (lacks && !bit && numbers && [&] {
                     std::vector<ir::Value> seen;
                     return dead(arg, seen);
                   }()) {
          x = s_.m.i32_const(0);
        } else if (lacks && !bit && read && mask_data_ == MaskData::Console &&
                   (st.masks.contains(arg) || st.highs.contains(arg))) {
          // A lane mask joined with numbers (a traversal that keeps its lanes' masks on
          // a stack with its node numbers): the mask comes as the number it is, the
          // ballot of its lanes where it is written.
          const auto r = attempt([&] { return mask_dword(arg); });
          if (!r) throw Stop::retry(phi.value, r.error());
          x = *r;
        } else if (lacks && bit && read && mask_data_ == MaskData::Console && st.scc_some.contains(arg)) {
          // SCC of a mask operation ("some lane is left") joined with a scalar test:
          // the compiler branches around code that sets SCC and tests SCC after it,
          // the skip bringing "no lane" along. As data it is "some lane of the wave
          // has the bit" - right only if the wave took that skip together, as the
          // console does: a lane that skipped alone would bring "some lane" where the
          // console has the skipped code's SCC. So the branch must be one the wave
          // takes together; else its region is named for `emit`'s retry to widen it.
          bool per_lane = !st.wide.contains(q) && st.exits[q].kind == structure::LaneExit::Branch;
          if (per_lane) {
            bool all_uniform = true;
            for (const structure::Atom& a : st.bools.support(st.exits[q].when)) {
              if (a.kind != structure::Atom::Uniform) {
                all_uniform = false;
                break;
              }
            }
            per_lane = !all_uniform;
          }
          if (per_lane) {
            for (const usize other : p.blocks[b].preds) {
              if (other != q) need(other);
            }
            throw Stop::retry(phi.value, kLaneMask);
          }
          const auto r = attempt([&] { return scc_some(arg); });
          if (!r) throw Stop::retry(phi.value, r.error());
          x = *r;
        } else if (val && val->kind == Val::Bit && !bit && read) {
          throw Stop::retry(phi.value, "an SCC joined with SGPR values");
        } else if (val && val->kind == Val::Missing && read) {
          throw Stop::retry(phi.value, val->why);
        } else if (read) {
          throw Stop::retry(phi.value, "a join of mismatched values");
        } else {
          Why why = "a join of mismatched values";
          if (val && val->kind == Val::Missing) {
            why = val->why;
          } else if (val && val->kind == Val::Bit && !bit) {
            why = "an SCC joined with SGPR values";
          }
          zeroed.emplace_back(phi.value, n, why);
          x = bit ? s_.m.bool_const(false) : s_.m.i32_const(0);
        }
        incoming.emplace_back(x, qb);
      }
      s_.m.set_phi(v, std::move(incoming));
    } catch (const Stop& stop) {
      if (!(emit::shader_opt() & kOptJoined)) throw;
      if (stop.kind != Stop::Retry) {
        if (retries.entries.empty()) throw;
        window.stopped = true;
        break;
      }
      if (retries.entries.empty()) window.sites = detail::switches.needs.size();
      retries.entries.emplace_back(stop.v, stop.why);
    }
    if (!retries.entries.empty()) {
      // A new read can stale the live-edge snapshot. On a later Ask/Fail or
      // a change to the driver's widening hints, revisit the rest in order.
      if (!window.stable(detail::switches.needs, read_phis_.size())) {
        const auto& [value, why] = retries.entries.front();
        throw Stop::retry(value, why);
      }
      detail::limit_join_retries(p, retries.entries, &readers_);
      throw retries;
    }
  }
  {
    auto free_phis = std::move(free_phis_);
    free_phis_.clear();
    for (const auto& [v, b, i] : free_phis) {
      const ir::Phi& phi = p.blocks[b].phis[i];
      std::vector<std::pair<V, usize>> incoming;
      for (usize n = 0; n < p.blocks[b].preds.size(); ++n) {
        const usize q = p.blocks[b].preds[n];
        if (!tail_[q]) continue;
        usize qb = *tail_[q];
        if (const auto e = edges_.find({q, b}); e != edges_.end()) qb = e->second;
        const auto x = free_.find(phi.args[n]);
        if (x == free_.end()) {
          throw unsupported(p.blocks[b].offset, "a join of values made of scalars that did not lower");
        }
        incoming.emplace_back(x->second, qb);
      }
      s_.m.set_phi(v, std::move(incoming));
    }
  }
}

}  // namespace larp::shader::emit::lower
