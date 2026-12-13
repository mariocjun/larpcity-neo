// `impl Lower` of emit/lower.rs, lines 8187 to 9061: scalar memory loads (`smem`), descriptors
// read as data, loads from the code's tables, and buffer formats converted as the hardware does.
#include <algorithm>
#include <bit>

#include "lower_impl.h"

namespace larp::shader::emit::lower {

namespace {

// The dwords of `s_load_dword*` / `s_buffer_load_dword*` by the name's ending (none: no such form).
[[nodiscard]] std::optional<u32> load_count(std::string_view rest) {
  if (rest.empty()) return 1;
  if (rest == "x2") return 2;
  if (rest == "x4") return 4;
  if (rest == "x8") return 8;
  if (rest == "x16") return 16;
  return std::nullopt;
}

[[nodiscard]] bool null_scalar(const gfx10::Operand& op) {
  return op.kind == gfx10::Operand::Scalar && op.code == gfx10::kNull;
}

}  // namespace

// Count scalar dwords, including repeated loads at the same offset. The map
// order breaks ties deterministically. A fixed read outside a single CBV
// disqualifies the place, even if its other reads would fit.
void Lower::rank_table_cbvs(u32 limit) {
  using Place = std::pair<u8, u32>;
  std::map<Place, u32> reads;
  std::set<Place> outside;
  for (const auto& [key, source] : descriptors_) {
    if (key.second || source->kind != resource::Source::Loaded ||
        std::ranges::find(x_.res.waterfall.loads, source->load) != x_.res.waterfall.loads.end()) continue;
    const auto [block, index] = key.first;
    const auto& inst = x_.p.blocks[block].insts[index];
    const auto* fields = std::get_if<gfx10::fields::Smem>(&inst.fields);
    if (!fields || !inst.name().starts_with("s_buffer_load_dword")) continue;
    // A computed view can require 64 KiB of padding and a barrier per
    // binding. Prefer fixed rows and leave computed reads on the SRV.
    if (x_.options.fixed_cbv && !null_scalar(fields->soffset)) continue;
    const auto place = table_place(*source);
    if (!place) continue;
    const auto* used = used_kind(*source);
    if (used && used->kind != ResourceType::Cbv) continue;
    const u32 count = load_count(inst.name().substr(19)).value_or(0);
    if (null_scalar(fields->soffset) && static_cast<u32>(fields->offset) > resource::kTableCbvBytes - 4 * count)
      outside.insert(*place);
    if (count) reads[*place] += count;
  }
  for (const auto& [place, count] : reads)
    if (!outside.contains(place)) ranked_cbvs_.push_back(place);
  std::stable_sort(ranked_cbvs_.begin(), ranked_cbvs_.end(),
                   [&](Place a, Place b) { return reads.at(a) > reads.at(b); });
  if (ranked_cbvs_.size() > limit) ranked_cbvs_.resize(limit);
}

// Number only views actually emitted, in first-use order. Table descriptors
// selected by a lane must still go through the heap.
std::optional<std::pair<V, V>> Lower::table_cbv(const resource::Source& src, std::optional<u32> end) {
  if (x_.options.fixed_cbv && !end) return std::nullopt;
  if (ranked_cbvs_.empty() || src.kind != resource::Source::Loaded ||
      std::ranges::find(x_.res.waterfall.loads, src.load) != x_.res.waterfall.loads.end()) return std::nullopt;
  const auto place = table_place(src);
  if (!place || std::ranges::find(ranked_cbvs_, *place) == ranked_cbvs_.end()) return std::nullopt;
  u8 k = 0;
  while (k < table_cbvs_.size() &&
         (table_cbvs_[k].slot != place->first || table_cbvs_[k].dword != place->second)) ++k;
  if (k == table_cbvs_.size()) table_cbvs_.push_back({place->first, place->second});
  auto& view = table_cbvs_[k];
  if (end) view.end = std::max(view.end, *end);
  else ++view.computed;
  note_constants(src, end);
  const V bias = host_word(static_cast<RootType>(resource::kUserTableBias + k), view.slot, view.dword);
  return std::pair{s_.root_cbv_handle(k, true), bias};
}

void Lower::smem(const ir::Inst& inst, resource::Site site) {
  trace::record_rule(trace::RuleId::LowerSmem);
  const auto* fields = std::get_if<gfx10::fields::Smem>(&inst.fields);
  if (fields == nullptr) panic("unreachable");
  const std::optional<gfx10::Operand>& data = fields->data;
  const gfx10::Operand& soffset = fields->soffset;
  const std::string_view name = inst.name();
  if (const auto a = scalar_.find(site); a != scalar_.end() && a->second.param == resource::kCode) {
    const resource::Address address = a->second;
    code_smem(inst, address);
    return;
  }
  if (const auto a = scalar_.find(site); a != scalar_.end() && a->second.param == resource::kMemory) {
    memory_smem(inst);
    return;
  }
  if (!name.starts_with("s_buffer_load_dword")) {
    descriptor_data(inst, site);
    return;
  }
  const std::string_view rest = name.substr(19);
  const u32 count = some_or(load_count(rest), "a scalar buffer load");
  if (!data || data->kind != gfx10::Operand::Scalar) {
    fail("a scalar buffer load");
  }
  const u8 code = data->code;
  const auto found = descriptors_.find({site, false});
  if (found == descriptors_.end()) fail("an untracked descriptor");
  const resource::Source& src = *found->second;
  const UsedResource* kind = used_kind(src);
  const usize c = cur_;
  const auto [base, extra] = built_offset(src);
  const i32 offset = static_cast<i32>(static_cast<u32>(fields->offset) + base);
  V addr = s_.m.i32_const(static_cast<u32>(offset));
  if (extra) {
    addr = s_.m.bin(c, Bin::Add, addr, *extra);
  }
  if (!null_scalar(soffset)) {
    const V so = operand(inst, soffset);
    addr = s_.m.bin(c, Bin::Add, addr, so);
  }
  if (src.kind == resource::Source::Built && src.address.param == resource::kCode) {
    // A descriptor built around a table in the code.
    for (u32 k = 0; k < count; ++k) {
      const V off = s_.m.i32_const(4 * k);
      const V a = s_.m.bin(c, Bin::Add, addr, off);
      const V x = code_dword(a);
      write(inst, ir::Reg::s(static_cast<u8>(code + static_cast<u8>(k))), x, std::nullopt);
    }
    return;
  }
  // A buffer the program picks from the view heap by an index it
  // computes (`ResourceHeap`) has no used-resource entry, and the
  // heap holds a buffer view there, not a constant buffer: read as
  // raw bytes, as a table's SRV is below. Read as a constant buffer
  // (the host's validation: "Descriptor Type in Heap: SRV, Register
  // Type: CBV", heap index 17) the loads gave nothing:
  // the title's meshlet culling (BatchCullMeshlets,
  // BatchCullPreSkinnedMeshlets, BatchCullBatchCSMeshlets) reads its
  // batch records, mesh headers and instance transforms this way, so
  // it passed no meshlet and every indirect mesh draw ran empty.
  // The host's table of strides by heap slot tells a buffer view
  // (not 0) from anything else, which is still read as a constant
  // buffer; only the load that fits the slot runs.
  // The largest heap bias is kConstantsReach. Ordinary raw views
  // begin at most 15 bytes early. A fixed aligned span below this
  // ceiling never wraps or reaches the per-load address clamp.
  // Dynamic and negative offsets still need independent checks.
  constexpr u32 room = static_cast<u32>(0x7fff'ffc0u - shader::kConstantsReach);
  const bool wide = x_.options.wide_smem && !extra && null_scalar(soffset) &&
                    (static_cast<u32>(offset) & 3u) == 0 &&
                    static_cast<u32>(offset) <= room - 4 * (count - 1);
  const auto read_words = [&](V h, const auto& put) {
    const std::optional<V> shift = view_shift(src);
    const usize b = cur_;
    for (u32 k = 0; k < count;) {
      const u32 n = wide ? std::min(4u, count - k) : 1u;
      const V off = s_.m.i32_const(4 * k);
      V a = s_.m.bin(b, Bin::Add, addr, off);
      if (shift) a = wide ? s_.m.bin(b, Bin::Add, a, *shift) : shifted(a, *shift);
      const V mask = s_.m.i8_const(static_cast<u8>((1u << n) - 1u));
      const V u = s_.m.undef(s_.t.i32);
      const V al = s_.m.i32_const(4);
      const V r = s_.op(b, "rawBufferLoad.f32", Attr::ReadOnly, s_.t.res_ret, 139, {h, a, u, mask, al});
      for (u32 j = 0; j < n; ++j) {
        const V value = s_.m.extract(b, r, j);
        if (!wide && count > 1 && shift && (emit::shader_opt() & kOptDynamicSmem))
          s_.m.note_smem(addr, k, r, value);
        put(k + j, as_int(value));
      }
      k += n;
    }
  };
  std::optional<V> picked;
  if (kind == nullptr) picked = slot_stride(src);
  if (picked) {
    const V stride = *picked;
    const V zero = s_.m.i32_const(0);
    const V is_buffer = s_.m.cmp(cur_, pred::kNe, stride, zero);
    auto at = begin_guarded(is_buffer);
    V h = handle(site, src, false, {11, 0});
    std::vector<std::pair<V, V>> raw;
    read_words(h, [&](u32, V x) { raw.emplace_back(x, zero); });
    const std::vector<V> raw_out = end_guarded(at, raw);
    const V other = s_.m.cmp(cur_, pred::kEq, stride, zero);
    at = begin_guarded(other);
    h = handle(site, src, false, {13, 0x1'0000});
    std::vector<std::pair<V, V>> both;
    for (usize k = 0; k < raw_out.size(); ++k) {
      const V r = raw_out[k];
      const usize b = cur_;
      const V off = s_.m.i32_const(4 * static_cast<u32>(k));
      const V a = s_.m.bin(b, Bin::Add, addr, off);
      const V x = cbuffer_dword(h, a);
      both.emplace_back(x, r);
    }
    const std::vector<V> both_out = end_guarded(at, both);
    for (usize k = 0; k < both_out.size(); ++k) {
      write(inst, ir::Reg::s(static_cast<u8>(code + static_cast<u8>(k))), both_out[k], std::nullopt);
    }
    return;
  }
  if (kind != nullptr && kind->kind == ResourceType::Srv) {
    const V h = handle(site, src, false, {11, 0});
    read_words(h, [&](u32 k, V x) {
      write(inst, ir::Reg::s(static_cast<u8>(code + static_cast<u8>(k))), x, std::nullopt);
    });
    return;
  }
  std::optional<u32> constant;
  if (addr.kind == V::Const && null_scalar(soffset) && !extra) {
    constant = static_cast<u32>(offset);
  }
  // A table's constant view: its bytes where they lie
  // (`table_constants`).
  std::optional<u32> end;
  if (constant) {
    const u32 sum = *constant + 4 * count;
    end = sum < *constant ? 0xFFFF'FFFFu : sum;
  }
  const auto cbv = table_cbv(src, end);
  if (const auto tc = cbv ? cbv : table_constants(src)) {
    const auto [h, at] = *tc;
    if (!cbv) note_constants(src, end);
    if ((emit::shader_opt() & kOptPages) && x_.options.table_bounds && !cbv && (count == 8 || count == 16) &&
        constant && *constant % 16 == 0 && end && *end <= constant_pages::kStep &&
        src.kind == resource::Source::Loaded && table_place(src) &&
        std::ranges::find(x_.res.waterfall.loads, src.load) == x_.res.waterfall.loads.end()) {
      // Top byte combines the heap flag, page tag and six unused bits.
      static_assert(constant_pages::kRows == (1u << 11) && constant_pages::kCount == (1u << 13));
      const V entry = heap_index(src.load, src.first, false);
      const auto k32 = [&](u32 v) { return s_.m.i32_const(v); };
      const V tag = s_.m.bin(c, Bin::LShr, entry, k32(24));
      const V tagged = s_.m.cmp(c, pred::kEq, tag, k32(0xc0));
      const usize fast = s_.m.new_block();
      const usize slow = s_.m.new_block();
      const usize join = s_.m.new_block();
      s_.m.terminate(c, Term::cond_br(tagged, fast, slow));
      const V page = s_.m.bin(fast, Bin::And, s_.m.bin(fast, Bin::LShr, entry, k32(11)), k32(constant_pages::kCount - 1));
      const V index = s_.m.bin(fast, Bin::Add, page, k32(shader::heap_view_slot() + constant_pages::kFirst));
      const V bias = s_.m.bin(fast, Bin::And, entry, k32(constant_pages::kRows - 1));
      const V page_handle = s_.heap_handle(fast, index, false, false, {13, constant_pages::kWidth});
      std::array<V, 16> cached{}, raw_values{};
      for (u32 k = 0; k < count; k += 4) {
        const u32 row = (*constant >> 4) + k / 4;
        const V ri = s_.m.bin(fast, Bin::Add, bias, k32(row));
        const V cb = s_.op(fast, "cbufferLoadLegacy.i32", Attr::ReadOnly, s_.t.cbuf_ret, 59, {page_handle, ri});
        const V raw = s_.table_row(slow, h, at, row);
        for (u32 j = 0; j < 4; ++j) {
          cached[k + j] = s_.m.extract(fast, cb, j);
          const V f = s_.m.extract(slow, raw, j);
          raw_values[k + j] = s_.m.cast(slow, bitcode::Cast::Bitcast, f, s_.t.i32);
        }
      }
      s_.m.terminate(fast, Term::br(join));
      s_.m.terminate(slow, Term::br(join));
      cur_ = join;
      for (u32 k = 0; k < count; ++k) {
        const V val = s_.m.phi(join, s_.t.i32);
        s_.m.set_phi(val, {{cached[k], fast}, {raw_values[k], slow}});
        write(inst, ir::Reg::s(static_cast<u8>(code + static_cast<u8>(k))), val, std::nullopt);
      }
      return;
    }
    std::map<u32, V> rows;
    for (u32 k = 0; k < count; ++k) {
      V x{};
      if (constant) {
        const u32 byte = *constant + 4 * k;
        V row{};
        if (const auto it = rows.find(byte >> 4); it != rows.end()) {
          row = it->second;
        } else {
          if (cbv) {
            const V ri = s_.m.bin(c, Bin::Add, at, s_.m.i32_const(byte >> 4));
            row = s_.op(c, "cbufferLoadLegacy.i32", Attr::ReadOnly, s_.t.cbuf_ret, 59, {h, ri});
          } else {
            row = constants_row(h, at, byte >> 4);
          }
          rows[byte >> 4] = row;
        }
        x = s_.m.extract(c, row, (byte >> 2) & 3);
        if (!cbv) x = as_int(x);
      } else {
        const V off = s_.m.i32_const(4 * k);
        const V a = s_.m.bin(c, Bin::Add, addr, off);
        x = cbv ? cbuffer_dword(h, a, at) : constants_dword(h, at, a);
      }
      write(inst, ir::Reg::s(static_cast<u8>(code + static_cast<u8>(k))), x, std::nullopt);
    }
    return;
  }
  const V h = handle(site, src, false, {13, 0x1'0000});
  std::map<u32, V> rows;
  for (u32 k = 0; k < count; ++k) {
    V x{};
    if (constant) {
      const u32 byte = *constant + 4 * k;
      V row{};
      if (const auto it = rows.find(byte >> 4); it != rows.end()) {
        row = it->second;
      } else {
        const V ri = s_.m.i32_const(byte >> 4);
        row = s_.op(c, "cbufferLoadLegacy.i32", Attr::ReadOnly, s_.t.cbuf_ret, 59, {h, ri});
        rows[byte >> 4] = row;
      }
      x = s_.m.extract(c, row, (byte >> 2) & 3);
    } else {
      const V off = s_.m.i32_const(4 * k);
      const V a = s_.m.bin(c, Bin::Add, addr, off);
      x = cbuffer_dword(h, a);
    }
    write(inst, ir::Reg::s(static_cast<u8>(code + static_cast<u8>(k))), x, std::nullopt);
  }
}

// A descriptor load (`s_load_dword*` from a table or heap) whose dwords
// the code also reads as numbers: the console compiler computes sizes
// from descriptor bits (an image's width, height, depth, levels; a
// buffer's record count) instead of querying them. Those fields are
// rebuilt from the host view's dimensions in the GFX10 layout (image
// dword 1 bits 30-31 and dword 2 bits 0-13 width - 1, dword 2 bits
// 14-29 height - 1, dword 3 identity swizzle, last level at 16, type at
// 28, dword 4 depth or layers - 1; buffer dword 2 the record count).
// shortcut: the base level reads 0 (the host view starts at its own
// level 0, so sizes the code shifts by it come out right) and the other
// dwords (addresses, formats, tiling) have no host value: reading them
// stops the program.
void Lower::descriptor_data(const ir::Inst& inst, resource::Site site) {
  constexpr Why kOther = "a descriptor's address or format read as data";
  const auto* fields = std::get_if<gfx10::fields::Smem>(&inst.fields);
  if (fields == nullptr || !fields->data || fields->data->kind != gfx10::Operand::Scalar) {
    fail("a scalar memory read as data");
  }
  const u8 code = fields->data->code;
  if (!inst.name().starts_with("s_load_dword")) {
    fail("a scalar memory read as data");
  }
  const u32 count = some_or(load_count(inst.name().substr(12)), "a scalar memory read as data");
  // How the program uses the descriptor tells the view's kind: an image or buffer
  // instruction before a scalar buffer load, which reads any buffer.
  const Parts& x = x_;
  const auto& loaded_uses = readers_.loaded_uses;
  const auto by_scalar_load = [&](const std::pair<resource::Site, u8>& u) {
    return std::holds_alternative<gfx10::fields::Smem>(x.p.blocks[u.first.first].insts[u.first.second].fields);
  };
  const auto use_of = [&](resource::Site of) -> std::optional<std::pair<resource::Site, u8>> {
    const auto it = loaded_uses.find(of);
    if (it == loaded_uses.end()) return std::nullopt;
    for (const auto& u : it->second) {
      if (!by_scalar_load(u)) return u;
    }
    if (!it->second.empty()) return it->second.front();
    return std::nullopt;
  };
  // The console compiler loads a descriptor again wherever it needs it, and for a
  // size it reads the dwords of a load that nothing uses as a descriptor (a texture
  // picked from the heap by an index held per lane: one load for its width, one for
  // its base level, one for each read of the image). Another load of as many dwords
  // from the same address reads the same descriptor, so what uses that one tells
  // this one's kind. The handle is still made from this load's own operands, which
  // hold here.
  std::optional<resource::Address> address;
  if (const auto it = scalar_.find(site); it != scalar_.end()) address = it->second;
  const auto twin = [&]() -> std::optional<std::pair<resource::Site, u8>> {
    if (!address) return std::nullopt;
    const resource::Address& a = *address;
    const auto same = [&](resource::Site s) { return x.p.blocks[s.first].insts[s.second].name() == inst.name(); };
    for (const auto& [s, b] : x.res.scalar) {
      if (s != site && b == a && same(s)) {
        if (const auto u = use_of(s)) return u;
      }
    }
    return std::nullopt;
  };
  std::optional<std::pair<resource::Site, u8>> use_at = use_of(site);
  if (!use_at) use_at = twin();
  u8 first = 0;
  resource::Source src;
  std::pair<u32, u32> props{};
  std::optional<u32> image;
  bool uav = false;
  const UsedResource* used = nullptr;
  if (use_at) {
    const resource::Site at = use_at->first;
    first = use_at->second;
    src = resource::Source::loaded(site, first);
    used = used_kind(src);
    const ir::Inst& ui = x_.p.blocks[at.first].insts[at.second];
    const std::string_view un = ui.name();
    uav = un.contains("store") || un.contains("atomic") || (used != nullptr && used->kind == ResourceType::Uav);
    const u32 u = uav ? 0x1000 : 0;
    if (const auto* img = std::get_if<gfx10::fields::Image>(&ui.fields)) {
      if (un.starts_with("image_bvh")) {
        // A ray-tracing structure in a buffer of the host: read raw.
        props = {11, 0};
      } else {
        u32 kind = 0;
        switch (img->dim) {
          case 0:
            kind = 1;
            break;
          case 1:
            kind = 2;
            break;
          case 2:
            kind = 4;
            break;
          case 4:
            kind = 6;
            break;
          case 5:
            kind = 7;
            break;
          default:
            fail("an image dimension (cube or MSAA)");
        }
        props = {kind | u, 0x409};
        image = kind;
      }
    } else if (std::holds_alternative<gfx10::fields::Buffer>(ui.fields)) {
      // Raw for every untyped access, as the use's handle is
      // (`buffer`): the size below is the raw view's bytes
      // over the entry's stride.
      if (un.starts_with("buffer_load_format") || un.starts_with("buffer_store_format")) {
        // Unsigned integers where the use moves halves, as
        // the use's handle is (`buffer`).
        const bool halves = half_place(src, ui).has_value();
        props = {10 | u, halves ? 0x405u : 0x409u};
      } else {
        props = {11 | u, 0};
      }
      if (used != nullptr && used->kind == ResourceType::Cbv) {
        for (const auto& w : inst.writes) stale_.insert(w.second);
        fail("a constant buffer's descriptor read as data");
      }
    } else if (std::holds_alternative<gfx10::fields::Smem>(ui.fields)) {
      if (used != nullptr && used->kind == ResourceType::Srv) {
        // Read by scalar buffer loads alone: the raw view `smem` reads it through.
        props = {11, 0};
      } else {
        // A constant buffer: nothing of its descriptor is a number.
        for (const auto& w : inst.writes) stale_.insert(w.second);
        fail("a constant buffer's descriptor read as data");
      }
    } else {
      fail("a scalar memory read as data");
    }
  } else if (const UsedResource* counted = counted_view(site, count)) {
    // A buffer view the program only counts (`by_hash` counted views): a raw view of
    // it, as a used one is read, whose size in bytes over the entry's stride is the
    // record count below. A null view has none, as the console's has none.
    first = 0;
    src = resource::Source::loaded(site, 0);
    props = {11, 0};
    used = counted;
  } else {
    // A descriptor kept per lane in VGPRs (`Resources::lane_copied`): the code only
    // copies its dwords and compares them, lane against first lane, and every load
    // that reaches those lanes reads one address. Each dword stands in as its place
    // in the table, so the lanes compare equal as they do on the console.
    if (std::find(x_.res.lane_copied.begin(), x_.res.lane_copied.end(), site) != x_.res.lane_copied.end()) {
      if (const auto it = scalar_.find(site); it != scalar_.end()) {
        const resource::Address a = it->second;
        for (u32 k = 0; k < count; ++k) {
          const V v = s_.m.i32_const(a.offset / 4 + k);
          write(inst, ir::Reg::s(static_cast<u8>(code + static_cast<u8>(k))), v, std::nullopt);
        }
        return;
      }
    }
    // A sampler's descriptor: no program reads its dwords as numbers, so where one
    // meets numbers at a join the register is dead on that path (`dead`), as a
    // descriptor's address or format is.
    const bool sampler = readers_.sampler_loads.contains(site);
    if (sampler) {
      for (const auto& w : inst.writes) stale_.insert(w.second);
      fail("a sampler's descriptor read as data");
    }
    // A buffer view the code only takes the address of, to walk
    // the memory behind it (a ray-tracing structure): the address
    // from the host, the other dwords have no value.
    if (count <= 4) {
      if (const std::optional<std::pair<V, V>> va = view_address(site)) {
        const auto [lo, hi] = *va;
        for (u32 k = 0; k < count; ++k) {
          const ir::Reg reg = ir::Reg::s(static_cast<u8>(code + static_cast<u8>(k)));
          if (k == 0) {
            write(inst, reg, lo, std::nullopt);
          } else if (k == 1) {
            write(inst, reg, hi, std::nullopt);
          } else if (const std::optional<ir::Value> v = inst.write(reg)) {
            vals_[*v] = Val::missing(kOther);
            stale_.insert(*v);
          }
        }
        return;
      }
    }
    // An image the program only measures (it reads the size bits of a descriptor
    // nothing samples): eight dwords are an image descriptor, taken here as 2D. Only
    // for programs refused otherwise (`with_measured_descriptors`).
    // shortcut: a 3D or array image would report depth or layers 1.
    first = 0;
    src = resource::Source::loaded(site, 0);
    used = used_kind(src);
    if (!detail::switches.measured || count != 8 || (used != nullptr && used->kind != ResourceType::Srv)) {
      fail(kOnlyData);
    }
    props = {2, 0x409};
    image = 2;
  }
  // Every descriptor load comes through here, and most only hand the
  // descriptor to the instructions that read through it. Nothing is
  // asked of the view then: no handle of it, no measure, and its
  // entry stays what those instructions make of it.
  if (!read_as_numbers(site, inst)) {
    for (const auto& w : inst.writes) {
      vals_[w.second] = Val::missing(kOther);
      stale_.insert(w.second);
    }
    return;
  }
  // Measured: the entry is a view of the host's with a size.
  note_slot(src);
  const V h = size_view_handle(site, first, src, props, !image.has_value());
  const usize c = cur_;
  const bitcode::Ty i32t = s_.t.i32;
  const bitcode::Ty dims = s_.m.named_struct("dx.types.Dimensions", std::vector<bitcode::Ty>(4, i32t));
  const V mip = image && !uav ? s_.m.i32_const(0) : s_.m.undef(i32t);
  const V d = s_.op(c, "getDimensions", Attr::ReadOnly, dims, 72, {h, mip});
  const auto field = [&](u32 k) -> V { return s_.m.extract(c, d, k); };
  std::vector<std::pair<u32, V>> words;
  if (image) {
    const u32 kind = *image;
    const V one = s_.m.i32_const(1);
    V w = field(0);
    V height = one;
    V depth = one;
    if (kind == 1) {
    } else if (kind == 2) {
      height = field(1);
    } else if (kind == 6) {
      depth = field(1);
    } else {
      height = field(1);
      depth = field(2);
    }
    V levels = uav ? one : field(3);
    const auto less = [&](V v) -> V { return s_.m.bin(c, Bin::Sub, v, one); };
    w = less(w);
    height = less(height);
    depth = less(depth);
    levels = less(levels);
    const auto k = [&](u32 v) -> V { return s_.m.i32_const(v); };
    const V k30 = k(30);
    const V k2 = k(2);
    const V k14 = k(14);
    const V k16 = k(16);
    const V mask = k(0x3FFF);
    const V d1 = s_.m.bin(c, Bin::Shl, w, k30);
    V hi = s_.m.bin(c, Bin::LShr, w, k2);
    hi = s_.m.bin(c, Bin::And, hi, mask);
    const V ht = s_.m.bin(c, Bin::Shl, height, k14);
    const V d2 = s_.m.bin(c, Bin::Or, hi, ht);
    constexpr std::array<u32, 8> kTypes{0, 8, 9, 0, 10, 0, 12, 13};
    const u32 ty = kTypes[kind];
    const V base = k(0xFAC | ty << 28);
    const V last = s_.m.bin(c, Bin::Shl, levels, k16);
    const V d3 = s_.m.bin(c, Bin::Or, base, last);
    words = {{1, d1}, {2, d2}, {3, d3}, {4, depth}};
  } else {
    // A raw view counts bytes; the descriptor's record count is in elements.
    V n = field(0);
    // Not the bytes the host's raw view begins early by
    // (`view_shift`; a null view counts none).
    if ((props.first & 0xFF) == 11) {
      if (const std::optional<V> shift = view_shift(src)) {
        const bitcode::Ty i32t = s_.t.i32;
        const V most = s_.op(c, "binary.i32", Attr::ReadNone, i32t, 39, {n, *shift});
        n = s_.m.bin(c, Bin::Sub, most, *shift);
      }
    }
    const u32 stride = used != nullptr ? used->stride : 0;
    if ((props.first & 0xFF) == 11 && stride > 1) {
      const V k = s_.m.i32_const(stride);
      n = s_.m.bin(c, Bin::UDiv, n, k);
    }
    words.emplace_back(2u, n);
    // Its address too, where the code computes with it and the
    // host can tell it.
    bool computed = false;
    for (u8 k = 0; k < 2 && !computed; ++k) {
      const std::optional<ir::Value> v =
          inst.write(ir::Reg::s(static_cast<u8>(static_cast<u8>(code + first) + k)));
      computed = v && computed_with(*v, 6);
    }
    if (first == 0 && computed) {
      if (const std::optional<std::pair<V, V>> va = view_address(site)) {
        words.emplace_back(0u, va->first);
        words.emplace_back(1u, va->second);
      }
    }
  }
  for (u32 k = 0; k < count; ++k) {
    const u32 rel = k - u32{first};
    const ir::Reg reg = ir::Reg::s(static_cast<u8>(code + static_cast<u8>(k)));
    const auto w = std::find_if(words.begin(), words.end(), [&](const auto& e) { return e.first == rel; });
    if (w != words.end()) {
      write(inst, reg, w->second, std::nullopt);
    } else if (const std::optional<ir::Value> v = inst.write(reg)) {
      vals_[*v] = Val::missing(kOther);
      stale_.insert(*v);
    }
  }
}

// `s_load_dword*` from the program's constant table.
void Lower::code_smem(const ir::Inst& inst, const resource::Address& a) {
  const auto* fields = std::get_if<gfx10::fields::Smem>(&inst.fields);
  if (fields == nullptr || !fields->data || fields->data->kind != gfx10::Operand::Scalar) {
    fail("a scalar load");
  }
  const u8 code = fields->data->code;
  if (!inst.name().starts_with("s_load_dword")) {
    fail("a scalar load from the code");
  }
  const u32 count = some_or(load_count(inst.name().substr(12)), "a scalar load from the code");
  const usize c = cur_;
  V addr = s_.m.i32_const(a.offset);
  if (a.dynamic) {
    const ir::Value value = *a.dynamic;
    V d = i32_of(value);
    // A term held per lane reached the address through
    // `v_readfirstlane_b32`: the first lane's.
    bool per_lane = false;
    if (const auto b = def_block_.find(value); b != def_block_.end()) {
      for (const ir::Inst& i : x_.p.blocks[b->second].insts) {
        for (const auto& w : i.writes) {
          per_lane = per_lane || (w.second == value && w.first.is_v());
        }
      }
    }
    if (per_lane) {
      s_.flags |= flags::kWaveOps;
      const bitcode::Ty i32t = s_.t.i32;
      d = s_.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, {d});
    }
    addr = s_.m.bin(c, Bin::Add, addr, d);
  }
  for (u32 k = 0; k < count; ++k) {
    const V off = s_.m.i32_const(4 * k);
    const V at = s_.m.bin(c, Bin::Add, addr, off);
    const V x = code_dword(at);
    write(inst, ir::Reg::s(static_cast<u8>(code + static_cast<u8>(k))), x, std::nullopt);
  }
}

// The dword at a computed byte address of a constant buffer.
V Lower::cbuffer_dword(V h, V a, std::optional<V> bias) {
  const usize c = cur_;
  const V four = s_.m.i32_const(4);
  V ri = s_.m.bin(c, Bin::LShr, a, four);
  std::optional<V> inside;
  if (bias) {
    // Root descriptors have no hardware bounds. Even a speculated load
    // must use a valid row. Short views are zero-extended at bind time.
    ri = s_.m.bin(c, Bin::Add, ri, *bias);
    inside = s_.m.cmp(c, pred::kIult, ri, s_.m.i32_const(resource::kTableCbvBytes / 16));
    ri = s_.m.select(c, *inside, ri, s_.m.i32_const(0));
  }
  const V r = s_.op(c, "cbufferLoadLegacy.i32", Attr::ReadOnly, s_.t.cbuf_ret, 59, {h, ri});
  const V two = s_.m.i32_const(2);
  const V three = s_.m.i32_const(3);
  V comp = s_.m.bin(c, Bin::LShr, a, two);
  comp = s_.m.bin(c, Bin::And, comp, three);
  V x = s_.m.extract(c, r, 0);
  for (u32 j = 1; j < 4; ++j) {
    const V e = s_.m.extract(c, r, j);
    const V jc = s_.m.i32_const(j);
    const V is = s_.m.cmp(c, pred::kEq, comp, jc);
    x = s_.m.select(c, is, e, x);
  }
  return inside ? s_.m.select(c, *inside, x, s_.m.i32_const(0)) : x;
}

// `channels` channels of the element at byte `off` of raw buffer `h`,
// converted from the GFX10 buffer format `format` as the hardware's
// typed loads do (channels past the format's read 0, 0, 0, 1).
// shortcut: the descriptor's channel swizzle is taken as the identity
// (it is for raw views and the descriptors code builds), elements of 4
// bytes or more as dword-aligned. Normalized codes of up to 16 bits give
// the nearest float (`norm_quotient`), not the host's quotient.
std::vector<V> Lower::format_load(V h, V off, u8 format, u32 channels) {
  const auto [bits, numeric] = some_or(buffer_format(format), "a buffer format");
  const usize c = cur_;
  u32 total = 0;
  for (const u32 w : bits) total += w;
  const V u = s_.m.undef(s_.t.i32);
  const V align = s_.m.i32_const(4);
  const auto load = [&](V at, u32 n) -> std::vector<V> {
    const V mask = s_.m.i8_const(static_cast<u8>(static_cast<u8>(u8{1} << (n & 7)) - 1));
    const V r = s_.op(c, "rawBufferLoad.f32", Attr::ReadOnly, s_.t.res_ret, 139, {h, at, u, mask, align});
    std::vector<V> out;
    for (u32 k = 0; k < n; ++k) {
      const V x = s_.m.extract(c, r, k);
      out.push_back(as_int(x));
    }
    return out;
  };
  std::vector<V> words;
  if (total < 32) {
    // A byte or half inside the dword that holds it.
    const V not3 = s_.m.i32_const(~u32{3});
    const V three = s_.m.i32_const(3);
    const V at = s_.m.bin(c, Bin::And, off, not3);
    const V w = load(at, 1)[0];
    const V byte = s_.m.bin(c, Bin::And, off, three);
    const V sh = s_.m.bin(c, Bin::Shl, byte, three);
    words.push_back(s_.m.bin(c, Bin::LShr, w, sh));
  } else {
    words = load(off, total / 32);
  }
  const auto float_ = [&](V f) -> V { return as_int(f); };
  std::vector<V> out;
  u32 at = 0;
  for (const u32 w : bits) {
    const V word = words[at / 32];
    V field = word;
    if (w != 32) {
      const V sh = s_.m.i32_const(at % 32);
      const V t = s_.m.bin(c, Bin::LShr, word, sh);
      const V m = s_.m.i32_const((u32{1} << (w & 31)) - 1);
      field = s_.m.bin(c, Bin::And, t, m);
    }
    at += w;
    // Sign-extended from the field's top bit.
    const auto signed_ = [&]() -> V {
      if (w == 32) {
        return field;
      }
      const V k = s_.m.i32_const(32 - w);
      const V t = s_.m.bin(c, Bin::Shl, field, k);
      return s_.m.bin(c, Bin::AShr, t, k);
    };
    const bitcode::Ty f32t = s_.t.f32;
    // A normalized format's ends are exactly 1.0 and -1.0, and every
    // code between gives the float nearest its quotient, as the
    // console's buffer unit converts it: the host's division is not
    // exact (AMD gave some codes one ulp off), and titles truncate
    // `x * (2^n - 1)` back to the code (a material index in a vertex
    // colour's alpha). (VIctory da82e444, by cool_fox 9a6c829d6.)
    V x{};
    switch (numeric) {
      case Numeric::Unorm: {
        const u64 top = (u64{1} << (w & 63)) - 1;
        V q{};
        if (w <= 16) {
          q = norm_quotient(field, w);
          q = as_float(q);
        } else {
          const V f = s_.m.cast(c, Cast::UiToFp, field, f32t);
          const V max = s_.m.f32_const(std::bit_cast<u32>(static_cast<f32>(top)));
          q = s_.m.bin(c, Bin::SDiv, f, max);
        }
        const V high = s_.m.i32_const(static_cast<u32>(top));
        const V one = s_.m.f32_const(std::bit_cast<u32>(1.0f));
        const V at_top = s_.m.cmp(c, pred::kEq, field, high);
        q = s_.m.select(c, at_top, one, q);
        x = float_(q);
        break;
      }
      case Numeric::Snorm: {
        const V s = signed_();
        const u32 top = (u32{1} << ((w - 1) & 31)) - 1;
        V q{};
        if (w <= 17) {
          // The magnitude's quotient, signed (codes at and
          // below -top are -1.0 below).
          const V zero = s_.m.i32_const(0);
          V sign = s_.m.i32_const(0x8000'0000u);
          const V neg = s_.m.cmp(c, pred::kSlt, s, zero);
          const V minus = s_.m.bin(c, Bin::Sub, zero, s);
          const V m = s_.m.select(c, neg, minus, s);
          q = norm_quotient(m, w - 1);
          sign = s_.m.select(c, neg, sign, zero);
          q = s_.m.bin(c, Bin::Or, q, sign);
          q = as_float(q);
        } else {
          const V f = s_.m.cast(c, Cast::SiToFp, s, f32t);
          const V max = s_.m.f32_const(std::bit_cast<u32>(static_cast<f32>(top)));
          q = s_.m.bin(c, Bin::SDiv, f, max);
        }
        // The lowest value is -1.0 too, as is the one above it.
        const V high = s_.m.i32_const(top);
        const V one = s_.m.f32_const(std::bit_cast<u32>(1.0f));
        const V at_top = s_.m.cmp(c, pred::kSge, s, high);
        q = s_.m.select(c, at_top, one, q);
        const V low = s_.m.i32_const(u32{0} - top);
        const V minus_one = s_.m.f32_const(std::bit_cast<u32>(-1.0f));
        const V at_bottom = s_.m.cmp(c, pred::kSle, s, low);
        q = s_.m.select(c, at_bottom, minus_one, q);
        x = float_(q);
        break;
      }
      case Numeric::Uscaled: {
        const V f = s_.m.cast(c, Cast::UiToFp, field, f32t);
        x = float_(f);
        break;
      }
      case Numeric::Sscaled: {
        const V s = signed_();
        const V f = s_.m.cast(c, Cast::SiToFp, s, f32t);
        x = float_(f);
        break;
      }
      case Numeric::Uint:
        x = field;
        break;
      case Numeric::Sint:
        x = signed_();
        break;
      case Numeric::Float: {
        if (w == 32) {
          x = field;
          break;
        }
        V half = field;
        if (const u32 k = half_shift(w); k != 0) {
          const V sh = s_.m.i32_const(k);
          half = s_.m.bin(c, Bin::Shl, field, sh);
        }
        const V f = s_.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, {half});
        x = float_(f);
        break;
      }
    }
    out.push_back(x);
  }
  const u32 one =
      numeric == Numeric::Uint || numeric == Numeric::Sint ? u32{1} : std::bit_cast<u32>(1.0f);
  for (u32 k = static_cast<u32>(out.size()); k < channels; ++k) {
    out.push_back(s_.m.i32_const(k == 3 ? one : 0));
  }
  if (out.size() > channels) out.resize(channels);
  return out;
}

// The bits of the float nearest to `a / d`, `d = 2^w - 1`, for codes
// `0 <= a < d` and `w <= 16`: what the console's buffer unit gives for
// a normalized code. The host's division is not exact (the RX 6700 XT
// returns 8-bit codes one ulp high and some 16-bit codes one ulp low),
// and titles truncate `x * d` back to the code (a material index in a
// vertex colour's alpha), which a quotient one ulp low turns into the
// code below. (VIctory da82e444, by cool_fox 9a6c829d6.)
//
// `Q = floor(a * 2^32 / d) = a * K + floor(a * r / d)` with `K =
// floor(2^32 / d)` and `r = 2^32 mod d` (no division when `r` is 1:
// widths dividing 32). `a / d` is never exact for `0 < a < d` (`d`
// odd, `r` coprime to it), so `Q` rounds to 24 bits up exactly when
// its highest dropped bit is set, and the result is that integer (at
// most 2^24, so its conversion is exact on any host) scaled by a power
// of two; `Q` itself when it fits, the quotient's further bits then
// lying below half an ulp. That holds for every code of every width but
// 11 and 12 (checked for all codes of widths 2 to 16, the Rust's
// `buffer_tests`), which take `exact_norm`. The host's conversion of a
// larger integer is not relied on: WARP rounds those above 2^31 otherwise.
V Lower::norm_quotient(V a, u32 w) {
  if ((emit::shader_opt() & kOptNorm) && w >= 1 && w <= 16) {
    // x is exact, as is scaling by 2^-w. The residual x/(2^w-1) is
    // small enough that rounding it separately gives the same final
    // float as fusing the multiply-add for every code at these widths.
    const auto [scale, correction] = norm_factors(w);
    auto& m = s_.m;
    const auto constant = [&](f32 f) { return m.f32_const(std::bit_cast<u32>(f)); };
    const V code = m.cast(cur_, Cast::UiToFp, a, s_.t.f32);
    const V x = m.bin(cur_, Bin::Mul, code, constant(scale));
    const V residual = m.bin(cur_, Bin::Mul, x, constant(correction));
    return as_int(m.bin(cur_, Bin::Add, x, residual));
  }
  if (w == 11 || w == 12) {
    return exact_norm(a, w);
  }
  const usize c = cur_;
  // (the Rust panics on a width of 0, dividing by zero)
  const u64 d = (u64{1} << (w & 63)) - 1;
  if (d == 0) panic("attempt to divide by zero");
  const u64 kk = (u64{1} << 32) / d;
  const u64 r = (u64{1} << 32) % d;
  const auto k = [&](u64 v) -> V { return s_.m.i32_const(static_cast<u32>(v)); };
  const V one = k(1);
  const V kv = k(kk);
  V q = s_.m.bin(c, Bin::Mul, a, kv);
  if (r != 1) {
    const V rv = k(r);
    const V dv = k(d);
    const V t = s_.m.bin(c, Bin::Mul, a, rv);
    const V more = s_.m.bin(c, Bin::UDiv, t, dv);
    q = s_.m.bin(c, Bin::Add, q, more);
  }
  // The bits to drop (1 to 8) from the exponent of `q >> 8`, which
  // converts exactly (fewer than 25 bits); none when `q` fits.
  const V k8 = k(8);
  V top = s_.m.bin(c, Bin::LShr, q, k8);
  top = s_.m.cast(c, Cast::UiToFp, top, s_.t.f32);
  top = as_int(top);
  const V k23 = k(23);
  const V e = s_.m.bin(c, Bin::LShr, top, k23);
  const V bias = k(127 + 15);
  V shift = s_.m.bin(c, Bin::Sub, e, bias);
  const V zero = k(0);
  const V b24 = k(u64{1} << 24);
  const V fits = s_.m.cmp(c, pred::kIult, q, b24);
  shift = s_.m.select(c, fits, zero, shift);
  // Rounded up when the highest dropped bit is set: `a / d` is never
  // exact, so a dropped half is more than half, never a tie.
  V up = s_.m.bin(c, Bin::Shl, q, one);
  up = s_.m.bin(c, Bin::LShr, up, shift);
  up = s_.m.bin(c, Bin::And, up, one);
  V m = s_.m.bin(c, Bin::LShr, q, shift);
  m = s_.m.bin(c, Bin::Add, m, up);
  // At most 2^24: exact as a float, and so its scale by 2^(shift - 32).
  V f = s_.m.cast(c, Cast::UiToFp, m, s_.t.f32);
  const V b95 = k(127 - 32);
  V scale = s_.m.bin(c, Bin::Add, shift, b95);
  scale = s_.m.bin(c, Bin::Shl, scale, k23);
  scale = as_float(scale);
  f = s_.m.bin(c, Bin::Mul, f, scale);
  return as_int(f);
}

// `norm_quotient` in integers only, for any width up to 16: `Q`
// as there, 8 more bits when that leaves fewer than 25 (codes of wide
// formats near 0), then rounded to 24 bits to nearest even with the
// remainder as sticky bit, and assembled as float bits.
V Lower::exact_norm(V a, u32 w) {
  const usize c = cur_;
  const u64 d = (u64{1} << (w & 63)) - 1;
  if (d == 0) panic("attempt to divide by zero");
  const u64 kk = (u64{1} << 32) / d;
  const u64 r = (u64{1} << 32) % d;
  const auto k = [&](u64 v) -> V { return s_.m.i32_const(static_cast<u32>(v)); };
  const V one = k(1);
  const V zero = k(0);
  const V dv = k(d);
  const V k8 = k(8);
  const V kv = k(kk);
  V q = s_.m.bin(c, Bin::Mul, a, kv);
  V rem = a;
  if (r != 1) {
    const V rv = k(r);
    const V t = s_.m.bin(c, Bin::Mul, a, rv);
    const V more = s_.m.bin(c, Bin::UDiv, t, dv);
    q = s_.m.bin(c, Bin::Add, q, more);
    rem = s_.m.bin(c, Bin::URem, t, dv);
  }
  // The exponent's bias less the 32 (or 40) fraction bits of `q`; the
  // shift below is added.
  V bias = k(127 + 23 - 32);
  if (kk < (u64{1} << 24)) {
    // Fewer than 25 bits for the smallest codes: 8 more.
    const V t = s_.m.bin(c, Bin::Shl, rem, k8);
    const V more = s_.m.bin(c, Bin::UDiv, t, dv);
    const V rest = s_.m.bin(c, Bin::URem, t, dv);
    V wide = s_.m.bin(c, Bin::Shl, q, k8);
    wide = s_.m.bin(c, Bin::Or, wide, more);
    const V limit = k(u64{1} << 24);
    const V small = s_.m.cmp(c, pred::kIult, q, limit);
    q = s_.m.select(c, small, wide, q);
    rem = s_.m.select(c, small, rest, rem);
    const V b40 = k(127 + 23 - 40);
    bias = s_.m.select(c, small, b40, bias);
  }
  // Bits to drop: the bit length less 24, 1 to 8.
  V shift = one;
  for (u32 bit = 25; bit < 32; ++bit) {
    const V at = k(u64{1} << bit);
    const V ge = s_.m.cmp(c, pred::kIuge, q, at);
    const V add = s_.m.select(c, ge, one, zero);
    shift = s_.m.bin(c, Bin::Add, shift, add);
  }
  V mant = s_.m.bin(c, Bin::LShr, q, shift);
  const V below = s_.m.bin(c, Bin::Sub, shift, one);
  V half = s_.m.bin(c, Bin::LShr, q, below);
  half = s_.m.bin(c, Bin::And, half, one);
  V low = s_.m.bin(c, Bin::Shl, one, below);
  low = s_.m.bin(c, Bin::Sub, low, one);
  low = s_.m.bin(c, Bin::And, q, low);
  const V rest = s_.m.bin(c, Bin::Or, low, rem);
  const V sticky = s_.m.cmp(c, pred::kNe, rest, zero);
  const V odd = s_.m.bin(c, Bin::And, mant, one);
  const V tie = s_.m.select(c, sticky, one, odd);
  const V up = s_.m.bin(c, Bin::And, half, tie);
  mant = s_.m.bin(c, Bin::Add, mant, up);
  // Rounding up to 2^24 moves to the next exponent.
  const V k24 = k(24);
  const V carry = s_.m.bin(c, Bin::LShr, mant, k24);
  mant = s_.m.bin(c, Bin::LShr, mant, carry);
  V e = s_.m.bin(c, Bin::Add, bias, shift);
  e = s_.m.bin(c, Bin::Add, e, carry);
  const V k23 = k(23);
  e = s_.m.bin(c, Bin::Shl, e, k23);
  const V fraction = k(0x7F'FFFF);
  const V m = s_.m.bin(c, Bin::And, mant, fraction);
  const V bits = s_.m.bin(c, Bin::Or, e, m);
  const V is_zero = s_.m.cmp(c, pred::kEq, a, zero);
  return s_.m.select(c, is_zero, zero, bits);
}

}  // namespace larp::shader::emit::lower
