// Typed buffer accesses that move 16-bit halves (port of larp-shader
// emit/halves.rs).
//
// On the console a typed buffer access converts by its view's format, and
// `_d16` only packs two 16-bit results a register: through a 16-bit
// integer view (the title keeps the face network's tensors in
// `R16G16B16A16_UINT` and `R16_UINT` buffers) each channel's 16 bits move
// as they are, and the code reads them as halves. A format load of whole
// dwords whose result the code reads only as one half float likewise
// reads a 16-bit integer view (the head program's reads of the network's
// output): through a float view it would get a converted float, which the
// code does not take apart. Such accesses are lowered as unsigned integer
// accesses through an unsigned handle, and the place their descriptor is
// loaded from is named for the host (HostShader::half_views), which shows
// a 16-bit float or signed view there as its unsigned twin.
#include <algorithm>

#include "lower_impl.h"

namespace larp::shader::emit::lower {

using gfx10::Operand;
using resource::Source;

bool read_only_as_halves_with(const ir::Program& p, const Readers& readers, ir::Value value) {
  bool used = false;
  std::set<ir::Value> seen{value};
  std::vector<ir::Value> todo{value};
  while (!todo.empty()) {
    ir::Value value = todo.back();
    todo.pop_back();
    if (auto phis = readers.phis.find(value); phis != readers.phis.end()) {
      for (ir::Value phi_val : phis->second) {
        if (seen.insert(phi_val).second) todo.push_back(phi_val);
      }
    }
    if (auto sites = readers.insts.find(value); sites != readers.insts.end()) {
      std::optional<resource::Site> prev;
      for (const resource::Site& at : sites->second) {
        if (prev == std::optional<resource::Site>(at)) continue;
        prev = at;
        const ir::Inst& i = p.blocks[at.first].insts[at.second];
        std::vector<ir::Reg> operands = ir::operand_reads(p, i);
        auto is_operand = [&](ir::Reg r) { return std::find(operands.begin(), operands.end(), r) != operands.end(); };
        bool read = false;
        for (const auto& r : i.reads) read = read || (r.second == value && is_operand(r.first));
        if (!read) continue;
        used = true;
        const gfx10::Valu* v = std::get_if<gfx10::Valu>(&i.fields);
        if (v == nullptr) return false;
        std::string_view name = i.name();
        if (name == "v_cvt_f32_f16") {
        } else if (name == "v_fma_mix_f32" || name == "v_fma_mixlo_f16" || name == "v_fma_mixhi_f16") {
          bool whole = false;
          for (usize k = 0; k < v->src.size() && !whole; ++k) {
            const Operand& op = v->src[k];
            if (op.kind != Operand::Vector) continue;
            bool reads_it = false;
            for (const auto& r : i.reads) {
              reads_it = reads_it || (r.second == value && r.first == ir::Reg::v(op.code) && is_operand(r.first));
            }
            // (the Rust's `opsel_hi >> k`, the amount masked as its release build does)
            whole = reads_it && ((v->opsel_hi >> (k & 7)) & 1) == 0;
          }
          if (whole) return false;
        } else {
          return false;
        }
      }
    }
  }
  return used;
}

// The table descriptor `src` is, as (root parameter, dword in the
// table), when the code loads it from a fixed place in a table: the
// load's own place (the traced offset plus the first dword read), not
// the start of the range its used-resource entry describes. None for
// a descriptor picked at run time, built in the code, or chosen by
// control flow.
std::optional<std::pair<u8, u32>> Lower::table_place(const Source& src) {
  if (src.kind != Source::Loaded) return std::nullopt;
  auto a = scalar_.find(src.load);
  if (a == scalar_.end()) return std::nullopt;
  if (a->second.param >= x_.native.layout.size()) return std::nullopt;
  const RootParam& rp = x_.native.layout[a->second.param];
  if (rp.root == RootType::Table && !a->second.dynamic.has_value()) {
    return std::pair<u8, u32>{rp.slot, a->second.offset / 4 + u32{src.first}};
  }
  return std::nullopt;
}

// Whether every use of `value`, a typed buffer load's result, reads
// one 16-bit half of it as a half float: a `v_cvt_f32_f16` source, or
// a `v_fma_mix*` source whose `op_sel_hi` bit is set. A use is a read
// as an operand (ir::operand_reads: a later write of the
// register under EXEC reads the old value only to keep it in the lanes
// it leaves alone); a phi carries the value on, and its own uses
// count. False without a use.
bool Lower::read_only_as_halves(ir::Value value) { return read_only_as_halves_with(x_.p, readers_, value); }

// Whether `inst` is a format load of whole dwords (not d16) whose
// every channel is read only as halves (`read_only_as_halves`).
// Not a `tbuffer` load: its format is the instruction's, not the
// view's, and it is lowered as a raw read with that format's
// conversion.
bool Lower::format_load_read_as_halves(const ir::Inst& inst) {
  const gfx10::fields::Buffer* buf = std::get_if<gfx10::fields::Buffer>(&inst.fields);
  if (buf == nullptr || !buf->data || buf->data->kind != Operand::Vector) return false;
  u8 reg = buf->data->code;
  std::string_view name = inst.name();
  constexpr std::string_view prefix = "buffer_load_format_";
  if (!name.starts_with(prefix)) return false;
  std::string_view rest = name.substr(prefix.size());
  u8 count = 0;
  if (rest == "x") {
    count = 1;
  } else if (rest == "xy") {
    count = 2;
  } else if (rest == "xyz") {
    count = 3;
  } else if (rest == "xyzw") {
    count = 4;
  } else {
    return false;
  }
  for (u8 k = 0; k < count; ++k) {
    std::optional<ir::Value> v = inst.write(ir::Reg::v(static_cast<u8>(reg + k)));
    if (!v || !read_only_as_halves(*v)) return false;
  }
  return true;
}

// Whether `inst` moves 16-bit halves through its view: a d16 typed
// buffer access, or a format load read only as halves.
bool Lower::moves_halves(const ir::Inst& inst) {
  std::string_view name = inst.name();
  return (name.starts_with("buffer_") && name.find("_format_d16_") != std::string_view::npos) ||
         format_load_read_as_halves(inst);
}

// The table places (`table_place`) every access through which
// moves halves (`moves_halves`). A place the program reaches
// otherwise too is left out (a format load of numbers beside one of
// halves, a raw or scalar load, a descriptor chosen by control flow),
// and so is every place of a table the program also picks from at run
// time: what the program makes of such a view is not halves alone.
std::set<std::pair<u8, u32>> Lower::places_read_as_halves() {
  std::set<std::pair<u8, u32>> halves;
  std::set<std::pair<u8, u32>> other;
  std::set<u8> picked;
  for (const resource::Descriptor& d : x_.res.descriptors) {
    if (d.role == resource::Role::Sampler) continue;
    const ir::Inst* inst = nullptr;
    if (d.site.first < x_.p.blocks.size() && d.site.second < x_.p.blocks[d.site.first].insts.size()) {
      inst = &x_.p.blocks[d.site.first].insts[d.site.second];
    }
    bool half = d.source.kind == Source::Loaded && inst != nullptr && moves_halves(*inst);
    for (const Source* leaf : d.source.leaves()) {
      if (leaf->kind != Source::Loaded) continue;
      auto a = scalar_.find(leaf->load);
      if (a == scalar_.end()) continue;
      if (a->second.dynamic.has_value()) {
        if (a->second.param < x_.native.layout.size()) {
          const RootParam& rp = x_.native.layout[a->second.param];
          if (rp.root == RootType::Table) picked.insert(rp.slot);
        }
      } else if (std::optional<std::pair<u8, u32>> place = table_place(*leaf)) {
        if (half) {
          halves.insert(*place);
        } else {
          other.insert(*place);
        }
      }
    }
  }
  std::erase_if(halves, [&](const std::pair<u8, u32>& p) { return other.contains(p) || picked.contains(p.first); });
  if (!halves.empty()) trace::record_rule(trace::RuleId::LowerHalves);
  return halves;
}

// The place `src`, read by `inst`, moves halves through, if it is one
// of `places_read_as_halves` and `inst` moves halves.
std::optional<std::pair<u8, u32>> Lower::half_place(const Source& src, const ir::Inst& inst) {
  std::optional<std::pair<u8, u32>> place = table_place(src);
  if (place && halves_only_.contains(*place) && moves_halves(inst)) {
    trace::record_rule(trace::RuleId::LowerHalves);
    return place;
  }
  return std::nullopt;
}

}  // namespace larp::shader::emit::lower
