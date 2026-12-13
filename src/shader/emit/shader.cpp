// Port of larp-shader emit/shader.rs (see shader.h). Constants, types and
// metadata nodes are made in the Rust's order: the module numbers them as
// they come.
#include "larp/shader/emit/shader.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <string>

#include "larp/shader/dxbc.h"
#include "larp/shader/emit/emit.h"
#include "larp/shader/emit/rect.h"
#include "larp/shader/emit/mesh_link.h"
#include "larp/shader/emit/sites.h"
#include "larp/shader/rule_trace.h"

namespace larp::shader::emit {
namespace {
struct LinkRequest {
  bool pixel = true;
  bool applied = false;
  bool pack_columns = false;
  std::vector<container::SigElement> narrowed;
  std::vector<container::SigElement> omitted;
};
thread_local LinkRequest* link_request = nullptr;

bool specialize(LinkRequest& request, bitcode::Module& m, std::vector<container::SigElement>& fields) {
  request.applied = false;
  if (request.pixel) request.omitted.clear();
  std::vector<u32> ids;
  std::vector<u8> masks;
  usize narrowed = 0;
  std::vector<container::SigElement> kept;
  for (const auto& e : fields) {
    bool drop = false;
    if (e.kind == 0 && e.row && e.interp != 6 && e.interp != 7) {
      if (request.pixel) {
        drop = e.usage == 0;
        if (drop) request.omitted.push_back(e);
      } else {
        drop = std::ranges::any_of(request.omitted, [&](const auto& other) {
          return e.name == other.name && e.index == other.index && e.row == other.row &&
                 e.col == other.col && e.cols == other.cols && e.comp == other.comp;
        });
      }
    }
    ids.push_back(drop ? bitcode::kOmitted : static_cast<u32>(kept.size()));
    u8 mask = 0;
    if (request.pack_columns && !drop && e.kind == 0 && e.row && e.cols > 1 && e.cols <= 4 &&
        e.interp != 6 && e.interp != 7) {
      if (request.pixel) {
        if (e.usage != 0 && e.usage < (1u << e.cols) - 1) {
          mask = e.usage;
          request.narrowed.push_back(e);
        }
      } else {
        for (const auto& other : request.narrowed) {
          if (other.name != e.name || other.index != e.index) continue;
          if (mask || other.row != e.row || other.col != e.col || other.cols != e.cols || other.comp != e.comp ||
              (e.usage & other.usage) != other.usage) return false;
          mask = other.usage;
        }
      }
    }
    masks.push_back(mask);
    if (drop) continue;
    kept.push_back(e);
    if (mask != 0) {
      ++narrowed;
      auto& field = kept.back();
      field.cols = static_cast<u8>(std::popcount(mask));
      field.usage = static_cast<u8>((1u << field.cols) - 1);
    }
  }
  if (fields.size() - kept.size() != request.omitted.size()) return false;
  if (narrowed != request.narrowed.size()) return false;
  if (!bitcode::remap_signature(m, ids, request.pixel, masks)) return false;
  fields = std::move(kept);
  request.applied = true;
  return true;
}
}  // namespace

std::optional<u64> declared_mesh_bytes(std::span<const u8> dxil) {
  const auto c = Container::parse(dxil);
  if (!c) return std::nullopt;
  const auto* psv = c->part(fourcc::kPsv0);
  const auto* osg = c->part(fourcc::kOsg1);
  const auto* psg = c->part(fourcc::kPsg1);
  if (!psv || !osg || !psg) return std::nullopt;
  // The emitter writes a PSV version 2 header followed by binding data.
  const auto size = ::larp::shader::detail::u32_at(psv->data, 0);
  if (!size || *size != 48 || psv->data.size() < 4 + *size) return std::nullopt;
  const auto info = psv->data.subspan(4, *size);
  if (info[24] != static_cast<u8>(ShaderKind::Mesh)) return std::nullopt;
  const auto vertices = ::larp::shader::detail::u16_at(info, 12);
  const auto primitives = ::larp::shader::detail::u16_at(info, 14);
  if (!vertices || !primitives || *vertices > 256 || *primitives > 256) return std::nullopt;
  const auto outputs = signature(osg->data);
  const auto prims = signature(psg->data);
  if (!outputs || !prims || outputs->size() != info[29] || prims->size() != info[30]) return std::nullopt;
  return container::mesh_output_bytes(*outputs, *prims, *vertices, *primitives);
}

std::optional<MeshPair> link_mesh(std::span<const u8> mesh, std::span<const u8> pixel, bool pack_columns,
                                  bool quad_masked) {
  if (link_request || !translation_options().sdk_layout) return std::nullopt;
  LinkRequest request;
  request.pack_columns = pack_columns;
  struct Reset {
    ~Reset() { link_request = nullptr; }
  } reset;
  link_request = &request;
  auto ps = quad_masked ? translate_quad_masked(pixel) : translate(pixel);
  // A different discard strategy is not an interface-only specialization.
  const bool fell_back = live_quads_fell_back().has_value();
  if (!ps || ps->dxil.empty() || fell_back || !request.applied ||
      (request.omitted.empty() && request.narrowed.empty()))
    return std::nullopt;
  request.pixel = false;
  request.applied = false;
  auto ms = translate(mesh);
  if (!ms || ms->dxil.empty() || !request.applied) return std::nullopt;
  return MeshPair{std::move(*ms), std::move(*ps), request.omitted.size()};
}
}  // namespace larp::shader::emit

namespace larp::shader::emit::shader {
namespace {

using bitcode::Bin;
using bitcode::Cast;
using container::Binding;
using container::Psv;

using Ops = std::vector<std::optional<Md>>;

// See set_view_heap_limit.
std::atomic<u32> g_view_limit{0};
// See set_view_title_limit.
std::atomic<u32> g_title_limit{0};

constexpr u32 kLoopReportMark = 0x4c4f'4f50;

// The passes that run over the module in `finish` (bitcode/opt.rs MODULE).
constexpr u32 kOptModule = kOptDead | kOptFold | kOptReuse | kOptFacts | kOptLoads | kOptFixed;

constexpr u32 next_multiple_of(u32 x, u32 n) noexcept {
  const u32 r = x % n;
  return r == 0 ? x : x + (n - r);
}

u32 product(const std::array<u32, 3>& t) noexcept { return t[0] * t[1] * t[2]; }

void put_u32(std::vector<u8>& out, u32 v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<u8>(v >> (8 * i)));
}

}  // namespace

u32 heap_view_slot() noexcept { return view_title_limit() + 1; }

u32 loop_report_slot() noexcept { return heap_view_slot() + 1; }

std::pair<u32, std::array<u32, 4>> loop_report_entry(u64 hash, u32 offset) noexcept {
  const u32 hi = static_cast<u32>(hash >> 32);
  const u32 lo = static_cast<u32>(hash);
  const u32 entry = (lo ^ (offset * 0x9e37'79b1u)) & (kLoopReportEntries - 1);
  return {entry, {hi, lo, offset, hi ^ lo ^ offset ^ kLoopReportMark}};
}

std::optional<std::pair<u64, u32>> loop_report_read(std::array<u32, 4> d) noexcept {
  if (d[3] != (d[0] ^ d[1] ^ d[2] ^ kLoopReportMark)) return std::nullopt;
  return std::pair<u64, u32>{u64{d[0]} << 32 | u64{d[1]}, d[2]};
}

void set_view_heap_limit(u32 null_slot) noexcept { g_view_limit.store(null_slot, std::memory_order_relaxed); }

u32 view_heap_limit() noexcept { return g_view_limit.load(std::memory_order_relaxed); }

void set_view_title_limit(u32 null_slot) noexcept { g_title_limit.store(null_slot, std::memory_order_relaxed); }

u32 view_title_limit() noexcept { return g_title_limit.load(std::memory_order_relaxed); }

bool Shader::flat_group() const noexcept {
  if (threads && wave_size && !mesh) {
    const auto& tg = *threads;
    const u32 wave = *wave_size;
    return wave != 0 && tg[0] % wave != 0 && product(tg) % wave == 0;
  }
  return false;
}

std::optional<std::array<u32, 3>> Shader::host_threads() const noexcept {
  if (!threads) return std::nullopt;
  const auto& tg = *threads;
  if (flat_group()) return std::array<u32, 3>{product(tg), 1, 1};
  return tg;
}

Shader::Shader(bool pixel_) : pixel(pixel_) {
  const Ty void_ = m.void_ty();
  const Ty i1 = m.int_ty(1);
  const Ty i8 = m.int_ty(8);
  const Ty i32t = m.int_ty(32);
  const Ty f32t = m.float_ty();
  const Ty i8p = m.ptr(i8);
  const Ty handle = m.named_struct("dx.types.Handle", {i8p});
  const Ty props = m.named_struct("dx.types.ResourceProperties", {i32t, i32t});
  const Ty bind = m.named_struct("dx.types.ResBind", {i32t, i32t, i32t, i8});
  const Ty cbuf_ret = m.named_struct("dx.types.CBufRet.i32", {i32t, i32t, i32t, i32t});
  const Ty res_ret = m.named_struct("dx.types.ResRet.f32", {f32t, f32t, f32t, f32t, i32t});
  const Ty main_ty = m.func_ty(void_, {});
  m.ptr(main_ty);
  main_ = m.function("main", main_ty, std::nullopt, true);
  entry = m.new_block();
  t = Types{void_, i1, i32t, f32t, handle, props, bind, cbuf_ret, res_ret};
}

const char* Shader::pair_lanes(u32 mode) {
  static constexpr const char* kNot =
      "lane pairs: not a compute program of whole 64-lane waves without group memory";
  if (!threads || !wave_size || mesh) return kNot;
  const u32 group = product(*threads);
  if (!(*wave_size == 64 && group % 64 == 0 && lds_dwords == 0 && !lds_)) return kNot;
  std::optional<Module::Counter> counter;
  if (group > 64) {
    lds_dwords = 1;
    const V memory = lds();
    counter = Module::Counter{memory, 0, mode};
  }
  if (const char* why = m.pair_lanes(counter)) return why;
  threads = std::array<u32, 3>{group / 2, 1, 1};
  wave_size = 32;
  flags |= flags::kWaveOps;
  return nullptr;
}

V Shader::lds() {
  trace::record_rule(trace::RuleId::LowerLds);
  if (lds_) return *lds_;
  const Ty arr = m.array(lds_dwords, t.i32);
  const V g = m.global("lds", arr, 3);
  lds_ = g;
  return g;
}

V Shader::op(usize block, std::string_view name, Attr attr, Ty ret, u32 opcode, std::span<const V> args) {
  // A buffer offset or element index stays below 2 GiB of bytes. Offsets the
  // title computes from data wrap to near 2^32 (a record before the first,
  // `(x - 1) * stride`); the console reads zeros there and so does a host
  // that bounds the access, but NVIDIA's card under vkd3d-proton adds such an
  // offset to the buffer's address without bounding it: an MMU fault on
  // memory that is no buffer's, a submission that never ends, and the title's
  // watchdog (its breadcrumbs named a different program every run; the base
  // project's pull requests 526 and 542 measured the same on an RTX 5090).
  // Clamped, the access is still past every host buffer, which is bounded as
  // before.
  std::vector<V> bounded;
  switch (opcode) {
    // rawBufferLoad, rawBufferStore: bytes. bufferLoad, bufferStore: elements
    // of at most 16 bytes. atomicCompareExchange, atomicBinOp: the first
    // coordinate.
    case 139:
    case 140:
    case 68:
    case 69:
    case 79:
    case 78: {
      const usize at = opcode == 78 ? 2 : 1;
      const u32 most = (opcode == 68 || opcode == 69) ? 0x07ff'ffffu : 0x7fff'ffc0u;
      const Ty i32t = t.i32;
      if (args.size() > at && m.type_of(args[at]) == i32t) {
        const V last = m.i32_const(most);
        const std::array<V, 2> pair{args[at], last};
        const V v = op(block, "binary.i32", Attr::ReadNone, i32t, 40, std::span<const V>(pair));
        bounded.assign(args.begin(), args.end());
        bounded[at] = v;
        args = bounded;
      }
      break;
    }
    default:
      break;
  }
  return emit_op(block, name, attr, ret, opcode, args);
}

V Shader::table_row(usize block, V handle, V base, u32 row) {
  // HostHeap::heap_view only encodes offsets in [0, kConstantsReach].
  // Standalone views start at zero. Bound the base even if the descriptor
  // is malformed, then add a static offset in the remaining address room.
  const bool shared = shared_row_bound(row);
  if (shared) {
    base = op(block, "binary.i32", Attr::ReadNone, t.i32, 40,
              {base, m.i32_const(static_cast<u32>(kConstantsReach))});
  }
  const V byte = m.bin(block, Bin::Add, base, m.i32_const(row << 4));
  const std::array args{handle, byte, m.undef(t.i32), m.i8_const(15), m.i32_const(4)};
  if (!shared) return op(block, "rawBufferLoad.f32", Attr::ReadOnly, t.res_ret, 139, args);
  return emit_op(block, "rawBufferLoad.f32", Attr::ReadOnly, t.res_ret, 139, args);
}

V Shader::table_slot(usize block, V address) {
  // (address >> 5) * 4 is at most 0x1ffffffc for every 32-bit input.
  const V index = m.bin(block, Bin::LShr, address, m.i32_const(5));
  const V byte = m.bin(block, Bin::Shl, index, m.i32_const(2));
  const V h = root_srv_handle(kSlotTables);
  const std::array args{h, byte, m.undef(t.i32), m.i8_const(1), m.i32_const(4)};
  return emit_op(block, "rawBufferLoad.f32", Attr::ReadOnly, t.res_ret, 139, args);
}

V Shader::emit_op(usize block, std::string_view name, Attr attr, Ty ret, u32 opcode, std::span<const V> args) {
  V f{};
  if (const auto found = m.existing_dx_op(name, ret, t.i32, args)) {
    f = *found;
  } else {
    std::vector<Ty> params;
    params.reserve(1 + args.size());
    params.push_back(t.i32);
    for (const V a : args) params.push_back(m.type_of(a));
    const Ty fty = m.func_ty(ret, std::move(params));
    m.ptr(fty);
    std::string full = "dx.op.";
    full += name;
    f = m.function(full, fty, attr, false);
  }
  std::vector<V> all;
  all.reserve(1 + args.size());
  all.push_back(m.i32_const(opcode));
  all.insert(all.end(), args.begin(), args.end());
  return m.call(block, f, std::move(all));
}

V Shader::user_data_handle() {
  const std::array<V, 4> fields{
      m.i32_const(0),
      m.i32_const(0),
      m.i32_const(kUserDataSpace),
      m.i8_const(2),  // CBV
  };
  const V bind = m.aggregate(t.bind, fields);
  const usize block = entry;
  const V i = m.i32_const(0);
  const V f = m.bool_const(false);
  const V h = op(block, "createHandleFromBinding", Attr::ReadNone, t.handle, 217, {bind, i, f});
  // The size is known in `finish`, which fixes this placeholder.
  return annotate(block, h, 13, 0xFFFF'FFFFu);
}

V Shader::root_cbv_handle(u8 slot, bool table) {
  auto& handles = table ? table_cbvs : root_cbvs;
  const u32 space = table ? resource::kTableCbvSpace : kRootCbvSpace;
  for (const auto& r : handles) {
    if (r.first == slot) return r.second;
  }
  const V r = m.i32_const(u32{slot});
  const std::array<V, 4> fields{r, r, m.i32_const(space), m.i8_const(2)};
  const V bind = m.aggregate(t.bind, fields);
  const V f = m.bool_const(false);
  const usize block = entry;
  V h = op(block, "createHandleFromBinding", Attr::ReadNone, t.handle, 217, {bind, r, f});
  h = annotate(block, h, 13, 65536);
  handles.emplace_back(slot, h);
  return h;
}

V Shader::root_srv_handle(u8 slot) {
  for (const auto& r : root_srvs) {
    if (r.first == slot) return r.second;
  }
  const V r = m.i32_const(u32{slot});
  const std::array<V, 4> fields{r, r, m.i32_const(kRootCbvSpace), m.i8_const(0)};
  const V bind = m.aggregate(t.bind, fields);
  const V f = m.bool_const(false);
  const usize block = entry;
  V h = op(block, "createHandleFromBinding", Attr::ReadNone, t.handle, 217, {bind, r, f});
  h = annotate(block, h, 11, 0);
  flags |= flags::kRawBuffers;
  root_srvs.emplace_back(slot, h);
  return h;
}

V Shader::rtas_handle(u8 slot) {
  for (const auto& r : root_srvs) {
    if (r.first == slot) return r.second;
  }
  const V r = m.i32_const(u32{slot});
  const std::array<V, 4> fields{r, r, m.i32_const(kRootCbvSpace), m.i8_const(0)};
  const V bind = m.aggregate(t.bind, fields);
  const V f = m.bool_const(false);
  const usize block = entry;
  V h = op(block, "createHandleFromBinding", Attr::ReadNone, t.handle, 217, {bind, r, f});
  // (shape 16: a ray-tracing structure)
  h = annotate(block, h, 16, 0);
  flags |= flags::kRawBuffers | flags::kRaytracingTier11;
  root_srvs.emplace_back(slot, h);
  return h;
}

V Shader::root_uav_handle(u8 slot) {
  for (const auto& r : root_uavs) {
    if (r.first == slot) return r.second;
  }
  const V r = m.i32_const(u32{slot});
  const std::array<V, 4> fields{r, r, m.i32_const(kRootCbvSpace), m.i8_const(1)};
  const V bind = m.aggregate(t.bind, fields);
  const V f = m.bool_const(false);
  const usize block = entry;
  V h = op(block, "createHandleFromBinding", Attr::ReadNone, t.handle, 217, {bind, r, f});
  h = annotate(block, h, 11 | 0x1000, 0);
  flags |= flags::kRawBuffers;
  root_uavs.emplace_back(slot, h);
  return h;
}

V Shader::sampler_handle(usize block, u32 n) {
  const std::array<V, 4> fields{
      m.i32_const(n),
      m.i32_const(n),
      m.i32_const(kSamplerSpace),
      m.i8_const(3),  // sampler
  };
  const V bind = m.aggregate(t.bind, fields);
  const V i = m.i32_const(n);
  const V f = m.bool_const(false);
  const V h = op(block, "createHandleFromBinding", Attr::ReadNone, t.handle, 217, {bind, i, f});
  // (the Rust's release shift: the amount modulo 64)
  const u32 cmp = ((cmp_samplers >> (n & 63)) & 1) != 0 ? 0x8000u : 0u;
  return annotate(block, h, 14 | cmp, 0);
}

V Shader::annotate(usize block, V h, u32 props0, u32 props1) {
  const std::array<V, 2> fields{m.i32_const(props0), m.i32_const(props1)};
  const V p = m.aggregate(t.props, fields);
  return op(block, "annotateHandle", Attr::ReadNone, t.handle, 216, {h, p});
}

V Shader::heap_handle(usize block, V index, bool sampler, bool nonuniform, std::pair<u32, u32> props) {
  // Adapted from dana's AMD shader port e63f5f133 and iceboerg00/larp-amd 5d7f95f.
  // Work around AMD compiler faults with uniform indices held in vector
  // registers. Read the first active lane before either heap clamp.
  if (heap_first_lane && pixel && !nonuniform && index.kind != V::Const && !emit::detail::lane_pairs) {
    flags |= flags::kWaveOps;
    index = op(block, "waveReadLaneFirst.i32", Attr::NoUnwind, t.i32, 118, {index});
  }
  // a view index past the host heap (set_view_heap_limit) reads its null slot instead
  const u32 limit = g_view_limit.load(std::memory_order_relaxed);
  // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
  if (!sampler && limit != 0) {
    const V null = m.i32_const(limit);
    const Ty i32t = t.i32;
    index = op(block, "binary.i32", Attr::ReadNone, i32t, 40, {index, null});
  } else if (sampler) {
    // A sampler heap has at most 2,048 samplers on any host: an index past
    // that (a number read from memory the host has not got yet) stays inside
    // the largest heap there is.
    // shortcut: not the bound heap's own count, which a title heap smaller
    // than 2,048 would need.
    const V last = m.i32_const(2047);
    const Ty i32t = t.i32;
    index = op(block, "binary.i32", Attr::ReadNone, i32t, 40, {index, last});
  }
  flags |= sampler ? flags::kSamplerHeap : flags::kResourceHeap;
  const V s = m.bool_const(sampler);
  const V n = m.bool_const(nonuniform);
  const V h = op(block, "createHandleFromHeap", Attr::ReadNone, t.handle, 218, {index, s, n});
  // a UAV (bit 12) of a program of ordered views: rasterizer ordered (bit 13)
  u32 props0 = props.first;
  if (ordered_views && (props.first & 0x1000) != 0) {
    flags |= flags::kRovs;
    props0 = props.first | 0x2000;
  }
  return annotate(block, h, props0, props.second);
}

void Shader::report_loop(usize block, u64 hash, u32 offset) {
  const auto [entry_index, d] = loop_report_entry(hash, offset);
  const V slot = m.i32_const(loop_report_slot());
  const V s = m.bool_const(false);
  const V n = m.bool_const(false);
  V h = op(block, "createHandleFromHeap", Attr::ReadNone, t.handle, 218, {slot, s, n});
  // (a raw buffer, writable)
  h = annotate(block, h, 11 | 0x1000, 0);
  flags |= flags::kResourceHeap | flags::kRawBuffers;
  const V at = m.i32_const(entry_index * 16);
  const V undef = m.undef(t.i32);
  const V d0 = m.i32_const(d[0]);
  const V d1 = m.i32_const(d[1]);
  const V d2 = m.i32_const(d[2]);
  const V d3 = m.i32_const(d[3]);
  const V all = m.i8_const(15);
  const V align = m.i32_const(4);
  const Ty void_ = t.void_;
  op(block, "rawBufferStore.i32", Attr::NoUnwind, void_, 140, {h, at, undef, d0, d1, d2, d3, all, align});
}

void Shader::kill_by_quad_mask(usize block, usize position, V mask) {
  inputs[position].usage |= 0b11;
  const V one = m.i32_const(1);
  const auto parity = [&](u8 col) {
    const std::array<V, 4> args{
        m.i32_const(static_cast<u32>(position)),
        m.i32_const(0),
        m.i8_const(col),
        m.undef(t.i32),
    };
    const V f = op(block, "loadInput.f32", Attr::ReadNone, t.f32, 4, std::span<const V>(args));
    const V i = m.cast(block, Cast::FpToUi, f, t.i32);
    return m.bin(block, Bin::And, i, one);
  };
  const V x = parity(0);
  V y = parity(1);
  y = m.bin(block, Bin::Shl, y, one);
  const V bit = m.bin(block, Bin::Or, x, y);
  const V shifted = m.bin(block, Bin::LShr, mask, bit);
  const V keep = m.bin(block, Bin::And, shifted, one);
  const V zero = m.i32_const(0);
  const V kill = m.cmp(block, bitcode::pred::kEq, keep, zero);
  op(block, "discard", Attr::NoUnwind, t.void_, 82, {kill});
}

std::vector<u8> Shader::finish() {
  trace::record_rule(trace::RuleId::BitcodeContainerEmit);
  // Pixel reads must still be checked before dead code elimination.
  const bool link_mesh_outputs = link_request && !link_request->pixel;
  if (link_request && link_request->pixel && (!pixel || !specialize(*link_request, m, inputs))) return {};
  if (link_mesh_outputs && !mesh) return {};
  const bool sdk = translation_options().sdk_layout;
  if (sdk && pixel) {
    // A packed row must have a single interpolation mode. Unread
    // floating-point fields keep the default linear declaration even
    // when a live neighbor uses constant interpolation. Change only
    // these unused fields and never touch sample-frequency inputs.
    for (auto& unused : inputs) {
      if (!unused.row || unused.kind != 0 || unused.comp != 9 || unused.usage != 0 || unused.interp != 2) continue;
      const bool flat = std::ranges::any_of(inputs, [&](const SigElement& other) {
        return other.row == unused.row && other.usage != 0 && other.interp == 1;
      });
      if (flat) unused.interp = 1;
    }
  }
  const u32 ud_size = next_multiple_of(user_data * 4, 16);
  fix_user_data_size(ud_size);
  // The clean-up, before anything is declared about the code: a feature whose
  // last use it removed must not be declared (the validator compares the
  // flags with what the code uses).
  u32 passes = shader_opt() & (kOptModule | kOptFuse | kOptGuards | kOptZeroPair | kOptLoopTables | kOptDynamicSmem | kOptDefer | kOptReadSpans | kOptScaled);
  if (host_nvidia()) passes |= shader_opt() & kOptSaturate;
  if (mesh && threads && product(*threads) == 128 && mesh->max_vertices == 128 &&
      mesh->max_primitives == 128 && prims.empty()) passes |= shader_opt() & kOptLiveMesh;
  if (passes != 0) m.optimise(passes);
  if (link_mesh_outputs) {
    // Keep the original uses through arithmetic optimization. Removing a
    // store earlier can change signed-zero decisions for surviving outputs.
    if (!specialize(*link_request, m, outputs)) return {};
    if (container::mesh_output_bytes(outputs, prims, mesh->max_vertices, mesh->max_primitives) >
        container::kMeshOutputLimit) return {};
    if (passes & kOptDead) m.optimise(kOptDead);
  }
  if (passes != 0) {
    const auto used = m.usage();
    const std::pair<u64, bool> table[] = {
        {flags::kWaveOps, used.wave_ops},
        {flags::kNative16, used.native16},
        {flags::kInt64, used.int64},
        {flags::kTypedUavLoads, used.typed_uav_loads},
        {flags::kResourceHeap, used.heap_views},
        {flags::kSamplerHeap, used.heap_samplers},
        {flags::kAtomicTyped64 | flags::kAtomicHeap64, used.atomic64},
    };
    for (const auto& [flag, is_used] : table) {
      if (!is_used) flags &= ~flag;
    }
  }
  std::optional<Md> resources;
  std::vector<Binding> bindings;
  const auto i32c = [&](u32 v) {
    const V c = m.i32_const(v);
    return m.md_value(c);
  };
  if (user_data > 0 || samplers > 0 || !root_cbvs.empty() || !table_cbvs.empty() ||
      !root_srvs.empty() || !root_uavs.empty()) {
    const Md empty = m.md_str("");
    std::optional<Md> cbvs;
    Ops cbv_list;
    if (user_data > 0) {
      const Ty arr = m.array(next_multiple_of(user_data, 4), t.i32);
      const Ty ty = m.named_struct("UserData", {arr});
      const Ty p = m.ptr(ty);
      const V u = m.undef(p);
      // (a braced list: its elements are made left to right)
      Ops ops{
          i32c(0), m.md_value(u), empty, i32c(kUserDataSpace), i32c(0), i32c(1), i32c(ud_size), std::nullopt,
      };
      cbv_list.emplace_back(m.md_node(std::move(ops)));
      bindings.push_back(Binding{2, kUserDataSpace, 0, 13});
    }
    const Ty blob = m.array(16384, t.i32);
    const Ty cbv_ty = m.named_struct("RootCbv", {blob});
    const Ty cbv_ptr = m.ptr(cbv_ty);
    const V cbv_undef = m.undef(cbv_ptr);
    for (const bool table : {false, true}) {
      const u32 space = table ? resource::kTableCbvSpace : kRootCbvSpace;
      for (const auto& entry_slot : table ? table_cbvs : root_cbvs) {
        const u8 slot = entry_slot.first;
        Ops ops{
            i32c(static_cast<u32>(cbv_list.size())),
            m.md_value(cbv_undef),
            empty,
            i32c(space),
            i32c(u32{slot}),
            i32c(1),
            i32c(65536),
            std::nullopt,
        };
        cbv_list.emplace_back(m.md_node(std::move(ops)));
        bindings.push_back(Binding{2, space, u32{slot}, 13});
      }
    }
    if (!cbv_list.empty()) cbvs = m.md_node(std::move(cbv_list));
    std::optional<Md> srvs;
    if (!root_srvs.empty()) {
      const Ty ty = m.named_struct("struct.ByteAddressBuffer", {t.i32});
      const Ty p = m.ptr(ty);
      const V raw_undef = m.undef(p);
      Ops list;
      const auto srv_slots = root_srvs;
      for (usize n = 0; n < srv_slots.size(); ++n) {
        const u8 slot = srv_slots[n].first;
        // A host ray-tracing structure (emit/sites): shape 16, its element
        // type (tag 0) i32 (4), as the HLSL compiler declares one.
        const bool rtas = sites::is_rtas_slot(slot);
        V u = raw_undef;
        u32 shape = 11;
        std::optional<Md> extra;
        if (rtas) {
          const Ty rt_ty = m.named_struct("struct.RaytracingAccelerationStructure", {t.i32});
          const Ty rt_ptr = m.ptr(rt_ty);
          Ops extra_ops{i32c(0), i32c(4)};
          u = m.undef(rt_ptr);
          shape = 16;
          extra = m.md_node(std::move(extra_ops));
        }
        Ops ops{
            i32c(static_cast<u32>(n)),
            m.md_value(u),
            empty,
            i32c(kRootCbvSpace),
            i32c(u32{slot}),
            i32c(1),
            i32c(shape),
            i32c(0),
            extra,
        };
        list.emplace_back(m.md_node(std::move(ops)));
        bindings.push_back(Binding{4, kRootCbvSpace, u32{slot}, shape});
      }
      srvs = m.md_node(std::move(list));
    }
    std::optional<Md> uavs;
    if (!root_uavs.empty()) {
      const Ty ty = m.named_struct("struct.RWByteAddressBuffer", {t.i32});
      const Ty p = m.ptr(ty);
      const V u = m.undef(p);
      const V no_value = m.bool_const(false);
      const Md no = m.md_value(no_value);
      Ops list;
      const auto uav_slots = root_uavs;
      for (usize n = 0; n < uav_slots.size(); ++n) {
        const u8 slot = uav_slots[n].first;
        // Id, variable, name, space, lower bound, range size, shape (11: raw
        // buffer), globally coherent, counter, rasterizer ordered, no extra
        // properties.
        Ops ops{
            i32c(static_cast<u32>(n)),
            m.md_value(u),
            empty,
            i32c(kRootCbvSpace),
            i32c(u32{slot}),
            i32c(1),
            i32c(11),
            no,
            no,
            no,
            std::nullopt,
        };
        list.emplace_back(m.md_node(std::move(ops)));
        bindings.push_back(Binding{7, kRootCbvSpace, u32{slot}, 11});
      }
      uavs = m.md_node(std::move(list));
    }
    std::optional<Md> sampler_md;
    if (samplers > 0) {
      const Ty ty = m.named_struct("struct.SamplerState", {t.i32});
      const Ty p = m.ptr(ty);
      const V u = m.undef(p);
      Ops list;
      for (u32 n = 0; n < samplers; ++n) {
        const u32 kind = static_cast<u32>((cmp_samplers >> (n & 63)) & 1);
        Ops ops{
            i32c(n),
            m.md_value(u),
            empty,
            i32c(kSamplerSpace),
            i32c(n),
            i32c(1),
            // Sampler kind: 1 comparison.
            i32c(kind),
            std::nullopt,
        };
        list.emplace_back(m.md_node(std::move(ops)));
        bindings.push_back(Binding{1, kSamplerSpace, n, 14});
      }
      sampler_md = m.md_node(std::move(list));
    }
    resources = m.md_node(Ops{srvs, uavs, cbvs, sampler_md});
    // PSV0 lists them as the module does: CBVs, samplers, SRVs, UAVs.
    const auto rank = [](const Binding& b) { return b.kind == 2 ? 0 : b.kind == 1 ? 1 : b.kind == 7 ? 3 : 2; };
    std::stable_sort(bindings.begin(), bindings.end(),
                     [&](const Binding& a, const Binding& b) { return rank(a) < rank(b); });
  }
  if (resources) m.named_md("dx.resources", {*resources});

  const bool graphics = !threads || mesh.has_value();
  if (graphics) {
    // shortcut: every output is declared to depend on every input; the exact
    // sets need a dependence pass. Drivers read this state.
    const auto scalars = [](const std::vector<SigElement>& els) {
      u32 most = 0;
      for (const SigElement& e : els) {
        // (u8 sum, wrapping as the Rust's release build)
        if (e.row) most = std::max(most, *e.row * 4 + u32{static_cast<u8>(e.col + e.cols)});
      }
      return most;
    };
    const u32 ni = scalars(inputs);
    const u32 no = scalars(outputs);
    std::vector<u32> view{ni, no};
    // Mesh shaders have no inputs: then the primitive outputs' count.
    if (mesh) view.push_back(scalars(prims));
    for (u32 i = 0; i < ni; ++i) {
      for (u32 k = 0; k < (no + 31) / 32; ++k) {
        const u32 bits = std::min(no - 32 * k, u32{32});
        view.push_back(bits == 32 ? 0xFFFF'FFFFu : (u32{1} << bits) - 1);
      }
    }
    // A geometry shader lists four streams: the other three have no outputs.
    if (geometry) view.insert(view.end(), {0, 0, 0});
    const Ty arr_ty = m.array(static_cast<u32>(view.size()), t.i32);
    std::vector<V> elems;
    elems.reserve(view.size());
    for (const u32 v : view) elems.push_back(m.i32_const(v));
    const V arr = m.aggregate(arr_ty, elems);
    const Md arr_md = m.md_value(arr);
    const Md view_node = m.md_node(Ops{arr_md});
    m.named_md("dx.viewIdState", {view_node});
  }

  std::optional<Md> sigs;
  if (graphics) {
    const std::optional<Md> ins = signature_md(inputs);
    const std::optional<Md> outs = signature_md(outputs);
    const std::optional<Md> prim_md = signature_md(prims);
    sigs = m.md_node(Ops{ins, outs, prim_md});
  }
  // A pixel shader with an SV_StencilRef output (as DXC collects it).
  if (pixel && std::any_of(outputs.begin(), outputs.end(), [](const SigElement& o) { return o.kind == 20; })) {
    flags |= flags::kStencilRef;
  }
  // A ray query can bind just an acceleration structure (kind 16).
  // Match AMD ray shaders' raw-buffer bit to their static bindings in
  // both layouts. Preserve it for real raw or structured views.
  if (sdk || ((flags & flags::kRaytracingTier11) != 0 && host_amd()))
    flags = flags::sdk_resource_flags(flags, bindings);
  // Entry properties: shader flags (tag 0), geometry state (1), thread-group
  // size (4), wave size (11).
  std::vector<Md> props;
  if (flags != 0) {
    props.push_back(i32c(0));
    const Ty i64t = m.int_ty(64);
    const V f = m.int_const(i64t, static_cast<i64>(flags));
    props.push_back(m.md_value(f));
  }
  if (geometry) {
    // Input primitive (3: triangles), maximum vertices, stream mask, output
    // topology (5: triangle strips), instances.
    props.push_back(i32c(1));
    Ops state{i32c(3), i32c(geometry->max_vertices), i32c(1), i32c(5), i32c(1)};
    props.push_back(m.md_node(std::move(state)));
  }
  if (const auto host = host_threads()) {
    Ops t_ops{i32c((*host)[0]), i32c((*host)[1]), i32c((*host)[2])};
    const Md t_node = m.md_node(std::move(t_ops));
    if (mesh) {
      // Mesh state (tag 9): threads, maximum vertices and primitives,
      // topology, payload bytes.
      props.push_back(i32c(9));
      Ops state{
          i32c(mesh->max_vertices),
          i32c(mesh->max_primitives),
          i32c(u32{mesh->topology}),
          i32c(0),
      };
      Ops node{t_node};
      node.insert(node.end(), state.begin(), state.end());
      props.push_back(m.md_node(std::move(node)));
    } else {
      props.push_back(i32c(4));
      props.push_back(t_node);
    }
  }
  if (wave_size) {
    props.push_back(i32c(11));
    const Md n = i32c(*wave_size);
    props.push_back(m.md_node(Ops{n}));
  }
  std::optional<Md> props_md;
  if (!props.empty()) {
    Ops all;
    all.reserve(props.size());
    for (const Md p : props) all.emplace_back(p);
    props_md = m.md_node(std::move(all));
  }
  const Md main_md = m.md_value(main_);
  const Md main_name = m.md_str("main");
  const Md entry_md = m.md_node(Ops{main_md, main_name, sigs, resources, props_md});

  const Md ident_str = m.md_str("larp");
  const Md ident = m.md_node(Ops{ident_str});
  m.named_md("llvm.ident", {ident});
  const Md one = i32c(1);
  const Md six = i32c(6);
  const Md version = m.md_node(Ops{one, six});
  m.named_md("dx.version", {version});
  m.named_md("dx.valver", {version});
  // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
  std::string_view model = "vs";
  u32 kind = 1;
  if (mesh) {
    model = "ms";
    kind = 13;
  } else if (geometry) {
    model = "gs";
    kind = 2;
  } else if (threads) {
    model = "cs";
    kind = 5;
  } else if (pixel) {
    model = "ps";
    kind = 0;
  }
  const Md model_md = m.md_str(model);
  const Md sm = m.md_node(Ops{model_md, six, six});
  m.named_md("dx.shaderModel", {sm});
  m.named_md("dx.entryPoints", {entry_md});

  // dxil-spirv's structurizer (vkd3d-proton v3.1-83 and later) takes the
  // module as the lowering made it, once every loop has one latch.
  m.single_latches();
  const std::optional<std::vector<u8>> written = m.write();
  // (the Rust panics)
  if (!written) return {};
  const std::vector<u8>& bitcode = *written;
  std::vector<u8> dxil;
  dxil.reserve(24 + bitcode.size());
  put_u32(dxil, kind << 16 | 0x66);
  put_u32(dxil, static_cast<u32>((24 + bitcode.size()) / 4));
  dxil.insert(dxil.end(), {u8{'D'}, u8{'X'}, u8{'I'}, u8{'L'}});
  put_u32(dxil, 0x106);
  put_u32(dxil, 16);
  put_u32(dxil, static_cast<u32>(bitcode.size()));
  dxil.insert(dxil.end(), bitcode.begin(), bitcode.end());

  u64 features = 0;
  if ((flags & flags::kDoubles) != 0) features |= 0x1;
  if ((flags & flags::kStencilRef) != 0) features |= 0x200;
  if ((flags & flags::kTypedUavLoads) != 0) features |= 0x800;
  if ((flags & flags::kRovs) != 0) features |= 0x1000;
  if ((flags & flags::kWaveOps) != 0) features |= 0x4000;
  if ((flags & flags::kNative16) != 0) features |= 0x4'0000;
  if ((flags & flags::kInt64) != 0) features |= 0x8000;
  if ((flags & flags::kBarycentrics) != 0) features |= 0x2'0000;
  if ((flags & flags::kResourceHeap) != 0) features |= 0x200'0000;
  if ((flags & flags::kSamplerHeap) != 0) features |= 0x400'0000;
  if ((flags & flags::kAtomicTyped64) != 0) features |= 0x40'0000;
  if ((flags & flags::kAtomicHeap64) != 0) features |= 0x1000'0000;
  if ((flags & flags::kRaytracingTier11) != 0) features |= 0x10'0000;
  std::array<u8, 8> sfi0{};
  for (usize i = 0; i < 8; ++i) sfi0[i] = static_cast<u8>(features >> (8 * i));
  const std::vector<u8> isg1 = container::signature(inputs, true, sdk);
  const std::vector<u8> osg1 = container::signature(outputs, false, sdk);
  const bool flag =
      pixel ? std::any_of(outputs.begin(), outputs.end(), [](const SigElement& o) { return o.kind >= 17 && o.kind <= 19; })
            : std::any_of(outputs.begin(), outputs.end(), [](const SigElement& o) { return o.kind == 3; });
  Psv psv_in;
  psv_in.stage = static_cast<u8>(kind);
  psv_in.flag = flag && !threads;
  psv_in.inputs = inputs;
  psv_in.outputs = outputs;
  psv_in.prims = prims;
  if (mesh) psv_in.mesh = std::pair<Mesh, u32>{*mesh, lds_dwords * 4};
  if (geometry) psv_in.geometry = geometry->max_vertices;
  psv_in.bindings = bindings;
  psv_in.threads = host_threads().value_or(std::array<u32, 3>{});
  psv_in.wave_size = wave_size;
  const std::vector<u8> psv0 = container::psv(psv_in, sdk);
  const std::array<u8, 20> hash{};
  const std::vector<u8> psg1 = container::signature(prims, false, sdk);
  std::vector<container::Part> parts{
      {{'S', 'F', 'I', '0'}, sfi0},
      {{'I', 'S', 'G', '1'}, isg1},
      {{'O', 'S', 'G', '1'}, osg1},
  };
  if (mesh) parts.push_back({{'P', 'S', 'G', '1'}, psg1});
  parts.push_back({{'P', 'S', 'V', '0'}, psv0});
  parts.push_back({{'H', 'A', 'S', 'H'}, hash});
  parts.push_back({{'D', 'X', 'I', 'L'}, dxil});
  return container::build(parts);
}

void Shader::fix_user_data_size(u32 size) {
  const std::array<V, 2> old_fields{m.i32_const(13), m.i32_const(0xFFFF'FFFFu)};
  const V old = m.aggregate(t.props, old_fields);
  const std::array<V, 2> new_fields{m.i32_const(13), m.i32_const(size)};
  const V to = m.aggregate(t.props, new_fields);
  m.replace_const(old, to);
}

std::optional<Md> Shader::signature_md(const std::vector<SigElement>& elements) {
  if (elements.empty()) return std::nullopt;
  Ops list;
  const auto c32 = [&](u32 v) -> std::optional<Md> {
    const V c = m.i32_const(v);
    return m.md_value(c);
  };
  const auto c8 = [&](u8 v) -> std::optional<Md> {
    const V c = m.i8_const(v);
    return m.md_value(c);
  };
  for (usize id = 0; id < elements.size(); ++id) {
    const SigElement& e = elements[id];
    const std::optional<Md> idx = c32(e.index);
    const std::optional<Md> indices = m.md_node(Ops{idx});
    std::optional<Md> usage;
    if (e.usage != 0) {
      const std::optional<Md> tag = c32(3);
      const std::optional<Md> mask = c32(u32{e.usage});
      usage = m.md_node(Ops{tag, mask});
    }
    Ops ops{
        c32(static_cast<u32>(id)),
        m.md_str(e.name),
        c8(e.comp),
        c8(e.kind),
        indices,
        c8(e.interp),
        c32(1),
        c8(e.cols),
        c32(e.row.value_or(0xFFFF'FFFFu)),
        c8(e.row ? e.col : u8{0xFF}),
        usage,
      };
    list.emplace_back(m.md_node(std::move(ops)));
  }
  return m.md_node(std::move(list));
}

}  // namespace larp::shader::emit::shader
