// mips.rs on the host's device: handles and their changes, reads landing in
// transient buffers, the detiling, the card copies of the levels kept, the
// store of kept textures, loaded handles; and its helpers with no host (the
// Rust's own tests of the kept side's ceiling among them).
#include <windows.h>
#include <d3d12.h>

#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "check.h"
#include "larp/gpu/descriptor.h"
#include "larp/gpu/formats.h"
#include "larp/gpu/frame.h"
#include "larp/gpu/mips.h"
#include "larp/gpu/neo.h"
#include "larp/gpu/neo_card.h"
#include "larp/gpu/texevents.h"
#include "larp/gpu/texheap.h"

using namespace larp;
namespace mp = larp::gpu::mips;
namespace md = larp::gpu::mips::detail;
namespace tx = larp::gpu::texevents;
namespace rs = larp::gpu::resource;
namespace ds = larp::gpu::descriptor;
namespace fr = larp::gpu::frame;

#define CK(...) CHECK((__VA_ARGS__))

namespace {

ID3D12Device* g_device = nullptr;
std::map<ID3D12Resource*, u8*> g_uploads;

bool host_device() {
  if (g_device != nullptr) return true;
  const HMODULE module = LoadLibraryExW(L"d3d12.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (module == nullptr) return false;
  using Create = HRESULT(WINAPI*)(IUnknown*, D3D_FEATURE_LEVEL, REFIID, void**);
  const auto create = reinterpret_cast<Create>(reinterpret_cast<void*>(GetProcAddress(module, "D3D12CreateDevice")));
  if (create == nullptr) return false;
  return SUCCEEDED(create(nullptr, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), reinterpret_cast<void**>(&g_device))) &&
         g_device != nullptr;
}

bool upload_buffer(u64 bytes, ID3D12Resource** buffer, u8** data) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_UPLOAD;
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  d.Width = bytes;
  d.Height = 1;
  d.DepthOrArraySize = 1;
  d.MipLevels = 1;
  d.SampleDesc.Count = 1;
  d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  ID3D12Resource* made = nullptr;
  if (FAILED(g_device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                               __uuidof(ID3D12Resource), reinterpret_cast<void**>(&made))))
    return false;
  void* at = nullptr;
  if (FAILED(made->Map(0, nullptr, &at))) {
    made->Release();
    return false;
  }
  g_uploads[made] = static_cast<u8*>(at);
  *buffer = made;
  *data = static_cast<u8*>(at);
  return true;
}

// The hooks of a host with the device and a card with room; false: this
// machine has none.
bool with_host() {
  if (!host_device()) return false;
  rs::ResourceHooks resource;
  resource.host_device = [] { return g_device; };
  resource.texheap_texture = [](const rs::ResourceDesc* desc, u32 state) -> ID3D12Resource* {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    ID3D12Resource* made = nullptr;
    const HRESULT hr = g_device->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, reinterpret_cast<const D3D12_RESOURCE_DESC*>(desc),
        static_cast<D3D12_RESOURCE_STATES>(state), nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&made));
    return SUCCEEDED(hr) ? made : nullptr;
  };
  rs::set_resource_hooks(resource);
  tx::TexeventsHooks hooks;
  hooks.host_device = [] { return g_device; };
  hooks.host_retire = [](ID3D12Resource* texture) { texture->Release(); };
  hooks.host_upload_buffer = &upload_buffer;
  tx::set_texevents_hooks(hooks);
  mp::MipsHooks card;
  card.cardmem_figures = [](mp::CardFigures* out) {
    *out = mp::CardFigures{u64{1} << 30, u64{7680} << 20, u64{512} << 20};
    return true;
  };
  mp::set_mips_hooks(card);
  md::reset();
  tx::detail::reset();
  return true;
}

void without_host() {
  md::reset();
  tx::detail::reset();
  mp::set_mips_hooks({});
  tx::set_texevents_hooks({});
  rs::set_resource_hooks({});
}

rs::Words tex2d(u64 width, u32 height, u32 format, u16 mips) {
  rs::ResourceDesc d{};
  d.dimension = gpu::formats::kTexture2d;
  d.width = width;
  d.height = height;
  d.depth_or_array_size = 1;
  d.mip_levels = mips;
  d.format = format;
  d.sample_count = 1;
  rs::Words w;
  std::memcpy(w.data(), &d, sizeof d);
  return w;
}

// A 2D shader view of the texture `key` at `address`, from level `first`.
ds::View view_at(const rs::Words& key, u64 address, u32 first = 0) {
  ds::Placed p;
  p.resource = key;
  p.desc[0] = key[8];
  p.desc[1] = 4;
  p.desc[4] = first;
  p.desc[5] = ~u32{0};
  p.desc[10] = static_cast<u32>(address);
  p.desc[11] = static_cast<u32>(address >> 32);
  return ds::View{p};
}

std::vector<u8> pattern(usize n, u8 salt) {
  std::vector<u8> bytes(n);
  for (usize i = 0; i < n; ++i) bytes[i] = static_cast<u8>((i * 31) ^ (i >> 8) ^ salt);
  return bytes;
}

// Level `level` of slice 0 of `tiled` as plain rows of RGBA8.
std::vector<u8> plain(const tex::Layout& layout, const std::vector<u8>& tiled, u32 level) {
  const tex::Mip& m = layout.mips[level];
  const usize row_bytes = usize{m.width} * layout.desc.element_bytes;
  std::vector<u8> out(row_bytes * m.height);
  if (!layout.detile(tiled, level, 0, out, row_bytes, out.size()).has_value()) out.clear();
  return out;
}

// Whether the upload `op` holds `expected` (tight rows of `row_bytes`) for
// subresource `sub`.
bool uploaded(const mp::Op& op, u32 sub, const std::vector<u8>& expected, usize row_bytes) {
  const auto mapped = g_uploads.find(op.buffer.get());
  if (mapped == g_uploads.end() || expected.empty()) return false;
  for (const auto& [s, f] : op.copies) {
    if (s != sub) continue;
    for (usize row = 0; row * row_bytes < expected.size(); ++row)
      if (std::memcmp(mapped->second + f.offset + row * f.row_pitch, expected.data() + row * row_bytes, row_bytes) != 0)
        return false;
    return true;
  }
  return false;
}

// One read of `handle` for [offset, offset + len) of `memory`, landed whole.
void read_whole(u64 handle, const std::vector<u8>& memory, u64 offset, u64 len) {
  u8* const at = mp::read_into(handle, offset, len);
  mp::Destination d = mp::destination(reinterpret_cast<usize>(at), static_cast<usize>(len));
  if (d.kind != mp::Destination::Kind::Buffer) return;
  std::memcpy(d.hold.data(), memory.data() + offset, static_cast<usize>(len));
  mp::landed(std::move(d), true);
}

void frames(u32 n) {
  u64 token = 0;
  for (u32 i = 0; i < n; ++i) (void)fr::wait(nullptr, fr::kOrigin, 1000, nullptr, 0, &token);
}

}  // namespace

TEST(gpu_mips_the_mip_ceiling_scales_with_the_target_and_honours_explicit_limits) {
  constexpr u64 kMib = u64{1} << 20;
  CK(md::kept_limit(0, std::nullopt) == 128 * kMib);
  CK(md::kept_limit(7680 * kMib, std::nullopt) == 320 * kMib);
  CK(md::kept_limit(~u64{0}, std::nullopt) == 512 * kMib);
  CK(md::kept_limit(7680 * kMib, 0) == 0);
  CK(md::kept_limit(7680 * kMib, 1024 * kMib) == 1024 * kMib);
  // With no card budget only an explicit limit keeps anything.
  CK(md::kept_limit(std::nullopt, std::nullopt) == 0);
  CK(md::kept_limit(std::nullopt, 256 * kMib) == 256 * kMib);
  CK(md::kept_limit(std::nullopt, 0) == 0);
}

TEST(gpu_mips_the_cap_is_megabytes_and_unset_or_unreadable_is_no_cap) {
  CK(!md::parse_kept_cap(std::nullopt));
  CK(!md::parse_kept_cap("") && !md::parse_kept_cap("lots") && !md::parse_kept_cap("-1"));
  CK(md::parse_kept_cap(" 512 ") == u64{512} << 20);
  CK(md::parse_kept_cap("0") == u64{0});
  // Never overflows.
  CK(md::parse_kept_cap("18446744073709551615") == u64{1} << 40);
}

TEST(gpu_mips_bytes_landing_in_a_buffer_count_once) {
  std::map<usize, usize> landed;
  CK(md::cover(landed, 10, 20) == std::pair<usize, bool>(10, false));
  CK(md::cover(landed, 30, 40) == std::pair<usize, bool>(10, false));
  // Touching ranges join; bytes brought again are said and not counted.
  CK(md::cover(landed, 20, 30) == std::pair<usize, bool>(10, false) && landed.size() == 1);
  CK(md::cover(landed, 15, 45) == std::pair<usize, bool>(5, true));
  CK(md::cover(landed, 0, 5) == std::pair<usize, bool>(5, false) && landed.size() == 2);
  CK(landed == (std::map<usize, usize>{{0, 5}, {10, 45}}));
}

TEST(gpu_mips_a_whole_handle_is_read_detiled_and_shown) {
  if (!with_host()) return;
  const rs::Words desc = tex2d(64, 64, 28, 7);
  const rs::Words key = rs::placed_desc_key(desc);
  const auto layout = rs::placed_layout(key);
  REQUIRE(layout.has_value());
  const usize size = static_cast<usize>(layout->size);
  const std::vector<u8> memory = pattern(size, 3);
  // With no buffer a destination is title memory.
  CK(mp::destination(0x1234, 16).kind == mp::Destination::Kind::Title);
  mp::Range range;
  range.texinfo = 0x1000;
  range.desc = desc;
  range.size = size;
  range.cpu_read = true;
  const u64 handle = mp::hand_out(range);
  REQUIRE(mp::is_handle(handle) && handle != mp::kHandle);
  CK(md::sizes().handles == 1 && mp::wants_reads(handle) && !mp::is_loaded(handle));
  u8* const at = mp::read_into(handle, 0, size);
  REQUIRE(at != nullptr);
  CK(md::sizes().buffers == 1 && mp::reads_pending(handle));
  const usize start = reinterpret_cast<usize>(at), half = size / 2;
  CK(mp::destination(static_cast<usize>(handle), 8).kind == mp::Destination::Kind::Refused);
  CK(mp::destination(start + size - 4, 8).kind == mp::Destination::Kind::Refused);
  mp::Destination first = mp::destination(start, half);
  mp::Destination second = mp::destination(start + half, size - half);
  REQUIRE(first.kind == mp::Destination::Kind::Buffer && second.kind == mp::Destination::Kind::Buffer);
  CK(first.hold.data() == at && second.hold.data() == at + half);
  std::memcpy(first.hold.data(), memory.data(), half);
  std::memcpy(second.hold.data(), memory.data() + half, size - half);
  mp::issued(handle);
  CK(mp::take().empty());
  // The requests end in any order; the change is complete with the last byte.
  mp::landed(std::move(second), true);
  CK(mp::reads_pending(handle) && md::sizes().buffers == 1);
  mp::landed(std::move(first), true);
  CK(!mp::reads_pending(handle) && md::sizes().buffers == 0);
  const std::vector<mp::Op> ops = mp::take();
  REQUIRE(ops.size() == 2 && ops[0].kind == mp::Op::Kind::Upload && ops[1].kind == mp::Op::Kind::Shows);
  CK(ops[0].copies.size() == 7 && ops[0].into == ops[1].into && ops[1].handle == handle);
  for (u32 level = 0; level < 7; ++level) {
    const std::vector<u8> expected = plain(*layout, memory, level);
    CK(uploaded(ops[0], level, expected, usize{layout->mips[level].width} * 4));
  }
  // The registry shows the texture at the handle.
  CK(tx::lookup(view_at(key, handle)).hosted == ops[1].into);
  // The CPU reader's image of level 0.
  const auto image = mp::cpu_image(handle);
  REQUIRE(image.has_value());
  CK(*image->bytes == plain(*layout, memory, 0) && image->width == 64 && image->height == 64 && image->row_bytes == 256 &&
     image->rows == 64 && image->depth == 1);
  CK(md::wrong(md::kPlace) == 0 && md::wrong(md::kOutside) == 2);
  // Released: the handle names no record, and its entry is gone.
  mp::release(handle);
  CK(md::sizes().handles == 0 && md::wrong(md::kStale) == 0);
  CK(!tx::lookup(view_at(key, handle)).ok());
  mp::release(handle);
  CK(md::wrong(md::kStale) == 1 && mp::wants_reads(handle));
  // The next handle of the index has another generation.
  const u64 next = mp::hand_out(range);
  CK(next != handle && (next & 0xFF'FFFF) == (handle & 0xFF'FFFF));
  without_host();
}

TEST(gpu_mips_an_in_place_handle_grows_by_a_card_copy_and_its_textures_are_kept) {
  if (!with_host()) return;
  const rs::Words desc = tex2d(64, 64, 28, 7);
  const rs::Words key = rs::placed_desc_key(desc);
  const auto layout = rs::placed_layout(key);
  REQUIRE(layout.has_value());
  const usize size = static_cast<usize>(layout->size);
  const std::vector<u8> memory = pattern(size, 9);
  mp::Range range;
  range.kind = mp::Kind::InPlace;
  range.texinfo = 0x2000;
  range.desc = desc;
  range.first = 3;
  range.size = size;
  range.content = mp::Content{0xABCD, 5};
  const u64 handle = mp::hand_out(range);
  // The levels from 3 on, where the full layout has them.
  const u64 from3 = md::place(*layout, 3, 0).first;
  read_whole(handle, memory, from3, size - from3);
  mp::issued(handle);
  std::vector<mp::Op> ops = mp::take();
  REQUIRE(ops.size() == 2 && ops[0].kind == mp::Op::Kind::Upload && ops[1].kind == mp::Op::Kind::Shows);
  CK(ops[0].copies.size() == 4 && md::wrong(md::kPlace) == 0);
  CK(uploaded(ops[0], 0, plain(*layout, memory, 3), usize{layout->mips[3].width} * 4));
  const std::shared_ptr<tx::Hosted> low = ops[1].into;
  CK(md::sizes().stored == 1 && md::sizes().kept == 0);
  // (Made, as a drain would: only a texture the host made is kept.)
  REQUIRE(low->texture(tx::Maker::Drain) != nullptr);
  // Grown to level 1: levels 1 and 2 are read, the rest copied on the card.
  mp::set_levels(handle, 1);
  CK(mp::wants_reads(handle));
  // (One read over both, whichever the layout puts first.)
  const auto p1 = md::place(*layout, 1, 0), p2 = md::place(*layout, 2, 0);
  const u64 from1 = p1.first < p2.first ? p1.first : p2.first, to2 = p1.second > p2.second ? p1.second : p2.second;
  REQUIRE(from1 < to2);
  read_whole(handle, memory, from1, to2 - from1);
  CK(mp::take().size() == 1);
  mp::issued(handle);
  ops = mp::take();
  REQUIRE(ops.size() == 2 && ops[0].kind == mp::Op::Kind::Copy && ops[1].kind == mp::Op::Kind::Shows);
  CK(ops[0].from == low && ops[0].into == ops[1].into && ops[0].into != low);
  CK(ops[0].subresources == (std::vector<std::pair<u32, u32>>{{0, 2}, {1, 3}, {2, 4}, {3, 5}}));
  CK(md::wrong(md::kPlace) == 0);
  // The texture of levels 3 on has no user: kept.
  CK(md::sizes().stored == 2 && md::sizes().kept == 1 && mp::kept_bytes() > 0);
  // Another handle of the same content from level 3 takes it with no read.
  range.texinfo = 0x3000;
  const u64 other = mp::hand_out(range);
  CK(!mp::wants_reads(other) && md::sizes().kept == 0 && mp::kept_bytes() == 0);
  mp::issued(other);
  ops = mp::take();
  REQUIRE(ops.size() == 1 && ops[0].kind == mp::Op::Kind::Shows);
  CK(ops[0].into == low && ops[0].handle == other);
  CK(tx::lookup(view_at(key, other, 3)).hosted == low);
  // A read made for such a change is a premise broken.
  mp::set_levels(other, 3);
  mp::issued(other);
  CK(mp::take().empty());
  mp::release(other);
  CK(md::sizes().kept == 1);
  // The grown handle's texture was never made by the host: not kept.
  mp::release(handle);
  CK(md::sizes().kept == 1 && md::sizes().stored == 1 && md::sizes().handles == 0);
  // With no budget reported nothing is kept.
  mp::set_mips_hooks({});
  frames(1);
  mp::submission();
  CK(md::sizes().kept == 0 && md::sizes().stored == 0 && mp::kept_bytes() == 0 && md::wrong(md::kKeptNoBudget) == 1);
  without_host();
}

TEST(gpu_mips_a_loaded_handle_is_complete_at_once) {
  if (!with_host()) return;
  const rs::Words desc = tex2d(64, 64, 28, 7);
  const rs::Words key = rs::placed_desc_key(desc);
  const auto layout = rs::placed_layout(key);
  REQUIRE(layout.has_value());
  const usize size = static_cast<usize>(layout->size);
  const std::vector<u8> memory = pattern(size, 17);
  mp::Loaded loaded;
  loaded.texture = 0x4000;
  loaded.desc = desc;
  loaded.memory = reinterpret_cast<usize>(memory.data());
  loaded.size = size;
  loaded.row_prefix_len = 64;
  const u64 handle = mp::hand_out_loaded(loaded);
  REQUIRE(mp::is_handle(handle) && mp::is_loaded(handle));
  const std::vector<mp::Op> ops = mp::take();
  REQUIRE(ops.size() == 2 && ops[0].kind == mp::Op::Kind::Upload && ops[1].kind == mp::Op::Kind::Shows);
  CK(ops[0].copies.size() == 7 && ops[1].handle == handle && ops[1].into->rest() == (tx::kShaderRead | 0x800));
  CK(tx::lookup(view_at(key, handle)).hosted == ops[1].into && md::wrong(md::kPlace) == 0);
  // The mip handles' calls refuse it.
  mp::set_levels(handle, 1);
  CK(md::wrong(md::kOtherKind) == 1);
  // A level's image from the upload memory, and the placed bytes' start.
  const auto image = mp::level_image(handle, 1);
  REQUIRE(image.has_value());
  CK(*image->bytes == plain(*layout, memory, 1) && image->width == 32 && image->rows == 32 && image->row_bytes == 128);
  const auto prefix = mp::placed_row_prefix(handle, 64);
  CK(prefix != nullptr && std::memcmp(prefix->data(), memory.data(), 64) == 0 && !mp::placed_row_prefix(handle, 65));
  const auto begin = md::place(*layout, 0, 0);
  if (begin.first == 0 && begin.second >= 256) {
    const auto rebuilt = mp::memory_start(handle, 256);
    CK(rebuilt.has_value() && rebuilt->size() == 256 && std::memcmp(rebuilt->data(), memory.data(), 256) == 0);
  }
  // Its pages are given up at the end of the place: whole 4 KiB pages inside it.
  mp::MipsHooks hooks = mp::mips_hooks();
  hooks.pager_in_arena = [](usize, usize) { return true; };
  mp::set_mips_hooks(hooks);
  const std::pair<usize, usize> chunk{loaded.memory, size};
  const auto pages = mp::placed_pages({&chunk, 1});
  REQUIRE(pages.size() == 1);
  CK(pages[0].first % 4096 == 0 && pages[0].second % 4096 == 0 && pages[0].first >= loaded.memory &&
     pages[0].second <= loaded.memory + size && pages[0].second - pages[0].first + 2 * 4096 > size);
  CK(mp::placed_pages({&chunk, 1}).empty());
  // Once the drain sent its upload the levels are read on the card (no host
  // read-back here).
  mp::sent(handle);
  CK(!mp::level_image(handle, 1).has_value() && md::wrong(md::kNotRead) == 1);
  // An object at the handle is of its texture, and names the handle.
  mp::field_names(handle, true);
  CK(mp::object_asked(handle, tex2d(32, 64, 28, 7), 0).kind == rs::AtHandle::Refused && md::wrong(md::kOtherDesc) == 1);
  const rs::AtHandle object = mp::object_asked(handle, desc, 0);
  REQUIRE(object.kind == rs::AtHandle::Loaded && object.texture != nullptr);
  CK(object.texture == ops[1].into->made() && object.rest == (tx::kShaderRead | 0x800));
  object.texture->Release();
  CK(!mp::placed_row_prefix(handle, 64) && !mp::level_image(handle, 0).has_value() && md::wrong(md::kReadObject) == 1);
  mp::field_names(handle, false);
  CK(mp::is_loaded(handle));
  mp::object_gone(handle);
  CK(!mp::is_loaded(handle) && md::sizes().handles == 0);
  // An object at a mip handle, or at none: success with no object.
  CK(mp::object_asked(handle, desc, 0).kind == rs::AtHandle::Mip && md::wrong(md::kStale) == 1);
  without_host();
}

TEST(gpu_mips_premises_are_counted) {
  without_host();
  // A view of a handle nobody handed out.
  const rs::Words key = rs::placed_desc_key(tex2d(64, 64, 28, 7));
  std::array<u32, 16> view{};
  view[10] = 0x40;
  view[11] = static_cast<u32>(mp::kHandle >> 32);
  mp::view_of(key, view, 0, false);
  mp::view(nullptr, &view, 0);
  CK(md::wrong(md::kUnknown) == 2);
  // A read of a handle not known still gets memory, dropped when it has landed.
  u8* const at = mp::read_into(mp::kHandle | 0x40, 0, 32);
  REQUIRE(at != nullptr);
  mp::Destination d = mp::destination(reinterpret_cast<usize>(at) + 8, 8);
  CK(d.kind == mp::Destination::Kind::Buffer && md::sizes().buffers == 1);
  mp::landed(std::move(d), true);
  mp::Destination all = mp::destination(reinterpret_cast<usize>(at), 32);
  mp::landed(std::move(all), true);
  CK(md::sizes().buffers == 0 && md::wrong(md::kOutside) == 1 && md::wrong(md::kUnknown) == 3);
  CK(mp::read_into(mp::kHandle | 0x40, 0, 0) != nullptr && md::sizes().buffers == 0);
  // An arena texture noted on this thread breaks the premise if a place's chunk holds it.
  mp::arena_texture(0x5000, true, key);
  mp::arena_texture(0x9000, false, key);
  const std::pair<usize, usize> chunk{0x4000, 0x2000};
  mp::placed_arena_textures({&chunk, 1});
  mp::placed_arena_textures({&chunk, 1});
  CK(md::wrong(md::kArena) == 1);
  mp::given_up(10, 20, 0);
  mp::given_up(1, 0, 4);
  CK(mp::given_up_bytes() == 31 && md::wrong(md::kNotGiven) == 1);
  mp::object_mapped(mp::kHandle | 0x40);
  CK(md::wrong(md::kMapped) == 1);
  mp::line(1.0);
  md::reset();
}

namespace {

struct CapControl {
  u64 cap = 0;
  u64 kept = 0;
};
CapControl g_cap_ctrl;

void install_capped_host(u64 cap_bytes) {
  g_cap_ctrl = CapControl{cap_bytes, 0};
  mp::MipsHooks card;
  card.cardmem_figures = [](mp::CardFigures* out) {
    constexpr u64 kTarget = u64{7680} << 20;
    const u64 over = g_cap_ctrl.kept > g_cap_ctrl.cap ? g_cap_ctrl.kept - g_cap_ctrl.cap : 0;
    *out = mp::CardFigures{kTarget + over, kTarget, 0};
    return true;
  };
  card.texheap_bytes = [](u64* heaps, u64* taken) {
    *heaps = u64{64} << 20;
    *taken = u64{64} << 20;
    return true;
  };
  card.cardmem_kept_dropped = [](u64 bytes) {
    g_cap_ctrl.kept = g_cap_ctrl.kept > bytes ? g_cap_ctrl.kept - bytes : 0;
  };
  mp::set_mips_hooks(card);
}

void emit_handle_views(const rs::Words& key, u64 handle, u32 count) {
  std::array<u32, 16> v{};
  v[0] = key[8];
  v[1] = 4;
  v[4] = 0;
  v[5] = ~u32{0};
  v[10] = static_cast<u32>(handle);
  v[11] = static_cast<u32>(handle >> 32);
  for (u32 i = 0; i < count; ++i) mp::view_of(key, v, 0, false);
}

// Streams or reuses a named 1-mip texture, emits `views` views, and releases it into Store.
// Returns true when answered from Store with zero reads (kept-cache hit).
bool stream_use_and_release(const rs::Words& desc, const rs::Words& key, const std::vector<u8>& bytes,
                            mp::Content content, u32 views) {
  mp::Range range;
  range.texinfo = 0x5000 + content.index;
  range.desc = desc;
  range.size = bytes.size();
  range.content = content;
  const u64 h = mp::hand_out(range);
  const bool hit = !mp::wants_reads(h);
  if (hit) {
    g_cap_ctrl.kept = mp::kept_bytes();
    mp::issued(h);
  } else {
    read_whole(h, bytes, 0, bytes.size());
    mp::issued(h);
  }
  const std::vector<mp::Op> ops = mp::take();
  if (ops.empty() || ops.back().into == nullptr) {
    CK(!ops.empty() && ops.back().into != nullptr);
    return hit;
  }
  if (ops.back().into->texture(tx::Maker::Drain) == nullptr) {
    CK(ops.back().into->texture(tx::Maker::Drain) != nullptr);
    return hit;
  }
  const std::optional<u64> tex_bytes = ops.back().into->bytes();
  if (!tex_bytes.has_value()) {
    CK(tex_bytes.has_value());
    return hit;
  }
  emit_handle_views(key, h, views);
  frames(3);
  g_cap_ctrl.kept += *tex_bytes;
  mp::release(h);
  CK(mp::kept_bytes() == g_cap_ctrl.kept && mp::kept_bytes() <= g_cap_ctrl.cap);
  return hit;
}

struct S3Outcome {
  bool w_after_scan = false;
  bool g_after_scan = false;
  bool w_after_squeeze = false;
  bool g_after_squeeze = false;
  bool l_after_squeeze = false;
};

S3Outcome run_kept_policy_scenario(const char* switch_env, std::vector<std::string>* logs) {
  S3Outcome out;
  const auto saved_neo = gpu::neo::neo_calls();
  if (logs != nullptr) {
    logs->clear();
    static std::vector<std::string>* s_logs = nullptr;
    s_logs = logs;
    gpu::neo::NeoCalls calls = saved_neo;
    calls.var = nullptr;
    calls.say = [](Level, std::string_view, std::string_view text) {
      if (text.find("LARP_NEO_MIPS_S3FIFO") != std::string_view::npos) s_logs->emplace_back(text);
    };
    gpu::neo::set_neo_calls(calls);
  }
  const std::string env_line = std::string("LARP_NEO_MIPS_S3FIFO=") + switch_env;
  CK(_putenv(env_line.c_str()) == 0);

  constexpr u64 kCap2Mib = u64{2} << 20;
  constexpr u64 kCap1Mib = u64{1} << 20;
  install_capped_host(kCap2Mib);
  md::reset();
  tx::detail::reset();

  const rs::Words small_desc = tex2d(256, 256, 28, 1);  // 256 KiB
  const rs::Words small_key = rs::placed_desc_key(small_desc);
  const auto small_layout = rs::placed_layout(small_key);
  const rs::Words large_desc = tex2d(512, 512, 28, 1);  // 1 MiB
  const rs::Words large_key = rs::placed_desc_key(large_desc);
  const auto large_layout = rs::placed_layout(large_key);
  if (!small_layout || !large_layout) {
    CK(_putenv("LARP_NEO_MIPS_S3FIFO=") == 0);
    gpu::neo::set_neo_calls(saved_neo);
    return out;
  }
  const std::vector<u8> small_bytes = pattern(static_cast<usize>(small_layout->size), 5);
  const std::vector<u8> large_bytes = pattern(static_cast<usize>(large_layout->size), 11);

  const mp::Content kWarm{0x7700, 1};
  const mp::Content kGhost{0x7700, 2};
  const mp::Content kLargeCold{0x7700, 3};

  // 1. `kWarm` receives multiple handle views before release (freq > 0);
  //    `kGhost` receives one initial view (freq == 0).
  CK(!stream_use_and_release(small_desc, small_key, small_bytes, kWarm, 3));
  CK(!stream_use_and_release(small_desc, small_key, small_bytes, kGhost, 1));

  // 2. Sweep 10 unique 256 KiB one-hit wonders (2.5 MiB > 2 MiB cap):
  //    under S3-FIFO, kWarm promotes Small -> Main, while kGhost enters Ghost.
  u32 scan_idx = 100;
  for (u32 i = 0; i < 10; ++i) {
    CK(!stream_use_and_release(small_desc, small_key, small_bytes, mp::Content{0x9900, scan_idx++}, 1));
  }

  // 3. Re-stream kGhost: under S3-FIFO it hits Ghost and enters Main directly.
  (void)stream_use_and_release(small_desc, small_key, small_bytes, kGhost, 1);

  // 4. Stream kLargeCold (1 MiB) once, sweep 10 x 256 KiB so kLargeCold enters Ghost,
  //    re-stream kLargeCold into Main (freq == 0), and touch kWarm & kGhost via Store::find.
  if (std::string_view(switch_env).find('1') != std::string_view::npos) {
    CK(stream_use_and_release(small_desc, small_key, small_bytes, kWarm, 1));
    CK(stream_use_and_release(small_desc, small_key, small_bytes, kGhost, 1));
  }
  CK(!stream_use_and_release(large_desc, large_key, large_bytes, kLargeCold, 1));
  for (u32 i = 0; i < 10; ++i) {
    CK(!stream_use_and_release(small_desc, small_key, small_bytes, mp::Content{0x9900, scan_idx++}, 1));
  }
  CK(!stream_use_and_release(large_desc, large_key, large_bytes, kLargeCold, 1));

  // 5. Sweep a 3 MiB one-hit-wonder road scan (12 x 256 KiB, 1 view each).
  for (u32 i = 0; i < 12; ++i) {
    CK(!stream_use_and_release(small_desc, small_key, small_bytes, mp::Content{0x9900, scan_idx++}, 1));
  }

  out.w_after_scan = stream_use_and_release(small_desc, small_key, small_bytes, kWarm, 1);
  out.g_after_scan = stream_use_and_release(small_desc, small_key, small_bytes, kGhost, 1);

  // 6. Squeeze kept budget from 2 MiB down to 1 MiB: Main holds kWarm (256 KiB, warm),
  //    kGhost (256 KiB, warm), and kLargeCold (1 MiB, cold).
  g_cap_ctrl.cap = kCap1Mib;
  frames(3);
  mp::submission();
  CK(mp::kept_bytes() == g_cap_ctrl.kept && mp::kept_bytes() <= kCap1Mib);

  // Restore 2 MiB cap before probing outcomes so probes do not displace remaining residents.
  g_cap_ctrl.cap = kCap2Mib;
  out.l_after_squeeze = stream_use_and_release(large_desc, large_key, large_bytes, kLargeCold, 1);
  out.w_after_squeeze = stream_use_and_release(small_desc, small_key, small_bytes, kWarm, 1);
  out.g_after_squeeze = stream_use_and_release(small_desc, small_key, small_bytes, kGhost, 1);

  CK(_putenv("LARP_NEO_MIPS_S3FIFO=") == 0);
  gpu::neo::set_neo_calls(saved_neo);
  gpu::neo::card::detail::reset();
  md::reset();
  tx::detail::reset();
  return out;
}

}  // namespace

TEST(gpu_mips_s3fifo_switch_protects_reused_and_ghost_graduated_mips_from_scan_bursts) {
  if (!with_host()) return;

  // Baseline oracle (`LARP_NEO_MIPS_S3FIFO=0`): the 3 MiB one-hit-wonder scan flushes
  // both earlier 256 KiB textures out of the 2 MiB release-order kept map.
  std::vector<std::string> off_logs;
  const S3Outcome legacy = run_kept_policy_scenario("0", &off_logs);
  CK(!legacy.w_after_scan && !legacy.g_after_scan);
  REQUIRE(off_logs.size() == 1);
  CK(off_logs[0].find("LARP_NEO_MIPS_S3FIFO") != std::string::npos && off_logs[0].ends_with("on=false"));

  // Runtime ASCII whitespace-trimmed `LARP_NEO_MIPS_S3FIFO=" 1 "` adherence:
  // - multi-viewed `kWarm` and Ghost-graduated `kGhost` survive the 3 MiB scan burst,
  // - squeezing Main from 2 MiB to 1 MiB evicts the 1 MiB cold mip while keeping both
  //   256 KiB warm mips resident.
  std::vector<std::string> on_logs;
  const S3Outcome s3 = run_kept_policy_scenario(" 1 ", &on_logs);
  REQUIRE(on_logs.size() == 1);
  CK(on_logs[0].find("LARP_NEO_MIPS_S3FIFO") != std::string::npos && on_logs[0].ends_with("on=true"));
  CK(s3.w_after_scan && s3.g_after_scan);
  CK(!s3.l_after_squeeze);
  CK(s3.w_after_squeeze && s3.g_after_squeeze);

  without_host();
}

TEST(gpu_mips_compaction_wanted_packed_witnesses_and_compact_guard) {
  namespace th = larp::gpu::texheap;
  constexpr u64 kB = u64{32} << 20;

  // Compile-time proofs of Z3 FIX6 & FIX7 invariants + witnesses:
  static_assert(!th::compaction_wanted(20 * kB, 20 * kB, kB));
  static_assert(!th::compaction_wanted(20 * kB, 19 * kB, kB));
  static_assert(th::compaction_wanted(37 * kB, 16 * kB, kB));
  static_assert(!th::compaction_wanted(40 * kB, 37 * kB, kB));
  static_assert(!th::compaction_wanted(0, 0, kB));
  static_assert(!th::compaction_wanted(10 * kB, 0, 0));
  // Z3 BUG6 u64 wraparound witness (`blk=8192, heaps=11541129904226213888, taken=4759505462452289536`):
  // exact math has `free = 6781624441773924352`, `4 * free = 27126497767095697408 >= heaps` (true!),
  // whereas raw `free * 4` wrapped modulo 2^64 to `8679753693386145792 < heaps` (false!).
  static_assert(th::compaction_wanted(11541129904226213888ULL, 4759505462452289536ULL, 8192ULL));

  // Z3 BUG7 witness: 100%-full 8 MiB packed block must NOT be classified sparse at 50% (500 milli):
  static_assert(!th::is_block_sparse(th::kPackedBlock, th::kPackedBlock, 500));
  static_assert(th::is_block_sparse(th::kPackedBlock / 2, th::kPackedBlock, 500));
  static_assert(!th::is_block_sparse((th::kPackedBlock / 2) + 1, th::kPackedBlock, 500));

  // CompactGuard plateau detection, cooldown entry, and early wake on shrink or 2-block free surge:
  md::CompactGuard g{};
  const u64 pooled = 30 * kB;
  const u64 taken = 20 * kB;
  CK(g.may_run(10, pooled, taken, kB));
  // Anchor plateau at frame 10 with 32 MiB moved:
  CK(!g.observe_pass(10, pooled, taken, 12, kB, 0));
  // Before settle frames (frame 15 < 10 + 6), even +32 MiB does not enter cooldown yet:
  CK(!g.observe_pass(15, pooled, taken, 12, kB, 0));
  // At frame 16 (>= 10 + 6), futile_bytes >= 64 MiB on non-shrinking plateau enters 300-frame cooldown:
  CK(g.observe_pass(16, pooled, taken, 1, 4096, 0));
  CK(!g.may_run(17, pooled, taken, kB));
  CK(!g.may_run(315, pooled, taken, kB));
  // Early wake when a heap actually frees (`pooled < window_pooled`):
  CK(g.may_run(50, pooled - kB, taken, kB));

  // Refused-passes cooldown & early wake on 2-block free surge:
  md::CompactGuard g2{};
  CK(g2.may_run(100, pooled, taken, kB));
  CK(!g2.observe_pass(100, pooled, taken, 0, 0, 4));  // 1st refused pass
  for (u32 step = 1; step < 5; ++step) {
    CK(!g2.observe_pass(100 + step, pooled, taken, 0, 0, 4));
  }
  // 6th refused pass at frame 106 (>= 100 + 6) enters cooldown:
  CK(g2.observe_pass(106, pooled, taken, 0, 0, 4));
  CK(!g2.may_run(120, pooled, taken, kB));
  // 2-block free surge (`taken` drops by 2 * kB) wakes early:
  CK(g2.may_run(121, pooled, taken - 2 * kB, kB));

  // Live D3D12MA Piece tracking, sparse(), and relocate() into denser heap:
  if (host_device()) {
    const th::TexheapHooks saved_th = th::texheap_hooks();
    th::TexheapHooks th_hooks;
    th_hooks.host_device = [] { return g_device; };
    th::set_texheap_hooks(th_hooks);

    // 2048x2048 RGBA8 = 16 MiB per texture (4 fit in 64 MiB block, 2 fit in 32 MiB block):
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = 2048;
    d.Height = 2048;
    d.DepthOrArraySize = 1;
    d.MipLevels = 1;
    d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    d.SampleDesc.Count = 1;
    d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

    std::vector<ID3D12Resource*> fill_a;
    ID3D12Resource* const first_tex = th::texture(&d, D3D12_RESOURCE_STATE_COMMON);
    REQUIRE(first_tex != nullptr);
    const std::optional<u64> heap_a = th::heap_of(first_tex);
    REQUIRE(heap_a.has_value() && *heap_a != 0);
    fill_a.push_back(first_tex);

    // Fill heap_a until a second pool block (heap_b) is allocated:
    ID3D12Resource* b_tex = nullptr;
    std::optional<u64> heap_b;
    for (int i = 0; i < 8; ++i) {
      ID3D12Resource* const t = th::texture(&d, D3D12_RESOURCE_STATE_COMMON);
      REQUIRE(t != nullptr);
      const std::optional<u64> hid = th::heap_of(t);
      REQUIRE(hid.has_value());
      if (*hid != *heap_a) {
        b_tex = t;
        heap_b = hid;
        break;
      }
      fill_a.push_back(t);
    }
    REQUIRE(b_tex != nullptr && heap_b.has_value());
    // Leave room for 1 texture in denser heap_a (e.g. release 1 from heap_a while keeping >=1 so heap_a >= heap_b):
    fill_a.back()->Release();
    fill_a.pop_back();
    REQUIRE(!fill_a.empty());

    const auto sp = th::sparse(500, 16);
    REQUIRE(sp.has_value() && !sp->first.empty());
    // Relocate b_tex out of sparser heap_b into denser heap_a without allocating a new block:
    const auto moved = th::relocate(g_device, b_tex);
    REQUIRE(moved.has_value() && moved->first != nullptr && moved->second > 0);
    CK(th::heap_of(moved->first) == heap_a);

    // Regression test for mips_send consumer path: Hosted::moved() wraps an already-allocated
    // D3D12 placed texture, so calling Hosted::texture(Maker::Drain) MUST NOT fire once_ again.
    static u32 s_extra_allocs = 0;
    static u32 s_retired_relocated = 0;
    static ID3D12Resource* s_expected_relocated = nullptr;
    s_extra_allocs = 0;
    s_retired_relocated = 0;
    s_expected_relocated = moved->first;
    rs::ResourceHooks rh;
    rh.host_device = [] { return g_device; };
    rh.texheap_texture = [](const rs::ResourceDesc* desc, u32 state) -> ID3D12Resource* {
      ++s_extra_allocs;
      D3D12_HEAP_PROPERTIES heap{};
      heap.Type = D3D12_HEAP_TYPE_DEFAULT;
      ID3D12Resource* made = nullptr;
      const HRESULT hr = g_device->CreateCommittedResource(
          &heap, D3D12_HEAP_FLAG_NONE, reinterpret_cast<const D3D12_RESOURCE_DESC*>(desc),
          static_cast<D3D12_RESOURCE_STATES>(state), nullptr, __uuidof(ID3D12Resource), reinterpret_cast<void**>(&made));
      return SUCCEEDED(hr) ? made : nullptr;
    };
    rs::set_resource_hooks(rh);
    tx::TexeventsHooks txh;
    txh.host_device = [] { return g_device; };
    txh.host_retire = [](ID3D12Resource* tex) {
      if (tex == s_expected_relocated) ++s_retired_relocated;
      tex->Release();
    };
    tx::set_texevents_hooks(txh);

    const rs::Words key = rs::placed_desc_key(tex2d(2048, 2048, 28, 1));
    const auto shape = tx::handle_shape(key, 0);
    REQUIRE(shape != nullptr);
    const auto base_hosted = tx::Hosted::for_handle(*shape);
    REQUIRE(base_hosted != nullptr);
    {
      auto next_hosted = base_hosted->moved(s_expected_relocated, moved->second);
      REQUIRE(next_hosted != nullptr);
      CK(next_hosted->made() == s_expected_relocated);
      ID3D12Resource* const drained_tex = next_hosted->texture(tx::Maker::Drain);
      CK(drained_tex == s_expected_relocated);
      CK(s_extra_allocs == 0);
      CK(next_hosted->made() == s_expected_relocated);
      CK(next_hosted->bytes() == moved->second);
      CK(!next_hosted->unmade());
    }
    CK(s_retired_relocated == 1);
    without_host();

    b_tex->Release();
    for (ID3D12Resource* t : fill_a) t->Release();
    th::set_texheap_hooks(saved_th);
  }
}
