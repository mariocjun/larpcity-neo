// host.rs's reads and writes of title memory (gpu-host-7): copy_mapped, read_sparse, read_pieces, read_into,
// read_title, read, read_to, on_wine, write_mapped, wait_card (host.rs 13840-13996, 14092-14256 at 06c7b857), with
// every outside call a MemoryCalls entry; and fill_memory_hooks().
#include "larp/gpu/host_memory.h"

#include <atomic>
#include <cstring>
#include <format>

#include "larp/gpu/draw.h"
#include "larp/gpu/heapfeed.h"
#include "larp/gpu/host.h"
#include "larp/gpu/queue.h"
#include "larp/gpu/shadow_copy.h"
#include "larp/gpu/shadow_lookup.h"
#include "larp/gpu/texevents.h"

namespace larp::gpu::host {

namespace {

std::atomic<const MemoryCalls*> g_calls{nullptr};

constexpr usize kPiece = usize{64} << 10;
constexpr usize kPage = usize{4} << 10;

const MemoryCalls& calls() { return memory_calls(); }

u8* plus(u8* p, usize n) { return reinterpret_cast<u8*>(reinterpret_cast<uptr>(p) + n); }
const u8* plus(const u8* p, usize n) { return reinterpret_cast<const u8*>(reinterpret_cast<uptr>(p) + n); }
usize addr(const void* p) { return static_cast<usize>(reinterpret_cast<uptr>(p)); }

// read_to: in place (safecopy) only with `in_place` (the destination is memory of ours) and where the source is
// known readable; else the kernel.
bool read_to(const u8* src, u8* dst, usize len, bool in_place) {
  const MemoryCalls& c = calls();
  if (in_place && c.safecopy_read != nullptr && c.safecopy_read(src, dst, len)) return true;
  if (!in_place) {
    if (c.safecopy_not_in_place != nullptr) c.safecopy_not_in_place(0, len);
    if (c.safecopy_step_read != nullptr) c.safecopy_step_read(kHowTitleDst);
  }
  return c.read_process(src, dst, len);
}

bool read(const u8* src, u8* dst, usize len) { return read_to(src, dst, len, true); }

// Something is unmapped: page by page (64 KiB, then 4 KiB in a piece that fails), zeros for what cannot be read.
void read_pieces(const u8* src, u8* dst, usize len, bool in_place) {
  const usize base = addr(src);
  for_pieces(base, len, kPiece, [&](usize at, usize n) {
    u8* to = plus(dst, at - base);
    if (!read_to(reinterpret_cast<const u8*>(static_cast<uptr>(at)), to, n, in_place)) {
      for_pieces(at, n, kPage, [&](usize at4, usize n4) {
        u8* to4 = plus(dst, at4 - base);
        if (!read_to(reinterpret_cast<const u8*>(static_cast<uptr>(at4)), to4, n4, in_place)) std::memset(to4, 0, n4);
      });
    }
  });
}

// After a failed bulk read into host memory, skips contiguous holes (never caching the question across copies: the
// title may remap the same address). A guard page, a page not committed or not accessible reads as zeros.
void read_sparse(const u8* src, u8* dst, usize len) {
  usize offset = 0;
  while (offset < len) {
    const u8* at = plus(src, offset);
    u8* to = plus(dst, offset);
    const usize remaining = len - offset;
    MemoryInfo info;
    const bool answered = calls().query(at, &info);
    // (BaseAddress + RegionSize, saturating) - at, saturating, at most what remains.
    const usize end = info.base + info.region < info.base ? ~usize{0} : info.base + info.region;
    usize n = end > addr(at) ? end - addr(at) : 0;
    if (n > remaining) n = remaining;
    if (!answered || n == 0) {
      read_pieces(at, to, remaining, true);
      break;
    }
    const bool guard = (info.protect & kPageGuard) != 0;
    if (info.state != kMemCommit || info.protect == kPageNoAccess || guard) {
      std::memset(to, 0, n);
    } else if (!read(at, to, n)) {
      // A mapping may change between query and read.
      read_pieces(at, to, n, true);
    }
    offset += n;
  }
}

// watch::writing's guard: its consumers told when it goes, whichever way the copy ended.
struct Written {
  usize at = 0, len = 0;
  bool on = false;
  ~Written() {
    if (on && calls().watch_written != nullptr) calls().watch_written(at, len);
  }
};

}  // namespace

const MemoryCalls& memory_calls() noexcept {
  const MemoryCalls* c = g_calls.load(std::memory_order_acquire);
  if (c != nullptr) return *c;
  static const MemoryCalls real = real_memory_calls();
  return real;
}

void set_memory_calls(const MemoryCalls& c) noexcept {
  MemoryCalls merged = real_memory_calls();
  const auto take = [](auto& into, auto from) {
    if (from != nullptr) into = from;
  };
  take(merged.read_process, c.read_process);
  take(merged.write_virtual, c.write_virtual);
  take(merged.query, c.query);
  take(merged.wait, c.wait);
  take(merged.on_wine, c.on_wine);
  take(merged.touches_taken, c.touches_taken);
  take(merged.stale_read, c.stale_read);
  take(merged.layer_writes, c.layer_writes);
  take(merged.race, c.race);
  take(merged.pieces_holds, c.pieces_holds);
  take(merged.pieces_refused_title_copy, c.pieces_refused_title_copy);
  take(merged.watch_writing, c.watch_writing);
  take(merged.watch_written, c.watch_written);
  take(merged.texture_committed, c.texture_committed);
  take(merged.safecopy_read, c.safecopy_read);
  take(merged.safecopy_not_in_place, c.safecopy_not_in_place);
  take(merged.safecopy_step_read, c.safecopy_step_read);
  take(merged.stall_doing, c.stall_doing);
  take(merged.stall_done, c.stall_done);
  // The tables set stay for the process (a few per test run).
  g_calls.store(new MemoryCalls(merged), std::memory_order_release);
}

void copy_mapped(u8* dst, const u8* src, usize len, bool title_dst, const std::source_location& from) {
  const MemoryCalls& c = calls();
  // A title copy to or from a piece's address is made on the card; here it is refused.
  if (title_dst && c.pieces_holds != nullptr &&
      (c.pieces_holds(addr(dst), len) || c.pieces_holds(addr(src), len))) {
    if (c.pieces_refused_title_copy != nullptr) c.pieces_refused_title_copy(addr(dst), len);
    return;
  }
  // A source in a buffer the GPU owns: counted by reader.
  if (c.touches_taken(addr(src), len)) c.stale_read(addr(src), len, from);
  if (len == 0) return;
  // A title destination: buffer objects there leave it, and the watch's consumers are told when this ends.
  Written written;
  if (title_dst) {
    c.layer_writes(addr(dst), len);
    if (c.watch_writing != nullptr) c.watch_writing(addr(dst), len);
    written.at = addr(dst);
    written.len = len;
    written.on = true;
  }
  if (read_to(src, dst, len, !title_dst)) return;
  // The copy failed: a source page is not there, or the destination is not all mapped. Then the destination stays
  // as it is (the kernel may have written its first pages).
  if (title_dst && c.texture_committed != nullptr && !c.texture_committed(dst, len)) return;
  if (!title_dst && len >= kPiece) {
    read_sparse(src, dst, len);
  } else {
    read_pieces(src, dst, len, !title_dst);
  }
}

bool read_into(const u8* src, std::span<u8> dst, const std::source_location& from) {
  const MemoryCalls& c = calls();
  if (c.touches_taken(addr(src), dst.size())) c.stale_read(addr(src), dst.size(), from);
  return read_title(src, dst);
}

bool read_title(const u8* src, std::span<u8> dst) { return read(src, dst.data(), dst.size()); }

bool on_wine() {
  if (const auto f = calls().on_wine) return f();
  return create_calls().on_wine();
}

void write_mapped(u8* dst, const u8* src, usize len) {
  const MemoryCalls& c = calls();
  // Under Wine a write into our own process is a wineserver request; a read of it is copied in place. So there the
  // write is a read from the host copy into the title page. Elsewhere the kernel's own write, which asks nothing of
  // the pages first.
  const bool wine = on_wine();
  const usize base = addr(dst);
  const auto write = [&](usize at, usize n) {
    const u8* from = plus(src, at - base);
    u8* to = reinterpret_cast<u8*>(static_cast<uptr>(at));
    if (wine) return c.read_process(from, to, n);
    return c.write_virtual(to, from, n) >= 0;
  };
  if (len == 0 || write(base, len)) return;
  for_pieces(base, len, kPiece, [&](usize at, usize n) {
    if (!write(at, n)) {
      for_pieces(at, n, kPage, [&](usize at4, usize n4) {
        if (!write(at4, n4)) c.race(7, std::format("our write into title memory at {:#x}+{:#x} failed", at4, n4));
      });
    }
  });
}

u32 wait_card(void* event, const char* what) {
  (void)what;
  const MemoryCalls& c = calls();
  if (c.stall_doing != nullptr) c.stall_doing(kDoingCardWait, 0);
  const u32 status = c.wait(event, kInfinite);
  if (c.stall_done != nullptr) c.stall_done();
  return status;
}

void fill_memory_hooks() {
  {
    shadow::LookupHooks h = shadow::lookup_hooks();
    h.read_title = [](u64 start, std::span<u8> into) {
      return read_title(reinterpret_cast<const u8*>(static_cast<uptr>(start)), into);
    };
    shadow::set_lookup_hooks(h);
  }
  {
    shadow::CopyHooks h = shadow::copy_hooks();
    h.read_into = [](const u8* from, std::span<u8> into) { return read_into(from, into); };
    h.copy_mapped = [](u8* to, const u8* from, usize n, bool title_dst) { copy_mapped(to, from, n, title_dst); };
    h.write_mapped = [](u8* to, const u8* from, usize n) { write_mapped(to, from, n); };
    shadow::set_copy_hooks(h);
  }
  {
    draw::DrawHooks h = draw::draw_hooks();
    h.host_read_title = [](u64 from, std::span<u8> into) {
      return read_title(reinterpret_cast<const u8*>(static_cast<uptr>(from)), into);
    };
    h.host_read_into = [](u64 from, std::span<u8> into) {
      return read_into(reinterpret_cast<const u8*>(static_cast<uptr>(from)), into);
    };
    draw::set_draw_hooks(h);
  }
  {
    heapfeed::HeapfeedHooks h = heapfeed::heapfeed_hooks();
    h.host_read_title = [](const u8* src, u8* into, usize len) { return read_title(src, std::span<u8>(into, len)); };
    heapfeed::set_heapfeed_hooks(h);
  }
  {
    queue::QueueHooks h = queue::queue_hooks();
    h.host_read_into = [](const u8* from, std::span<u8> into) { return read_into(from, into); };
    queue::set_queue_hooks(h);
  }
  {
    texevents::TexeventsHooks h = texevents::texevents_hooks();
    h.host_read_title = [](const u8* from, u8* to, usize len) { return read_title(from, std::span<u8>(to, len)); };
    h.host_copy_mapped = [](u8* to, const u8* from, usize len) { copy_mapped(to, from, len, false); };
    texevents::set_texevents_hooks(h);
  }
}

}  // namespace larp::gpu::host
