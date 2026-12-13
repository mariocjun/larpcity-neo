// host.rs's reads and writes of title memory (gpu-host-7; host.rs 13840-13996, 14092-14168, 14184-14256):
// copy_mapped (a copy at submission, title memory to a host copy or into title memory, through the kernel and around
// pages that are not there), read_sparse and read_pieces behind it, read_into / read_title (title memory into memory
// of ours; false where a page is not readable), write_mapped (what shaders wrote put back into title memory, pages
// not mapped left alone), wait_card and for_pieces. Every call into Windows and into a module outside this file goes
// through `MemoryCalls` (host_memory_win.cpp fills the real ones), so the decisions run on stand-ins in tests and the
// refdiff. fill_memory_hooks() hands these to the tables that ask host for them.
//
// Not here: flights_of and say_flights (they read the line's flights: host-11), and the diagnostics-only
// unfinished_flights / wait_long and the diagnostics counts (copystat, regions::read_any/into, pieces::ours,
// vmcalls' timing).
#pragma once

#include <source_location>
#include <span>
#include <string>

#include "larp/core/base.h"

namespace larp::gpu::host {

// What VirtualQuery said of the region at an address (MEMORY_BASIC_INFORMATION's fields read here).
struct MemoryInfo {
  usize base = 0;
  usize region = 0;
  u32 state = 0;
  u32 protect = 0;
};
inline constexpr u32 kMemCommit = 0x1000;
inline constexpr u32 kPageNoAccess = 0x01;
inline constexpr u32 kPageGuard = 0x100;
// safecopy::how::TITLE_DST, stall::Doing::CardWait, INFINITE.
inline constexpr u8 kHowTitleDst = 3;
inline constexpr u32 kDoingCardWait = 7;
inline constexpr u32 kInfinite = 0xFFFF'FFFF;

struct MemoryCalls {
  // ReadProcessMemory of this process: true where the whole range was copied (the kernel may have written the
  // destination's first pages before a failure).
  bool (*read_process)(const u8* src, u8* dst, usize len) = nullptr;
  // NtWriteVirtualMemory of this process: its NTSTATUS (< 0: a page not there or not writable).
  i32 (*write_virtual)(u8* at, const u8* from, usize len) = nullptr;
  // VirtualQuery: false where it did not answer (its size not the structure's); `out` stays zeros then.
  bool (*query)(const u8* at, MemoryInfo* out) = nullptr;
  // WaitForSingleObject.
  u32 (*wait)(void* event, u32 ms) = nullptr;
  // on_wine. Unset: CreateCalls::on_wine.
  bool (*on_wine)() = nullptr;
  // regions::touches_taken, regions::stale_read (the reader: the caller's place). Unset: regions'.
  bool (*touches_taken)(usize at, usize len) = nullptr;
  void (*stale_read)(usize at, usize len, const std::source_location& from) = nullptr;
  // bufobj::layer_writes. Unset: bufobj's.
  void (*layer_writes)(usize at, usize len) = nullptr;
  // shadow::race. Unset: shadow's.
  void (*race)(usize kind, const std::string& what) = nullptr;
  // Not ported yet, so unset until their modules land:
  // pieces::holds and pieces::refused(Refused::TitleCopy, ..) (unset: holds nothing);
  bool (*pieces_holds)(u64 at, u64 len) = nullptr;
  void (*pieces_refused_title_copy)(u64 at, u64 len) = nullptr;
  // watch::writing(at, len) and the drop of what it gives (its consumers told) (unset: nothing);
  void (*watch_writing)(usize at, usize len) = nullptr;
  void (*watch_written)(usize at, usize len) = nullptr;
  // texture::committed (unset: committed);
  bool (*texture_committed)(const u8* at, usize len) = nullptr;
  // safecopy::read (in place), not_in_place, step_read (unset: false, the kernel reads; nothing);
  bool (*safecopy_read)(const u8* src, u8* dst, usize len) = nullptr;
  void (*safecopy_not_in_place)(usize why, usize len) = nullptr;
  void (*safecopy_step_read)(u8 how) = nullptr;
  // stall::doing(what, arg) and the drop of the Noted it gives (unset: nothing).
  void (*stall_doing)(u32 what, u64 arg) = nullptr;
  void (*stall_done)() = nullptr;
};

[[nodiscard]] const MemoryCalls& memory_calls() noexcept;
// Sets the table: the entries given over the real ones (an unset entry: the real one).
void set_memory_calls(const MemoryCalls& calls) noexcept;
[[nodiscard]] MemoryCalls real_memory_calls() noexcept;

// host::copy_mapped: `len` bytes of `src` into `dst`. Into title memory (`title_dst`) a destination not all there
// is left alone; out of it, what cannot be read is zeros. `from`: the caller (the Rust's #[track_caller]).
void copy_mapped(u8* dst, const u8* src, usize len, bool title_dst,
                 const std::source_location& from = std::source_location::current());
// host::read_into: title memory at `src` into `dst`; false if a page of it is not readable. Reads inside buffers the
// GPU owns are counted by reader (`from`).
[[nodiscard]] bool read_into(const u8* src, std::span<u8> dst,
                             const std::source_location& from = std::source_location::current());
// host::read_title: read_into with no count of reads inside buffers the GPU owns.
[[nodiscard]] bool read_title(const u8* src, std::span<u8> dst);
// host::on_wine.
[[nodiscard]] bool on_wine();
// host::write_mapped: host memory into title memory, pages not mapped left alone (each such 4 KiB said as a race).
void write_mapped(u8* dst, const u8* src, usize len);
// Wait without a timeout and return the WaitForSingleObject status after ending the stall note.
u32 wait_card(void* event, const char* what);

// host::for_pieces: `f(at, n)` for the pieces of [start, start + len) cut at multiples of `step`.
template <class F>
void for_pieces(usize start, usize len, usize step, F&& f) {
  const usize end = start + len;
  usize at = start;
  while (at < end) {
    usize next = (at / step + 1) * step;
    if (next > end) next = end;
    f(at, next - at);
    at = next;
  }
}

// Fills, from the functions above, shadow's LookupHooks::read_title and CopyHooks read_into, copy_mapped,
// write_mapped; draw's host_read_title, host_read_into; heapfeed's host_read_title; queue's host_read_into;
// texevents' host_read_title, host_copy_mapped. Every other entry of those tables is kept. Nothing of the running
// program calls it yet (host-21's install will).
void fill_memory_hooks();

}  // namespace larp::gpu::host
