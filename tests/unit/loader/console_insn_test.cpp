// console_insn::emulate on synthetic contexts: Rip points at code bytes in
// our own pages (only read, never run), and the memory they name is ours.
#include <windows.h>

#include <cstring>
#include <thread>
#include <vector>

#include "check.h"
#include "larp/loader/console_insn.h"

using namespace larp;
using namespace larp::console_insn;

// Each test runs on its own thread: emulate() remembers writable regions per
// thread (as the Rust does), and the tests free pages that later ones reuse.
namespace {

struct Pages {
  u8* p;
  usize size;
  explicit Pages(usize n, DWORD protect = PAGE_READWRITE)
      : p(static_cast<u8*>(VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, protect))), size(n) {}
  ~Pages() { VirtualFree(p, 0, MEM_RELEASE); }
};

// Code bytes at `at` in an execute-read-write page.
u64 code(Pages& c, usize at, std::initializer_list<u8> b) {
  std::copy(b.begin(), b.end(), c.p + at);
  return reinterpret_cast<u64>(c.p + at);
}

CONTEXT ctx_at(u64 rip) {
  CONTEXT c{};
  c.ContextFlags = CONTEXT_FULL;
  c.Rip = rip;
  return c;
}

}  // namespace

TEST(emulate_clzero_zeroes_its_line) {
  std::thread([] {
  Pages code_pages(0x1000, PAGE_EXECUTE_READWRITE), data(0x2000);
  std::memset(data.p, 0xAB, data.size);
  CONTEXT c = ctx_at(code(code_pages, 0x100, {0x0F, 0x01, 0xFC, 0x90}));
  c.Rax = reinterpret_cast<u64>(data.p) + 0x47;  // inside the line at 0x40
  REQUIRE(emulate(&c) == -1);
  CHECK(c.Rip == reinterpret_cast<u64>(code_pages.p) + 0x103);
  CHECK(data.p[0x3F] == 0xAB);
  CHECK(data.p[0x40] == 0 && data.p[0x7F] == 0);
  CHECK(data.p[0x80] == 0xAB);
  }).join();
}

TEST(emulate_refuses_memory_it_may_not_write) {
  std::thread([] {
  Pages code_pages(0x1000, PAGE_EXECUTE_READWRITE), ro(0x1000, PAGE_READONLY);
  CONTEXT c = ctx_at(code(code_pages, 0, {0x0F, 0x01, 0xFC, 0x90}));
  c.Rax = reinterpret_cast<u64>(ro.p);
  const u64 rip = c.Rip;
  CHECK(emulate(&c) == 0);
  CHECK(c.Rip == rip);  // unchanged
  }).join();
}

TEST(emulate_runs_the_zeroing_loop_to_its_end) {
  std::thread([] {
  Pages code_pages(0x1000, PAGE_EXECUTE_READWRITE), data(0x10000);
  std::memset(data.p, 0xCD, data.size);
  // clzero; add rax, 40h; cmp rax, r8; jb back (-13 from the jb's end)
  const u64 rip = code(code_pages, 0x200,
                       {0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x4C, 0x39, 0xC0, 0x72, 0xF4, 0x90});
  CONTEXT c = ctx_at(rip);
  c.Rax = reinterpret_cast<u64>(data.p) + 0x1000;
  c.R8 = reinterpret_cast<u64>(data.p) + 0x3000;
  c.EFlags = 0x202 | kCF;
  REQUIRE(emulate(&c) == -1);
  CHECK(c.Rip == rip + 12);  // after the jb
  CHECK(c.Rax == c.R8);
  CHECK((c.EFlags & kZF) != 0 && (c.EFlags & kCF) == 0);
  CHECK((c.EFlags & 0x200) != 0);  // non-arithmetic flags kept
  CHECK(data.p[0xFFF] == 0xCD && data.p[0x1000] == 0 && data.p[0x2FFF] == 0 && data.p[0x3000] == 0xCD);
  }).join();
}

TEST(emulate_sse4a_and_rdpid) {
  std::thread([] {
  Pages code_pages(0x1000, PAGE_EXECUTE_READWRITE);
  // extrq xmm1, 8, 4 (66 0F 78 C1 08 04): bits 11:4 of xmm1's low quadword.
  CONTEXT c = ctx_at(code(code_pages, 0x10, {0x66, 0x0F, 0x78, 0xC1, 0x08, 0x04}));
  c.FltSave.XmmRegisters[1].Low = 0x0000'0000'0000'ABC0;
  c.FltSave.XmmRegisters[1].High = 77;
  REQUIRE(emulate(&c) == -1);
  CHECK(c.FltSave.XmmRegisters[1].Low == 0xBC);
  CHECK(c.FltSave.XmmRegisters[1].High == 0);
  // insertq xmm2, xmm3, 4, 8 (F2 0F 78 D3 04 08): xmm3's low 4 bits at bit 8.
  c = ctx_at(code(code_pages, 0x40, {0xF2, 0x0F, 0x78, 0xD3, 0x04, 0x08}));
  c.FltSave.XmmRegisters[2].Low = 0xFFFF;
  c.FltSave.XmmRegisters[3].Low = 0x5;
  REQUIRE(emulate(&c) == -1);
  CHECK(c.FltSave.XmmRegisters[2].Low == 0xF5FF);
  // rdpid rbx (F3 0F C7 FB)
  c = ctx_at(code(code_pages, 0x80, {0xF3, 0x0F, 0xC7, 0xFB}));
  c.Rbx = ~u64{0};
  REQUIRE(emulate(&c) == -1);
  CHECK(c.Rbx < 4096);
  CHECK(c.Rip == reinterpret_cast<u64>(code_pages.p) + 0x84);
  }).join();
}

TEST(emulate_clwb_is_jumped_over_then_replaced) {
  std::thread([] {
  Pages code_pages(0x1000, PAGE_EXECUTE_READWRITE);
  // clwb [rax] (66 0F AE 30) at a word offset that fits the 2-byte store.
  const u64 rip = code(code_pages, 0x301, {0x66, 0x0F, 0xAE, 0x30, 0x90});
  CONTEXT c = ctx_at(rip);
  REQUIRE(emulate(&c) == -1);
  CHECK(c.Rip == rip + 4);
  CHECK(code_pages.p[0x301] == 0xEB && code_pages.p[0x302] == 0x02);  // jmp over the rest
  CHECK(code_pages.p[0x303] == 0xAE);
  // A thread that faulted on the old bytes now finds the jump and resumes.
  c = ctx_at(rip);
  CHECK(emulate(&c) == -1);
  CHECK(c.Rip == rip);
  CHECK(stats().emulated >= 2);
  CHECK((stats().logged_kinds & kind(OpKind::Clwb).second) != 0);
  }).join();
}

TEST(emulate_patches_monitorx_and_mwaitx_in_place_across_boundaries) {
  std::thread([] {
    detail::set_patch_waits_for_test(true, true);
    Pages code_pages(0x1000, PAGE_EXECUTE_READ);
    DWORD old = 0;
    REQUIRE(VirtualProtect(code_pages.p, code_pages.size, PAGE_EXECUTE_READWRITE, &old) != 0);
    // 1) Aligned 8-byte span: monitorx (0F 01 FA) -> nop dword [rax] (0F 1F 00)
    const u64 rip_mon = code(code_pages, 0x102, {0x0F, 0x01, 0xFA, 0x90});
    // 2) Crosses 8-byte boundary inside 16-byte span (offset 0x117 -> 7..9): mwaitx (0F 01 FB) -> pause; nop (F3 90 90)
    const u64 rip_mw16 = code(code_pages, 0x117, {0x0F, 0x01, 0xFB, 0x90});
    // 3) Crosses 16-byte boundary (offset 0x12F -> 15..17): refused for atomic patch, emulated instead
    const u64 rip_cross16 = code(code_pages, 0x12F, {0x0F, 0x01, 0xFB, 0x90});
    REQUIRE(VirtualProtect(code_pages.p, code_pages.size, PAGE_EXECUTE_READ, &old) != 0);

    CONTEXT c1 = ctx_at(rip_mon);
    REQUIRE(emulate(&c1) == -1);
    CHECK(c1.Rip == rip_mon + 3);
    CHECK(code_pages.p[0x102] == 0x0F && code_pages.p[0x103] == 0x1F && code_pages.p[0x104] == 0x00);

    // Racing thread faulting on old monitorx sees patched bytes and resumes at rip_mon without advancing:
    CONTEXT c1_race = ctx_at(rip_mon);
    REQUIRE(emulate(&c1_race) == -1);
    CHECK(c1_race.Rip == rip_mon);

    CONTEXT c2 = ctx_at(rip_mw16);
    REQUIRE(emulate(&c2) == -1);
    CHECK(c2.Rip == rip_mw16 + 3);
    CHECK(code_pages.p[0x117] == 0xF3 && code_pages.p[0x118] == 0x90 && code_pages.p[0x119] == 0x90);

    CONTEXT c3 = ctx_at(rip_cross16);
    REQUIRE(emulate(&c3) == -1);
    CHECK(c3.Rip == rip_cross16 + 3);
    CHECK(code_pages.p[0x12F] == 0x0F && code_pages.p[0x130] == 0x01 && code_pages.p[0x131] == 0xFB);

    CHECK(wait_sites_patched() == 2);
    CHECK(wait_sites_refused() == 1);
    detail::set_patch_waits_for_test(false, false);
  }).join();
}
