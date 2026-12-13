// One-to-one SSA form of a native program (port of larp-shader ir.rs,
// decision 0003 step 1).
//
// Every machine instruction becomes one Inst, except scheduling-only ones
// (s_nop, s_waitcnt*, ...), which are dropped. Each register dword is a
// variable: a read names the Value it sees, a write defines a new one, and
// Phis merge values where control flow joins. Nothing is raised: an
// instruction keeps its opcode and decoded fields.
//
// Implicit operands are explicit: SCC, M0, and EXEC, which every vector
// instruction reads. A write to a VGPR also reads the register's old value,
// because lanes disabled in EXEC keep it. M0-relative VGPR access names its
// operand's whole possible range, up to the program's VGPR count.
//
// One deliberate difference from the Rust: where a rebuilt graph leaves a
// join with a predecessor that cannot be reached (strip, thread_edges), the
// Rust indexes with its NONE placeholder and panics; here renaming fails
// with kUnreachableJoin instead (detail::rename_failed() reports it for the
// functions that return an optional).
#pragma once

#include <compare>
#include <expected>
#include <functional>
#include <optional>
#include <span>
#include <tuple>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "larp/shader/error.h"
#include "larp/shader/gfx10_fields.h"

namespace larp::shader::ir {

// One register dword, by index: scalar codes 0-255 (0-105 SGPRs, 106/107
// VCC, 108-123 trap temporaries, 124 M0, 126/127 EXEC; from kParked up,
// scalars the compiler parked in VGPR lanes), then SCC, then VGPRs 0-255.
// Ordered as the Rust's Reg (S < Scc < V).
struct Reg {
  u16 i = 0;
  static constexpr Reg s(u32 code) noexcept { return {static_cast<u16>(code)}; }
  static constexpr Reg scc() noexcept { return {256}; }
  static constexpr Reg v(u32 r) noexcept { return {static_cast<u16>(257 + r)}; }
  [[nodiscard]] constexpr bool is_s() const noexcept { return i < 256; }
  [[nodiscard]] constexpr bool is_scc() const noexcept { return i == 256; }
  [[nodiscard]] constexpr bool is_v() const noexcept { return i > 256; }
  // The scalar code or VGPR number.
  [[nodiscard]] constexpr u8 n() const noexcept { return static_cast<u8>(is_v() ? i - 257 : i); }
  friend constexpr auto operator<=>(const Reg&, const Reg&) = default;
};
inline constexpr usize kRegs = 256 + 1 + 256;

inline constexpr u8 kVcc = 106;
inline constexpr u8 kM0 = 124;
inline constexpr u8 kExec = 126;
// The first scalar code past the machine's (0-127).
inline constexpr u8 kParked = 128;

// An SSA value: the content of one register dword (SCC: one bit).
struct Value {
  u32 id = 0;
  friend constexpr auto operator<=>(const Value&, const Value&) = default;
};
// Placeholder before renaming.
inline constexpr Value kNone{0xFFFF'FFFF};

// Hash tables keyed by Value, for lookup-only tables (the Rust's HashMap/HashSet): never iterated where the
// order would reach the output, so they translate alike to the ordered std::map/std::set they replace.
struct ValueHash {
  usize operator()(Value v) const noexcept {
    const u64 x = static_cast<u64>(v.id) * 0x9E37'79B9'7F4A'7C15ull;
    return static_cast<usize>(x ^ (x >> 29));
  }
};
template <class T>
using ValueMap = std::unordered_map<Value, T, ValueHash>;
using ValueSet = std::unordered_set<Value, ValueHash>;

struct Exit {
  enum Kind : u8 {
    Jump,
    Branch,    // s_cbranch_*, the block's last instruction
    End,       // s_endpgm and its variants
    Indirect,  // s_setpc_b64 to an address held in registers
  };
  Kind kind = End;
  usize taken = 0;      // Jump: the target
  usize not_taken = 0;  // Branch only
  static constexpr Exit jump(usize b) noexcept { return {Jump, b, 0}; }
  static constexpr Exit branch(usize t, usize f) noexcept { return {Branch, t, f}; }
  static constexpr Exit end() noexcept { return {End, 0, 0}; }
  static constexpr Exit indirect() noexcept { return {Indirect, 0, 0}; }
  [[nodiscard]] std::vector<usize> successors() const;
  friend constexpr bool operator==(const Exit&, const Exit&) = default;
};

struct Phi {
  Reg reg;
  Value value;
  std::vector<Value> args;  // one per predecessor, in Block::preds order
  friend bool operator==(const Phi&, const Phi&) = default;
};

using Access = std::vector<std::pair<Reg, Value>>;

struct Inst {
  gfx10::Instruction machine;
  gfx10::Fields fields;
  Access reads;   // every register dword read, with the value it holds
  Access writes;  // every register dword written, with the value it receives

  [[nodiscard]] std::string_view name() const noexcept { return machine.name().value_or(""); }
  [[nodiscard]] std::optional<Value> read(Reg r) const noexcept;
  [[nodiscard]] std::optional<Value> write(Reg r) const noexcept;
  friend bool operator==(const Inst&, const Inst&) = default;
};

struct Block {
  usize offset = 0;  // of its first machine instruction (shared by a block and its copies)
  std::vector<usize> preds;
  std::vector<Phi> phis;
  std::vector<Inst> insts;
  Exit exit;
  friend bool operator==(const Block&, const Block&) = default;
};

struct Program {
  bool wave64 = false;
  u16 vgprs = 0;  // v0 up to this exist; bounds M0-relative access
  // In code order, then copies made to give every loop one entry; block 0 is the entry.
  std::vector<Block> blocks;
  // Registers read before any write, with their value on entry.
  Access inputs;
  friend bool operator==(const Program&, const Program&) = default;
};

// The error renaming gives where the Rust would panic (see the top).
inline constexpr std::string_view kUnreachableJoin = "a join reached from unreachable code";

// Decodes `code` and builds its SSA form; `vgprs` is the program's VGPR
// count. The optional retry also pairs isolated lifetimes in reused
// VGPR lanes after proving their reaching definitions on every path.
[[nodiscard]] std::expected<Program, ShaderError> build(std::span<const u8> code, bool wave64, u16 vgprs,
                                                        bool pair_reused = false);

// `p` with its blocks changed by `edit`, in SSA form anew: `edit` sees the
// blocks without phis and may change instructions and exits; predecessors
// are recomputed. An error string from `edit` becomes Unsupported.
[[nodiscard]] std::expected<Program, ShaderError> rebuilt(
    const Program& p, const std::function<std::optional<std::string_view>(std::vector<Block>&)>& edit);

// The IR instruction of `machine`, as build makes it (values unset); none if the IR drops it.
[[nodiscard]] std::expected<std::optional<Inst>, ShaderError> inst_of(gfx10::Instruction machine, bool wave64,
                                                                      u16 vgprs);

// The registers `inst` of `p` reads as operands: its reads without the old
// value of a VGPR it only writes.
[[nodiscard]] std::vector<Reg> operand_reads(const Program& p, const Inst& inst);

// Duplicates a join for each (predecessor, join, destination) edge.
[[nodiscard]] std::expected<Program, ShaderError> thread_edges(
    const Program& p, std::span<const std::tuple<usize, usize, usize>> edges);

// The program without its early-outs (s_cbranch_execz to a block that only
// ends the program); none if it has none.
[[nodiscard]] std::optional<Program> without_early_outs(const Program& p);
// As without_early_outs, and also without branches that only skip a region
// when no lane is left for it. `deep` looks closer at what code after the
// branch can see.
[[nodiscard]] std::optional<Program> without_skips(const Program& p, bool deep);

namespace detail {
extern thread_local bool gone;
}
// Whether stripped forms keep the branches they leave out as marks (see the Rust).
[[nodiscard]] inline bool gone_on() noexcept { return detail::gone; }
// Runs `f` with gone_on() set to `on` for this thread.
template <class F>
auto with_gone(bool on, F&& f) {
  struct Restore {
    bool before;
    ~Restore() { detail::gone = before; }
  } restore{detail::gone};
  detail::gone = on;
  return f();
}

namespace detail {
extern thread_local bool stall_guard_off;
extern thread_local bool still_wide;
}  // namespace detail
// Whether without_skips leaves out the cautious half of its stall guard (the
// skips kept in front of a region that reads lanes and has any loop): for a
// console wave64 compute program that the guard leaves at 64 lanes on a host
// of 32-lane waves, which refuses its pipeline, so the program would not run
// at all (without_stall_guard). A skip in front of a loop that provably
// never ends for a wave with no lane is kept either way.
[[nodiscard]] inline bool stall_guard_off() noexcept { return detail::stall_guard_off; }
// Runs `f` with stall_guard_off(); the second says whether the program was
// still left at 64 lanes (note_still_wide). `f` must return a value.
template <class F>
auto without_stall_guard(F&& f) {
  struct Restore {
    bool before;
    bool wide;
    ~Restore() {
      detail::stall_guard_off = before;
      detail::still_wide = wide;
    }
  };
  const bool before = std::exchange(detail::stall_guard_off, true);
  const bool wide = std::exchange(detail::still_wide, false);
  Restore restore{before, wide};
  auto r = f();
  return std::pair{std::move(r), detail::still_wide};
}
// The program translated under without_stall_guard is left at 64 lanes all the same.
inline void note_still_wide() noexcept { detail::still_wide = true; }

// The way out of a loop for a lane that has no part in it.
struct Way {
  usize to = 0;      // the successor to take
  usize header = 0;  // of the innermost loop around the block
  // The branch tests a lane mask and this is not the way of a lane outside it.
  bool against = false;
  friend constexpr bool operator==(const Way&, const Way&) = default;
};
[[nodiscard]] std::vector<std::optional<Way>> ways(const Program& p);

// An s_cbranch_execz a stripped form left out.
struct Left {
  usize block = 0;           // the block the branch closed
  std::vector<bool> region;  // blocks the console runs only when some lane is left at the branch
  bool ends = false;         // the branch went to the end of the program
  std::optional<usize> to;   // the block the branch went to
  friend bool operator==(const Left&, const Left&) = default;
};
[[nodiscard]] std::vector<Left> left(const Program& p);

[[nodiscard]] std::vector<usize> reverse_postorder(std::span<const Block> blocks);
// Each block's immediate dominator (the entry's is itself, unreachable
// blocks' SIZE_MAX); `order` is reverse postorder, `index` each block's position in it.
[[nodiscard]] std::vector<usize> idoms(std::span<const Block> blocks, std::span<const usize> order,
                                       std::span<const usize> index);
// An edge to an earlier block in reverse postorder whose target does not dominate its source.
[[nodiscard]] std::optional<std::pair<usize, usize>> irreducible_edge(std::span<const Block> blocks,
                                                                      std::span<const usize> order,
                                                                      std::span<const usize> index);

namespace detail {
// Whether the last strip or rename on this thread failed with kUnreachableJoin; cleared by reading it.
[[nodiscard]] bool rename_failed() noexcept;
}  // namespace detail

}  // namespace larp::shader::ir
