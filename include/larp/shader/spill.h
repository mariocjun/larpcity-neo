// The spilled user-data table of a compute program (port of larp-shader
// spill.rs).
//
// A compute program has as many user SGPRs as COMPUTE_PGM_RSRC2 says. A root
// signature that needs more dwords than that keeps none of its parameters in
// registers: user-data dwords 0 and 1 then hold the 40-bit address of a table
// in memory (s0, and s1 & 0xff as bits 32-39), and the parameter the layout
// declares at user-data index N (16 or above) is at byte 4 * (N - 16) of that
// table. The code reads it with s_load_dword* through that pointer.
//
// user_data rewrites those loads away: each dword they read becomes the entry
// value of the SGPR its user-data index names, as if the parameter had
// arrived in a register. Resource tracking and lowering then treat a spilled
// parameter like any other.
//
// Where the Rust would panic on an export patch that does not fit the code
// (NativeProgram::patched_code), build fails with kPatchPastCode.
#pragma once

#include <expected>
#include <string_view>

#include "larp/shader/error.h"
#include "larp/shader/ir.h"
#include "larp/shader/native.h"

namespace larp::shader::spill {

// The error build gives where the Rust would panic (see the top).
inline constexpr std::string_view kPatchPastCode = "an export patch past the code";

// ir::build of `native`'s code as the hardware runs it, with the loads of a
// spilled user-data table rewritten (user_data).
[[nodiscard]] std::expected<ir::Program, ShaderError> build(const NativeProgram& native, bool pair_reused = false);

// Whether `native` reads its root parameters from a spilled user-data table:
// a compute program whose layout has entries past its user SGPRs, the first
// at index 16, and that has the two registers of the table's address.
[[nodiscard]] bool is_spilled(const NativeProgram& native);

// Rewrites the loads of `native`'s spilled user-data table in `p`; returns
// how many loads it replaced. Nothing changes unless is_spilled(native). A
// load is left alone when its offset is not a constant on a dword, or when a
// dword it reads and the program uses is in no layout entry.
usize user_data(ir::Program& p, const NativeProgram& native);

}  // namespace larp::shader::spill
