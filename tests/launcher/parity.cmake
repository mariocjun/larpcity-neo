# The launcher against the package's own script, with no game: for each case a package folder is made (its
# name has blanks and letters outside ASCII), then
#   - tests/launcher/fixtures/launch-<flavor>.ps1 (launch.ps1's own lines) writes what it would start larp.exe
#     with: the working folder, the arguments, every LARP_ variable;
#   - LarpNeo.exe --play starts the stand-in for larp.exe (launcher_stub), which writes what it was started with;
# and the two files have to be the same, byte for byte. A case the script refuses, the launcher has to refuse.
#
#   cmake -DLAUNCHER=<LarpNeo.exe> -DSTUB=<launcher_stub.exe> -DFIXTURES=<dir> -DWORK=<dir> -P parity.cmake
cmake_minimum_required(VERSION 3.28)
foreach(var LAUNCHER STUB FIXTURES WORK)
  if(NOT DEFINED ${var})
    message(FATAL_ERROR "parity.cmake: -D${var}= is missing")
  endif()
endforeach()
find_program(POWERSHELL NAMES powershell.exe REQUIRED)
file(REMOVE_RECURSE "${WORK}")
string(ASCII 239 187 191 bom)
set(failures 0)
set(cases 0)

# case(<name> <nv|amd> <flags of the script> <flags of the launcher> <exit code of the stand-in> <options.ini or NONE>
#      [<bin\package.txt>])
function(case name flavor script_flags launcher_flags exit_code options)
  math(EXPR cases "${cases} + 1")
  set(cases ${cases} PARENT_SCOPE)
  set(root "${WORK}/${name}/Larp Neo ü 測試")
  set(game "${WORK}/${name}/the game é")
  file(MAKE_DIRECTORY "${root}/bin" "${game}")
  file(WRITE "${game}/title_program.exe" "")
  file(TO_NATIVE_PATH "${root}" root_native)
  file(TO_NATIVE_PATH "${game}" game_native)
  # As configure.cmd writes it: UTF-8 with its signature.
  file(WRITE "${root}/game-dir.txt" "${bom}${game_native}\r\n")
  if(flavor STREQUAL "amd")
    file(WRITE "${root}/BUILD.txt" "LarpCity Neo - Test 3 (Windows AMD) [Test]\r\n\r\nBuild: neo-t3-amd (pre-release)\r\n")
  else()
    file(WRITE "${root}/BUILD.txt" "LarpCity Neo - Test 3 (Windows NVIDIA)\r\n\r\nBuild: neo-t3 (pre-release)\r\n")
  endif()
  if(NOT options STREQUAL "NONE")
    file(WRITE "${root}/options.ini" "${options}")
  endif()
  # The packer's stamp of the build bin\ belongs to (launch.ps1 compares it with BUILD.txt's).
  if(ARGC GREATER 6)
    file(WRITE "${root}/bin/package.txt" "${ARGV6}")
  endif()
  # The launcher takes the title's program name from the package's script: the fixture is that script.
  file(COPY_FILE "${FIXTURES}/launch-${flavor}.ps1" "${root}/bin/launch.ps1")
  file(COPY_FILE "${STUB}" "${root}/bin/larp.exe")
  file(WRITE "${root}/bin/stub-exit.txt" "${exit_code}")

  execute_process(
    COMMAND "${POWERSHELL}" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "${FIXTURES}/launch-${flavor}.ps1"
            -Here "${root_native}" -Out "${WORK}/${name}/expected.txt" ${script_flags}
    RESULT_VARIABLE script_rc OUTPUT_VARIABLE script_out ERROR_VARIABLE script_err)
  # A variable of the caller's own must not reach the program, as the script drops the shell's.
  set(ENV{LARP_LOG} "debug")
  set(ENV{LARP_TRAINER} "0")
  execute_process(COMMAND "${LAUNCHER}" --root "${root_native}" --play ${launcher_flags}
    RESULT_VARIABLE launcher_rc OUTPUT_VARIABLE launcher_out ERROR_VARIABLE launcher_err)
  unset(ENV{LARP_LOG})
  unset(ENV{LARP_TRAINER})

  set(ok TRUE)
  if(exit_code STREQUAL "REFUSED")
    if(script_rc EQUAL 0 OR NOT launcher_rc EQUAL 2 OR EXISTS "${root}/stub-record.txt")
      set(ok FALSE)
      message("  the script ended with ${script_rc} and the launcher with ${launcher_rc}: both have to refuse")
    endif()
  else()
    if(NOT script_rc EQUAL 0)
      set(ok FALSE)
      message("  the script failed (${script_rc}): ${script_err}")
    elseif(NOT launcher_rc EQUAL exit_code)
      set(ok FALSE)
      message("  the launcher ended with ${launcher_rc}, not the stand-in's ${exit_code}: ${launcher_err}")
    else()
      execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files "${WORK}/${name}/expected.txt" "${root}/stub-record.txt"
        RESULT_VARIABLE differ)
      if(differ)
        set(ok FALSE)
        file(READ "${WORK}/${name}/expected.txt" expected)
        file(READ "${root}/stub-record.txt" got)
        message("  launch.ps1 would start larp.exe with:\n${expected}\n  the launcher started it with:\n${got}")
      endif()
      if(EXISTS "${root}/logs/play.log.err" OR NOT EXISTS "${root}/logs/play.log")
        set(ok FALSE)
        message("  logs/play.log is not there, or play.log.err was left")
      endif()
    endif()
  endif()
  if(ok)
    message("ok   ${name}")
  else()
    message("FAIL ${name}")
    math(EXPR failures "${failures} + 1")
    set(failures ${failures} PARENT_SCOPE)
  endif()
endfunction()

set(shipped_nv "; shipped\r\nframe_rate = 60\r\nstream_budget = default\r\npreload_threads = high\r\ngraphics_mode = default\r\npipeline_misses = wait\r\n")
set(shipped_amd "frame_rate = 60\r\nstream_budget = default\r\nfsr_fg_version = default\r\nheap_first_lane = default\r\ncoherent_views = default\r\nno_live_quads = default\r\ncores = default\r\npreload_threads = auto\r\ngraphics_mode = default\r\n")

case(nv-series-x          nv  ""                "--series-x;--input;auto;--no-intro" 0 "${shipped_nv}")
case(nv-series-s          nv  "-SeriesS"        "--series-s;--input;auto;--no-intro" 0 "${shipped_nv}")
case(nv-series-x-intro    nv  "-Intro"          "--series-x;--input;auto;--intro"    0 "${shipped_nv}")
case(nv-series-s-intro    nv  "-SeriesS;-Intro" "--series-s;--input;auto;--intro"    7 "${shipped_nv}")
case(nv-no-options-file   nv  ""                "--series-x;--input;auto;--no-intro" 0 "NONE")
case(nv-own-values        nv  "-SeriesS"        "--series-s;--input;auto;--no-intro" 0 "  Frame_Rate=40 ; mine\r\n\r\n# x\r\nSTREAM_BUDGET = 2000\r\npreload_threads = auto\r\n")
case(nv-mode-low          nv  ""                "--series-x;--input;auto;--no-intro" 0 "graphics_mode = low\r\nframe_rate = 60\r\npreload_threads = high\r\n")
case(nv-mode-lowest-own   nv  "-SeriesS"        "--series-s;--input;auto;--no-intro" 3 "graphics_mode = lowest\r\nframe_rate = 30\r\npreload_threads = auto\r\nstream_budget = 1500\r\n")
case(amd-series-x         amd ""                "--series-x;--input;auto;--no-intro" 0 "${shipped_amd}")
case(amd-series-s-intro   amd "-SeriesS;-Intro" "--series-s;--input;auto;--intro"    0 "${shipped_amd}")
case(amd-own-values       amd ""                "--series-x;--input;auto;--no-intro" 0 "frame_rate = 240\r\nfsr_fg_version = 3.1\r\nheap_first_lane = on\r\ncoherent_views = off\r\nno_live_quads = on\r\ncores = ccd\r\npreload_threads = high\r\n")
case(amd-mode-low         amd "-SeriesS"        "--series-s;--input;auto;--no-intro" 0 "graphics_mode = low\r\npreload_threads = high\r\nno_live_quads = off\r\n")
# A line that is no option of the package is warned of and left out (Test 3: Test 2's launcher stopped at a key of
# Test 3's options.ini): the same start as without it.
case(nv-warns-unknown     nv  ""                "--series-x;--input;auto;--no-intro" 0 "frame_rate = 40\r\nbogus = 1\r\nno equals sign\r\n")
case(nv-refuses-value     nv  ""                "--series-x;--input;auto;--no-intro" REFUSED "frame_rate = 120\r\n")
case(nv-warns-amd-key     nv  ""                "--series-x;--input;auto;--no-intro" 0 "cores = ccd\r\n")
case(amd-warns-nv-key     amd ""                "--series-x;--input;auto;--no-intro" 0 "pipeline_misses = wait\r\n")
case(nv-pipeline-misses-worker nv ""            "--series-x;--input;auto;--no-intro" 0 "pipeline_misses = worker\r\n")
case(nv-pipeline-misses-wait nv "-SeriesS"      "--series-s;--input;auto;--no-intro" 0 "pipeline_misses = wait\r\ngraphics_mode = low\r\n")
case(nv-refuses-misses-value nv ""              "--series-x;--input;auto;--no-intro" REFUSED "pipeline_misses = skip\r\n")
# bin\package.txt against BUILD.txt's build (neo-t3 here): the same build starts, another one is refused.
case(nv-bin-of-this-test  nv  ""                "--series-x;--input;auto;--no-intro" 0 "${shipped_nv}" "neo-t3\r\n")
case(nv-bin-of-another-test nv ""               "--series-x;--input;auto;--no-intro" REFUSED "${shipped_nv}" "neo-t2\r\n")
case(amd-bin-of-another-test amd ""             "--series-x;--input;auto;--no-intro" REFUSED "${shipped_amd}" "neo-t3\r\n")
case(amd-refuses-version  amd ""                "--series-x;--input;auto;--no-intro" REFUSED "fsr_fg_version = newest\r\n")

file(REMOVE_RECURSE "${WORK}")
if(failures GREATER 0)
  message(FATAL_ERROR "launcher parity: ${failures} of ${cases} cases failed")
endif()
message("launcher parity: ${cases} cases, the launcher starts larp.exe as launch.ps1 does")
