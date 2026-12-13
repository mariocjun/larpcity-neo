# LarpCity Neo's launcher (apps/launcher): LarpNeo.exe, a window over what the package's own launchers do.
# It goes into the package's folder beside bin\ and is never needed: series-x.cmd, series-s.cmd and
# bin\launch.ps1 work without it.
#
# - The same for every flavor: it links nothing of the runtime or the GPU layer, and knows the package's
#   flavor from the package's files.
# - Win32, Direct2D and DirectWrite only. The C runtime is linked into the program, because the package's
#   runtime DLLs are in bin\ and the launcher is one folder above them.
# - No path of the build machine in it: the tree's /d1trimfile and /PDBALTPATH apply (CMakeLists.txt).
# - The system check of "This PC" is the program's own (apps/larp/syscheck.h). Until the launcher links it
#   (apps/launcher/advice_syscheck.cpp, LARP_LAUNCHER_SYSCHECK), the page shows recommended-settings.txt,
#   which larp.exe writes at each start (apps/launcher/advice_file.cpp).
#
# Tests (tests/launcher), all without a window and without the game:
#   launcher_unit     the plain parts, the files, the start of a stand-in for larp.exe, the pages' layout
#   launcher_parity   LarpNeo.exe --play against launch.ps1's own lines, variable by variable
#   launcher_render   every page drawn into PNG files (in memory; no window is made)

if(WIN32 AND MSVC)
  set(larp_launcher_parts
    apps/launcher/util.cpp apps/launcher/ini.cpp apps/launcher/launch.cpp apps/launcher/settings.cpp
    apps/launcher/copy.cpp apps/launcher/release.cpp apps/launcher/advice.cpp apps/launcher/advice_file.cpp
    apps/launcher/shell_win.cpp apps/launcher/app.cpp apps/launcher/ui.cpp)
  set(larp_launcher_libs d2d1 dwrite windowscodecs winhttp dwmapi shell32 ole32 user32 gdi32 advapi32)

  add_executable(larp_launcher WIN32 apps/launcher/main.cpp apps/launcher/render_test.cpp ${larp_launcher_parts}
    apps/launcher/LarpNeo.manifest)
  set_target_properties(larp_launcher PROPERTIES
    OUTPUT_NAME "LarpNeo"
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  target_compile_definitions(larp_launcher PRIVATE UNICODE _UNICODE)
  target_link_libraries(larp_launcher PRIVATE ${larp_launcher_libs})
  # What is not used is left out, also in a build with symbols.
  target_link_options(larp_launcher PRIVATE "$<$<NOT:$<CONFIG:Debug>>:/OPT:REF;/OPT:ICF>")

  if(LARP_TESTS)
    add_executable(launcher_stub tests/launcher/stub_main.cpp)
    target_compile_definitions(launcher_stub PRIVATE UNICODE _UNICODE)

    add_executable(launcher_unit tests/unit/main.cpp tests/launcher/test_util.cpp tests/launcher/core_test.cpp
      tests/launcher/files_test.cpp
      ${larp_launcher_parts})
    target_include_directories(launcher_unit PRIVATE tests/unit tests/launcher apps/launcher)
    target_compile_definitions(launcher_unit PRIVATE UNICODE _UNICODE
      LAUNCHER_FIXTURES="${PROJECT_SOURCE_DIR}/tests/launcher/fixtures"
      LAUNCHER_STUB="$<TARGET_FILE:launcher_stub>")
    target_link_libraries(launcher_unit PRIVATE ${larp_launcher_libs})
    add_dependencies(launcher_unit launcher_stub)
    add_test(NAME launcher_unit COMMAND launcher_unit)

    add_executable(launcher_zh_cn tests/launcher/zh_cn_test.cpp)
    target_include_directories(launcher_zh_cn PRIVATE apps/launcher)
    add_test(NAME launcher_zh_cn COMMAND launcher_zh_cn)

    add_test(NAME launcher_parity COMMAND ${CMAKE_COMMAND}
      -DLAUNCHER=$<TARGET_FILE:larp_launcher> -DSTUB=$<TARGET_FILE:launcher_stub>
      -DFIXTURES=${PROJECT_SOURCE_DIR}/tests/launcher/fixtures -DWORK=${PROJECT_BINARY_DIR}/launcher-parity
      -P ${PROJECT_SOURCE_DIR}/tests/launcher/parity.cmake)
    add_test(NAME launcher_render COMMAND larp_launcher --launcher-language en
      --render-test ${PROJECT_BINARY_DIR}/launcher-render)
    add_test(NAME launcher_render_zh_cn COMMAND larp_launcher --launcher-language zh-CN
      --render-test ${PROJECT_BINARY_DIR}/launcher-render-zh-cn)

    # A build that names its targets (the release's: larp, larp_unit, refdiff) and then runs CTest has to
    # have the launcher programs these tests start: they are built with larp_unit.
    if(TARGET larp_unit)
      add_dependencies(larp_unit larp_launcher launcher_stub launcher_unit launcher_zh_cn)
    endif()
  endif()
endif()
