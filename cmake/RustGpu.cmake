# The Rust GPU layer behind a C ABI (design/HYBRID.md).
#
# LARP_RUST_GPU=ON (the default) builds ffi/larp-gpu-ffi with cargo into a
# static library, wraps it in the adapter library `larp_rust_gpu`
# (src/ffi/rust_gpu_win.cpp), and makes `larp.exe` use it as its GPU layer
# (src/ffi/rust_gpu_app.cpp defines larp::app::install_gpu). Nothing else
# links it: larp_unit, refdiff and the other tools stay pure C++.
# Included at the end of CMakeLists.txt, after the `larp` target.
#
# cargo runs offline, with the pinned toolchain, four jobs, and its own
# target folder beside the build trees, shared by the presets:
#   <build root>/ffi-target      release C runtime (/MD: RelWithDebInfo, Release)
#   <build root>/ffi-target-mdd  debug C runtime (/MDd: Debug)
# The second exists because the Rust crate compiles C++ (D3D12 Memory
# Allocator), and MSVC refuses to link objects of the two runtimes together.
# cargo decides itself what is out of date; the command is run again only
# when a file of ffi/larp-gpu-ffi changed (ref/src is pinned).
#
# LARP_RUST_SRC picks the Rust source the crate is built against:
#   release  (default) the released source, a checkout at LARP_RUST_RELEASE_DIR
#            (default third_party/larp, else <build root>/rel-src); the same GPU and shader code as
#            the published build, so its shader and pipeline caches are shared.
#            Target folders <build root>/ffi-target-rel and ffi-target-rel-mdd.
#   pinned   ref/src, the snapshot the C++ ports were checked against.
#   amd      the released AMD source (the commit of v1.2.4-amd, 15c6efcd), a checkout at
#            LARP_RUST_AMD_DIR (default <build root>/amd-src): the AMD flavor of the program.
#            Target folders <build root>/ffi-target-amd and ffi-target-amd-mdd, manifest in
#            ffi-manifest-amd, crate features `release-src` and `amd-src`. The C++ is compiled
#            with LARP_FLAVOR_AMD (include/larp/core/flavor.h), every library and test with it.
# A cargo path dependency cannot be chosen on the command line, so for
# `release` a manifest is written to <build root>/ffi-manifest-rel: the
# crate's own Cargo.toml with larp-gpu's path and the library's source path
# replaced, and the release's Cargo.lock beside it. The wrappers follow the
# release's interface under the crate's feature `release-src`. `amd` is made the same
# way from its own checkout; where the AMD line's interface is not the release's the
# wrappers are under the feature `amd-src` (ffi/larp-gpu-ffi/src/amd.rs has what only it has).
#
# Neo's own changes to the released layer are patches (patches/rust, cmake/RustPatches.cmake): when the
# flavor has any, `release` and `amd` are built from a copy of the checkout with them applied,
# <build root>/ffi-src-release or ffi-src-amd, made again only when the checkout's commit or a patch
# changed. The checkout itself is never edited. -DLARP_RUST_PATCHES=OFF builds it as released.

include(${CMAKE_CURRENT_LIST_DIR}/RustPatches.cmake)

option(LARP_RUST_GPU "larp.exe runs titles on the Rust larp-gpu (ffi/larp-gpu-ffi) behind the runtime's tables" ON)
# Both GPU layers in one larp.exe (design/PROGRESS.md, host-21): with LARP_CPP_GPU the start picks one, once, by
# LARP_GPU (cpp or rust; rust when unset). OFF while the C++ layer is not complete: the program is then the Rust
# layer's alone, and LARP_GPU=cpp is said to be ignored. The Rust layer is linked either way (the fallback, the
# Opus decoder, the XMem heap).
option(LARP_CPP_GPU "larp.exe runs titles on the C++ larp_gpu only (the AMD flavor: the Rust layer until it has a C++ one)" ON)
set(LARP_RUST_TOOLCHAIN "1.98.1" CACHE STRING "rustup toolchain for ffi/larp-gpu-ffi")
set(LARP_RUST_JOBS "4" CACHE STRING "cargo jobs for ffi/larp-gpu-ffi")
set(LARP_RUST_SRC "release" CACHE STRING "Rust source ffi/larp-gpu-ffi is built against: release, pinned (ref/src) or amd (the AMD flavor)")
set_property(CACHE LARP_RUST_SRC PROPERTY STRINGS release pinned amd)

if(LARP_RUST_GPU AND NOT (WIN32 AND MSVC))
  message(STATUS "LARP_RUST_GPU: only for MSVC on Windows; off")
  set(LARP_RUST_GPU OFF)
endif()
if(LARP_RUST_GPU)
  find_program(LARP_CARGO cargo HINTS "$ENV{USERPROFILE}/.cargo/bin" "$ENV{CARGO_HOME}/bin")
  if(NOT LARP_CARGO)
    message(WARNING "LARP_RUST_GPU: cargo not found; larp.exe is built with the C++ GPU layer only")
    set(LARP_RUST_GPU OFF)
  endif()
endif()

# Native AMD uses the C++ renderer with AMD placement and device checks.
# Only the legacy AMD backend provides the extra settings and callbacks.
if(LARP_RUST_SRC STREQUAL "amd" AND NOT LARP_RUST_GPU)
  if(NOT LARP_CPP_GPU)
    message(FATAL_ERROR "The AMD flavor requires a GPU layer")
  endif()
  target_compile_definitions(larp_core PUBLIC LARP_CPP_AMD)
elseif(LARP_RUST_SRC STREQUAL "amd")
  set(LARP_CPP_GPU OFF)
  # Every library, tool and test (all link larp_core): include/larp/core/flavor.h.
  target_compile_definitions(larp_core PUBLIC LARP_FLAVOR_AMD)
  # Its start options of the settings file (apps/larp/flavor_amd.h).
  if(TARGET larp)
    target_sources(larp PRIVATE apps/larp/flavor_amd.cpp)
  endif()
  # The two refdiff tests over the settings table compare with the AMD table's files
  # (tests/unit/*_golden.amd.txt; cmake/RefdiffGolden.cmake reads the variable).
  foreach(test refdiff_game_dump refdiff_settings_file)
    if(TEST ${test})
      set_tests_properties(${test} PROPERTIES ENVIRONMENT "LARP_GOLDEN_FLAVOR=amd")
    endif()
  endforeach()
endif()

# The AMD flavor's start options are read the same in every flavor's unit tests.
if(TARGET larp_unit)
  target_sources(larp_unit PRIVATE tests/unit/apps/flavor_amd_test.cpp apps/larp/flavor_amd.cpp)
endif()

# Neo's performance switches (apps/larp/neo_switches.h): the switch file beside the program and what the
# start sets of the released layer's variables. In the program whatever its GPU layer, and in the unit tests.
if(TARGET larp)
  target_sources(larp PRIVATE apps/larp/neo_switches.cpp)
endif()
if(TARGET larp_unit)
  target_sources(larp_unit PRIVATE tests/unit/apps/neo_switches_test.cpp apps/larp/neo_switches.cpp)
endif()

# The graphics mode and the system check of the start (apps/larp/graphics_mode.h, syscheck.h,
# design/LOW-END-MODE.md), in the program whatever its GPU layer, and in the unit tests.
if(TARGET larp)
  target_sources(larp PRIVATE apps/larp/graphics_mode.cpp apps/larp/syscheck.cpp apps/larp/syscheck_win.cpp)
endif()
if(TARGET larp_unit)
  target_sources(larp_unit PRIVATE tests/unit/apps/graphics_mode_test.cpp tests/unit/apps/syscheck_test.cpp
    apps/larp/graphics_mode.cpp apps/larp/syscheck.cpp apps/larp/syscheck_win.cpp)
endif()

if(LARP_RUST_GPU)
  set(LARP_FFI_DIR ${PROJECT_SOURCE_DIR}/ffi/larp-gpu-ffi)
  get_filename_component(LARP_FFI_ROOT "${CMAKE_BINARY_DIR}/.." ABSOLUTE)
  # Where the released source is: -DLARP_RUST_RELEASE_DIR=<checkout>, else the tree's own third_party/larp
  # (the submodule of the public repository, github.com/larpcity/larp at 06c7b857) when it is checked out,
  # else <build root>/rel-src.
  if(EXISTS "${PROJECT_SOURCE_DIR}/third_party/larp/crates/larp-gpu/Cargo.toml")
    set(larp_rust_release_default "${PROJECT_SOURCE_DIR}/third_party/larp")
  else()
    set(larp_rust_release_default "${LARP_FFI_ROOT}/rel-src")
  endif()
  set(LARP_RUST_RELEASE_DIR "${larp_rust_release_default}" CACHE PATH "checkout of the released Rust source (LARP_RUST_SRC=release)")
  set(LARP_RUST_AMD_DIR "${LARP_FFI_ROOT}/amd-src" CACHE PATH "checkout of the released AMD Rust source (LARP_RUST_SRC=amd)")
  if(NOT LARP_RUST_SRC MATCHES "^(release|pinned|amd)$")
    message(FATAL_ERROR "LARP_RUST_SRC: `${LARP_RUST_SRC}` is none of release, pinned, amd")
  endif()
  # The AMD flavor is never replaced by another source: an AMD program with the NVIDIA layer is no AMD build.
  if(LARP_RUST_SRC STREQUAL "amd" AND NOT EXISTS "${LARP_RUST_AMD_DIR}/crates/larp-gpu/Cargo.toml")
    message(FATAL_ERROR "LARP_RUST_SRC=amd: no larp-gpu under ${LARP_RUST_AMD_DIR} (LARP_RUST_AMD_DIR)")
  endif()
  if(LARP_RUST_SRC STREQUAL "release" AND NOT EXISTS "${LARP_RUST_RELEASE_DIR}/crates/larp-gpu/Cargo.toml")
    message(WARNING "LARP_RUST_SRC=release: no larp-gpu under ${LARP_RUST_RELEASE_DIR}; the pinned ref/src is used")
    set(LARP_RUST_SRC "pinned")
  endif()
  if(LARP_RUST_SRC STREQUAL "release" OR LARP_RUST_SRC STREQUAL "amd")
    if(LARP_RUST_SRC STREQUAL "amd")
      set(LARP_RUST_RELEASE_DIR "${LARP_RUST_AMD_DIR}")
      set(LARP_FFI_SUFFIX "-amd")
      set(LARP_FFI_FEATURES --features release-src,amd-src)
    else()
      set(LARP_FFI_SUFFIX "-rel")
      set(LARP_FFI_FEATURES --features release-src)
    endif()
    # Neo's patches for this flavor, applied to a copy (cmake/RustPatches.cmake); the checkout otherwise.
    larp_rust_patched_source("${LARP_RUST_RELEASE_DIR}" "${LARP_RUST_SRC}" LARP_RUST_RELEASE_DIR LARP_FFI_PATCH_STAMP)
    file(TO_CMAKE_PATH "${LARP_RUST_RELEASE_DIR}" LARP_FFI_RELEASE_DIR)
    set(LARP_FFI_MANIFEST_DIR "${LARP_FFI_ROOT}/ffi-manifest${LARP_FFI_SUFFIX}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${LARP_FFI_DIR}/Cargo.toml)
    file(READ ${LARP_FFI_DIR}/Cargo.toml LARP_FFI_MANIFEST)
    string(REPLACE "path = \"../../ref/src/crates/larp-gpu\"" "path = \"${LARP_FFI_RELEASE_DIR}/crates/larp-gpu\""
           LARP_FFI_MANIFEST_REL "${LARP_FFI_MANIFEST}")
    string(REPLACE "path = \"../../ref/src/crates/larp-core\"" "path = \"${LARP_FFI_RELEASE_DIR}/crates/larp-core\""
           LARP_FFI_MANIFEST_REL "${LARP_FFI_MANIFEST_REL}")
    if(NOT LARP_FFI_MANIFEST_REL MATCHES "/crates/larp-core\"")
      message(FATAL_ERROR "LARP_RUST_SRC=release: ffi/larp-gpu-ffi/Cargo.toml no longer has the larp-core line this rewrites")
    endif()
    string(REPLACE "name = \"larp_gpu_ffi\"" "name = \"larp_gpu_ffi\"
path = \"${LARP_FFI_DIR}/src/lib.rs\""
           LARP_FFI_MANIFEST_REL "${LARP_FFI_MANIFEST_REL}")
    if(LARP_FFI_MANIFEST_REL STREQUAL LARP_FFI_MANIFEST)
      message(FATAL_ERROR "LARP_RUST_SRC=${LARP_RUST_SRC}: ffi/larp-gpu-ffi/Cargo.toml no longer has the lines this rewrites")
    endif()
    # Written only when it changed, so cargo is not run again for nothing.
    file(CONFIGURE OUTPUT ${LARP_FFI_MANIFEST_DIR}/Cargo.toml CONTENT "${LARP_FFI_MANIFEST_REL}" @ONLY NEWLINE_STYLE LF)
    # The release's versions; cargo drops the packages this crate does not use.
    if(NOT EXISTS ${LARP_FFI_MANIFEST_DIR}/Cargo.lock)
      file(COPY ${LARP_RUST_RELEASE_DIR}/Cargo.lock DESTINATION ${LARP_FFI_MANIFEST_DIR})
    endif()
  else()
    set(LARP_FFI_MANIFEST_DIR ${LARP_FFI_DIR})
    set(LARP_FFI_SUFFIX "")
    set(LARP_FFI_FEATURES "")
    set(LARP_FFI_PATCH_STAMP "")
  endif()
  if(LARP_RUST_SRC STREQUAL "release" OR LARP_RUST_SRC STREQUAL "amd")
    # The native output the start chose goes to the layer through larp-core, which both sources have
    # (larp_core::NATIVE_OUTPUT, which run.rs of v1.2.4-amd sets as the release's does; the crate's feature
    # and its optional dependency).
    list(APPEND LARP_FFI_FEATURES --features native-output)
  endif()
  # mimalloc for the library's Rust allocations, as the released larp.exe has it (the crate's default
  # feature `mimalloc`, ffi/larp-gpu-ffi/src/heap.rs). LARP_SYSTEM_HEAP=1 turns it off for one run.
  option(LARP_RUST_MIMALLOC "mimalloc as the Rust GPU layer's allocator (the released program's)" ON)
  if(NOT LARP_RUST_MIMALLOC)
    list(APPEND LARP_FFI_FEATURES --no-default-features)
  endif()
  message(STATUS "LARP_RUST_GPU: larp-gpu from the ${LARP_RUST_SRC} source (${LARP_FFI_MANIFEST_DIR}/Cargo.toml)")
  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    # The crate's C++ with the debug runtime (cc reads CXXFLAGS; the later
    # /MDd replaces its /MD), and the Rust's own msvcrt left to msvcrtd.
    set(LARP_FFI_TARGET_DIR "${LARP_FFI_ROOT}/ffi-target${LARP_FFI_SUFFIX}-mdd")
    set(LARP_FFI_ENV "CXXFLAGS=-MDd" "CFLAGS=-MDd")
    set(LARP_FFI_LINK_OPTIONS "/NODEFAULTLIB:msvcrt")
  else()
    set(LARP_FFI_TARGET_DIR "${LARP_FFI_ROOT}/ffi-target${LARP_FFI_SUFFIX}")
    set(LARP_FFI_ENV "")
    set(LARP_FFI_LINK_OPTIONS "")
  endif()
  # A named build (-DNEO_RELEASE=ON, or -DLARP_BUILD=<name>) names the Rust layer too: larp-gpu reads
  # LARP_BUILD when it is compiled (host.rs `build_name`: its window caption and its `larp build` line; `dev`
  # without it). Not the default `cpp-<commit>` name, which would compile larp-gpu again at every commit.
  if(NOT "${LARP_BUILD_IN_EFFECT}" STREQUAL "")
    list(APPEND LARP_FFI_ENV "LARP_BUILD=${LARP_BUILD_IN_EFFECT}")
  endif()
  set(LARP_FFI_LIB "${LARP_FFI_TARGET_DIR}/release/larp_gpu_ffi.lib")
  file(GLOB LARP_FFI_SOURCES CONFIGURE_DEPENDS ${LARP_FFI_DIR}/src/*.rs)

  # No path of the build machine in the Rust layer: panic locations, `file!()` and the log's `reader=` fields
  # name a file under a fixed word in place of the folder it was compiled in. The last prefix that matches
  # is the one rustc takes, so the wider folders come first:
  #   build     the build root                      neo    this tree (ffi/larp-gpu-ffi)
  #   larp-gpu  the Rust source that is built        cargo  cargo's home (the crates of crates.io; it is
  #             (the checkout or its patched copy)          under the user's folder, whose name it would tell)
  #   rust      rustup's home (the toolchain)
  # Passed as cargo's `build.rustflags` (a TOML list, so a folder with a space in its name works); a RUSTFLAGS
  # of the environment replaces it, as cargo's rule is. One change of these flags compiles the layer once more.
  # `env!("CARGO_MANIFEST_DIR")` (larp-core's policy.rs) is not a path rustc remaps: that one folder stays.
  if(DEFINED ENV{CARGO_HOME})
    set(larp_cargo_home "$ENV{CARGO_HOME}")
  else()
    set(larp_cargo_home "$ENV{USERPROFILE}/.cargo")
  endif()
  if(DEFINED ENV{RUSTUP_HOME})
    set(larp_rustup_home "$ENV{RUSTUP_HOME}")
  else()
    set(larp_rustup_home "$ENV{USERPROFILE}/.rustup")
  endif()
  if(LARP_RUST_SRC STREQUAL "pinned")
    set(larp_rust_built_from "${PROJECT_SOURCE_DIR}/ref/src")
  else()
    set(larp_rust_built_from "${LARP_RUST_RELEASE_DIR}")
  endif()
  set(larp_remaps "")
  foreach(pair "${LARP_FFI_ROOT}|build" "${PROJECT_SOURCE_DIR}|neo" "${larp_rust_built_from}|larp-gpu"
               "${larp_cargo_home}|cargo" "${larp_rustup_home}|rust")
    string(REPLACE "|" ";" pair "${pair}")
    list(GET pair 0 from)
    list(GET pair 1 to)
    get_filename_component(from "${from}" ABSOLUTE)
    file(TO_NATIVE_PATH "${from}" from_native)
    # Both spellings: cargo hands rustc the native one, a `path =` of a manifest may keep the other.
    foreach(spelling "${from_native}" "${from}")
      if(spelling MATCHES "'")
        message(FATAL_ERROR "LARP_RUST_GPU: the folder ${spelling} has a ' in its name; its path cannot be kept out of the Rust layer")
      endif()
      list(APPEND larp_remaps "'--remap-path-prefix=${spelling}=${to}'")
    endforeach()
  endforeach()
  list(REMOVE_DUPLICATES larp_remaps)
  list(JOIN larp_remaps ", " larp_remaps)
  set(LARP_FFI_RUSTFLAGS "build.rustflags=[${larp_remaps}]")

  add_custom_command(OUTPUT ${LARP_FFI_LIB}
    COMMAND ${CMAKE_COMMAND} -E env RUSTUP_TOOLCHAIN=${LARP_RUST_TOOLCHAIN} "CARGO_TARGET_DIR=${LARP_FFI_TARGET_DIR}"
            ${LARP_FFI_ENV}
            ${LARP_CARGO} build --release --offline -j ${LARP_RUST_JOBS}
            --manifest-path ${LARP_FFI_MANIFEST_DIR}/Cargo.toml ${LARP_FFI_FEATURES}
            --config "${LARP_FFI_RUSTFLAGS}"
    # cargo leaves an up-to-date library's time alone.
    COMMAND ${CMAKE_COMMAND} -E touch_nocreate ${LARP_FFI_LIB}
    DEPENDS ${LARP_FFI_MANIFEST_DIR}/Cargo.toml ${LARP_FFI_MANIFEST_DIR}/Cargo.lock ${LARP_FFI_SOURCES}
            ${LARP_FFI_PATCH_STAMP}
    WORKING_DIRECTORY ${LARP_FFI_DIR}
    COMMENT "cargo: the Rust GPU layer (ffi/larp-gpu-ffi) as a static library"
    USES_TERMINAL VERBATIM)
  add_custom_target(larp_gpu_ffi_build DEPENDS ${LARP_FFI_LIB})

  add_library(larp_gpu_ffi STATIC IMPORTED GLOBAL)
  set_target_properties(larp_gpu_ffi PROPERTIES IMPORTED_LOCATION ${LARP_FFI_LIB})
  add_dependencies(larp_gpu_ffi larp_gpu_ffi_build)
  # What rustc names for the library (`cargo rustc --release -- --print
  # native-static-libs`), and bcrypt/advapi32 for std on other toolchains.
  # The `windows` crates bind D3D12 and DXGI by name, with no import library.
  target_link_libraries(larp_gpu_ffi INTERFACE
    user32 shcore wintrust kernel32 ntdll userenv ws2_32 dbghelp bcrypt advapi32)
  if(LARP_FFI_LINK_OPTIONS)
    target_link_options(larp_gpu_ffi INTERFACE ${LARP_FFI_LINK_OPTIONS})
  endif()

  # The adapter: the runtime's two tables from the Rust functions.
  larp_library(larp_rust_gpu src/ffi/rust_gpu_win.cpp)
  target_link_libraries(larp_rust_gpu PUBLIC larp_hle larp_gpu larp_core larp_gpu_ffi)

  # Links and runs the bridge with no title (tools/rust_gpu_smoke.cpp); not
  # a CTest test, so `ctest` needs no Rust.
  add_executable(rust_gpu_smoke EXCLUDE_FROM_ALL tools/rust_gpu_smoke.cpp)
  target_link_libraries(rust_gpu_smoke PRIVATE larp_rust_gpu)

  # The C++ xapu.dll decoding through the bridge's Opus functions, against a
  # corpus the crate's test writes (tools/apu_smoke.cpp); not a CTest test.
  add_executable(apu_smoke EXCLUDE_FROM_ALL tools/apu_smoke.cpp)
  target_link_libraries(apu_smoke PRIVATE larp_rust_gpu)

  if(TARGET larp)
    target_sources(larp PRIVATE src/ffi/rust_gpu_app.cpp)
    target_compile_definitions(larp PRIVATE LARP_RUST_GPU LARP_GPU_LAYER)
    if(LARP_CPP_GPU)
      target_compile_definitions(larp PRIVATE LARP_CPP_GPU)
      # The C++ layer behind the front end's calls (apps/larp/layer_cpp.h).
      target_sources(larp PRIVATE apps/larp/layer_cpp.cpp)
    endif()
    if(LARP_RUST_SRC STREQUAL "release" OR LARP_RUST_SRC STREQUAL "amd")
      # The released layer writes the `larp build` line itself (apps/larp/run.cpp).
      target_compile_definitions(larp PRIVATE LARP_RUST_SRC_RELEASE)
    endif()
    target_link_libraries(larp PRIVATE larp_rust_gpu)
    # The Agility SDK runtime the released Rust build runs on (apps/larp/agility.cpp):
    # the program exports D3D12SDKVersion and D3D12SDKPath, and d3d12.dll is loaded at
    # its first use, after `choose_agility` set the version in `main`.
    target_sources(larp PRIVATE apps/larp/agility.cpp apps/larp/agility_pe.cpp)
    target_link_options(larp PRIVATE /DELAYLOAD:d3d12.dll)
    target_link_libraries(larp PRIVATE delayimp)
  endif()
endif()

# The C++ GPU layer alone (LARP_CPP_GPU, LARP_RUST_GPU off): larp.exe has no Rust in it. The front end calls the C++
# layer (apps/larp/layer_cpp.h), install_gpu installs it (apps/larp/gpu.cpp), the XMem heap and the Opus decoder are
# mimalloc and libopus (apps/larp/native_runtime.h), the Agility SDK as the Rust build has it (apps/larp/agility.cpp).
if(LARP_CPP_GPU AND NOT LARP_RUST_GPU AND TARGET larp)
  include(${CMAKE_CURRENT_LIST_DIR}/NativeRuntime.cmake)
  target_sources(larp PRIVATE apps/larp/layer_cpp.cpp apps/larp/native_runtime.cpp apps/larp/agility.cpp
    apps/larp/agility_pe.cpp)
  # LARP_RUST_SRC_RELEASE: the C++ host writes the `larp build` line itself (gpu/host.cpp), as the released layer.
  target_compile_definitions(larp PRIVATE LARP_CPP_GPU LARP_GPU_LAYER LARP_RUST_SRC_RELEASE)
  target_link_libraries(larp PRIVATE larp_mimalloc opus)
  if(TARGET larp_unit)
    target_sources(larp_unit PRIVATE tests/unit/apps/native_opus_test.cpp apps/larp/native_runtime.cpp)
    target_link_libraries(larp_unit PRIVATE larp_mimalloc opus)
  endif()
  target_link_options(larp PRIVATE /DELAYLOAD:d3d12.dll)
  target_link_libraries(larp PRIVATE delayimp)
endif()
